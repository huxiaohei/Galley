"""动画用的三个跟大模型说话的步骤：动作扩写、接触表质检，以及修正语句库。

- expand_motion：一句中文动作描述 → 视频提示词里的 subject / facing / motion 三段（模板 anim/expand_motion.md）。
  完整的提示词（锁镜头、纯色底、工作区域、时间轴）由 anim 的准备步骤拼，这里不管。
- qc_anim：看接触表和原画，列出数字看不出来的问题（换人、兵器变形、转身、挡脸、多出东西），
  每条带一个修正语句 id（模板 anim/qc_anim.md）。
- 修正语句库 anim/fix_clauses.yaml：改写自 agent-sprite-forge 0.7.0 的 motion-prompts.md。
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

import yaml
from PIL import Image
from pydantic import BaseModel, Field

from galley.core.errors import UpstreamError
from galley.core.pictures import flatten_for_review
from galley.prompting._common import ChatRouter, feedback_lines, feedback_text, load_template, parse_json, style_text
from galley.prompting.style import StyleCard
from galley.providers.base import Message

FACINGS = ("left", "right", "front", "back")
# 走、跑、跳这类会迈步的动作，"双脚不动"会把步子冻住，换成"每步落在同一条地面线"
STEPPING_ACTIONS = ("walk", "run", "jump")


class MotionPrompt(BaseModel):
    subject: str
    facing: Literal["left", "right", "front", "back"]
    motion: str


class Clause(BaseModel):
    label: str
    text: str


class ClauseLibrary(BaseModel):
    clauses: dict[str, Clause]
    gatefix: dict[str, list[str]]


@lru_cache(maxsize=1)
def clause_library() -> ClauseLibrary:
    text = resources.files("galley.prompting").joinpath("templates", "anim", "fix_clauses.yaml").read_text(
        encoding="utf-8")
    return ClauseLibrary.model_validate(yaml.safe_load(text))


def _facing_words(facing: str) -> str:
    return {"left": "LEFT", "right": "RIGHT", "front": "the viewer", "back": "away from the viewer"}.get(facing, facing)


def clause_text(clause_id: str, *, facing: str = "right", action: str = "action", key: str = "magenta",
                pos: str = "their") -> str:
    """一句修正语句填好占位后的英文。clause_id 不在库里时原样当作手写的修正语句。"""
    lib = clause_library().clauses
    if clause_id not in lib:
        return clause_id.strip()
    return lib[clause_id].text.format(facing=_facing_words(facing), action=action, key=key, pos=pos)


def _for_action(clause_id: str, action: str) -> str:
    return "feet-ground-line" if clause_id == "feet-planted" and action in STEPPING_ACTIONS else clause_id


def clauses_for_gates(failed: list[str], *, action: str) -> list[str]:
    """数值初检没过的项 → 要加的修正语句 id（去重、保持顺序）。会迈步的动作不用 feet-planted。"""
    out: list[str] = []
    for gate in failed:
        for raw in clause_library().gatefix.get(gate, []):
            cid = _for_action(raw, action)
            if cid not in out:
                out.append(cid)
    return out


def fix_sentences(clause_ids: list[str], *, facing: str, action: str, key: str = "magenta") -> str:
    """把修正语句拼成一段，接在提示词后面。手写的句子（不在库里的）原样保留。"""
    seen: list[str] = []
    for cid in clause_ids:
        text = clause_text(_for_action(cid, action), facing=facing, action=action, key=key)
        if text and text not in seen:
            seen.append(text)
    return " ".join(seen)


def _ask_json(router: ChatRouter, messages: list[Message], *, profile: str, tag: str,
              check: Any) -> dict[str, Any]:
    last_err = ""
    for _ in range(2):
        res, _target = router.chat(profile, messages, tag=tag, json_mode=True)
        try:
            obj = parse_json(res.text)
            check(obj)
            return obj
        except (ValueError, KeyError, TypeError) as e:
            last_err = f"{e}; 原始输出: {res.text[:200]!r}"
    raise UpstreamError("bad_llm_json", f"模型两次都没有返回合法 JSON: {last_err}")


def expand_motion(router: ChatRouter, brief: str, *, action: str, action_note: str, master_brief: str = "",
                  style: StyleCard | None = None, feedback: str = "", tag: str,
                  profile: str = "text") -> MotionPrompt:
    """一句中文动作描述 → MotionPrompt。feedback 是上一次的修订意见，一行一条。"""
    system = load_template("anim/expand_motion.md").safe_substitute(
        action=action, action_note=action_note, brief=brief, master_brief=master_brief or "（无）",
        style=style_text(style), feedback=feedback_text(feedback))

    def check(obj: dict[str, Any]) -> None:
        for k in ("subject", "motion"):
            if not isinstance(obj.get(k), str) or not obj[k].strip():
                raise ValueError(f"{k} 不是非空字符串")
        if obj.get("facing") not in FACINGS:
            obj["facing"] = "right"

    # 只发描述时，模型常把描述当主体、把意见当点缀（2026-12-13 重拍攻击时"腰间横扫"被改回"举到肩上斜劈"），
    # 所以有意见时一起发过去，并写明以意见为准
    lines = feedback_lines(feedback)
    user = brief if not lines else (f"动作描述：{brief}\n修订意见（和描述矛盾时以意见为准，按意见改写动作）："
                                    + "".join(f"\n- {line}" for line in lines))
    obj = _ask_json(router, [Message(role="system", text=system), Message(role="user", text=user)],
                    profile=profile, tag=tag, check=check)
    return MotionPrompt(subject=obj["subject"].strip(), facing=obj["facing"], motion=obj["motion"].strip())


def motion_key(brief: str, *, action: str, master_brief: str, style: StyleCard | None, feedback: str,
               profile: str) -> str:
    """动作扩写的指纹：输入都没变就沿用上次的结果（和出图的扩写复用同一个缓存文件）。"""
    payload = json.dumps({"kind": "motion", "brief": brief.strip(), "action": action, "profile": profile,
                          "master_brief": master_brief.strip(), "style": style.model_dump() if style else None,
                          "feedback": feedback_lines(feedback)}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AnimIssue(BaseModel):
    text: str
    level: Literal["must", "suggest"] = "must"
    clause: str = ""  # 修正语句 id；模型给的不在库里时为空


class AnimQCResult(BaseModel):
    ok: bool
    issues: list[AnimIssue] = Field(default_factory=list)


def qc_anim(router: ChatRouter, master: Image.Image, sheet: Image.Image, *, action: str, action_note: str,
            brief: str = "", style: StyleCard | None = None, tag: str, profile: str = "vision") -> AnimQCResult:
    """看原画和接触表，列出数字看不出来的问题。ok 只看有没有 must 级的问题。"""
    lib = clause_library().clauses
    clauses = "\n".join(f"  - {cid}：{c.label}" for cid, c in lib.items())
    system = load_template("anim/qc_anim.md").safe_substitute(
        action=action, action_note=action_note, brief=brief or "（无）", style=style_text(style), clauses=clauses)

    def check(obj: dict[str, Any]) -> None:
        raw = obj.get("issues") or []
        if not isinstance(raw, list):
            raise ValueError("issues 不是列表")
        for item in raw:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("issues 的每一项要有 text")

    images = [flatten_for_review(master), flatten_for_review(sheet)]
    obj = _ask_json(router, [Message(role="system", text=system),
                             Message(role="user", text="第一张是原画，第二张是接触表。", images=images)],
                    profile=profile, tag=tag, check=check)
    issues: list[AnimIssue] = []
    for item in obj.get("issues") or []:
        level: Literal["must", "suggest"] = "suggest" if item.get("level") == "suggest" else "must"
        clause = item.get("clause") if item.get("clause") in lib else ""
        issues.append(AnimIssue(text=item["text"].strip(), level=level, clause=clause))
    return AnimQCResult(ok=not any(i.level == "must" for i in issues), issues=issues)
