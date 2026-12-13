"""按配置里的单价估算一次运行要花多少钱（--max-cost 用），提交之前算，不联网。

只是估算：出图按"这个模型组里最贵的那个模型 × 张数"算（失败换下一个时最多只有一个成功计费）；
音效按"最贵的每秒单价 × 向模型要的秒数"算；
文字和看图调用按固定的 token 数估（EST_INPUT_TOKENS / EST_OUTPUT_TOKENS）。没写单价的模型记为 0，
unpriced() 把它们列出来，命令行据此提示"估不出来"而不是显示 0。
"""
from __future__ import annotations

import json
from typing import Any

from galley.core.config import Pricing, Settings, Target, video_profile
from galley.core.errors import InputError
from galley.sound.candidates import requested_seconds

EST_INPUT_TOKENS = 3000  # 一次文字/看图调用大约的输入 token（含一张图）
EST_OUTPUT_TOKENS = 1000
LAZY_QC_INPUTS = ("image", "mask", "meta")  # 「质检结果」在修图/补质检时不向上游要的输入
VIDEO_SECONDS = 6  # 「图生视频」没写 seconds 时每段的秒数（和 anim.pipeline.TAKE_SECONDS 一致）
LAZY_SOUND_INPUTS = ("audio", "meta")  # 「本机处理」重做时（source 不为空）不向上游要的输入


def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


def _targets(settings: Settings, profile: str) -> list[Target]:
    if profile in settings.profiles:
        return settings.profiles[profile]
    if ":" in profile:
        try:
            return [Target.model_validate(profile)]
        except ValueError:
            return []
    return []


def _price(settings: Settings, profile: str) -> list[Pricing]:
    return [settings.pricing[f"{t.provider}:{t.model}"] for t in _targets(settings, str(profile))
            if f"{t.provider}:{t.model}" in settings.pricing]


def image_cost(settings: Settings, profile: str, n: int = 1) -> float:
    return max((p.per_image for p in _price(settings, profile)), default=0.0) * n


def chat_cost(settings: Settings, profile: str, calls: int = 1) -> float:
    each = max((EST_INPUT_TOKENS / 1000 * p.per_1k_input_tokens + EST_OUTPUT_TOKENS / 1000 * p.per_1k_output_tokens
                for p in _price(settings, profile)), default=0.0)
    return each * calls


def sound_cost(settings: Settings, profile: str, seconds: float) -> float:
    return max((p.seconds_cost(seconds) for p in _price(settings, profile)), default=0.0)


def _fix_job(node: dict[str, Any]) -> dict[str, Any] | None:
    raw = node["inputs"].get("fix")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _executed(wf: dict[str, Any]) -> set[str]:
    """会被执行的节点：从没有下游的节点（输出节点）往上找。「质检结果」在修图时不向上游要图，那条线上的不算。"""
    used = {v[0] for node in wf.values() for v in node["inputs"].values() if _is_link(v)}
    stack = [nid for nid in wf if nid not in used]
    seen: set[str] = set()
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in wf:
            continue
        seen.add(nid)
        node = wf[nid]
        skip: tuple[str, ...] = ()
        if node["class_type"] == "GalleyQCReview" and _fix_job(node):
            skip = LAZY_QC_INPUTS
        elif node["class_type"] == "GalleySoundProcess" and str(node["inputs"].get("source") or "").strip():
            skip = LAZY_SOUND_INPUTS
        stack += [v[0] for k, v in node["inputs"].items() if _is_link(v) and k not in skip]
    return seen


# (chat / image / sound / video，可能用到的模型组（取最贵的），次数、张数或秒数)
Charge = tuple[str, tuple[str, ...], float]


def _charges(wf: dict[str, Any]) -> list[Charge]:
    """这次运行里每一笔要花钱的调用。"""
    run = _executed(wf)
    images = sum(int(n["inputs"].get("n") or 1) for nid, n in wf.items()
                 if nid in run and n["class_type"] in ("GalleyCloudGenerate", "GalleyCloudEdit")) or 1
    out: list[Charge] = []
    for nid in sorted(run):
        node = wf[nid]
        ins, cls = node["inputs"], node["class_type"]
        n = int(ins.get("n") or 1)
        if cls == "GalleyPromptExpand":
            out.append(("chat", (str(ins.get("profile", "text")),), 1))
        elif cls == "GalleyReferenceAnalyze":
            out.append(("chat", (str(ins.get("profile", "vision")),), 1))
        elif cls == "GalleyCloudGenerate":
            out.append(("image", (str(ins.get("profile", "image")), str(ins.get("edit_profile", "image_edit"))), n))
        elif cls == "GalleyCloudEdit":
            out.append(("image", (str(ins.get("profile", "image_edit")),), n))
        elif cls == "GalleySoundGenerate":
            seconds = requested_seconds(float(ins.get("duration") or 0))
            out.append(("sound", (str(ins.get("profile", "sound")),), seconds))
        elif cls == "GalleyMotionExpand":
            out.append(("chat", (str(ins.get("profile", "text")),), 1))
        elif cls == "GalleyVideoGenerate":  # 按"要几段"全额估：已经有的段不再花钱，所以是上限
            seconds = float(ins.get("seconds") or VIDEO_SECONDS)
            out += [("video", (str(ins.get("profile", "video")),), seconds)] * n
        elif cls == "GalleyAnimReview" and ins.get("qc", True) is not False:
            out.append(("chat", (str(ins.get("profile", "vision")),), 1))
        elif cls == "GalleyQCScore":
            out.append(("chat", (str(ins.get("profile", "vision")),), images))
        elif cls == "GalleyQCReview":
            out += _qc_review_charges(ins, _fix_job(node), images)
    return out


def _qc_review_charges(ins: dict[str, Any], job: dict[str, Any] | None, images: int) -> list[Charge]:
    vision = (str(ins.get("profile", "vision")),)
    if job is None:  # 正常质检：每张图一次；多张时再归并一次共性问题
        if ins.get("auto_qc") is False:
            return []
        merged: list[Charge] = [("chat", ("text",), 1)] if images > 1 else []
        return [("chat", vision, images), *merged]
    if job.get("resize") is True:
        return []
    if job.get("qc") is True:
        return [("chat", vision, 1)]
    edit = str(ins.get("edit_model") or "").strip() or str(ins.get("edit_profile", "image_edit"))
    out: list[Charge] = [("chat", vision, 1), ("image", (edit,), 1)]
    if ins.get("auto_qc", True) is not False:
        out.append(("chat", vision, 1))
    return out


def _video(settings: Settings, profile: str) -> str:
    """视频可以只写模型名：估价时按 Router 一样的办法找到那一家；找不到时原样交下去（照旧估成 0）。"""
    try:
        return video_profile(settings, profile)
    except InputError:
        return profile


def _cost(settings: Settings, kind: str, profile: str, qty: float) -> float:
    if kind == "image":
        return image_cost(settings, profile, int(qty))
    if kind == "video":
        return sound_cost(settings, _video(settings, profile), qty)
    if kind == "sound":
        return sound_cost(settings, profile, qty)
    return chat_cost(settings, profile, int(qty))


def estimate_cost(wf: dict[str, Any], settings: Settings) -> float:
    """估算这个（API 格式）工作流运行一次的费用，美元。"""
    total = sum(max(_cost(settings, kind, profile, qty) for profile in profiles)
                for kind, profiles, qty in _charges(wf))
    return round(total, 4)


def _has_rate(kind: str, p: Pricing | None) -> bool:
    if p is None:
        return False
    if kind == "image":
        return p.per_image > 0
    if kind in ("sound", "video"):
        return p.per_second > 0
    return p.per_1k_input_tokens > 0 or p.per_1k_output_tokens > 0


def unpriced(wf: dict[str, Any], settings: Settings) -> dict[str, list[str]]:
    """这次运行会用到、但配置里没写单价的模型。generate：出图、改图、出音效、出视频的（费用的大头，缺了估算就没有意义）；
    chat：文字和看图的；视频也算 generate（缺了估算只是偏低）。"""
    out: dict[str, set[str]] = {"generate": set(), "chat": set()}
    for kind, profiles, _ in _charges(wf):
        for profile in profiles:
            for t in _targets(settings, _video(settings, profile) if kind == "video" else profile):
                label = f"{t.provider}:{t.model}"
                if not _has_rate(kind, settings.pricing.get(label)):
                    out["chat" if kind == "chat" else "generate"].add(label)
    return {k: sorted(v) for k, v in out.items()}
