"""审阅：看接触表和预览动图，决定接受这段、带意见重拍，还是只重剪。面板在 web/anim/anim_review.js。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from galley.anim import job as J
from galley.anim import pipeline
from galley.nodes import common
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT, previews
from galley.nodes.common import CATEGORY, STYLE_IN, TAG_IN, galley_errors, model_input, resolve_tag
from galley.prompting.motion import clause_library, clauses_for_gates
from galley.prompting.style import StyleCard


def panel(job: J.AnimJob) -> dict[str, Any]:
    """给页面脚本画面板用的数据：每段视频的得分和没过的项、看图质检的问题、建议的修正语句。"""
    record = job.read()
    action = record.action.action if record.action else "action"
    labels = {cid: c.label for cid, c in clause_library().clauses.items()}
    chosen, _take = job.accepted_take()
    takes = []
    for i, take in enumerate(record.takes):
        gates = take.gates or {}
        issues = list((take.qc or {}).get("issues") or [])
        suggested = clauses_for_gates([str(g) for g in gates.get("gates") or []], action=action)
        for issue in issues:
            cid = issue.get("clause")
            if cid and cid not in suggested:
                suggested.append(str(cid))
        takes.append({"index": i, "file": Path(take.file).name, "source": take.source, "score": take.score,
                      "status": gates.get("status"), "failed": gates.get("failed") or [],
                      "warned": gates.get("warned") or [], "issues": issues, "suggested": suggested})
    prompt = record.prompt or {}
    return {"accepted": chosen, "pinned": record.accepted is not None, "takes": takes, "labels": labels,
            "fixes": prompt.get("fixes", []), "feedback": prompt.get("feedback", ""), "kind": (
                record.action.kind if record.action else "")}


class GalleyAnimReview:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("审阅：节点上显示剪好的帧（接触表）和按成品节奏播的预览动图，面板里列出每段视频的初检得分、"
                   "没过的项和看图模型挑出的问题。三个按钮：「接受这段」用这段往下做；「带意见重拍」把勾选的修正语句"
                   "交给「动作扩写」再生成一段（要花钱）；「只重剪」改了剪辑或后期的参数后重新运行，不花钱。"
                   "qc 打开时会让看图模型对照原画看一遍（约 1 美分）。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "qc": ("BOOLEAN", {"default": True, "tooltip": (
                    "让看图模型对照原画看接触表，列出人物走样、转身、兵器变形这类数字看不出来的问题。")}),
                "profile": model_input("vision", "看图质检"),
            },
            "optional": {"style": STYLE_IN, "tag": TAG_IN},
        }

    @galley_errors
    def run(self, anim: J.AnimJob, qc: bool = True, profile: str = "vision", style: StyleCard | None = None,
            tag: str = "") -> dict[str, Any]:
        router = common.get_router() if qc else None
        job = pipeline.review(anim, router=router, style=style, profile=profile, tag=resolve_tag(tag))
        shown = previews([job.path(pipeline.REVIEW, "preview.gif"), job.path(pipeline.REVIEW, "sheet.png")])
        return {"ui": {"images": shown, "animated": (True, False), "galley_anim": [panel(job)]}, "result": (job,)}


class GalleyAnimExport:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("package",)
    DESCRIPTION = ("导出：把剪好的帧打成游戏引擎能直接用的动画包：PNG 图集、带透明的 WebM、animation.json"
                   "（每帧的位置、时长、锚点、打击点），打完解码核对一遍。godot 打开时另出 Godot 4 的 SpriteFrames"
                   "（.tres）和一个 AnimatedSprite2D 场景。")
    OUTPUT_TOOLTIPS = ("动画包所在的文件夹。",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "webm": ("BOOLEAN", {"default": True, "tooltip": "另出一份带透明的 WebM 视频（要 ffmpeg）。"}),
                "godot": ("BOOLEAN", {"default": False, "tooltip": "另出 Godot 4 的 SpriteFrames 和场景。"}),
            },
            "optional": {
                "name": ("STRING", {"default": "", "tooltip": "包的名字，空着用「角色-动作」。"}),
                "allow_key_residue": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "导出时报「底色残留」，但你把成品帧放在深色底上看过、边上没有底色时打开，"
                               "照样导出，包里会记下是人工放行的。"}),
            },
        }

    @galley_errors
    def run(self, anim: J.AnimJob, webm: bool = True, godot: bool = False, name: str = "",
            allow_key_residue: bool = False) -> dict[str, Any]:
        formats = ("png", "webm") if webm else ("png",)
        job = pipeline.export(anim, formats=formats, godot=godot, name=name.strip(),
                              allow_key_residue=allow_key_residue)
        done = job.read().steps[pipeline.PACKAGE].result
        return {"ui": {"text": [str(done["package"])]}, "result": (str(done["package"]),)}


CAST_SLOTS = 6


class GalleyAnimProfile:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    DESCRIPTION = ("角色档案：把同一个角色的几个动作（待机、走、攻击……）放在一起比。用它们的对位结果写一份角色档案"
                   "（共用的原画、缩放、抠图参数），逐个核对缩放和静止时的脚底线，并把各动作的第一帧按原大小并排，"
                   "一眼看出人物是不是一样大、颜色是不是一样。还没做到对位的动作会跳过。不花钱。")
    OUTPUT_TOOLTIPS = ("检查结果：通过没有、比了哪几个动作、哪一个对不上。",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        optional = {f"anim_{i}": ANIM_IN for i in range(2, CAST_SLOTS + 1)}
        return {"required": {"anim": ANIM_IN}, "optional": optional}

    @galley_errors
    def run(self, anim: J.AnimJob, **more: J.AnimJob | None) -> dict[str, Any]:
        jobs = [anim, *(more[f"anim_{i}"] for i in range(2, CAST_SLOTS + 1) if more.get(f"anim_{i}") is not None)]
        report = pipeline.cast_check([j for j in jobs if j is not None])
        lines = [f"{report['character']}：{'通过' if report['status'] == 'pass' else '没通过'}，"
                 f"比了 {'、'.join(report['actions'])}"]
        if report["skipped"]:
            lines.append(f"还没做到对位、跳过了：{'、'.join(report['skipped'])}")
        for r in report["results"]:
            if r.get("issues"):
                lines.append(f"{r['clip']}：{'；'.join(r['issues'])}")
        text = "\n".join(lines)
        shown = previews([Path(report["lineup"])]) if report["lineup"] else []
        return {"ui": {"images": shown, "text": [text]}, "result": (text,)}
