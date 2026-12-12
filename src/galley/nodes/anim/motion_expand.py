"""动作扩写：把一句中文动作描述扩写成视频模型听得懂的英文提示词。"""
from __future__ import annotations

from typing import Any

from galley.anim import job as J
from galley.anim import pipeline
from galley.nodes import common
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT
from galley.nodes.common import CATEGORY, STYLE_IN, TAG_IN, galley_errors, model_input, resolve_tag
from galley.prompting.style import StyleCard


class GalleyMotionExpand:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM, "STRING")
    RETURN_NAMES = ("anim", "prompt")
    DESCRIPTION = ("动作扩写：用文字模型把动作描述写成视频提示词（说清人物是谁、朝哪边、怎么动），"
                   "套上这类动作的固定要求（原地动、不转身、不加特效、回到原来的姿势）。输入没变时直接用上次的结果。"
                   "想自己写提示词就不用这个节点。")
    OUTPUT_TOOLTIPS = (ANIM_OUT, "扩写出来的提示词，想看时接「预览任意」。")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "profile": model_input("text", "扩写"),
            },
            "optional": {
                "style": STYLE_IN,
                "brief": ("STRING", {"default": "", "multiline": True, "tooltip": (
                    "空着就用「动作设定」里的描述；写了就用这里的。")}),
                "feedback": ("STRING", {"default": "", "multiline": True, "tooltip": (
                    "上一次哪里不好，一行一条，比如「刀要更大」「劈完收回来要慢一点」。「审阅」节点的按钮会自动填。")}),
                "fixes": ("STRING", {"default": "", "tooltip": (
                    "要加的修正语句，逗号隔开，比如 never-turn,weapon-shape。「审阅」节点的按钮会自动填。")}),
                "tag": TAG_IN,
            },
        }

    @galley_errors
    def run(self, anim: J.AnimJob, profile: str = "text", style: StyleCard | None = None, brief: str = "",
            feedback: str = "", fixes: str = "", tag: str = "") -> tuple[J.AnimJob, str]:
        ids = [p.strip() for p in fixes.replace("，", ",").split(",") if p.strip()]
        job = pipeline.expand(anim, common.get_router(), brief=brief, style=style, feedback=feedback, fixes=ids,
                              profile=profile, tag=resolve_tag(tag))
        prompt = job.read().prompt or {}
        text = f"{prompt.get('subject', '')}\nfacing: {prompt.get('facing', '')}\n{prompt.get('extra', '')}"
        return job, text
