"""图生视频：把准备好的输入图和提示词发给视频模型，生成几段视频。这是做动画时花钱最多的一步。"""
from __future__ import annotations

from typing import Any

from galley.anim import job as J
from galley.anim import pipeline
from galley.core.config import model_choices
from galley.nodes import common
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT
from galley.nodes.common import CATEGORY, TAG_IN, galley_errors, resolve_tag, settings_or_none

RESOLUTIONS = ("720p", "1080p", "480p")


def video_model_input() -> tuple[list[str], dict[str, Any]]:
    s = settings_or_none()
    choices = model_choices(s, kind="video") if s else []
    if "video" not in choices:
        choices.insert(0, "video")
    return (choices, {"default": "video", "tooltip": (
        "用哪个视频模型。video 是配置文件里排好的一组（按顺序尝试），平时用它就行；带冒号的是直接指定某一个。"
        "选 video 时，动作清单里这个动作写了 model 就用清单里的。")})


class GalleyVideoGenerate:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("图生视频：按「准备视频输入」做好的图和提示词生成视频。n 是这个提示词总共要几段："
                   "已经有的不再生成，所以重新运行不会重复花钱；想多要一段就把 n 加 1。"
                   "一段 6 秒的 720p 视频约 0.85 美元（按配置的单价），每段要等一到五分钟。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "profile": video_model_input(),
                "n": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": "这个提示词总共要几段视频，按段计费。"}),
                "seconds": ("INT", {"default": pipeline.TAKE_SECONDS, "min": 2, "max": 15, "tooltip": (
                    "每段几秒。动作的提示词是按 6 秒写的，一般不用改。按秒计费。")}),
                "resolution": (list(RESOLUTIONS), {"default": "720p", "tooltip": "清晰度。720p 足够做游戏动画。"}),
            },
            "optional": {"tag": TAG_IN},
        }

    @galley_errors
    def run(self, anim: J.AnimJob, profile: str = "video", n: int = 1, seconds: int = pipeline.TAKE_SECONDS,
            resolution: str = "720p", tag: str = "") -> tuple[J.AnimJob]:
        action = anim.read().action
        if profile == "video" and action is not None and action.model:
            profile = action.model   # 清单里给这个动作指定了模型
        return (pipeline.generate(anim, common.get_router(), n=n, profile=profile, seconds=seconds,
                                  resolution=resolution, tag=resolve_tag(tag)),)
