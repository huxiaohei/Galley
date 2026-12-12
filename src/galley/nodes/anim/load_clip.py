"""载入视频：用在别处生成的视频（ComfyUI 里别的视频节点，或者手上现成的片子），不经过 Galley 的视频接口。"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from galley.anim import job as J
from galley.anim import pipeline
from galley.core.errors import InputError
from galley.core.paths import resolve_repo_path
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT
from galley.nodes.common import CATEGORY, galley_errors


class GalleyAnimLoadClip:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("载入视频：把一段现成的视频收进这个动作。填视频文件的完整路径，或者把 ComfyUI 里别的视频节点"
                   "（VIDEO 输出）接到 video 上。同一个文件只收一次。视频里人物要站在纯色底上、朝向和原画一致。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "path": ("STRING", {"default": "", "tooltip": "视频文件（.mp4、.webm、.mov）的完整路径。"}),
            },
            "optional": {"video": ("VIDEO", {"tooltip": "ComfyUI 里别的视频节点的输出。接了它就不用填 path。"})},
        }

    @galley_errors
    def run(self, anim: J.AnimJob, path: str = "", video: Any = None) -> tuple[J.AnimJob]:
        if video is not None:
            with tempfile.TemporaryDirectory(prefix="galley_clip_") as tmp:
                clip = Path(tmp) / "clip.mp4"
                video.save_to(str(clip))
                return (pipeline.load_clip(anim, clip),)
        if not path.strip():
            raise InputError("anim_clip_missing", "还没有视频：填 path，或者接一个视频节点到 video")
        return (pipeline.load_clip(anim, Path(resolve_repo_path(path.strip()))),)
