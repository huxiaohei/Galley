"""载入原画：动画的第一个节点。读出图这边的定稿图和它旁边的记录，建这个角色的任务目录。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from galley.anim import job as J
from galley.anim import video
from galley.core.config import load_settings
from galley.core.errors import InputError
from galley.core.paths import resolve_repo_path
from galley.nodes.anim.common import ANIM, ANIM_OUT, output_root, previews
from galley.nodes.common import CATEGORY, galley_errors


class GalleyAnimMaster:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("载入原画：动画从一张定稿图开始。选定稿的 .png（旁边的 .json 会一起读，里面的出图描述"
                   "会交给动作扩写），建好这个角色的任务目录，后面每个动作在它旁边各占一个文件夹。"
                   "原画最好是纯色或透明背景、全身、朝向和要做的动作一致。本机处理，不花钱。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def IS_CHANGED(cls, master: str = "", **_kw: Any) -> str:
        path = Path(master).expanduser()
        try:
            stat = path.stat()
        except OSError:
            return master
        return f"{master}:{stat.st_mtime_ns}:{stat.st_size}"   # 定稿图换了内容要重跑

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "master": ("STRING", {"default": "", "tooltip": "定稿图的完整路径（.png）。"}),
                "character": ("STRING", {"default": "", "tooltip": (
                    "角色名，用作文件夹名。空着时用定稿图记录里的 item，再没有就用文件名。")}),
                "key": ("STRING", {"default": "auto", "tooltip": (
                    "抠图底色：视频里人物站在这个颜色的底上，之后再把它抠掉。auto 会挑一个原画里没有的颜色；"
                    "也可以写成 #00ff00 这样。紫色系的角色不能用品红。")}),
                "target_height": ("INT", {"default": 256, "min": 16, "max": 2048, "tooltip": (
                    "成品的高度（像素）。比游戏里显示的大一些，留余量。")}),
            },
            "optional": {
                "folder": ("STRING", {"default": "", "tooltip": (
                    "任务目录放在哪。空着放在 ComfyUI 输出目录下的 galley_anim/；也可以写完整路径，"
                    "比如游戏项目里的某个文件夹。")}),
            },
        }

    @galley_errors
    def run(self, master: str, character: str = "", key: str = "auto", target_height: int = 256,
            folder: str = "") -> dict[str, Any]:
        if not master.strip():
            raise InputError("anim_master_missing", "还没填定稿图的路径")
        video.set_ffmpeg_path(load_settings().ffmpeg)   # 后面几步解视频、打包都用配置里的 ffmpeg
        job = J.create(Path(resolve_repo_path(master.strip())), output_root(folder), character=character.strip(),
                       key=key.strip() or "auto", target_height=target_height)
        return {"ui": {"images": previews([job.path(J.MASTER)])}, "result": (job,)}
