"""动画节点共用的部分：任务句柄的输入输出定义、预览图、默认的输出目录。

动画节点之间传的是任务句柄（GALLEY_ANIM，见 galley/anim/job.py），不是图像。
节点上要显示的图（原画、接触表、预览动图）先复制到 ComfyUI 的临时目录再给页面。
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

ANIM = "GALLEY_ANIM"
ANIM_IN = (ANIM, {"tooltip": "接上一个动画节点的 anim 输出：这个动作的任务目录。"})
ANIM_OUT = "这个动作的任务目录，接下一个动画节点。"
PREVIEW_SUBFOLDER = "galley_anim"
DEFAULT_FOLDER = "galley_anim"


def _folder_paths() -> Any:
    import folder_paths  # ComfyUI 之外不存在，惰性导入

    return folder_paths


def output_root(folder: str) -> Path:
    """任务目录放在哪：写了完整路径就用它，否则放在 ComfyUI 输出目录下的这个子目录里。"""
    text = (folder or "").strip() or DEFAULT_FOLDER
    path = Path(text).expanduser()
    if path.is_absolute():
        return path
    return Path(_folder_paths().get_output_directory()) / path


def previews(paths: list[Path]) -> list[dict[str, str]]:
    """把要在节点上显示的图复制到临时目录，返回 ui.images 的写法。"""
    target = Path(_folder_paths().get_temp_directory()) / PREVIEW_SUBFOLDER
    target.mkdir(parents=True, exist_ok=True)
    shown: list[dict[str, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        name = f"{uuid.uuid4().hex[:12]}{path.suffix.lower()}"
        shutil.copyfile(path, target / name)
        shown.append({"filename": name, "subfolder": PREVIEW_SUBFOLDER, "type": "temp"})
    return shown
