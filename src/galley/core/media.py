"""找 ffmpeg、ffprobe。音效（解码 mp3）和动画（解码、编码视频）共用。

ComfyUI 桌面版启动时 PATH 里常常没有 Homebrew 的目录，所以 PATH 里找不到时再看 /opt/homebrew/bin、/usr/local/bin。
配置里写了 ffmpeg 的完整路径时只用它；ffprobe 取它旁边的同名程序。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from galley.core.errors import InputError

FFMPEG_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
INSTALL_HINT = "请先安装（brew install ffmpeg），或在 config.yaml 里写 ffmpeg: <完整路径>"


def _runnable(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)


def find_tool(name: str, configured_ffmpeg: str = "", *, purpose: str = "", hint: str = "") -> str:
    """找 ffmpeg 或 ffprobe（name）。configured_ffmpeg 是配置里写的 ffmpeg 路径。
    purpose 写进找不到时的提示（如"解码不了 mp3"），hint 补一句别的办法。"""
    if configured_ffmpeg:
        configured = Path(configured_ffmpeg).expanduser()
        p = configured if name == "ffmpeg" else configured.with_name(name)
        if _runnable(p):
            return str(p)
        raise InputError("no_ffmpeg", f"配置里写的 ffmpeg 旁边没有能执行的 {name}：{p}" if name != "ffmpeg"
                         else f"配置里写的 ffmpeg 不存在或不能执行：{p}")
    found = shutil.which(name)
    if found:
        return found
    for d in FFMPEG_DIRS:
        p = Path(d) / name
        if _runnable(p):
            return str(p)
    what = f"，{purpose}" if purpose else ""
    extra = f"；{hint}" if hint else ""
    raise InputError("no_ffmpeg", f"找不到 {name}{what}。{INSTALL_HINT}{extra}")


def find_ffmpeg(configured: str = "", *, purpose: str = "", hint: str = "") -> str:
    return find_tool("ffmpeg", configured, purpose=purpose, hint=hint)


def find_ffprobe(configured_ffmpeg: str = "", *, purpose: str = "") -> str:
    return find_tool("ffprobe", configured_ffmpeg, purpose=purpose)
