"""Galley 的 ComfyUI 入口：custom_nodes/galley_nodes 链接到这个目录。

整个仓库只有这里改 sys.path：把 src 加进去，节点本身都在 galley.nodes 里。
链接不叫 galley：ComfyUI 按目录名把入口登记成模块，叫 galley 会遮住同名的核心包。
"""
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if importlib.util.find_spec("galley") is None and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# 改完 sys.path 才能导入 galley，所以用 import_module 而不是写在文件开头的 import
_nodes: Any = importlib.import_module("galley.nodes")
NODE_CLASS_MAPPINGS: dict[str, type] = _nodes.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = _nodes.NODE_DISPLAY_NAME_MAPPINGS
# ComfyUI 按入口目录解析 WEB_DIRECTORY，所以写成从这里到 src/galley/nodes/web 的相对路径
WEB_DIRECTORY = os.path.relpath(Path(_nodes.__file__).resolve().parent / _nodes.WEB_DIRECTORY, _HERE)
importlib.import_module("galley.nodes.routes").register()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
