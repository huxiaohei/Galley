"""ComfyUI 节点：编辑器里能用的 Galley 节点，按领域放在 image/、sound/ 下，页面脚本在 web/。

ComfyUI 加载的入口在仓库根目录的 comfyui/__init__.py，它只负责把 src 加进搜索路径，再从这里取注册表。
"""
from galley.nodes.registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "web"  # 相对本目录；ComfyUI 入口会把它换成相对入口目录的写法

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
