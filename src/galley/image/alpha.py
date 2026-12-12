"""透明度相关：去背景、裁透明边、清理淡阴影、贴到指定大小的画布上、缩小。"""
from __future__ import annotations

from typing import Literal, cast

from PIL import Image, ImageFilter

from galley.core.errors import InputError

# ---- Task 5: alpha / 去背景 / 拼图预览 ----
_DEFAULT_COMFY_ROOT = "~/Documents/ComfyUI"


def _rembg_hint() -> str:
    """ComfyUI 实际运行在 <comfy_root>/.venv；尽量用配置里的 comfy_root 拼出安装命令。"""
    root = _DEFAULT_COMFY_ROOT
    try:
        from galley.core.config import load_settings
        root = str(load_settings().comfy_root)
    except Exception:
        pass
    return (f"未安装 rembg。ComfyUI 环境安装：{root}/.venv/bin/python3 -m pip install rembg ；"
            "开发环境：uv sync --extra rembg")


def remove_background(img: Image.Image, method: Literal["rembg", "none"] = "rembg") -> Image.Image:
    if method == "none":
        return img.convert("RGBA")
    if method != "rembg":
        raise InputError("bad_bg_method", f"未知去背景方法：{method}（可用：rembg, none）")
    try:
        from rembg import remove  # 可选依赖，惰性导入
    except ImportError as e:
        raise InputError("rembg_missing", _rembg_hint()) from e
    out: Image.Image = remove(img.convert("RGBA"))
    return out.convert("RGBA")


def has_transparency(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA") and "transparency" not in img.info:
        return False
    alpha = img.convert("RGBA").getchannel("A")
    lo, _hi = cast("tuple[int, int]", alpha.getextrema())
    return lo < 250


def trim_alpha(img: Image.Image, padding: int = 0) -> Image.Image:
    rgba = img.convert("RGBA")
    bbox = rgba.getchannel("A").getbbox()
    if bbox is None:
        return rgba
    left, top, right, bottom = bbox
    left, top = max(0, left - padding), max(0, top - padding)
    right, bottom = min(rgba.width, right + padding), min(rgba.height, bottom + padding)
    return rgba.crop((left, top, right, bottom))


def clean_faint_alpha(img: Image.Image, threshold: int, edge: int = 2) -> Image.Image:
    """清理半透明残留：透明度低于 threshold、且离"实体像素"（透明度不低于 threshold）超过 edge 个像素的点，
    擦成全透明。用来去掉模型画在主体脚下的淡阴影、抠图留下的雾边；紧贴主体的抗锯齿边缘不动。
    threshold <= 0 表示不清理；颜色通道不改。"""
    rgba = img.convert("RGBA")
    if threshold <= 0:
        return rgba
    threshold = min(threshold, 255)
    alpha = rgba.getchannel("A")
    solid = alpha.point(lambda a: 255 if a >= threshold else 0)
    keep = solid.filter(ImageFilter.MaxFilter(2 * max(edge, 0) + 1))
    rgba.putalpha(Image.composite(alpha, Image.new("L", rgba.size, 0), keep))
    return rgba


def fit_canvas(img: Image.Image, size: tuple[int, int], align: str = "center") -> Image.Image:
    if align != "center":
        raise InputError("bad_align", f"不支持的对齐方式：{align}（可用：center）")
    w, h = size
    rgba = img.convert("RGBA")
    scale = min(w / rgba.width, h / rgba.height)
    nw, nh = max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))
    resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def shrink_to(img: Image.Image, max_side: int) -> Image.Image:
    """长边超过 max_side 时等比缩小到 max_side，否则原样返回；max_side <= 0 表示不缩小。"""
    if max_side <= 0 or max(img.size) <= max_side:
        return img
    scale = max_side / max(img.size)
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)
