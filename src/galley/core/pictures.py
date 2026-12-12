"""图片和字节、base64 互转，以及交给看图模型前把透明图叠到棋盘格上。"""
from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def from_bytes(b: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(b))
    img.load()
    return img


def to_data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(to_png_bytes(img)).decode("ascii")


def checkerboard(w: int, h: int, tile: int = 16) -> Image.Image:
    bg = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    d = ImageDraw.Draw(bg)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if ((x // tile) + (y // tile)) % 2:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(204, 204, 204, 255))
    return bg


def flatten_for_review(img: Image.Image) -> Image.Image:
    """RGBA 叠在棋盘格上转 RGB，让视觉模型能看出透明问题（残留底色、毛边）。"""
    rgba = img.convert("RGBA")
    bg = checkerboard(rgba.width, rgba.height)
    bg.alpha_composite(rgba)
    return bg.convert("RGB")
