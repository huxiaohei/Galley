"""拼图预览：把多张图按编号拼成一张总览图（批量挑图用）。"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

from galley.core.errors import InputError
from galley.core.pictures import checkerboard
from galley.image.alpha import fit_canvas


def contact_sheet(
    images: list[Image.Image], labels: list[str], cell: int = 256, cols: int = 4
) -> Image.Image:
    if not images:
        raise InputError("empty_images", "拼图预览需要至少一张图片")
    if len(labels) != len(images):
        raise InputError("label_mismatch", f"标签数量（{len(labels)}）与图片数量（{len(images)}）不一致")
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGBA", (cols * cell, rows * cell), (255, 255, 255, 255))
    font = ImageFont.load_default(size=max(12, cell // 10))
    for i, (im, label) in enumerate(zip(images, labels, strict=True)):
        x0, y0 = (i % cols) * cell, (i // cols) * cell
        tile = checkerboard(cell, cell)
        tile.alpha_composite(fit_canvas(im, (cell, cell)))
        d = ImageDraw.Draw(tile)
        text = str(label)
        _left, _top, r, b = d.textbbox((4, 4), text, font=font)
        d.rectangle([0, 0, r + 4, b + 4], fill=(0, 0, 0, 255))
        d.text((4, 4), text, fill=(255, 255, 255, 255), font=font)
        sheet.paste(tile, (x0, y0))
    return sheet
