"""HD 后期（默认）：按休息姿势定一个缩放比例，在钉住锚点的网格上做预乘透明度的盒式（面积）缩小，再清理
透明度。从不用最近邻，从不放大。像素和 hibit 后期也用这里的网格和缩小（"hd 的对位"）。

- ``full_grid``：输出网格，源图的锚点（脚底线上的站位中点，或质心）正好落在网格的锚点上；
- ``supersampled``：同一网格的 n x n 子像素版本（像素后期的清晰缩小、hibit 的多数决都在它上面做）；
- ``reduce_frame``：一帧在网格上的盒式缩小（``raster.resample_rgba``）；
- ``clean_frame``：``raster.alpha_hygiene`` 清掉缩小后的透明度残渣；
- ``size_qa``：HD 每个尺寸的质检数字（闪烁、去掉的零星点、清理统计）。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 hd 模式。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from galley.anim.finish.common import HYGIENE_FLOOR, U8, Box, ceil_px, flicker
from galley.image import raster

METHOD = ("finish_frames hd v1: one scale per clip from the rest pose (target height / rest height at the 50% "
          "alpha contour, rows with >= 6 px; or scale-ref x sqrt(rest-area ratio) clamped to +-3%), "
          "raster.resample_rgba box (area) on premultiplied float channels with the output grid pinned to the "
          "anchor (stance midpoint on the feet line, or the alpha centroid), raster.alpha_hygiene(both, floor "
          "4), canvas = union of alpha > 4 plus 1 px; never nearest, never an upscale; display sizes re-derived "
          "from the source frames")
NOT_PROVEN = "engine blending: draw with premultiplied alpha (RGB under alpha 0 is zeroed)"
HYGIENE_KEYS = ("floor_px", "detached_px", "detached_components")


@dataclass(frozen=True)
class Grid:
    """一个显示尺寸的输出网格：钉住位置，让源图锚点正好落在 ``anchor`` 上。"""

    factor: float
    scale: float
    size: tuple[int, int]           # full canvas covering the whole source frame
    anchor: tuple[int, int]


def full_grid(source_size: Sequence[int], anchor_src: Sequence[float], scale: float, factor: float) -> Grid:
    """pixelate.py's canvas rule (ax = ceil((fx - x0) * sc) + 1, ...) over the whole source frame; the
    finished canvas is cropped from it later, so every frame shares one grid phase."""
    fx, fy = anchor_src
    width, height = source_size
    ax, ay = ceil_px(fx * scale) + 1, ceil_px(fy * scale) + 1
    return Grid(factor, scale, (ax + max(0, ceil_px((width - fx) * scale)) + 1,
                                ay + max(0, ceil_px((height - fy) * scale)) + 1), (ax, ay))


def supersampled(grid: Grid, factor: int) -> Grid:
    """``grid`` with factor x factor sub-pixels per output pixel, pinned to the same anchor: output pixel
    (x, y) covers exactly the sub-pixels [x*f, (x+1)*f) x [y*f, (y+1)*f)."""
    return Grid(grid.factor, grid.scale * factor, (grid.size[0] * factor, grid.size[1] * factor),
                (grid.anchor[0] * factor, grid.anchor[1] * factor))


def reduce_frame(pixels: U8, box: Box | None, anchor_src: Sequence[float], grid: Grid) -> U8:
    """One source frame on ``grid``: raster.resample_rgba box (area) on premultiplied channels, the
    source anchor landing exactly on the grid anchor. The frame is first cut to ``box`` (its visible
    pixels) with the anchor shifted by the same whole pixels, which resample_rgba guarantees gives
    byte-identical output for less work."""
    if box is None:
        return np.zeros((grid.size[1], grid.size[0], 4), np.uint8)
    x0, y0, x1, y1 = box
    return np.asarray(raster.resample_rgba(pixels[y0:y1, x0:x1], grid.scale, "box",
                                           anchor_src=(anchor_src[0] - x0, anchor_src[1] - y0),
                                           anchor_dst=grid.anchor, out_size=grid.size), np.uint8)


def clean_frame(reduced: U8) -> tuple[U8, dict[str, Any]]:
    """缩小后的一帧过 ``raster.alpha_hygiene``（both，floor 4），返回干净的帧和清理统计。"""
    image, report = raster.alpha_hygiene(reduced, mode="both", floor=HYGIENE_FLOOR)
    return np.asarray(image, np.uint8), report


def size_qa(cleaned: Sequence[U8], small: Sequence[U8], hygiene: dict[str, int], *, loop: bool) -> dict[str, Any]:
    """HD 一个尺寸的质检：透明度轮廓的闪烁（对照缩小后未清理的帧判断"没动"）、去掉的零星点、清理统计。"""
    return {"flicker": flicker([frame[..., 3] for frame in cleaned], small, transparent=None, loop=loop),
            "specksRemoved": hygiene["detached_px"],
            "hygiene": {**hygiene, "mode": "both", "floor": HYGIENE_FLOOR}}
