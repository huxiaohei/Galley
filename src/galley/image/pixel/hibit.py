"""高位像素（hi-bit）收尾：把模型画的平涂图变成真正的像素画，做出 hi-bit 工作室的效果。

上游：shared/forge_hibit.py（agent-sprite-forge 0.7.0）。

模型画的是干净的平涂图（无描线、每种材质三个色阶），这里负责做出像素：

1. ``kmeans_palette``：每个角色（或每张背景板）从原图像素里学一套调色板，在按亮度加权的 RGB 上做
   k-means++；角色 14–18 色，背景板 12–16 色。种子固定时结果固定。
2. ``index_rgb`` + ``mode_downsample_blocks`` / ``mode_downsample``：每个原图（或超采样）像素取最近的
   调色板序号，再让每个输出像素取覆盖它那一格最多的序号（多数表决，从不混色）；覆盖率不到 ``coverage``
   的格子是透明的。给了上一帧的结果时，仍占这一格大部分的序号或不透明度会保留下来（迟滞）。
3. ``clean_isolated``：孤立的像素（四邻没有同色）改成邻居的多数色，对比强烈的（眼睛、高光）除外；
   脱离身体的 1 像素小岛去掉。
4. ``auto_outline_color``：描边颜色取自图本身——精灵的主要饱和色相，压得很暗。强制用某种颜色
   （比如工作室的招牌色）由调用方决定。
5. ``mode_filter3``（背景板）：3x3 多数滤波把碎点并进大色块（剪纸感）。
6. ``shade_maps``：每个调色板颜色在调色板内暗一档、亮一档的颜色，游戏可以据此打光、压暗、闪白而不增加颜色。

只依赖 numpy。序号图里 -1 表示透明。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA = "forge.hibit.v1"
RGB_WEIGHTS = np.sqrt(np.array([0.30, 0.59, 0.11], np.float32))
LUMA = np.array([0.30, 0.59, 0.11], np.float32)
CHARACTER_COLORS = 16
PLATE_COLORS = 14
COVERAGE = 0.45
HOLD_SHARE = 0.8          # a previous index is kept while it holds 80% of the winner's sub-pixels
COVERAGE_HOLD = 0.12      # a previously opaque cell stays opaque down to coverage - 0.12
KEEP_CONTRAST = 90.0      # weighted-RGB distance above which a lone pixel is a feature, not noise
TRANSPARENT = -1

type IndexMap = NDArray[np.int32]
type Colours = NDArray[np.uint8]


# --------------------------------------------------------------------------- colour helpers

def _srgb_to_linear(c: NDArray[np.float64]) -> NDArray[np.float64]:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: NDArray[np.float64]) -> NDArray[np.float64]:
    c = np.clip(c, 0.0, 1.0)
    out: NDArray[np.float64] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255.0
    return out


def to_oklab(rgb: Any) -> NDArray[np.float64]:
    """sRGB uint8 ``(..., 3)`` 转 OKLab，float64 ``(..., 3)``。"""
    lin = _srgb_to_linear(np.asarray(rgb, np.float64))
    lms = lin @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                          [0.5363325363, 0.6806995451, 0.2817188376],
                          [0.0514459929, 0.1073969566, 0.6299787005]])
    lms = np.cbrt(lms)
    out: NDArray[np.float64] = lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                                               [0.7936177850, -2.4285922050, 0.7827717662],
                                               [-0.0040720468, 0.4505937099, -0.8086757660]])
    return out


def from_oklab(lab: Any) -> Colours:
    """OKLab ``(..., 3)`` 转 sRGB uint8 ``(..., 3)``。"""
    lab = np.asarray(lab, np.float64)
    lms = lab @ np.array([[1.0, 1.0, 1.0],
                          [0.3963377774, -0.1055613458, -0.0894841775],
                          [0.2158037573, -0.0638541728, -1.2914855480]])
    lms = lms ** 3
    lin = lms @ np.array([[4.0767416621, -1.2684380046, -0.0041960863],
                          [-3.3077115913, 2.6097574011, -0.7034186147],
                          [0.2309699292, -0.3413193965, 1.7076147010]])
    return np.clip(np.round(_linear_to_srgb(lin)), 0, 255).astype(np.uint8)


def parse_hex(value: str) -> tuple[int, int, int]:
    """读 ``#RRGGBB`` 或 ``#RGB``，不合法时抛 ValueError。"""
    text = str(value).strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise ValueError(f"not a #RRGGBB colour: {value!r}")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def hex_of(rgb: Sequence[int] | NDArray[Any]) -> str:
    """``(r, g, b)`` 转 ``#rrggbb``（小写）。"""
    r, g, b = (int(v) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


# --------------------------------------------------------------------------- palette

def _assign(points: NDArray[np.float32], centres: NDArray[np.float32], chunk: int = 131072) -> IndexMap:
    out = np.empty(len(points), np.int32)
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        out[start:start + chunk] = np.argmin(((block[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
    return out


def kmeans_palette(pixels: Any, k: int, *, seed: int = 0, sample: int = 60000, iters: int = 12) -> Colours:
    """从 ``pixels``（任意 ``(..., 3)`` uint8 的不透明颜色）学一套 ``(n, 3)`` uint8 调色板，按亮度从暗到亮排。

    在按亮度加权的 RGB 上先 k-means++ 选初值，再做 Lloyd 迭代：hi-bit 工作室的做法。
    颜色种类少于 ``k`` 时不会多出颜色。没有像素或 ``k`` 不在 1..254 时抛 ValueError。
    """
    points = np.asarray(pixels, np.float32).reshape(-1, 3)
    if len(points) == 0:
        raise ValueError("no opaque pixels to build a palette from")
    if not 1 <= int(k) <= 254:
        raise ValueError("k must be 1..254")
    rng = np.random.default_rng(int(seed))
    weighted = points * RGB_WEIGHTS
    if len(weighted) > sample:
        weighted = weighted[rng.choice(len(weighted), size=sample, replace=False)]
    distinct = np.unique(np.round(weighted, 2), axis=0)
    k = int(min(k, len(distinct)))
    picked = [weighted[rng.integers(len(weighted))]]
    nearest = ((weighted - picked[0]) ** 2).sum(1)
    for _ in range(k - 1):
        total = float(nearest.sum())
        pick = rng.choice(len(weighted), p=nearest / total) if total > 0 else int(rng.integers(len(weighted)))
        picked.append(weighted[pick])
        nearest = np.minimum(nearest, ((weighted - weighted[pick]) ** 2).sum(1))
    centres = np.array(picked, np.float32)
    for _ in range(int(iters)):
        labels = _assign(weighted, centres)
        for j in range(k):
            members = weighted[labels == j]
            if len(members):
                centres[j] = members.mean(0)
    palette = np.clip(np.round(centres / RGB_WEIGHTS), 0, 255).astype(np.uint8)
    palette = np.unique(palette, axis=0)
    return palette[np.argsort(palette.astype(np.float32) @ LUMA, kind="stable")]


def index_rgb(rgb: Any, palette: Any) -> IndexMap:
    """``rgb``（``(..., 3)``）每个像素最近的调色板序号（按亮度加权的 RGB 距离）。"""
    rgb = np.asarray(rgb)
    flat = rgb.reshape(-1, 3).astype(np.float32) * RGB_WEIGHTS
    centres = np.asarray(palette, np.float32).reshape(-1, 3) * RGB_WEIGHTS
    return _assign(flat, centres).reshape(rgb.shape[:-1])


def index_rgba(rgba: Any, palette: Any, alpha_threshold: int = 128) -> IndexMap:
    """RGBA 图的序号图：透明度低于阈值的像素是 -1。"""
    rgba = np.asarray(rgba)
    out = np.full(rgba.shape[:2], TRANSPARENT, np.int32)
    solid = rgba[..., 3] >= alpha_threshold
    if solid.any():
        out[solid] = index_rgb(rgba[..., :3][solid], palette)
    return out


def usage_counts(idx: NDArray[np.integer[Any]], colors: int) -> NDArray[np.intp]:
    """序号图里每个调色板颜色用了多少像素（长度 ``colors``）。"""
    used = idx[idx >= 0]
    return np.bincount(used.ravel(), minlength=colors)[:colors]


# --------------------------------------------------------------------------- downsample

def mode_downsample_blocks(sub: NDArray[np.integer[Any]], factor: int, colors: int, *, coverage: float = COVERAGE,
                           previous: NDArray[np.integer[Any]] | None = None, hold: float = HOLD_SHARE,
                           coverage_hold: float = COVERAGE_HOLD) -> IndexMap:
    """整数倍的多数表决缩小。

    ``sub`` 是每个输出像素恰好 ``factor`` x ``factor`` 个子像素的序号图（-1 透明）。每个输出像素取覆盖它那格
    最多的序号；覆盖率低于 ``coverage`` 的格子透明。给了 ``previous``（上一帧的输出）时：上一帧的序号只要还有
    胜出者 ``hold`` 倍的票数就保留；上一帧不透明的格子覆盖率降到 ``coverage - coverage_hold`` 之前仍不透明。
    这就是防止闪烁的迟滞。
    """
    f = int(factor)
    height, width = sub.shape[0] // f, sub.shape[1] // f
    blocks = sub[:height * f, :width * f].reshape(height, f, width, f).transpose(0, 2, 1, 3).reshape(-1, f * f)
    solid = blocks >= 0
    cover = solid.mean(1)
    cell = np.repeat(np.arange(height * width, dtype=np.int64), f * f).reshape(-1, f * f)
    counts = np.bincount((cell[solid] * colors + blocks[solid]).ravel(),
                         minlength=height * width * colors).reshape(height * width, colors)
    best = counts.argmax(1)
    best_n = counts.max(1)
    alive = cover >= coverage
    if previous is not None:
        prev = np.asarray(previous).reshape(-1)
        was = prev >= 0
        prev_n = np.where(was, counts[np.arange(height * width), np.clip(prev, 0, colors - 1)], 0)
        keep = was & (prev_n > 0) & (prev_n >= hold * best_n)
        best = np.where(keep, prev, best)
        alive = alive | (was & (cover >= coverage - coverage_hold) & (best_n > 0))
    return np.where(alive, best, TRANSPARENT).reshape(height, width).astype(np.int32)


def mode_downsample(idx: NDArray[np.integer[Any]], out_h: int, out_w: int, colors: int, *,
                    coverage: float = COVERAGE) -> IndexMap:
    """任意比例的多数表决缩小：把全尺寸序号图（-1 透明）缩成 ``out_h`` x ``out_w``。"""
    height, width = idx.shape
    by = (np.arange(height) * out_h // height)[:, None]
    bx = (np.arange(width) * out_w // width)[None, :]
    block = (by * out_w + bx).astype(np.int64)
    cells = out_h * out_w
    solid = idx >= 0
    counts = np.bincount((block[solid] * colors + idx[solid]).ravel(), minlength=cells * colors).reshape(cells, colors)
    area = np.bincount(block.ravel(), minlength=cells)
    cover = counts.sum(1) / np.maximum(area, 1)
    out = counts.argmax(1)
    return np.where(cover >= coverage, out, TRANSPARENT).reshape(out_h, out_w).astype(np.int32)


# --------------------------------------------------------------------------- cleanup and filters

def _shift(mask: NDArray[np.bool_], dx: int, dy: int) -> NDArray[np.bool_]:
    out = np.zeros_like(mask)
    height, width = mask.shape
    out[max(dy, 0):height + min(dy, 0), max(dx, 0):width + min(dx, 0)] = \
        mask[max(-dy, 0):height + min(-dy, 0), max(-dx, 0):width + min(-dx, 0)]
    return out


def dilate4(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """四邻膨胀一圈。"""
    return mask | _shift(mask, 1, 0) | _shift(mask, -1, 0) | _shift(mask, 0, 1) | _shift(mask, 0, -1)


def erode4(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """四邻腐蚀一圈。"""
    return mask & _shift(mask, 1, 0) & _shift(mask, -1, 0) & _shift(mask, 0, 1) & _shift(mask, 0, -1)


def clean_isolated(idx: NDArray[np.integer[Any]], palette: Any | None = None, *, passes: int = 2,
                   keep_contrast: float = KEEP_CONTRAST, drop_islands: bool = True) -> IndexMap:
    """清理孤立像素。

    身体内部的孤立像素改成四邻的多数色，但和它对比超过 ``keep_contrast`` 的保留（眼睛、反光）；
    ``drop_islands`` 时脱离身体的 1 像素小岛变透明。
    """
    data = np.array(idx, np.int32, copy=True)
    pal = None if palette is None else np.asarray(palette, np.float32) * RGB_WEIGHTS
    for _ in range(int(passes)):
        padded = np.pad(data, 1, mode="edge")
        nb = np.stack([padded[1:-1, 2:], padded[1:-1, :-2], padded[2:, 1:-1], padded[:-2, 1:-1]])
        agree = np.stack([(nb == nb[j]).sum(0) for j in range(4)])
        best = np.take_along_axis(nb, agree.argmax(0)[None], 0)[0]
        solid = data >= 0
        lone = solid & erode4(solid) & ~np.any(nb == data, axis=0) & (agree.max(0) >= 2) & (best >= 0)
        if pal is not None:
            gap = np.sqrt(((pal[np.clip(data, 0, None)] - pal[np.clip(best, 0, None)]) ** 2).sum(-1))
            lone &= gap < keep_contrast
        data = np.where(lone, best, data)
    if drop_islands:
        solid = data >= 0
        island = solid & ~(_shift(solid, 1, 0) | _shift(solid, -1, 0) | _shift(solid, 0, 1) | _shift(solid, 0, -1))
        data[island] = TRANSPARENT
    return data


def mode_filter3(idx: NDArray[np.integer[Any]], colors: int, passes: int = 1) -> IndexMap:
    """3x3 多数滤波（背景板用）：碎点并进周围的大色块；票数打平时保留原色。"""
    data = np.array(idx, np.int32, copy=True)
    height, width = data.shape
    for _ in range(int(passes)):
        padded = np.pad(data, 1, mode="edge")
        nb = np.stack([padded[dy:dy + height, dx:dx + width] for dy in range(3) for dx in range(3)])
        counts = np.stack([(nb == c).sum(0) for c in range(colors)])
        own = np.take_along_axis(counts, np.clip(data, 0, None)[None], 0)[0]
        data = np.where((data >= 0) & (own < counts.max(0)), counts.argmax(0), data)
    return data


# --------------------------------------------------------------------------- outline and lighting

def auto_outline_color(palette: Any, counts: Any | None = None, *, lightness: float = 0.22) -> tuple[int, int, int]:
    """从图里取描边颜色。

    取精灵的主要饱和色相（像素数乘彩度，12 个色相扇区里最重的那个），压得很暗、适度饱和。
    精灵里没有饱和色时给一个偏冷的近黑色。
    """
    pal = np.asarray(palette, np.uint8).reshape(-1, 3)
    weights = np.ones(len(pal)) if counts is None else np.asarray(counts, np.float64)[:len(pal)]
    lab = to_oklab(pal)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.arctan2(lab[:, 2], lab[:, 1])
    usable = (chroma > 0.035) & (lab[:, 0] > 0.25) & (lab[:, 0] < 0.95)
    weight = np.where(usable, weights * chroma, 0.0)
    if weight.sum() <= 0:
        hue_c, chroma_c = math.radians(270.0), 0.04
    else:
        sector = np.floor((hue + math.pi) / (2 * math.pi) * 12).astype(int) % 12
        totals = np.bincount(sector, weights=weight, minlength=12)
        best = int(totals.argmax())
        member = (sector == best) & (weight > 0)
        w = weight[member]
        hue_c = math.atan2(float((np.sin(hue[member]) * w).sum()), float((np.cos(hue[member]) * w).sum()))
        chroma_c = float((chroma[member] * w).sum() / w.sum())
    c = float(np.clip(0.55 * chroma_c, 0.035, 0.085))
    rgb = from_oklab(np.array([lightness, c * math.cos(hue_c), c * math.sin(hue_c)]))
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def outline_ring(idx: NDArray[np.integer[Any]]) -> NDArray[np.bool_]:
    """和精灵四邻相接的透明像素（要完整，图的四周需要留 1 像素透明边）。"""
    solid = idx >= 0
    return dilate4(solid) & ~solid


def shade_maps(palette: Any, *, k_dark: float = 0.68, k_light: float = 0.3, max_dist: float = 70.0
               ) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """每个颜色在调色板内暗一档和亮一档的颜色序号。

    在比它暗（亮）至少 8 个亮度单位的颜色里，取离"它压暗（提亮）后的颜色"最近的那个；
    不够近（超过 ``max_dist``）时就是它自己。
    """
    p = np.asarray(palette, np.float64).reshape(-1, 3)
    luma = p @ LUMA.astype(np.float64)

    def pick(target: NDArray[np.float64], ok: NDArray[np.bool_]) -> NDArray[np.int32]:
        dist = ((p[None, :, :] - target[:, None, :]) ** 2).sum(-1)
        dist[~ok] = np.inf
        return np.where(dist.min(1) <= max_dist ** 2, dist.argmin(1), np.arange(len(p))).astype(np.int32)

    dark = pick(p * k_dark, luma[None, :] < luma[:, None] - 8)
    light = pick(p + (255 - p) * k_light, luma[None, :] > luma[:, None] + 8)
    return dark, light


def render(idx: NDArray[np.integer[Any]], palette: Any) -> Colours:
    """序号图转 RGBA uint8（透明度只有 0 和 255）。"""
    pal = np.asarray(palette, np.uint8).reshape(-1, 3)
    out = np.zeros((*idx.shape, 4), np.uint8)
    solid = idx >= 0
    out[solid, :3] = pal[idx[solid]]
    out[solid, 3] = 255
    return out


# --------------------------------------------------------------------------- whole images

def pixelize_rgba(rgba: Any, out_h: int, *, colors: int = CHARACTER_COLORS, coverage: float = COVERAGE,
                  palette: Any | None = None, seed: int = 0, outline: str | None = "auto",
                  alpha_threshold: int = 128) -> tuple[IndexMap, Colours, dict[str, Any]]:
    """把一张抠好的静态图（主形象、道具、图标）做成 ``out_h`` 像素高（含描边）的像素画。

    返回 ``(序号图, 调色板, 信息)``。``outline`` 是 "auto"、"none" 或一个 ``#RRGGBB`` 颜色。
    图里没有不透明像素或 ``out_h`` 太小时抛 ValueError。
    """
    rgba = np.asarray(rgba, np.uint8)
    solid = rgba[..., 3] >= alpha_threshold
    if not solid.any():
        raise ValueError("the image has no opaque pixels")
    ys, xs = np.nonzero(solid)
    crop = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pad = 0 if outline in (None, "none") else 1
    body_h = int(out_h) - 2 * pad
    if body_h < 4:
        raise ValueError("out_h is too small")
    pal = kmeans_palette(crop[..., :3][crop[..., 3] >= alpha_threshold], colors, seed=seed) if palette is None \
        else np.asarray(palette, np.uint8).reshape(-1, 3)
    full = index_rgba(crop, pal, alpha_threshold)
    out_w = max(1, round(crop.shape[1] * body_h / crop.shape[0]))
    small = clean_isolated(mode_downsample(full, body_h, out_w, len(pal), coverage=coverage), pal)
    info: dict[str, Any] = {"colors": len(pal), "outline": None}
    if pad and outline is not None:
        small = np.pad(small, 1, constant_values=TRANSPARENT)
        colour = auto_outline_color(pal, usage_counts(small, len(pal))) if outline == "auto" else parse_hex(outline)
        pal = np.vstack([pal, np.array([colour], np.uint8)])
        ring = outline_ring(small)
        small = np.where(ring, len(pal) - 1, small)
        info["outline"] = {"mode": outline, "color": hex_of(colour), "index": len(pal) - 1}
    return small, pal, info


def plate_crop(width: int, height: int, out_w: int, out_h: int, x_frac: float = 0.5,
               y_frac: float = 0.5) -> tuple[int, int, int, int]:
    """在 ``width`` x ``height`` 的画里取 ``out_w:out_h`` 比例的最大窗口，返回 ``(x0, y0, x1, y1)``。

    有富余的那个方向按 ``x_frac`` / ``y_frac`` 定位（0 靠左 / 上，1 靠右 / 下）。
    """
    crop_h = round(width * out_h / out_w)
    if crop_h <= height:
        y0 = round((height - crop_h) * float(y_frac))
        return 0, y0, width, y0 + crop_h
    crop_w = min(width, round(height * out_w / out_h))
    x0 = round((width - crop_w) * float(x_frac))
    return x0, 0, x0 + crop_w, height


def pixelize_plate(rgb: Any, out_w: int, out_h: int, *, colors: int = PLATE_COLORS, y_frac: float = 0.5,
                   smooth: int = 1, seed: int = 0, x_frac: float = 0.5,
                   palette: Any | None = None) -> tuple[IndexMap, Colours]:
    """把一张背景板做成 ``out_h`` x ``out_w`` 的像素画，返回 ``(序号图, 调色板)``。

    先按画布比例裁剪（``plate_crop``），学调色板（或用给定的 ``palette``），多数表决缩小，清孤立像素，
    再做 ``smooth`` 遍 3x3 多数滤波。
    """
    rgb = np.asarray(rgb, np.uint8)[..., :3]
    x0, y0, x1, y1 = plate_crop(rgb.shape[1], rgb.shape[0], out_w, out_h, x_frac, y_frac)
    rgb = rgb[y0:y1, x0:x1]
    pal = kmeans_palette(rgb, colors, seed=seed) if palette is None \
        else np.asarray(palette, np.uint8).reshape(-1, 3)
    full = index_rgb(rgb, pal)
    small = mode_downsample(full, int(out_h), int(out_w), len(pal), coverage=0.0)
    small = clean_isolated(small, pal, drop_islands=False)
    return mode_filter3(small, len(pal), smooth), pal
