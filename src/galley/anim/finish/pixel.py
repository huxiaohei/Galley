"""像素后期（bold，默认）：在 HD 的对位上做出粗犷的像素画。

- 清晰缩小（``crisp_clusters`` + ``crisp_choice``）：每个输出像素的 4x4 子像素分成两个 OKLab 颜色簇，取
  占优的那个，边缘不会糊成中间色，细的深色线条和眼睛留得住；上一帧的簇在还占 30% 时保留（不在 50/50
  之间来回跳）。
- 提亮（``lift_frame``）：围绕休息姿势的平均亮度拉开亮度、放大色度。
- 一套 OKLab 调色板（给定的，或从这段学，再用 ``space_palette`` 把太近的颜色合并，每种材质留几个分得清的
  色阶），不抖动，时间迟滞（``palette.quantize_sequence``）。
- ``clean_lone_pixels``：孤立像素并进邻居，眼睛和高光这类特征除外；二值透明度（0.5）。
- ``add_outline``：轮廓外 1 像素描边，selective 用调色板里邻居颜色的暗档，dark 用最暗的颜色（hibit 也用它，
  fixed 模式画指定颜色）。

``--downscale box --contrast 1 --saturation 1 --outline none`` 就是朴素的 v1 像素后期（上游 game-opus55
pixelate.py 的移植）。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 pixel 模式。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from galley.anim.finish.common import CONTOUR, F32, U8, FinishError, bbox
from galley.image.pixel import hibit as fh
from galley.image.pixel import palette as fp

PIXEL_COLORS = 32           # pixel finish without a palette: a 45-90 px sprite reads as pixel art with 16-32 colours
PIXEL_ORPHANS = 1           # lone-pixel cleanup passes of the plain (v1) pixel finish (forge_palette.cleanup_orphans)
DOWNSCALES = ("crisp", "box")
OUTLINES = ("selective", "dark", "none")
SUPERSAMPLE = 4             # crisp downscale: 4x4 sub-pixels per output pixel (box-reduced from the source)
CRISP_ITERATIONS = 4        # Lloyd iterations of the two-cluster split per output pixel
DETAIL_GAP = 0.15           # OKLab L gap that makes the darker cluster a detail (a line, an eye, a seam) ...
DETAIL_SHARE = 0.35         # ... which then wins from 35% of the pixel's coverage instead of 50%
HOLD_SHARE = 0.30           # crisp hysteresis: the previous frame's cluster stays while it holds 30% of the pixel
HOLD_DELTA_E = 0.06         # ... and is within OKLab dE 0.06 of the previous choice
LIFT_CONTRAST = 1.10        # pixel lift: OKLab lightness spread around the rest pose's mean lightness
LIFT_SATURATION = 1.15      # pixel lift: OKLab chroma scale
SHADE_GAP = 0.04            # bold pixel finish: no two learned palette colours closer than this OKLab dE (flat
                            # colour clusters; k-means alone put 8 oranges 0.03 apart on the 2026-10-06 fox)
FEATURE_DELTA_L = 0.22      # a lone pixel this much lighter or darker than every 4-neighbour is a feature (kept)
PIXEL_CLEAN_PASSES = 2      # lone-pixel passes of the bold finish
OUTLINE_MAX_L = 0.34        # an outline colour is at most this light (OKLab L) ...
OUTLINE_DROP = 0.22         # ... and at least this much darker than the colour it outlines
PIXEL_MIN_REDUCTION = 4.0   # a pixel finish reducing less than 4x warns (pixel art wants 1/8 to 1/12)

PLAIN_METHOD = ("finish_frames pixel v1 (port of game-opus55 pixelate.py): the hd registration and box downscale, "
                "then one OKLab palette (given, or forge_palette.build_palette k-means++ on the finished frames), "
                "forge_palette.quantize_sequence with temporal hysteresis (index kept within the margin, opacity "
                "kept inside alpha 0.4-0.6), cleanup_orphans (1 pass) and cleanup_alpha per frame, binary alpha at "
                "0.5, no dither; flicker counted per frame pair against per-frame nearest quantizing")
BOLD_METHOD = ("finish_frames pixel v2 (bold): the hd registration; alpha from the box downscale (the hd silhouette); "
               "colour from a 4x4 supersampled box downscale split per output pixel into two OKLab clusters (4 Lloyd "
               "steps), the heavier cluster winning, a cluster 0.15 L darker from 35% (lines and eyes survive), the "
               "previous frame's cluster kept from 30% (no 50/50 flicker); OKLab lift (lightness spread around the "
               "rest pose's mean, chroma scale); one palette (given, or k-means++ on the lifted frames, then spaced: "
               "the closest pair of learned colours merged, usage-weighted, until no two are closer than the shade "
               "gap, OKLab dE 0.04 by default, the darkest, the lightest and reserved colours kept in place); "
               "forge_palette.quantize_sequence hysteresis and cleanup_alpha; lone pixels merged into their "
               "neighbours' majority unless 0.22 L lighter or darker than every neighbour (features kept), 2 passes; "
               "a 1 px outline outside the 4-connected silhouette in the palette's dark shade of the darkest "
               "neighbour (selective) or its darkest colour (dark); the target height includes the outline and the "
               "feet anchor moves to the outline's bottom edge; no dither, binary alpha at 0.5")
NOT_PROVEN = ("hysteresis follows file order: the seam pair of a loop window chosen later is not held",
              "the palette's fit to other clips of the cast (build one shared palette with palette build)")


# --------------------------------------------------------------------------- crisp downscale

@dataclass
class Clusters:
    """每个输出像素的两个 OKLab 颜色簇（清晰缩小）：两个中心，以及暗的那个占的份额。"""

    dark: F32        # (H, W, 3) OKLab
    light: F32       # (H, W, 3) OKLab
    share: F32       # (H, W) share of the pixel's coverage held by the dark cluster


def crisp_clusters(sub: U8, factor: int = SUPERSAMPLE) -> Clusters:
    """Split the factor x factor sub-pixels of every output pixel into two OKLab clusters (alpha-weighted
    Lloyd steps from the darkest and the lightest solid sub-pixel). Only the visible window is computed."""
    height, width = sub.shape[0] // factor, sub.shape[1] // factor
    dark = np.zeros((height, width, 3), np.float32)
    light = np.zeros((height, width, 3), np.float32)
    share = np.zeros((height, width), np.float32)
    box = bbox(sub[..., 3] > 0)
    if box is None:
        return Clusters(dark, light, share)
    x0, y0 = box[0] // factor, box[1] // factor
    x1, y1 = min(width, -(-box[2] // factor)), min(height, -(-box[3] // factor))
    window = sub[y0 * factor:y1 * factor, x0 * factor:x1 * factor]
    rows, columns = y1 - y0, x1 - x0
    blocks = window.reshape(rows, factor, columns, factor, 4).transpose(0, 2, 1, 3, 4).reshape(
        rows, columns, factor * factor, 4)
    weight = blocks[..., 3].astype(np.float64) / 255.0
    lab = fp.to_oklab(blocks[..., :3]).astype(np.float64)
    lightness = lab[..., 0]
    solid = weight >= 0.5
    any_solid = solid.any(-1, keepdims=True)
    usable = np.where(any_solid, solid, weight > 0)
    low = np.argmin(np.where(usable, lightness, np.inf), axis=-1)
    high = np.argmax(np.where(usable, lightness, -np.inf), axis=-1)

    def centre(index: NDArray[np.intp]) -> NDArray[np.float64]:
        picked: NDArray[np.float64] = np.take_along_axis(lab, index[..., None, None].repeat(3, -1), axis=-2)[..., 0, :]
        return picked

    first, second = centre(low), centre(high)
    first_weight = second_weight = np.zeros_like(weight)
    for _ in range(CRISP_ITERATIONS):
        to_first = ((lab - first[..., None, :]) ** 2).sum(-1)
        to_second = ((lab - second[..., None, :]) ** 2).sum(-1)
        second_weight = weight * (to_second < to_first)
        first_weight = weight - second_weight
        sums = first_weight.sum(-1), second_weight.sum(-1)
        first = np.where(sums[0][..., None] > 0, (lab * first_weight[..., None]).sum(-2)
                         / np.maximum(sums[0], 1e-12)[..., None], first)
        second = np.where(sums[1][..., None] > 0, (lab * second_weight[..., None]).sum(-2)
                          / np.maximum(sums[1], 1e-12)[..., None], second)
    s_first, s_second = first_weight.sum(-1), second_weight.sum(-1)
    swap = second[..., 0] < first[..., 0]
    dark[y0:y1, x0:x1] = np.where(swap[..., None], second, first)
    light[y0:y1, x0:x1] = np.where(swap[..., None], first, second)
    total = np.maximum(s_first + s_second, 1e-12)
    share[y0:y1, x0:x1] = np.where(swap, s_second, s_first) / total
    return Clusters(dark, light, share)


def crisp_choice(clusters: Clusters, previous: F32 | None) -> F32:
    """The OKLab colour of every output pixel: the heavier cluster; a darker cluster (DETAIL_GAP) from
    DETAIL_SHARE, so lines and eyes survive; and the previous frame's cluster while it holds HOLD_SHARE."""
    dark, light, share = clusters.dark, clusters.light, clusters.share
    gap = light[..., 0] - dark[..., 0]
    pick_dark = share >= np.where(gap > DETAIL_GAP, DETAIL_SHARE, 0.5)
    if previous is not None:
        to_dark = ((dark - previous) ** 2).sum(-1)
        to_light = ((light - previous) ** 2).sum(-1)
        limit = HOLD_DELTA_E ** 2
        hold_dark = (to_dark < limit) & (to_dark < to_light) & (share >= HOLD_SHARE)
        hold_light = (to_light < limit) & (to_light < to_dark) & (1.0 - share >= HOLD_SHARE)
        pick_dark = np.where(hold_dark, True, np.where(hold_light, False, pick_dark))
    return np.where(pick_dark[..., None], dark, light).astype(np.float32)


def crisp_frame(choice: F32, clean: U8) -> U8:
    """清晰缩小的一帧：颜色取簇的选择，透明度取 HD 缩小清理后的透明度（HD 的轮廓）。"""
    frame = np.zeros_like(clean)
    frame[..., :3] = fp.from_oklab(choice)
    frame[..., 3] = clean[..., 3]
    frame[frame[..., 3] == 0] = 0
    return frame


def lift_frame(frame: U8, contrast: float, saturation: float, pivot: float) -> U8:
    """直通透明度 RGBA 帧的 OKLab 提亮：亮度围绕 ``pivot`` 按 ``contrast`` 拉开，色度乘 ``saturation``
    （1, 1 是原样）；透明度和看不见的像素不动。"""
    if contrast == 1.0 and saturation == 1.0:
        return frame
    out = frame.copy()
    visible = frame[..., 3] > 0
    if not visible.any():
        return out
    lab = fp.to_oklab(frame[..., :3][visible]).astype(np.float64)
    lab[:, 0] = np.clip(pivot + (lab[:, 0] - pivot) * contrast, 0.0, 1.0)
    lab[:, 1:] *= saturation
    out[..., :3][visible] = fp.from_oklab(lab)
    return out


def lift_pivot(rest: U8) -> float:
    """提亮的支点：休息姿势那一帧实心像素（透明度 > 127）的平均 OKLab 亮度，没有实心像素时 0.5。"""
    solid = rest[..., 3] > CONTOUR
    return float(fp.to_oklab(rest[..., :3][solid])[:, 0].mean()) if solid.any() else 0.5


# --------------------------------------------------------------------------- the palette

def space_palette(pal: fp.Palette, frames: Sequence[U8], gap: float = SHADE_GAP) -> tuple[fp.Palette, int]:
    """``pal`` 里任意两个颜色的 OKLab 距离都不小于 ``gap``，以及合并掉了几个颜色。

    k-means spends its colours where the pixels are: a fur that fills half the sprite gets eight oranges 0.03
    apart, and at 4x those near-identical shades read as speckle instead of shading. The closest pair merges
    first, into its usage-weighted OKLab mean (usage: the opaque pixels of ``frames`` nearest to each colour),
    until every pair is at least ``gap`` apart, so each material keeps a few clearly distinct tones. Reserved
    colours never move (a learned colour close to one merges into it) and the darkest and the lightest colour
    keep their place (the outline and the highlights); untouched colours keep their exact RGB. Learned colours
    stay darkest first after the reserved ones, as build_palette orders them. A palette whose transparent index
    is a colour slot is returned unchanged."""
    count = len(pal)
    slot = pal.transparent_index
    if not gap > 0 or count < 3 or (slot is not None and slot < count):
        return pal, 0
    lab = pal.lab.astype(np.float64).copy()
    weights = np.full(count, 1e-6)
    opaque = [np.asarray(frame)[..., :3][np.asarray(frame)[..., 3] >= 128] for frame in frames]
    opaque = [part for part in opaque if len(part)]
    if opaque:
        weights += np.bincount(fp.nearest_index(np.concatenate(opaque), pal), minlength=count)[:count]
    fixed = np.array(pal.reserved, bool)
    alive = np.ones(count, bool)
    rgb: dict[int, tuple[int, ...]] = {i: tuple(int(v) for v in pal.colors[i]) for i in range(count)}
    merged = 0
    while alive.sum() > 2:
        index = np.flatnonzero(alive)
        sub = lab[index]
        distance = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(distance, np.inf)
        distance[np.ix_(fixed[index], fixed[index])] = np.inf     # two reserved colours never merge
        first, second = np.unravel_index(int(np.argmin(distance)), distance.shape)
        if not distance[first, second] < gap:
            break
        keep, drop = int(index[first]), int(index[second])
        extremes = {int(index[np.argmin(sub[:, 0])]), int(index[np.argmax(sub[:, 0])])}
        if fixed[drop] or (drop in extremes and not fixed[keep]):
            keep, drop = drop, keep
        if not (fixed[keep] or keep in extremes):
            mean = (lab[keep] * weights[keep] + lab[drop] * weights[drop]) / (weights[keep] + weights[drop])
            rgb[keep] = tuple(int(v) for v in fp.from_oklab(mean[None])[0])
            lab[keep] = fp.to_oklab(np.array([rgb[keep]], np.uint8))[0]   # measured as stored: 8-bit RGB
        weights[keep] += weights[drop]
        alive[drop] = False
        merged += 1
    if not merged:
        return pal, 0
    reserved = [i for i in range(count) if alive[i] and fixed[i]]
    learned = [i for i in range(count) if alive[i] and not fixed[i]]
    learned.sort(key=lambda i: (float(lab[i][0]), rgb[i]))
    colours: list[tuple[int, ...]] = [tuple(pal.colors[i]) for i in reserved]
    for i in learned:
        if rgb[i] not in colours:
            colours.append(rgb[i])
    kept = len(colours) - len(reserved)
    names: tuple[str | None, ...] = tuple(pal.names[i] for i in reserved) + (None,) * kept
    return pal.replace(colors=tuple(colours), names=names,
                       reserved=(True,) * len(reserved) + (False,) * kept,
                       source=f"{pal.source}; spaced to OKLab dE >= {gap:g} ({count - len(colours)} merged)"), \
        count - len(colours)


def learn_palette(frames: Sequence[U8], *, colors: int | None, reserve: Sequence[str], seed: int, clip_frames: int,
                  spaced_gap: float) -> tuple[fp.Palette, int]:
    """从这段（提亮后的 1 倍帧）学一套调色板：OKLab k-means++，``reserve`` 的颜色排在前面；``spaced_gap`` 大于 0
    时再用 ``space_palette`` 把太近的颜色合并（bold 后期）。返回调色板和合并掉的颜色数。"""
    count = PIXEL_COLORS if colors is None else int(colors)
    try:
        pal = fp.build_palette(list(frames), count, reserved=list(reserve) or None, seed=int(seed),
                               alpha_threshold=128)
    except fp.PaletteError as error:
        raise FinishError(str(error)) from None
    pal = pal.replace(source=f"finish_frames pixel: OKLab k-means++ of {clip_frames} finished frame(s), "
                             f"{count} colours, seed {int(seed)}")
    if spaced_gap:   # flat colour clusters: no near-identical shades (a given palette is kept as is)
        return space_palette(pal, frames, spaced_gap)
    return pal, 0


# --------------------------------------------------------------------------- cleanup and outline

def clean_lone_pixels(idx: fp.IndexMap, pal: fp.Palette, passes: int = PIXEL_CLEAN_PASSES
                      ) -> tuple[fp.IndexMap, int]:
    """孤立像素（四邻没有同序号的）改成邻居的多数序号（同 palette.cleanup_orphans），但特征除外：比每个四邻都
    亮或暗 FEATURE_DELTA_L 的像素（眼睛、高光）保留。透明像素从不改变，也不扩散。返回新图和改了几个像素。"""
    slot = pal.transparent_index
    lightness = np.full(256, np.nan)
    lightness[:len(pal)] = pal.lab[:, 0]
    data = np.array(idx, copy=True)
    height, width = data.shape
    fixed = 0
    for _ in range(int(passes)):
        padded = np.pad(data, 1, mode="edge")
        up, down = padded[0:height, 1:width + 1], padded[2:height + 2, 1:width + 1]
        left, right = padded[1:height + 1, 0:width], padded[1:height + 1, 2:width + 2]
        lonely = (up != data) & (down != data) & (left != data) & (right != data)
        majority = np.where((up == down) | (up == left) | (up == right), up,
                            np.where((down == left) | (down == right), down, np.where(left == right, left, data)))
        own = lightness[data]
        gaps = np.abs(np.stack([lightness[up], lightness[down], lightness[left], lightness[right]]) - own[None])
        gaps = np.where(np.isnan(gaps), np.inf, gaps)   # a transparent neighbour never vetoes a feature
        feature = gaps.min(axis=0) >= FEATURE_DELTA_L
        fix = lonely & (majority != data) & (majority != slot) & (data != slot) & ~feature
        fixed += int(fix.sum())
        data = np.where(fix, majority, data)
    return data, fixed


def outline_shades(pal: fp.Palette) -> NDArray[np.int64]:
    """每个调色板序号用哪个序号描边：同色相在调色板里的暗档（OKLab 亮度不超过 min(L - OUTLINE_DROP,
    OUTLINE_MAX_L)，离它 45% 的亮度、80% 的色度最近，色相按 3 倍计），没有时用最暗的颜色。透明序号映射到自己。"""
    lab = pal.lab.astype(np.float64)
    darkest = int(np.argmin(lab[:, 0]))
    table = np.full(256, darkest, np.int64)
    for index, (lightness, a, b) in enumerate(lab):
        limit = min(lightness - OUTLINE_DROP, OUTLINE_MAX_L)
        candidates = np.flatnonzero(lab[:, 0] <= limit)
        if candidates.size:
            target = np.array([min(0.45 * lightness, limit), 0.8 * a, 0.8 * b])
            distance = (((lab[candidates] - target) ** 2) * np.array([1.0, 3.0, 3.0])).sum(-1)
            table[index] = int(candidates[np.argmin(distance)])
    if pal.transparent_index is not None:
        table[pal.transparent_index] = pal.transparent_index
    return table


def add_outline(idx: fp.IndexMap, pal: fp.Palette, mode: str, shades: NDArray[np.int64] | None = None,
                fixed_index: int | None = None) -> tuple[fp.IndexMap, int]:
    """在贴着精灵（四邻接）的透明像素上画 1 像素描边：``selective`` 每个描边像素用它 8 个邻居里最暗那个的
    暗档（``outline_shades``），``dark`` 用调色板最暗的颜色，``fixed`` 用序号 ``fixed_index``（hibit 的描边色），
    ``none`` 不画。要求四周有 1 像素的透明边；返回新图和描边像素数。"""
    slot = pal.transparent_index
    if mode == "none":
        return idx, 0
    if slot is None:
        raise FinishError("an outline needs a palette with a transparent index")
    if mode == "fixed":
        if fixed_index is None:
            raise FinishError("a fixed outline needs the palette index of its colour")
        ring = fh.outline_ring(np.where(idx == slot, -1, idx.astype(np.int32)))
        out = idx.copy()
        out[ring] = fixed_index
        return out, int(ring.sum())
    height, width = idx.shape
    lightness = np.full(256, np.inf)
    lightness[:len(pal)] = pal.lab[:, 0]
    padded = np.pad(idx, 1, constant_values=slot)
    ring = np.zeros(idx.shape, bool)
    best = np.full(idx.shape, slot, idx.dtype)
    best_l = np.full(idx.shape, np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            if abs(dy) + abs(dx) == 1:
                ring |= neighbour != slot
            darker = lightness[neighbour] < best_l
            best = np.where(darker, neighbour, best)
            best_l = np.where(darker, lightness[neighbour], best_l)
    ring &= idx == slot
    out = idx.copy()
    if mode == "dark":
        out[ring] = int(np.argmin(pal.lab[:, 0]))
    else:
        table = outline_shades(pal) if shades is None else shades
        out[ring] = table[best[ring]].astype(idx.dtype)
    return out, int(ring.sum())
