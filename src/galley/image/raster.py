"""动画算法共用的像素工具：读写图片、连通块、透明度清理、对位点和格子、预乘重采样、帧时长和接缝度量。

- 读写：`load_rgba` 把各种 PNG（调色板、低位深、灰度、16 位、CMYK）读成 8 位直通透明度的 RGBA，
  并给出来源信息；`save_png` 写确定性的 PNG（不带元数据，透明处 RGB 清零）。
- 掩码：`subject_mask` / `subject_bbox`（透明度大于阈值算主体）、`label_components` /
  `connected_components`（默认 8 连通）、`dilate_square`、`distance_to`、`merge_rects`。
- `alpha_hygiene`：去掉模型生成的透明度噪点（极淡的雾、离主体太远的淡色孤岛），可见的画面一个像素不动。
- 对位和格子：`ground_row`、`anchor_from_mask`、`rounded_grid_boxes`、`pad_to_grid`、`ownership_slice`
  （切序列图时不切断主体：每个连通块整块归它像素最多的那一格）。
- `resample_rgba`：在预乘的浮点通道上缩放，不会出现暗边或亮边；`nearest` 只接受整数倍。
- 时间和接缝：`frame_durations`、`rational_fps`、`transition_mae`、`seam_report`、`edge_seam_report`。

约定：
- 像素坐标是连续的：第 i 列覆盖 `[i, i + 1)`；框是 `(x0, y0, x1, y1)`，`x1`/`y1` 不含。
- 透明度大于阈值的像素算主体；阈值 0 就是旧的"透明度 > 0"。
- 取整一律一半往上进（`floor(x + 0.5)`），不用银行家舍入。
- 图片是 8 位直通透明度 RGBA；写出的 PNG 在透明度为 0 处 RGB 清零。

装了 scipy 时连通块用 scipy.ndimage；没装或设了 `FORGE_CORE_NO_SCIPY=1` 时用一个向量化的 numpy
游程并查集，标号完全一样。

上游：agent-sprite-forge 0.7.0 的 shared/forge_core.py（像素的那一半；和图片无关的文件工具在
`galley.core.files`）。
"""

from __future__ import annotations

import importlib
import io
import itertools
import math
import operator
import os
import re
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from galley.core import files

UPSTREAM_VERSION = "0.7.0"  # the integrated release; QA envelopes record it as tool.version (D29)
UPSTREAM_CORE_API = "1.1"  # forge_core's API version, recorded in package provenance (libraries.forge_core)
ALPHA_GEOMETRY_THRESHOLD = 16
BODY_ALPHA_THRESHOLD = 32

HYGIENE_MODES = ("none", "floor", "detached", "both")
ANCHOR_MODES = ("feet", "stance", "bbox", "centroid", "center")
RESAMPLERS = ("box", "lanczos", "nearest")
ASPECT_POLICIES = ("expand", "fixed-height", "fixed-width")
HAZE_POLICIES = ("keep", "drop")
EDGE_SEAM_VERDICTS = ("continuous", "seam", "duplicate_edge", "flat", "too_small")
EDGE_SEAM_DEFECTS = ("seam", "duplicate_edge")  # the verdicts a seam gate fails; flat and too_small are not seams
EDGE_SEAM_NOMINAL_RATIO = 1.25  # verdict gate when the caller sets none (B11's NOMINAL_SEAM_RATIO)

type UInt8Array = npt.NDArray[np.uint8]
type BoolArray = npt.NDArray[np.bool_]
type FloatArray = npt.NDArray[np.float64]
type ImageInput = Image.Image | npt.ArrayLike
"""Pillow 图片或数组（RGBA/RGB/LA 或单通道的透明度、掩码）。"""
type Box = tuple[int, int, int, int]


# --------------------------------------------------------------------------- 读写图片

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SIXTEEN_BIT_GREY = ("I;16", "I;16B", "I;16L", "I;16N")
_MODE_BITS = {"1": 1, "I;16": 16, "I;16B": 16, "I;16L": 16, "I;16N": 16, "I": 32, "F": 32}


def _png_bit_depth(raw: bytes) -> int | None:
    if len(raw) >= 26 and raw[:8] == _PNG_SIGNATURE and raw[12:16] == b"IHDR":
        return raw[24]
    return None


def _to_rgba8(image: Image.Image, bit_depth: int) -> tuple[Image.Image, str]:
    """Convert a loaded frame to 8-bit RGBA and describe the conversion."""
    mode = image.mode
    transparency = image.info.get("transparency")
    if mode in _SIXTEEN_BIT_GREY or (mode == "I" and bit_depth == 16):
        values = np.asarray(image).astype(np.int64)
        grey = (values >> 8).astype(np.uint8)
        alpha = np.full(grey.shape, 255, np.uint8)
        note = f"{mode} 16-bit grey -> RGBA (>> 8)"
        if isinstance(transparency, int):
            alpha[values == transparency] = 0
            note += " + tRNS"
        return Image.fromarray(np.dstack([grey, grey, grey, alpha])), note
    if mode in ("I", "F"):
        raise ValueError(f"Unsupported {bit_depth}-bit {mode} image; export an 8- or 16-bit PNG.")
    decoder_shift = " (16-bit samples >> 8 by the decoder)" if bit_depth == 16 else ""
    if mode == "RGBA":
        return image.copy(), ("none" if not decoder_shift else "RGBA" + decoder_shift)
    note = mode if bit_depth >= 8 or mode == "1" else f"{mode} ({bit_depth}-bit)"
    if transparency is not None:
        note += "+tRNS"
    if mode == "CMYK":
        return image.convert("RGB").convert("RGBA"), "CMYK -> RGB (naive, ICC ignored) -> RGBA"
    return image.convert("RGBA"), f"{note} -> RGBA{decoder_shift}"


def load_rgba(path: files.StrPath, *, allow_animated: bool = False) -> tuple[Image.Image, dict[str, Any]]:
    """读一张静态图，转成 8 位直通透明度的 RGBA，并给出来源信息（S16, S23, MAP-19）。

    接受 RGB(A)、带 tRNS 的调色板 PNG（含 1/2/4 位）、P/PA、L/LA、1 位、16 位灰度（取高字节 `>> 8`）、
    16 位 RGB(A)（Pillow 解码时取高字节）和 CMYK（粗略转换）。动图抛 ValueError，`allow_animated`
    时读第 0 帧。透明度为 0 处的 RGB 原样保留；忽略 EXIF 方向和 ICC。

    来源信息有 `path`、`sha256`、`bytes`、`format`、`source_mode`、`bit_depth`、`size`、`frames`
    和 `conversion`。
    """
    path = Path(path)
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as source:
        frames = int(getattr(source, "n_frames", 1))
        if frames > 1 and not allow_animated:
            raise ValueError(f"Input is animated ({frames} frames); export a single still frame: {path}")
        source.load()
        bit_depth = _png_bit_depth(raw) or _MODE_BITS.get(source.mode, 8)
        image, conversion = _to_rgba8(source, bit_depth)
        info = {
            "path": path.resolve().as_posix(),
            "sha256": files.sha256_bytes(raw),
            "bytes": len(raw),
            "format": source.format,
            "source_mode": source.mode,
            "bit_depth": int(bit_depth),
            "size": list(image.size),
            "frames": frames,
            "conversion": conversion if frames == 1 else f"{conversion}; frame 0 of {frames}",
        }
    return image, info


def save_png(img: Image.Image | npt.NDArray[Any], path: files.StrPath, *, zero_transparent_rgb: bool = True) -> None:
    """确定性地写 8 位 RGBA、RGB、LA 或 L 的 PNG，不带元数据块。

    只写 IHDR、IDAT、IEND（不带来源图的文字、时间、ICC、EXIF）。透明度为 0 处的 RGB 清零，除非
    `zero_transparent_rgb` 为 False。这里不写索引色 PNG。
    """
    image = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    if image.mode not in ("RGBA", "RGB", "LA", "L"):
        raise ValueError(f"save_png writes 8-bit RGBA, RGB, LA or L images; got mode {image.mode}.")
    if zero_transparent_rgb and image.mode in ("RGBA", "LA"):
        pixels = np.array(image)
        pixels[pixels[..., -1] == 0] = 0
        clean = Image.fromarray(pixels)
    else:
        clean = Image.frombytes(image.mode, image.size, image.tobytes())
    buffer = io.BytesIO()
    clean.save(buffer, format="PNG", optimize=False, compress_level=6)
    Path(path).write_bytes(buffer.getvalue())


# --------------------------------------------------------------------------- 掩码和连通块

def _scipy_ndimage() -> ModuleType | None:
    """scipy.ndimage, or None when scipy is missing or FORGE_CORE_NO_SCIPY forces the numpy fallback."""
    if os.environ.get("FORGE_CORE_NO_SCIPY", "") not in ("", "0"):
        return None
    try:
        return importlib.import_module("scipy.ndimage")
    except ImportError:
        return None


def _alpha_plane(source: ImageInput) -> npt.NDArray[Any]:
    """2-D alpha (or mask) plane of an Image or array; images without alpha count as opaque."""
    if isinstance(source, Image.Image):
        if source.mode in ("L", "1"):
            return np.asarray(source)
        if "A" not in source.getbands():
            source = source.convert("RGBA")
        return np.asarray(source.getchannel("A"))
    array = np.asarray(source)
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[2] in (2, 4):
        return array[..., -1]
    if array.ndim == 3 and array.shape[2] == 3:
        return np.full(array.shape[:2], 255, np.uint8)
    raise ValueError(f"Expected an alpha plane, a mask or an RGBA image; got shape {array.shape}.")


def _as_mask(mask: ImageInput) -> BoolArray:
    plane = _alpha_plane(mask)
    return plane if plane.dtype == bool else plane > 0


def _mask_bbox(mask: BoolArray) -> Box | None:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def subject_mask(alpha: ImageInput, threshold: int = ALPHA_GEOMETRY_THRESHOLD) -> BoolArray:
    """算几何时算主体的像素：`alpha > threshold`（S01）。传入布尔掩码时原样（复制）返回。"""
    plane = _alpha_plane(alpha)
    return plane.copy() if plane.dtype == bool else plane > threshold


def subject_bbox(alpha: ImageInput, threshold: int = ALPHA_GEOMETRY_THRESHOLD) -> Box | None:
    """subject_mask(alpha, threshold) 的外框 `(x0, y0, x1, y1)`；没有主体时返回 None。"""
    return _mask_bbox(subject_mask(alpha, threshold))


def _hook_and_compress(count: int, first: npt.NDArray[np.int64],
                       second: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Union-find over ``count`` nodes and edges first[i]-second[i], fully vectorised.

    Each round hooks every root to the smallest root it touches, then
    pointer-jumps until each node points at its root. A root never moves to a
    larger index, so every component ends rooted at its smallest node.
    """
    parent = np.arange(count, dtype=np.int64)
    while first.size:
        root_a, root_b = parent[first], parent[second]
        active = root_a != root_b
        if not active.any():
            break
        first, second = first[active], second[active]
        low = np.minimum(root_a[active], root_b[active])
        high = np.maximum(root_a[active], root_b[active])
        np.minimum.at(parent, high, low)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
    return parent


def _label_runs(mask: BoolArray, connectivity: int) -> tuple[npt.NDArray[np.int32], int]:
    """Numpy run-length union-find labelling; labels follow raster order like scipy.ndimage.label."""
    height, width = mask.shape
    labels = np.zeros((height, width), np.int32)
    stride = width + 2
    padded = np.zeros((height, stride), np.int8)
    padded[:, 1:-1] = mask
    delta = np.diff(padded.ravel())
    starts = np.flatnonzero(delta == 1) + 1
    if starts.size == 0:
        return labels, 0
    ends = np.flatnonzero(delta == -1) + 1
    rows = starts // stride
    run_start = starts - rows * stride - 1
    run_end = ends - rows * stride - 1  # exclusive
    # Keys are monotonic over all runs, so one searchsorted finds the touching runs of the previous row.
    key_start, key_end = rows * stride + run_start, rows * stride + run_end
    previous = (rows - 1) * stride
    if connectivity == 8:  # touching includes diagonal contact
        low = np.searchsorted(key_end, previous + run_start, side="left")
        high = np.searchsorted(key_start, previous + run_end, side="right")
    else:
        low = np.searchsorted(key_end, previous + run_start, side="right")
        high = np.searchsorted(key_start, previous + run_end, side="left")
    counts = np.maximum(high - low, 0)
    total = int(counts.sum())
    run_count = starts.size
    if total:
        source = np.repeat(np.arange(run_count), counts)
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        parent = _hook_and_compress(run_count, source, np.repeat(low, counts) + offsets)
    else:
        parent = np.arange(run_count)
    rank = np.cumsum(parent == np.arange(run_count))
    labels.reshape(-1)[np.flatnonzero(mask)] = np.repeat(rank[parent].astype(np.int32), run_end - run_start)
    return labels, int(rank[-1])


def label_components(mask: npt.ArrayLike, connectivity: int = 8) -> tuple[npt.NDArray[np.int32], int]:
    """给连通的 True 像素编号：返回 `(int32 标号, 个数)`，标号 1..个数按光栅顺序。

    默认 8 连通，1 像素宽的斜线不会断（S04, MAP-06）。有 scipy 时用 scipy.ndimage，否则（或设了
    `FORGE_CORE_NO_SCIPY=1`）用等价的 numpy 游程并查集。
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8; got {connectivity!r}.")
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError(f"label_components needs a 2-D mask; got shape {array.shape}.")
    if array.size == 0:
        return np.zeros(array.shape, np.int32), 0
    ndimage = _scipy_ndimage()
    if ndimage is None:
        return _label_runs(array, connectivity)
    structure = np.ones((3, 3), bool) if connectivity == 8 else ndimage.generate_binary_structure(2, 1)
    labels, count = ndimage.label(array, structure=structure)
    return np.asarray(labels).astype(np.int32, copy=False), int(count)


def connected_components(alpha_or_rgba: ImageInput, *, threshold: int = 0, min_area: int = 1,
                         connectivity: int = 8, with_masks: bool = False) -> list[dict[str, Any]]:
    """`alpha > threshold` 的连通块，大的在前（一样大的保持光栅顺序）。

    接受透明度平面、布尔掩码（此时忽略 threshold）、RGBA 数组或 Pillow 图片。每项有 `label`（同
    label_components）、`area`、`bbox` `(x0, y0, x1, y1)` 和 `touches_edge`；`with_masks` 时还有 `mask`，
    是裁到 `bbox` 的布尔数组。小于 `min_area` 的块不列出。
    """
    plane = _alpha_plane(alpha_or_rgba)
    mask = plane if plane.dtype == bool else plane > threshold
    labels, count = label_components(mask, connectivity)
    if count == 0:
        return []
    height, width = mask.shape
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    x0 = np.full(count + 1, width, np.int64)
    y0 = np.full(count + 1, height, np.int64)
    x1 = np.zeros(count + 1, np.int64)
    y1 = np.zeros(count + 1, np.int64)
    np.minimum.at(x0, ids, xs)
    np.minimum.at(y0, ids, ys)
    np.maximum.at(x1, ids, xs + 1)
    np.maximum.at(y1, ids, ys + 1)
    kept = np.flatnonzero(areas[1:] >= min_area) + 1
    components = []
    for label in kept[np.argsort(-areas[kept], kind="stable")].tolist():
        box = (int(x0[label]), int(y0[label]), int(x1[label]), int(y1[label]))
        item: dict[str, Any] = {
            "label": label,
            "area": int(areas[label]),
            "bbox": box,
            "touches_edge": box[0] == 0 or box[1] == 0 or box[2] == width or box[3] == height,
        }
        if with_masks:
            item["mask"] = labels[box[1]:box[3], box[0]:box[2]] == label
        components.append(item)
    return components


def _mask2d(mask: npt.ArrayLike, name: str) -> BoolArray:
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError(f"{name} needs a 2-D mask; got shape {array.shape}.")
    return array


def dilate_square(mask: npt.ArrayLike, radius: int) -> BoolArray:
    """按切比雪夫距离（方形）把掩码膨胀 `radius` 像素，用积分图一遍算完（D30）。

    某像素在 x、y 方向 `radius` 像素内有 True 时为 True。窗口在画布边上截断，画布外从不算数：对掩码
    来说等于 Pillow 的 MaxFilter(2 * radius + 1)。`radius` <= 0 返回副本；超出图片的半径会被截到图片
    大小，结果不变。非布尔掩码按 `!= 0` 算。
    """
    array = _mask2d(mask, "dilate_square")
    radius = min(operator.index(radius), max(array.shape, default=0))
    if radius <= 0 or array.size == 0:
        return array.copy()
    size = 2 * radius + 1
    padded = np.pad(array, radius)
    # the table never exceeds the True count
    counts: npt.NDArray[np.signedinteger[Any]] = (
        padded.astype(np.int32) if array.size < 2 ** 31 else padded.astype(np.int64))
    table = np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    window = table[size:, size:] - table[:-size, size:] - table[size:, :-size] + table[:-size, :-size]
    return np.asarray(window > 0)


def _grow8(mask: BoolArray) -> BoolArray:
    """One 3 x 3 (8-neighbour) dilation step; the canvas exterior never counts."""
    grown = mask.copy()
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    result = grown.copy()
    result[1:] |= grown[:-1]
    result[:-1] |= grown[1:]
    return result


def distance_to(mask: npt.ArrayLike, cap: int) -> npt.NDArray[np.integer[Any]]:
    """每个像素到掩码里最近的 True 像素的切比雪夫（8 邻域）距离，封顶到 `cap`（D30）。

    比 `cap` 远的像素，以及空掩码的所有像素，都是 `cap + 1`；画布外不算掩码。`cap + 1` 放得下时
    （cap <= 254）类型是 uint8，再大是 uint16，再大是 int32。对每个 `r <= cap`，
    `distance_to(mask, cap) <= r` 等于 `dilate_square(mask, r)`。一圈一圈往外算，开销随 `cap` 增长
    （没有新像素可达就提前停），适合小的 cap，比如抠图里的透明度带和颜色带。
    """
    array = _mask2d(mask, "distance_to")
    cap = operator.index(cap)
    if cap < 0:
        raise ValueError(f"cap must be >= 0; got {cap}.")
    dtype = np.uint8 if cap < 255 else (np.uint16 if cap < 65535 else np.int32)
    distance: npt.NDArray[np.integer[Any]] = np.full(array.shape, cap + 1, dtype)
    distance[array] = 0
    reached = array.copy()
    for step in range(1, cap + 1):
        grown = _grow8(reached)
        new = grown & ~reached
        if not new.any():
            break  # nothing left to reach (all reached, or an empty mask): the rest keep cap + 1
        distance[new] = step
        reached = grown
    return distance


def merge_rects(mask: npt.ArrayLike) -> list[tuple[int, int, int, int]]:
    """用互不重叠的矩形 `(x, y, w, h)` 盖住二维格子里的 True 格，并集恰好等于掩码（D30）。

    和 B13 的 map_bundle.merge_rects 的贪心覆盖逐个矩形相同：从上往下扫行，每行里每段还没盖住的
    连续 True 格开一个矩形，只要下面整段都是 True 就往下长。矩形按顶行、再从左到右排列。按行向量化：
    一段往下长的高度是它下面各列连续 True 的最短长度（一段下面的格子不可能已经被盖住，因为盖住它们
    的矩形也会盖住这一段）。
    """
    blocked = _mask2d(mask, "merge_rects")
    rows, cols = blocked.shape
    if not blocked.any():
        return []
    index = np.arange(rows, dtype=np.int32)[:, None]
    first_false = np.minimum.accumulate(np.where(blocked, np.int32(rows), index)[::-1], axis=0)[::-1]
    down = np.append(first_false - index, np.zeros((rows, 1), np.int32), axis=1)  # True cells from (y, x) down
    covered_until = np.zeros(cols, np.int64)  # column x is covered on rows below covered_until[x]
    padded = np.zeros(cols + 2, np.int8)
    rects: list[tuple[int, int, int, int]] = []
    for y in range(rows):
        free = blocked[y] & (covered_until <= y)
        if not free.any():
            continue
        padded[1:-1] = free
        edges = np.flatnonzero(np.diff(padded))
        starts, ends = edges[0::2], edges[1::2]
        heights = np.minimum.reduceat(down[y], edges)[0::2]  # the sentinel column keeps every index valid
        covered_until[free] = np.repeat(y + heights, ends - starts)
        rects.extend(zip(starts.tolist(), [y] * len(starts), (ends - starts).tolist(), heights.tolist(),
                         strict=True))
    return rects


def _rgba_array(source: ImageInput) -> UInt8Array:
    """8-bit straight-alpha RGBA array view of an Image or array; premultiplied modes are refused."""
    if isinstance(source, Image.Image):
        if source.mode in ("RGBa", "La"):
            raise ValueError(f"Expected straight alpha; got premultiplied mode {source.mode}.")
        return np.asarray(source if source.mode == "RGBA" else source.convert("RGBA"))
    array = np.asarray(source)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"Expected an 8-bit RGB or RGBA array; got {array.dtype} {array.shape}.")
    if array.shape[2] == 3:
        return np.dstack([array, np.full(array.shape[:2], 255, np.uint8)])
    return array


def alpha_hygiene(rgba: ImageInput, mode: str = "both", floor: int = 4, solid_min: int = 32,
                  attach_radius: int = 2) -> tuple[Image.Image, dict[str, Any]]:
    """去掉模型生成的透明度噪点，可见的画面一个像素不动（DOC-04, report v2 P1-4）。

    `floor` 把 `0 < alpha <= floor` 的像素清零。`detached` 去掉 8 连通的 `alpha > 0` 孤岛：它离实心像素
    （`alpha >= solid_min`）的切比雪夫距离超过 `attach_radius` 时才去掉，所以贴着画面的淡光会留下。
    `both` 先 floor 再 detached。去掉的像素变成 (0, 0, 0, 0)，其他像素不变。报告里有 `floor_px`、
    `detached_px`、`detached_components`、`max_removed_alpha` 和所用的参数。
    """
    if mode not in HYGIENE_MODES:
        raise ValueError(f"Unknown hygiene mode {mode!r}; use one of {', '.join(HYGIENE_MODES)}.")
    if not 0 <= floor <= 255 or not 1 <= solid_min <= 255 or attach_radius < 0:
        raise ValueError("Hygiene needs 0 <= floor <= 255, 1 <= solid_min <= 255 and attach_radius >= 0.")
    pixels = _rgba_array(rgba).copy()
    alpha = pixels[..., 3]
    removed = np.zeros(alpha.shape, bool)
    report: dict[str, Any] = {
        "mode": mode, "floor": floor, "solid_min": solid_min, "attach_radius": attach_radius,
        "connectivity": 8, "floor_px": 0, "detached_px": 0, "detached_components": 0, "max_removed_alpha": 0,
    }
    if mode in ("floor", "both"):
        removed = (alpha > 0) & (alpha <= floor)
        report["floor_px"] = int(removed.sum())
    if mode in ("detached", "both"):
        visible = (alpha > 0) & ~removed
        labels, count = label_components(visible, 8)
        if count:
            anchored = np.zeros(count + 1, bool)
            anchored[labels[dilate_square(visible & (alpha >= solid_min), attach_radius)]] = True
            anchored[0] = True
            detached = ~anchored[labels]
            report["detached_px"] = int(detached.sum())
            report["detached_components"] = int(count + 1 - anchored.sum())
            removed |= detached
    if removed.any():
        report["max_removed_alpha"] = int(alpha[removed].max())
        pixels[removed] = 0
    return Image.fromarray(pixels), report


# --------------------------------------------------------------------------- 屏幕比例

_ASPECT = re.compile(r"\s*([0-9]*\.?[0-9]+)\s*(?:[:/]\s*([0-9]*\.?[0-9]+))?\s*")


def parse_aspect(text: object) -> tuple[float, float]:
    """屏幕比例，返回 `(宽的份数, 高的份数)`：`16:9`、`19.5:9`、`16/9`，或比值如 `1.7778`。

    保留份数而不是相除，所以 `19.5:9` 在 540 行上正好是 1170 列。其他写法，或某一份是 0、不是有限数，
    抛 ValueError。
    """
    match = _ASPECT.fullmatch(str(text))
    if not match:
        raise ValueError(f"aspect {text!r} must look like 16:9 or 1.7778.")
    width, height = float(match.group(1)), float(match.group(2) or 1)
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0 or height <= 0:
        raise ValueError(f"aspect {text!r} must be a positive ratio.")
    return width, height


def aspect_viewport(viewport: Sequence[float], aspect: Sequence[float], policy: str) -> list[float]:
    """按另一种比例设计的视口 `viewport`，在 `aspect` 的屏幕上显示的 `[宽, 高]`。

    `expand` 保留整个设计视口、把另一边放大，`fixed-height` 保持高度，`fixed-width` 保持宽度（见
    ASPECT_POLICIES）。`aspect` 是 parse_aspect() 给的一对份数。
    """
    if policy not in ASPECT_POLICIES:
        raise ValueError(f"Unknown aspect policy {policy!r}; use one of {', '.join(ASPECT_POLICIES)}.")
    width, height = viewport
    share_w, share_h = aspect
    if policy == "fixed-height" or (policy == "expand" and share_w * height >= width * share_h):
        return [height * share_w / share_h, height]
    return [width, width * share_h / share_w]


def cover_window(size: Sequence[float], aspect: Sequence[float], zoom: float = 1.0,
                 focus: Sequence[float] = (0.5, 0.5)) -> tuple[float, float, float, float]:
    """按"铺满裁切"显示时，`size` 大小的底图在 `aspect` 屏幕上露出的部分 `(x0, y0, x1, y1)`。

    取底图里放得下的最大的屏幕比例窗口，除以平移缩放 `zoom`（> 0），放在 `focus`（x、y 都是 0..1；
    0.5, 0.5 居中，和 ImageOps.fit 一样）（game-opus55 drawCoverR）。
    """
    zoom = float(zoom)
    if not math.isfinite(zoom) or zoom <= 0:
        raise ValueError(f"zoom must be a positive finite number; got {zoom!r}.")
    width, height = size
    share_w, share_h = aspect
    if share_w * height >= width * share_h:
        window_w, window_h = float(width), width * share_h / share_w
    else:
        window_w, window_h = height * share_w / share_h, float(height)
    window_w, window_h = window_w / zoom, window_h / zoom
    left, top = (width - window_w) * focus[0], (height - window_h) * focus[1]
    return left, top, left + window_w, top + window_h


# --------------------------------------------------------------------------- 对位点和格子

def ground_row(mask: ImageInput, *, min_run: int = 1) -> int:
    """地面线：最低一条"稳定行"的下边缘，即那一行的行号 + 1（S14）。

    至少有 `min_run` 个掩码像素的行算稳定；调大 `min_run` 可以忽略脚下细小的尖角或杂点。
    """
    rows = np.flatnonzero(_as_mask(mask).sum(axis=1) >= max(1, min_run))
    if rows.size == 0:
        raise ValueError("ground_row needs a mask with at least one stable row.")
    return int(rows[-1]) + 1


def anchor_from_mask(mask: ImageInput, mode: str = "feet", band_rows: int = 12,
                     subject_bbox: Sequence[int] | None = None, *, min_run: int = 1) -> tuple[float, float]:
    """主体掩码的对位点 `(x, y)`，连续像素坐标。

    `feet`：支撑带里像素列的中位数，y 在地面线上。`stance`：支撑带横向范围的中点，y 在地面线上；它完全
    镜像对称，转身时脚不会滑。`bbox`：外框的水平中心和下边缘。`centroid`：像素中心的平均。`center`：
    外框中心。支撑带是 ground_row() 上面的 `band_rows` 行，按主体高度缩放。给了 `subject_bbox` 时每种
    方式都只看这个框（选中的那个连通块的框），框外的武器不会拉动对位点（S15）。
    """
    if mode not in ANCHOR_MODES:
        raise ValueError(f"Unknown anchor mode {mode!r}; use one of {', '.join(ANCHOR_MODES)}.")
    if band_rows < 1:
        raise ValueError("band_rows must be at least 1.")
    plane = _as_mask(mask)
    if subject_bbox is not None:
        left, top, right, bottom = (max(0, int(value)) for value in subject_bbox)
        restricted = np.zeros_like(plane)
        restricted[top:bottom, left:right] = plane[top:bottom, left:right]
        plane = restricted
    box = _mask_bbox(plane)
    if box is None:
        raise ValueError("anchor_from_mask needs a non-empty mask.")
    x0, y0, x1, y1 = box
    if mode == "center":
        return (x0 + x1) / 2, (y0 + y1) / 2
    if mode == "bbox":
        return (x0 + x1) / 2, float(y1)
    if mode == "centroid":
        ys, xs = np.nonzero(plane)
        return float(xs.mean()) + 0.5, float(ys.mean()) + 0.5
    ground = ground_row(plane, min_run=min_run)
    band = plane[max(0, ground - band_rows):ground]
    if mode == "stance":
        columns = np.flatnonzero(band.any(axis=0))
        return (int(columns[0]) + int(columns[-1]) + 1) / 2, float(ground)
    return float(np.median(np.nonzero(band)[1])) + 0.5, float(ground)


def rounded_grid_boxes(width: int, height: int, rows: int, cols: int) -> list[Box]:
    """按行排列的格子框，边界是 `round_half_up(i * size / n)`（MAP-04, DOC-03）。

    各格最多差 1 像素，每个像素恰好被覆盖一次，不要求整除：1254 像素分 4 列，宽是 314、313、314、313。
    """
    if rows < 1 or cols < 1:
        raise ValueError("Grid rows and columns must be positive.")
    if width < cols or height < rows:
        raise ValueError(f"A {width}x{height} image cannot hold {rows} rows x {cols} columns of cells.")
    xs = [(2 * index * width + cols) // (2 * cols) for index in range(cols + 1)]
    ys = [(2 * index * height + rows) // (2 * rows) for index in range(rows + 1)]
    return [(xs[col], ys[row], xs[col + 1], ys[row + 1]) for row in range(rows) for col in range(cols)]


def pad_to_grid(img: Image.Image, rows: int, cols: int,
                fill: float | tuple[float, ...] | str = (0, 0, 0, 0)) -> tuple[Image.Image, tuple[int, int]]:
    """无损地补边，让尺寸能整分成 `rows` x `cols` 格（DOC-03）。

    补的边两侧平分，多出的一像素补在右边、下边。返回新图和原图在其中的偏移 `(left, top)`。色键序列图
    把键色传给 `fill`。
    """
    if rows < 1 or cols < 1:
        raise ValueError("Grid rows and columns must be positive.")
    width, height = img.size
    extra_x, extra_y = -width % cols, -height % rows
    offset = (extra_x // 2, extra_y // 2)
    if not extra_x and not extra_y:
        return img.copy(), offset
    canvas = Image.new(img.mode, (width + extra_x, height + extra_y), fill)
    canvas.paste(img, offset)
    return canvas, offset


def integer_scale(scale: float, tol: float = 1e-6) -> int:
    """把 `scale` 当正整数返回；不是整数倍时抛 ValueError（S06）。"""
    value = float(scale)
    nearest = round(value) if math.isfinite(value) else 0
    if nearest < 1 or abs(value - nearest) > tol:
        raise ValueError(f"Nearest resampling needs an integer scale (1, 2, 3, ...); got {scale!r}.")
    return int(nearest)


# --------------------------------------------------------------------------- 序列图

# The neighbour order of the report v2 prototype (sheet_checks.py): left, right, above, below, then the diagonals.
_ATTACH_DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _slice_boxes(width: int, height: int, rows: int | None, cols: int | None,
                 boxes: Sequence[Sequence[int]] | None) -> list[Box]:
    if boxes is None:
        if rows is None or cols is None:
            raise ValueError("ownership_slice needs rows and cols, or boxes=.")
        return rounded_grid_boxes(width, height, operator.index(rows), operator.index(cols))
    if rows is not None or cols is not None:
        raise ValueError("Pass rows and cols, or boxes=, not both.")
    cells = []
    for box in boxes:
        x0, y0, x1, y1 = (operator.index(value) for value in box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Box {[x0, y0, x1, y1]} must lie inside the {width}x{height} image with x0 < x1 "
                             "and y0 < y1.")
        cells.append((x0, y0, x1, y1))
    if not cells:
        raise ValueError("ownership_slice needs at least one box.")
    return cells


def _attach_soft(owner: npt.NDArray[np.int32], soft: BoolArray,
                 radius: int) -> tuple[npt.NDArray[np.int32], int]:
    """Give ``soft`` pixels the owner they reach within ``radius`` 8-steps through soft pixels.

    Breadth-first and synchronous: each step reads the owners of the step
    before, and the first neighbour in _ATTACH_DIRECTIONS order that is owned
    wins. Only soft pixels within ``radius`` px of an owned pixel can be
    reached, so only those are visited. Returns ``(owner, attached_px)``.
    """
    height, width = owner.shape
    owner = owner.copy()
    ys, xs = np.nonzero(soft & dilate_square(owner >= 0, radius))
    attached = 0
    for _ in range(radius):
        if ys.size == 0:
            break
        found = np.full(ys.size, -1, owner.dtype)
        for dy, dx in _ATTACH_DIRECTIONS:
            open_ = found < 0
            sy, sx = ys[open_] - dy, xs[open_] - dx
            inside = (sy >= 0) & (sy < height) & (sx >= 0) & (sx < width)
            values = np.full(sy.size, -1, owner.dtype)
            values[inside] = owner[sy[inside], sx[inside]]
            found[np.flatnonzero(open_)[values >= 0]] = values[values >= 0]
        reached = found >= 0
        owner[ys[reached], xs[reached]] = found[reached]
        attached += int(reached.sum())
        ys, xs = ys[~reached], xs[~reached]
    return owner, attached


def ownership_slice(rgba: ImageInput, rows: int | None = None, cols: int | None = None, *,
                    boxes: Sequence[Sequence[int]] | None = None, alpha_threshold: int, min_area: int, haze: str,
                    attach_radius: int = 6, count: int | None = None) -> tuple[list[UInt8Array], dict[str, Any]]:
    """切序列图，不切断主体：每帧保留它格子的原点，所有帧共用一份补边（D14）。

    格子是 `rounded_grid_boxes(width, height, rows, cols)`，或显式给的 `boxes` `(x0, y0, x1, y1)`（裁切框
    之间可以有空隙或重叠）。`alpha > alpha_threshold` 且至少 `min_area` 像素的 8 连通块整块归它像素最多
    的那一格（一样多时归编号小的格）；完全在所有格子外的块没有归属。更淡的可见像素沿着可见的无主像素
    在 `attach_radius` 步内走到哪个归属就归谁（report v2 原型的顺序：左、右、上、下、对角）。之后仍然
    无主的由 `haze` 决定：`keep` 给包含它的第一个格子（只丢掉所有格子外的），`drop` 全丢。每帧放在同一
    大小的画布上，位置是格子原点减去共用的补边，所以各帧保持序列图里的对位；只拷贝有归属的像素（其他
    地方 RGB 为 0）。只返回前 `count` 个格子（默认全部）并只为它们补边，其余可以是空的。

    D14 的两种用法：拼帧（B02）用 `alpha_threshold=16, min_area=4` 并保留雾；溢出质检（B03）用
    `alpha_threshold=127, min_area=64` 并丢掉雾。

    返回 `(frames, report)`。报告有 `mode`、`method`、`haze`、`threshold`、`min_area`、`attach_radius`、
    `connectivity`、`cells`、`cells_used`、`canvas` [w, h]、`padding` [left, top, right, bottom]、
    `registration`、`frame_origins_in_sheet`、`attached_px`、`cell_fallback_px`、`dropped_px`、
    `dropped_max_alpha`、`unused_cells_px`、`empty_cells`（返回的格子里没有像素的）和 `frames`（每帧的
    `box`、`sheet_origin`、`owned_components`、`owned_px`、`pixels_from_outside_cell`）。
    """
    pixels = _rgba_array(rgba)
    height, width = pixels.shape[:2]
    cells = _slice_boxes(width, height, rows, cols, boxes)
    if haze not in HAZE_POLICIES:
        raise ValueError(f"Unknown haze policy {haze!r}; use one of {', '.join(HAZE_POLICIES)}.")
    threshold, min_area, attach_radius = (operator.index(value) for value in (alpha_threshold, min_area, attach_radius))
    if not 0 <= threshold <= 254 or min_area < 0 or attach_radius < 0:
        raise ValueError("ownership_slice needs 0 <= alpha_threshold <= 254, min_area >= 0 and attach_radius >= 0.")
    used = len(cells) if count is None else operator.index(count)
    if not 1 <= used <= len(cells):
        raise ValueError(f"count must be between 1 and {len(cells)}; got {used}.")
    alpha = pixels[..., 3]
    labels, total = label_components(alpha > threshold, 8)
    areas = np.bincount(labels.ravel(), minlength=total + 1)
    counts = np.stack([np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=total + 1) for x0, y0, x1, y1 in cells])
    owner_of = counts.argmax(axis=0).astype(np.int32)
    owner_of[(counts.max(axis=0) == 0) | (areas < min_area)] = -1
    owner_of[0] = -1
    visible = alpha > 0
    owners = owner_of[labels]
    owners, attached = _attach_soft(owners, visible & (owners < 0), attach_radius)
    fallback = 0
    if haze == "keep":
        for index, (x0, y0, x1, y1) in enumerate(cells):
            region = owners[y0:y1, x0:x1]
            unassigned = visible[y0:y1, x0:x1] & (region < 0)
            fallback += int(unassigned.sum())
            region[unassigned] = index
    dropped = visible & (owners < 0)

    ys, xs = np.nonzero(owners >= 0)
    assigned = owners[ys, xs]
    order = np.argsort(assigned, kind="stable")
    ys, xs, assigned = ys[order], xs[order], assigned[order]
    splits = np.searchsorted(assigned, np.arange(len(cells) + 1))
    cell_w = max(x1 - x0 for x0, _y0, x1, _y1 in cells[:used])
    cell_h = max(y1 - y0 for _x0, y0, _x1, y1 in cells[:used])
    extents = [(int(xs[lo:hi].min()) - x0, int(ys[lo:hi].min()) - y0,
                int(xs[lo:hi].max()) + 1 - x0, int(ys[lo:hi].max()) + 1 - y0)
               for (x0, y0, _x1, _y1), lo, hi in zip(cells[:used], splits[:used], splits[1:used + 1], strict=True)
               if lo < hi]
    pad_l = max([0] + [-extent[0] for extent in extents])
    pad_t = max([0] + [-extent[1] for extent in extents])
    pad_r = max([0] + [extent[2] - cell_w for extent in extents])
    pad_b = max([0] + [extent[3] - cell_h for extent in extents])
    canvas = (cell_w + pad_l + pad_r, cell_h + pad_t + pad_b)
    owned_components = np.bincount(owner_of[owner_of >= 0], minlength=len(cells))
    frames: list[UInt8Array] = []
    records: list[dict[str, Any]] = []
    empty: list[int] = []
    for index, (x0, y0, x1, y1) in enumerate(cells[:used]):
        lo, hi = splits[index], splits[index + 1]
        fy, fx = ys[lo:hi], xs[lo:hi]
        frame = np.zeros((canvas[1], canvas[0], 4), np.uint8)
        frame[fy - y0 + pad_t, fx - x0 + pad_l] = pixels[fy, fx]
        frames.append(frame)
        if lo == hi:
            empty.append(index)
        records.append({"box": [x0, y0, x1, y1], "sheet_origin": [x0 - pad_l, y0 - pad_t],
                        "owned_components": int(owned_components[index]), "owned_px": int(hi - lo),
                        "pixels_from_outside_cell": int((~((fx >= x0) & (fx < x1) & (fy >= y0) & (fy < y1))).sum())})
    report = {
        "mode": "ownership",
        "method": ("8-connected components of alpha > threshold with at least min_area px go whole to the cell "
                   "holding most of their pixels; fainter visible pixels join the owner they reach within "
                   "attach_radius steps; haze keep/drop decides the rest; one shared padding keeps registration"),
        "haze": haze, "threshold": threshold, "min_area": min_area, "attach_radius": attach_radius,
        "connectivity": 8, "cells": len(cells), "cells_used": used,
        "canvas": [int(canvas[0]), int(canvas[1])],
        "padding": [int(pad_l), int(pad_t), int(pad_r), int(pad_b)],
        "registration": "frame pixel (u, v) = sheet pixel (u - padding[0] + cell x0, v - padding[1] + cell y0)",
        "frame_origins_in_sheet": [record["sheet_origin"] for record in records],
        "attached_px": attached, "cell_fallback_px": fallback, "dropped_px": int(dropped.sum()),
        "dropped_max_alpha": int(alpha[dropped].max()) if dropped.any() else 0,
        "unused_cells_px": int(((owners >= used) & visible).sum()),
        "empty_cells": empty,
        "frames": records,
    }
    return frames, report


# --------------------------------------------------------------------------- 重采样

_FILTERS = {"box": (Image.Resampling.BOX, 0.5), "lanczos": (Image.Resampling.LANCZOS, 3.0)}


def _filter_for(resampler: str, scale: float) -> tuple[Image.Resampling, float]:
    """Pillow filter and support; reductions of 2x or more always use the box (area) filter."""
    return _FILTERS["box" if resampler == "box" or scale <= 0.5 else resampler]


def _unpremultiply(planes: list[npt.NDArray[np.float32]]) -> Image.Image:
    """Back to straight 8-bit RGBA. Colour is divided by the unclipped alpha, so filter
    overshoot (alpha above 1 next to an edge) cannot brighten it."""
    alpha = planes[3]
    alpha8 = np.floor(np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    premultiplied = np.clip(np.stack(planes[:3], axis=-1), 0.0, None)
    rgb = np.floor(premultiplied / np.maximum(alpha, 1e-6)[..., None] + 0.5)
    rgb8 = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb8[alpha8 == 0] = 0
    return Image.fromarray(np.dstack([rgb8, alpha8]))


def _resample_nearest(pixels: UInt8Array, scale: float, anchor_src: tuple[float, float] | None,
                      anchor_dst: tuple[float, float], out_size: tuple[int, int]) -> Image.Image:
    upscale = scale >= 1
    factor = integer_scale(scale if upscale else 1.0 / scale)
    height, width = pixels.shape[:2]
    if anchor_src is None:
        if not upscale and (width % factor or height % factor):
            raise ValueError(f"Nearest reduction by {factor} needs dimensions divisible by {factor}; got "
                             f"{width}x{height}. Pass anchor_src to place the logical grid.")
        expected = (width * factor, height * factor) if upscale else (width // factor, height // factor)
        if out_size != expected:
            raise ValueError(f"Nearest resampling of {width}x{height} by {scale:g} gives {expected}, "
                             f"not {out_size}; pass anchors to crop or pad.")
        anchor_src = (0.0, 0.0)

    def sample(count: int, anchor: float, target: float, limit: int) -> tuple[npt.NDArray[np.int64], BoolArray]:
        """Source index under each output pixel centre, split at the anchor's integer pixel."""
        base = math.floor(anchor)
        centres = np.arange(count) + 0.5 - target
        steps = centres / factor if upscale else centres * factor
        index = base + np.floor(steps + (anchor - base)).astype(np.int64)
        return np.clip(index, 0, limit - 1), (index >= 0) & (index < limit)

    columns, valid_x = sample(out_size[0], anchor_src[0], anchor_dst[0], width)
    rows, valid_y = sample(out_size[1], anchor_src[1], anchor_dst[1], height)
    result = pixels[np.ix_(rows, columns)]
    result[~(valid_y[:, None] & valid_x[None, :])] = 0
    result[result[..., 3] == 0] = 0
    return Image.fromarray(result)


def resample_rgba(img: ImageInput, scale: float, resampler: str = "lanczos", *,
                  anchor_src: Sequence[float] | None = None, anchor_dst: Sequence[float] | None = None,
                  out_size: Sequence[int] | None = None) -> Image.Image:
    """在预乘的浮点通道上缩放直通透明度的 RGBA（S05, S06）。

    每个通道先预乘，再各自当浮点图缩放，Pillow 不会再预乘一次；预乘模式的输入（`RGBa`、`La`）拒收。
    `box` 按面积平均；`lanczos` 在缩小到一半或更小时也换成 box；`nearest` 只接受整数倍 `N` 或 `1/N`
    （缩小时取每个逻辑像素的中心），否则抛 ValueError。

    不给对位点时整张图映射到 `out_size`（默认 `round(size * scale)`），边缘按 Pillow 对不透明图的处理。
    给了 `anchor_src` 时网格被钉住：源图上的点 `anchor_src` 正好落到 `anchor_dst`（默认
    `anchor_src * scale`），比例精确，源图外全透明。钉住后的结果只取决于对位点周围的像素：同一帧换一种
    裁法或摆法（图和 `anchor_src` 一起平移整数像素、`anchor_dst` 不变）结果逐字节相同，所以两段动画共用
    的静止姿势保持一致。

    注意（D18）：`lanczos` 会在边缘外侧振铃，把这点很小的预乘振铃除以 1-4（满 255）的透明度会在那里
    凭空造出饱和的颜色，常常偏向键色，比如 (255, 222, 247)。它们看不见（不透明度不到 2%），但会骗过
    按颜色的质检。要发布或拿去判定的缩放结果，先跑 `alpha_hygiene(result, mode="floor")`（floor 4），
    或者像残留判定那样，在把 alpha <= ALPHA_GEOMETRY_THRESHOLD 清零的副本上量颜色。
    """
    if resampler not in RESAMPLERS:
        raise ValueError(f"Unknown resampler {resampler!r}; use one of {', '.join(RESAMPLERS)}.")
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Scale must be positive and finite; got {scale!r}.")
    if anchor_dst is not None and anchor_src is None:
        raise ValueError("anchor_dst needs anchor_src.")
    pixels = _rgba_array(img)
    height, width = pixels.shape[:2]
    if out_size is None:
        size = (max(1, files.round_half_up(width * scale)), max(1, files.round_half_up(height * scale)))
    else:
        size = (int(out_size[0]), int(out_size[1]))
        if min(size) < 1:
            raise ValueError(f"out_size must be positive; got {tuple(out_size)}.")
    source_anchor = None if anchor_src is None else (float(anchor_src[0]), float(anchor_src[1]))
    target_anchor = (0.0, 0.0) if source_anchor is None else (
        (source_anchor[0] * scale, source_anchor[1] * scale) if anchor_dst is None
        else (float(anchor_dst[0]), float(anchor_dst[1])))
    if resampler == "nearest":
        return _resample_nearest(pixels, scale, source_anchor, target_anchor, size)

    alpha = pixels[..., 3].astype(np.float32) / 255.0
    if source_anchor is None:
        resample_filter, _support = _filter_for(resampler, max(size[0] / width, size[1] / height))
        planes = [pixels[..., channel].astype(np.float32) * alpha for channel in range(3)] + [alpha]
        resized = [np.asarray(Image.fromarray(plane).resize(size, resample_filter)) for plane in planes]
        return _unpremultiply(resized)

    resample_filter, support = _filter_for(resampler, scale)
    # The canvas covers every filter window of every output pixel, so Pillow never clips a window
    # (clipping renormalises weights and would make the result depend on the crop).
    pad = math.ceil(support * max(1.0, 1.0 / scale)) + 2
    # Work relative to the anchor's integer pixel so integer shifts of the input give identical floats.
    base_x, base_y = math.floor(source_anchor[0]), math.floor(source_anchor[1])
    left = source_anchor[0] - base_x - target_anchor[0] / scale
    top = source_anchor[1] - base_y - target_anchor[1] / scale
    span_x, span_y = size[0] / scale, size[1] / scale
    col0, row0 = math.floor(left) - pad, math.floor(top) - pad
    col1, row1 = math.ceil(left + span_x) + pad, math.ceil(top + span_y) + pad
    canvas = np.zeros((row1 - row0, col1 - col0, 4), np.float32)
    src_x0, src_x1 = max(0, base_x + col0), min(width, base_x + col1)
    src_y0, src_y1 = max(0, base_y + row0), min(height, base_y + row1)
    if src_x0 < src_x1 and src_y0 < src_y1:
        region = pixels[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
        region_alpha = region[..., 3:] / 255.0
        cy, cx = src_y0 - (base_y + row0), src_x0 - (base_x + col0)
        canvas[cy:cy + region.shape[0], cx:cx + region.shape[1], :3] = region[..., :3] * region_alpha
        canvas[cy:cy + region.shape[0], cx:cx + region.shape[1], 3] = region_alpha[..., 0]
    box = (left - col0, top - row0, left - col0 + span_x, top - row0 + span_y)
    resized = [np.asarray(Image.fromarray(np.ascontiguousarray(canvas[..., channel])).resize(
        size, resample_filter, box=box)) for channel in range(4)]
    return _unpremultiply(resized)


# --------------------------------------------------------------------------- 时间和接缝

_SEAM_EPSILON = 1e-6


def frame_durations(total_ms: int, n: int) -> list[int]:
    """把 `total_ms` 分成 `n` 个整数帧时长，总和精确相等。

    第 i 帧结束于 `round_half_up((i + 1) * total_ms / n)`，所以播放头的偏差从不超过 0.5 毫秒，各帧时长
    最多差 1 毫秒。每帧至少 1 毫秒。
    """
    total_ms, n = operator.index(total_ms), operator.index(n)
    if n < 1:
        raise ValueError("Frame count must be at least 1.")
    if total_ms < n:
        raise ValueError(f"{total_ms} ms cannot hold {n} frames of at least 1 ms.")
    edges = [(2 * index * total_ms + n) // (2 * n) for index in range(n + 1)]
    return [end - start for start, end in itertools.pairwise(edges)]


def rational_fps(n: int, total_ms: int) -> str:
    """`n` 帧共 `total_ms` 毫秒的精确帧率，约分后的 `"分子/分母"`（ffmpeg 的写法）。"""
    n, total_ms = operator.index(n), operator.index(total_ms)
    if n < 1 or total_ms < 1:
        raise ValueError("Frame count and duration must be positive.")
    rate = Fraction(1000 * n, total_ms)
    return f"{rate.numerator}/{rate.denominator}"


def _premultiplied(frame: ImageInput) -> FloatArray:
    pixels = _rgba_array(frame).astype(np.float64)
    pixels[..., :3] *= pixels[..., 3:] / 255.0
    return pixels


def _weights(mask: ImageInput | None, shape: tuple[int, ...]) -> FloatArray | None:
    if mask is None:
        return None
    plane = _alpha_plane(mask)
    weights = plane.astype(np.float64) if plane.dtype == bool else plane.astype(np.float64) / 255.0
    if weights.shape != shape:
        raise ValueError(f"Mask shape {weights.shape} does not match frames {shape}.")
    if weights.sum() <= 0:
        raise ValueError("Mask selects no pixels.")
    return weights


def _mean_difference(a: FloatArray, b: FloatArray, weights: FloatArray | None) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Frames differ in size: {a.shape[:2]} vs {b.shape[:2]}.")
    per_pixel = np.abs(a - b).mean(axis=-1)
    if weights is None:
        return float(per_pixel.mean())
    return float((per_pixel * weights).sum() / weights.sum())


def transition_mae(a: ImageInput, b: ImageInput, *, mask: ImageInput | None = None) -> float:
    """两帧预乘 RGBA 的平均绝对差，单位 0-255。

    透明度为 0 处藏着的 RGB 不算。`mask`（布尔，或 0-255 的权重）把量的范围限制在一块区域，比如运动区。
    """
    first, second = _premultiplied(a), _premultiplied(b)
    return _mean_difference(first, second, _weights(mask, first.shape[:2]))


def seam_report(frames: Iterable[ImageInput], *, mask: ImageInput | None = None) -> dict[str, Any]:
    """循环接缝，用这段动画自己的运动量归一化（MAP-14, hd2d seam findings）。

    `seam` 是 transition_mae(最后一帧, 第一帧)；相邻步是相邻两帧之间的变化。`seam_over_median` 和
    `seam_over_p95` 接近 1 是无缝循环，远大于 1 是回卷处跳一下，接近 0 是重复停顿的一帧。分母下限 1e-6。
    视频循环要在解码后的运行时文件上、运动区里量。
    """
    iterator = iter(frames)
    try:
        first = previous = _premultiplied(next(iterator))
    except StopIteration:
        raise ValueError("seam_report needs at least two frames.") from None
    weights = _weights(mask, first.shape[:2])
    steps = []
    for frame in iterator:
        current = _premultiplied(frame)
        steps.append(_mean_difference(previous, current, weights))
        previous = current
    if not steps:
        raise ValueError("seam_report needs at least two frames.")
    seam = _mean_difference(previous, first, weights)
    adjacent = np.asarray(steps)
    median, p95 = float(np.median(adjacent)), float(np.percentile(adjacent, 95))
    return {
        "frames": len(steps) + 1,
        "seam": seam,
        "adjacent_median": median,
        "adjacent_p95": p95,
        "adjacent_max": float(adjacent.max()),
        "seam_over_median": seam / max(median, _SEAM_EPSILON),
        "seam_over_p95": seam / max(p95, _SEAM_EPSILON),
        "method": "premultiplied RGBA mean absolute difference (0-255); seam = last -> first",
    }


# B11's calibration (extract_platform_strip.py / extract_terrain_tiles.py, section 8 of its handoff).
_EDGE_LOCAL_STEPS = 8      # interior steps per side that describe the art around a join
_EDGE_WINDOW_ROWS = 4      # a partial seam must show along this many consecutive rows
_EDGE_NEAR_STEPS = 3       # steps per side that define a join's immediate neighbourhood
_EDGE_SEAM_FLOOR = 1.0     # joins below this step are continuous whatever the ratio
_EDGE_DUPLICATE_RATIO = 0.25  # a join step below this share of the neighbourhood duplicates an edge
_EDGE_DUPLICATE_FLOOR = 2.0   # flatter neighbourhoods cannot show a duplicated edge
_EDGE_FLAT_STEP = 1e-6     # a join and neighbourhood this still are flat: nothing to compare


def _window_max(values: FloatArray, window: int) -> float:
    """Largest mean over ``window`` consecutive rows of any column of ``values`` (rows x columns)."""
    if values.size == 0:
        return 0.0
    window = min(window, values.shape[0])
    sums = np.cumsum(np.pad(values, ((1, 0), (0, 0))), axis=0)
    return float(((sums[window:] - sums[:-window]) / window).max())


def edge_seam_report(left: ImageInput, right: ImageInput, *, left_start: int = 0, right_stop: int | None = None,
                     gate: float | None = None) -> dict[str, Any]:
    """两张图拼接处 `left[:, -1] | right[:, 0]` 的归一化接缝（MAP-14; D9）。

    seam_report 在空间上的对应，从 B11 的 `_local_edge_seam_report` 原样移植。`seam` 是跨过拼接处的预乘
    RGBA 台阶（0-255）；`adjacent_*` 描述两侧各 8 列以内的内部列台阶，不用 `left` 里 `left_start` 之前
    的列、`right` 里 `right_stop` 起的列（外侧的补边）。`seam_ratio` 取 seam / adjacent_max 与"拼接处最差
    的 4 行窗口 / 内部台阶最差的 4 行窗口"中较大的：约 1 或更小像画面本身，远大于 1 是接缝。竖向拼接
    （上下）把两张图转置后传入（`np.swapaxes(image, 0, 1)`）；回卷是 `edge_seam_report(image, image)`。

    `verdict`（EDGE_SEAM_VERDICTS, D9）：两侧都没有可比的内部台阶时（每侧只有一列）是 `too_small`，比值
    都为 0；拼接处和所有内部台阶都不超过 1e-6 时是 `flat`（纯色，没什么可判，也没毛病）；拼接处比紧邻
    的一圈平得多时（near_median >= 2 且 seam < 0.25 * near_median：边缘那一列重复了，会顿一下）是
    `duplicate_edge`；seam > 1 且 seam_ratio 超过 `gate`（默认 EDGE_SEAM_NOMINAL_RATIO，1.25）是 `seam`；
    否则 `continuous`。在 B11 的度量适用的地方，它的三种结论不变；判定只应该让 EDGE_SEAM_DEFECTS 失败。
    图是同样高度的 8 位 RGBA 或 RGB 数组或 Pillow 图片。结果是 common seamReport 加上 `seam_ratio`、
    `near_median`、`verdict` 和 `method`；数值保留 6 位小数。
    """
    left_pixels, right_pixels = _rgba_array(left), _rgba_array(right)
    if left_pixels.shape[0] != right_pixels.shape[0] or left_pixels.shape[0] == 0:
        raise ValueError(f"A join needs two images of the same non-zero height; got {left_pixels.shape[0]} and "
                         f"{right_pixels.shape[0]} rows.")
    if gate is not None and not (math.isfinite(gate) and gate >= 0):
        raise ValueError(f"gate must be a finite number >= 0; got {gate!r}.")
    left_part = left_pixels[:, operator.index(left_start):][:, -(_EDGE_LOCAL_STEPS + 1):]
    right_part = right_pixels[:, :right_stop][:, :_EDGE_LOCAL_STEPS + 1]
    if left_part.shape[1] == 0 or right_part.shape[1] == 0:
        raise ValueError("left_start and right_stop leave no column on one side of the join.")
    a = _premultiplied(left_part)  # only the columns near the join
    b = _premultiplied(right_part)
    join_rows = np.abs(a[:, -1] - b[:, 0]).mean(axis=1)
    left_steps = np.abs(np.diff(a, axis=1)).mean(axis=2)
    right_steps = np.abs(np.diff(b, axis=1)).mean(axis=2)
    local = np.concatenate([left_steps, right_steps], axis=1)
    means = local.mean(axis=0) if local.size else np.zeros(1)
    near = np.concatenate([left_steps[:, -_EDGE_NEAR_STEPS:].mean(axis=0) if left_steps.size else np.zeros(0),
                           right_steps[:, :_EDGE_NEAR_STEPS].mean(axis=0) if right_steps.size else np.zeros(0)])
    seam = float(join_rows.mean())
    median, p95, peak = float(np.median(means)), float(np.percentile(means, 95)), float(means.max())
    near_median = float(np.median(near)) if near.size else 0.0
    ratio = max(seam / max(peak, _SEAM_EPSILON),
                _window_max(join_rows[:, None], _EDGE_WINDOW_ROWS)
                / max(_window_max(local, _EDGE_WINDOW_ROWS), _SEAM_EPSILON))
    over_median, over_p95 = seam / max(median, _SEAM_EPSILON), seam / max(p95, _SEAM_EPSILON)
    if not local.size:
        verdict, ratio, over_median, over_p95 = "too_small", 0.0, 0.0, 0.0
    elif seam <= _EDGE_FLAT_STEP and peak <= _EDGE_FLAT_STEP:
        verdict = "flat"
    elif near_median >= _EDGE_DUPLICATE_FLOOR and seam < _EDGE_DUPLICATE_RATIO * near_median:
        verdict = "duplicate_edge"
    elif seam > _EDGE_SEAM_FLOOR and ratio > (gate if gate is not None else EDGE_SEAM_NOMINAL_RATIO):
        verdict = "seam"
    else:
        verdict = "continuous"
    return {
        "seam": round(seam, 6), "adjacent_median": round(median, 6), "adjacent_p95": round(p95, 6),
        "adjacent_max": round(peak, 6), "seam_over_median": round(over_median, 6),
        "seam_over_p95": round(over_p95, 6), "seam_ratio": round(ratio, 6),
        "near_median": round(near_median, 6), "verdict": verdict,
        "method": (f"premultiplied RGBA column steps (0-255); join vs interior steps within {_EDGE_LOCAL_STEPS} "
                   f"columns per side, whole edge and worst {_EDGE_WINDOW_ROWS}-row window"),
    }
