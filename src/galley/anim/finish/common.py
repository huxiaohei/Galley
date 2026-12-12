"""三种后期（hd / pixel / hibit）共用的部分：输入目录、身体量法和缩放、质检信封、闪烁统计、审阅图、
固定画布、调色板的读取和量化、新文件的发布。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）里各模式共用的那部分。行内的
pixelate.py、game-opus55、D18、D29 之类是上游的来源和决策编号，方便以后对照上游同步。
"""
from __future__ import annotations

import errno
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from galley.core import files as core_files
from galley.image import raster
from galley.image.pixel import palette as fp

type U8 = NDArray[np.uint8]
type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]
type Mask = NDArray[np.bool_]
type Box = tuple[int, int, int, int]
type ProgressFn = Callable[[str, int | None, int | None, str | None], None]

TOOL_NAME = "finish_frames"
TOOL_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
FINISH_SCHEMA = "video2dsprite.finish.v1"
FINISH_FILE = "finish.json"
CONTACT_FILE = "review-contact.png"
PALETTE_FILE = "palette.json"
SHEET_FILE = "sheet-indexed.png"

MODES = ("hd", "pixel", "hibit")
PALETTED = ("pixel", "hibit")   # modes that write palette-indexed, binary-alpha pixel art
ANCHORS = ("feet", "center")
LOOP_POLICIES = ("cycle", "pingpong", "oneshot")

CONTOUR = 127               # body = alpha > 127, the 50% contour (pixelate.py: alpha > 0.5)
REST_MIN_RUN = 6            # source px a row needs to count for the top and feet lines (pixelate.py _sil)
OUTPUT_MIN_RUN = 2          # the same rule on finished frames (line-ups, measured rest height)
STANCE_BAND = 0.02          # ground-contact band: 2% of the rest height (12 rows on ~600 px bodies)
HYGIENE_FLOOR = 4           # alpha <= 4 is invisible resampling halo (D18); also the canvas crop threshold
SCALE_REF_CLAMP = 0.03      # the scale-ref area correction is clamped to +-3% (pixelate.py)
SCALE_REF_WARN = 0.01       # a correction beyond 1% warns: is the rest frame really the base still?
PIXEL_ALPHA = 0.5           # binary alpha threshold of the pixel and hibit finishes
OUTLINE_PX = 1
STILL_ALPHA = 13            # source alpha change below 13/255 (5%) counts as still in the flicker QA
REST_HEIGHT_TOLERANCE = 1.5  # output px between the measured and the nominal rest height before a warning
CONTACT_FRAMES = 12
SHEET_MAX_WIDTH = 4096
BACKGROUND = (46, 46, 56)


class FinishError(ValueError):
    """后期拒绝执行（参数不对、输入不能用、质检不过）；这时什么也不发布。"""


def no_progress(_stage: str, _done: int | None = None, _total: int | None = None,
                _message: str | None = None) -> None:
    """不报进度（``core.files.Progress`` 是同样的签名）。"""


# --------------------------------------------------------------------------- small helpers

def natural_key(path: Path) -> list[int | str]:
    """按"自然顺序"排文件名（frame_2 在 frame_10 前面）。"""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def ceil_px(value: float) -> int:
    """Ceiling that ignores float noise just above an integer (23.000000001 -> 23)."""
    return math.ceil(value - 1e-9)


def bbox(mask: NDArray[Any]) -> Box | None:
    """``mask`` 里为真的像素的外框 (x0, y0, x1, y1)，全空时 None。"""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def qa_check(check_id: str, value: Any, threshold: Any, ok: bool | None, *, warn: bool = False,
             **extra: Any) -> dict[str, Any]:
    """一项 qaCheck；``ok=None`` 是不设关卡的测量（skipped），``warn`` 的检查不过时是 warn 而不是 fail。"""
    status = "skipped" if ok is None else "pass" if ok else "warn" if warn else "fail"
    return {"id": check_id, "status": status, "value": value, "threshold": threshold, **extra}


def qa_envelope(checks: list[dict[str, Any]], method: str, not_proven: Sequence[str],
                inputs: Sequence[dict[str, Any]], outputs: Sequence[dict[str, Any]], *,
                passed: str = "needs-visual-review") -> dict[str, Any]:
    """通用的 qaEnvelope：状态取最差的一项检查，没有 fail 和 warn 时是 ``passed``。"""
    statuses = {item["status"] for item in checks}
    status = "fail" if "fail" in statuses else "warn" if "warn" in statuses else passed
    return {"status": status, "method": method, "notProven": list(not_proven), "checks": checks,
            "inputs": list(inputs), "outputs": list(outputs), "tool": {"name": TOOL_NAME, "version": TOOL_VERSION}}


def load_frame(path: Path) -> tuple[U8, dict[str, Any]]:
    """读一帧成 RGBA 数组，连同 ``raster.load_rgba`` 给的来源信息（含 sha256）。"""
    image, info = raster.load_rgba(path)
    return np.asarray(image, dtype=np.uint8), info


def frame_files(folder: Path, pattern: str = "*.png") -> list[Path]:
    """目录里匹配 ``pattern`` 的文件，按自然顺序。"""
    return sorted((path for path in folder.glob(pattern) if path.is_file()), key=natural_key)


def factor_label(factor: float) -> str:
    return f"{factor:g}x"


def size_dir(factor: float) -> str:
    return "frames" if factor == 1.0 else f"frames-{factor:g}x"


def parse_display_sizes(value: str | Sequence[Any]) -> list[float]:
    """``"1x,2x"``（或数字）转成倍数，1.0 排第一，去重；每个倍数都要是正数。"""
    items = value.split(",") if isinstance(value, str) else list(value)
    factors = [1.0]
    for item in items:
        text = str(item).strip().lower()
        if not text:
            continue
        try:
            factor = float(text.removesuffix("x"))
        except ValueError:
            raise FinishError(f"bad display size {item!r}; use factors such as 1x,2x") from None
        if not math.isfinite(factor) or factor <= 0:
            raise FinishError(f"display size {item!r} must be a positive factor such as 2x")
        if factor not in factors:
            factors.append(factor)
    return factors


def union_box(frames: Sequence[U8], threshold: int) -> Box | None:
    """所有帧里透明度大于 ``threshold`` 的像素的并集外框。"""
    mask = np.zeros(frames[0].shape[:2], bool)
    for frame in frames:
        mask |= frame[..., 3] > threshold
    return bbox(mask)


def pack_rgb(rgb: NDArray[Any]) -> NDArray[np.uint32]:
    """``(..., 3)`` uint8 colours as 24-bit integers."""
    channels = np.asarray(rgb).astype(np.uint32)
    return np.asarray((channels[..., 0] << 16) | (channels[..., 1] << 8) | channels[..., 2], np.uint32)


# --------------------------------------------------------------------------- inputs

def resolve_frames(frames_dir: core_files.StrPath, pattern: str = "*.png") -> tuple[Path, list[Path], Path | None]:
    """帧目录（对位的输出目录取它的 frames/）、按自然顺序的帧文件、旁边的 registration.json（没有时 None）。
    已经后期过的帧拒绝：成品精灵从不重新缩放。"""
    folder = Path(frames_dir)
    if not folder.is_dir():
        raise FinishError(f"frames folder not found: {folder}")
    if (folder / "frames").is_dir():
        folder = folder / "frames"
    for manifest in (folder / FINISH_FILE, folder.parent / FINISH_FILE):
        if manifest.is_file():
            raise FinishError(f"{folder} holds finished frames ({manifest.name}); finish from the registered frames: "
                              "a finished sprite is never rescaled")
    files = frame_files(folder, pattern)
    if not files:
        raise FinishError(f"no frames matching {pattern} in {folder}")
    registration = next((candidate for candidate in (folder / "registration.json",
                                                      folder.parent / "registration.json")
                         if candidate.is_file()), None)
    return folder, files, registration


# --------------------------------------------------------------------------- body and scale

@dataclass(frozen=True)
class Body:
    """50% 透明度轮廓里的身体：一行至少 ``min_run`` 像素的行决定头顶线和脚底线。"""

    top: int
    ground: int
    area: int
    stance_x: float                 # ground-contact midpoint (continuous px)
    centroid: tuple[float, float]   # mean pixel centre (continuous px)

    @property
    def height(self) -> int:
        return self.ground - self.top


def measure_body(alpha: NDArray[Any], min_run: int = REST_MIN_RUN) -> Body | None:
    """量身体（pixelate.py ``_sil``）：面积、脚底线（在至少 ``min_run`` 像素的最低一行下面，零星的点不算）、
    头顶、质心，以及脚底线上方触地带的站位中点。空图返回 None。"""
    mask = np.asarray(alpha) > CONTOUR
    counts = mask.sum(axis=1)
    rows = np.flatnonzero(counts >= min_run)
    if rows.size == 0:
        rows = np.flatnonzero(counts > 0)
        if rows.size == 0:
            return None
    top, ground = int(rows[0]), int(rows[-1]) + 1
    band = max(2, core_files.round_half_up(STANCE_BAND * (ground - top)))
    contact = np.flatnonzero(mask[max(0, ground - band):ground].any(axis=0))
    ys, xs = np.nonzero(mask)
    return Body(top, ground, int(xs.size), (int(contact[0]) + int(contact[-1]) + 1) / 2,
                (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5))


@dataclass(frozen=True)
class ScalePlan:
    scale: float
    source: str                     # "target-height" or "scale-ref"
    target_height: float            # rest-pose body height in output px at the base (1x) size
    reference: dict[str, Any] | None
    reference_path: Path | None
    checks: tuple[dict[str, Any], ...]


def load_finish(value: Mapping[str, Any] | core_files.StrPath) -> tuple[dict[str, Any], Path | None]:
    """读一份 finish.json：可以是字典、finish.json 的路径或后期的输出目录。返回文档和它的路径（字典时 None）。"""
    path: Path | None
    if isinstance(value, Mapping):
        document: Any = dict(value)
        path = None
    else:
        path = Path(value)
        if path.is_dir():
            path = path / FINISH_FILE
        if not path.is_file():
            raise FinishError(f"finish.json not found: {path}")
        try:
            document = core_files.read_json(path)
        except ValueError as error:
            raise FinishError(f"{path.name} is not valid JSON: {error}") from None
    if not isinstance(document, dict) or document.get("schema") != FINISH_SCHEMA:
        raise FinishError(f"not a {FINISH_SCHEMA} document: {path or 'mapping'}")
    return document, path


def plan_scale(body: Body, target_height: float | None, scale_ref: Mapping[str, Any] | core_files.StrPath | None,
               *, area_norm: bool = True, character: str | None = None) -> ScalePlan:
    """缩放比例：目标高度 / 休息姿势身高；或者（pixelate.py prep_vframes）参照片段的比例乘以
    sqrt(参照休息面积 / 这段休息面积)，修正量限在 +-3%；``area_norm=False`` 时直接用参照的比例。"""
    if (target_height is None) == (scale_ref is None):
        raise FinishError("give a target height or a scale reference (exactly one of them)")
    if target_height is not None:
        target = float(target_height)
        if not math.isfinite(target) or target <= 0:
            raise FinishError(f"target height must be a positive number of output px, got {target_height!r}")
        return ScalePlan(target / body.height, "target-height", target, None, None, ())
    assert scale_ref is not None
    document, path = load_finish(scale_ref)
    try:
        ref_scale = float(document["scale"])
        ref_area = float(document["rest"]["areaPx"])
    except (KeyError, TypeError, ValueError):
        raise FinishError("the scale reference lacks scale or rest.areaPx; re-finish it with this tool") from None
    if not (math.isfinite(ref_scale) and ref_scale > 0 and math.isfinite(ref_area) and ref_area > 0):
        raise FinishError("the scale reference has a non-positive scale or rest area")
    ref_character = document.get("character")
    if character and ref_character and str(character) != str(ref_character):
        raise FinishError(f"the scale reference belongs to character {ref_character!r}, not {character!r}; "
                          "scale-ref inherits a scale within one character")
    correction = math.sqrt(ref_area / body.area)
    applied = min(1.0 + SCALE_REF_CLAMP, max(1.0 - SCALE_REF_CLAMP, correction)) if area_norm else 1.0
    scale = ref_scale * applied
    checks = []
    if area_norm:
        checks.append(qa_check("scale-ref-area", round(correction - 1.0, 5), SCALE_REF_WARN,
                               abs(correction - 1.0) <= SCALE_REF_WARN, warn=True,
                               note="sqrt(reference rest area / rest area) - 1; beyond 1% the rest frame may not be "
                                    "the base still"))
        checks.append(qa_check("scale-ref-clamp", round(correction, 5),
                               [1.0 - SCALE_REF_CLAMP, 1.0 + SCALE_REF_CLAMP], applied == correction, warn=True))
    reference = {"clip": document.get("clip"), "character": ref_character, "scale": ref_scale,
                 "restAreaPx": ref_area, "areaRatio": round(body.area / ref_area, 6),
                 "correction": round(correction, 6), "applied": round(applied, 6),
                 "clamped": bool(area_norm and applied != correction), "areaNorm": bool(area_norm)}
    return ScalePlan(scale, "scale-ref", body.height * scale, reference, path, tuple(checks))


# --------------------------------------------------------------------------- flicker and pictures

def flicker(states: Sequence[NDArray[Any]], sources: Sequence[U8], *, transparent: int | None,
            loop: bool) -> dict[str, Any] | None:
    """Mean counts per consecutive frame pair (plus last -> first for a cycle).

    ``alphaFlipsPerPair``: pixels whose opacity toggles (pixel: binary alpha; hd: the 50% contour).
    ``indexFlipsPerPair``: pixels opaque in both frames whose palette index changes (pixel only).
    ``noiseFlipsPerPair``: either change where the finished source barely moved (OKLab dE < 0.02 and
    alpha within 5%): pure flicker. ``edgeFlipsPerPair``: the opacity toggles among those, the
    silhouette-edge flicker. Real motion counts in the first two, never in the last two.
    """
    count = len(states)
    if count < 2:
        return None
    pairs = [(index - 1, index) for index in range(1, count)]
    if loop and count > 2:
        pairs.append((count - 1, 0))
    labs = [fp.to_oklab(frame[..., :3]) for frame in sources]
    alphas = [frame[..., 3].astype(np.int16) for frame in sources]
    still_limit = np.float32(fp.STILL_DELTA_E ** 2)
    alpha_total = index_total = noise_total = edge_total = 0
    for first, second in pairs:
        a, b = states[first], states[second]
        if transparent is None:
            opaque_a, opaque_b = a > CONTOUR, b > CONTOUR
            changed = np.zeros(a.shape, bool)
        else:
            opaque_a, opaque_b = a != transparent, b != transparent
            changed = opaque_a & opaque_b & (a != b)
        toggled = opaque_a ^ opaque_b
        still = ((((labs[second] - labs[first]) ** 2).sum(-1) < still_limit)
                 & (np.abs(alphas[second] - alphas[first]) < STILL_ALPHA))
        alpha_total += int(toggled.sum())
        index_total += int(changed.sum())
        noise_total += int((still & (toggled | changed)).sum())
        edge_total += int((still & toggled).sum())
    total = len(pairs)
    return {"pairs": total, "alphaFlipsPerPair": round(alpha_total / total, 3),
            "indexFlipsPerPair": None if transparent is None else round(index_total / total, 3),
            "noiseFlipsPerPair": round(noise_total / total, 3), "edgeFlipsPerPair": round(edge_total / total, 3)}


def zoom(frame: U8, factor: int) -> U8:
    """Integer nearest zoom of a REVIEW picture (never of a delivered frame)."""
    return frame if factor == 1 else np.repeat(np.repeat(frame, factor, axis=0), factor, axis=1)


def composite(canvas: F32, sprite: U8, x: int, y: int) -> None:
    """Straight-alpha ``sprite`` over the float RGB ``canvas`` at (x, y), clipped to the canvas."""
    height, width = sprite.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + width), min(canvas.shape[0], y + height)
    if x0 >= x1 or y0 >= y1:
        return
    part = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = part[..., 3:4].astype(np.float32) / 255.0
    region = canvas[y0:y1, x0:x1]
    region *= 1.0 - alpha
    region += part[..., :3].astype(np.float32) * alpha


def rgb8(canvas: F32) -> U8:
    return np.clip(np.floor(canvas + 0.5), 0, 255).astype(np.uint8)


def contact_sheet(frames: Sequence[U8]) -> U8:
    """审阅用的接触表：所有帧并排，1 倍一行，放得下 4096 像素宽时再来一行 3 倍（否则 2 倍），最近邻放大。"""
    height, width = int(frames[0].shape[0]), int(frames[0].shape[1])
    gap = 4

    def row_width(zoom_factor: int) -> int:
        return gap + len(frames) * (width * zoom_factor + gap)

    zooms = [1, *[factor for factor in (3, 2) if row_width(factor) <= SHEET_MAX_WIDTH][:1]]
    canvas = np.empty((gap + sum(height * factor + gap for factor in zooms), max(map(row_width, zooms)), 3),
                      np.float32)
    canvas[...] = BACKGROUND
    y = gap
    for factor in zooms:
        x = gap
        for frame in frames:
            composite(canvas, zoom(frame, factor), x, y)
            x += width * factor + gap
        y += height * factor + gap
    return rgb8(canvas)


def contact_indices(count: int) -> list[int]:
    """接触表上放哪几帧：最多 CONTACT_FRAMES 帧，均匀分布。"""
    shown = min(CONTACT_FRAMES, count)
    return sorted({core_files.round_half_up(i * (count - 1) / max(1, shown - 1)) for i in range(shown)})


# --------------------------------------------------------------------------- the fixed canvas

def parse_canvas(value: str | Sequence[Any] | None) -> tuple[int, int] | None:
    """``"48x64"``（或一对数）转成 (48, 64)；None 还是 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*[xX,]\s*(\d+)\s*", value)
        if not match:
            raise FinishError(f"canvas {value!r} must be WIDTHxHEIGHT, such as 48x64")
        width, height = int(match.group(1)), int(match.group(2))
    else:
        try:
            width, height = (int(item) for item in value)
        except (TypeError, ValueError):
            raise FinishError(f"canvas {value!r} must be a width and a height") from None
    if width < 4 or height < 4:
        raise FinishError(f"canvas {width}x{height} is too small (at least 4x4)")
    return width, height


def parse_point(value: str | Sequence[Any] | None, name: str = "canvas anchor") -> tuple[int, int] | None:
    """``"30,70"``（或一对数）转成 (30, 70)；None 还是 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(-?\d+)\s*,\s*(-?\d+)\s*", value)
        if not match:
            raise FinishError(f"{name} {value!r} must be X,Y in whole output px")
        return int(match.group(1)), int(match.group(2))
    try:
        x, y = (int(item) for item in value)
    except (TypeError, ValueError):
        raise FinishError(f"{name} {value!r} must be X,Y in whole output px") from None
    return x, y


def canvas_window(content: Box, anchor: tuple[int, int], canvas: tuple[int, int],
                  canvas_anchor: tuple[int, int] | None) -> tuple[Box | None, tuple[int, int], float]:
    """Where a ``canvas`` cell sits on a full grid: ((x0, y0, x1, y1) on the grid or None when the content
    does not fit, the anchor inside the cell, the scale factor that would make it fit).

    ``content`` is the union box of everything drawn (outline included) on the grid and ``anchor`` the grid
    anchor. Without ``canvas_anchor`` the anchor goes to the cell's centre column and one px above its bottom
    edge, then moves the least that keeps the content inside the cell."""
    width, height = canvas
    left, right = anchor[0] - content[0], content[2] - anchor[0]
    top, bottom = anchor[1] - content[1], content[3] - anchor[1]
    if canvas_anchor is None:
        fits = left + right <= width and top + bottom <= height
        x = min(max(width // 2, left), width - right)
        y = min(max(height - 1, top), height - bottom)
    else:
        x, y = canvas_anchor
        fits = left <= x and right <= width - x and top <= y and bottom <= height - y
    if not fits:
        if canvas_anchor is None:
            factors = [width / max(1, left + right), height / max(1, top + bottom)]
        else:
            factors = [x / left if left > 0 else math.inf, (width - x) / right if right > 0 else math.inf,
                       y / top if top > 0 else math.inf, (height - y) / bottom if bottom > 0 else math.inf]
        return None, (x, y), max(0.0, min(factors))
    return (anchor[0] - x, anchor[1] - y, anchor[0] - x + width, anchor[1] - y + height), (x, y), 1.0


def cut_window(frame: NDArray[Any], box: Box) -> NDArray[Any]:
    """``frame[y0:y1, x0:x1]`` with transparent padding where the box leaves the frame."""
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0, *frame.shape[2:]), frame.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if sx0 < sx1 and sy0 < sy1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


def source_extents(files: Sequence[Path], anchor_src: Sequence[float]) -> tuple[float, float, float, float]:
    """(left, right, top, bottom) source px of the union of every frame's visible pixels (alpha above the hygiene
    floor) around the anchor."""
    box: tuple[int, int, int, int] | None = None
    for path in files:
        with Image.open(path) as image:
            frame_box = image.convert("RGBA").getchannel("A").point(
                lambda v: 255 if v > HYGIENE_FLOOR else 0).getbbox()
        if frame_box:
            box = frame_box if box is None else (min(box[0], frame_box[0]), min(box[1], frame_box[1]),
                                                 max(box[2], frame_box[2]), max(box[3], frame_box[3]))
    if box is None:
        raise FinishError("every source frame is empty")
    fx, fy = anchor_src
    return max(0.0, fx - box[0]), max(0.0, box[2] - fx), max(0.0, fy - box[1]), max(0.0, box[3] - fy)


def fit_scale(extents: tuple[float, float, float, float], scale: float, canvas: tuple[int, int],
              canvas_anchor: tuple[int, int] | None, fixed: int) -> float:
    """The largest scale (at most ``scale``) at which content of source ``extents`` (left, right, top,
    bottom around the anchor) plus ``fixed`` output px on every side fits the canvas (the anchor free, or
    at ``canvas_anchor``)."""
    left, right, top, bottom = extents
    width, height = canvas
    if canvas_anchor is None:
        limits = [(width - 2 * fixed) / max(left + right, 1e-9), (height - 2 * fixed) / max(top + bottom, 1e-9)]
    else:
        x, y = canvas_anchor
        limits = [(x - fixed) / left if left > 0 else math.inf, (width - x - fixed) / right if right > 0 else math.inf,
                  (y - fixed) / top if top > 0 else math.inf, (height - y - fixed) / bottom if bottom > 0 else math.inf]
    return max(0.0, min([scale, *limits]))


# --------------------------------------------------------------------------- palettes

def resolve_palette(palette: Any) -> tuple[fp.Palette, Path | None]:
    """调色板文件（.json .gpl .hex .pal）、``Palette`` 或调色板字典；文件时连同它的路径。"""
    try:
        if isinstance(palette, (str, os.PathLike)):
            return fp.read_palette(palette), Path(palette)
        return fp.as_palette(palette), None
    except fp.PaletteError as error:
        raise FinishError(str(error)) from None


def quantize_maps(frames: list[U8], pal: fp.Palette, loop_policy: str, margin: float, orphans: int,
                  baseline_frames: Sequence[U8] | None = None
                  ) -> tuple[list[fp.IndexMap], list[dict[str, int]], list[fp.IndexMap]]:
    """Hysteresis index maps with their per-frame stats, and the per-frame nearest baseline maps (of
    ``baseline_frames`` when given: hibit's majority maps made without hysteresis)."""
    maps, stats = fp.quantize_sequence(frames, pal, loop=loop_policy == "cycle", pingpong=loop_policy == "pingpong",
                                       return_stats=True, margin=margin, alpha_threshold=PIXEL_ALPHA,
                                       orphans=orphans, despeckle=True)
    baseline = [fp.quantize_sequence([frame], pal, loop=False, margin=margin, alpha_threshold=PIXEL_ALPHA,
                                     orphans=orphans, despeckle=True)[0]
                for frame in (frames if baseline_frames is None else baseline_frames)]
    return maps[:len(frames)], stats, baseline


def build_indexed_sheet(maps: Sequence[fp.IndexMap], slot: int) -> tuple[fp.IndexMap, int, int]:
    """把序号图拼成一张索引色序列图，返回图、列数、行数。"""
    height, width = maps[0].shape
    columns = max(1, min(len(maps), SHEET_MAX_WIDTH // width))
    rows = (len(maps) + columns - 1) // columns
    sheet = np.full((rows * height, columns * width), slot, np.uint8)
    for index, frame in enumerate(maps):
        row, column = divmod(index, columns)
        sheet[row * height:(row + 1) * height, column * width:(column + 1) * width] = frame
    return sheet, columns, rows


# --------------------------------------------------------------------------- publishing new files

def refuse_existing(path: core_files.StrPath, what: str = "file") -> Path:
    """目标的绝对路径；已经存在时抛 FileExistsError（从不覆盖）。"""
    target = Path(path)
    final = target.parent.resolve() / target.name
    if os.path.lexists(final):
        raise FileExistsError(errno.EEXIST, f"Refusing to replace existing {what}", str(final))
    return final


def stage_dir(final: Path) -> Path:
    """在 ``final`` 旁边建一个临时的暂存目录。"""
    final.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{final.name}.stage-", dir=final.parent))


def publish_files(pairs: Sequence[tuple[Path, Path]]) -> None:
    """Publish staged files without replacing anything; roll back the ones published when a later one fails."""
    done: list[Path] = []
    try:
        for staged, final in pairs:
            core_files.publish_file_no_replace(staged, final)
            done.append(final)
    except BaseException:
        for final in done:
            final.unlink(missing_ok=True)
        raise


def remove_stage(stage: Path) -> None:
    shutil.rmtree(stage, ignore_errors=True)
