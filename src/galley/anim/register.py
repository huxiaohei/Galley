"""对位：把视频抠好的帧按准备输入时记下的那一个变换搬回原画的画布上，再加上角色档案和局部修色。

- `register_frames`：把抠好的帧（直通透明度 RGBA）用 prepare 记下的那一个固定变换的逆映射回原画画布：
  预乘重采样；动作边距只扩大画布、平移对位点，不缩小人物；可选按整像素锁脚底（feet）、锁水平位置
  （x 或 hip）；人物（actor）或特效（fx）两种处理（特效有边缘淡出、开头淡入、结尾溶解和 displayScale）；
  最后清掉 alpha <= 4 的看不见的重采样光晕。对位质检通过后，在新目录里写 frames/、registration.json
  和 review-contact.png。
- `write_profile`：从对位好的几段动作写一份角色档案（video2dsprite.character_profile.v1），以后的动作
  用 ``character_profile`` 继承它。
- `validate_profile`：拿角色档案检查几段对位结果，并报告每段静止姿势的脚底线（nativeFootBottomRange）。
- `palette_repair`：把给定区域里不属于原画调色的闪光改成从原画取的颜色；透明度不动，写一份审计报告。

对位靠的是"摆放时就定好"，不是逐帧量外框：一段视频的每一帧用同一个缩放和平移，所以姿势、高度和
着地的变化都保留下来。对一段原始视频的数值初检在 gates.py。

上游：agent-sprite-forge 0.7.0 的 video2dsprite/scripts/register_clip.py（qc 子命令拆到 gates.py）。
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from galley.anim import matte
from galley.anim import prepare as prep
from galley.anim.actions import ACTIONS, default_padding
from galley.core import files as core_files
from galley.core.files import StrPath
from galley.image import raster

U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]
Mask = npt.NDArray[np.bool_]

TOOL_NAME = "register_clip"
TOOL_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
REGISTRATION_SCHEMA = "video2dsprite.registration.v1"
PROFILE_SCHEMA = "video2dsprite.character_profile.v1"
PALETTE_REPAIR_SCHEMA = "video2dsprite.palette_repair.v1"
REGISTRATION_FILE = "registration.json"
PALETTE_REPAIR_FILE = "palette-repair.json"

FITS = ("auto", "stretch", "cover", "contain")
LOCKS = ("feet", "x", "hip")
PROFILES = ("actor", "fx")
THRESHOLD = raster.ALPHA_GEOMETRY_THRESHOLD   # subject pixels: alpha > 16 (edge and overflow checks)
CONTOUR = 127   # body measurements compared with the crisp master use the 50% alpha contour,
                # which resampling blur leaves in place (alpha > 16 grows a resampled body by ~1 px a side)

DEFAULT_MAX_ANCHOR_ERROR = 2.0    # output px between the rest frame and the master (same measurement)
DEFAULT_MAX_SCALE_ERROR = 0.03    # amber-quay measured 2.2-4.8% body-scale pumping as visible
DEFAULT_GROUND_MIN_RUN = 3        # px a row needs to count as the ground line (ignores specks)
LOCK_MARGIN = 0.06                # locked frames are registered once with this much room (share of the canvas)
EDGE_BAND = 6                      # px of the video border where touching pixels are counted for max_edge_share
FX_EDGE_FADE = 0.085              # Dusk FX: 46 px boundary falloff on a 540 px canvas
FX_FADE_IN_FRAMES = 2             # Dusk FX: transparent first frame, 50 ms appearance
FX_DISSOLVE_TAIL = 0.2            # Dusk FX: final 20% alpha dissolve, at least 4 frames
FX_DISSOLVE_MIN_FRAMES = 4
DEFAULT_SCALE_TOLERANCE = 0.005   # relative referenceScale tolerance between clips of one character
HYGIENE_FLOOR = 4                 # D18: registered frames lose alpha <= 4 (raster.alpha_hygiene floor)
MATTE_MODES = ("soft", "dominance", "binary")


class RegistrationQAError(ValueError):
    """对位质检没过；什么也没写。``grown_padding`` 不为 None 时，没过的只有 canvas-overflow，
    把 action_padding 换成它（每边按需要扩大，L,T,R,B 原画像素）就放得下。"""

    def __init__(self, message: str, grown_padding: tuple[int, int, int, int] | None = None) -> None:
        super().__init__(message)
        self.grown_padding = grown_padding


class ProfileValidationError(ValueError):
    """角色档案检查没过；``summary`` 是完整的检查结果（和通过时返回的结构一样）。"""

    def __init__(self, message: str, summary: dict[str, Any]) -> None:
        super().__init__(message)
        self.summary = summary


# --------------------------------------------------------------------------- small helpers

_round_half_up = core_files.round_half_up  # floor(value + 1/2), never banker's rounding (D30)


def _natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def list_frames(directory: StrPath, pattern: str = "*.png") -> list[Path]:
    """文件夹里的帧，按自然顺序（frame_2 在 frame_10 前面）；没有帧时抛 ValueError。"""
    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError(f"Frames folder not found: {folder}")
    found = sorted((path for path in folder.glob(pattern) if path.is_file()), key=_natural_key)
    if not found:
        raise ValueError(f"No frames matching {pattern} in {folder}")
    return found


def ref_path(path: StrPath, base: StrPath) -> str:
    """Manifest-relative POSIX path, or just the file name when no relative path exists
    (another drive): manifests never hold absolute paths (core_files.manifest_path, D30)."""
    return core_files.manifest_path(path, base)


def load_pixels(path: Path) -> tuple[U8, str]:
    """一帧的 RGBA 像素和它的 sha256。"""
    image, info = raster.load_rgba(path)
    return np.asarray(image, dtype=np.uint8), str(info["sha256"])


def mask_bbox(mask: Mask) -> tuple[int, int, int, int] | None:
    """掩码的外框 (x0, y0, x1, y1)，半开；空掩码返回 None。"""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def _positive(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} needs a positive number; got {value!r}")
    return value


def _fraction(value: float, name: str) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} needs a number from 0 to 1; got {value!r}")
    return value


def _non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} needs an integer >= 0; got {value!r}")
    return value


# --------------------------------------------------------------------------- the job

@dataclass(frozen=True)
class Job:
    """registration_job.v1 plus the geometry derived from it."""

    path: Path
    sha256: str
    data: dict[str, Any]
    master_path: Path
    master_sha256: str
    master_size: tuple[int, int]
    view_box: tuple[int, int, int, int] | None
    source_size: tuple[int, int]
    source_anchor: tuple[float, float]
    canvas: tuple[int, int]
    scale: float
    offset: tuple[float, float]
    key: str
    key_rgb: tuple[int, int, int]
    padding: tuple[int, int, int, int]
    action: str
    returns_to_rest: bool
    pixel_art: bool
    anchor_mode: str
    margin: float


def _pair_ok(value: Any, *, positive: bool, integer: bool) -> bool:
    ok = isinstance(value, list) and len(value) == 2 and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in value)
    if ok and integer:
        ok = all(float(item).is_integer() for item in value)
    if ok and positive:
        ok = all(item > 0 for item in value)
    return ok


def _pair_error(value: Any, name: str, *, positive: bool, integer: bool) -> ValueError:
    return ValueError(f"The job's {name} must be two {'positive ' if positive else ''}"
                      f"{'integers' if integer else 'numbers'}; got {value!r}")


def _pair(value: Any, name: str) -> tuple[float, float]:
    if not _pair_ok(value, positive=False, integer=False):
        raise _pair_error(value, name, positive=False, integer=False)
    return float(value[0]), float(value[1])


def _size_pair(value: Any, name: str) -> tuple[int, int]:
    if not _pair_ok(value, positive=True, integer=True):
        raise _pair_error(value, name, positive=True, integer=True)
    return int(value[0]), int(value[1])


def _job_key(value: Any) -> str:
    """The job's keyColor as a key name or #rrggbb (the key actually used, never auto)."""
    if isinstance(value, list) and len(value) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in value):
        return "#" + "".join(f"{int(v):02x}" for v in value)
    if isinstance(value, str) and value.strip().lower() != "auto":
        try:
            return prep.normalise_key(value)
        except ValueError:
            pass
    raise ValueError(f"The job's keyColor must be the key used: magenta, green, blue, #rrggbb or [r, g, b]; "
                     f"got {value!r}")


def load_job(path: StrPath) -> Job:
    """读 registration_job.v1（prepare_input 写的，或只写了必填字段的手写版），算出原画画布、对位点和变换。"""
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = core_files.parse_json(raw)  # UTF-8 with or without a BOM (D28)
    except ValueError:
        raise ValueError(f"{path.name} is not valid JSON") from None
    if not isinstance(data, dict) or data.get("schema") != prep.JOB_SCHEMA:
        raise ValueError(f"{path.name} is not a {prep.JOB_SCHEMA} document")
    master = data.get("master")
    if not (isinstance(master, dict) and isinstance(master.get("path"), str)
            and isinstance(master.get("sha256"), str)):
        raise ValueError("The job needs master.path and master.sha256")
    master_size = _size_pair(master.get("size"), "master.size")
    master_anchor = _pair(master.get("anchor"), "master.anchor")
    view_box: tuple[int, int, int, int] | None = None
    origin = (0.0, 0.0)
    source_size = master_size
    if master.get("viewBox") is not None:
        box = master["viewBox"]
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, int) for v in box)
                and 0 <= box[0] < box[2] <= master_size[0] and 0 <= box[1] < box[3] <= master_size[1]):
            raise ValueError(f"The job's master.viewBox must be an integer box inside the master; got {box!r}")
        view_box = (box[0], box[1], box[2], box[3])
        origin = (float(box[0]), float(box[1]))
        source_size = (box[2] - box[0], box[3] - box[1])
    source_anchor = (master_anchor[0] - origin[0], master_anchor[1] - origin[1])
    if "sourceSize" in data and _size_pair(data["sourceSize"], "sourceSize") != source_size:
        raise ValueError("The job's sourceSize disagrees with master.size/viewBox")
    if "sourceAnchor" in data:
        stated = _pair(data["sourceAnchor"], "sourceAnchor")
        if max(abs(stated[0] - source_anchor[0]), abs(stated[1] - source_anchor[1])) > 1e-6:
            raise ValueError("The job's sourceAnchor disagrees with master.anchor and viewBox")
    canvas = _size_pair(data.get("referenceCanvas"), "referenceCanvas")
    scale = data.get("referenceScale")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"The job's referenceScale must be a positive number; got {scale!r}")
    offset = _pair(data.get("referenceOffset"), "referenceOffset")
    padding = data.get("padding")
    if not (isinstance(padding, list) and len(padding) == 4 and all(isinstance(v, int) and v >= 0 for v in padding)):
        raise ValueError(f"The job's padding must be four integers >= 0; got {padding!r}")
    key = _job_key(data.get("keyColor"))
    action = str(data.get("action") or "")
    if not action:
        raise ValueError("The job needs an action")
    template = ACTIONS.get(action)
    stated_returns = data.get("returnsToRest")
    returns = stated_returns if isinstance(stated_returns, bool) else bool(template and template.returns_to_rest)
    master_path = (path.parent / master["path"]).resolve()
    margin = data.get("margin", prep.DEFAULT_MARGIN)
    return Job(path=path.resolve(), sha256=core_files.sha256_bytes(raw), data=data, master_path=master_path,
               master_sha256=master["sha256"], master_size=master_size, view_box=view_box,
               source_size=source_size, source_anchor=source_anchor, canvas=canvas, scale=float(scale),
               offset=offset, key=key, key_rgb=prep.key_rgb(key),
               padding=(padding[0], padding[1], padding[2], padding[3]), action=action,
               returns_to_rest=returns, pixel_art=bool(data.get("pixelArt", False)),
               anchor_mode=str(data.get("anchorMode") or "stance"),
               margin=float(margin) if isinstance(margin, (int, float)) else float(prep.DEFAULT_MARGIN))


def load_master_view(job: Job) -> U8:
    """The master (or its view box) as RGBA, after checking it is the file the job was made from."""
    if not job.master_path.is_file():
        raise ValueError(f"The job's master {job.data['master']['path']} is not next to {job.path.name}")
    pixels, digest = load_pixels(job.master_path)
    if digest != job.master_sha256:
        raise ValueError(f"{job.master_path.name} changed since the job was prepared (sha256 mismatch)")
    if job.view_box:
        x0, y0, x1, y1 = job.view_box
        pixels = pixels[y0:y1, x0:x1]
    return np.ascontiguousarray(pixels)


def measure_mode(job: Job) -> str:
    """The anchor measurement used for rest checks (explicit anchors are compared in stance mode)."""
    return job.anchor_mode if job.anchor_mode in raster.ANCHOR_MODES else "stance"


# --------------------------------------------------------------------------- the transform

@dataclass(frozen=True)
class VideoFit:
    """How the provider canvas maps onto the returned video: video = k * reference + c."""

    requested: str
    applied: str
    size: tuple[int, int]
    k: tuple[float, float]
    c: tuple[float, float]


def video_fit(canvas: Sequence[int], size: Sequence[int], fit: str) -> VideoFit:
    """stretch: separate x/y factors (sx = W/1280, sy = H/720). cover: one factor, centred
    crop (Grok's 1264x720 from 1280x720 is a fixed centre crop). contain: one factor,
    centred letterbox. auto: one factor when the aspect ratios match (960x960 from a square
    input), otherwise cover."""
    (ref_w, ref_h), (width, height) = canvas, size
    ratio_x, ratio_y = width / ref_w, height / ref_h
    same_aspect = width * ref_h == height * ref_w
    applied = ("uniform" if same_aspect else "cover") if fit == "auto" else fit
    if applied == "stretch":
        return VideoFit(fit, applied, (width, height), (ratio_x, ratio_y), (0.0, 0.0))
    factor = ratio_x if applied == "uniform" else (max if applied == "cover" else min)(ratio_x, ratio_y)
    centre = ((width - factor * ref_w) / 2, (height - factor * ref_h) / 2)
    return VideoFit(fit, applied, (width, height), (factor, factor), centre)


def anchor_in_video(job: Job, fit: VideoFit) -> tuple[float, float]:
    """Video position of the source anchor: k * (offset + scale * anchor) + c."""
    ax, ay = job.source_anchor
    return (fit.k[0] * (job.offset[0] + job.scale * ax) + fit.c[0],
            fit.k[1] * (job.offset[1] + job.scale * ay) + fit.c[1])


def output_scale(job: Job, fit: VideoFit) -> tuple[float, float]:
    """Output px per video px on each axis."""
    return 1.0 / (fit.k[0] * job.scale), 1.0 / (fit.k[1] * job.scale)


def video_to_output(job: Job, fit: VideoFit, padding: Sequence[int], point: Sequence[float],
                    shift: Sequence[int] = (0, 0)) -> tuple[float, float]:
    sx, sy = output_scale(job, fit)
    vx, vy = anchor_in_video(job, fit)
    return (job.source_anchor[0] + padding[0] + shift[0] + (point[0] - vx) * sx,
            job.source_anchor[1] + padding[1] + shift[1] + (point[1] - vy) * sy)


def _local_unpremultiply(planes: Sequence[npt.NDArray[Any]]) -> U8:
    """forge_core's unpremultiply: colour divided by the unclipped alpha, RGB zeroed under alpha 0."""
    alpha = planes[3]
    alpha8 = np.floor(np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    premultiplied = np.clip(np.stack(planes[:3], axis=-1), 0.0, None)
    rgb = np.clip(np.floor(premultiplied / np.maximum(alpha, 1e-6)[..., None] + 0.5), 0, 255).astype(np.uint8)
    rgb[alpha8 == 0] = 0
    return np.dstack([rgb, alpha8])


_LOCAL_FILTERS = {"box": (Image.Resampling.BOX, 0.5), "lanczos": (Image.Resampling.LANCZOS, 3.0)}


def _local_resample_anisotropic(pixels: U8, scale_xy: Sequence[float], resampler: str,
                                anchor_src: Sequence[float], anchor_dst: Sequence[float],
                                out_size: Sequence[int]) -> U8:
    """raster.resample_rgba's anchor-pinned path with separate x and y scales.

    Needed only for fit stretch with a provider that changed the aspect ratio
    (handoff section 6 asks to promote it as resample_rgba(scale=(sx, sy))). Same
    premultiplied float planes, the same box filter for reductions of 2x or more and
    the same padded canvas, so Pillow never renormalises a clipped window.
    """
    if resampler == "nearest":
        raise ValueError("nearest needs one integer scale; a stretched fit has two scales (use lanczos or box)")
    scale_x, scale_y = float(scale_xy[0]), float(scale_xy[1])
    resample_filter, support = _LOCAL_FILTERS["box" if resampler == "box" or min(scale_x, scale_y) <= 0.5
                                              else resampler]
    pad_x = math.ceil(support * max(1.0, 1.0 / scale_x)) + 2
    pad_y = math.ceil(support * max(1.0, 1.0 / scale_y)) + 2
    base_x, base_y = math.floor(anchor_src[0]), math.floor(anchor_src[1])
    left = anchor_src[0] - base_x - anchor_dst[0] / scale_x
    top = anchor_src[1] - base_y - anchor_dst[1] / scale_y
    span_x, span_y = out_size[0] / scale_x, out_size[1] / scale_y
    col0, row0 = math.floor(left) - pad_x, math.floor(top) - pad_y
    col1, row1 = math.ceil(left + span_x) + pad_x, math.ceil(top + span_y) + pad_y
    canvas = np.zeros((row1 - row0, col1 - col0, 4), np.float32)
    height, width = pixels.shape[:2]
    src_x0, src_x1 = max(0, base_x + col0), min(width, base_x + col1)
    src_y0, src_y1 = max(0, base_y + row0), min(height, base_y + row1)
    if src_x0 < src_x1 and src_y0 < src_y1:
        region = pixels[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
        alpha = region[..., 3:] / 255.0
        cy, cx = src_y0 - (base_y + row0), src_x0 - (base_x + col0)
        canvas[cy:cy + region.shape[0], cx:cx + region.shape[1], :3] = region[..., :3] * alpha
        canvas[cy:cy + region.shape[0], cx:cx + region.shape[1], 3] = alpha[..., 0]
    box = (left - col0, top - row0, left - col0 + span_x, top - row0 + span_y)
    size = (int(out_size[0]), int(out_size[1]))
    planes = [np.asarray(Image.fromarray(np.ascontiguousarray(canvas[..., channel])).resize(
        size, resample_filter, box=box)) for channel in range(4)]
    return _local_unpremultiply(planes)


def register_frame(pixels: U8, job: Job, fit: VideoFit, padding: Sequence[int],
                   out_size: Sequence[int], resampler: str, shift: Sequence[int] = (0, 0)) -> U8:
    """One frame through the clip's single inverse transform: the job anchor lands exactly
    on (anchor + padding + shift) with the exact scale (premultiplied, grid pinned)."""
    scale_x, scale_y = output_scale(job, fit)
    source = anchor_in_video(job, fit)
    target = (job.source_anchor[0] + padding[0] + shift[0], job.source_anchor[1] + padding[1] + shift[1])
    if scale_x == scale_y:
        return np.asarray(raster.resample_rgba(pixels, scale_x, resampler, anchor_src=source, anchor_dst=target,
                                               out_size=tuple(out_size)), dtype=np.uint8)
    return _local_resample_anisotropic(pixels, (scale_x, scale_y), resampler, source, target, out_size)


def place_in_video(view: U8, job: Job, fit: VideoFit) -> U8:
    """The master as the provider was asked to reproduce it, in video px (perfect matte)."""
    scale = (fit.k[0] * job.scale, fit.k[1] * job.scale)
    target = (fit.k[0] * job.offset[0] + fit.c[0], fit.k[1] * job.offset[1] + fit.c[1])
    if scale[0] == scale[1]:
        integral = all(float(value).is_integer() for value in (scale[0], *target))
        resampler = "nearest" if job.pixel_art and integral else "lanczos"
        return np.asarray(raster.resample_rgba(view, scale[0], resampler, anchor_src=(0.0, 0.0),
                                               anchor_dst=target, out_size=fit.size), dtype=np.uint8)
    return _local_resample_anisotropic(view, scale, "lanczos", (0.0, 0.0), target, fit.size)


# --------------------------------------------------------------------------- silhouette measurements

@dataclass(frozen=True)
class Silhouette:
    """The body inside the 50% alpha contour."""

    mask: Mask
    box: tuple[int, int, int, int]
    ground: int        # bottom edge of the lowest row with >= min_run body px
    centroid_x: float
    area: int

    @property
    def height(self) -> int:
        return self.ground - self.box[1]


def silhouette(alpha: U8, min_run: int) -> Silhouette | None:
    """透明度 > 127 的人形：外框、地面线、重心 x、面积；空帧返回 None。"""
    mask = alpha > CONTOUR
    box = mask_bbox(mask)
    if box is None:
        return None
    try:
        ground = raster.ground_row(mask, min_run=min_run)
    except ValueError:
        ground = box[3]
    columns = np.nonzero(mask)[1]
    return Silhouette(mask, box, ground, float(columns.mean()) + 0.5, int(columns.size))


def hip_x(mask: Mask, ground: float, height: float) -> float | None:
    """Body root x (game-opus55 _hip): per row of the hip band (0.55 to 0.25 of the rest height
    above the ground line), the centre of the widest run; blades and scarf tips are never it."""
    first = max(0, _round_half_up(ground - 0.55 * height))
    last = min(mask.shape[0], _round_half_up(ground - 0.25 * height))
    centres = []
    for row in mask[first:last]:
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if starts.size:
            widest = int(np.argmax(ends - starts))
            centres.append((starts[widest] + ends[widest]) / 2)
    return float(np.median(centres)) if centres else None


def anchor_band(height: int) -> int:
    """量对位点用的支撑带行数：人物高度的 4%，至少 2 行。"""
    return max(2, _round_half_up(0.04 * height))


# --------------------------------------------------------------------------- profiles

def _identity_from_job(job: Job) -> dict[str, Any]:
    return {"masterSha256": job.master_sha256, "sourceSize": list(job.source_size),
            "sourceAnchor": list(job.source_anchor), "scale": job.scale, "anchorMode": job.anchor_mode}


def _identity_from_registration(doc: dict[str, Any]) -> dict[str, Any]:
    return {"masterSha256": doc["master"]["sha256"], "sourceSize": doc["baseSize"], "sourceAnchor": doc["baseAnchor"],
            "scale": doc["referenceScale"], "anchorMode": doc["anchorMode"]}


def _identity_from_profile(doc: dict[str, Any]) -> dict[str, Any]:
    registration = doc["registration"]
    return {"masterSha256": registration.get("masterSha256"), "sourceSize": doc["sourceSize"],
            "sourceAnchor": doc["sourceAnchor"], "scale": registration["scale"],
            "anchorMode": registration["anchorMode"]}


def identity_mismatches(expected: dict[str, Any], actual: dict[str, Any], scale_tolerance: float) -> list[str]:
    """Differences that would make two clips of one character disagree (master, canvas,
    anchor, reference scale, anchor mode)."""
    problems = []
    shas = expected.get("masterSha256"), actual.get("masterSha256")
    if all(shas) and shas[0] != shas[1]:
        problems.append("master differs (sha256 mismatch)")
    if list(expected["sourceSize"]) != list(actual["sourceSize"]):
        problems.append(f"sourceSize {list(actual['sourceSize'])} != {list(expected['sourceSize'])}")
    if max(abs(float(a) - float(b)) for a, b in zip(expected["sourceAnchor"], actual["sourceAnchor"],
                                                    strict=True)) > 0.01:
        problems.append(f"sourceAnchor {list(actual['sourceAnchor'])} != {list(expected['sourceAnchor'])}")
    reference = float(expected["scale"])
    if abs(float(actual["scale"]) - reference) > scale_tolerance * reference:
        problems.append(f"referenceScale {float(actual['scale']):g} != {reference:g} (tolerance "
                        f"{scale_tolerance:.1%}; a different scale changes the generated detail and motion size)")
    if expected["anchorMode"] != actual["anchorMode"]:
        problems.append(f"anchorMode {actual['anchorMode']} != {expected['anchorMode']}")
    return problems


def _load_document(path: StrPath, schema: str) -> dict[str, Any]:
    path = Path(path)
    try:
        data = core_files.read_json(path)  # UTF-8 with or without a BOM (D28)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path.name}: {error}") from None
    if not isinstance(data, dict) or data.get("schema") != schema:
        raise ValueError(f"{path.name} is not a {schema} document")
    return data


def load_registration(path: StrPath) -> dict[str, Any]:
    """读一份 registration.json 并检查必需的字段。"""
    data = _load_document(path, REGISTRATION_SCHEMA)
    for name in ("master", "baseSize", "baseAnchor", "referenceScale", "anchorMode", "clip", "padding",
                 "sourceSize", "sourceAnchor", "mode"):
        if name not in data:
            raise ValueError(f"{Path(path).name} lacks {name}")
    return data


def load_profile(path: StrPath) -> dict[str, Any]:
    """读一份角色档案并检查必需的字段。"""
    data = _load_document(path, PROFILE_SCHEMA)
    if not isinstance(data.get("registration"), dict) or "scale" not in data["registration"]:
        raise ValueError(f"{Path(path).name} lacks registration.scale")
    for name in ("sourceSize", "sourceAnchor", "clips"):
        if name not in data:
            raise ValueError(f"{Path(path).name} lacks {name}")
    return data


# --------------------------------------------------------------------------- apply

@dataclass(frozen=True)
class ApplyOptions:
    """`register_frames` 的选项，默认值和上游命令行一样。

    - ``pattern``：帧文件的匹配；``frame_range``：只对位 [start, end) 这些帧（end 为 None 是到最后）。
    - ``action_padding``：L,T,R,B 原画像素，扩大画布、平移对位点（默认用 job 里的）。
    - ``fit``：视频画布怎么对上请求的画布（None = auto）；``resampler``（None = lanczos）。
    - ``lock``：feet、x、hip（x 和 hip 只能选一个），按整像素把每帧钉到静止姿势；``lock_max`` 限制钉的距离。
    - ``ground_min_run``：一行至少几个像素才算地面线（None = 3）。
    - ``rest_frames``：哪些原始帧是静止姿势（None = 第 0 帧，特效没有；空列表跳过静止检查）。
    - ``max_anchor_error``、``max_scale_error``：静止姿势和原画的对位点误差、高度误差上限。
    - ``allow_edge_touch``：碰到视频边、超出画布只记警告不报错。
    - ``max_edge_share``：碰到视频边的帧里，贴着边（最外 ``EDGE_BAND`` 像素）的主体像素最多占这一帧主体的几成时
      只记警告（刀尖冒出去一点点，切掉就算了）；0 是一律报错。
    - ``profile``：actor 或 fx；fx 的 ``edge_fade``、``fade_in_frames``、``dissolve_tail``、``display_scale``。
    - ``clip``：写进档案的动作名（默认是 job 的 action）；``character_profile``：要继承的角色档案；
      ``scale_tolerance``：和档案比 referenceScale 的相对容差。
    """

    pattern: str = "*.png"
    frame_range: tuple[int, int | None] | None = None
    action_padding: tuple[int, int, int, int] | None = None
    fit: str | None = None
    resampler: str | None = None
    lock: tuple[str, ...] = ()
    lock_max: int | None = None
    ground_min_run: int | None = None
    rest_frames: tuple[int, ...] | None = None
    max_anchor_error: float = DEFAULT_MAX_ANCHOR_ERROR
    max_scale_error: float = DEFAULT_MAX_SCALE_ERROR
    allow_edge_touch: bool = False
    max_edge_share: float = 0.0
    profile: str = "actor"
    edge_fade: float | None = None
    fade_in_frames: int = FX_FADE_IN_FRAMES
    dissolve_tail: float = FX_DISSOLVE_TAIL
    display_scale: float | None = None
    clip: str | None = None
    character_profile: StrPath | None = None
    scale_tolerance: float = DEFAULT_SCALE_TOLERANCE

    def __post_init__(self) -> None:
        if self.frame_range is not None:
            start, end = self.frame_range
            _non_negative_int(start, "frame_range start")
            if end is not None and end <= start:
                raise ValueError(f"frame_range end must be after start; got {self.frame_range!r}")
        if self.action_padding is not None:
            object.__setattr__(self, "action_padding", prep.check_padding(self.action_padding, "action_padding"))
        if self.fit is not None and self.fit not in FITS:
            raise ValueError(f"fit must be one of {', '.join(FITS)}; got {self.fit!r}")
        if self.resampler is not None and self.resampler not in raster.RESAMPLERS:
            raise ValueError(f"resampler must be one of {', '.join(raster.RESAMPLERS)}; got {self.resampler!r}")
        locks = [str(lock).strip().lower() for lock in self.lock]
        if any(lock not in LOCKS for lock in locks):
            raise ValueError(f"lock takes {', '.join(LOCKS)}; got {list(self.lock)!r}")
        if "x" in locks and "hip" in locks:
            raise ValueError("lock x and hip both pin x; pick one")
        object.__setattr__(self, "lock", tuple(sorted(set(locks), key=LOCKS.index)))
        _fraction(self.max_edge_share, "max_edge_share")
        for name in ("lock_max", "ground_min_run"):
            value = getattr(self, name)
            if value is not None:
                _non_negative_int(value, name)
        if self.rest_frames is not None:
            rest = sorted({int(index) for index in self.rest_frames})
            if rest and rest[0] < 0:
                raise ValueError(f"rest_frames needs indices >= 0; got {list(self.rest_frames)!r}")
            object.__setattr__(self, "rest_frames", tuple(rest))
        _positive(self.max_anchor_error, "max_anchor_error")
        _positive(self.max_scale_error, "max_scale_error")
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}; got {self.profile!r}")
        if self.edge_fade is not None:
            _positive(self.edge_fade, "edge_fade")
        _non_negative_int(self.fade_in_frames, "fade_in_frames")
        _fraction(self.dissolve_tail, "dissolve_tail")
        if self.display_scale is not None:
            _positive(self.display_scale, "display_scale")
        _fraction(self.scale_tolerance, "scale_tolerance")


def _fx_edge_fade(job: Job, fit: VideoFit, padding: Sequence[int], out_size: Sequence[int],
                  fade_px: float) -> tuple[npt.NDArray[np.float64], list[float]]:
    """Smoothstep falloff toward the edge of what the provider could draw: the output canvas
    clipped to the video footprint, so escaping energy dissipates before any hard edge."""
    x0, y0 = video_to_output(job, fit, padding, (0.0, 0.0))
    x1, y1 = video_to_output(job, fit, padding, fit.size)
    rect = [max(0.0, x0), max(0.0, y0), min(float(out_size[0]), x1), min(float(out_size[1]), y1)]
    xs = np.arange(out_size[0]) + 0.5
    ys = np.arange(out_size[1]) + 0.5
    # distance of each pixel centre from the edge, minus half a pixel: the outermost pixels are 0
    dx = np.minimum(xs - rect[0], rect[2] - xs) - 0.5
    dy = np.minimum(ys - rect[1], rect[3] - ys) - 0.5
    distance = np.minimum(dy[:, None], dx[None, :])
    ramp = np.clip(distance / max(fade_px, 1e-6), 0.0, 1.0)
    return ramp * ramp * (3.0 - 2.0 * ramp), [round(value, 4) for value in rect]


def _fx_time_fade(index: int, count: int, fade_in: int, tail: int) -> float:
    """Dusk FX alpha envelope: min(1, i / fade_in, (n - 1 - i) / tail)."""
    factor = 1.0
    if fade_in > 0:
        factor = min(factor, index / fade_in)
    if tail > 0:
        factor = min(factor, (count - 1 - index) / tail)
    return max(0.0, factor)


def _scale_alpha(pixels: U8, factor: npt.NDArray[np.float64]) -> U8:
    out = pixels.copy()
    out[..., 3] = np.floor(pixels[..., 3].astype(np.float64) * factor + 0.5).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def _contact_sheet(samples: Sequence[U8], padding: Sequence[int], base_size: Sequence[int],
                   anchor: Sequence[float], tile: int = 160, columns: int = 6) -> Image.Image:
    """Review sheet: sampled frames on slate with the base canvas and the anchor drawn."""
    height, width = samples[0].shape[:2]
    factor = min(1.0, tile / max(width, height))
    tile_w, tile_h = max(1, _round_half_up(width * factor)), max(1, _round_half_up(height * factor))
    rows = math.ceil(len(samples) / columns)
    count = min(columns, len(samples))
    sheet = Image.new("RGB", (count * (tile_w + 8) + 8, rows * (tile_h + 8) + 8), (24, 30, 38))
    for index, frame in enumerate(samples):
        small = (raster.resample_rgba(frame, factor, "box", out_size=(tile_w, tile_h)) if factor < 1
                 else Image.fromarray(frame))
        cell = Image.new("RGB", (tile_w, tile_h), (58, 66, 76))
        cell.paste(small, (0, 0), small)
        draw = ImageDraw.Draw(cell)
        left, top = padding[0] * factor, padding[1] * factor
        draw.rectangle([left, top, left + base_size[0] * factor - 1, top + base_size[1] * factor - 1],
                       outline=(150, 150, 150))
        ax, ay = anchor[0] * factor, anchor[1] * factor
        draw.line([ax - 5, ay, ax + 5, ay], fill=(0, 230, 255))
        draw.line([ax, ay - 5, ax, ay + 5], fill=(0, 230, 255))
        row, column = divmod(index, columns)
        sheet.paste(cell, (8 + column * (tile_w + 8), 8 + row * (tile_h + 8)))
    return sheet


def _frame_list_text(indices: Sequence[int], limit: int = 12) -> str:
    shown = ", ".join(str(index) for index in indices[:limit])
    return shown + (f" and {len(indices) - limit} more" if len(indices) > limit else "")


@dataclass(frozen=True)
class ApplyPlan:
    """Everything apply needs before it touches a frame."""

    job: Job
    view: U8
    frames_dir: Path
    all_files: list[Path]
    files: list[Path]
    start: int
    padding: tuple[int, int, int, int]
    out_size: tuple[int, int]
    out_anchor: tuple[float, float]
    fit: VideoFit
    resampler: str
    min_run: int
    rest_frames: list[int]
    fx: bool


def _plan_apply(job_path: StrPath, frames: StrPath, options: ApplyOptions,
                character: dict[str, Any] | None) -> ApplyPlan:
    job = load_job(job_path)
    if character and options.character_profile is not None:
        problems = identity_mismatches(_identity_from_profile(character), _identity_from_job(job),
                                       options.scale_tolerance)
        if problems:
            raise ValueError(f"Profile mismatch with {Path(options.character_profile).name} "
                             f"(id {character.get('id')}): " + "; ".join(problems))
    inherited = (character or {}).get("registration", {})
    fit_name = options.fit or inherited.get("fit") or "auto"
    resampler = options.resampler or inherited.get("resampler") or "lanczos"
    min_run = options.ground_min_run or inherited.get("groundMinRun") or DEFAULT_GROUND_MIN_RUN
    if fit_name not in FITS or resampler not in raster.RESAMPLERS:
        raise ValueError(f"The profile's fit {fit_name!r} or resampler {resampler!r} is unknown")
    fx = options.profile == "fx"
    if fx and options.lock:
        raise ValueError("lock pins a body to the ground; it does not apply to profile fx")
    view = load_master_view(job)
    all_files = list_frames(frames, options.pattern)
    total = len(all_files)
    start, end = options.frame_range if options.frame_range else (0, None)
    end = total if end is None else min(end, total)
    if start >= end:
        raise ValueError(f"frame_range selects no frames out of {total}")
    selected = all_files[start:end]
    rest_frames = ([] if fx else [0]) if options.rest_frames is None else list(options.rest_frames)
    if rest_frames and rest_frames[-1] >= total:
        raise ValueError(f"rest_frames {rest_frames} exceed the {total} frames in {Path(frames).name}")
    padding = options.action_padding or job.padding
    if fx and not options.action_padding and not any(padding):
        padding = default_padding(ACTIONS["fx"], job.source_size)
    width, height = job.source_size
    out_size = (width + padding[0] + padding[2], height + padding[1] + padding[3])
    out_anchor = (job.source_anchor[0] + padding[0], job.source_anchor[1] + padding[1])
    first, _ = load_pixels(selected[0])
    if not fx and int(first[..., 3].min()) == 255:
        raise ValueError(f"{selected[0].name} is opaque: register keyed RGBA frames "
                         "(video2dsprite process frames-clean), not raw video frames")
    fit = video_fit(job.canvas, (first.shape[1], first.shape[0]), fit_name)
    return ApplyPlan(job, view, Path(frames), all_files, selected, start, padding, out_size, out_anchor, fit,
                     resampler, int(min_run), rest_frames, fx)


def _load_frame(plan: ApplyPlan, path: Path) -> tuple[U8, str]:
    pixels, digest = load_pixels(path)
    if (pixels.shape[1], pixels.shape[0]) != plan.fit.size:
        raise ValueError(f"{path.name} is {pixels.shape[1]}x{pixels.shape[0]}; the clip's frames are "
                         f"{plan.fit.size[0]}x{plan.fit.size[1]}")
    return pixels, digest


def _rest_pass(plan: ApplyPlan, mode: str, band: int) -> list[dict[str, Any]]:
    """Register the rest frames (source indices, inside or outside the range) without locks and
    measure them (anchor, foot line, x, hip)."""
    measures = []
    for index in plan.rest_frames:
        pixels, _ = _load_frame(plan, plan.all_files[index])
        registered = register_frame(pixels, plan.job, plan.fit, plan.padding, plan.out_size, plan.resampler)
        sil = silhouette(registered[..., 3], plan.min_run)
        if sil is None:
            continue
        measures.append({"frame": index, "anchor": raster.anchor_from_mask(sil.mask, mode, band_rows=band),
                         "ground": sil.ground, "height": sil.height, "area": sil.area, "x": sil.centroid_x,
                         "hip": hip_x(sil.mask, sil.ground, sil.height)})
    return measures


def _lock_targets(rest: list[dict[str, Any]], master: Silhouette, master_hip: float | None,
                  padding: Sequence[int]) -> dict[str, Any]:
    """Locks pin every frame to the rest pose as registered (the same measurement, so resampling
    blur adds no bias); without rest frames, to the master."""
    if rest:
        hips = [item["hip"] for item in rest if item["hip"] is not None]
        return {"source": "rest", "ground": _round_half_up(float(np.median([item["ground"] for item in rest]))),
                "x": float(np.median([item["x"] for item in rest])),
                "hip": float(np.median(hips)) if hips else None,
                "height": float(np.median([item["height"] for item in rest]))}
    return {"source": "master", "ground": master.ground + padding[1], "x": master.centroid_x + padding[0],
            "hip": None if master_hip is None else master_hip + padding[0], "height": float(master.height)}


def _lock_shift(sil: Silhouette, locks: Sequence[str], targets: dict[str, Any],
                lock_max: int | None) -> tuple[tuple[int, int], bool]:
    """Whole-output-pixel shift that pins the foot line (feet) and x (centroid or hip band);
    whole pixels keep the sampling phase identical in every frame (game-opus55)."""
    dx = dy = 0
    if "feet" in locks:
        dy = targets["ground"] - sil.ground
    if "x" in locks:
        dx = _round_half_up(targets["x"] - sil.centroid_x)
    elif "hip" in locks:
        hip = hip_x(sil.mask, targets["ground"], targets["height"])
        dx = 0 if hip is None else _round_half_up(targets["hip"] - hip)
    clipped = lock_max is not None and max(abs(dx), abs(dy)) > lock_max
    if lock_max is not None and clipped:
        dx, dy = int(np.clip(dx, -lock_max, lock_max)), int(np.clip(dy, -lock_max, lock_max))
    return (int(dx), int(dy)), clipped


def _register_locked(pixels: U8, plan: ApplyPlan, locks: Sequence[str], targets: dict[str, Any],
                     lock_max: int | None, margin: int) -> tuple[U8, int | None, tuple[int, int], bool]:
    """Register one frame and apply the locks.

    With locks the frame is registered once onto the canvas grown by ``margin`` along the
    locked axes, measured there, and the output canvas is cropped at the whole-pixel lock
    shift (the pixels a shifted registration gives); a shift beyond the margin is registered
    again. Returns the frame, its unshifted foot line in canvas coordinates (None when
    empty), the shift and whether lock_max clipped it.
    """
    width, height = plan.out_size
    if not locks:
        registered = register_frame(pixels, plan.job, plan.fit, plan.padding, plan.out_size, plan.resampler)
        sil = silhouette(registered[..., 3], plan.min_run)
        return registered, None if sil is None else sil.ground, (0, 0), False
    mx = margin if ("x" in locks or "hip" in locks) else 0
    my = margin if "feet" in locks else 0
    grown = (plan.padding[0] + mx, plan.padding[1] + my, plan.padding[2] + mx, plan.padding[3] + my)
    wide = register_frame(pixels, plan.job, plan.fit, grown, (width + 2 * mx, height + 2 * my), plan.resampler)
    sil = silhouette(wide[..., 3], plan.min_run)
    if sil is None:
        return wide[my:my + height, mx:mx + width].copy(), None, (0, 0), False
    moved = {"ground": targets["ground"] + my, "x": targets["x"] + mx, "height": targets["height"],
             "hip": None if targets["hip"] is None else targets["hip"] + mx}
    (dx, dy), clipped = _lock_shift(sil, locks, moved, lock_max)
    if abs(dx) <= mx and abs(dy) <= my:
        registered = wide[my - dy:my - dy + height, mx - dx:mx - dx + width].copy()
    else:
        registered = register_frame(pixels, plan.job, plan.fit, plan.padding, plan.out_size, plan.resampler, (dx, dy))
    return registered, sil.ground - my, (dx, dy), clipped


def _overflow(plan: ApplyPlan, box: Sequence[int], shift: Sequence[int]) -> list[float]:
    """How far (output px) a source subject box reaches past each side of the output canvas."""
    x0, y0 = video_to_output(plan.job, plan.fit, plan.padding, box[:2], shift)
    x1, y1 = video_to_output(plan.job, plan.fit, plan.padding, box[2:], shift)
    return [-x0, -y0, x1 - plan.out_size[0], y1 - plan.out_size[1]]


def register_frames(job: StrPath, frames: StrPath, output_dir: StrPath,
                    options: ApplyOptions | None = None) -> dict[str, Any]:
    """把 ``frames`` 里抠好的帧按 ``job``（registration_job.json）对位到原画画布，写进新目录 ``output_dir``
    （frames/、registration.json、review-contact.png），返回摘要（output、metadata、frames、sourceSize、
    sourceAnchor、fitApplied、qa、warnings 条数）。锁脚底是 ``ApplyOptions(lock=("feet",))``。

    对位质检没过时抛 RegistrationQAError（什么也不写）；输入不对时抛 ValueError；目录已存在时抛
    FileExistsError。"""
    options = options or ApplyOptions()
    character = load_profile(options.character_profile) if options.character_profile is not None else None
    plan = _plan_apply(job, frames, options, character)
    padding, out_size, count = plan.padding, plan.out_size, len(plan.files)
    master_sil = silhouette(plan.view[..., 3], plan.min_run)
    if master_sil is None:
        raise ValueError("The master has no visible pixels (alpha > 16)")
    band = anchor_band(master_sil.height)
    mode = measure_mode(plan.job)
    master_anchor = raster.anchor_from_mask(master_sil.mask, mode, band_rows=band)
    master_hip = hip_x(master_sil.mask, master_sil.ground, master_sil.height)
    rest_measures = _rest_pass(plan, mode, band)
    locks = options.lock
    targets = _lock_targets(rest_measures, master_sil, master_hip, padding)
    if "hip" in locks and targets["hip"] is None:
        raise ValueError("The rest pose has no hip band to lock to")
    fade = None
    fade_rect: list[float] = []
    fade_px, tail = 0.0, 0
    if plan.fx:
        fade_px = options.edge_fade if options.edge_fade is not None else max(1.0, FX_EDGE_FADE * min(out_size))
        fade, fade_rect = _fx_edge_fade(plan.job, plan.fit, padding, out_size, fade_px)
        tail = (max(FX_DISSOLVE_MIN_FRAMES, _round_half_up(options.dissolve_tail * count))
                if options.dissolve_tail > 0 else 0)

    lock_margin = (options.lock_max if options.lock_max is not None
                   else max(8, _round_half_up(LOCK_MARGIN * max(out_size))))
    output = Path(output_dir)
    final = output.parent.resolve() / output.name
    contact = sorted({_round_half_up(i * (count - 1) / max(1, min(12, count) - 1)) for i in range(min(12, count))})
    samples: list[U8] = []
    records: list[dict[str, Any]] = []
    video_edge: list[int] = []
    edge_share = 0.0
    overflow_frames: list[int] = []
    empty_frames: list[int] = []
    clipped_locks: list[int] = []
    needed = [0.0, 0.0, 0.0, 0.0]
    hygiene_px, hygiene_max = 0, 0
    hygiene_frames: list[int] = []
    with core_files.staged_output(output) as stage:
        (stage / "frames").mkdir()
        for index, path in enumerate(plan.files):
            pixels, digest = _load_frame(plan, path)
            source_box = raster.subject_bbox(pixels[..., 3])
            if source_box is not None and (min(source_box[:2]) == 0 or source_box[2] == plan.fit.size[0]
                                           or source_box[3] == plan.fit.size[1]):
                video_edge.append(index)
                edge_share = max(edge_share, _edge_share(pixels[..., 3], EDGE_BAND))
            registered, ground_line, shift, clipped = _register_locked(pixels, plan, locks, targets,
                                                                        options.lock_max, lock_margin)
            native = None if ground_line is None else ground_line - padding[1]
            if ground_line is None:
                empty_frames.append(index)
            if clipped:
                clipped_locks.append(index)
            if source_box is not None:
                over = _overflow(plan, source_box, shift)
                if max(over) > 0.5:
                    overflow_frames.append(index)
                    needed = [max(need, value) for need, value in zip(needed, over, strict=True)]
            if fade is not None:
                registered = _scale_alpha(registered, fade * _fx_time_fade(index, count, options.fade_in_frames,
                                                                            tail))
            # D18: lanczos resampling (raster.resample_rgba) rings just outside edges and unpremultiplying
            # alpha 1-4 invents saturated, often key-leaning colours; they are invisible but read as key spill.
            cleaned, floor = raster.alpha_hygiene(registered, mode="floor", floor=HYGIENE_FLOOR)
            if floor["floor_px"]:
                registered = np.asarray(cleaned, dtype=np.uint8)
                hygiene_px += floor["floor_px"]
                hygiene_max = max(hygiene_max, floor["max_removed_alpha"])
                hygiene_frames.append(index)
            name = f"frames/frame_{index:06d}.png"
            raster.save_png(registered, stage / name)
            records.append({"file": name, "sha256": core_files.sha256_file(stage / name),
                            "sourceIndex": plan.start + index, "sourceFile": path.name, "sourceSha256": digest,
                            "shift": list(shift), "nativeFootBottom": native})
            if index in contact:
                samples.append(registered)
        checks, failures = _apply_checks(plan.fx, options, video_edge, edge_share, overflow_frames, needed, padding,
                                         empty_frames, clipped_locks, plan.rest_frames, rest_measures, master_anchor,
                                         master_sil)
        if failures:
            failing = {check["id"] for check in checks if check["status"] == "fail"}
            grown = None
            if failing == {"canvas-overflow"}:
                extra = [math.ceil(value) if value > 0.5 else 0 for value in needed]
                grown = (padding[0] + extra[0], padding[1] + extra[1], padding[2] + extra[2], padding[3] + extra[3])
            raise RegistrationQAError("registration QA failed, nothing was written: " + "; ".join(failures), grown)
        raster.save_png(np.asarray(_contact_sheet(samples, padding, plan.job.source_size, plan.out_anchor)),
                        stage / "review-contact.png")
        document = _registration_document(options, plan, final, records, checks, master_sil, master_hip,
                                          master_anchor, band, rest_measures, targets, contact, character)
        document["hygiene"] = {"mode": "floor", "floor": HYGIENE_FLOOR, "floor_px": hygiene_px,
                               "max_removed_alpha": hygiene_max,
                               "frames_changed": len(hygiene_frames),
                               "method": "raster.alpha_hygiene(mode='floor', floor=4) after resampling, locks and "
                                         "fx fades: pixels with 0 < alpha <= 4 become (0, 0, 0, 0) (D18)"}
        if plan.fx:
            document["fx"] = {"edgeFadePx": fade_px, "fadeRect": fade_rect, "fadeInFrames": options.fade_in_frames,
                              "dissolveTailFrames": tail}
        core_files.write_json(stage / REGISTRATION_FILE, document)
    warnings = [f"{check['id']}: {check['value']}" for check in checks if check["status"] == "warn"]
    return {"output": str(final), "metadata": str(final / REGISTRATION_FILE), "frames": count,
            "sourceSize": list(out_size), "sourceAnchor": list(plan.out_anchor), "fitApplied": plan.fit.applied,
            "qa": "needs-visual-review", "warnings": len(warnings)}


def _registration_document(options: ApplyOptions, plan: ApplyPlan, final: Path, records: list[dict[str, Any]],
                           checks: list[dict[str, Any]], master_sil: Silhouette, master_hip: float | None,
                           master_anchor: Sequence[float], band: int, rest_measures: list[dict[str, Any]],
                           targets: dict[str, Any], contact: list[int],
                           character: dict[str, Any] | None) -> dict[str, Any]:
    """registration.json (video2dsprite.registration.v1; schema requested in the B06 handoff)."""
    job, padding, fit = plan.job, plan.padding, plan.fit
    rest = None
    if rest_measures:
        anchor = [float(np.median([item["anchor"][axis] for item in rest_measures])) for axis in (0, 1)]
        expected = [master_anchor[0] + padding[0], master_anchor[1] + padding[1]]
        rest = {"frames": [item["frame"] for item in rest_measures],
                "nativeFootBottom": float(np.median([item["ground"] for item in rest_measures])) - padding[1],
                "anchor": anchor, "anchorExpected": expected,
                "anchorError": [round(anchor[axis] - expected[axis], 4) for axis in (0, 1)],
                "heightRatio": float(np.median([item["height"] for item in rest_measures])) / master_sil.height,
                "areaRatio": float(np.median([item["area"] for item in rest_measures])) / master_sil.area}
    feet = [record["nativeFootBottom"] for record in records if record["nativeFootBottom"] is not None]
    scale_x, scale_y = output_scale(job, fit)
    anchor_video = anchor_in_video(job, fit)
    display_scale = options.display_scale
    if display_scale is None and plan.fx:
        display_scale = max(plan.out_size) / max(job.source_size)
    master_ref = {"path": ref_path(job.master_path, final), "sha256": job.master_sha256}
    document: dict[str, Any] = {
        "schema": REGISTRATION_SCHEMA,
        "mode": "construction",
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "clip": options.clip or job.action,
        "action": job.action,
        "profile": options.profile,
        "jobSha256": job.sha256,
        "job": {"path": ref_path(job.path, final), "sha256": job.sha256},
        "master": {**master_ref, "size": list(job.master_size), "anchor": job.data["master"]["anchor"],
                   **({"viewBox": list(job.view_box)} if job.view_box else {})},
        "anchorMode": job.anchor_mode,
        "keyColor": job.key,
        "referenceCanvas": list(job.canvas),
        "referenceScale": job.scale,
        "referenceOffset": list(job.offset),
        "baseSize": list(job.source_size),
        "baseAnchor": list(job.source_anchor),
        "padding": list(padding),
        "sourceSize": list(plan.out_size),
        "sourceAnchor": list(plan.out_anchor),
        "masterGeometry": {"groundLine": master_sil.ground, "top": master_sil.box[1], "height": master_sil.height,
                           "centroidX": master_sil.centroid_x, "hipX": master_hip, "anchor": list(master_anchor),
                           "anchorBandRows": band},
        "video": {"size": list(fit.size), "frameCount": len(plan.all_files),
                  "range": [plan.start, plan.start + len(records)],
                  "frameDirectory": ref_path(plan.frames_dir.resolve(), final)},
        "transform": {
            "fit": fit.requested, "fitApplied": fit.applied, "videoScale": list(fit.k), "videoOffset": list(fit.c),
            "anchorVideo": list(anchor_video), "anchorOutput": list(plan.out_anchor),
            "inverse": {"scale": [scale_x, scale_y], "offset": [plan.out_anchor[0] - anchor_video[0] * scale_x,
                                                                 plan.out_anchor[1] - anchor_video[1] * scale_y]},
            "resampler": plan.resampler,
            "note": "output = video * inverse.scale + inverse.offset + shift; one transform for every frame",
        },
        "lock": {"modes": list(options.lock), "maxShift": options.lock_max, "groundMinRun": plan.min_run,
                 "targets": targets},
        "rest": rest,
        "nativeFootBottomRange": [min(feet), max(feet)] if feet else None,
        "frames": records,
        "review": {"path": "review-contact.png", "frames": contact},
        "qa": {
            "status": "needs-visual-review",
            "method": "register_clip apply v1: one inverse transform from registration_job.v1 (registration by "
                      "construction), raster.resample_rgba anchor-pinned premultiplied resampling, then the "
                      "alpha hygiene floor (alpha <= 4 cleared, D18); subject = alpha > 16; edge, overflow and "
                      "rest-pose checks on the source and registered alpha",
            "notProven": ["identity, contact and pose quality (look at review-contact.png and the frames)",
                          "matte quality of the input frames", "loop seams and timing (gait_loop, retime)"],
            "checks": checks,
            "inputs": [core_files.file_ref(job.path, final, sha256=job.sha256), master_ref,
                       *({"path": ref_path(path, final), "sha256": record["sourceSha256"]}
                         for path, record in zip(plan.files, records, strict=True))],
            "outputs": [{"path": record["file"], "sha256": record["sha256"]} for record in records],
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        },
    }
    if display_scale is not None:
        document["displayScale"] = display_scale
    if character and options.character_profile is not None:
        document["characterProfile"] = {"path": ref_path(Path(options.character_profile).resolve(), final),
                                        "sha256": core_files.sha256_file(options.character_profile),
                                        "id": character.get("id")}
    return document


def _edge_share(alpha: U8, band: int) -> float:
    """Share of the subject (alpha > 16) lying in the outer ``band`` px of the frame."""
    solid = alpha > 16
    total = int(solid.sum())
    if not total:
        return 0.0
    inner = solid[band:-band, band:-band] if min(solid.shape) > 2 * band else solid[:0, :0]
    return (total - int(inner.sum())) / total


def _apply_checks(fx: bool, options: ApplyOptions, video_edge: list[int], edge_share: float,
                  overflow_frames: list[int], needed: list[float], padding: Sequence[int], empty_frames: list[int],
                  clipped_locks: list[int], rest_frames: list[int], rest_measures: list[dict[str, Any]],
                  master_anchor: Sequence[float], master_sil: Silhouette) -> tuple[list[dict[str, Any]], list[str]]:
    """Registration QA checks and the failure messages (empty when everything passes)."""
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    tolerated = bool(video_edge) and options.max_edge_share > 0 and edge_share <= options.max_edge_share
    soft = fx or options.allow_edge_touch or tolerated
    status = "warn" if soft else "fail"
    checks.append({"id": "video-edge-touch", "status": status if video_edge else "pass", "value": video_edge,
                   "threshold": 0, "edgeShare": round(edge_share, 5), "maxEdgeShare": options.max_edge_share})
    if video_edge and not soft:
        failures.append(f"video-edge-touch: the subject touches the video frame border in frames "
                        f"{_frame_list_text(video_edge)} (at most {edge_share:.2%} of a frame's subject within "
                        f"{EDGE_BAND} px of the border); the generator cut it, so regenerate the take (padding cannot "
                        "restore it), or accept the cut with a max_edge_share of at least that")
    extra = [math.ceil(value) if value > 0.5 else 0 for value in needed]
    grown = [base + more for base, more in zip(padding, extra, strict=True)]
    checks.append({"id": "canvas-overflow", "status": status if overflow_frames else "pass",
                   "value": {"frames": overflow_frames, "neededPadding": extra}, "threshold": 0.5})
    if overflow_frames and not soft:
        failures.append(f"canvas-overflow: the subject leaves the {padding} padded canvas in frames "
                        f"{_frame_list_text(overflow_frames)}; grow the canvas with action_padding "
                        f"{','.join(str(v) for v in grown)} (never shrink the body)")
    checks.append({"id": "empty-frames", "status": "warn" if empty_frames and not fx else "pass",
                   "value": empty_frames, "threshold": 0})
    if clipped_locks:
        checks.append({"id": "lock-max", "status": "warn", "value": clipped_locks, "threshold": options.lock_max})
    if not rest_frames:
        checks.append({"id": "rest-anchor-error", "status": "skipped", "value": None, "threshold": None})
        checks.append({"id": "rest-scale-error", "status": "skipped", "value": None, "threshold": None})
        return checks, failures
    if not rest_measures:
        checks.append({"id": "rest-anchor-error", "status": "fail", "value": "rest frames are empty",
                       "threshold": options.max_anchor_error})
        failures.append(f"rest-anchor-error: rest frames {rest_frames} have no subject")
        return checks, failures
    expected = (master_anchor[0] + padding[0], master_anchor[1] + padding[1])
    error = max(max(abs(item["anchor"][axis] - expected[axis]) for axis in (0, 1)) for item in rest_measures)
    ok = error <= options.max_anchor_error
    checks.append({"id": "rest-anchor-error", "status": "pass" if ok else "fail", "value": round(error, 4),
                   "threshold": options.max_anchor_error})
    if not ok:
        failures.append(f"rest-anchor-error: the rest pose sits {error:.2f} px from the master's anchor (limit "
                        f"{options.max_anchor_error:g}); the provider changed the framing: check fit, run the gates, "
                        "or regenerate")
    ratio = max(abs(item["height"] / master_sil.height - 1.0) for item in rest_measures)
    ok = ratio <= options.max_scale_error
    checks.append({"id": "rest-scale-error", "status": "pass" if ok else "fail", "value": round(ratio, 5),
                   "threshold": options.max_scale_error})
    if not ok:
        failures.append(f"rest-scale-error: the rest pose height differs from the master by {ratio:.1%} (limit "
                        f"{options.max_scale_error:.1%}); the provider rescaled the take: check fit or regenerate")
    return checks, failures


# --------------------------------------------------------------------------- profile and validate-profile

def profile_matte(mode: str, key: str | None, erode: int, unmix: bool | None, despill: str) -> dict[str, Any]:
    """The ``matte`` block video2dsprite --matte-profile reads (D21): ``unmix`` defaults to the soft matte
    (the dominance alpha is a ramp and binary alpha has nothing to un-mix, so only soft may un-mix) and
    ``erode`` is a whole number of px."""
    if mode not in MATTE_MODES:
        raise ValueError(f"matte_mode must be one of {', '.join(MATTE_MODES)}")
    if unmix and mode != "soft":
        raise ValueError(f"unmix belongs to the soft matte; a {mode} profile pins unmix false")
    if isinstance(erode, bool) or not isinstance(erode, int) or erode < 0:
        raise ValueError(f"erode must be a whole number of px >= 0, got {erode!r}")
    if despill not in matte.DESPILL_MODES:
        raise ValueError(f"despill_mode must be one of {', '.join(matte.DESPILL_MODES)}; got {despill!r}")
    return {"mode": mode, "key": key, "erode": erode, "unmix": (mode == "soft") if unmix is None else bool(unmix),
            "despill": despill}


def write_profile(registrations: Sequence[StrPath], character_id: str, output: StrPath, *,
                  world_scale: float | None = None, matte_mode: str = "soft", key: str | None = None,
                  erode: int = 0, unmix: bool | None = None, despill_mode: str = "auto",
                  scale_tolerance: float = DEFAULT_SCALE_TOLERANCE) -> dict[str, Any]:
    """从几段对位结果（registration.json，第一份是基准）写一份新的角色档案 ``output``，返回摘要
    （output、metadata、id、clips、nativeFootBottomRange）。

    ``matte_mode``、``key``（默认用对位结果里的底色）、``erode``、``unmix``、``despill_mode`` 写进档案的
    matte 一块；各段的原画、画布、缩放对不上时抛 ValueError；``output`` 已存在时抛 FileExistsError。"""
    if not registrations:
        raise ValueError("write_profile needs at least one registration")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    if world_scale is not None:
        _positive(world_scale, "world_scale")
    _fraction(scale_tolerance, "scale_tolerance")
    matte_block = profile_matte(matte_mode, prep.normalise_key(key) if key else None, erode, unmix, despill_mode)
    loaded = [(Path(path), load_registration(path)) for path in registrations]
    reference = loaded[0][1]
    expected = _identity_from_registration(reference)
    clips: dict[str, Any] = {}
    for path, doc in loaded:
        problems = identity_mismatches(expected, _identity_from_registration(doc), scale_tolerance)
        if problems:
            raise ValueError(f"{path.name} does not match {loaded[0][0].name}: " + "; ".join(problems))
        if doc["clip"] in clips:
            raise ValueError(f"Two registrations name clip {doc['clip']!r}; pass ApplyOptions(clip=...) to tell "
                             "them apart")
        clips[doc["clip"]] = {
            "padding": doc["padding"], "sourceSize": doc["sourceSize"], "sourceAnchor": doc["sourceAnchor"],
            "registration": {"path": ref_path(path.resolve(), output.parent.resolve()),
                             "sha256": core_files.sha256_file(path)},
            "jobSha256": doc.get("jobSha256"),
            "nativeFootBottom": (doc.get("rest") or {}).get("nativeFootBottom"),
        }
    feet = [clip["nativeFootBottom"] for clip in clips.values() if clip["nativeFootBottom"] is not None]
    geometry = reference.get("masterGeometry", {})
    profile: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "id": character_id,
        "sourceSize": reference["baseSize"],
        "sourceAnchor": reference["baseAnchor"],
        "registration": {
            "scale": reference["referenceScale"], "anchorMode": reference["anchorMode"],
            "masterSha256": reference["master"]["sha256"], "referenceCanvas": reference.get("referenceCanvas"),
            "fit": reference.get("transform", {}).get("fit"),
            "resampler": reference.get("transform", {}).get("resampler"),
            "groundMinRun": reference.get("lock", {}).get("groundMinRun"),
            "restFootBottom": geometry.get("groundLine"),
        },
        "matte": {**matte_block, "key": matte_block["key"] or reference.get("keyColor", "magenta")},
        "clips": clips,
        "nativeFootBottomRange": [min(feet), max(feet)] if feet else None,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
    }
    if world_scale is not None:
        profile["worldScale"] = world_scale
    output.parent.mkdir(parents=True, exist_ok=True)
    core_files.write_json(output, profile, no_clobber=True)
    final = output.resolve()
    return {"output": str(final), "metadata": str(final), "id": character_id, "clips": sorted(clips),
            "nativeFootBottomRange": profile["nativeFootBottomRange"]}


def validate_profile(profile: StrPath, registrations: Sequence[StrPath], *, foot_tolerance: float = 2.0,
                     scale_tolerance: float = DEFAULT_SCALE_TOLERANCE) -> dict[str, Any]:
    """拿角色档案检查几段对位结果，返回 {status: pass, profile, clips, nativeFootBottomRange, restFootBottom,
    results}。有一段对不上、或各段静止姿势的脚底线相差超过 ``foot_tolerance`` 时抛 ProfileValidationError
    （它的 ``summary`` 是同样结构、status 为 fail 的结果）。"""
    _fraction(scale_tolerance, "scale_tolerance")
    loaded = load_profile(profile)
    expected = _identity_from_profile(loaded)
    rest_line = loaded["registration"].get("restFootBottom")
    results = []
    failed = False
    for path in registrations:
        doc = load_registration(path)
        issues = identity_mismatches(expected, _identity_from_registration(doc), scale_tolerance)
        if doc.get("mode") != "construction":
            issues.append(f"mode {doc.get('mode')} is not construction")
        known = loaded["clips"].get(doc["clip"])
        if known:
            for name in ("padding", "sourceSize"):
                if list(known[name]) != list(doc[name]):
                    issues.append(f"{name} {doc[name]} != profile clip {known[name]}")
            if max(abs(float(a) - float(b)) for a, b in zip(known["sourceAnchor"], doc["sourceAnchor"],
                                                            strict=True)) > 0.01:
                issues.append(f"sourceAnchor {doc['sourceAnchor']} != profile clip {known['sourceAnchor']}")
        foot = (doc.get("rest") or {}).get("nativeFootBottom")
        if foot is not None and rest_line is not None and abs(foot - rest_line) > foot_tolerance:
            issues.append(f"rest foot line {foot:g} is {foot - rest_line:+g} px from the profile's {rest_line:g} "
                          f"(tolerance {foot_tolerance:g})")
        failed |= bool(issues)
        results.append({"clip": doc["clip"], "registration": Path(path).name, "nativeFootBottom": foot,
                        "clipFootBottomRange": doc.get("nativeFootBottomRange"), "issues": issues})
    feet = [item["nativeFootBottom"] for item in results if item["nativeFootBottom"] is not None]
    foot_range = [min(feet), max(feet)] if feet else None
    spread_ok = foot_range is None or foot_range[1] - foot_range[0] <= foot_tolerance
    summary = {"status": "pass" if not failed and spread_ok else "fail", "profile": loaded.get("id"),
               "clips": len(results), "nativeFootBottomRange": foot_range,
               "restFootBottom": rest_line, "results": results}
    if summary["status"] == "fail":
        reasons = [f"{item['clip']}: " + "; ".join(item["issues"]) for item in results if item["issues"]]
        if not spread_ok:
            reasons.append(f"nativeFootBottomRange {foot_range} spreads more than {foot_tolerance:g} px")
        raise ProfileValidationError("profile validation failed: " + " | ".join(reasons), summary)
    return summary


# --------------------------------------------------------------------------- palette-repair

def hsv(rgb: U8) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Hue in degrees [0, 360), saturation and value in [0, 1] of uint8 RGB."""
    colour = rgb.astype(np.float64)
    high, low = colour.max(-1), colour.min(-1)
    delta = high - low
    safe = np.where(delta > 0, delta, 1.0)
    red, green, blue = colour[..., 0], colour[..., 1], colour[..., 2]
    hue = np.where(high == red, ((green - blue) / safe) % 6.0,
                   np.where(high == green, (blue - red) / safe + 2.0, (red - green) / safe + 4.0)) * 60.0
    hue = np.where(delta > 0, hue, 0.0)
    saturation = np.where(high > 0, delta / np.where(high > 0, high, 1.0), 0.0)
    return hue, saturation, high / 255.0


def hue_selection(rgb: U8, hue_range: Sequence[float], min_saturation: float, min_value: float) -> Mask:
    """色相在 ``hue_range``（度，H0 > H1 时跨过 0）里、饱和度和明度不低于下限的像素。"""
    hue, saturation, value = hsv(rgb)
    low, high = hue_range
    in_band = (hue >= low) & (hue <= high) if low <= high else (hue >= low) | (hue <= high)
    selected: Mask = in_band & (saturation >= min_saturation) & (value >= min_value)
    return selected


def build_palette(master: U8, box: Sequence[int] | None, hue_range: Sequence[float],
                  min_saturation: float, min_value: float, size: int) -> U8:
    """The ``size`` most frequent opaque master colours outside the repaired hue band."""
    pixels = master if box is None else master[box[1]:box[3], box[0]:box[2]]
    opaque = pixels[..., 3] > 245
    allowed = opaque & ~hue_selection(pixels[..., :3], hue_range, min_saturation, min_value)
    colours, counts = np.unique(pixels[allowed][:, :3], axis=0, return_counts=True)
    if colours.size == 0:
        raise ValueError("The palette source has no opaque colours outside the repaired hue band")
    order = np.argsort(-counts, kind="stable")[:size]
    palette: U8 = colours[order]
    return palette


def nearest_colours(colours: U8, palette: U8, chunk: int = 65536) -> U8:
    """每个颜色在调色板里 RGB 距离最近的那个。"""
    pal = palette.astype(np.int32)
    out = np.empty((colours.shape[0], 3), np.uint8)
    for begin in range(0, colours.shape[0], chunk):
        part = colours[begin:begin + chunk].astype(np.int32)
        distance = ((part[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
        out[begin:begin + chunk] = palette[np.argmin(distance, axis=1)]
    return out


def palette_repair(frames: StrPath, output_dir: StrPath, *, regions: Sequence[Sequence[int]],
                   hue: Sequence[float], master: StrPath | None = None, job: StrPath | None = None,
                   pattern: str = "*.png", min_saturation: float = 0.3, min_value: float = 0.1,
                   min_alpha: int = 200, palette_box: Sequence[int] | None = None, palette_size: int = 128,
                   max_changed_fraction: float = 0.6) -> dict[str, Any]:
    """把 ``frames`` 里落在 ``regions``（帧像素的半开框，可以几个）里、色相在 ``hue``（H0,H1 度，H0 > H1 时
    跨过 0）的闪光，改成原画调色板里最近的颜色，写进新目录 ``output_dir``（frames/、changed-mask.png、
    palette-repair.json），返回摘要（output、metadata、frames、totalChangedPx、palette）。

    调色板取自 ``master``（RGBA 图）或 ``job`` 的原画（二选一），可以只取 ``palette_box`` 里的、最常见的
    ``palette_size`` 种颜色。透明度从不改；某帧区域里有超过 ``max_changed_fraction`` 的可见像素要改时
    抛 RegistrationQAError（什么也不写）。"""
    if (master is None) == (job is None):
        raise ValueError("palette_repair needs exactly one of master and job")
    if not regions:
        raise ValueError("palette_repair needs at least one region")
    boxes = [prep.check_box(box, "region") for box in regions]
    low, high = (float(value) for value in prep.check_point(hue, "a hue range H0,H1"))
    if not (0 <= low <= 360 and 0 <= high <= 360):
        raise ValueError(f"hues are degrees 0-360; got {list(hue)!r}")
    hue_range = (low, high)
    palette_area = None if palette_box is None else prep.check_box(palette_box, "palette_box")
    _fraction(min_saturation, "min_saturation")
    _fraction(min_value, "min_value")
    _fraction(max_changed_fraction, "max_changed_fraction")
    if not (1 <= palette_size <= 4096 and 0 <= min_alpha <= 255):
        raise ValueError("palette_size must be 1-4096 and min_alpha 0-255")
    frame_files = list_frames(frames, pattern)
    if job is not None:
        loaded = load_job(job)
        source = load_master_view(loaded)
        palette_source = loaded.master_path
    else:
        assert master is not None
        image, _info = raster.load_rgba(master)
        source = np.asarray(image, dtype=np.uint8)
        palette_source = Path(master)
    palette = build_palette(source, palette_area, hue_range, min_saturation, min_value, palette_size)
    output = Path(output_dir)
    final = output.parent.resolve() / output.name
    first, _ = load_pixels(frame_files[0])
    height, width = first.shape[:2]
    region = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in boxes:
        region[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = True
    if not region.any():
        raise ValueError("The regions lie outside the frames")
    union = np.zeros((height, width), bool)
    rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    worst = 0.0
    with core_files.staged_output(output) as stage:
        frames_dir = stage / "frames"
        frames_dir.mkdir()
        for path in frame_files:
            pixels, digest = load_pixels(path)
            if pixels.shape[:2] != (height, width):
                raise ValueError(f"{path.name} is {pixels.shape[1]}x{pixels.shape[0]}; the frames are {width}x{height}")
            selected = (region & (pixels[..., 3] >= min_alpha)
                        & hue_selection(pixels[..., :3], hue_range, min_saturation, min_value))
            visible = int((region & (pixels[..., 3] > 0)).sum())
            fraction = int(selected.sum()) / visible if visible else 0.0
            worst = max(worst, fraction)
            if fraction > max_changed_fraction:
                raise RegistrationQAError(
                    f"palette-repair QA failed, nothing was written: {fraction:.1%} of the visible region pixels in "
                    f"{path.name} match the rule (limit {max_changed_fraction:.0%}); narrow the hue or the regions")
            repaired = pixels.copy()
            if selected.any():
                repaired[selected, :3] = nearest_colours(pixels[selected, :3], palette)
            if not np.array_equal(repaired[..., 3], pixels[..., 3]):
                raise RegistrationQAError("palette-repair changed alpha; nothing was written")
            union |= selected
            raster.save_png(repaired, frames_dir / path.name)
            after = core_files.sha256_file(frames_dir / path.name)
            rows.append({"file": f"frames/{path.name}", "changedPx": int(selected.sum()), "regionVisiblePx": visible,
                         "beforeSha256": digest, "afterSha256": after})
            inputs.append({"path": ref_path(path, final), "sha256": digest})
            outputs.append({"path": f"frames/{path.name}", "sha256": after})
        raster.save_png((union * 255).astype(np.uint8), stage / "changed-mask.png")
        total = sum(row["changedPx"] for row in rows)
        report = {
            "schema": PALETTE_REPAIR_SCHEMA,
            "status": "needs-visual-review",
            "method": "register_clip palette-repair v1: inside the regions, opaque pixels (alpha >= min-alpha) whose "
                      "HSV hue is in the band (with saturation and value floors) take the nearest RGB colour of the "
                      "palette sampled from the master; alpha and every pixel outside the regions are unchanged",
            "notProven": ["that the replacement colours read correctly (compare frames before and after)",
                          "pixels of the flash outside the regions or below the alpha floor"],
            "checks": [
                {"id": "alpha-unchanged", "status": "pass", "value": True, "threshold": True},
                {"id": "changed-fraction", "status": "pass", "value": round(worst, 6),
                 "threshold": max_changed_fraction},
                {"id": "region-limited", "status": "pass", "value": 0, "threshold": 0},
            ],
            "inputs": inputs,
            "outputs": outputs,
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
            "rule": {"hueRange": list(hue_range), "minSaturation": min_saturation, "minValue": min_value,
                     "minAlpha": min_alpha},
            "regions": [list(box) for box in boxes],
            "paletteSource": {"path": ref_path(palette_source, final), "sha256": core_files.sha256_file(palette_source),
                              "box": None if palette_area is None else list(palette_area)},
            "palette": ["#" + "".join(f"{int(v):02x}" for v in colour) for colour in palette],
            "frames": rows,
            "totalChangedPx": total,
            "alphaUnchanged": True,
            "changedMask": "changed-mask.png",
        }
        core_files.write_json(stage / PALETTE_REPAIR_FILE, report)
    return {"output": str(final), "metadata": str(final / PALETTE_REPAIR_FILE), "frames": len(rows),
            "totalChangedPx": total, "palette": len(palette)}

