"""初检：对一段刚生成的原始视频做数值检查，判断它能不能往下做（抠图、对位、剪辑），不调用任何模型。

拿准备输入时的 job（registration_job.json）把原画按同样的变换放进视频的像素里，和视频逐项比：

- ``edge-key-purity``：边框一圈里有没有不是底色的像素（人或特效出了工作区，或者背景不是纯色）；
- ``landmarks-first-frame``：第 0 帧上 36 像素的纹理块（零均值 NCC，±15 像素搜索）有没有一半对得上原画，
  对不上说明视频不是从给的图开始的；
- ``camera-scale-start`` / ``camera-drift-start``：第 0 帧的主体大小、对位点和原画差多少（镜头缩放、偏移）；
- ``camera-scale-end``：回到原画姿势的动作，结尾静止段的主体大小（推拉镜头）；
- ``identity-calm``：静止帧里头部区域和原画的 NCC（换脸、挡脸）；
- ``calm-start`` / ``calm-end``（只警告）：开头、结尾该静止的那段动得多不多；
- ``end-drift``（只警告，这里补的）：结尾静止段离原画位置超过 ``max_drift`` 原画像素（脚底飘了）。

每段视频在 takes.jsonl 里追加一行 video2dsprite.take.v1（只追加的审计记录：留下的和淘汰的都记）。
`judge_take` 的返回值在上游摘要之外多给每项的结论、总分和没过的项，以及按 `CHECK_GATES` 换算成修正语句库
（prompting/templates/anim/fix_clauses.yaml 的 gatefix）认的那些 id，流程层据此挑修正句。

上游：agent-sprite-forge 0.7.0 的 video2dsprite/scripts/register_clip.py 的 qc 子命令。
"""
from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from galley.anim import matte
from galley.anim import prepare as prep
from galley.anim.actions import CALM_SPAN_S
from galley.anim.register import (
    TOOL_NAME,
    TOOL_VERSION,
    Job,
    VideoFit,
    anchor_band,
    list_frames,
    load_job,
    load_master_view,
    load_pixels,
    mask_bbox,
    place_in_video,
    ref_path,
    video_fit,
)
from galley.core import files as core_files
from galley.core.files import StrPath
from galley.image import raster

U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

TAKE_SCHEMA = "video2dsprite.take.v1"
TAKES_FILE = "takes.jsonl"
THRESHOLD = raster.ALPHA_GEOMETRY_THRESHOLD   # keyed frames: subject = alpha > 16
QC_PATCH = 36                     # Dusk qa-registration.py: 36 px zero-mean NCC patches
QC_SEARCH = 15                    # ... searched +-15 px
QC_SUBJECT_DISTANCE = 64.0        # RGB distance from the estimated key that counts as subject in raw frames
QC_CHANGE_LEVELS = 16             # luma change that counts as motion, above codec noise
DEFAULT_MAX_SCALE_CHANGE = 0.03
DEFAULT_MAX_DRIFT = 2.0           # source px
DEFAULT_MIN_LANDMARK_NCC = 0.6
DEFAULT_MIN_IDENTITY_NCC = 0.5
DEFAULT_MAX_EDGE_IMPURE = 0.0005  # share of the border band

# 检查项 → 修正语句库 gatefix 认的 id（就近映射）。初检和对位（register_frames 的 qa.checks）的项都在这里，
# 流程层把没过的项换算过去挑修正句。gatefix 里的 turn、extra、motion、colour、timing、loop 没有对应的数值
# 检查：转身、多出东西、颜色靠看图质检，节奏和循环在剪辑、挑循环那两步。
CHECK_GATES: dict[str, tuple[str, ...]] = {
    # 初检
    "edge-key-purity": ("edge", "background"),     # 出了工作区或背景不纯
    "landmarks-first-frame": ("registration",),    # 不是从给的图开始
    "camera-scale-start": ("zoom",),
    "camera-drift-start": ("registration",),
    "camera-scale-end": ("zoom",),                 # 推拉镜头
    "identity-calm": ("identity",),
    "calm-start": ("registration",),               # 一开始就动：从原画开始动
    "calm-end": ("end-pose",),                     # 没回到原画姿势
    "end-drift": ("feet",),                        # 结尾离原位置太远：脚底飘了
    # 对位
    "video-edge-touch": ("edge",),
    "canvas-overflow": ("edge",),
    "empty-frames": ("keying",),
    "lock-max": ("feet",),
    "rest-anchor-error": ("registration",),
    "rest-scale-error": ("area",),
}
_STATUS_SCORE = {"pass": 1.0, "warn": 0.5, "fail": 0.0}


class TakeRejectedError(ValueError):
    """``strict`` 时视频被淘汰；那一行照样写进了 takes.jsonl，``summary`` 是完整的结果。"""

    def __init__(self, message: str, summary: dict[str, Any]) -> None:
        super().__init__(message)
        self.summary = summary


@dataclass(frozen=True)
class GateOptions:
    """`judge_take` 的选项，默认值和上游命令行一样。

    - ``pattern``、``fps``：给帧文件夹时帧的匹配和帧率（给视频时从视频读）。
    - ``fit``：视频画布怎么对上请求的画布（None = auto）。
    - ``samples``：抽几帧算 NCC（至少 2，含首尾）；``landmarks``：纹理块个数（至少 1）。
    - ``identity_box``：身份比对区域（原画像素 X0,Y0,X1,Y1，默认是主体上面 35%）。
    - ``edge_band``：边框带宽（视频像素，默认是 job 边距的 60%）；``max_edge_impure``：边框带里允许不是底色的比例。
    - ``max_scale_change``、``max_drift``：静止段镜头缩放、偏移的上限；``min_landmark_ncc``、``min_identity_ncc``。
    """

    pattern: str = "*.png"
    fps: float = 24.0
    fit: str | None = None
    samples: int = 9
    landmarks: int = 12
    identity_box: tuple[int, int, int, int] | None = None
    edge_band: int | None = None
    max_edge_impure: float = DEFAULT_MAX_EDGE_IMPURE
    max_scale_change: float = DEFAULT_MAX_SCALE_CHANGE
    max_drift: float = DEFAULT_MAX_DRIFT
    min_landmark_ncc: float = DEFAULT_MIN_LANDMARK_NCC
    min_identity_ncc: float = DEFAULT_MIN_IDENTITY_NCC

    def __post_init__(self) -> None:
        if self.samples < 2 or self.landmarks < 1:
            raise ValueError("samples needs at least 2 and landmarks at least 1")
        for name in ("fps", "max_scale_change", "max_drift"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} needs a positive number; got {value!r}")
        for name in ("max_edge_impure", "min_landmark_ncc", "min_identity_ncc"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} needs a number from 0 to 1; got {value!r}")
        if self.fit is not None and self.fit not in ("auto", "stretch", "cover", "contain"):
            raise ValueError(f"fit must be auto, stretch, cover or contain; got {self.fit!r}")
        if self.identity_box is not None:
            object.__setattr__(self, "identity_box", prep.check_box(self.identity_box, "identity_box"))


# --------------------------------------------------------------------------- measurements

def _box_sum(values: npt.NDArray[Any], height: int, width: int) -> F64:
    """Sums of every height x width window (valid positions only), via a summed-area table."""
    table = np.zeros((values.shape[0] + 1, values.shape[1] + 1), np.float64)
    table[1:, 1:] = values.astype(np.float64).cumsum(0).cumsum(1)
    sums: F64 = table[height:, width:] - table[:-height, width:] - table[height:, :-width] + table[:-height, :-width]
    return sums


def _luma(pixels: U8) -> F32:
    luma: F32 = pixels[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return luma


def ncc_search(template: npt.NDArray[Any], image: npt.NDArray[Any], x0: int, y0: int,
               search: int) -> dict[str, Any] | None:
    """Best zero-mean NCC of ``template`` (top-left at x0, y0) within +-search px in ``image``."""
    height, width = template.shape
    top, left = y0 - search, x0 - search
    if top < 0 or left < 0 or top + height + 2 * search > image.shape[0] or left + width + 2 * search > image.shape[1]:
        return None
    region = image[top:top + height + 2 * search, left:left + width + 2 * search].astype(np.float64)
    centred = template.astype(np.float64) - template.mean()
    norm = math.sqrt(float((centred * centred).sum()))
    if norm < 1e-6:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(region, (height, width))
    numerator = np.einsum("ijkl,kl->ij", windows, centred)
    count = height * width
    sums = _box_sum(region, height, width)
    squares = _box_sum(region * region, height, width)
    spread = np.sqrt(np.maximum(squares - sums * sums / count, 0.0))
    scores = numerator / np.maximum(spread * norm, 1e-9)
    row, column = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return {"ncc": float(scores[row, column]), "dx": int(column) - search, "dy": int(row) - search}


def pick_landmarks(luma: npt.NDArray[Any], subject: Mask, count: int, patch: int, search: int) -> list[tuple[int, int]]:
    """Up to ``count`` well-textured patch corners (top-left) on the subject: Shi-Tomasi
    response over the patch, at least a quarter subject coverage, greedy spacing of one patch."""
    gradients = np.gradient(luma.astype(np.float64))
    gradient_y, gradient_x = np.asarray(gradients[0], np.float64), np.asarray(gradients[1], np.float64)
    sxx = _box_sum(gradient_x * gradient_x, patch, patch)
    syy = _box_sum(gradient_y * gradient_y, patch, patch)
    sxy = _box_sum(gradient_x * gradient_y, patch, patch)
    response = (sxx + syy) / 2 - np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    coverage = _box_sum(subject.astype(np.float64), patch, patch) / (patch * patch)
    score = np.where(coverage >= 0.25, response, -np.inf)
    score[:search, :] = -np.inf
    score[:, :search] = -np.inf
    score[score.shape[0] - search:, :] = -np.inf
    score[:, score.shape[1] - search:] = -np.inf
    picks: list[tuple[int, int]] = []
    for _ in range(count):
        flat = int(np.argmax(score))
        row, column = divmod(flat, score.shape[1])
        if not np.isfinite(score[row, column]) or score[row, column] <= 1e-6:
            break
        picks.append((column, row))
        score[max(0, row - patch + 1):row + patch, max(0, column - patch + 1):column + patch] = -np.inf
    return picks


def _similarity_scale(points: Sequence[tuple[float, float]], moved: Sequence[tuple[float, float]]) -> float | None:
    if len(points) < 3:
        return None
    source = np.asarray(points, np.float64)
    target = np.asarray(moved, np.float64)
    source_c, target_c = source - source.mean(0), target - target.mean(0)
    denominator = float((source_c * source_c).sum())
    return float((source_c * target_c).sum() / denominator) if denominator > 1e-9 else None


def _band_mask(height: int, width: int, band: int) -> Mask:
    mask = np.zeros((height, width), bool)
    mask[:band] = mask[-band:] = True
    mask[:, :band] = mask[:, -band:] = True
    return mask


def _decimate(image: U8, target: int = 240) -> tuple[U8, int]:
    """Every n-th pixel so the short side is about ``target`` px (key estimates, motion measures)."""
    step = max(1, min(image.shape[:2]) // target)
    return image[::step, ::step], step


def _frame_key(pixels: U8, job: Job, band: int) -> F32:
    """The take's backdrop key from the border ring of a decimated frame (I2V keys drift)."""
    small, step = _decimate(pixels[..., :3])
    key, _info = matte.estimate_key(small, job.key, ring=max(1, band // step))
    return key


def _subject_mask(pixels: U8, key: F32, keyed: bool) -> Mask:
    """Keyed frames: alpha > 16. Raw frames: RGB distance from the key above 64."""
    if keyed:
        alpha_mask: Mask = pixels[..., 3] > THRESHOLD
        return alpha_mask
    offset = pixels[..., :3].astype(np.float32) - key
    distance_mask: Mask = np.sqrt((offset * offset).sum(-1)) > QC_SUBJECT_DISTANCE
    return distance_mask


def _subject_stats(mask: Mask, band: int) -> dict[str, Any] | None:
    box = mask_bbox(mask)
    if box is None:
        return None
    return {"area": int(mask.sum()), "box": box,
            "anchor": raster.anchor_from_mask(mask, "stance", band_rows=band)}


def _take_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                ids.add(str(json.loads(line).get("take")))
            except (ValueError, AttributeError):
                raise ValueError(f"{path.name} line {number} is not a JSON object") from None
    return ids


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _fps_value(text: str) -> float:
    numerator, _, denominator = str(text).partition("/")
    return float(numerator) / float(denominator or 1)


def master_to_video(job: Job, fit: VideoFit, point: Sequence[float]) -> tuple[float, float]:
    """A master (sheet) px point in video px."""
    origin = job.view_box[:2] if job.view_box else (0, 0)
    px, py = point[0] - origin[0], point[1] - origin[1]
    return (fit.k[0] * (job.offset[0] + job.scale * px) + fit.c[0],
            fit.k[1] * (job.offset[1] + job.scale * py) + fit.c[1])


@dataclass(frozen=True)
class TakeReference:
    """The master as the job placed it, seen in the take's video px."""

    fit: VideoFit
    luma: F32
    stats: dict[str, Any]
    stance_band: int
    landmarks: list[tuple[int, int]]
    identity_box: list[int] | None
    identity_step: int
    identity_template: npt.NDArray[Any] | None


def _identity_box(job: Job, fit: VideoFit, mask: Mask, box: Sequence[int], size: Sequence[int],
                  requested: Sequence[int] | None) -> list[int] | None:
    """identity_box (master px) in video px, or the head: the top 35% of the subject, as wide as its
    top 20% plus a margin."""
    if requested:
        x0, y0 = (math.floor(v) for v in master_to_video(job, fit, requested[:2]))
        x1, y1 = (math.ceil(v) for v in master_to_video(job, fit, requested[2:]))
    else:
        bx0, by0, bx1, by1 = box
        height = by1 - by0
        crown = np.flatnonzero(mask[by0:by0 + max(1, core_files.round_half_up(0.2 * height))].any(axis=0))
        margin = core_files.round_half_up(0.1 * (crown[-1] + 1 - crown[0]))
        x0, x1 = max(bx0, int(crown[0]) - margin), min(bx1, int(crown[-1]) + 1 + margin)
        y0, y1 = by0, by0 + max(QC_PATCH // 2, core_files.round_half_up(0.35 * height))
    x0, y0 = max(QC_SEARCH, x0), max(QC_SEARCH, y0)
    x1, y1 = min(size[0] - QC_SEARCH, x1), min(size[1] - QC_SEARCH, y1)
    return [x0, y0, x1, y1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def _block_mean(image: npt.NDArray[Any], step: int) -> npt.NDArray[Any]:
    """Mean of step x step blocks (the trailing partial block is dropped)."""
    if step == 1:
        return image
    height, width = (image.shape[0] // step) * step, (image.shape[1] // step) * step
    blocks: npt.NDArray[Any] = image[:height, :width].reshape(height // step, step, width // step, step).mean(
        axis=(1, 3))
    return blocks


def _take_reference(job: Job, view: U8, first: U8, options: GateOptions) -> TakeReference:
    size = (first.shape[1], first.shape[0])
    fit = video_fit(job.canvas, size, options.fit or "auto")
    placed = place_in_video(view, job, fit)
    rgb = prep.composite_on_key(placed, job.key_rgb)
    luma = _luma(rgb)
    keyed = int(first[..., 3].min()) < 255
    # the reference subject follows the same rule as the frames, so their areas compare without bias
    mask = placed[..., 3] > THRESHOLD if keyed else _subject_mask(rgb, np.asarray(job.key_rgb, np.float32), False)
    box = mask_bbox(mask)
    if box is None:
        raise ValueError("The master does not land inside the video frame; check the job and the fit")
    stance_band = anchor_band(box[3] - box[1])
    identity = _identity_box(job, fit, mask, box, size, options.identity_box)
    step, template = 1, None
    if identity:
        step = max(1, math.ceil(max(identity[2] - identity[0], identity[3] - identity[1]) / 96))
        template = _block_mean(luma[identity[1]:identity[3], identity[0]:identity[2]], step)
    stats = {"area": int(mask.sum()), "box": box, "anchor": raster.anchor_from_mask(mask, "stance",
                                                                                     band_rows=stance_band)}
    return TakeReference(fit, luma, stats, stance_band,
                         pick_landmarks(luma, mask, options.landmarks, QC_PATCH, QC_SEARCH), identity, step, template)


def _sample_scores(reference: TakeReference, luma: F32,
                   min_ncc: float) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Landmark matches (with a similarity-fit scale) and the identity NCC of one sampled frame."""
    matches = [ncc_search(reference.luma[y:y + QC_PATCH, x:x + QC_PATCH], luma, x, y, QC_SEARCH)
               for x, y in reference.landmarks]
    good = [(point, match) for point, match in zip(reference.landmarks, matches, strict=True)
            if match and match["ncc"] >= min_ncc and abs(match["dx"]) < QC_SEARCH and abs(match["dy"]) < QC_SEARCH]
    half = QC_PATCH / 2
    scale = _similarity_scale([(x + half, y + half) for (x, y), _ in good],
                              [(x + half + m["dx"], y + half + m["dy"]) for (x, y), m in good])
    values = [match["ncc"] for match in matches if match]
    landmarks = {"matched": len(good), "medianNcc": round(float(np.median(values)), 4) if values else None,
                 "scale": None if scale is None else round(scale, 5)}
    identity = None
    if reference.identity_template is not None and reference.identity_box is not None:
        step = reference.identity_step
        x0, y0 = reference.identity_box[:2]
        search = max(1, math.ceil(QC_SEARCH / step))
        image = _block_mean(luma[y0 % step:, x0 % step:], step)
        match = ncc_search(reference.identity_template, image, x0 // step, y0 // step, search)
        identity = {"ncc": None if match is None else round(match["ncc"], 4),
                    "dx": None if match is None else match["dx"] * step,
                    "dy": None if match is None else match["dy"] * step}
    return landmarks, identity


# --------------------------------------------------------------------------- judging one take

@dataclass
class _Measures:
    """一段视频逐帧量出来的东西，交给 _take_line 定结论。"""

    size: tuple[int, int]
    fps: float
    count: int
    band: int
    start_span: list[int]
    end_span: list[int]
    edge_frames: list[dict[str, Any]]
    key_drift: list[float]
    changes: list[float]
    poses: dict[int, dict[str, float]]
    landmark_rows: list[dict[str, Any]]
    identity_rows: list[dict[str, Any]]
    inputs: list[dict[str, str]]


def _measure_take(job: Job, reference: TakeReference, frame_files: Sequence[Path], first: U8, first_digest: str,
                  fps: float, source: dict[str, Any], takes: Path, options: GateOptions) -> _Measures:
    size = (first.shape[1], first.shape[0])
    keyed = int(first[..., 3].min()) < 255
    fit = reference.fit
    count = len(frame_files)
    to_source = (1.0 / (fit.k[0] * job.scale), 1.0 / (fit.k[1] * job.scale))
    band = options.edge_band or max(4, math.floor(job.margin * min(fit.k) * 0.6))
    band = min(band, max(1, min(size) // 4))
    band_mask = _band_mask(size[1], size[0], band)
    band_px = int(band_mask.sum())
    calm = max(1, core_files.round_half_up(CALM_SPAN_S * fps))
    start_span = list(range(min(count, calm)))
    end_span = list(range(max(0, count - calm), count)) if job.returns_to_rest and count > calm else []
    samples = sorted({core_files.round_half_up(i * (count - 1) / max(1, min(options.samples, count) - 1))
                      for i in range(min(options.samples, count))})

    edge_frames: list[dict[str, Any]] = []
    key_drift: list[float] = []
    changes: list[float] = []
    poses: dict[int, dict[str, float]] = {}
    landmark_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    digests: list[str] = []
    job_key = np.asarray(job.key_rgb, np.float32)
    base: F32 | None = None
    for index, path in enumerate(frame_files):
        pixels, digest = (first, first_digest) if index == 0 else load_pixels(path)
        digests.append(digest)
        if (pixels.shape[1], pixels.shape[0]) != size:
            raise ValueError(f"{path.name} is {pixels.shape[1]}x{pixels.shape[0]}; the take is {size[0]}x{size[1]}")
        key = job_key if keyed else _frame_key(pixels, job, band)
        key_drift.append(float(np.sqrt(((key - job_key) ** 2).sum())))
        if keyed:
            impure = int((pixels[..., 3][band_mask] > THRESHOLD).sum())
        else:
            ring = pixels[..., :3][band_mask].astype(np.float32) - key
            impure = int(((ring * ring).sum(-1) > matte.KEY_TOLERANCE ** 2).sum())
        if impure > options.max_edge_impure * band_px:
            edge_frames.append({"frame": index, "impurePx": impure, "fraction": round(impure / band_px, 6)})
        small = _luma(_decimate(pixels)[0])
        base = small if base is None else base
        changes.append(float((np.abs(small - base) > QC_CHANGE_LEVELS).mean()))
        if index == 0 or index in end_span:
            stats = _subject_stats(_subject_mask(pixels, key, keyed), reference.stance_band)
            if stats:
                poses[index] = {"scale": math.sqrt(stats["area"] / reference.stats["area"]),
                                "dx": (stats["anchor"][0] - reference.stats["anchor"][0]) * to_source[0],
                                "dy": (stats["anchor"][1] - reference.stats["anchor"][1]) * to_source[1]}
        if index in samples:
            marks, identity = _sample_scores(reference, _luma(pixels), options.min_landmark_ncc)
            landmark_rows.append({"frame": index, **marks})
            if identity:
                identity_rows.append({"frame": index, **identity})
    if source["kind"] == "video":
        inputs = [{"path": source["name"], "sha256": source["sha256"]}]
    else:
        inputs = [{"path": ref_path(path, takes.resolve().parent), "sha256": digest}
                  for path, digest in zip(frame_files, digests, strict=True)]
    return _Measures(size, fps, count, band, start_span, end_span, edge_frames, key_drift, changes, poses,
                     landmark_rows, identity_rows, inputs)


def _take_line(job: Job, reference: TakeReference, take_id: str, source: dict[str, Any], takes: Path,
               options: GateOptions, m: _Measures) -> dict[str, Any]:
    """Gates, warnings and the take.v1 line; ``m.inputs`` are the take's video or frame file refs."""
    start = m.poses.get(0)
    end = [m.poses[index] for index in m.end_span if index in m.poses]
    end_scale = float(np.median([pose["scale"] for pose in end])) if end else None
    end_drift = None
    if end:
        end_drift = math.hypot(float(np.median([pose["dx"] for pose in end])),
                               float(np.median([pose["dy"] for pose in end])))
    start_drift = math.hypot(start["dx"], start["dy"]) if start else None
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    warnings: list[str] = []

    def gate(check_id: str, ok: bool | None, value: Any, threshold: Any, reason: str) -> None:
        checks.append({"id": check_id, "status": "skipped" if ok is None else ("pass" if ok else "fail"),
                       "value": value, "threshold": threshold})
        if ok is False:
            reasons.append(reason)

    edge_frames, landmark_rows, identity_rows = m.edge_frames, m.landmark_rows, m.identity_rows
    worst = max(edge_frames, key=lambda item: item["fraction"]) if edge_frames else {"fraction": 0.0, "frame": None}
    gate("edge-key-purity", not edge_frames, [item["frame"] for item in edge_frames], options.max_edge_impure,
         f"edge key purity: {len(edge_frames)} frame(s) have non-key pixels in the {m.band} px border band (worst "
         f"{worst['fraction']:.2%} at frame {worst['frame']}); the subject or an effect leaves the work region or the "
         "background is not flat: regenerate, don't pad")
    first_row = landmark_rows[0] if landmark_rows and landmark_rows[0]["frame"] == 0 else None
    landmarks_ok = None if not reference.landmarks or first_row is None else (
        first_row["matched"] >= 0.5 * len(reference.landmarks))
    gate("landmarks-first-frame", landmarks_ok,
         None if first_row is None else f"{first_row['matched']}/{len(reference.landmarks)}", 0.5,
         f"only {first_row['matched'] if first_row else 0}/{len(reference.landmarks)} landmarks match the reference in "
         f"frame 0 (NCC >= {options.min_landmark_ncc:g}): the take does not start from the supplied image")
    gate("camera-scale-start", None if start is None else abs(start["scale"] - 1) <= options.max_scale_change,
         None if start is None else round(start["scale"], 5), options.max_scale_change,
         f"camera scale {start['scale'] if start else 0:.3f} in frame 0: the take does not start at the reference "
         "scale; check the fit (provider crop or stretch) or regenerate")
    gate("camera-drift-start", None if start_drift is None else start_drift <= options.max_drift,
         None if start_drift is None else round(start_drift, 4), options.max_drift,
         f"frame 0 sits {start_drift or 0:.2f} source px from the reference position: check the fit or regenerate")
    gate("camera-scale-end", None if end_scale is None else abs(end_scale - 1) <= options.max_scale_change,
         None if end_scale is None else round(end_scale, 5), options.max_scale_change,
         f"camera scale {end_scale or 0:.3f} in the end calm span (frames {m.end_span[0] if m.end_span else 0}-"
         f"{m.end_span[-1] if m.end_span else 0}): push-in or pull-out; regenerate with 'locked camera, fixed scale'")
    calm_identity = [row["ncc"] for row in identity_rows
                     if (row["frame"] == 0 or row["frame"] in m.end_span) and row["ncc"] is not None]
    identity_min = min(calm_identity) if calm_identity else None
    gate("identity-calm", None if identity_min is None else identity_min >= options.min_identity_ncc,
         identity_min, options.min_identity_ncc,
         f"identity NCC {identity_min or 0:.2f} below {options.min_identity_ncc:g} in a calm frame: the head region "
         "changed or is covered")

    # calm spans: the share of pixels changed from frame 0, relative to the clip's busiest 10% of frames
    busiest = float(np.percentile(m.changes, 90))
    calm_motion = {}
    for name, span in (("start", m.start_span), ("end", m.end_span)):
        if span and busiest > 1e-3:
            calm_motion[name] = round(float(np.median([m.changes[index] for index in span])) / busiest, 4)
            moving = calm_motion[name] > 0.5
            checks.append({"id": f"calm-{name}", "status": "warn" if moving else "pass",
                           "value": calm_motion[name], "threshold": 0.5})
            if moving:
                warnings.append(f"the {name} calm span is not at the reference pose (it changes "
                                f"{calm_motion[name]:.2f}x as much as the busiest frames): "
                                + ("the take starts moving at once; frame 0 is the only rest frame" if name == "start"
                                   else "the take does not return to the reference pose"))
    if end_drift is not None and end_drift > options.max_drift:
        warnings.append(f"the end calm span sits {end_drift:.2f} source px from the reference: "
                        "consider register_frames with lock feet")
    all_identity = [row["ncc"] for row in identity_rows if row["ncc"] is not None]
    metrics = {
        "frames": m.count, "fps": m.fps, "size": list(m.size), "fitApplied": reference.fit.applied,
        "calm": {"start": [m.start_span[0], m.start_span[-1]] if m.start_span else None,
                 "end": [m.end_span[0], m.end_span[-1]] if m.end_span else None, "motionRatio": calm_motion},
        "cameraScale": {"start": None if start is None else start["scale"], "end": end_scale,
                        "landmarkFirst": first_row["scale"] if first_row else None,
                        "landmarkLast": landmark_rows[-1]["scale"] if landmark_rows else None},
        "cameraDriftSourcePx": {"start": start_drift, "end": end_drift},
        "landmarks": {"count": len(reference.landmarks), "patch": QC_PATCH, "search": QC_SEARCH,
                      "minNcc": options.min_landmark_ncc, "perFrame": landmark_rows},
        "identity": {"box": reference.identity_box, "minCalm": identity_min,
                     "minAll": min(all_identity) if all_identity else None, "perFrame": identity_rows},
        "edge": {"bandPx": m.band, "impureFrames": edge_frames},
        "keyDrift": {"median": float(np.median(m.key_drift)), "max": float(max(m.key_drift))},
        "changedShareFromFrame0": {"p90": busiest, "levels": QC_CHANGE_LEVELS},
    }
    metrics = json.loads(json.dumps(metrics, default=_plain))  # numpy scalars -> JSON numbers
    job_ref = {"path": ref_path(job.path, takes.resolve().parent), "sha256": job.sha256}
    return {
        "schema": TAKE_SCHEMA,
        "take": take_id,
        "status": "rejected" if reasons else "kept",
        "reasons": reasons,
        "warnings": warnings,
        "metrics": metrics,
        "job": job_ref,
        "action": job.action,
        "source": {**source, "frames": m.count, "size": list(m.size), "fps": m.fps},
        "qa": {
            "status": "fail" if reasons else "needs-visual-review",
            "method": "register_clip qc v1: frame 0 and the end calm span against the master as the job placed it; "
                      "36 px zero-mean NCC landmarks and head-region identity, +-15 px search; subject = RGB "
                      "distance > 64 from the take's border key (alpha > 16 for keyed frames); scale = sqrt of the "
                      "subject area ratio, drift = stance anchor shift",
            "notProven": ["mid-clip identity and anatomy (watch the take)",
                          "camera motion that returns to the reference before the end calm span",
                          "camera motion in takes that end in a new pose (victory, defeat, fx)"],
            "checks": checks,
            "inputs": [job_ref, *m.inputs],
            "outputs": [],
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        },
    }


# --------------------------------------------------------------------------- the report

def gate_report(line: dict[str, Any], *, max_drift: float = DEFAULT_MAX_DRIFT) -> dict[str, Any]:
    """从一行 take.v1 算出初检结论：

    - ``checks``：每项 {id, status, value, threshold, gates}，``gates`` 是它对应的修正语句库 id；
      上游只记成警告的"结尾离原位置太远"在这里补成 ``end-drift`` 一项（warn）。
    - ``score``：没跳过的项里 pass 记 1、warn 记 0.5、fail 记 0 的平均（0 到 1）；全跳过时是 None。
    - ``failed`` / ``warned``：没过、只警告的检查项 id。
    - ``gates``：没过和警告的项换算成的修正语句库 id（去重、保持顺序）。"""
    checks = [dict(check) for check in line["qa"]["checks"]]
    end_drift = (line.get("metrics", {}).get("cameraDriftSourcePx") or {}).get("end")
    if end_drift is not None:
        checks.append({"id": "end-drift", "status": "warn" if end_drift > max_drift else "pass",
                       "value": round(float(end_drift), 4), "threshold": max_drift})
    for check in checks:
        check["gates"] = list(CHECK_GATES.get(check["id"], ()))
    scored = [_STATUS_SCORE[check["status"]] for check in checks if check["status"] in _STATUS_SCORE]
    failed = [check["id"] for check in checks if check["status"] == "fail"]
    warned = [check["id"] for check in checks if check["status"] == "warn"]
    gates: list[str] = []
    for check_id in failed + warned:
        for gate_id in CHECK_GATES.get(check_id, ()):
            if gate_id not in gates:
                gates.append(gate_id)
    return {"checks": checks, "score": round(sum(scored) / len(scored), 4) if scored else None,
            "failed": failed, "warned": warned, "gates": gates}


def _job_file(job: StrPath) -> Path:
    path = Path(job)
    return path / prep.JOB_FILE if path.is_dir() else path


def judge_take(job: StrPath, *, video: StrPath | None = None, frames: StrPath | None = None,
               take: str | None = None, takes: StrPath | None = None, options: GateOptions | None = None,
               strict: bool = False) -> dict[str, Any]:
    """初检一段原始视频（``video``，要 ffmpeg；或一个帧文件夹 ``frames``，二选一），在 ``takes``
    （默认是 job 旁边的 takes.jsonl）追加一行 take.v1，返回：

    上游的摘要 {take, status: kept|rejected, reasons, warnings, takes, metadata}，加上 `gate_report` 的
    checks、score、failed、warned、gates。

    ``job`` 是准备输入时写的 registration_job.json（或它所在的目录）；``take`` 是这段的 id（默认取视频或
    文件夹的名字），同一个 id 只记一次（重复时抛 ValueError）。``strict`` 时被淘汰会在写完那一行后抛
    TakeRejectedError。"""
    if (video is None) == (frames is None):
        raise ValueError("judge_take needs exactly one of video and frames")
    options = options or GateOptions()
    loaded = load_job(_job_file(job))
    view = load_master_view(loaded)
    takes_path = Path(takes) if takes is not None else loaded.path.parent / TAKES_FILE
    take_id = take or (Path(video).stem if video is not None else Path(str(frames)).resolve().name)
    if take_id in _take_ids(takes_path):
        raise ValueError(f"Take {take_id!r} is already recorded in {takes_path.name}; pass a new take id")
    with tempfile.TemporaryDirectory(prefix="galley_gates_") as scratch:
        if video is not None:
            from galley.anim import video as av  # needs ffmpeg: load it only for videos
            fps = _fps_value(av.probe(video)["fps_rational"])
            frame_files = av.extract_frames(video, Path(scratch) / "frames", alpha="off")
            source = {"kind": "video", "name": Path(video).name, "sha256": core_files.sha256_file(video)}
        else:
            assert frames is not None
            frame_files = list_frames(frames, options.pattern)
            fps = options.fps
            source = {"kind": "frames", "name": Path(frames).resolve().name}
        first, first_digest = load_pixels(frame_files[0])
        reference = _take_reference(loaded, view, first, options)
        measures = _measure_take(loaded, reference, frame_files, first, first_digest, fps, source, takes_path,
                                 options)
        line = _take_line(loaded, reference, take_id, source, takes_path, options, measures)
    takes_path.parent.mkdir(parents=True, exist_ok=True)
    with open(takes_path, "a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {"take": take_id, "status": line["status"], "reasons": line["reasons"],
               "warnings": line["warnings"], "takes": str(takes_path.resolve()),
               "metadata": str(takes_path.resolve()), **gate_report(line, max_drift=options.max_drift)}
    if line["status"] == "rejected" and strict:
        raise TakeRejectedError(f"take {take_id} rejected: " + " | ".join(line["reasons"]), summary)
    return summary
