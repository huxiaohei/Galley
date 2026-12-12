"""挑循环：从抠好的 RGBA 帧里选出一段能无缝循环播放的帧（走、跑的步态循环，待机、悬浮的环境循环）。

- `select`：步态用谐波最小二乘求步幅周期、半周期防护（防止只循环一条腿）、逐帧左右腿交替检查、
  统一的接缝分数和置信度；待机、悬浮用"姿势 + 0.5 x 速度"的闭合度加非极大抑制，找不到闭合窗口时
  退回往返播放（pingpong）。两种都会找出不漂移的可用范围、去掉近乎重复的定格帧。写出
  selection.json（forge-frame-selection/v2）、loop-report.json 和审阅用的辅助图
  （循环播三遍的 GIF、接缝特写、洋葱皮、时间线）。
- `measure_stride`：按地面带匹配量出每帧的步幅（扣掉根运动），再找出最像站立姿势的入场帧。
- `loop_preview_gif`：按任意一份 v2 选择（挑循环、调节奏的结果都行）写循环播三遍的预览动图。

帧号是按文件名排序后 `*.png` 列表里的位置（从 0 数，和 review 一致），区间都是 [start, endExclusive)。
不改输入。像素证据证明不了脚的接触、身份一致和画得好不好，所以选择的状态一律是
'selected-needs-visual-review'。

注意 `fps` 是源视频的帧率（例如 30），不是想要的播放帧率；给错会找不到步幅周期。

阈值都是上游拿实测片段和合成跑者调出来的，不要改；行内注释里的 D29、P0-4 之类是上游的决策和报告编号。

上游：video2dsprite/scripts/gait_loop.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import importlib
import itertools
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from galley.core import files as core_files
from galley.image import raster

type Json = dict[str, Any]
type Array = npt.NDArray[Any]
type Bools = npt.NDArray[np.bool_]
type U8 = npt.NDArray[np.uint8]

GAIT_LOOP_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
SELECTION_V1 = "forge-frame-selection/v1"
SELECTION_V2 = "forge-frame-selection/v2"
SELECTED_STATUS = "selected-needs-visual-review"
LOOP_POLICIES = ("cycle", "pingpong", "oneshot")
KINDS = ("gait", "idle", "hover")
STATES = ("run", "walk")
MAX_FRAMES = 600

# Gait period analysis, ported from the report v2 prototype loop_select.py. The thresholds
# were set on one real clip and eight synthetic runners (references/animation-review.md).
STATE_STRIDE_SECONDS = {"run": (0.30, 1.20), "walk": (0.50, 1.60)}
GAIT_FLOOR_SECONDS = {"run": 0.35, "walk": 0.60}  # a "stride" shorter than this is one step
DEPTH_TOL = 0.15             # smallest lag-profile minimum within 15 % of the deepest = repeat period
ABS_TOL_STEPS = 0.05         # ... or within 0.05 adjacent steps of it (near-exact repeats)
PERIODICITY_MIN = 0.15       # the repeat must dip >= 15 % below the profile mean
HARMONIC_TOL = 0.25          # a k*T minimum within 25 % of P(T) joins the least-squares fit
STEADY_TOL = 0.15            # local period within 15 % of T = steady gait
TWO_STEP_FRACTION = 0.60     # paired test: mirror > same on most steady frames
TWO_STEP_RATIO = 1.25        # ... and median mirror/same >= 1.25
LOCAL_TWO_STEP_MIN = 1.10    # per-frame mirror/same below this = legs not alternating there
STEP_PROMINENCE_MIN = 0.20   # silhouette dip at T/2 must sit >= 0.2 steps below its neighbouring peaks
RATIO_EPS = 0.10             # distances below 10 % of a median step are noise
CONTEXT_RADIUS = 2
LEGS_FRACTION = 0.45
GLOBAL_SIDE = {"gait": 96, "idle": 160, "hover": 160}
LEGS_WIDTH = 160

# Window classification.
SEAM_MAX_STEPS = 1.0         # seam (context repeat) error above one ordinary step: rejected
WRAP_MAX_FACTOR = 2.0        # wrap step outside [1/2, 2] x the source step: stall or snap
DRIFT_NOTE_PCT = 1.5         # root drift per loop worth a note (percent of body height)
CLOSURE_MAX_STEPS = 1.0      # idle/hover: pose + 0.5 x velocity closure above one step does not loop
AMPLITUDE_MIN_STEPS = 2.0    # idle/hover: a window must move at least two ordinary steps
TOP_WINDOWS = 5

# Holds (near-duplicate frames) and drift.
DEDUPE_CAP = 1.2             # mean |step| (0-255) at or below which a frame may repeat its predecessor
HOLD_RELATIVE = 0.4          # ... and below 0.4 x its neighbours' steps and 0.4 x the clip's p75 step
DRIFT_TOLERANCE = 0.03       # idle/hover range ends when scale or position drifts 3 % (of body height)
GAIT_DRIFT_TOLERANCE = 0.05  # gait clips change shape every stride: scale only, smoothed per stride
DRIFT_SMOOTH_SECONDS = 2.0   # idle/hover drift signals: running median over 2 s

# Kept reduced copies (pose features without a second decode).
REDUCED_SIDE = 480
REDUCED_BUDGET_BYTES = 256 * 1024 * 1024

# measure-stride.
BAND_FRACTION = 0.04         # ground band height as a fraction of the body height
BAND_MATCH_MAX = 0.30        # band mismatch / band mass above this: the pair is not a rigid ground shift
MIN_STRIDE = (0.1, 0.002)    # a gait moves the ground at least max(0.1 px, 0.2 % of body height) per frame

REVIEW_FIRST = ("Play the 3x loop GIF at source fps and inspect the seam pair; pixel metrics cannot certify "
                "foot contact, hand or prop identity drift or the art itself.")
NOT_PROVEN = [
    "foot contact, sliding and ground penetration",
    "hand, hair, scarf or prop identity drift between frames",
    "art quality, anatomy and facing",
    "left/right alternation beyond the pixel evidence reported here",
]


# --------------------------------------------------------------------------- small helpers

round_half_up = core_files.round_half_up  # floor(value + 1/2), exact for Fractions; never banker's rounding (D30)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_fps(text: Any) -> Fraction:
    """帧率：数字或精确的 ``N/D`` 字符串（``24``、``12.5``、``24000/1001``），范围 (0, 240]。"""
    if isinstance(text, bool):
        raise ValueError("fps must be a positive number or N/D, not a boolean")
    try:
        if isinstance(text, (int, Fraction)):
            value = Fraction(text)
        elif isinstance(text, float):
            if not math.isfinite(text):
                raise ValueError
            value = Fraction(str(text))
        else:
            raw = str(text).strip()
            if "/" in raw:
                numerator, denominator = raw.split("/", 1)
                value = Fraction(int(numerator), int(denominator))
            else:
                value = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"fps must be a positive number or N/D, got {text!r}") from None
    if not 0 < value <= 240:
        raise ValueError(f"fps must be in (0, 240], got {text!r}")
    return value


def fps_text(fps: Fraction) -> str:
    """选择文件里存的精确帧率写法 ``N/D``（common.schema 的 fpsValue）。"""
    return f"{fps.numerator}/{fps.denominator}"


def parse_interval(text: str) -> tuple[int, int]:
    """``start:endExclusive``（从 0 数）转成两个整数，要求 0 <= start < endExclusive。"""
    start, sep, end = str(text).partition(":")
    try:
        if not sep:
            raise ValueError
        a, b = int(start), int(end)
    except ValueError:
        raise ValueError(f"interval must be start:endExclusive, got {text!r}") from None
    if not 0 <= a < b:
        raise ValueError(f"interval needs 0 <= start < endExclusive, got {text!r}")
    return a, b


def source_durations(count: int, fps: Fraction) -> list[int]:
    """``fps`` 下 ``count`` 个源帧各自的整数毫秒时长，总和是 round(count * 1000 / fps)。"""
    return raster.frame_durations(round_half_up(Fraction(1000 * count) / fps), count)


def kept_durations(start: int, end: int, kept: Sequence[int], fps: Fraction) -> list[int]:
    """去掉定格重复帧后，[start, end) 里留下的帧各自的时长。

    每个留下的帧一直显示到下一个留下的帧，所以整段的总时长和源片段一样；边界取整段按
    raster.frame_durations 切出来的边界。"""
    length = end - start
    total = round_half_up(Fraction(1000 * length) / fps)
    if total < length:
        raise ValueError(f"{length} frames at {fps_text(fps)} fps need at least 1 ms each")
    edges = [(2 * k * total + length) // (2 * length) for k in range(length + 1)]
    positions = [index - start for index in kept] + [length]
    return [edges[b] - edges[a] for a, b in itertools.pairwise(positions)]


def _ranges(values: Iterable[int]) -> str:
    """``[3, 4, 5, 9]`` -> ``"3-5, 9"`` for messages."""
    ordered = sorted({int(v) for v in values})
    parts: list[str] = []
    start: int | None = None
    for index, value in enumerate(ordered):
        if start is None:
            start = value
        if index + 1 == len(ordered) or ordered[index + 1] != value + 1:
            parts.append(str(start) if start == value else f"{start}-{value}")
            start = None
    return ", ".join(parts)


def jsonable(value: Any, digits: int = 6) -> Any:
    """转成不含 numpy、不含 NaN 的 JSON 值，浮点数按 ``digits`` 位取整，报告逐字节稳定。"""
    if isinstance(value, dict):
        return {str(k): jsonable(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v, digits) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return round(number, digits) if math.isfinite(number) else None
    if isinstance(value, Fraction):
        return fps_text(value)
    return value


def directory_ref(directory: Path, base: Path) -> str:
    """``directory`` 相对 ``base`` 的 POSIX 路径；没有相对路线（另一个盘）时只留目录名。清单里从不存绝对路径（D30）。"""
    return core_files.manifest_path(directory, base)


def file_ref(path: Path, base: Path, sha256: str | None = None) -> Json:
    """common.schema 的 fileRef {path, sha256, bytes}，路径相对 ``base``（另一个盘时只留文件名，D30）。"""
    return core_files.file_ref(path, base, sha256=sha256)


def resolve_directory(value: str, selection_path: Path, frames_dir: Path) -> bool:
    """选择文件的 ``sourceDirectory`` 指的是不是 ``frames_dir``。

    v1 存绝对路径；v2 存相对选择文件的路径，帧在另一个盘时只存目录名（靠哈希绑定）。"""
    target = Path(frames_dir).resolve()
    candidate = Path(value)
    resolved = candidate if candidate.is_absolute() else Path(selection_path).resolve().parent / candidate
    if resolved.resolve() == target:
        return True
    return "/" not in value and "\\" not in value and value == target.name


def write_selection_files(stage: Path, documents: Json) -> None:
    for name, document in documents.items():
        core_files.write_json(stage / name, jsonable(document))


# --------------------------------------------------------------------------- frames and features

def frame_paths(directory: Path, minimum: int = 2) -> list[Path]:
    """目录里按文件名排序的 ``*.png``（和 review.sources 的顺序相同），至少 ``minimum`` 张、至多 MAX_FRAMES 张。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"frames directory not found: {directory}")
    paths = sorted(directory.glob("*.png"))
    if len(paths) < minimum:
        raise ValueError(f"need at least {minimum} PNG frames in {directory}, found {len(paths)}")
    if len(paths) > MAX_FRAMES:
        raise ValueError(f"at most {MAX_FRAMES} frames are supported, found {len(paths)}")
    return paths


@dataclass
class Clip:
    """一个帧目录的每帧哈希和身体统计（透明度 > 32 的像素）。

    ``reduced`` 可选地保存每帧预乘透明度（'RGBa'）并按整数倍 ``reduction`` 缩小的副本，算姿势特征时不用再解码。"""
    directory: Path
    paths: list[Path]
    hashes: list[str]
    size: tuple[int, int]
    fps: Fraction
    boxes: Array
    cx: Array
    ground: Array
    area: Array
    reduced: list[Image.Image] | None = None
    reduction: int = 1
    names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.names = [path.name for path in self.paths]

    @property
    def count(self) -> int:
        return len(self.paths)

    @property
    def heights(self) -> Array:
        return self.boxes[:, 3] - self.boxes[:, 1]

    def rgba(self, index: int) -> Array:
        """第 ``index`` 帧的 RGBA 数组；文件在哈希之后被改过时报错。"""
        image, info = raster.load_rgba(self.paths[index])
        if info["sha256"] != self.hashes[index]:
            raise ValueError(f"source frame {self.paths[index].name} changed during the run; nothing published")
        return np.asarray(image)


def _reduction_factor(size: tuple[int, int], count: int) -> int:
    """Integer reduction that keeps the kept copies at most 480 px on a side and 256 MB in all."""
    width, height = size
    factor = max(1, math.ceil(max(width, height) / REDUCED_SIDE))
    while count * math.ceil(width / factor) * math.ceil(height / factor) * 4 > REDUCED_BUDGET_BYTES:
        factor += 1
    return factor


def load_clip(directory: Path, fps: Fraction, minimum: int = 2, *, allow_blank: bool = False,
              keep_reduced: bool = False) -> Clip:
    """每帧只读一次：哈希、统一的画布尺寸和身体统计。

    没有透明度 > 32 像素的空帧会报错，除非 ``allow_blank``（会淡出的特效），这时它的统计是 NaN。
    ``keep_reduced`` 保留缩小的预乘副本给 extract_features 用。"""
    paths = frame_paths(directory, minimum)
    n = len(paths)
    boxes = np.full((n, 4), np.nan)
    cx, ground, area = (np.full(n, np.nan) for _ in range(3))
    hashes: list[str] = []
    size: tuple[int, int] | None = None
    factor = 1
    reduced: list[Image.Image] | None = [] if keep_reduced else None
    for index, path in enumerate(paths):
        image, info = raster.load_rgba(path)
        if size is None:
            size = image.size
            factor = _reduction_factor(size, n)
        if image.size != size:
            raise ValueError(f"frames must share one canvas: {path.name} is {image.size[0]}x{image.size[1]}, "
                             f"{paths[0].name} is {size[0]}x{size[1]}")
        hashes.append(info["sha256"])
        if reduced is not None:
            premultiplied = image.convert("RGBa")
            reduced.append(premultiplied.reduce(factor) if factor > 1 else premultiplied)
        ys, xs = np.nonzero(np.asarray(image.getchannel("A")) > raster.BODY_ALPHA_THRESHOLD)
        if not len(xs):
            if allow_blank:
                continue
            raise ValueError(f"blank frame {path.name}: no pixel above alpha {raster.BODY_ALPHA_THRESHOLD}")
        boxes[index] = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        cx[index] = xs.mean() + 0.5
        ground[index] = np.percentile(ys, 99.0) + 1.0  # robust ground line: bottom edge of the p99 row
        area[index] = len(xs)
    if size is None:
        raise ValueError(f"no PNG frames in {directory}")
    return Clip(Path(directory), paths, hashes, size, fps, boxes, cx, ground, area, reduced, factor)


def linear_trend(values: Array) -> tuple[Array, float]:
    t = np.arange(len(values), dtype=float)
    coefficients = np.polyfit(t, values, 1)
    return np.polyval(coefficients, t), float(coefficients[0])


def _crop(pixels: Array, box: Sequence[int]) -> Array:
    """Crop with transparent padding outside the canvas."""
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = pixels.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, *pixels.shape[2:]), pixels.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = pixels[sy0:sy1, sx0:sx1]
    return out


def _gradient(planes: Array) -> Array:
    luma = 0.299 * planes[..., 0] + 0.587 * planes[..., 1] + 0.114 * planes[..., 2]
    gy, gx = np.gradient(luma)
    hypot: Array = np.hypot(gx, gy)
    return hypot


def extract_features(clip: Clip, kind: str, register: bool) -> Json:
    """在同一个并集裁框上算预乘透明度的姿势特征（步态会先按漂移对位）。

    步态：全身（长边 96 px）+ 下半身腿部（下 45%，最宽 160 px，不放大）+ 腿部亮度梯度，权重 1:2:1，
    另有一行只看透明度的剪影；待机、悬浮：全身（长边 160 px）+ 它的梯度。每行缩放到 L1 距离就是加权的
    平均绝对差；预乘透明度让看不见的 RGB 不进距离。``steps255``（检测定格帧用）比较没平移的裁图：
    整像素的对位平移可能在两张相同的帧之间跳一格。"""
    if clip.reduced is None:
        raise ValueError("extract_features needs load_clip(..., keep_reduced=True)")
    n, f = clip.count, clip.reduction
    if register:
        trend_x, slope_x = linear_trend(clip.cx)
        trend_g, slope_g = linear_trend(clip.ground)
        sx = np.rint(trend_x - trend_x.mean()).astype(int)
        sy = np.rint(trend_g - trend_g.mean()).astype(int)
    else:
        slope_x = slope_g = 0.0
        sx = sy = np.zeros(n, int)
    b = clip.boxes
    if not np.isfinite(b).all(axis=1).any():
        raise ValueError("every frame is blank: no pixel above alpha 32")
    x0, y0 = int(np.nanmin(b[:, 0] - sx)), int(np.nanmin(b[:, 1] - sy))
    x1, y1 = int(np.nanmax(b[:, 2] - sx)), int(np.nanmax(b[:, 3] - sy))
    mx, my = round_half_up(0.02 * (x1 - x0)), round_half_up(0.02 * (y1 - y0))
    union = (x0 - mx, y0 - my, x1 + mx, y1 + my)
    uw, uh = union[2] - union[0], union[3] - union[1]
    scale = GLOBAL_SIDE[kind] / max(uw, uh)
    gsize = (max(8, round_half_up(uw * scale)), max(8, round_half_up(uh * scale)))
    legs_top = round_half_up(uh * (1 - LEGS_FRACTION))
    legs_width = min(LEGS_WIDTH, max(8, round_half_up(uw / f)))
    lsize = (legs_width, max(8, round_half_up((uh - legs_top) * legs_width / uw)))
    # Pad the reduced copies so every shifted union box lies inside them.
    width, height = clip.size
    reach = max(0, -(union[0] + int(sx.min())), -(union[1] + int(sy.min())),
                union[2] + int(sx.max()) - width, union[3] + int(sy.max()) - height)
    pad = math.ceil(reach / f) + 1
    full, silhouette, previous, steps255 = [], [], None, []
    for index, frame in enumerate(clip.reduced):
        canvas = Image.new("RGBa", (frame.width + 2 * pad, frame.height + 2 * pad))
        canvas.paste(frame, (pad, pad))
        bx0, by0 = (union[0] + sx[index]) / f + pad, (union[1] + sy[index]) / f + pad
        bx1, by1 = (union[2] + sx[index]) / f + pad, (union[3] + sy[index]) / f + pad
        g = np.asarray(canvas.resize(gsize, Image.Resampling.BOX, box=(bx0, by0, bx1, by1)), np.float32) / 255.0
        still = g if not register else np.asarray(canvas.resize(
            gsize, Image.Resampling.BOX, box=(union[0] / f + pad, union[1] / f + pad, union[2] / f + pad,
                                              union[3] / f + pad)), np.float32) / 255.0
        if previous is not None:
            steps255.append(float(np.abs(still - previous).mean()) * 255.0)
        previous = still
        if kind == "gait":
            legs = np.asarray(canvas.resize(lsize, Image.Resampling.BOX, box=(bx0, by0 + legs_top / f, bx1, by1)),
                              np.float32) / 255.0
            grad = _gradient(legs)
            full.append(np.concatenate([g.ravel() / (4 * g.size), legs.ravel() * (2 / (4 * legs.size)),
                                        grad.ravel() / (4 * grad.size)]))
            silhouette.append(np.concatenate([g[..., 3].ravel() / (3 * g[..., 3].size),
                                              legs[..., 3].ravel() * (2 / (3 * legs[..., 3].size))]))
        else:
            grad = _gradient(g)
            full.append(np.concatenate([g.ravel() / (2 * g.size), grad.ravel() / (2 * grad.size)]))
    return {"full": np.stack(full).astype(np.float64),
            "silhouette": np.stack(silhouette).astype(np.float64) if silhouette else None,
            "steps255": np.asarray(steps255), "union": list(union), "global_size": list(gsize),
            "legs_size": list(lsize) if kind == "gait" else None,
            "legs_top_px": legs_top if kind == "gait" else None, "registration": bool(register),
            "reduction": f, "drift": {"cx_slope_px_per_frame": slope_x, "ground_slope_px_per_frame": slope_g}}


def pairwise_l1(features: Array) -> Array:
    """两两的绝对差之和组成的对称矩阵（有 scipy 用 pdist，否则用 numpy；``FORGE_CORE_NO_SCIPY=1`` 强制用 numpy）。"""
    n = len(features)
    if os.environ.get("FORGE_CORE_NO_SCIPY", "") in ("", "0"):
        try:
            distance = importlib.import_module("scipy.spatial.distance")
        except ImportError:
            pass
        else:
            square: Array = distance.squareform(distance.pdist(features, "cityblock"))
            return square
    distances = np.zeros((n, n))
    for i in range(n - 1):
        distances[i, i + 1:] = np.abs(features[i + 1:] - features[i]).sum(axis=1)
    return distances + distances.T


def detect_holds(steps255: Array, cap: float) -> Array:
    """只是重复上一帧的定格帧（24 fps 片段里的 12 或 8 fps 内容）。

    第 i 帧是定格帧的条件：它和 i-1 的差（预乘姿势裁图的 0-255 平均绝对差）不超过 ``cap``，小于两侧较大
    那一步的 0.4 倍，也小于整段第 75 百分位步长的 0.4 倍。``cap`` 为 0 时不检测。"""
    n = len(steps255) + 1
    holds = np.zeros(n, bool)
    if cap <= 0 or len(steps255) < 2:
        return holds
    padded = np.concatenate([[0.0], steps255, [0.0]])
    neighbours = np.maximum(padded[:-2], padded[2:])
    typical = float(np.percentile(steps255, 75))
    holds[1:] = (steps255 <= cap) & (steps255 < HOLD_RELATIVE * neighbours) & (steps255 < HOLD_RELATIVE * typical)
    return holds


def _moving_median(values: Array, window: int) -> Array:
    window = max(1, int(window) | 1)
    if window == 1 or len(values) < 2:
        return values.astype(float)
    padded = np.pad(values.astype(float), window // 2, mode="edge")
    median: Array = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    return median


def drift_range(clip: Clip, kind: str, reference: tuple[int, int], smooth: int, tolerance: float) -> Json:
    """会漂移时的可用范围：从参考区间开始，到身体漂走为止。

    尺度用 sqrt(面积) 相对参考区间（推镜头会变大）；待机还看地面线和重心 x，悬浮只看重心 x（上下浮动是
    动作，不算漂移）。信号先按 ``smooth`` 帧做中值平滑，范围在参考区间之后第一个超过 ``tolerance``
    （尺度的比例，位置则是身高的这个比例）的帧结束。"""
    n = clip.count
    r0 = max(0, min(n - 1, int(reference[0])))
    r1 = max(r0 + 1, min(n, int(reference[1])))
    scale = _moving_median(np.sqrt(clip.area), smooth)
    body = float(np.median(clip.heights[r0:r1]))
    signals = {"scale": (scale / float(np.median(scale[r0:r1])) - 1.0) / tolerance}
    if kind == "idle":
        ground = _moving_median(clip.ground, smooth)
        signals["ground"] = (ground - float(np.median(ground[r0:r1]))) / (tolerance * body)
    if kind in ("idle", "hover"):
        cx = _moving_median(clip.cx, smooth)
        signals["x"] = (cx - float(np.median(cx[r0:r1]))) / (tolerance * body)
    deviation = np.max(np.abs(np.stack(list(signals.values()))), axis=0)
    beyond = np.nonzero(deviation[r1:] > 1.0)[0]
    end = int(r1 + beyond[0]) if len(beyond) else n
    reason = None
    if end < n:
        name = max(signals, key=lambda key: abs(signals[key][end]))
        value = signals[name][end] * tolerance * 100
        reason = (f"scale {value:+.1f}% at frame {end}" if name == "scale"
                  else f"{name} drift {value:+.1f}% of body height at frame {end}")
    return {"start": 0, "endExclusive": end, "reference": [r0, r1], "smoothFrames": max(1, int(smooth) | 1),
            "tolerance": tolerance, "signals": sorted(signals), "reason": reason,
            "maxDeviation": float(deviation.max()) * tolerance, "_deviation": deviation}


def moving_steps(steps: Array, holds: Array) -> Array:
    """Steps that carry motion: not into a held duplicate and not exactly zero (a duplicate
    frame counts as no evidence even when hold detection is off)."""
    return steps[~holds & (steps > 1e-12)]


# --------------------------------------------------------------------------- gait period

def lag_profile(D: Array, max_lag: int, rows: Array | None = None) -> Array:
    """P(L) = mean D[j, j + L] over rows j (all frames by default)."""
    n = len(D)
    profile = np.full(max_lag + 2, np.nan)
    for lag in range(1, min(max_lag + 1, n - 1) + 1):
        j = np.arange(n - lag) if rows is None else rows[rows + lag < n]
        if len(j):
            profile[lag] = float(D[j, j + lag].mean())
    return profile


def local_minima(P: Array, lo: int, hi: int) -> list[int]:
    return [L for L in range(max(2, lo), min(hi, len(P) - 2) + 1)
            if np.isfinite(P[L - 1]) and np.isfinite(P[L + 1]) and P[L] <= P[L - 1] and P[L] <= P[L + 1]]


def parabola(P: Array, L: int) -> tuple[float, float]:
    """Sub-frame vertex (lag, value) of the parabola through L-1, L, L+1."""
    a, b, c = P[L - 1], P[L], P[L + 1]
    den = a - 2 * b + c
    if not np.isfinite(den) or den <= 1e-12:
        return float(L), float(b)
    d = 0.5 * (a - c) / den
    return float(L + d), float(b - 0.25 * (a - c) * d)


def global_period(P: Array, lo: int, hi: int) -> Json:
    """Repeat period T: the shortest deep minimum, refined by least squares over T, 2T, 3T."""
    mins = local_minima(P, lo, hi)
    if not mins:
        return {"status": "no-period", "why": f"no local minimum of the lag profile in [{lo}, {hi}] frames"}
    deepest = min(P[L] for L in mins)
    tol = max(1e-6, ABS_TOL_STEPS * float(P[1]))
    L1 = min(L for L in mins if P[L] <= deepest * (1 + DEPTH_TOL) + tol)
    depth = 1 - P[L1] / float(np.nanmean(P[lo:hi + 1]))
    if depth < PERIODICITY_MIN:
        return {"status": "no-period",
                "why": (f"the lag profile is flat: the best repeat at {L1} frames is only {100 * depth:.0f}% below "
                        f"the profile mean (need {100 * PERIODICITY_MIN:.0f}%); the motion does not repeat")}
    T1, _ = parabola(P, L1)
    harmonics = [{"k": 1, "lag": L1, "lag_subframe": T1, "P": float(P[L1])}]
    for k in (2, 3):
        candidates = [L for L in local_minima(P, math.floor(k * T1 - 2), math.ceil(k * T1 + 2))
                      if len(P) > L + 1 and np.isfinite(P[L + 1])]
        if candidates:
            Lk = min(candidates, key=lambda L: P[L])
            if P[Lk] <= P[L1] * (1 + HARMONIC_TOL):
                harmonics.append({"k": k, "lag": Lk, "lag_subframe": parabola(P, Lk)[0], "P": float(P[Lk])})
    ks = np.array([h["k"] for h in harmonics], float)
    lags = np.array([h["lag_subframe"] for h in harmonics], float)
    return {"status": "ok", "local_minima": [[L, float(P[L])] for L in mins], "L1": L1,
            "harmonics": harmonics, "T": float((ks * lags).sum() / (ks * ks).sum())}


def _refine_minimum(profile: Array, lo: int, hi: int) -> Array:
    """Per row of a profile over lags lo-1..hi+1: the argmin lag in [lo, hi], parabola-refined;
    NaN when the minimum sits on the search edge."""
    best = np.argmin(profile[:, 1:-1], axis=1)
    lag = lo + best
    rows = np.arange(len(profile))
    a, b, c = profile[rows, best], profile[rows, best + 1], profile[rows, best + 2]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(den > 1e-12, 0.5 * (a - c) / den, 0.0)
    return np.where((lag > lo) & (lag < hi), lag + shift, np.nan)


def local_period(D: Array, T: float, radius: int = CONTEXT_RADIUS, search: float = 4) -> tuple[Array, Array]:
    """Best lag near T per frame, averaged over frames t-radius..t+radius.

    Returns the local period (NaN where unmeasurable or where the best lag sits on the
    search edge, i.e. cadence far from T) and the mask of measurable frames.
    """
    n = len(D)
    out = np.full(n, np.nan)
    measurable = np.zeros(n, bool)
    lo, hi = max(3, math.floor(T - search)), math.ceil(T + search)
    rows = np.arange(radius, n - radius - hi - 1)
    if not len(rows):
        return out, measurable
    profile = np.zeros((len(rows), hi - lo + 3))
    for column, lag in enumerate(range(lo - 1, hi + 2)):
        diagonal = np.diagonal(D, lag)
        profile[:, column] = sum(diagonal[rows + k] for k in range(-radius, radius + 1)) / (2 * radius + 1)
    out[rows] = _refine_minimum(profile, lo, hi)
    measurable[rows] = True
    return out, measurable


def _stride_lags(T: float) -> tuple[range, range]:
    same = range(math.floor(T - 1.5), math.ceil(T + 1.5) + 1)
    half = range(max(1, math.floor(T / 2 - 1)), math.ceil(T / 2 + 1) + 1)
    return same, half


def paired_half_test(D: Array, T: float, frames: Array, eps: float) -> Json:
    """Frames one step apart (T/2) against frames one stride apart (T), paired per frame."""
    n = len(D)
    same_l, half_l = _stride_lags(T)
    frames = np.asarray([t for t in frames if t + max(same_l) < n], int)
    if not len(frames):
        return {"pairs": 0}
    same = np.min([D[frames, frames + L] for L in same_l], axis=0)
    mirror = np.min([D[frames, frames + L] for L in half_l], axis=0)
    ratio = (mirror + eps) / (same + eps)
    return {"pairs": len(ratio), "fraction_mirror_farther": float(np.mean(mirror > same)),
            "median_ratio": float(np.median(ratio)), "p10_ratio": float(np.percentile(ratio, 10)),
            "same_lags": [min(same_l), max(same_l)], "mirror_lags": [min(half_l), max(half_l)]}


def per_frame_two_step(D: Array, T: float, eps: float) -> Array:
    """mirror(t) / same(t) per frame with +-2 frames of context; NaN where the stride runs past the clip."""
    n = len(D)
    same_l, half_l = _stride_lags(T)
    span = n - max(same_l)
    ratio = np.full(n, np.nan)
    if span <= 0:
        return ratio
    t = np.arange(span)
    lo, hi = np.maximum(0, t - CONTEXT_RADIUS), np.minimum(span - 1, t + CONTEXT_RADIUS)

    def context(lag: int) -> Array:
        cumulative = np.concatenate([[0.0], np.cumsum(np.diagonal(D, lag)[:span])])
        mean: Array = (cumulative[hi + 1] - cumulative[lo]) / (hi - lo + 1)
        return mean

    mirror = np.min([context(L) for L in half_l], axis=0)
    same = np.min([context(L) for L in same_l], axis=0)
    ratio[:span] = (mirror + eps) / (same + eps)
    return ratio


def step_lags(D_sil: Array, T: float, search: int = 4) -> Array:
    """Per frame: sub-frame lag of the best silhouette match near T/2, the duration of the step
    that starts there (a mirrored pose repeats the silhouette, not the colours)."""
    n = len(D_sil)
    half = round_half_up(T / 2)
    lo, hi = max(3, half - search), half + search
    out = np.full(n, np.nan)
    rows = np.arange(max(0, n - hi - 1))
    if not len(rows):
        return out
    profile = np.stack([D_sil[rows, rows + L] for L in range(lo - 1, hi + 2)], axis=1)
    out[rows] = _refine_minimum(profile, lo, hi)
    return out


def analyse_period(D: Array, D_sil: Array, lo: int, hi: int, fps: Fraction, state: str,
                   step_eps: float) -> Json:
    """Stride period, half-period guard and per-frame usability of a gait clip."""
    n = len(D)
    rate = float(fps)
    max_lag = min(n - 3, 3 * hi + 3)
    P_all = lag_profile(D, max_lag)
    period = global_period(P_all, lo, hi)
    if period["status"] != "ok":
        return period
    lp, _ = local_period(D, period["T"])
    rows = np.nonzero(np.isfinite(lp) & (np.abs(lp - period["T"]) <= STEADY_TOL * period["T"]))[0]
    # Re-estimate on the steady segment: an irregular start must not set the period.
    P = lag_profile(D, max_lag, rows) if len(rows) >= 2 * hi else P_all
    refined = global_period(P, lo, hi)
    if refined["status"] == "ok":
        period = refined
    T = period["T"]
    lp, measurable = local_period(D, T)
    lp_ok = np.isfinite(lp) & (np.abs(lp - T) <= STEADY_TOL * T)
    rows = np.nonzero(lp_ok)[0]
    test_rows = rows if len(rows) else np.arange(n)
    t_full = paired_half_test(D, T, test_rows, step_eps)
    two_step = (t_full.get("fraction_mirror_farther", 0) >= TWO_STEP_FRACTION
                and t_full.get("median_ratio", 0) >= TWO_STEP_RATIO)
    # A stride holds two mirrored steps, so the silhouette dips again near T/2. Without that
    # dip, T itself may be one step of a gait whose legs look alike.
    Q = lag_profile(D_sil, max_lag, rows if len(rows) >= 2 * hi else None)
    half = [L for L in range(max(2, math.floor(T / 2 - 1.5)), math.ceil(T / 2 + 1.5) + 1) if len(Q) > L + 1]
    hmin = min(half, key=lambda L: Q[L])
    is_min = bool(Q[hmin] <= Q[hmin - 1] and Q[hmin] <= Q[hmin + 1])
    peaks = (np.nanmax(Q[1:hmin + 1]), np.nanmax(Q[hmin:round_half_up(T) + 1]))
    prominence = float((min(peaks) - Q[hmin]) / Q[1]) if Q[1] > 0 else 0.0
    step_structure = is_min and prominence >= STEP_PROMINENCE_MIN
    floor_s = GAIT_FLOOR_SECONDS[state]
    if T / rate < floor_s:
        verdict = "one-step-double-it"
        why = f"T = {T / rate:.3f} s is under the {state} gait floor {floor_s} s: T is one step, so one stride is 2T"
    elif step_structure and two_step:
        verdict = "full-stride"
        why = (f"the silhouette dips at the half stride (lag {hmin}, prominence {prominence:.2f} steps), so T holds "
               f"two mirrored steps, and frames one step apart (lags {t_full['mirror_lags']}) differ from frames "
               f"one stride apart (lags {t_full['same_lags']}) on {100 * t_full['fraction_mirror_farther']:.0f}% "
               f"of steady frames (median x{t_full['median_ratio']:.2f}): the steps are distinguishable, so a "
               f"T window is one full stride and a T/2 window would loop one leg")
    elif step_structure:
        verdict = "full-stride-legs-alike"
        why = ("T holds two mirrored steps that look alike in pixels: a T window is one stride; a human should "
               "still confirm left/right alternation")
    else:
        verdict = "ambiguous"
        why = ("no step structure inside T (the silhouette does not dip at T/2): T may itself be one step of a "
               "gait whose legs look alike, so one stride is taken as 2T; confirm left/right alternation")
    S = T if verdict in ("full-stride", "full-stride-legs-alike") else 2 * T
    stride_test = paired_half_test(D, S, test_rows, step_eps)
    distinct_at_S = (stride_test.get("fraction_mirror_farther", 0) >= TWO_STEP_FRACTION
                     and stride_test.get("median_ratio", 0) >= TWO_STEP_RATIO)
    ratio = per_frame_two_step(D, S, step_eps)
    # Unusable: a measurable frame whose cadence is off (or whose best lag sat on the search
    # edge), and, when the clip shows distinct steps at S, a frame whose legs do not alternate.
    bad = measurable & ~lp_ok
    if distinct_at_S:
        bad |= np.isfinite(ratio) & (ratio < LOCAL_TWO_STEP_MIN)
    # Frames at the clip edges have no cadence evidence: they inherit the nearest measured frame.
    measured = np.nonzero(measurable)[0]
    if len(measured):
        bad[:measured[0]] = bad[measured[0]]
        bad[measured[-1] + 1:] = bad[measured[-1]]
    usable_rows = np.nonzero(~bad & np.isfinite(lp))[0]
    prof_mean = float(np.nanmean(P[lo:hi + 1]))
    rT = round_half_up(T)
    PT = parabola(P, rT)[1] if 2 <= rT < len(P) - 1 else float(P[rT])
    return {"status": "ok", **period, "T_frames": T, "T_seconds": T / rate, "S_frames": S, "S_seconds": S / rate,
            "T_from_whole_clip": global_period(P_all, lo, hi).get("T"),
            "steady_frames": [int(usable_rows.min()), int(usable_rows.max())] if len(usable_rows) else None,
            "steady_count": len(usable_rows),
            "stride_two_step_test": {**stride_test, "distinct_steps": bool(distinct_at_S)},
            "half_period_test": t_full,
            "step_structure": {"silhouette_half_lag": hmin, "is_local_min": is_min,
                               "prominence_in_steps": prominence, "required": STEP_PROMINENCE_MIN,
                               "present": bool(step_structure)},
            "periodicity": 1 - PT / prof_mean if prof_mean > 0 else 0.0,
            "P_over_step_at_T": PT / float(P[1]) if P[1] > 0 else None,
            "verdict": verdict, "why": why,
            "unusable_frames": [int(i) for i in np.nonzero(bad)[0]],
            "_local_period": lp, "_two_step_ratio": ratio, "_step_lags": step_lags(D_sil, S)}


# --------------------------------------------------------------------------- analysis

@dataclass
class Analysis:
    """挑循环、分类窗口、审阅图要用的全部分析结果。"""
    clip: Clip
    kind: str
    state: str | None
    features: Json
    D: Array
    D_sil: Array | None
    DV: Array | None
    holds: Array
    step_median: float
    body_height: float
    usable: Json
    period: Json | None = None
    unusable: list[int] = field(default_factory=list)
    lengths: Json = field(default_factory=dict)

    @property
    def steps(self) -> Array:
        return np.diagonal(self.D, 1)

    @property
    def gait(self) -> Json:
        """步态的周期分析（只有 kind 为 gait 时才有）。"""
        if self.period is None:
            raise ValueError(f"a {self.kind} analysis has no gait period")
        return self.period

    @property
    def velocity(self) -> Array:
        """待机、悬浮的速度距离矩阵（步态没有）。"""
        if self.DV is None:
            raise ValueError("a gait analysis has no velocity distances")
        return self.DV


def analyse(frames_dir: Path, fps: Any, kind: str = "gait", state: str = "run", *,
            dedupe_cap: float = DEDUPE_CAP, drift_tolerance: float | None = None,
            min_seconds: float = 0.5, max_seconds: float = 4.0) -> Analysis:
    """分析一个帧目录，挑循环、分类窗口和审阅图都用这份结果；无法做循环分析时抛 ValueError。

    ``fps`` 是源帧率；步态至少 12 帧，待机、悬浮至少 8 帧。"""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if kind == "gait" and state not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}")
    if not math.isfinite(dedupe_cap) or dedupe_cap < 0:
        raise ValueError("--dedupe-cap must be a finite number >= 0 (0 disables hold detection)")
    if drift_tolerance is not None and not 0 < drift_tolerance < 1:
        raise ValueError("--drift-tolerance must be in (0, 1)")
    if not 0 < min_seconds <= max_seconds:
        raise ValueError("idle/hover loop bounds need 0 < --min-seconds <= --max-seconds")
    rate = parse_fps(fps)
    clip = load_clip(Path(frames_dir), rate, minimum=12 if kind == "gait" else 8, keep_reduced=True)
    n = clip.count
    feats = extract_features(clip, kind, register=kind == "gait")
    clip.reduced = None  # features done: release the reduced copies
    full = feats.pop("full")
    D = pairwise_l1(full)
    silhouette = feats.pop("silhouette")
    D_sil = pairwise_l1(silhouette) if silhouette is not None else None
    DV = pairwise_l1(np.diff(full, axis=0)) if kind != "gait" else None
    del full
    holds = detect_holds(feats["steps255"], dedupe_cap)
    moving = moving_steps(np.diagonal(D, 1), holds[1:])
    if not len(moving):
        raise ValueError("static clip: consecutive frames are identical, nothing moves to loop")
    step_median = float(np.median(moving))
    body = float(np.median(clip.heights))
    rate_f = float(rate)
    if kind == "gait":
        smin, smax = STATE_STRIDE_SECONDS[state]
        lo, hi = max(4, round_half_up(smin * rate_f)), min(n // 2, round_half_up(smax * rate_f))
        if hi < lo + 2:
            raise ValueError(f"{n} frames at {fps_text(rate)} fps are too few to find a {state} stride of "
                             f"{smin}-{smax} s; supply a longer clip")
        if D_sil is None:
            raise ValueError("gait features carry a silhouette row")
        period = analyse_period(D, D_sil, lo, hi, rate, state, RATIO_EPS * step_median)
        if period["status"] != "ok":
            raise ValueError(f"no gait period: {period['why']}")
        stride = max(1, round_half_up(period["S_frames"]))
        steady = period["steady_frames"] or [0, n - 1]
        usable = drift_range(clip, kind, (steady[0], steady[0] + stride), stride,
                             GAIT_DRIFT_TOLERANCE if drift_tolerance is None else drift_tolerance)
        return Analysis(clip, kind, state, feats, D, D_sil, None, holds, step_median, body, usable,
                        period=period, unusable=period["unusable_frames"],
                        lengths={"strideWindowFrames": [lo, hi]})
    # A 2 s running median removes breathing and sway cycles up to 2 s but follows a
    # monotonic ramp such as a push-in without delay.
    usable = drift_range(clip, kind, (0, max(3, round_half_up(0.5 * rate_f))),
                         max(3, round_half_up(DRIFT_SMOOTH_SECONDS * rate_f)),
                         DRIFT_TOLERANCE if drift_tolerance is None else drift_tolerance)
    min_len = max(4, round_half_up(min_seconds * rate_f))
    max_len = max(min_len, round_half_up(max_seconds * rate_f))
    return Analysis(clip, kind, None, feats, D, D_sil, DV, holds, step_median, body, usable,
                    lengths={"minFrames": min_len, "maxFrames": max_len})


# --------------------------------------------------------------------------- gait windows

def phase_tolerance(strides: int, stride_frames: float) -> float:
    """Allowed |frames - strides x local period|: 1 frame (1.5 for two strides) or 7 % per stride."""
    return max(0.5 + 0.5 * strides, 0.07 * strides * stride_frames)


def _window_drift(a: Analysis, s: int, e: int) -> Json:
    clip = a.clip
    if e >= clip.count:
        return {"root_dx_px_per_loop": None, "ground_dy_px_per_loop": None, "root_drift_pct_body": None}
    dx = float(clip.cx[e] - clip.cx[s])
    dy = float(clip.ground[e] - clip.ground[s])
    return {"root_dx_px_per_loop": dx, "ground_dy_px_per_loop": dy,
            "root_drift_pct_body": 100 * math.hypot(dx, dy) / a.body_height}


def gait_window_metrics(a: Analysis, s: int, L: int) -> Json:
    """Seam, wrap, stride coverage, drift and step timing of the loop window [s, s + L)."""
    D, per, clip = a.D, a.gait, a.clip
    n, e = len(D), s + L
    T, S = per["T_frames"], per["S_frames"]
    steps = a.steps
    inner = steps[s:e - 1]
    moving = moving_steps(inner, a.holds[s + 1:e])
    step = float(np.median(moving)) if len(moving) else a.step_median
    wrap = float(D[e - 1, s])
    lp = per["_local_period"][max(0, s - CONTEXT_RADIUS):e]
    T_loc = float(np.nanmedian(lp)) * (S / T) if np.isfinite(lp).any() else S
    phase_step = float(D[e - 1, e]) if e < n else step
    # Same-phase references: a step i -> i+1 against the same step one or two periods away.
    Tr = max(1, round_half_up(T))
    index = np.arange(s, e - 1)
    references = []
    for k in (-2, -1, 1, 2):
        j = index + k * Tr
        valid = (j >= 0) & (j + 1 < n)
        references.append(np.where(valid, steps[np.clip(j, 0, n - 2)], np.nan))
    glitch = None
    if len(index):
        stacked = np.stack(references)
        counted = np.isfinite(stacked).sum(axis=0)
        reference = np.sort(np.where(np.isfinite(stacked), stacked, np.inf), axis=0)
        # median of the finite references per column (NaN when a column has none)
        lower = reference[np.maximum(0, (counted - 1) // 2), np.arange(len(index))]
        upper = reference[np.maximum(0, counted // 2), np.arange(len(index))]
        median = np.where(counted > 0, (lower + upper) / 2, np.nan)
        ratios = steps[index] / np.maximum(1e-12, median)
        glitch = float(np.nanmax(ratios)) if np.isfinite(ratios).any() else None
    context = [float(D[s + k, e + k]) for k in range(-CONTEXT_RADIUS, CONTEXT_RADIUS + 1) if s + k >= 0 and e + k < n]
    k_strides = max(1, round_half_up(L / S))
    metrics = {"start": s, "endExclusive": e, "lastInclusive": e - 1, "frames": L, "seconds": L / float(clip.fps),
               "files": [clip.names[s], clip.names[e - 1]], "step_median": step,
               "max_step_over_median": float(inner.max()) / step if len(inner) else None,
               "max_step_over_same_phase": glitch,
               "wrap_ratio": wrap / max(1e-12, phase_step), "wrap_ratio_vs_median_step": wrap / step,
               "seam_jump_ratio": float(D[s, e]) / step if e < n else None,
               "context_repeat_ratio": float(np.mean(context)) / step if context else None,
               "context_pairs": len(context),
               "strides_global": L / S, "strides": k_strides, "local_period": T_loc,
               "phase_error_frames_local": L - k_strides * T_loc,
               "tempo_vs_source_pct_global": (k_strides * S / L - 1) * 100,
               "tempo_vs_source_pct_local": (k_strides * T_loc / L - 1) * 100}
    # Duplicate phases: each frame's nearest non-neighbour inside the window. In one stride that
    # is the mirrored step (about T/2 away); a window holding a phase twice pairs frames T apart.
    block = D[s:e, s:e].copy()
    gap = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    block[gap < 3] = np.inf
    rows = np.isfinite(block).any(axis=1)
    if rows.any():
        nearest = np.abs(np.argmin(block[rows], axis=1) - np.nonzero(rows)[0])
        metrics["nn_lag_median"] = float(np.median(nearest))
        metrics["duplicate_phase_fraction"] = (float(np.mean(np.abs(nearest - T_loc) <= 1.5))
                                               if T_loc - 1.5 <= L else 0.0)
    else:
        metrics["nn_lag_median"] = metrics["duplicate_phase_fraction"] = None
    metrics.update(_window_drift(a, s, e))
    one_stride = k_strides == 1 and abs(metrics["phase_error_frames_local"]) <= 1.0
    metrics["covers"] = ("one full stride (both steps)" if one_stride
                         else "two strides (each phase twice)" if k_strides == 2 and abs(L - 2 * T_loc) <= 1.5
                         else f"{L / T_loc:.2f} strides (partial or irregular)")
    # Step durations: chain the per-frame step lag from the first frame through the window.
    h = per["_step_lags"]
    finite = h[np.isfinite(h)]
    fallback = float(np.median(finite)) if len(finite) else S / 2
    chain: list[float] = []
    position = float(s)
    while position < e - 0.5 and len(chain) < 2 * k_strides + 1:
        at = round_half_up(position)
        value = float(h[at]) if at < len(h) and np.isfinite(h[at]) else fallback
        chain.append(value)
        position += value
    chain = chain[:2 * k_strides]
    metrics["step_durations_est"] = chain
    complete = len(chain) == 2 * k_strides
    metrics["steps_sum_vs_frames"] = (sum(chain) - L) if complete else None
    metrics["step_asymmetry"] = (float(np.max(np.abs(np.array(chain) - np.mean(chain))) / np.mean(chain))
                                 if complete else None)
    metrics["unusable_frames_touched"] = [t for t in a.unusable if s - CONTEXT_RADIUS <= t <= e + CONTEXT_RADIUS]
    ratio = per["_two_step_ratio"][s:e]
    metrics["two_step_ratio_min_in_window"] = float(np.nanmin(ratio)) if np.isfinite(ratio).any() else None
    metrics["holds_inside"] = [int(i) for i in np.nonzero(a.holds[s + 1:e])[0] + s + 1]
    metrics["score"] = ((metrics["context_repeat_ratio"] if metrics["context_repeat_ratio"] is not None else 9.0)
                        + 0.5 * abs(math.log(max(1e-3, metrics["wrap_ratio"])))
                        + (metrics["root_drift_pct_body"] or 0.0) / 10
                        + (metrics["step_asymmetry"] if metrics["step_asymmetry"] is not None else 0.25))
    return metrics


def classify_gait(a: Analysis, m: Json) -> Json:
    """valid-1-cycle, valid-2-cycle or rejected, with every reason and non-blocking notes."""
    s, e, L = m["start"], m["endExclusive"], m["frames"]
    S = a.gait["S_frames"]
    reasons, notes = [], []
    inside = [t for t in a.unusable if s <= t < e]
    if inside:
        reasons.append(f"includes unusable frames {_ranges(inside)} (irregular cadence or legs not alternating)")
    if e > a.usable["endExclusive"]:
        reasons.append(f"runs past the drift-free range ending at frame {a.usable['endExclusive']} "
                       f"({a.usable['reason']})")
    k = m["strides"]
    if k > 2:
        reasons.append(f"{L} frames hold {L / S:.2f} strides: ship one stride (about {round_half_up(S)} frames) "
                       f"or two (about {round_half_up(2 * S)})")
    elif abs(m["phase_error_frames_local"]) > phase_tolerance(k, S):
        if k == 1 and abs(L - S / 2) <= phase_tolerance(1, S):
            reasons.append(f"half stride: {L} frames hold one step of the {S:.2f}-frame stride, so the loop "
                           f"would repeat one leg")
        else:
            reasons.append(f"partial stride: {L} frames are {L / m['local_period']:.2f} local strides; a loop "
                           f"needs about {round_half_up(S)} frames (one stride) or {round_half_up(2 * S)} (two)")
    context = m["context_repeat_ratio"]
    if context is not None and context > SEAM_MAX_STEPS:
        reasons.append(f"seam error {context:.2f} steps: repeating at this length is worse than an ordinary "
                       f"frame step")
    wrap = m["wrap_ratio"]
    if not 1 / WRAP_MAX_FACTOR <= wrap <= WRAP_MAX_FACTOR:
        reasons.append(f"wrap step {wrap:.2f}x the source step at that phase: a {'stall' if wrap < 1 else 'snap'} "
                       f"at the seam")
    drift = m["root_drift_pct_body"]
    if drift is not None and drift > DRIFT_NOTE_PCT:
        notes.append(f"root drifts {drift:.2f}% of body height per loop: lock the root (register the clip) "
                     f"before packaging")
    if m["step_asymmetry"] is not None and m["step_asymmetry"] > 0.25:
        notes.append(f"the two steps differ in duration by {100 * m['step_asymmetry']:.0f}% (limp-like timing)")
    if m["holds_inside"]:
        notes.append(f"held duplicate frames {_ranges(m['holds_inside'])} are dropped; their time goes to the "
                     f"frame they repeat")
    label = "rejected" if reasons else ("valid-1-cycle" if k == 1 else "valid-2-cycle")
    return {"class": label, "reasons": reasons, "notes": notes}


def _nms_by_start(rows: list[Json], keep: int) -> list[Json]:
    picked: list[Json] = []
    for row in rows:
        if all(abs(row["start"] - other["start"]) >= 3 for other in picked):
            picked.append(row)
        if len(picked) == keep:
            break
    return picked


def search_gait(a: Analysis) -> Json:
    """Best valid one-stride and two-stride windows (lowest unified seam score, starts 3+ apart)."""
    n, S = len(a.D), a.gait["S_frames"]
    lo = a.lengths["strideWindowFrames"][0]
    rS, r2S = round_half_up(S), round_half_up(2 * S)
    lengths = {1: sorted({L for L in (rS - 1, rS, rS + 1) if max(3, lo) <= L}),
               2: sorted({L for L in (r2S - 1, r2S, r2S + 1) if L >= 3})}
    bad = np.zeros(n + 2 * CONTEXT_RADIUS + 1, bool)
    bad[np.asarray(a.unusable, int) + CONTEXT_RADIUS] = True
    found: dict[int, list[Json]] = {1: [], 2: []}
    for k, options in lengths.items():
        for L in options:
            for s in range(0, min(n - L - CONTEXT_RADIUS, a.usable["endExclusive"] - L + 1)):
                if bad[s:s + L + 2 * CONTEXT_RADIUS + 1].any():  # unusable within the seam context
                    continue
                metrics = gait_window_metrics(a, s, L)
                verdict = classify_gait(a, metrics)
                if verdict["class"] == f"valid-{k}-cycle":
                    found[k].append({**metrics, "classification": verdict})
    for k, rows in found.items():
        rows.sort(key=lambda row: (row["score"], row["start"], row["frames"]))
        found[k] = _nms_by_start(found[k], TOP_WINDOWS)
    return {"oneCycle": found[1], "twoCycle": found[2]}


def confidence_gait(a: Analysis, best: Json) -> Json:
    """Weakest of periodicity, two-step evidence, seam, wrap, drift, smoothness and step timing."""
    per = a.gait
    test = per["stride_two_step_test"]
    if test.get("distinct_steps"):
        two = _clamp((test["median_ratio"] - 1.0) / 0.5) * _clamp((test["fraction_mirror_farther"] - 0.5) / 0.4)
    else:
        two = 0.35 if per["verdict"] == "ambiguous" else 0.5
    smooth = best["max_step_over_same_phase"] or best["max_step_over_median"] or 1.0
    components = {
        "periodicity": _clamp((per["periodicity"] - 0.10) / 0.30),
        "two_step_evidence": two,
        "seam": _clamp(1.5 - best["context_repeat_ratio"]) if best["context_repeat_ratio"] is not None else 0.0,
        "wrap_step": _clamp(1 - abs(math.log(max(1e-3, best["wrap_ratio"]))) / 0.7),
        "root_drift": _clamp(1 - (best["root_drift_pct_body"] or 0) / 3.0),
        "smoothness": _clamp((2.5 - smooth) / 1.0),
        "step_timing": (_clamp(1 - (best["step_asymmetry"] - 0.05) / 0.20) if best["step_asymmetry"] is not None
                        else 0.5),
    }
    review = [REVIEW_FIRST]
    if components["two_step_evidence"] < 0.5:
        review.append("Left/right alternation is not shown by pixels: confirm both steps appear, or ship the "
                      "2-stride window.")
    if components["seam"] < 0.5 or components["wrap_step"] < 0.5:
        review.append("The seam is weaker than an ordinary step: check the wrap for a stall or snap.")
    if components["root_drift"] < 0.5:
        review.append("The root drifts within one loop: register the clip or choose another start.")
    if components["step_timing"] < 0.5:
        review.append("The two steps differ in duration (limp-like timing): compare another start.")
    if components["smoothness"] < 0.5:
        review.append("A frame-to-frame jump inside the window is much larger than usual: look for a glitch frame.")
    return _confidence(components, review)


def _confidence(components: Json, review: list[str]) -> Json:
    overall = min(components.values())
    label = "high" if overall >= 0.7 else "medium" if overall >= 0.4 else "low"
    return {"components": components, "overall": overall, "label": label,
            "review_priority": {"high": "spot-check", "medium": "review", "low": "manual-selection"}[label],
            "review": review}


# --------------------------------------------------------------------------- idle and hover windows

def ambient_window_metrics(a: Analysis, s: int, L: int) -> Json:
    """Closure (pose + 0.5 x velocity), amplitude and wrap of the loop window [s, s + L).

    The loop plays e-1 -> s where the source plays e-1 -> e, so a seamless loop needs
    F[s] = F[e] (pose) and F[s+1] - F[s] = F[e+1] - F[e] (velocity), in ordinary steps.
    """
    D, DV, n, e = a.D, a.velocity, len(a.D), s + L
    step = a.step_median
    pose = float(D[s, e]) / step if e < n else None
    velocity = float(DV[s, e]) / step if e < n - 1 else None
    closure = pose + 0.5 * velocity if pose is not None and velocity is not None else None
    metrics = {"start": s, "endExclusive": e, "lastInclusive": e - 1, "frames": L,
               "seconds": L / float(a.clip.fps), "files": [a.clip.names[s], a.clip.names[e - 1]],
               "closure_pose_steps": pose, "closure_velocity_steps": velocity, "closure_steps": closure,
               "amplitude_steps": float(D[s, s:e].max()) / step, "wrap_steps": float(D[e - 1, s]) / step,
               "holds_inside": [int(i) for i in np.nonzero(a.holds[s + 1:e])[0] + s + 1]}
    metrics.update(_window_drift(a, s, e))
    metrics["score"] = closure if closure is not None else float("inf")
    return metrics


def classify_ambient(a: Analysis, m: Json) -> Json:
    """valid-cycle or rejected for an idle/hover loop window."""
    reasons, notes = [], []
    if m["endExclusive"] > a.usable["endExclusive"]:
        reasons.append(f"runs past the drift-free range ending at frame {a.usable['endExclusive']} "
                       f"({a.usable['reason']})")
    if m["frames"] < a.lengths["minFrames"]:
        reasons.append(f"{m['frames']} frames is shorter than the minimum loop of {a.lengths['minFrames']} frames")
    if m["closure_steps"] is None:
        reasons.append("reaches the clip end: no successor frames to verify the closure")
    elif m["closure_steps"] > CLOSURE_MAX_STEPS:
        reasons.append(f"does not close: the wrap misses the next source pose by {m['closure_steps']:.2f} steps "
                       f"(pose + 0.5 x velocity)")
    if m["amplitude_steps"] < AMPLITUDE_MIN_STEPS:
        reasons.append(f"static: the window moves only {m['amplitude_steps']:.2f} ordinary steps")
    if m["root_drift_pct_body"] is not None and m["root_drift_pct_body"] > DRIFT_NOTE_PCT:
        notes.append(f"the body drifts {m['root_drift_pct_body']:.2f}% of its height per loop")
    if m["holds_inside"]:
        notes.append(f"held duplicate frames {_ranges(m['holds_inside'])} are dropped; their time goes to the "
                     f"frame they repeat")
    return {"class": "rejected" if reasons else "valid-cycle", "reasons": reasons, "notes": notes}


def _overlap(a: Json, b: Json) -> float:
    inter = max(0, min(a["endExclusive"], b["endExclusive"]) - max(a["start"], b["start"]))
    union = max(a["endExclusive"], b["endExclusive"]) - min(a["start"], b["start"])
    return float(inter / union)


def search_ambient(a: Analysis) -> list[Json]:
    """Closing idle/hover windows, best closure first, after non-maximum suppression (IoU > 0.5)."""
    D, DV, n = a.D, a.velocity, len(a.D)
    end = min(a.usable["endExclusive"], n)
    # amplitude[s, l] = max(D[s, s:s + l + 1]): running maximum along each row from the diagonal.
    shifted = np.zeros((n, n))
    for s in range(n):
        shifted[s, :n - s] = D[s, s:]
    running = np.maximum.accumulate(shifted, axis=1)
    rows = []
    for L in range(a.lengths["minFrames"], a.lengths["maxFrames"] + 1):
        starts = np.arange(0, end - L - 1)  # e + 1 <= end - 1: successor frames inside the usable range
        if not len(starts):
            continue
        closure = (D[starts, starts + L] + 0.5 * DV[starts, starts + L]) / a.step_median
        amplitude = running[starts, L - 1] / a.step_median
        for s in starts[(closure <= CLOSURE_MAX_STEPS) & (amplitude >= AMPLITUDE_MIN_STEPS)]:
            rows.append((float(closure[s - starts[0]]), int(s), int(L)))
    rows.sort()
    picked: list[Json] = []
    for _closure, s, L in rows:
        window = {"start": s, "endExclusive": s + L}
        if all(_overlap(window, other) <= 0.5 for other in picked):
            metrics = ambient_window_metrics(a, s, L)
            picked.append({**metrics, "classification": classify_ambient(a, metrics)})
        if len(picked) == TOP_WINDOWS:
            break
    return picked


def pingpong_span(a: Analysis) -> Json:
    """The early calm span for a forward/reverse loop: from the usable start to the most
    extreme pose (largest distance from the first frame) within --max-seconds."""
    n = len(a.D)
    s = a.usable["start"]
    end = min(a.usable["endExclusive"], n, s + a.lengths["maxFrames"])
    first_last = s + a.lengths["minFrames"] - 1
    if end <= first_last:
        raise ValueError(f"the drift-free range [{s}, {a.usable['endExclusive']}) is shorter than the minimum "
                         f"loop of {a.lengths['minFrames']} frames ({a.usable['reason']})")
    last = first_last + int(np.argmax(a.D[s, first_last:end]))
    e = last + 1
    metrics = {"start": s, "endExclusive": e, "lastInclusive": last, "frames": e - s,
               "seconds": (e - s) / float(a.clip.fps), "files": [a.clip.names[s], a.clip.names[last]],
               "amplitude_steps": float(a.D[s, last]) / a.step_median,
               "turnaround_steps": float(a.D[last - 1, last]) / a.step_median,
               "playback_frames": 2 * (e - s) - 2,
               "holds_inside": [int(i) for i in np.nonzero(a.holds[s + 1:e])[0] + s + 1]}
    metrics.update(_window_drift(a, s, e))
    return metrics


def confidence_ambient(a: Analysis, best: Json, policy: str) -> Json:
    review = [REVIEW_FIRST]
    if policy == "cycle":
        components = {"closure": _clamp((1.5 - best["closure_steps"]) / 1.0),
                      "amplitude": _clamp((best["amplitude_steps"] - 1.0) / 3.0)}
    else:
        components = {"turnaround": _clamp((1.5 - best["turnaround_steps"]) / 1.0),
                      "amplitude": _clamp((best["amplitude_steps"] - 1.0) / 3.0),
                      "no_closing_cycle": 0.5}
        review.append(f"No window closes as a cycle: pingpong plays frames {best['start']}-{best['lastInclusive']} "
                      f"forward then back. Use it only for breathing or sway, never for walks or strikes.")
    if a.usable["endExclusive"] < a.clip.count:
        review.append(f"Frames from {a.usable['endExclusive']} on drift ({a.usable['reason']}) and were not used.")
    return _confidence(components, review)


# --------------------------------------------------------------------------- recommendation

def kept_indices(a: Analysis, s: int, e: int) -> list[int]:
    """[s, e) 里去掉定格重复帧后的帧号（第一帧总是保留）。"""
    return [s] + [i for i in range(s + 1, e) if not a.holds[i]]


def classify_window(a: Analysis, s: int, e: int) -> Json:
    """任意给定窗口 [s, e) 的指标和分类（valid-1-cycle、valid-2-cycle、valid-cycle 或 rejected 及原因）。"""
    if not 0 <= s < e <= len(a.D):
        raise ValueError(f"window {s}:{e} is outside the clip of {len(a.D)} frames")
    if a.kind == "gait":
        metrics = gait_window_metrics(a, s, e - s)
        verdict = classify_gait(a, metrics)
    else:
        metrics = ambient_window_metrics(a, s, e - s)
        verdict = classify_ambient(a, metrics)
    return {**metrics, "classification": verdict}


def recommend(a: Analysis, policy: str = "auto") -> Json:
    """要交付的循环：最好的有效窗口；待机、悬浮找不到闭合窗口时退回往返区间。

    步态从不往返（镜像的步态会倒滑）。什么都不合格时抛 ValueError 并说明原因。``policy`` 是 auto / cycle / pingpong。"""
    if a.kind == "gait":
        if policy == "pingpong":
            raise ValueError("walks never ping-pong: a mirrored gait moonwalks; gait loops are full cycles")
        gait = search_gait(a)
        best = gait["oneCycle"][0] if gait["oneCycle"] else (gait["twoCycle"][0] if gait["twoCycle"] else None)
        if best is None:
            raise ValueError("no loop window: every one- and two-stride window includes unusable frames, runs past "
                             "the drift-free range or fails the seam checks; review the clip manually")
        return {"policy": "cycle", "window": best, "cycles": best["strides"], "candidates": gait,
                "confidence": confidence_gait(a, best)}
    found = search_ambient(a)
    if policy in ("auto", "cycle") and found:
        best = found[0]
        return {"policy": "cycle", "window": best, "cycles": 1, "candidates": {"closing": found},
                "confidence": confidence_ambient(a, best, "cycle")}
    if policy == "cycle":
        raise ValueError(f"no {a.kind} window closes within {CLOSURE_MAX_STEPS} steps (pose + 0.5 x velocity); "
                         f"use --policy auto for the pingpong fallback")
    best = pingpong_span(a)
    return {"policy": "pingpong", "window": best, "cycles": 1, "candidates": {"closing": found},
            "confidence": confidence_ambient(a, best, "pingpong")}


def sequence_seam(clip: Clip, indices: Sequence[int]) -> Json | None:
    """按播放顺序在全分辨率源帧上算 raster.seam_report，只在这些帧可见像素的并集里量（空画布不稀释结果）。"""
    if len(indices) < 2:
        return None
    cache: dict[int, U8] = {}
    for index in indices:
        if index not in cache:
            cache[index] = clip.rgba(index)
    mask = np.zeros(clip.size[::-1], bool)
    for pixels in cache.values():
        mask |= pixels[..., 3] > 0
    report = raster.seam_report((cache[i] for i in indices), mask=mask if mask.any() else None)
    report["mask"] = "union of visible pixels"
    return report


def build_selection(clip: Clip, out_dir: Path, indices: Sequence[int], durations: Sequence[int], *,
                    policy: str, method: str, review: str, kind: str | None = None,
                    events: Sequence[Json] = (), extra: Json | None = None,
                    window: tuple[int, int] | None = None) -> Json:
    """为 ``clip`` 的帧生成 forge-frame-selection/v2 文档（路径相对 ``out_dir``）。

    sourceHashes 和 sourceFiles 描述 [start, endExclusive) 里的每个源帧（同 v1）；sourceIndices 是按播放顺序的
    帧（重复即定格），每帧一个整数时长。``window`` 是比播放帧更宽的分析范围（最后几帧是定格重复时）。
    fps 是帧号采样时的源帧率。"""
    if not indices or len(indices) != len(durations):
        raise ValueError("a selection needs one duration per selected frame")
    if policy not in LOOP_POLICIES:
        raise ValueError(f"loop policy must be one of {', '.join(LOOP_POLICIES)}")
    start, end = window or (min(indices), max(indices) + 1)
    if not (0 <= start <= min(indices) and max(indices) < end <= clip.count):
        raise ValueError("the selection window must contain every selected frame")
    document = {"schema": SELECTION_V2, "sourceDirectory": directory_ref(clip.directory, out_dir),
                "sourceHashes": clip.hashes[start:end], "sourceFiles": clip.names[start:end],
                "start": int(start), "endExclusive": int(end), "sourceIndices": [int(i) for i in indices],
                "durations_ms": [int(d) for d in durations], "fps": fps_text(clip.fps), "loopPolicy": policy,
                "events": list(events), "status": SELECTED_STATUS, "reviewReason": review, "method": method}
    if kind:
        document["kind"] = kind
    document.update(extra or {})
    return document


def read_selection(path: Path) -> Json:
    """读 forge-frame-selection v1 或 v2 文档并统一格式。

    返回原文档 ``raw``，以及 ``indices``（播放的源帧）、``durations``（毫秒；v1 按 fps 算）、``fps``
    （Fraction 或 None）和 ``policy``。格式不对时抛 ValueError。"""
    try:
        data = core_files.read_json(path, strict=True)  # UTF-8 with or without a BOM (D28)
    except ValueError as error:
        raise ValueError(f"selection {Path(path).name} is not valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ValueError("selection must be a JSON object")
    schema = data.get("schema")
    if schema not in (SELECTION_V1, SELECTION_V2):
        raise ValueError(f"selection schema must be {SELECTION_V1} or {SELECTION_V2}, got {schema!r}")
    if not isinstance(data.get("sourceDirectory"), str) or not data["sourceDirectory"].strip():
        raise ValueError("selection sourceDirectory must be a nonempty path string")
    start, end = data.get("start"), data.get("endExclusive")
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("selection start/endExclusive must be integers with 0 <= start < endExclusive")
    hashes = data.get("sourceHashes")
    if (not isinstance(hashes, list) or len(hashes) != end - start
            or any(not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h)
                   for h in hashes)):
        raise ValueError("selection sourceHashes must hold one lowercase SHA-256 per frame in [start, endExclusive)")
    files = data.get("sourceFiles")
    if files is not None and (not isinstance(files, list) or len(files) != end - start
                              or any(not isinstance(name, str) for name in files)):
        raise ValueError("selection sourceFiles must name each frame in [start, endExclusive)")
    if schema == SELECTION_V1:
        fps = data.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)):
            raise ValueError("a v1 selection needs a numeric fps")
        rate = parse_fps(fps)
        return {"raw": data, "schema": schema, "start": start, "endExclusive": end, "hashes": hashes,
                "files": files, "indices": list(range(start, end)), "durations": source_durations(end - start, rate),
                "fps": rate, "policy": None}
    indices, durations = data.get("sourceIndices"), data.get("durations_ms")
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or not start <= i < end for i in indices)):
        raise ValueError("selection sourceIndices must be integers inside [start, endExclusive)")
    if (not isinstance(durations, list) or len(durations) != len(indices)
            or any(type(d) is not int or d < 1 for d in durations)):
        raise ValueError("selection durations_ms must hold one integer >= 1 ms per source index")
    policy = data.get("loopPolicy")
    if policy not in LOOP_POLICIES:
        raise ValueError(f"selection loopPolicy must be one of {', '.join(LOOP_POLICIES)}")
    if not isinstance(data.get("events"), list):
        raise ValueError("selection events must be a list")
    declared = parse_fps(data["fps"]) if data.get("fps") is not None else None
    return {"raw": data, "schema": schema, "start": start, "endExclusive": end, "hashes": hashes, "files": files,
            "indices": indices, "durations": durations, "fps": declared, "policy": policy}


def verify_selection(selection: Json, selection_path: Path, frames_dir: Path, clip: Clip | None = None) -> list[Path]:
    """核对选择指向的是 ``frames_dir``，并且它覆盖的每一帧都没变（已加载 ``clip`` 时用它的哈希）。返回帧路径列表。"""
    if not resolve_directory(selection["raw"]["sourceDirectory"], selection_path, frames_dir):
        raise ValueError("selection schema/source directory mismatch: it was made for another frames directory")
    paths = clip.paths if clip is not None else frame_paths(frames_dir, 1)
    start, end = selection["start"], selection["endExclusive"]
    if end > len(paths):
        raise ValueError(f"selection reaches frame {end - 1} but {frames_dir} has {len(paths)} frames")
    if selection["files"] is not None and [p.name for p in paths[start:end]] != selection["files"]:
        raise ValueError("selection sourceFiles no longer match the frame names at those positions")
    hashes = clip.hashes[start:end] if clip is not None else [core_files.sha256_file(p) for p in paths[start:end]]
    if hashes != selection["hashes"]:
        raise ValueError("selection hashes no longer match source frames")
    return paths


# --------------------------------------------------------------------------- review aids

_BACKGROUND = (238, 232, 220)
_PANEL = (24, 27, 32)


def _font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default()


def _aid_box(clip: Clip, indices: Iterable[int]) -> tuple[int, int, int, int]:
    """Union of the body boxes of ``indices`` with a 6 % margin (clamped to the canvas)."""
    boxes = clip.boxes[[i for i in indices if np.isfinite(clip.boxes[i]).all()]]
    if not len(boxes):
        return 0, 0, clip.size[0], clip.size[1]
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = boxes[:, 2].max(), boxes[:, 3].max()
    mx, my = 0.06 * (x1 - x0) + 2, 0.06 * (y1 - y0) + 2
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)),
            min(clip.size[0], math.ceil(x1 + mx)), min(clip.size[1], math.ceil(y1 + my)))


def _tile(pixels: Array, box: Sequence[int], width: int) -> Image.Image:
    """Frame crop composited on a light background and scaled to ``width`` (nearest when enlarged 2x+)."""
    crop = Image.fromarray(_crop(pixels, box))
    base = Image.new("RGBA", crop.size, (*_BACKGROUND, 255))
    base.alpha_composite(crop)
    height = max(1, round_half_up(crop.height * width / crop.width))
    method = Image.Resampling.NEAREST if width >= 2 * crop.width else Image.Resampling.LANCZOS
    return base.convert("RGB").resize((width, height), method)


def _gif_delays(durations: Sequence[int]) -> list[int]:
    """GIF delays (10 ms units) whose running sum tracks the exact ms timeline; at least 20 ms."""
    cumulative = np.concatenate([[0], np.cumsum(durations)])
    ticks = [round_half_up(value / 10) for value in cumulative]
    return [max(20, 10 * (b - a)) for a, b in itertools.pairwise(ticks)]


def aid_loop_gif(clip: Clip, indices: Sequence[int], durations: Sequence[int], label: str, out: Path,
                 passes: int = 3) -> Json:
    """按 ``indices`` 的顺序、``durations`` 的时长把帧播 ``passes`` 遍写成 GIF（第一帧顶上有橙色条标出接缝）。"""
    box = _aid_box(clip, indices)
    width = 240 if len(indices) <= 32 else 160
    tiles = {i: _tile(clip.rgba(i), box, width) for i in sorted(set(indices))}
    font, frames = _font(), []
    for repeat in range(passes):
        for position, index in enumerate(indices):
            tile = tiles[index]
            frame = Image.new("RGB", (width, tile.height + 30), _PANEL)
            frame.paste(tile, (0, 0))
            draw = ImageDraw.Draw(frame)
            if position == 0:
                draw.rectangle((0, 0, width - 1, 4), fill=(230, 90, 40))  # wrap marker
            draw.text((4, tile.height + 2), label, fill=(255, 255, 255), font=font)
            draw.text((4, tile.height + 15), f"src {index} {clip.names[index]}  {position + 1}/{len(indices)} "
                                              f"pass {repeat + 1}/{passes}", fill=(210, 210, 210), font=font)
            frames.append(frame)
    delays = _gif_delays(list(durations) * passes)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=delays, loop=0, disposal=1,
                   optimize=False)
    return {"frames": len(frames), "delays_ms_total": int(sum(delays)), "exact_ms_total": int(sum(durations)) * passes}


def _heat(a: Array, b: Array, box: Sequence[int], size: tuple[int, int]) -> Image.Image:
    def composite(pixels: Array) -> Array:
        rgba = _crop(pixels, box).astype(np.float32) / 255
        return rgba[..., :3] * rgba[..., 3:] + np.array(_BACKGROUND, np.float32) / 255 * (1 - rgba[..., 3:])
    diff = (np.abs(composite(a) - composite(b)).max(axis=-1) * 255).astype(np.uint8)
    heat = np.stack([diff, (diff * 0.3).astype(np.uint8), 255 - diff], axis=-1)
    return Image.fromarray(heat).resize(size, Image.Resampling.LANCZOS)


def aid_seam(clip: Clip, panels: Sequence[tuple[str, int]], successor: int | None, text: Sequence[str],
             title: str, out: Path) -> None:
    """Seam close-up: the wrap pair, the true successor, |first - successor| and a 2x lower-body zoom."""
    indices = [i for _, i in panels] + ([successor] if successor is not None else [])
    box = _aid_box(clip, indices)
    width = 220
    pixels = {i: clip.rgba(i) for i in indices}
    tiles = [(name, i, _tile(pixels[i], box, width)) for name, i in panels]
    if successor is not None:
        tiles.append(("source plays next", successor, _tile(pixels[successor], box, width)))
    th = tiles[0][2].height
    lower = (box[0], box[1] + round_half_up(0.55 * (box[3] - box[1])), box[2], box[3])
    zoom = [_tile(pixels[i], lower, 2 * width) for _, i in panels[:2]]
    columns = len(tiles) + (1 if successor is not None else 0)
    zoom_top = 26 + th + 22 + 18
    sheet = Image.new("RGB", (max(columns * width, 4 * width + 10),
                              zoom_top + zoom[0].height + 10 + 16 * len(text) + 8),
                      _PANEL)
    draw, font = ImageDraw.Draw(sheet), _font()
    draw.text((6, 6), title, fill=(255, 255, 255), font=font)
    for column, (name, index, tile) in enumerate(tiles):
        sheet.paste(tile, (column * width, 26))
        draw.text((column * width + 4, 26 + th + 4), f"{name}: {index} {clip.names[index]}", fill=(230, 230, 230),
                  font=font)
    if successor is not None:
        first = panels[1][1]
        sheet.paste(_heat(pixels[first], pixels[successor], box, (width, th)), (len(tiles) * width, 26))
        draw.text((len(tiles) * width + 4, 26 + th + 4), "|loop first - source next|", fill=(230, 230, 230), font=font)
    for column, (image, (name, index)) in enumerate(zip(zoom, panels[:2], strict=False)):
        sheet.paste(image, (column * (2 * width + 10), zoom_top))
        draw.text((column * (2 * width + 10) + 4, zoom_top - 16), f"lower body 2x: {name} {index}",
                  fill=(230, 230, 230), font=font)
    y = zoom_top + zoom[0].height + 10
    for line in text:
        draw.text((6, y), line, fill=(255, 255, 255), font=font)
        y += 16
    raster.save_png(sheet, out)


def _silhouette(pixels: Array, color: tuple[int, int, int]) -> Image.Image:
    out = np.zeros((*pixels.shape[:2], 4), np.uint8)
    out[..., :3] = color
    out[..., 3] = (pixels[..., 3].astype(np.float32) * 0.55).astype(np.uint8)
    return Image.fromarray(out)


def aid_onion(clip: Clip, pairs: Sequence[tuple[str, int, int]], title: str, out: Path) -> None:
    """Onion skins (red = first index, cyan = second) of each pair, side by side."""
    box = _aid_box(clip, [i for _, a, b in pairs for i in (a, b)])
    width = 240
    panels = []
    for name, first, second in pairs:
        a, b = clip.rgba(first), clip.rgba(second)
        base = Image.new("RGBA", (a.shape[1], a.shape[0]), (250, 250, 250, 255))
        base.alpha_composite(_silhouette(a, (220, 40, 40)))
        base.alpha_composite(_silhouette(b, (0, 170, 200)))
        panels.append((f"{name}: {first} red + {second} cyan", _tile(np.asarray(base), box, width)))
    th = panels[0][1].height
    sheet = Image.new("RGB", (len(panels) * (width + 10), th + 50), _PANEL)
    draw, font = ImageDraw.Draw(sheet), _font()
    draw.text((6, 6), title, fill=(255, 255, 255), font=font)
    for column, (name, tile) in enumerate(panels):
        sheet.paste(tile, (column * (width + 10), 24))
        draw.text((column * (width + 10) + 4, 24 + th + 4), name, fill=(230, 230, 230), font=font)
    raster.save_png(sheet, out)


def _chart_y(value: float, lo: float, span: float, top: int, bottom: int) -> float:
    return float(bottom - (value - lo) / span * (bottom - top))


def aid_timeline(a: Analysis, window: Json, out: Path) -> None:
    """Per-frame chart: unusable frames, holds, the drift limit, the chosen window and the
    cadence evidence (gait: local period and two-step ratio; idle/hover: distance from the
    window start and the drift deviation)."""
    n = len(a.D)
    step_px = max(4, min(10, 1200 // n))
    width, height, left = n * step_px + 80, 300, 60
    sheet = Image.new("RGB", (width, height), (250, 250, 248))
    draw, font = ImageDraw.Draw(sheet), _font()

    def x(frame: int) -> int:
        return left + frame * step_px

    draw.rectangle((x(window["start"]), 20, x(window["endExclusive"]) - 1, 240), fill=(214, 238, 214))
    for frame in a.unusable:
        draw.rectangle((x(frame), 20, x(frame + 1) - 1, 240), fill=(244, 204, 204))
    for held in np.nonzero(a.holds)[0]:
        draw.rectangle((x(int(held)), 232, x(int(held) + 1) - 1, 240), fill=(120, 120, 120))
    if a.usable["endExclusive"] < n:
        draw.line((x(a.usable["endExclusive"]), 16, x(a.usable["endExclusive"]), 244), fill=(230, 120, 0), width=2)
    if a.kind == "gait":
        series = [("local period (frames)", a.gait["_local_period"], (40, 80, 200), a.gait["S_frames"]),
                  ("two-step ratio", a.gait["_two_step_ratio"], (180, 60, 160), LOCAL_TWO_STEP_MIN)]
    else:
        series = [("distance from window start (steps)", a.D[window["start"]] / a.step_median, (40, 80, 200), None),
                  ("drift / tolerance", a.usable["_deviation"], (180, 60, 160), 1.0)]
    for row, (name, values, color, reference) in enumerate(series):
        top, bottom = 30 + row * 105, 120 + row * 105
        finite = np.asarray(values, float)
        good = finite[np.isfinite(finite)]
        if not len(good):
            continue
        lo_v = min(float(good.min()), reference if reference is not None else float(good.min()))
        hi_v = max(float(good.max()), reference if reference is not None else float(good.max()))
        span = hi_v - lo_v or 1.0
        scale = (lo_v, span, top, bottom)
        if reference is not None:
            draw.line((left, _chart_y(reference, *scale), x(n), _chart_y(reference, *scale)), fill=(150, 150, 150))
        for i in range(n - 1):  # consecutive measured frames only: gaps stay gaps
            if i + 1 < len(finite) and math.isfinite(finite[i]) and math.isfinite(finite[i + 1]):
                draw.line(((x(i) + step_px / 2, _chart_y(finite[i], *scale)),
                           (x(i + 1) + step_px / 2, _chart_y(finite[i + 1], *scale))), fill=color, width=2)
        draw.text((left + 4, top - 10), f"{name}: {lo_v:.2f}..{hi_v:.2f}", fill=color, font=font)
    for frame in range(0, n + 1, 10):
        draw.line((x(frame), 244, x(frame), 250), fill=(60, 60, 60))
        draw.text((x(frame) - 6, 252), str(frame), fill=(60, 60, 60), font=font)
    draw.text((4, 270), "green: chosen window  red: unusable  grey: held duplicates  orange: drift limit",
              fill=(40, 40, 40), font=font)
    draw.text((4, 4), f"{a.kind} timeline, {n} frames at {fps_text(a.clip.fps)} fps", fill=(40, 40, 40), font=font)
    raster.save_png(sheet, out)


def write_aids(a: Analysis, rec: Json, indices: Sequence[int], durations: Sequence[int], directory: Path) -> Json:
    """为推荐的循环写审阅辅助图：循环三遍的 GIF、接缝特写、洋葱皮和时间线。返回各文件的相对路径和 GIF 时长。"""
    directory.mkdir()
    w = rec["window"]
    s, e, n = w["start"], w["endExclusive"], a.clip.count
    label = f"{rec['policy']} {s}..{e - 1} ({e - s} f)"
    played = list(indices) + list(indices[-2:0:-1]) if rec["policy"] == "pingpong" else list(indices)
    played_durations = list(durations) + list(durations[-2:0:-1]) if rec["policy"] == "pingpong" else list(durations)
    gif = aid_loop_gif(a.clip, played, played_durations, label, directory / "loop3x.gif")
    if rec["policy"] == "pingpong":
        last = w["lastInclusive"]
        panels = [("before turn", max(s, last - 1)), ("turnaround", last)]
        successor = last + 1 if last + 1 < n else None
        pairs = [("turn", max(s, last - 1), last), ("source next", last, successor if successor is not None else last)]
        text = [f"amplitude {w['amplitude_steps']:.2f} steps, turnaround speed {w['turnaround_steps']:.2f} steps"]
    else:
        panels = [("last in loop", e - 1), ("loop plays first", s)]
        successor = e if e < n else None
        pairs = [("loop wrap", e - 1, s)] + ([("source", e - 1, e), ("first vs next", s, e)] if successor else [])
        key = "context_repeat_ratio" if a.kind == "gait" else "closure_steps"
        value = w.get(key)
        text = [f"{key} {value:.2f} steps" if value is not None else f"{key} n/a",
                f"wrap {w.get('wrap_ratio', w.get('wrap_steps')):.2f}"]
    aid_seam(a.clip, panels, successor, text, label, directory / "seam.png")
    aid_onion(a.clip, pairs, label, directory / "onion.png")
    aid_timeline(a, w, directory / "timeline.png")
    return {"loop3x": "aids/loop3x.gif", "seam": "aids/seam.png", "onion": "aids/onion.png",
            "timeline": "aids/timeline.png", "gif": gif,
            "gifTiming": "GIF delays are 10 ms units whose running sum tracks durations_ms (minimum 20 ms)"}


# --------------------------------------------------------------------------- stride and entry frame

def _band_shift(a_band: Array, b_band: Array, max_shift: int) -> tuple[float, float] | None:
    """Horizontal motion (px, positive = right) that best maps band A onto band B, and the
    mismatch relative to their mass; None when either band is empty."""
    mass = float(a_band.sum() + b_band.sum())
    if a_band.sum() < 2 or b_band.sum() < 2:
        return None
    columns = np.nonzero(a_band.any(axis=0) | b_band.any(axis=0))[0]
    x0 = max(0, int(columns[0]) - max_shift)
    x1 = min(a_band.shape[1], int(columns[-1]) + 1 + max_shift)
    a, b = a_band[:, x0:x1], b_band[:, x0:x1]
    padded = np.pad(b, ((0, 0), (max_shift, max_shift)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, a.shape[1], axis=1)  # (rows, 2M+1, W)
    # cost[j] compares A[x] with B[x + d], d = j - M: content that moved right by m matches at d = m.
    cost = np.abs(windows - a[:, None, :]).sum(axis=(0, 2))
    best = int(np.argmin(cost))
    d = float(best - max_shift)
    if 0 < best < len(cost) - 1:
        den = cost[best - 1] - 2 * cost[best] + cost[best + 1]
        if den > 1e-12:
            d += 0.5 * (cost[best - 1] - cost[best + 1]) / den
    return d, float(cost[best]) / mass


def stride_from_ground(clip: Clip, start: int, end: int, holds: Array, *, band_rows: int | None = None,
                   max_shift: int | None = None) -> Json:
    """量 [start, end) 每个源帧的步幅。

    地面带是地板（各帧地面行的第 90 百分位）上方几行，只有踩地的脚会出现在那里。每对相邻的不同帧，把后一帧的
    地面带和前一帧的对齐：踩地的脚随地面移动。每帧步幅 = |地面移动的中位数 - 根运动|，根运动是身体重心的斜率，
    所以原地跑步机式的片段和走过画面的片段量出来一样。"""
    masks: dict[int, Bools] = {}
    rows: list[int] = []
    for index in range(start, end):
        mask = clip.rgba(index)[..., 3] > raster.BODY_ALPHA_THRESHOLD
        masks[index] = mask
        if mask.any():
            rows.append(raster.ground_row(mask))
    if not rows:
        raise ValueError("no body pixels in the measured frames")
    floor = round_half_up(float(np.percentile(rows, 90)))
    body = float(np.nanmedian(clip.heights[start:end]))
    band = band_rows or max(2, round_half_up(BAND_FRACTION * body))
    shift_limit = max_shift or max(8, round_half_up(0.25 * body))
    distinct = [i for i in range(start, end) if i == start or not holds[i]]
    pairs: list[Json] = []
    for first, second in itertools.pairwise(distinct):
        a = masks[first][max(0, floor - band):floor].astype(np.float32)
        b = masks[second][max(0, floor - band):floor].astype(np.float32)
        result = _band_shift(a, b, shift_limit)
        if result is None:
            pairs.append({"from": first, "to": second, "status": "no-contact"})
            continue
        motion, mismatch = result
        gap = second - first
        pairs.append({"from": first, "to": second, "motionPxPerFrame": float(motion) / gap, "mismatch": mismatch,
                      "status": "used" if mismatch <= BAND_MATCH_MAX else "not-rigid"})
    rigid = np.array([p["motionPxPerFrame"] for p in pairs if p["status"] == "used"])
    if len(rigid):
        # A pair where the planted foot changes can still look rigid (one foot lands where the
        # other was): keep the pairs that agree with the median ground motion.
        centre = float(np.median(rigid))
        for pair in pairs:
            if pair["status"] == "used" and abs(pair["motionPxPerFrame"] - centre) > max(0.5, 0.25 * abs(centre)):
                pair["status"] = "outlier"
    used = np.array([p["motionPxPerFrame"] for p in pairs if p["status"] == "used"])
    if len(used) < 2:
        raise ValueError(f"only {len(used)} frame pairs show a planted foot in the ground band "
                         f"(rows {floor - band}-{floor - 1}); measure-stride needs a gait with ground contact")
    finite = np.isfinite(clip.cx[start:end])
    root = (float(np.polyfit(np.arange(start, end)[finite], clip.cx[start:end][finite], 1)[0])
            if finite.sum() >= 2 else 0.0)
    ground_motion = float(np.median(used))
    stride = abs(ground_motion - root)
    floor_px = max(MIN_STRIDE[0], MIN_STRIDE[1] * body)
    if stride < floor_px:
        raise ValueError(f"the planted foot moves {stride:.3f} px per frame against the body (minimum "
                         f"{floor_px:.2f}): no stride to measure (an in-place idle, or the ground band misses "
                         f"the feet; try --band-rows)")
    return {"stridePxPerFrame": stride, "groundMotionPxPerFrame": ground_motion, "rootMotionPxPerFrame": root,
            "direction": ("ground moves left (the subject faces right)" if ground_motion - root < 0
                          else "ground moves right (the subject faces left)"),
            "pairsUsed": len(used), "pairsTotal": len(pairs),
            "spreadPx": float(np.percentile(used, 75) - np.percentile(used, 25)),
            "band": {"rows": [floor - band, floor], "floorRow": floor, "heightPx": band},
            "method": ("planted-foot band matching: per pair of distinct frames, the horizontal shift that best maps "
                       "the alpha band above the floor onto the next frame (sub-pixel parabola), median over rigid "
                       "pairs that agree with the median, minus the centroid slope"),
            "pairs": pairs}


def entry_frame(clip: Clip, indices: Sequence[int], rest: Array, band_rows: int) -> Json:
    """循环里最像站立姿势的帧：先对齐站姿锚点，再比剪影的异或。

    ``rest`` 是站立姿势的掩码，``indices`` 是播放的帧（可重复，平分时取前面的）。每帧的站姿锚点
    （raster.anchor_from_mask 的 'stance'）按整像素移到站立锚点上，按站立面积里异或的像素数排序（0 表示剪影相同）。"""
    rest_anchor = raster.anchor_from_mask(rest, "stance", band_rows)
    rest_area = float(rest.sum())
    h, w = rest.shape
    measured: dict[int, Json] = {}
    for index in dict.fromkeys(indices):
        mask = clip.rgba(index)[..., 3] > raster.BODY_ALPHA_THRESHOLD
        if not mask.any():
            measured[index] = {"xorRatio": None}
            continue
        anchor = raster.anchor_from_mask(mask, "stance", band_rows)
        dx, dy = round_half_up(rest_anchor[0] - anchor[0]), round_half_up(rest_anchor[1] - anchor[1])
        moved = np.zeros_like(rest)
        ys, xs = np.nonzero(mask)
        ys, xs = ys + dy, xs + dx
        keep = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        moved[ys[keep], xs[keep]] = True
        lost = int((~keep).sum())
        measured[index] = {"shift": [dx, dy], "xorRatio": (float((moved ^ rest).sum()) + lost) / rest_area}
    scores = [{"outputFrame": position, "sourceIndex": int(index), **measured[index]}
              for position, index in enumerate(indices)]
    ranked = [score for score in scores if score["xorRatio"] is not None]
    if not ranked:
        raise ValueError("no loop frame has body pixels to compare with the rest pose")
    best = min(ranked, key=lambda score: (score["xorRatio"], score["outputFrame"]))
    return {"outputFrame": best["outputFrame"], "sourceIndex": best["sourceIndex"], "xorRatio": best["xorRatio"],
            "method": "stance-aligned silhouette XOR against the rest pose (alpha > 32), whole-pixel alignment",
            "perFrame": scores}


# --------------------------------------------------------------------------- reports

def qa_envelope(status: str, method: str, checks: list[Json], inputs: list[Json], outputs: list[Json], *,
                tool: Json | None = None) -> Json:
    """common.schema 的 qaEnvelope（不带 createdAt，所以重跑的结果逐字节相同）。"""
    return {"status": status, "method": method, "notProven": list(NOT_PROVEN), "checks": checks,
            "inputs": inputs, "outputs": outputs,
            "tool": tool or {"name": "gait_loop", "version": GAIT_LOOP_VERSION}}


def frame_refs(clip: Clip, base: Path, indices: Iterable[int]) -> list[Json]:
    return [file_ref(clip.paths[i], base, clip.hashes[i]) for i in sorted(set(indices))]


def _strip_private(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_private(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_strip_private(v) for v in value]
    return value


# --------------------------------------------------------------------------- library entry points

POLICY_CHOICES = ("auto", "cycle", "pingpong")


def select(frames_dir: Path, output_dir: Path, *, fps: Any, kind: str = "gait", state: str = "run",
           policy: str = "auto", dedupe_cap: float = DEDUPE_CAP, drift_tolerance: float | None = None,
           min_seconds: float = 0.5, max_seconds: float = 4.0, evaluate: Sequence[tuple[int, int]] = (),
           aids: bool = True) -> Json:
    """挑循环：分析 ``frames_dir`` 的帧，把推荐的循环写进新目录 ``output_dir``。

    写出 selection.json（v2 帧选择）、loop-report.json，``aids`` 为真时还有 aids/ 下的循环三遍 GIF、
    接缝特写、洋葱皮和时间线。``fps`` 是源视频帧率（数字或 ``N/D``）；``kind`` 是 gait / idle / hover，
    ``state``（步态）是 run / walk；``policy``（待机、悬浮）是 auto / cycle / pingpong，步态只能循环。
    ``evaluate`` 是另外要分类的 [start, endExclusive) 窗口，结果在报告的 evaluated 里。
    ``drift_tolerance`` 不给时，待机、悬浮用 DRIFT_TOLERANCE，步态用 GAIT_DRIFT_TOLERANCE。

    返回摘要（output、selection、metadata、status、policy、start、endExclusive、frames、confidence）。
    找不到循环、输出目录已存在、帧在运行中被改动时抛 ValueError（或 FileExistsError），什么都不写。
    """
    if policy not in POLICY_CHOICES:
        raise ValueError(f"policy must be one of {', '.join(POLICY_CHOICES)}")
    out = Path(output_dir)
    analysis = analyse(frames_dir, fps, kind, state, dedupe_cap=dedupe_cap, drift_tolerance=drift_tolerance,
                       min_seconds=min_seconds, max_seconds=max_seconds)
    clip = analysis.clip
    rec = recommend(analysis, policy)
    w = rec["window"]
    indices = kept_indices(analysis, w["start"], w["endExclusive"])
    durations = kept_durations(w["start"], w["endExclusive"], indices, clip.fps)
    evaluated = [classify_window(analysis, int(s), int(e)) for s, e in evaluate]
    played = indices + indices[-2:0:-1] if rec["policy"] == "pingpong" else indices
    seam = sequence_seam(clip, played)
    confidence = rec["confidence"]
    if analysis.kind == "gait":
        per = analysis.gait
        method = (f"gait_loop select ({state}): harmonic least-squares period {per['T_frames']:.2f} frames, "
                  f"{per['verdict']} half-period guard, unified seam score")
    else:
        method = (f"gait_loop select ({analysis.kind}): pose + 0.5 x velocity closure with non-maximum suppression"
                  + (", pingpong fallback over the early calm span" if rec["policy"] == "pingpong" else ""))
    with core_files.staged_output(out) as stage:
        selection = build_selection(
            clip, stage, indices, durations, policy=rec["policy"], method=method,
            review=" ".join(confidence["review"]), kind=analysis.kind, window=(w["start"], w["endExclusive"]),
            extra={"cycles": rec["cycles"], "confidence": {"label": confidence["label"],
                                                           "overall": confidence["overall"]},
                   "seam": seam})
        written = write_aids(analysis, rec, indices, durations, stage / "aids") if aids else None
        write_selection_files(stage, {"selection.json": selection})
        checks = [{"id": "loop-found", "status": "pass", "value": [w["start"], w["endExclusive"]]},
                  {"id": "confidence", "status": "pass" if confidence["overall"] >= 0.4 else "warn",
                   "value": confidence["overall"], "threshold": 0.4},
                  {"id": "drift-free-range", "status": "pass", "value": analysis.usable["endExclusive"]},
                  {"id": "visual-review", "status": "needs-visual-review", "value": None}]
        if seam is not None:
            checks.insert(1, {"id": "seam_over_p95", "status": "pass" if seam["seam_over_p95"] <= 1.0 else "warn",
                              "value": seam["seam_over_p95"], "threshold": 1.0})
        if analysis.kind == "gait":
            checks.insert(1, {"id": "half-period-guard", "status": "pass", "value": analysis.gait["verdict"]})
        outputs = [file_ref(stage / "selection.json", stage)]
        if written:
            outputs += [file_ref(stage / written[key], stage) for key in ("loop3x", "seam", "onion", "timeline")]
        report = {
            "schema": "video2dsprite.loop_report.v1",
            "tool": {"name": "gait_loop", "version": GAIT_LOOP_VERSION},
            "frames": {"directory": directory_ref(clip.directory, stage), "count": clip.count,
                       "first": clip.names[0], "last": clip.names[-1], "fps": fps_text(clip.fps),
                       "canvas": list(clip.size)},
            "indexing": "0-based positions in the sorted *.png list; intervals are [start, endExclusive)",
            "kind": analysis.kind, "state": analysis.state,
            "analysis": {**{key: value for key, value in analysis.features.items() if key != "steps255"},
                         "lengths": analysis.lengths, "stepMedian": analysis.step_median,
                         "bodyHeightMedianPx": analysis.body_height},
            "usableRange": _strip_private(analysis.usable),
            "holds": [int(i) for i in np.nonzero(analysis.holds)[0]],
            "unusableFrames": analysis.unusable,
            "period": _strip_private(analysis.period) if analysis.period else None,
            "recommendation": {"policy": rec["policy"], "cycles": rec["cycles"], "window": rec["window"],
                               "sourceIndices": indices, "durations_ms": durations, "confidence": confidence,
                               "seam": seam},
            "candidates": rec["candidates"],
            "evaluated": evaluated,
            "aids": written,
            "qa": qa_envelope("needs-visual-review", method, checks,
                              frame_refs(clip, stage, range(clip.count)), outputs),
        }
        write_selection_files(stage, {"loop-report.json": report})
    return {"output": str(out), "selection": str(out / "selection.json"), "metadata": str(out / "loop-report.json"),
            "status": SELECTED_STATUS, "policy": rec["policy"], "start": w["start"],
            "endExclusive": w["endExclusive"], "frames": len(indices), "confidence": confidence["label"]}


def measure_stride(frames_dir: Path, output_dir: Path, *, fps: Any, selection: Path | None = None,
                   frame_range: tuple[int, int] | None = None, rest_frame: int | None = None,
                   rest: Path | None = None, band_rows: int | None = None, px_per_unit: float | None = None,
                   dedupe_cap: float = DEDUPE_CAP) -> Json:
    """量步幅：每帧步幅（像素）和最像站立姿势的入场帧，写进新目录 ``output_dir`` 的 stride.json。

    量哪段：``selection``（v1/v2 帧选择，会核对帧的哈希；这时还会写一份加上 stridePxPerFrame、
    entryFrame、cadenceMs 的 selection.json）或 ``frame_range``（[start, endExclusive)），都不给时量全部帧，
    两个只能给一个。站立姿势：``rest_frame``（帧号，默认 0）或 ``rest``（同画布的 PNG），只能给一个。
    ``px_per_unit``（源像素 / 世界单位）给了时多算 strideWorldUnits 和 speedRef。

    返回摘要（output、metadata、stridePxPerFrame、entryFrame，有选择时还有 selection）。
    """
    if selection is not None and frame_range is not None:
        raise ValueError("measure stride over a selection or a frame range, not both")
    if rest is not None and rest_frame is not None:
        raise ValueError("give the rest pose as a frame index or a PNG, not both")
    out = Path(output_dir)
    rate = parse_fps(fps)
    if band_rows is not None and band_rows < 1:
        raise ValueError("band_rows must be at least 1")
    if px_per_unit is not None and not (math.isfinite(px_per_unit) and px_per_unit > 0):
        raise ValueError("px_per_unit must be a positive number")
    clip = load_clip(Path(frames_dir), rate, 2, allow_blank=True, keep_reduced=True)
    chosen: Json | None = None
    if selection is not None:
        chosen = read_selection(selection)
        verify_selection(chosen, selection, frames_dir, clip)
        start, end = chosen["start"], chosen["endExclusive"]
        loop = list(chosen["indices"])
        cycles = chosen["raw"].get("cycles", 1)
        if type(cycles) is not int or cycles < 1:
            raise ValueError("selection cycles must be a whole number >= 1")
    else:
        start, end = frame_range if frame_range is not None else (0, clip.count)
        if not 0 <= start < end:
            raise ValueError(f"frame range needs 0 <= start < endExclusive, got {start}:{end}")
        if end > clip.count:
            raise ValueError(f"the frame range ends after the last frame ({clip.count} frames)")
        loop = list(range(start, end))
        cycles = 1
    if end - start < 3:
        raise ValueError("measure-stride needs at least 3 frames")
    feats = extract_features(clip, "gait", register=False)
    clip.reduced = None
    holds = detect_holds(feats["steps255"], dedupe_cap)
    stride = stride_from_ground(clip, start, end, holds, band_rows=band_rows)
    rest_ref: Json
    if rest is not None:
        rest_image, rest_info = raster.load_rgba(rest)
        if rest_image.size != clip.size:
            raise ValueError(f"the rest pose is {rest_image.size[0]}x{rest_image.size[1]}; the frames are "
                             f"{clip.size[0]}x{clip.size[1]} (use the same registered canvas)")
        rest_mask: Bools = np.asarray(rest_image.getchannel("A")) > raster.BODY_ALPHA_THRESHOLD
        rest_ref = {"file": Path(rest).name, "sha256": rest_info["sha256"]}
    else:
        frame = 0 if rest_frame is None else rest_frame
        if not 0 <= frame < clip.count:
            raise ValueError(f"rest_frame must be in [0, {clip.count})")
        rest_mask = clip.rgba(frame)[..., 3] > raster.BODY_ALPHA_THRESHOLD
        rest_ref = {"frame": frame, "file": clip.names[frame]}
    if not rest_mask.any():
        raise ValueError("the rest pose has no body pixels")
    entry = entry_frame(clip, loop, rest_mask, stride["band"]["heightPx"])
    entry["rest"] = rest_ref
    cycle_frames = (end - start) / cycles
    cycle: Json = {"frames": cycle_frames, "cycles": cycles, "lengthPx": stride["stridePxPerFrame"] * cycle_frames,
                   "cadenceMs": float(sum(chosen["durations"])) / cycles if chosen else
                   float(Fraction(1000) * Fraction(cycle_frames) / rate)}
    if px_per_unit:
        cycle["strideWorldUnits"] = cycle["lengthPx"] / px_per_unit
        cycle["speedRef"] = cycle["strideWorldUnits"] * 1000 / cycle["cadenceMs"]
    with core_files.staged_output(out) as stage:
        outputs = []
        if chosen is not None:
            raw = dict(chosen["raw"])
            if raw["schema"] == SELECTION_V1:
                raw = build_selection(clip, stage, chosen["indices"], chosen["durations"], policy="cycle",
                                      method="gait_loop measure-stride (v1 selection converted to v2)",
                                      review=REVIEW_FIRST, kind="gait")
            else:
                raw["sourceDirectory"] = directory_ref(clip.directory, stage)
            raw.update({"stridePxPerFrame": stride["stridePxPerFrame"], "entryFrame": entry["outputFrame"],
                        "cadenceMs": cycle["cadenceMs"]})
            if "strideWorldUnits" in cycle:
                raw.update({"strideWorldUnits": cycle["strideWorldUnits"], "speedRef": cycle["speedRef"]})
            write_selection_files(stage, {"selection.json": raw})
            outputs.append(file_ref(stage / "selection.json", stage))
        spread_ok = stride["spreadPx"] <= 0.25 * max(1.0, stride["stridePxPerFrame"])
        checks = [{"id": "stride-pairs", "status": "pass", "value": stride["pairsUsed"], "threshold": 2},
                  {"id": "stride-spread-px", "status": "pass" if spread_ok else "warn", "value": stride["spreadPx"]},
                  {"id": "entry-frame", "status": "needs-visual-review", "value": entry["outputFrame"]}]
        report = {"schema": "video2dsprite.stride_report.v1",
                  "tool": {"name": "gait_loop", "version": GAIT_LOOP_VERSION},
                  "frames": {"directory": directory_ref(clip.directory, stage), "range": [start, end],
                             "fps": fps_text(rate), "holds": [i for i in range(start + 1, end) if holds[i]]},
                  "stride": stride, "cycle": cycle, "entryFrame": entry,
                  "qa": qa_envelope("needs-visual-review", stride["method"], checks,
                                    frame_refs(clip, stage, range(start, end)), outputs)}
        write_selection_files(stage, {"stride.json": report})
    summary: Json = {"output": str(out), "metadata": str(out / "stride.json"),
                     "stridePxPerFrame": round(stride["stridePxPerFrame"], 3), "entryFrame": entry["outputFrame"]}
    if chosen is not None:
        summary["selection"] = str(out / "selection.json")
    return summary


def loop_preview_gif(frames_dir: Path, selection: Path, out: Path, *, passes: int = 3) -> Json:
    """按一份帧选择（v1/v2，挑循环或调节奏的结果）写预览动图 ``out``：播 ``passes`` 遍，往返（pingpong）
    的选择按往返顺序播。每帧的时长取选择里的 durations_ms（GIF 以 10 毫秒为单位，最短 20 毫秒）。
    会先核对帧的哈希。返回 {"frames", "delays_ms_total", "exact_ms_total"}。"""
    if passes < 1:
        raise ValueError("passes must be at least 1")
    chosen = read_selection(selection)
    clip = load_clip(Path(frames_dir), chosen["fps"] or Fraction(1), 1, allow_blank=True)
    verify_selection(chosen, selection, frames_dir, clip)
    indices, durations = list(chosen["indices"]), list(chosen["durations"])
    policy = chosen["policy"] or "cycle"
    if policy == "pingpong":
        indices, durations = indices + indices[-2:0:-1], durations + durations[-2:0:-1]
    label = f"{policy} {chosen['start']}..{chosen['endExclusive'] - 1} ({len(indices)} f)"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    return aid_loop_gif(clip, indices, durations, label, Path(out), passes)
