"""动画打包和传输校验：把抠好、对好位的 RGBA 帧打成游戏能用的固定画布动画包（animation.json 3.0）。

四个入口，后面会由 ``galley anim ...`` 命令和动画流程层调用：

* ``package``：写一个新的包目录。总有 PNG 封面和图集（兜底），可选 VP9 透明 WebM、打包透明度的 MP4
  （左 RGB、右透明度，两半各补成偶数像素）和手机分档，再加 animation.json 3.0、animation-qa.json 和
  provenance.json。帧来自干净的 RGBA 文件夹，可以按挑帧结果（forge-frame-selection v1/v2）剪切和定时、
  按对位任务摆放、按审阅结论放行。背景色残留门槛：有不透明背景色像素、或外圈超过 1% 是背景色溢色时拒绝
  打包，除非 ``allow_key_residue`` 记下放行。``key="auto"`` 时背景色依次取
  ``<clean_dir>/matte-report.json``、对位记录的 keyColor、pipeline-meta，都没有就是品红（keySource 记来源）。
  不均匀的整 tick 时长（retime --ticks、停顿帧）给视频时展开成重复帧。
* ``verify``：把每个编码文件完整解码，和无损图集逐帧比，全部通过才在包里写 verify-qa.json。
* ``review``：在已有的包里记一条审阅结论，不重新编码：animation.json 的 reviewStatus、QA、
  animation-qa.json 和 provenance.json 一起改，verify-qa.json 重新绑定，媒体文件必须没变。
* ``doctor``：ffmpeg 实际能做什么。

``package`` 和 ``verify`` 接受 ``progress``（core.files.Progress 或同样签名的函数），每个阶段报一次。

几何一律用原画单位：sourceSize、sourceAnchor、sourceRect 不随媒体尺寸、分档或帧率变。时间是整毫秒
（durationsMs），视频按不超过 60 fps 的精确有理帧率播放。不生成、不联网、不改游戏工程。

上游：video2dsprite/scripts/engine_export.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import bisect
import itertools
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image

from galley.anim import matte, video
from galley.core import files as core_files
from galley.image import raster

Frame = npt.NDArray[np.uint8]
RateInput = int | float | str | Fraction
KeyInput = str | Sequence[float] | None

ENGINE_EXPORT_VERSION = "3.0.0"  # the animation.json 3.0 writer; QA envelopes record the package version (D29)
TOOL_VERSION = raster.UPSTREAM_VERSION
SCHEMA_VERSION = "3.0"
TOOL_NAME = "engine_export.py"
FORMATS = ("png", "webm", "packed")
MAX_FPS = Fraction(video.MAX_FPS)
MAX_INPUT_FPS = Fraction(1000)
DECODED_PIXEL_BUDGET = 128_000_000
MANIFEST_FILE, QA_FILE, PROVENANCE_FILE, VERIFY_FILE = (
    "animation.json", "animation-qa.json", "provenance.json", "verify-qa.json")
SELECTION_V1, SELECTION_V2 = "forge-frame-selection/v1", "forge-frame-selection/v2"
MATTE_REPORT_FILE, MATTE_REPORT_SCHEMA = "matte-report.json", "video2dsprite.matte_report.v1"
REGISTRATION_JOB = "video2dsprite.registration_job.v1"
REVIEW_VERDICT = "video2dsprite.review_verdict.v1"
PROVENANCE_SCHEMA = "video2dsprite.provenance.v1"
VERIFY_SCHEMA = "video2dsprite.verify.v1"
LOOP_POLICIES = ("cycle", "pingpong", "oneshot")
REGISTRATION_MODES = ("construction", "fixed-envelope", "preserved")
REVIEW_STATUSES = ("accepted", "accept_with_mask", "fail_regenerate")
ART_SOURCES = ("host_image", "api", "code", "existing", "video", "mixed")
EVENT_NAMES = frozenset({"in", "tell", "hit", "active_end", "cancel", "chain", "impact", "hold", "end",
                         "sfx", "step_l", "step_r"})
KEY_NAMES = {"magenta": (255, 0, 255), "green": (0, 255, 0), "blue": (0, 0, 255)}
# Mobile packed-alpha tiers: long edge in px and fps ceiling (Dusk 1.8.3 mobile budgets).
DEFAULT_TIERS: dict[str, tuple[int, Fraction]] = {
    "actor": (320, Fraction(24)), "prop": (384, Fraction(12)), "fx": (512, Fraction(30))}
# Key-residue gate (report v2 P0-3): any opaque key pixel, or key spill on more than 1% of the
# outer visible ring (cfed170 shipped about 70%), refuses the package.
RESIDUE_LIMITS = {"opaqueKeyPx": 0, "outerRingSpillFraction": 0.01}
# The gate measures a copy with alpha <= 16 cleared (D18): lanczos registration (raster.resample_rgba)
# leaves invisible alpha 1-4 halo pixels with invented key-leaning colours that are not residue. A real
# key fringe is visible (alpha 255 on the cfed170 frames) and still fails.
RESIDUE_ALPHA_FLOOR = raster.ALPHA_GEOMETRY_THRESHOLD
# Video transports play one constant rate: uneven whole-tick durations are expanded into repeated frames at
# the first of these rates whose tick grid holds every frame edge within this many ms (D21).
TICK_EDGE_TOLERANCE_MS = 1
DEFAULT_TICK_HZ = 60
# A loop's wrap may exceed the 95th-percentile adjacent step by 10% before it counts as a pop.
SEAM_TOLERANCE = 1.10
# verify gates: Dusk iOS packed-alpha transport (validate-packed-alpha.py) and hd2d seam findings.
VERIFY_LIMITS = {
    "alphaMAE": 3.5,             # worst-frame mean |alpha error| in 0-255 units
    "transparentMedian": 1.0,    # decoded alpha median where the reference alpha is 0
    "opaqueMedian": 253.0,       # decoded alpha median where the reference alpha is 255
    "rgbMAE": 12.0,              # worst-frame straight RGB error where the reference alpha > 16
    "durationToleranceMs": 2.0,  # container duration against the manifest timeline
    "seamTolerance": SEAM_TOLERANCE,
    "sourceAlphaMotion": 0.1,    # reference alpha that moves this much per frame pair ...
    "decodedAlphaMotion": 0.05,  # ... must still move this much after decoding
}
QA_SEVERITY = {"skipped": -1, "pass": 0, "needs-visual-review": 1, "warn": 2, "fail": 3}
_NAME = re.compile(r"[A-Za-z0-9_-]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_HEX = re.compile(r"#?([0-9a-fA-F]{6})")

PACKAGE_NOT_PROVEN = (
    "Visual identity, contact and gait quality: a low seam ratio or stable bounds do not prove a "
    "seamless cycle or a planted foot.",
    "Playback of the encoded files: run engine_export.py verify to decode them and compare them with "
    "the atlas, then validate_animation.py.",
    "Browser, Safari, WebGL or iPhone playback, decoder throughput and memory on target devices.",
    "Key-residue thresholds were set on one clip (report v2); unusual keys or costumes need a look.",
)
VERIFY_NOT_PROVEN = (
    "Playback in a browser, Safari, a WebGL compositor or on an iPhone: only offline ffmpeg decoding "
    "was checked.",
    "Perceptual quality, identity and motion correctness of the art itself.",
    "Decoder throughput, memory and power on target devices.",
    "Thresholds come from one shipped game's iOS transport (Dusk) and synthetic clips.",
)
RUNTIME_NOTES = (
    "Game logic owns hit timings, damage and root motion.",
    "Packed MP4 has no native alpha; reconstruct RGB and alpha before displaying.",
    "Keep sourceSize/sourceAnchor for world geometry when selecting smaller media.",
    "Use the PNG poster until a decoded first frame exists; preload only current scene actions.",
    "Packed halves are padded to even sizes: crop RGB at (0, 0, width, height) and alpha (red) at "
    "(halfWidth, 0, width, height).",
    "durationsMs is the timeline; fps/fpsRational is the constant rate of the video transports.",
)


class PackageError(RuntimeError):
    """有意的打包失败：缺编码器、输入被拒。"""


class QualityGateError(PackageError):
    """严格的质检门槛拒绝了输入，什么也没发布。"""


class ProgressFn(Protocol):
    """进度回调：core.files.Progress 或同样签名的函数。"""

    def __call__(self, stage: str, done: int | None = None, total: int | None = None,
                 message: str | None = None) -> None: ...


def _no_progress(stage: str, done: int | None = None, total: int | None = None,
                 message: str | None = None) -> None:
    """没给进度回调时用它（core.files.Progress 的签名）。"""


# --------------------------------------------------------------------------- small helpers

def doctor() -> dict[str, Any]:
    """ffmpeg 实际能做的事（video.ffmpeg_info），按上游 doctor 的结构给出。

    ``webm`` 表示一帧半透明的 VP9 编码后经 libvpx-vp9 解码透明度还在；``packed`` 表示 libx264 真的能编。
    ffmpeg 或 ffprobe 缺一个时两者都是 False。``png`` 永远可用。
    """
    info = video.ffmpeg_info()
    usable = bool(info["ffmpeg"] and info["ffprobe"])
    errors = dict(info["errors"])
    if not usable:
        errors.setdefault("ffmpeg", "ffmpeg 5.1+ and ffprobe are needed for webm and packed transports")
    functional = info["functional"]
    return {"ffmpeg": info["ffmpeg"], "ffprobe": info["ffprobe"], "version": info["version"],
            "webm": usable and bool(functional["vp9_alpha"]), "packed": usable and bool(functional["libx264"]),
            "png": True, "errors": errors, "engineExport": ENGINE_EXPORT_VERSION}


def _pair(value: str | Sequence[float], label: str, *, integer: bool) -> tuple[float, float]:
    """两个有限数：``"W,H"`` / ``"X,Y"`` 文字，或两个数的序列。"""
    if isinstance(value, str):
        try:
            values = tuple((int if integer else float)(v) for v in value.split(","))
        except ValueError:
            raise ValueError(f"{label}: expected two comma-separated {'integers' if integer else 'numbers'}, "
                             f"got {core_files.ascii_text(value)!r}") from None
    else:
        values = tuple(value)
    if len(values) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError(f"{label}: expected two finite comma-separated coordinates")
    if integer and not all(float(v).is_integer() for v in values):
        raise ValueError(f"{label}: expected two whole numbers")
    return values[0], values[1]


def int_pair(value: str | Sequence[float], label: str = "size") -> tuple[int, int]:
    """两个整数，如 ``"64,64"`` 或 ``(64, 64)``。"""
    a, b = _pair(value, label, integer=True)
    return int(a), int(b)


def float_pair(value: str | Sequence[float], label: str = "point") -> tuple[float, float]:
    """两个有限数，如 ``"32,56"`` 或 ``(32, 56)``。"""
    a, b = _pair(value, label, integer=False)
    return float(a), float(b)


def bbox(im: Image.Image) -> tuple[int, int, int, int] | None:
    """身体外框：透明度高于 raster.BODY_ALPHA_THRESHOLD 的像素。"""
    return raster.subject_bbox(im, raster.BODY_ALPHA_THRESHOLD)


def digest(path: Path) -> dict[str, Any]:
    """打包文件的 2.0 媒体记录：文件名、字节数、sha256。"""
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": core_files.sha256_file(path)}


round_half_up = core_files.round_half_up  # floor(value + 1/2), exact for Fractions (D30)


def rational(rate: Fraction) -> str:
    """精确的 ``"分子/分母"`` 帧率文字（ffmpeg 写法，fpsRational 用它）。"""
    return f"{rate.numerator}/{rate.denominator}"


def tier_text(spec: TierSpec) -> str:
    """分档写成 ``name:EDGE@FPS``（parse_tiers 认的写法）。"""
    fps = str(spec.fps.numerator) if spec.fps.denominator == 1 else rational(spec.fps)
    return f"{spec.name}:{spec.edge}@{fps}"


def parse_rate(value: Any, name: str = "fps", maximum: Fraction = MAX_INPUT_FPS) -> Fraction:
    """正的帧率：数字或精确的 ``"num/den"`` 文字。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise ValueError(f"{name} must be a number or a 'num/den' string")
    try:
        rate = value if isinstance(value, Fraction) else Fraction(str(value).strip())
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{name} must be positive and finite, like 24 or 30000/1001") from None
    if not 0 < rate <= maximum:
        raise ValueError(f"{name} must be positive, finite and at most {maximum}")
    return rate


def _finite(value: Any, name: str, *, positive: bool = False) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _whole(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be a whole number >= {minimum}")
    return value


def _read_object(path: Path, label: str) -> dict[str, Any]:
    """按 UTF-8（有没有 BOM 都行）读一个 JSON 对象（core_files.read_json, D28; strict JSON）。"""
    try:
        data = core_files.read_json(path, strict=True)
    except FileNotFoundError:
        raise ValueError(f"{label} not found: {path.name}") from None
    except ValueError as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object")
    return data


def _input_ref(path: Path, role: str) -> dict[str, Any]:
    """包外输入的 fileRef：只记文件名（从不记绝对路径）。"""
    return {"path": path.name, "sha256": core_files.sha256_file(path), "bytes": path.stat().st_size, "role": role}


def relative_dir(target: Path, base: Path) -> str | None:
    """从 ``base`` 到 ``target`` 的 POSIX 相对路径；只能写成绝对路径时（另一个盘）返回 None。"""
    try:
        text = Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()
    except ValueError:
        return None
    return None if text.startswith("/") or re.match(r"[A-Za-z]:", text) else text


def frames_digest(hashes: Sequence[str]) -> str:
    """按播放顺序、每行一个帧 sha256 再算 sha256（审阅结论绑定的就是它）。"""
    return core_files.sha256_bytes("".join(f"{h}\n" for h in hashes).encode("ascii"))


def list_frames(clean_dir: Path) -> list[Path]:
    """按文件名排序的帧：有 ``clean_*.png`` 就只取它们（video2dsprite clean 的输出），否则取全部 ``*.png``。"""
    return sorted(clean_dir.glob("clean_*.png")) or sorted(clean_dir.glob("*.png"))


# --------------------------------------------------------------------------- options

class TierSpec(NamedTuple):
    """手机打包透明度分档：名字、最长边（像素）、帧率上限。"""
    name: str
    edge: int
    fps: Fraction


def parse_tiers(text: str | None) -> tuple[TierSpec, ...]:
    """``actor,prop:384@12,custom:256@20``：每项是默认档名或 ``name:EDGE@FPS``。"""
    if not text:
        return ()
    tiers: list[TierSpec] = []
    for part in (p.strip() for p in str(text).split(",")):
        if not part:
            continue
        name, _, spec = part.partition(":")
        if not _NAME.fullmatch(name):
            raise ValueError(f"tier name must use letters, digits, - or _: {core_files.ascii_text(part)!r}")
        if not spec:
            if name not in DEFAULT_TIERS:
                raise ValueError(f"unknown tier {name!r}; use {', '.join(DEFAULT_TIERS)} or name:EDGE@FPS")
            edge, fps = DEFAULT_TIERS[name]
        else:
            edge_text, at, fps_text = spec.partition("@")
            if not at or not edge_text.isdigit():
                raise ValueError(f"tier {name!r} must look like {name}:320@24 (long edge @ fps)")
            edge, fps = int(edge_text), parse_rate(fps_text, f"tier {name} fps", MAX_FPS)
        if not 2 <= edge <= 4096:
            raise ValueError(f"tier {name!r} long edge must be 2..4096 px")
        if any(t.name == name for t in tiers):
            raise ValueError(f"tier {name!r} is listed twice")
        tiers.append(TierSpec(name, edge, fps))
    return tuple(tiers)


@dataclass(frozen=True)
class PackageOptions:
    """打包的全部选项（已校验、已换成确定的类型）。用 ``PackageOptions.create`` 从宽松的输入构造。"""
    clean_dir: Path
    out_dir: Path
    name: str = "clip"
    fps: Fraction | None = None
    source_size: tuple[int, int] | None = None
    source_anchor: tuple[float, float] | None = None
    max_side: int = 384
    crop_union: bool = False
    formats: frozenset[str] = frozenset({"png"})
    loop: bool = False
    loop_policy: str | None = None
    selection: Path | None = None
    registration: Path | None = None
    review: Path | None = None
    pipeline_meta: Path | None = None
    tiers: tuple[TierSpec, ...] = ()
    budget_class: str | None = None
    key: str = "auto"
    allow_key_residue: bool = False
    design: Path | None = None
    pixel_art: bool = False
    sampling: str | None = None
    resampler: str = "lanczos"
    body_height_px: float | None = None
    shadow: dict[str, float] | None = None
    display_scale: float | None = None
    cadence_ms: float | None = None
    stride_world_units: float | None = None
    speed_ref: float | None = None
    cycles: float | None = None
    terminal: bool = False
    art_source: str = "video"
    placeholder: bool = False
    crf_webm: int = 28
    crf_packed: int = 18
    action_padding: tuple[int, int, int, int] | None = None

    @classmethod
    def create(cls, clean_dir: str | os.PathLike[str], out_dir: str | os.PathLike[str], *, name: str = "clip",
               fps: RateInput | None = None, source_size: str | Sequence[int] | None = None,
               source_anchor: str | Sequence[float] | None = None, max_side: int = 384, crop_union: bool = False,
               formats: str | Iterable[str] = "png", loop: bool = False, loop_policy: str | None = None,
               selection: str | os.PathLike[str] | None = None, registration: str | os.PathLike[str] | None = None,
               review: str | os.PathLike[str] | None = None, pipeline_meta: str | os.PathLike[str] | None = None,
               tiers: str | Sequence[TierSpec] | None = None, budget_class: str | None = None, key: str = "auto",
               allow_key_residue: bool = False, design: str | os.PathLike[str] | None = None,
               pixel_art: bool = False, sampling: str | None = None, resampler: str | None = None,
               body_height_px: float | None = None,
               shadow: str | Sequence[float] | None = None, display_scale: float | None = None,
               cadence_ms: float | None = None, stride_world_units: float | None = None,
               speed_ref: float | None = None, cycles: float | None = None, terminal: bool = False,
               art_source: str = "video", placeholder: bool = False, crf_webm: int = 28, crf_packed: int = 18,
               action_padding: str | Sequence[int] | None = None) -> PackageOptions:
        """校验并整理打包选项。尺寸、锚点、阴影、动作边距可以写成逗号分隔的文字；``formats``、``tiers``
        同上游命令行的写法（``"png,webm"``、``"actor,custom:256@20"``）。选项不合理时抛 ValueError。"""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("name must contain only letters, digits, hyphens and underscores")
        if isinstance(fps, float) and not math.isfinite(fps):
            raise ValueError("fps must be positive and finite")
        parts = formats.split(",") if isinstance(formats, str) else list(formats)
        chosen = {p.strip() for p in parts if p.strip()}
        if not chosen <= set(FORMATS):
            raise ValueError("formats supports png,webm,packed")
        if isinstance(max_side, bool) or not isinstance(max_side, int) or not 2 <= max_side <= 4096:
            raise ValueError("max-side must be a whole number in 2..4096")
        chosen_resampler = resampler or ("nearest" if pixel_art else "lanczos")
        if chosen_resampler not in raster.RESAMPLERS:
            raise ValueError(f"resampler must be one of {', '.join(raster.RESAMPLERS)}")
        chosen_sampling = sampling or ("nearest" if pixel_art else None)
        if chosen_sampling not in (None, "nearest", "linear"):
            raise ValueError("sampling must be nearest or linear")
        if loop_policy not in (None, *LOOP_POLICIES):
            raise ValueError(f"loop-policy must be one of {', '.join(LOOP_POLICIES)}")
        if art_source not in ART_SOURCES:
            raise ValueError(f"art-source must be one of {', '.join(ART_SOURCES)}")
        tier_specs = parse_tiers(tiers) if tiers is None or isinstance(tiers, str) else tuple(tiers)
        budget = budget_class or (tier_specs[0].name if len(tier_specs) == 1 else None)
        if budget is not None and not _NAME.fullmatch(budget):
            raise ValueError("budget-class must use letters, digits, - or _")
        numbers: dict[str, float | None] = {}
        for attr, flag, value in (("body_height_px", "body-height-px", body_height_px),
                                  ("display_scale", "display-scale", display_scale),
                                  ("cadence_ms", "cadence-ms", cadence_ms),
                                  ("stride_world_units", "stride-world-units", stride_world_units),
                                  ("speed_ref", "speed-ref", speed_ref), ("cycles", "cycles", cycles)):
            numbers[attr] = None if value is None else float(_finite(value, flag, positive=True))
        options = cls(
            clean_dir=Path(clean_dir), out_dir=Path(out_dir), name=name,
            fps=None if fps is None else parse_rate(fps),
            source_size=None if source_size in (None, "") else int_pair(source_size or "", "source-size"),
            source_anchor=None if source_anchor in (None, "") else float_pair(source_anchor or "", "source-anchor"),
            max_side=max_side, crop_union=bool(crop_union), formats=frozenset(chosen | {"png"}),
            loop=bool(loop), loop_policy=loop_policy,
            selection=_optional_path(selection), registration=_optional_path(registration),
            review=_optional_path(review), pipeline_meta=_optional_path(pipeline_meta),
            tiers=tier_specs, budget_class=budget, key=str(key or "auto"),
            allow_key_residue=bool(allow_key_residue), design=_optional_path(design),
            pixel_art=bool(pixel_art), sampling=chosen_sampling,
            resampler=chosen_resampler, shadow=_parse_shadow(shadow), terminal=bool(terminal),
            art_source=art_source, placeholder=bool(placeholder),
            crf_webm=_crf(crf_webm, 63, "crf-webm"), crf_packed=_crf(crf_packed, 51, "crf-packed"),
            action_padding=_parse_padding(action_padding),
            body_height_px=numbers["body_height_px"], display_scale=numbers["display_scale"],
            cadence_ms=numbers["cadence_ms"], stride_world_units=numbers["stride_world_units"],
            speed_ref=numbers["speed_ref"], cycles=numbers["cycles"])
        if options.source_size is not None and min(options.source_size) <= 0:
            raise ValueError("source-size must be positive")
        if options.pixel_art and options.resampler != "nearest":
            raise ValueError("--pixel-art resamples with nearest; drop --resampler or set it to nearest")
        if options.action_padding is not None and options.registration is None:
            raise ValueError("--action-padding applies to a --registration job (the padding register_clip apply "
                             "used); pass the job, or the registration.json apply wrote")
        return options

    @property
    def video_formats(self) -> frozenset[str]:
        return self.formats - {"png"}


def _optional_path(value: str | os.PathLike[str] | None) -> Path | None:
    return None if value is None or value == "" else Path(value)


def _parse_padding(value: str | Sequence[int] | None) -> tuple[int, int, int, int] | None:
    """``L,T,R,B`` 整数原画像素（register_clip apply --action-padding），或 None。"""
    if value is None or value == "":
        return None
    parts = str(value).split(",") if isinstance(value, str) else list(value)
    try:
        numbers = [int(str(part).strip()) for part in parts]
    except ValueError:
        raise ValueError("action-padding must be L,T,R,B whole px, got "
                         f"{core_files.ascii_text(str(value))!r}") from None
    if len(numbers) != 4 or min(numbers) < 0:
        raise ValueError(f"action-padding must be four whole px >= 0 (L,T,R,B), got {numbers}")
    return numbers[0], numbers[1], numbers[2], numbers[3]


def _crf(value: Any, maximum: int, flag: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise ValueError(f"{flag} must be a whole number from 0 to {maximum}")
    return value


def _parse_shadow(value: str | Sequence[float] | None) -> dict[str, float] | None:
    if value is None or value == "":
        return None
    try:
        values = [float(v) for v in (value.split(",") if isinstance(value, str) else value)]
    except ValueError:
        raise ValueError("shadow must be RX,RY or RX,RY,OPACITY") from None
    if len(values) not in (2, 3) or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("shadow must be RX,RY or RX,RY,OPACITY with values >= 0")
    if len(values) == 3 and values[2] > 1:
        raise ValueError("shadow opacity must be 0..1")
    return dict(zip(("rx", "ry", "opacity"), values, strict=False))


# --------------------------------------------------------------------------- timeline

class Timeline(NamedTuple):
    """源帧的播放顺序和整毫秒时长。

    ``indices`` 是 clean 文件夹列表里的 0 起位置（重复就是停顿）；``durations`` 每项的整毫秒；
    ``rate`` 视频传输的精确恒定帧率；``seconds`` 精确的片长；``constant`` 表示各帧按 ``rate`` 等距
    （否则只按 ``durations`` 排）。
    """
    indices: tuple[int, ...]
    durations: tuple[int, ...]
    rate: Fraction
    seconds: Fraction
    constant: bool = True

    @property
    def total_ms(self) -> int:
        return sum(self.durations)

    @property
    def uniform(self) -> bool:
        """各帧时长最多差 1 毫秒，一段恒定帧率的视频装得下。"""
        return max(self.durations) - min(self.durations) <= 1

    def starts(self) -> list[Fraction]:
        """每项精确的开始时间（秒）。"""
        if self.constant:
            return [Fraction(i) / self.rate for i in range(len(self.indices))]
        edges, total = [], 0
        for duration in self.durations:
            edges.append(Fraction(total, 1000))
            total += duration
        return edges

    def frame_at(self, at_ms: int) -> int:
        """按 ``durations`` 播放时 ``at_ms`` 那一刻显示的项（0 起）。"""
        edges = np.cumsum((0, *self.durations[:-1]))
        return int(np.searchsorted(edges, at_ms, side="right") - 1)


def constant_timeline(indices: Iterable[int], fps: Fraction) -> Timeline:
    """按 ``fps`` 等距的帧；时长是取整后片长的 frame_durations。"""
    order = tuple(indices)
    count = len(order)
    seconds = Fraction(count) / fps
    total = max(count, round_half_up(seconds * 1000))
    return Timeline(order, tuple(raster.frame_durations(total, count)), fps, seconds)


def duration_timeline(indices: Sequence[int], durations: Sequence[int], declared: Fraction | None = None) -> Timeline:
    """给定时长的帧；时长正好是声明帧率的取整结果时保留那个帧率。"""
    count = len(indices)
    if declared is not None:
        expected = raster.frame_durations(max(count, round_half_up(Fraction(count) * 1000 / declared)), count)
        if list(durations) == expected:
            return Timeline(tuple(indices), tuple(durations), declared, Fraction(count) / declared)
    total = sum(durations)
    return Timeline(tuple(indices), tuple(durations), Fraction(1000 * count, total), Fraction(total, 1000),
                    constant=max(durations) - min(durations) <= 1)


def cap_timeline(timeline: Timeline, max_fps: Fraction) -> tuple[Timeline, list[int]]:
    """片长不变，每秒最多 ``max_fps`` 帧。

    返回新时间线和每个新项在 ``timeline`` 里的位置：开始时间离新帧开始时间最近的那项（一样近取后一帧，
    同 video 模块）。
    """
    count = len(timeline.indices)
    if timeline.rate <= max_fps:
        return timeline, list(range(count))
    new_count = max(1, math.floor(timeline.seconds * max_fps))
    rate = Fraction(new_count) / timeline.seconds
    starts = timeline.starts()
    positions = []
    for k in range(new_count):
        t = Fraction(k) / rate
        i = max(0, bisect.bisect_right(starts, t) - 1)
        if i + 1 < count and starts[i + 1] - t <= t - starts[i]:
            i += 1
        positions.append(i)
    total = max(new_count, round_half_up(timeline.seconds * 1000))
    capped = Timeline(tuple(timeline.indices[p] for p in positions),
                      tuple(raster.frame_durations(total, new_count)), rate, timeline.seconds)
    return capped, positions


def bake_pingpong(timeline: Timeline) -> Timeline:
    """先正放再倒放、两头不重复（0 1 2 3 2 1），合成一个循环。"""
    count = len(timeline.indices)
    if count < 3:
        return timeline
    order = list(range(count)) + list(range(count - 2, 0, -1))
    indices = [timeline.indices[i] for i in order]
    if timeline.constant and timeline.uniform:
        return constant_timeline(indices, timeline.rate)
    return duration_timeline(indices, [timeline.durations[i] for i in order])


def expand_ticks(timeline: Timeline, rates: Iterable[Fraction]) -> tuple[Timeline, dict[str, Any]] | None:
    """把不均匀的整 tick 时长展开成一个恒定帧率下的重复帧，给视频用（D21）。

    视频只有一个恒定帧率，所以持续 ``k`` 个 tick 的帧在 tick 帧率下复制 ``k`` 份。``rates`` 里第一个
    （不超过 60 fps）让每条帧边界都落在 tick 网格 TICK_EDGE_TOLERANCE_MS（1 毫秒）以内、片长精确到毫秒
    不变的帧率胜出。返回展开后的恒定时间线和展开记录（``rate``、每帧的 ``ticks``、原来的
    ``authoredSourceIndices`` 和 ``authoredDurationsMs``）；没有合适的帧率（时长不是整 tick）时返回 None。
    """
    edges = list(itertools.accumulate(timeline.durations, initial=0))
    tried: list[Fraction] = []
    for rate in rates:
        if rate in tried or not 0 < rate <= MAX_FPS:
            continue
        tried.append(rate)
        marks = [round_half_up(Fraction(edge) * rate / 1000) for edge in edges]
        ticks = [b - a for a, b in itertools.pairwise(marks)]
        if min(ticks) < 1:
            continue
        indices = [index for index, count in zip(timeline.indices, ticks, strict=True) for _ in range(count)]
        expanded = constant_timeline(indices, rate)
        if expanded.total_ms != edges[-1]:
            continue
        grid = list(itertools.accumulate(expanded.durations, initial=0))
        if any(abs(grid[mark] - edge) > TICK_EDGE_TOLERANCE_MS for mark, edge in zip(marks, edges, strict=True)):
            continue
        return expanded, {"rate": rational(rate), "ticks": ticks, "authoredSourceIndices": list(timeline.indices),
                          "authoredDurationsMs": list(timeline.durations)}
    return None


# --------------------------------------------------------------------------- input documents

class _FrameHashes:
    """按需算每个 clean 帧的 sha256（挑帧结果只给它绑定的那些帧算）。"""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)
        self._cache: dict[int, str] = {}

    def __call__(self, index: int) -> str:
        if index not in self._cache:
            self._cache[index] = core_files.sha256_file(self.paths[index])
        return self._cache[index]


def _event_list(raw: Any, total_ms: int, label: str) -> list[dict[str, Any]]:
    """Gameplay events in whole ms with ``0 <= atMs <= total_ms``: the end edge is allowed (D19), so an
    ``end`` event at the last tick edge (retime --ticks) names the last frame. impactMs/holdMs stay strict."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{label} events must be a list")
    events = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{label} events must be objects with name and atMs")
        name = item.get("name")
        if not isinstance(name, str) or not (name in EVENT_NAMES or re.fullmatch(r"custom:\S+", name)):
            raise ValueError(f"{label} event name {core_files.ascii_text(str(name))!r} is not a known event "
                             "(in, tell, hit, active_end, cancel, chain, impact, hold, end, sfx, step_l, "
                             "step_r or custom:<name>)")
        at = _whole(item.get("atMs"), f"{label} event {name} atMs")
        if at > total_ms:
            raise ValueError(f"{label} event {name} at {at} ms lies outside the {total_ms} ms clip (events may sit "
                             f"at 0..{total_ms} ms, the end edge included)")
        event: dict[str, Any] = {"name": name, "atMs": at}
        if "data" in item:
            event["data"] = item["data"]
        events.append(event)
    return events


def _instant(value: Any, total_ms: int, label: str) -> int | None:
    if value is None:
        return None
    at = _whole(value, label)
    if at >= total_ms:
        raise ValueError(f"{label} {at} ms lies outside the {total_ms} ms clip")
    return at


def load_selection(path: Path, count: int, frame_hash: Callable[[int], str],
                   declared: Fraction | None) -> dict[str, Any]:
    """读一份按 sha256 绑定到 clean 帧的 forge-frame-selection v1/v2。

    v1：``fps`` 下的 ``[start, endExclusive)``。v2：0 起的 ``sourceIndices``（重复即停顿）加
    ``durations_ms``、``loopPolicy``、``events``，可选 ``impactMs``/``holdMs``/``cadenceMs``/
    ``strideWorldUnits``。``sourceHashes`` 是 ``[start, endExclusive)`` 每帧一个 sha256（也接受按
    sourceIndices 逐项给的）。对不上说明挑帧结果过期了，拒绝。
    """
    data = _read_object(path, "selection")
    schema = data.get("schema")
    if schema not in (SELECTION_V1, SELECTION_V2):
        raise ValueError(f"selection schema must be {SELECTION_V1} or {SELECTION_V2}")
    status = str(data.get("status", ""))
    if re.match(r"(?i)(reject|fail|unusable)", status):
        raise QualityGateError(f"selection status is {core_files.ascii_text(status)!r}; choose another range")
    start = _whole(data.get("start"), "selection start")
    end = _whole(data.get("endExclusive"), "selection endExclusive", 1)
    if not start < end <= count:
        raise ValueError(f"selection [{start}, {end}) does not fit the {count} frames in clean-dir")
    hashes = data.get("sourceHashes")
    if not isinstance(hashes, list) or not hashes or not all(isinstance(h, str) and _SHA256.fullmatch(h)
                                                             for h in hashes):
        raise ValueError("selection sourceHashes must be a list of lowercase sha256 digests")
    fps = data.get("fps")
    rate = parse_rate(fps, "selection fps") if fps is not None else None
    if declared is not None and rate is not None and declared != rate:
        raise ValueError(f"--fps {rational(declared)} conflicts with the selection fps {rational(rate)}")
    rate = rate or declared
    indices: list[int]
    raw_events: Any = None
    if schema == SELECTION_V1:
        if rate is None:
            raise ValueError("a v1 selection needs fps")
        indices = list(range(start, end))
        timeline = constant_timeline(indices, rate)
        policy = None
    else:
        raw_indices = data.get("sourceIndices")
        durations = data.get("durations_ms")
        if not isinstance(raw_indices, list) or not raw_indices:
            raise ValueError("selection sourceIndices must be a non-empty list")
        indices = []
        for index in raw_indices:
            if _whole(index, "selection sourceIndices entry") < start or index >= end:
                raise ValueError(f"selection sourceIndices entry {index} lies outside [{start}, {end})")
            indices.append(index)
        if not isinstance(durations, list) or len(durations) != len(indices):
            raise ValueError("selection durations_ms needs one whole-millisecond duration per sourceIndices entry")
        for duration in durations:
            _whole(duration, "selection durations_ms entry", 1)
        policy = data.get("loopPolicy")
        if policy not in LOOP_POLICIES:
            raise ValueError(f"selection loopPolicy must be one of {', '.join(LOOP_POLICIES)}")
        timeline = duration_timeline(indices, durations, rate)
        if declared is not None and timeline.rate != declared:
            raise ValueError(f"--fps {rational(declared)} does not match the selection durations")
        raw_events = data.get("events")
        if not isinstance(raw_events, list):
            raise ValueError("a v2 selection needs an events list (it may be empty)")
    span = [frame_hash(i) for i in range(start, end)]
    if hashes != span and not (schema == SELECTION_V2 and hashes == [frame_hash(i) for i in indices]):
        if len(hashes) == len(span):
            first = next(start + i for i, (a, b) in enumerate(zip(hashes, span, strict=True)) if a != b)
            where = f"first difference at frame {first}"
        else:
            where = f"{len(hashes)} hashes for the {len(span)} frames of [{start}, {end})"
        raise ValueError(f"selection sourceHashes no longer match the clean-dir frames (stale selection); {where}; "
                         "reselect or package the original frames")
    total, digest_sha = timeline.total_ms, core_files.sha256_file(path)
    extras: dict[str, int | float] = {}
    for key in ("cadenceMs", "strideWorldUnits", "speedRef", "cycles"):
        if data.get(key) is not None:
            value = _finite(data[key], f"selection {key}", positive=True)
            extras[key] = value if isinstance(value, int) else float(value)  # a whole cycle count stays an integer
    tick_hz = None
    if schema == SELECTION_V2 and data.get("ticks") is not None:
        ticks = data["ticks"]
        if not isinstance(ticks, list) or len(ticks) != len(timeline.indices):
            raise ValueError("selection ticks need one whole tick count per sourceIndices entry")
        for tick in ticks:
            _whole(tick, "selection ticks entry", 1)
        tick_hz = _whole(data.get("tickHz", DEFAULT_TICK_HZ), "selection tickHz", 1)
    return {
        "schema": schema, "sha256": digest_sha, "timeline": timeline, "loopPolicy": policy,
        "events": _event_list(raw_events, total, "selection"),
        "impactMs": _instant(data.get("impactMs"), total, "selection impactMs"),
        "holdMs": _instant(data.get("holdMs"), total, "selection holdMs"),
        "extras": extras, "terminal": data.get("terminal") is True, "fps": rate, "tickHz": tick_hz,
        "summary": {"schema": schema, "start": start, "endExclusive": end, "status": status or None,
                    "method": data.get("method"), "loopPolicy": policy, "sha256": digest_sha},
    }


def _point(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be [x, y]")
    return [float(_finite(v, label)) for v in value]


def _size(value: Any, label: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be [width, height]")
    return [_whole(v, label, 1) for v in value]


def _padding(value: Any, label: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label} must be [left, top, right, bottom]")
    return [_whole(v, label) for v in value]


def _job_base(data: Mapping[str, Any]) -> tuple[list[int], list[float]]:
    """The base canvas of a registration_job.v1: the job's ``sourceSize``/``sourceAnchor`` (D21), else the
    master size and anchor, cut to ``master.viewBox`` for one view of a sheet (register_clip load_job)."""
    master = data.get("master")
    if not isinstance(master, dict):
        raise ValueError("registration job needs master {size, anchor}")
    size, anchor = _size(master.get("size"), "master.size"), _point(master.get("anchor"), "master.anchor")
    box = master.get("viewBox")
    if box is not None:
        whole = isinstance(box, list) and len(box) == 4 and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in box)
        if not (whole and box[0] < box[2] <= size[0] and box[1] < box[3] <= size[1]):
            raise ValueError(f"registration job master.viewBox must be an integer box inside master.size, got {box!r}")
        size, anchor = [box[2] - box[0], box[3] - box[1]], [anchor[0] - box[0], anchor[1] - box[1]]
    if data.get("sourceSize") is not None:
        stated = _size(data["sourceSize"], "registration job sourceSize")
        if stated != size:
            raise ValueError(f"registration job sourceSize {stated} disagrees with master.size/viewBox {size}")
    if data.get("sourceAnchor") is not None:
        stated_anchor = _point(data["sourceAnchor"], "registration job sourceAnchor")
        if max(abs(a - b) for a, b in zip(stated_anchor, anchor, strict=True)) > 1e-6:
            raise ValueError(f"registration job sourceAnchor {stated_anchor} disagrees with master.anchor/viewBox "
                             f"{anchor}")
        anchor = stated_anchor
    return size, anchor


def load_registration(path: Path, action_padding: Sequence[int] | None = None) -> dict[str, Any]:
    """从对位任务或 register_clip 的对位记录得到 3.0 的 registration 块。

    ``video2dsprite.registration_job.v1`` 表示"按构造对位"：任务的基础画布（它的 ``sourceSize``/
    ``sourceAnchor``；没有时是 ``master.size``/``anchor``，按 ``master.viewBox`` 切出一个视角）加上
    ``padding`` [左, 上, 右, 下] 就是原画画布，基础锚点移动 (左, 上)。``action_padding`` 照
    ``register_clip apply --action-padding`` 的做法替换任务的 padding（D21）。其他文档必须写明 ``mode``
    （construction、fixed-envelope、preserved）；有 ``jobSha256``、``padding``、``baseSize``/``baseAnchor``
    （或 ``master.size``/``anchor``）、``sourceSize``、``sourceAnchor`` 就取（register_clip 的
    registration.json 最好：它记着 apply 用的 padding）。
    """
    data = _read_object(path, "registration")
    sha = core_files.sha256_file(path)
    override = None if action_padding is None else _padding(list(action_padding), "--action-padding")
    if data.get("schema") == REGISTRATION_JOB:
        base_size, base_anchor = _job_base(data)
        padding = override or _padding(data.get("padding"), "registration padding")
        job_block: dict[str, Any] = {
            "mode": "construction", "jobSha256": sha, "baseSize": base_size, "baseAnchor": base_anchor,
            "padding": padding,
            "sourceSize": [base_size[0] + padding[0] + padding[2], base_size[1] + padding[1] + padding[3]],
            "sourceAnchor": [base_anchor[0] + padding[0], base_anchor[1] + padding[1]]}
        if isinstance(data.get("action"), str):
            job_block["action"] = data["action"]
        return job_block
    mode = data.get("mode")
    if mode not in REGISTRATION_MODES:
        raise ValueError(f"--registration needs a {REGISTRATION_JOB} document or a registration record with "
                         f"mode {'|'.join(REGISTRATION_MODES)}")
    if override is not None and (data.get("padding") is None or
                                 _padding(data["padding"], "registration padding") != override):
        raise ValueError(f"--action-padding {override} conflicts with the registration record (padding "
                         f"{data.get('padding')}); a registration.json already records the padding apply used")
    block: dict[str, Any] = {"mode": mode, "registrationSha256": sha}
    job = data.get("jobSha256")
    if job is not None:
        if not isinstance(job, str) or not _SHA256.fullmatch(job):
            raise ValueError("registration jobSha256 must be a lowercase sha256")
        block["jobSha256"] = job
    master = data["master"] if isinstance(data.get("master"), dict) else {}
    stated_size = data.get("baseSize", master.get("size"))
    stated_anchor = data.get("baseAnchor", master.get("anchor"))
    if stated_size is not None:
        block["baseSize"] = _size(stated_size, "registration baseSize")
    if stated_anchor is not None:
        block["baseAnchor"] = _point(stated_anchor, "registration baseAnchor")
    if data.get("padding") is not None:
        block["padding"] = _padding(data["padding"], "registration padding")
    if data.get("sourceSize") is not None:
        block["sourceSize"] = _size(data["sourceSize"], "registration sourceSize")
    if data.get("sourceAnchor") is not None:
        block["sourceAnchor"] = _point(data["sourceAnchor"], "registration sourceAnchor")
    if "baseSize" in block and "padding" in block and "sourceSize" not in block:
        left, top, right, bottom = block["padding"]
        block["sourceSize"] = [block["baseSize"][0] + left + right, block["baseSize"][1] + top + bottom]
    if "baseAnchor" in block and "padding" in block and "sourceAnchor" not in block:
        block["sourceAnchor"] = [block["baseAnchor"][0] + block["padding"][0],
                                 block["baseAnchor"][1] + block["padding"][1]]
    return block


def load_review(path: Path, bindings: Mapping[str, str]) -> dict[str, Any]:
    """读一份绑定到打包内容的 review_verdict.v1（``reviewedSha256`` 必须是 ``bindings`` 里的一个）。

    ``fail_regenerate`` 拒绝打包；对的是别的字节（过期）也拒绝。
    """
    data = _read_object(path, "review verdict")
    if data.get("schema") != REVIEW_VERDICT:
        raise ValueError(f"review verdict schema must be {REVIEW_VERDICT}")
    status = data.get("status")
    if status not in REVIEW_STATUSES:
        raise ValueError(f"review status must be one of {', '.join(REVIEW_STATUSES)}")
    issues = data.get("issues")
    if not isinstance(issues, list) or not all(isinstance(i, dict) and isinstance(i.get("desc"), str)
                                               and i["desc"].strip() for i in issues):
        raise ValueError("review issues must be a list of {frame?, box?, desc}")
    if status != "accepted" and not issues:
        raise ValueError(f"a {status} verdict must name at least one issue")
    reviewed = data.get("reviewedSha256")
    if not isinstance(reviewed, str) or not _SHA256.fullmatch(reviewed):
        raise ValueError("review reviewedSha256 must be a lowercase sha256")
    if status == "fail_regenerate":
        first = core_files.ascii_text(issues[0]["desc"])
        raise QualityGateError(f"review verdict is fail_regenerate ({first}); regenerate the clip instead of "
                               "packaging it")
    bound = [name for name, sha in bindings.items() if sha == reviewed]
    if not bound:
        expected = ", ".join(f"{name} {sha}" for name, sha in bindings.items())
        raise ValueError(f"review reviewedSha256 matches nothing being packaged (stale review); expected {expected}")
    return {"status": status, "reviewedSha256": reviewed, "boundTo": bound[0], "issues": len(issues),
            "sha256": core_files.sha256_file(path)}


class KeyChoice(NamedTuple):
    """残留门槛用的背景色（None 表示跳过门槛）、来源（keySource）和来源文档。"""
    key: tuple[int, int, int] | None
    source: str
    document: Path | None = None


def resolve_key(option: str, pipeline_meta: Path | None = None, *, clean_dir: Path | None = None,
                registration: Path | None = None) -> KeyChoice:
    """残留门槛用哪个背景色、从哪来（D17）。

    ``none`` 跳过门槛（原生透明的素材）；背景色名、``#rrggbb`` 或 RGB 三元组照用（keySource ``flag``）。
    ``auto`` 依次取：

    1. ``<clean_dir>/matte-report.json``（video2dsprite clean/process）的 ``key``（抠图用的背景色）；
       mode 为 ``none`` 时跳过门槛（keySource ``matte-report``）；
    2. ``registration`` 文档的 ``keyColor``（register_clip 的 registration.json 或任务；对位后的帧所在
       文件夹没有抠图报告）（``registration``）；
    3. ``pipeline_meta`` 的 ``matte.key``；mode 为 ``none`` 时跳过（``pipeline-meta``）；
    4. 品红（``default``）。

    ``clean_dir`` 里的 ``matte-report.json`` 不是 video2dsprite.matte_report.v1 时报错，否则门槛会悄悄
    量错背景色。
    """
    text = option.strip().lower()
    if text == "none":
        return KeyChoice(None, "flag")
    if text != "auto":
        return KeyChoice(_key_rgb(text, "--key"), "flag")
    report = None if clean_dir is None else Path(clean_dir) / MATTE_REPORT_FILE
    if report is not None and report.is_file():
        data = _read_object(report, MATTE_REPORT_FILE)
        if data.get("schema") != MATTE_REPORT_SCHEMA:
            raise ValueError(f"{MATTE_REPORT_FILE} in clean-dir is not a {MATTE_REPORT_SCHEMA} document; pass --key "
                             "with the key the frames were keyed against")
        if data.get("mode") == "none":
            return KeyChoice(None, "matte-report", report)
        if data.get("key") is None:
            raise ValueError(f"{MATTE_REPORT_FILE} in clean-dir names no key; pass --key")
        return KeyChoice(_key_rgb(data["key"], f"{MATTE_REPORT_FILE} key"), "matte-report", report)
    if registration is not None:
        key_color = _read_object(registration, "registration").get("keyColor")
        if key_color is not None:
            return KeyChoice(_key_rgb(key_color, "registration keyColor"), "registration", registration)
    if pipeline_meta is not None:
        meta = _read_object(pipeline_meta, "pipeline-meta").get("matte")
        if isinstance(meta, dict):
            if meta.get("mode") == "none":
                return KeyChoice(None, "pipeline-meta", pipeline_meta)
            if meta.get("key") is not None:
                return KeyChoice(_key_rgb(meta["key"], "pipeline-meta matte.key"), "pipeline-meta", pipeline_meta)
    return KeyChoice(KEY_NAMES["magenta"], "default")


def _key_rgb(value: Any, label: str) -> tuple[int, int, int]:
    if isinstance(value, str):
        name = value.strip().lower()
        if name in KEY_NAMES:
            return KEY_NAMES[name]
        match = _HEX.fullmatch(name)
        if match:
            digits = match.group(1)
            return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        channels = [round_half_up(_finite(v, label)) for v in value]
        if all(0 <= c <= 255 for c in channels):
            return channels[0], channels[1], channels[2]
    raise ValueError(f"{label} must be magenta, green, blue, #rrggbb, an RGB triple or none")


# --------------------------------------------------------------------------- analysis

def analyze(frames: Sequence[Image.Image], fps: float, loop: bool, *, key: KeyInput = "magenta",
            design: Any = None) -> dict[str, Any]:
    """只报诊断，从不凭图像外框认定接触或身份。

    cfed170 的外框和接缝诊断不变。``keyResidue`` 对每个不同的帧跑 matte_qa（不透明背景色像素、外圈溢色、
    半透明、空洞）；``key=None`` 跳过（从没抠过背景的素材）。过不过由调用方的门槛决定。``design`` 是原画的
    颜色（matte.design_palette），外圈里原画本来就有的颜色不算溢色。
    """
    boxes = [bbox(im) for im in frames]
    valid = [b for b in boxes if b]
    w, h = frames[0].size

    def premult(im: Image.Image) -> npt.NDArray[np.floating[Any]]:
        a = np.asarray(im.resize((min(w, 128), min(h, 128))), dtype=np.float32) / 255
        a[..., :3] *= a[..., 3:4]
        return a

    errors = []
    first = premult(frames[0])
    previous = first
    for im in frames[1:]:
        current = premult(im)
        errors.append(float(np.abs(current - previous).mean()))
        previous = current
    seam = float(np.abs(previous - first).mean())
    median = float(np.median(errors)) if errors else 0
    report: dict[str, Any] = {
        "status": "needs-visual-review", "loopRequested": loop,
        "frameCount": len(frames), "durationSeconds": len(frames) / fps,
        "blankFrames": [i for i, b in enumerate(boxes) if not b],
        "edgeTouchFrames": [i for i, b in enumerate(boxes) if b and
                            (b[0] == 0 or b[1] == 0 or b[2] == w or b[3] == h)],
        "boundsBottomSpanPx": max(b[3] for b in valid) - min(b[3] for b in valid) if valid else None,
        "boundsCenterXSpanPx": (max((b[0] + b[2]) / 2 for b in valid) - min((b[0] + b[2]) / 2 for b in valid)
                                if valid else None),
        "seamPremultipliedMAE": round(seam, 6),
        "adjacentMedianMAE": round(median, 6),
        "seamToMedianRatio": round(seam / median, 3) if median > 1e-8 else None,
        "adjacentMaxMAE": round(max(errors, default=0), 6),
        "notes": ["Bounds bottom is a contact-drift proxy, not a tracked foot/root.",
                  "A similar first/last frame does not prove a seamless cycle or stable identity.",
                  "Airborne poses may legitimately change bottom position; review at runtime scale."],
    }
    if key is not None:
        report["keyResidue"] = key_residue(frames, key, design=design)
    return report


def key_residue(frames: Sequence[Image.Image | Frame], key: str | Sequence[float], *,
                design: Any = None) -> dict[str, Any]:
    """对每个不同的帧跑 matte.matte_qa，汇总给残留门槛用（report v2 P0-3）。

    每帧在透明度 <= RESIDUE_ALPHA_FLOOR（16）清零后的副本上量（D18）：看不见的缩放光晕不算残留，看得见的
    背景色描边算。像素数是不同帧的总和；比例取最差的一帧；帧列表是片中的 0 起位置。``design`` 见 analyze。
    """
    key_rgb = _key_rgb(key, "key")
    measured: dict[int, dict[str, Any]] = {}
    per_position = []
    for frame in frames:
        qa = measured.get(id(frame))
        if qa is None:
            qa = measured[id(frame)] = matte.matte_qa(_residue_view(frame), key_rgb, design=design)
        per_position.append(qa)
    distinct = list(measured.values())
    spill = [q["outer_ring_spill_fraction"] for q in per_position]
    semi = [q["semitransparent_fraction"] for q in per_position]
    return {
        "key": list(key_rgb),
        "framesMeasured": len(distinct),
        "opaqueKeyPx": int(sum(q["opaque_key_px"] for q in distinct)),
        "framesWithOpaqueKey": [i for i, q in enumerate(per_position) if q["opaque_key_px"] > 0],
        "maxOuterRingSpillFraction": round(max(spill), 6),
        "framesOverRingSpill": [i for i, v in enumerate(spill) if v > RESIDUE_LIMITS["outerRingSpillFraction"]],
        "maxSemitransparentFraction": round(max(semi), 6),
        "minSemitransparentFraction": round(min(semi), 6),
        "enclosedKeyPockets": int(sum(q["enclosed_key_pockets"] for q in distinct)),
        "keyHuedPx": int(sum(q["key_hued_px"] for q in distinct)),
        "outerRingDesignPx": int(sum(q["outer_ring_design_px"] for q in distinct)),
        "limits": dict(RESIDUE_LIMITS),
        "thresholds": {**distinct[0]["thresholds"], "alpha_floor": RESIDUE_ALPHA_FLOOR},
        "method": (f"{distinct[0]['method']}; each frame measured on a copy with alpha <= {RESIDUE_ALPHA_FLOOR} "
                   "cleared, so invisible resampling halo is not counted (D18)"),
    }


def _visible_crop(frame: Image.Image | Frame) -> Frame:
    """The frame cropped to its alpha > 0 box. matte_qa reads only visible pixels and their
    transparent or off-canvas neighbours, so the crop gives identical numbers, faster."""
    pixels: Frame = np.asarray(frame)
    box = raster.subject_bbox(pixels, 0)
    if box is None:
        return np.zeros((1, 1, 4), np.uint8)
    return pixels[box[1]:box[3], box[0]:box[2]]


def _residue_view(frame: Image.Image | Frame, floor: int = RESIDUE_ALPHA_FLOOR) -> Frame:
    """What the residue gate measures (D18): the frame with alpha <= ``floor`` cleared, cropped to the
    box of what is left (matte_qa gives the same numbers on that crop as on the whole cleared frame)."""
    pixels: Frame = np.asarray(frame)
    box = raster.subject_bbox(pixels, floor)
    if box is None:
        return np.zeros((1, 1, 4), np.uint8)
    crop = pixels[box[1]:box[3], box[0]:box[2]].copy()
    crop[crop[..., 3] <= floor] = 0
    return crop


def residue_checks(residue: Mapping[str, Any] | None, allow: bool) -> list[dict[str, Any]]:
    """残留门槛的质检项；记下放行时不通过的项记 warn。"""
    if residue is None:
        return [{"id": name, "status": "skipped", "value": None, "threshold": None}
                for name in ("opaque_key_px", "outer_ring_spill_fraction", "semitransparent_fraction",
                             "enclosed_key_pockets")]
    failed = "warn" if allow else "fail"
    return [
        {"id": "opaque_key_px", "value": residue["opaqueKeyPx"], "threshold": RESIDUE_LIMITS["opaqueKeyPx"],
         "status": failed if residue["opaqueKeyPx"] > RESIDUE_LIMITS["opaqueKeyPx"] else "pass"},
        {"id": "outer_ring_spill_fraction", "value": residue["maxOuterRingSpillFraction"],
         "threshold": RESIDUE_LIMITS["outerRingSpillFraction"],
         "status": failed if residue["maxOuterRingSpillFraction"] > RESIDUE_LIMITS["outerRingSpillFraction"]
         else "pass"},
        {"id": "semitransparent_fraction", "status": "pass", "value": residue["maxSemitransparentFraction"],
         "threshold": None},
        {"id": "enclosed_key_pockets", "value": residue["enclosedKeyPockets"], "threshold": 0,
         "status": "warn" if residue["enclosedKeyPockets"] else "pass"},
    ]


# --------------------------------------------------------------------------- geometry

def prepare(frames: Sequence[Image.Image], source_size: Sequence[float], source_anchor: Sequence[float],
            max_side: int, crop_union: bool, *, resampler: str = "lanczos") -> tuple[list[Image.Image], dict[str, Any]]:
    """所有帧同一次裁切、同一次缩放；右边、下边补透明像素到偶数。

    裁切范围是整个输入画布；``crop_union`` 时是整段所有非零透明度像素的一个外包框（从不逐帧裁）。缩放让
    最长边不超过 ``max_side``（从不放大），在预乘通道上做（raster.resample_rgba）；``nearest`` 只按整数倍
    缩小，给像素画用。返回帧和 2.0 的几何（sourceSize、sourceAnchor、inputFrameSize、sourceRect、
    encodedSize、contentSize、encodedAnchor、registration）。
    """
    if not frames or not 2 <= max_side <= 4096 or min(source_size) <= 0:
        raise ValueError("nonempty frames, positive source size and max-side in 2..4096 required")
    input_size = frames[0].size
    if any(im.size != input_size for im in frames):
        raise ValueError("mixed source canvas dimensions are not supported")
    if abs(source_size[0] / source_size[1] - input_size[0] / input_size[1]) > 0.01:
        raise ValueError("source-size aspect differs from input canvas; register generated footage to the "
                         "approved art canvas first")
    if not (0 <= source_anchor[0] <= source_size[0] and 0 <= source_anchor[1] <= source_size[1]):
        raise ValueError("source-anchor must be inside source-size")
    # Crop geometry includes every nonzero-alpha pixel, including faint FX.
    # Diagnostic body bounds use a threshold, but must never trim actual art.
    boxes = [bb for im in frames if (bb := im.getchannel("A").getbbox())]
    if not boxes:
        raise ValueError("all frames are transparent")
    rect = (0, 0, *input_size)
    if crop_union:
        # One envelope over the entire clip, never per-frame cropping.
        rect = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    scale: float
    if resampler == "nearest":
        factor = max(1, math.ceil(max(w, h) / max_side))
        if w % factor or h % factor:
            raise ValueError(f"nearest (pixel-art) resampling reduces only by whole factors: {w}x{h} does not "
                             f"divide by {factor}; raise --max-side to {max(w, h)} or pre-scale the frames")
        scale, cw, ch = 1 / factor, w // factor, h // factor
    else:
        scale = min(1, max_side / max(w, h))
        cw, ch = max(1, round_half_up(w * scale)), max(1, round_half_up(h * scale))
    ew, eh = (cw + 1) // 2 * 2, (ch + 1) // 2 * 2
    prepared: list[Image.Image] = []
    cache: dict[int, Image.Image] = {}
    for im in frames:
        if id(im) not in cache:
            crop = im.crop(rect)
            if crop.size != (cw, ch):
                crop = raster.resample_rgba(crop, scale, resampler, out_size=(cw, ch))
            canvas = Image.new("RGBA", (ew, eh))
            # Plain paste copies straight alpha, unlike paste(image, mask=image).
            canvas.paste(crop, (0, 0))
            cache[id(im)] = canvas
        prepared.append(cache[id(im)])
    sx, sy = source_size[0] / input_size[0], source_size[1] / input_size[1]
    source_rect = [rect[0] * sx, rect[1] * sy, w * sx, h * sy]
    return prepared, {
        "sourceSize": list(source_size), "sourceAnchor": list(source_anchor),
        "inputFrameSize": list(input_size),
        "sourceRect": source_rect, "sourceRectFormat": "x,y,width,height",
        "encodedSize": [ew, eh], "contentSize": [cw, ch],
        "encodedAnchor": [(source_anchor[0] - source_rect[0]) * cw / source_rect[2],
                          (source_anchor[1] - source_rect[1]) * ch / source_rect[3]],
        "registration": "fixed-union-envelope" if crop_union else "preserved-source-canvas",
    }


def plan_tier(spec: TierSpec, geometry: Mapping[str, Any], timeline: Timeline, name: str, *,
              resampler: str = "lanczos") -> dict[str, Any]:
    """一个手机分档的像素尺寸、打包两半和时间；原画几何不动。

    分档是主内容（``contentSize``）等比缩到最长边不超过 ``spec.edge``（从不放大），时间上重采样到不超过
    ``spec.fps``、片长不变。运行时把分档像素映射到 ``sourceRect`` 的方式和主媒体一样：这里的
    ``encodedAnchor`` 是原画锚点在分档像素里的位置。
    """
    cw, ch = geometry["contentSize"]
    if resampler == "nearest":
        factor = max(1, math.ceil(max(cw, ch) / spec.edge))
        if cw % factor or ch % factor:
            raise ValueError(f"tier {spec.name}: nearest (pixel-art) tiers reduce only by whole factors and "
                             f"{cw}x{ch} does not divide by {factor}")
        width, height = cw // factor, ch // factor
    else:
        ratio = min(Fraction(1), Fraction(spec.edge, max(cw, ch)))
        width, height = max(1, round_half_up(cw * ratio)), max(1, round_half_up(ch * ratio))
    packed = video.packed_geometry(width, height)
    tier_timeline, positions = cap_timeline(timeline, spec.fps)
    ax, ay = geometry["encodedAnchor"]
    return {
        "tier": spec.name, "sourceWidth": cw, "sourceHeight": ch, "width": width, "height": height,
        "halfWidth": packed["halfWidth"], "halfHeight": packed["halfHeight"], "encodedSize": packed["encodedSize"],
        "layout": packed["layout"], "encodedAnchor": [ax * width / cw, ay * height / ch],
        "maxLongEdge": spec.edge, "maxFps": rational(spec.fps), "fps": rational(tier_timeline.rate),
        "frameCount": len(positions), "durationMs": float(tier_timeline.seconds * 1000),
        "inputIndices": positions, "resampler": resampler, "file": f"{name}-packed-{spec.name}.mp4",
    }


def tier_frames(content: Mapping[int, Frame], indices: Sequence[int], tier: Mapping[str, Any]) -> list[Frame]:
    """按分档顺序给出分档帧：``tier["inputIndices"]`` 是主时间线里的位置，``indices`` 是每个位置的源帧号，
    ``content`` 是每个源帧的主内容帧，（预乘）缩放到分档尺寸。"""
    size = (tier["width"], tier["height"])
    cache: dict[int, Frame] = {}
    frames = []
    for position in tier["inputIndices"]:
        index = indices[position]
        if index not in cache:
            frame = content[index]
            if (frame.shape[1], frame.shape[0]) == size:
                cache[index] = frame
            else:
                scale = size[0] / frame.shape[1]
                resampler = tier.get("resampler", "lanczos")
                cache[index] = np.asarray(raster.resample_rgba(frame, scale, resampler, out_size=size))
        frames.append(cache[index])
    return frames


# --------------------------------------------------------------------------- encoding

class Transport(NamedTuple):
    """encode() 要写的东西：每个时间线项一帧，加上要的格式和分档。"""
    name: str
    timeline: Timeline
    even: Mapping[int, Frame]      # source index -> encodedSize RGBA (webm, atlas)
    content: Mapping[int, Frame]   # source index -> contentSize RGBA (packed, tiers)
    loop: bool
    formats: frozenset[str]
    tiers: tuple[dict[str, Any], ...] = ()
    crf_webm: int = 28
    crf_packed: int = 18


_MEDIA_KEYS = ("file", "bytes", "sha256", "mimeType", "codec", "profile", "alpha", "pixFmt", "layout", "width",
               "height", "halfWidth", "halfHeight", "encodedSize", "requiresCompositor", "crf", "keyint",
               "keyframes", "frameCount", "fps", "durationMs")


def _decoded_frame_count(path: Path, alpha: str) -> int:
    return sum(1 for _ in video.iter_rgba(path, alpha=alpha))


def _encoded(result: Mapping[str, Any], path: Path, alpha: str, expected: int, **extra: Any) -> dict[str, Any]:
    """完整解码一遍之后的编码文件记录（查截断）。"""
    decoded = _decoded_frame_count(path, alpha)
    if decoded != expected:
        raise QualityGateError(f"{path.name} decodes to {decoded} frames, expected {expected}")
    record = {key: result[key] for key in _MEDIA_KEYS if key in result}
    record.update(extra)
    record["fullDecodePassed"] = True
    return record


def encode(transport: Transport, stage: Path, progress: ProgressFn = _no_progress) -> dict[str, Any]:
    """把要的视频格式编码进 ``stage``，返回它们的清单记录。

    打包总会调它（只要 PNG 的包得到 ``{}``）。循环每圈一个封闭 GOP（keyint = 帧数），回卷处就是关键帧；
    帧率是精确有理数。每个文件之后都完整解码一遍。
    """
    media: dict[str, Any] = {}
    timeline, name = transport.timeline, transport.name
    count, fps = len(timeline.indices), rational(timeline.rate)
    keyint = count if transport.loop else None
    total = len([f for f in ("webm", "packed") if f in transport.formats]) + len(transport.tiers)
    done = 0
    if "webm" in transport.formats:
        progress("encode", done, total, "webm (VP9 alpha)")
        path = stage / f"{name}.webm"
        result = video.encode_vp9_alpha([transport.even[i] for i in timeline.indices], path, fps,
                                        crf=transport.crf_webm, keyint=keyint)
        media["webm"] = _encoded(result, path, "on", count, requiresAlphaPlaybackVerification=True)
        done += 1
    if "packed" in transport.formats:
        progress("encode", done, total, "packed-alpha mp4")
        path = stage / f"{name}-packed.mp4"
        result = video.encode_packed_alpha([transport.content[i] for i in timeline.indices], path, fps,
                                           crf=transport.crf_packed, keyint=keyint)
        media["packedAlpha"] = _encoded(result, path, "off", count, closedGop=True)
        done += 1
    records = []
    for tier in transport.tiers:
        progress("encode", done, total, f"tier {tier.get('tier')}")
        frames = tier_frames(transport.content, timeline.indices, tier)
        path = stage / tier["file"]
        result = video.encode_packed_alpha(frames, path, tier["fps"], crf=transport.crf_packed,
                                           keyint=len(frames) if transport.loop else None,
                                           max_fps=Fraction(tier["maxFps"]))
        planned = {k: v for k, v in tier.items() if k not in ("file", "fps", "frameCount", "durationMs")}
        records.append({**planned, **_encoded(result, path, "off", len(frames), closedGop=True)})
        done += 1
    if records:
        media["mobilePackedAlpha"] = records
    if total:
        progress("encode", done, total, "encoded and fully decoded")
    return media


# --------------------------------------------------------------------------- package

class _Clip(NamedTuple):
    timeline: Timeline
    loop_policy: str
    events: list[dict[str, Any]]
    impact_ms: int | None
    hold_ms: int | None
    extras: dict[str, int | float]
    selection: dict[str, Any] | None
    pingpong_baked: bool
    capped: bool
    input_rate: Fraction
    terminal: bool
    tick_expansion: dict[str, Any] | None = None


def _tick_rates(selection: Mapping[str, Any] | None) -> list[Fraction]:
    """Rates whose ticks may hold uneven durations: the selection's tick grid (retime --ticks), its source
    fps (gait_loop's held frames), then the 60 Hz forge tick grid (D11)."""
    rates = []
    if selection is not None:
        if selection.get("tickHz"):
            rates.append(Fraction(selection["tickHz"]))
        if selection.get("fps"):
            rates.append(Fraction(selection["fps"]))
    return [*rates, Fraction(DEFAULT_TICK_HZ)]


def _clip(opts: PackageOptions, paths: Sequence[Path], frame_hash: _FrameHashes) -> _Clip:
    """时间线、循环方式和计时信息：来自 fps 或挑帧结果。"""
    selection = None
    events: list[dict[str, Any]]
    extras: dict[str, int | float]
    if opts.selection is not None:
        selection = load_selection(opts.selection, len(paths), frame_hash, opts.fps)
        timeline: Timeline = selection["timeline"]
        policy: str = selection["loopPolicy"] or opts.loop_policy or ("cycle" if opts.loop else "oneshot")
        if opts.loop_policy and opts.loop_policy != policy:
            raise ValueError(f"--loop-policy {opts.loop_policy} conflicts with the selection loopPolicy {policy}")
        events, impact, hold = selection["events"], selection["impactMs"], selection["holdMs"]
        extras, terminal = dict(selection["extras"]), selection["terminal"] or opts.terminal
    else:
        if opts.fps is None:
            raise ValueError("fps is required unless --selection provides the timing")
        timeline = constant_timeline(range(len(paths)), opts.fps)
        policy = opts.loop_policy or ("cycle" if opts.loop else "oneshot")
        events, impact, hold, extras, terminal = [], None, None, {}, opts.terminal
    if opts.loop and policy == "oneshot":
        raise ValueError("--loop conflicts with the oneshot loop policy")
    for key, flag, value in (("cadenceMs", "--cadence-ms", opts.cadence_ms),
                             ("strideWorldUnits", "--stride-world-units", opts.stride_world_units),
                             ("speedRef", "--speed-ref", opts.speed_ref), ("cycles", "--cycles", opts.cycles)):
        if value is not None:
            if key in extras and abs(extras[key] - value) > 1e-9:
                raise ValueError(f"{flag} {value:g} conflicts with the selection {key} {extras[key]:g}")
            extras[key] = value
    baked = policy == "pingpong" and len(timeline.indices) >= 3
    if baked:
        timeline, policy = bake_pingpong(timeline), "cycle"
    expansion = None
    if (opts.video_formats or opts.tiers) and not timeline.uniform:
        rates = _tick_rates(selection)
        expanded = expand_ticks(timeline, rates)
        if expanded is None:
            shown = ", ".join(sorted({rational(rate) for rate in rates if rate <= MAX_FPS}))
            raise ValueError(f"webm/packed transports play one constant frame rate, but these durations (from "
                             f"{min(timeline.durations)} to {max(timeline.durations)} ms) are not whole ticks of "
                             f"{shown} fps; package --formats png (the atlas keeps uneven durations), or retime "
                             "onto a tick grid (retime.py --ticks) so every frame lasts whole ticks")
        timeline, expansion = expanded
    input_rate = timeline.rate
    timeline, _ = cap_timeline(timeline, MAX_FPS)
    return _Clip(timeline, policy, events, impact, hold, extras, selection["summary"] if selection else None, baked,
                 timeline.rate != input_rate, input_rate, terminal, expansion)


def _load_unique(paths: Sequence[Path], indices: Iterable[int]) -> dict[int, Image.Image]:
    unique = sorted(set(indices))
    pixels = 0
    for index in unique:
        with Image.open(paths[index]) as image:
            pixels += image.size[0] * image.size[1]
    if pixels > DECODED_PIXEL_BUDGET:
        raise ValueError("decoded frame budget exceeds 128 million pixels; trim the clip or extract at lower "
                         "fps/resolution")
    return {index: raster.load_rgba(paths[index])[0] for index in unique}


def _geometry_inputs(opts: PackageOptions, frame_size: tuple[int, int],
                     registration: Mapping[str, Any] | None) -> tuple[tuple[int, int], tuple[float, float]]:
    block = registration or {}
    size: Sequence[float] = opts.source_size or tuple(block.get("sourceSize") or frame_size)
    anchor: Sequence[float] = opts.source_anchor or tuple(block.get("sourceAnchor") or (size[0] / 2, size[1]))
    if registration:
        for key, flag, given in (("sourceSize", "--source-size", opts.source_size),
                                 ("sourceAnchor", "--source-anchor", opts.source_anchor)):
            if given is not None and key in registration and \
                    any(abs(a - b) > 1e-6 for a, b in zip(given, registration[key], strict=False)):
                raise ValueError(f"{flag} {list(given)} conflicts with the registration {key} {registration[key]}")
    return (int(size[0]), int(size[1])), (float(anchor[0]), float(anchor[1]))


def _qa_status(checks: Sequence[Mapping[str, Any]]) -> str:
    graded = [str(c["status"]) for c in checks if c["status"] != "skipped"]
    return max(graded, key=QA_SEVERITY.__getitem__) if graded else "needs-visual-review"


def _atlas(prepared: Sequence[Image.Image], stage: Path, name: str) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    """PNG 兜底图集，每页每边小于 4096 像素（2.0 版式：最多 8 列，按行排）。"""
    width, height = prepared[0].size
    cols = min(8, max(1, 4096 // width))
    rows = max(1, 4096 // height)
    page_frames = cols * rows
    pages: list[dict[str, Any]] = []
    for start in range(0, len(prepared), page_frames):
        chunk = prepared[start:start + page_frames]
        actual_cols = min(cols, len(chunk))
        sheet = Image.new("RGBA", (width * actual_cols, height * math.ceil(len(chunk) / actual_cols)))
        for i, im in enumerate(chunk):
            sheet.paste(im, ((i % actual_cols) * width, (i // actual_cols) * height))
        path = stage / f"{name}-atlas-{len(pages):02d}.png"
        raster.save_png(sheet, path)
        pages.append({**digest(path), "firstFrame": start, "frameCount": len(chunk), "columns": actual_cols})
    return pages, (width, height)


class _Package(NamedTuple):
    """_build 的结果：写好的 animation.json 和 provenance.json 的内容。"""
    manifest: dict[str, Any]
    provenance: dict[str, Any]


def _build(opts: PackageOptions, progress: ProgressFn) -> _Package:
    source, output = opts.clean_dir, opts.out_dir
    paths = list_frames(source)
    progress("load", 0, len(paths), "frames, selection, registration and review")
    if not paths:
        raise ValueError("no PNG frames in clean-dir")
    if source.resolve() == output.resolve():
        raise ValueError("out-dir must differ from clean-dir")
    if os.path.lexists(output):
        raise ValueError("out-dir already exists; use a fresh destination to preserve accepted assets")
    if opts.video_formats or opts.tiers:
        caps = doctor()
        for fmt in sorted(opts.video_formats | ({"packed"} if opts.tiers else set())):
            if not caps.get(fmt):
                raise PackageError(f"{fmt} needs ffmpeg with {'libx264' if fmt == 'packed' else 'libvpx-vp9'}; "
                                   "use --formats png for offline fallback")
    frame_hash = _FrameHashes(paths)
    clip = _clip(opts, paths, frame_hash)
    timeline = clip.timeline
    registration = load_registration(opts.registration, opts.action_padding) if opts.registration else None
    sequence_hashes = [frame_hash(i) for i in timeline.indices]
    input_digest = frames_digest(sequence_hashes)
    review_block = None
    if opts.review is not None:
        bindings = {"inputDigest": input_digest}
        if clip.selection is not None:
            bindings = {"selection": clip.selection["sha256"], **bindings}
        if clip.tick_expansion is not None:  # a review of the authored (unexpanded) frame list still binds
            authored = [frame_hash(i) for i in clip.tick_expansion["authoredSourceIndices"]]
            bindings["authoredDigest"] = frames_digest(authored)
        review_block = load_review(opts.review, bindings)
    key, key_source, key_document = resolve_key(opts.key, opts.pipeline_meta, clean_dir=source,
                                                registration=opts.registration)

    images = _load_unique(paths, timeline.indices)
    progress("load", len(paths), len(paths), "frames, selection, registration and review")
    frame_size = next(iter(images.values())).size
    size, anchor = _geometry_inputs(opts, frame_size, registration)
    sequence = [images[i] for i in timeline.indices]
    prepared, geometry = prepare(sequence, size, anchor, opts.max_side, opts.crop_union, resampler=opts.resampler)
    progress("residue", None, None, f"key-residue gate on {len(sequence)} frames (key from {key_source})")
    design = None
    if opts.design is not None and key is not None:
        with Image.open(opts.design) as master:
            design = matte.design_palette(master)
    diagnostics = analyze(sequence, float(timeline.rate), clip.loop_policy != "oneshot", key=key, design=design)
    residue = diagnostics.get("keyResidue")
    if residue is not None and opts.design is not None:
        residue["design"] = _input_ref(opts.design, "design colours")
    checks = residue_checks(residue, opts.allow_key_residue)
    if residue is not None and any(c["status"] == "fail" for c in checks):
        frames_hit = sorted(set(residue["framesWithOpaqueKey"]) | set(residue["framesOverRingSpill"]))
        raise QualityGateError(
            f"key residue: {residue['opaqueKeyPx']} opaque key px, outer-ring spill "
            f"{residue['maxOuterRingSpillFraction']:.1%} (limit {RESIDUE_LIMITS['outerRingSpillFraction']:.0%}) "
            f"in clip frames {frames_hit[:12]}{' ...' if len(frames_hit) > 12 else ''}; look at those frames on a "
            "dark background: if no key-coloured edge shows, ship them with a recorded override "
            "(galley anim final --allow-key-residue); otherwise retake the clip")

    loop = clip.loop_policy != "oneshot"
    first_position: dict[int, int] = {}
    for position, index in enumerate(timeline.indices):
        first_position.setdefault(index, position)
    even: dict[int, Frame] = {i: np.asarray(prepared[p]) for i, p in first_position.items()}
    cw, ch = geometry["contentSize"]
    content: dict[int, Frame] = {i: np.ascontiguousarray(frame[:ch, :cw]) for i, frame in even.items()}
    tiers = [plan_tier(spec, geometry, timeline, opts.name, resampler=opts.resampler) for spec in opts.tiers]
    seam = raster.seam_report([even[i] for i in timeline.indices]) if loop and len(timeline.indices) > 1 else None
    checks += _clip_checks(diagnostics, seam, clip, registration, review_block)

    with core_files.staged_output(output) as stage:
        poster = stage / f"{opts.name}-poster.png"
        raster.save_png(prepared[0], poster)
        pages, cell = _atlas(prepared, stage, opts.name)
        transport = Transport(opts.name, timeline, even, content, loop, opts.video_formats, tuple(tiers),
                              opts.crf_webm, opts.crf_packed)
        media = encode(transport, stage, progress)
        encoded = [r for r in [media.get("webm"), media.get("packedAlpha"), *media.get("mobilePackedAlpha", [])] if r]
        checks += [{"id": f"full_decode_{record['file']}", "status": "pass", "value": record["frameCount"],
                    "threshold": record["frameCount"]} for record in encoded]
        input_refs = [_input_ref(paths[i], "frame") for i in sorted(images)]
        documents = [(opts.selection, "selection"), (opts.registration, "registration"), (opts.review, "review"),
                     (opts.pipeline_meta, "pipelineMeta"),
                     (key_document if key_source == "matte-report" else None, "matteReport")]
        input_refs += [_input_ref(p, role) for p, role in documents if p is not None]
        output_refs = [_file_ref(poster)] + [_file_ref(stage / page["file"]) for page in pages]
        output_refs += [_file_ref(stage / r["file"]) for r in encoded]
        qa = {
            "status": _qa_status(checks),
            "method": ("engine_export package: forge_matte.matte_qa key-residue gate on every packaged source frame "
                       f"(alpha <= {RESIDUE_ALPHA_FLOOR} cleared, D18; key from {key_source}, D17); body-bounds and "
                       "premultiplied seam diagnostics; selection, registration and review bound by sha256; forge_av "
                       "encoders verify packet counts and keyframes; every encoded file is decoded completely"),
            "notProven": list(PACKAGE_NOT_PROVEN),
            "checks": checks,
            "inputs": [{k: v for k, v in ref.items() if k != "role"} for ref in input_refs],
            "outputs": output_refs,
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
            **{k: v for k, v in diagnostics.items() if k != "status"},
            "allowKeyResidue": opts.allow_key_residue,
            "keySource": key_source,
        }
        if seam is not None:
            qa["seamReport"] = _rounded(seam)
        manifest = _manifest(opts, clip, geometry, registration, review_block, qa, pages, cell, poster, media,
                             [paths[i] for i in sorted(images)], [frame_hash(i) for i in sorted(images)])
        provenance = _provenance(opts, clip, registration, review_block, input_refs, input_digest, key, key_source,
                                 media, output)
        core_files.write_json(stage / PROVENANCE_FILE, provenance)
        core_files.write_json(stage / QA_FILE, qa)
        core_files.write_json(stage / MANIFEST_FILE, manifest)
        progress("publish", None, None, f"animation.json, QA {qa['status']}, review {manifest['reviewStatus']}")
    return _Package(manifest, provenance)


def build_package(options: PackageOptions, progress: ProgressFn | None = None) -> dict[str, Any]:
    """把帧打成一个新的包目录，返回写下的 animation.json 3.0 内容。

    严格的质检（背景色残留、挑帧结果或审阅过期、解码检查）在发布之前就抛异常，目标目录不会出现。
    ``progress`` 依次听到 load、residue、encode、publish 几个阶段。
    """
    return _build(options, progress or _no_progress).manifest


def package(options: PackageOptions, progress: ProgressFn | None = None) -> dict[str, Any]:
    """打包并返回摘要（上游 ``package`` 命令打印的那一行，D20）：包目录、animation.json 的路径、QA 和
    审阅状态、帧数、帧率、时长、背景色来源、inputDigest。打包本身同 ``build_package``。"""
    report = progress or _no_progress
    built = _build(options, report)
    manifest = built.manifest
    output = options.out_dir.resolve()
    summary: dict[str, Any] = {
        "output": str(output), "metadata": str(output / MANIFEST_FILE), "manifest": str(output / MANIFEST_FILE),
        "qa": str(output / QA_FILE), "provenance": str(output / PROVENANCE_FILE),
        "status": manifest["qa"]["status"], "reviewStatus": manifest["reviewStatus"],
        "frameCount": manifest["frameCount"], "fps": manifest["fpsRational"],
        "durationMs": sum(manifest["durationsMs"]), "keySource": manifest["qa"]["keySource"],
        "inputDigest": built.provenance["inputDigest"]}
    if "tickExpansion" in manifest:
        summary["tickExpansion"] = manifest["tickExpansion"]["rate"]
    report("done", None, None, f"package QA {summary['status']}, review {summary['reviewStatus']}")
    return summary


def _file_ref(path: Path) -> dict[str, Any]:
    """打包文件的 fileRef，相对于它所在的包目录（core_files.file_ref, D30）。"""
    return core_files.file_ref(path, path.parent)


def _rounded(report: Mapping[str, Any]) -> dict[str, Any]:
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in report.items()}


def _clip_checks(diagnostics: Mapping[str, Any], seam: Mapping[str, Any] | None, clip: _Clip,
                 registration: Mapping[str, Any] | None, review: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """包 QA 里的诊断、绑定和审阅项（残留门槛的项排在前面）。"""
    checks: list[dict[str, Any]] = [
        {"id": "blank_frames", "status": "warn" if diagnostics["blankFrames"] else "pass",
         "value": diagnostics["blankFrames"], "threshold": []},
        {"id": "edge_touch_frames", "status": "warn" if diagnostics["edgeTouchFrames"] else "pass",
         "value": diagnostics["edgeTouchFrames"], "threshold": []},
    ]
    if seam is not None:
        checks.append({"id": "loop_seam_over_p95", "value": round(seam["seam_over_p95"], 6),
                       "threshold": SEAM_TOLERANCE,
                       "status": "warn" if seam["seam_over_p95"] > SEAM_TOLERANCE else "pass"})
    checks.append({"id": "selection_hashes", "status": "pass" if clip.selection else "skipped",
                   "value": clip.selection["sha256"] if clip.selection else None, "threshold": None})
    checks.append({"id": "registration", "status": "pass" if registration else "skipped",
                   "value": registration["mode"] if registration else None, "threshold": None})
    checks.append({"id": "fps_cap", "status": "pass", "value": rational(clip.timeline.rate),
                   "threshold": rational(MAX_FPS)})
    if clip.tick_expansion is not None:
        expansion = clip.tick_expansion
        checks.append({"id": "tick_expansion", "status": "pass",
                       "value": {"rate": expansion["rate"], "authoredFrames": len(expansion["ticks"]),
                                 "frames": len(clip.timeline.indices)},
                       "threshold": {"edgeToleranceMs": TICK_EDGE_TOLERANCE_MS, "maxFps": rational(MAX_FPS)}})
    if review is None:
        checks.append({"id": "review_verdict", "status": "needs-visual-review", "value": None,
                       "threshold": "accepted"})
    else:
        checks.append({"id": "review_verdict", "status": "pass" if review["status"] == "accepted" else "warn",
                       "value": review["status"], "threshold": "accepted"})
    return checks


def _manifest(opts: PackageOptions, clip: _Clip, geometry: Mapping[str, Any], registration: Mapping[str, Any] | None,
              review: Mapping[str, Any] | None, qa: Mapping[str, Any], pages: list[dict[str, Any]],
              cell: tuple[int, int], poster: Path, media: Mapping[str, Any], inputs: Sequence[Path],
              input_hashes: Sequence[str]) -> dict[str, Any]:
    timeline = clip.timeline
    events = [{**event, "frame": timeline.frame_at(event["atMs"])} for event in clip.events]
    legacy_mode = geometry["registration"]
    block = dict(registration) if registration else {"mode": "fixed-envelope" if opts.crop_union else "preserved"}
    block["legacyMode"] = legacy_mode
    manifest: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION, "name": opts.name,
        **{k: v for k, v in geometry.items() if k != "registration"},
        "registration": block,
        "fps": float(timeline.rate),
        "fpsRational": rational(timeline.rate),
        "frameCount": len(timeline.indices), "durationSeconds": float(timeline.seconds),
        "loop": clip.loop_policy != "oneshot",
        "reviewStatus": review["status"] if review else "needs-visual-review",
        "hitEvents": [event for event in events if event["name"] == "hit"],
        "poster": digest(poster),
        "fallback": {"type": "png-atlas", "cellSize": list(cell), "pages": pages},
        **{key: media[key] for key in ("webm", "packedAlpha") if key in media},
        "qa": qa,
        "inputFrames": [{"file": p.name, "bytes": p.stat().st_size, "sha256": h}
                        for p, h in zip(inputs, input_hashes, strict=True)],
        "runtimeNotes": list(RUNTIME_NOTES),
        "sourceIndices": list(timeline.indices),
        "durationsMs": list(timeline.durations),
        "loopPolicy": clip.loop_policy,
        "events": events,
    }
    optional = {"impactMs": clip.impact_ms, "holdMs": clip.hold_ms, **clip.extras,
                "terminal": True if clip.terminal else None, "displayScale": opts.display_scale,
                "sampling": opts.sampling or ("nearest" if opts.pixel_art else "linear"),
                "pixelArt": opts.pixel_art, "bodyHeightPx": opts.body_height_px, "shadow": opts.shadow,
                "budgetClass": opts.budget_class}
    manifest.update({k: v for k, v in optional.items() if v is not None})
    if "mobilePackedAlpha" in media:
        manifest["mobilePackedAlpha"] = media["mobilePackedAlpha"]
    if clip.pingpong_baked:
        manifest["pingpongBaked"] = True
    if clip.tick_expansion is not None:
        manifest["tickExpansion"] = dict(clip.tick_expansion)
    if clip.capped:
        manifest["fpsCapped"], manifest["inputFps"] = True, rational(clip.input_rate)
    manifest.update({"provenanceFile": PROVENANCE_FILE, "artSource": opts.art_source,
                     "placeholder": opts.placeholder})
    return manifest


def _provenance(opts: PackageOptions, clip: _Clip, registration: Mapping[str, Any] | None,
                review: Mapping[str, Any] | None, input_refs: list[dict[str, Any]], input_digest: str,
                key: tuple[int, int, int] | None, key_source: str, media: Mapping[str, Any],
                output: Path) -> dict[str, Any]:
    params = {
        "name": opts.name, "formats": sorted(opts.formats), "maxSide": opts.max_side, "cropUnion": opts.crop_union,
        "fps": rational(opts.fps) if opts.fps else None, "loopPolicy": clip.loop_policy,
        "tiers": [tier_text(t) for t in opts.tiers], "resampler": opts.resampler,
        "pixelArt": opts.pixel_art, "key": list(key) if key else None, "keySource": key_source,
        "allowKeyResidue": opts.allow_key_residue, "crfWebm": opts.crf_webm, "crfPacked": opts.crf_packed,
        "sourceSize": list(opts.source_size) if opts.source_size else None,
        "sourceAnchor": list(opts.source_anchor) if opts.source_anchor else None,
        "actionPadding": list(opts.action_padding) if opts.action_padding else None,
        "tickExpansion": clip.tick_expansion["rate"] if clip.tick_expansion else None,
        "engineExport": ENGINE_EXPORT_VERSION,
    }
    record: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA, "tool": TOOL_NAME, "version": TOOL_VERSION, "params": params,
        "inputs": input_refs, "inputDigest": input_digest,
        "libraries": {"forge_core": raster.UPSTREAM_CORE_API, "forge_matte": matte.FORGE_MATTE_API_VERSION,
                      "forge_av": video.FORGE_AV_API_VERSION},
    }
    directory = relative_dir(opts.clean_dir, output)
    if directory is not None:
        record["inputDirectory"] = directory
    if media:
        info = video.ffmpeg_info()
        record["renderer"] = {"name": "ffmpeg", "version": info["version"] or "unknown"}
    if clip.selection:
        record["selection"] = clip.selection
    if registration:
        record["registration"] = dict(registration)
    if review:
        record["review"] = dict(review)
    return record


# --------------------------------------------------------------------------- verify

def evaluate_transport(reference: Sequence[Frame], decoded: Iterable[npt.ArrayLike], *, loop: bool,
                       label: str = "media") -> dict[str, Any]:
    """逐帧比较解码出的 RGBA 和无损参考。

    每帧：透明度的平均/p99/最大误差，参考透明（0）或不透明（255）处解码透明度的中位数，参考透明度 > 16
    处（和 32..223 的半透明边上）直通 RGB 的误差。整段：动态透明度（参考里在动的透明度解码后也要动），
    循环时还有解码后的接缝（raster.transition_mae 末帧 -> 首帧）对比相邻步的 95 分位，允许到
    ``SEAM_TOLERANCE`` 乘 max(1, 参考的比值)，所以只有编解码新加的接缝才不通过。返回指标和检查项。
    """
    limits = VERIFY_LIMITS
    stats: list[dict[str, Any]] = []
    ref_motion: list[float] = []
    dec_motion: list[float] = []
    ref_steps: list[float] = []
    dec_steps: list[float] = []
    first: tuple[Frame, Frame] | None = None
    previous: tuple[Frame, Frame] | None = None
    mismatch: list[int] | None = None
    count = 0
    for index, item in enumerate(decoded):
        count += 1
        if index >= len(reference) or mismatch is not None:
            continue
        ref = reference[index]
        frame: Frame = np.asarray(item)
        if frame.shape != ref.shape:
            mismatch = [int(frame.shape[1]), int(frame.shape[0])]
            continue
        ref_alpha, dec_alpha = ref[..., 3].astype(np.int16), frame[..., 3].astype(np.int16)
        delta = np.abs(ref_alpha - dec_alpha)
        zeros, whites = ref_alpha == 0, ref_alpha == 255
        visible, edge = ref_alpha > 16, (ref_alpha >= 32) & (ref_alpha <= 223)
        colour = np.abs(ref[..., :3].astype(np.int16) - frame[..., :3].astype(np.int16))
        stats.append({
            "alphaMAE": float(delta.mean()), "alphaP99": float(np.percentile(delta, 99)), "alphaMax": int(delta.max()),
            "transparentMedian": float(np.median(dec_alpha[zeros])) if zeros.any() else None,
            "opaqueMedian": float(np.median(dec_alpha[whites])) if whites.any() else None,
            "rgbMAE": float(colour[visible].mean()) if visible.any() else None,
            "edgeRgbMAE": float(colour[edge].mean()) if edge.any() else None,
        })
        if previous is not None:
            ref_motion.append(float(np.abs(ref_alpha - previous[0][..., 3].astype(np.int16)).mean()))
            dec_motion.append(float(np.abs(dec_alpha - previous[1][..., 3].astype(np.int16)).mean()))
            if loop:
                ref_steps.append(raster.transition_mae(previous[0], ref))
                dec_steps.append(raster.transition_mae(previous[1], frame))
        else:
            first = (ref, frame)
        previous = (ref, frame)
    expected = len(reference)
    checks: list[dict[str, Any]] = [{"id": f"{label}.frame_count", "status": "pass" if count == expected else "fail",
                                     "value": count, "threshold": expected}]
    if mismatch is not None:
        size = [int(reference[0].shape[1]), int(reference[0].shape[0])]
        checks.append({"id": f"{label}.frame_size", "status": "fail", "value": mismatch, "threshold": size})
        return {"metrics": {"frames": count}, "checks": checks}
    if not stats:
        return {"metrics": {"frames": count}, "checks": checks}

    def worst(key: str, pick: Callable[[list[Any]], Any] = max) -> Any:
        values = [s[key] for s in stats if s[key] is not None]
        return pick(values) if values else None

    metrics: dict[str, Any] = {
        "frames": count, "alphaMAE": worst("alphaMAE"), "alphaMAEMean": float(np.mean([s["alphaMAE"] for s in stats])),
        "alphaP99": worst("alphaP99"), "alphaMax": worst("alphaMax"),
        "transparentMedianMax": worst("transparentMedian"), "opaqueMedianMin": worst("opaqueMedian", min),
        "rgbMAE": worst("rgbMAE"), "edgeRgbMAE": worst("edgeRgbMAE"),
        "sourceAlphaMotionMax": max(ref_motion, default=0.0), "decodedAlphaMotionMax": max(dec_motion, default=0.0)}

    def gate(name: str, value: Any, threshold: float, ok: bool) -> dict[str, Any]:
        return {"id": f"{label}.{name}", "status": "skipped" if value is None else ("pass" if ok else "fail"),
                "value": None if value is None else round(float(value), 6), "threshold": threshold}

    checks += [
        gate("alpha_mae", metrics["alphaMAE"], limits["alphaMAE"], metrics["alphaMAE"] <= limits["alphaMAE"]),
        {"id": f"{label}.alpha_p99", "status": "pass", "value": metrics["alphaP99"], "threshold": None},
        {"id": f"{label}.alpha_max", "status": "pass", "value": metrics["alphaMax"], "threshold": None},
        gate("transparent_median", metrics["transparentMedianMax"], limits["transparentMedian"],
             metrics["transparentMedianMax"] is not None
             and metrics["transparentMedianMax"] <= limits["transparentMedian"]),
        gate("opaque_median", metrics["opaqueMedianMin"], limits["opaqueMedian"],
             metrics["opaqueMedianMin"] is not None and metrics["opaqueMedianMin"] >= limits["opaqueMedian"]),
        gate("rgb_mae", metrics["rgbMAE"], limits["rgbMAE"],
             metrics["rgbMAE"] is not None and metrics["rgbMAE"] <= limits["rgbMAE"]),
    ]
    moving = metrics["sourceAlphaMotionMax"] > limits["sourceAlphaMotion"]
    dynamic = not moving or metrics["decodedAlphaMotionMax"] > limits["decodedAlphaMotion"]
    checks.append({"id": f"{label}.dynamic_alpha", "status": "pass" if dynamic else "fail",
                   "value": {"source": round(metrics["sourceAlphaMotionMax"], 6),
                             "decoded": round(metrics["decodedAlphaMotionMax"], 6)},
                   "threshold": {"source": limits["sourceAlphaMotion"], "decoded": limits["decodedAlphaMotion"]}})
    if loop and ref_steps and first is not None and previous is not None and count == expected:
        ref_ratio = _seam_ratio(raster.transition_mae(previous[0], first[0]), ref_steps)
        dec_ratio = _seam_ratio(raster.transition_mae(previous[1], first[1]), dec_steps)
        limit = limits["seamTolerance"] * max(1.0, ref_ratio)
        metrics["seam"] = {"decodedSeamOverP95": round(dec_ratio, 6), "referenceSeamOverP95": round(ref_ratio, 6)}
        checks.append({"id": f"{label}.decoded_seam", "status": "pass" if dec_ratio <= limit else "fail",
                       "value": round(dec_ratio, 6), "threshold": round(limit, 6)})
        checks.append({"id": f"{label}.source_seam", "value": round(ref_ratio, 6), "threshold": limits["seamTolerance"],
                       "status": "warn" if ref_ratio > limits["seamTolerance"] else "pass"})
    return {"metrics": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()}, "checks": checks}


def _seam_ratio(seam: float, steps: Sequence[float]) -> float:
    return seam / max(float(np.percentile(steps, 95)), 1e-6)


def atlas_frames(package_dir: Path, manifest: Mapping[str, Any]) -> list[Frame]:
    """从 PNG 图集页切出打包的帧（encodedSize 的 RGBA），按片中顺序。"""
    fallback = manifest.get("fallback") or {}
    cell_w, cell_h = fallback.get("cellSize") or (0, 0)
    frames: list[Frame] = []
    for page in sorted(fallback.get("pages") or [], key=lambda p: p.get("firstFrame", 0)):
        if page.get("firstFrame") != len(frames):
            raise ValueError("atlas pages must cover the frames contiguously from frame 0")
        sheet: Frame = np.asarray(raster.load_rgba(package_dir / page["file"])[0])
        columns = page["columns"]
        for k in range(page["frameCount"]):
            row, col = divmod(k, columns)
            cell = sheet[row * cell_h:(row + 1) * cell_h, col * cell_w:(col + 1) * cell_w]
            if cell.shape[:2] != (cell_h, cell_w):
                raise ValueError(f"atlas page {page['file']} is too small for frame {len(frames)}")
            frames.append(np.ascontiguousarray(cell))
    if len(frames) != manifest.get("frameCount"):
        raise ValueError(f"atlas holds {len(frames)} frames, manifest frameCount is {manifest.get('frameCount')}")
    return frames


def package_media(manifest: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """包里每个文件的记录和角色：poster、atlas 页、webm、packed 和分档。"""
    records: list[tuple[str, Any]] = [("poster", manifest.get("poster"))]
    records += [("atlas", page) for page in (manifest.get("fallback") or {}).get("pages") or []]
    records += [(key, manifest.get(key)) for key in ("webm", "packedAlpha") if manifest.get(key)]
    records += [(f"tier:{tier.get('tier')}", tier) for tier in manifest.get("mobilePackedAlpha") or []]
    return [(role, record) for role, record in records if isinstance(record, dict)]


def manifest_fps(manifest: Mapping[str, Any]) -> Fraction:
    """清单的精确传输帧率：``fpsRational``（3.0）或 ``fps``。"""
    return parse_rate(manifest.get("fpsRational") or manifest.get("fps"), "manifest fps")


def _container_checks(path: Path, label: str, *, codec: str, size: Sequence[int], frames: int,
                      duration_ms: float, alpha_tag: bool) -> list[dict[str, Any]]:
    info = video.probe(path)
    measured = video.duration_ms(path)
    packets = video.packet_count(path)
    checks: list[dict[str, Any]] = [
        {"id": f"{label}.codec", "status": "pass" if info["codec"] == codec else "fail", "value": info["codec"],
         "threshold": codec},
        {"id": f"{label}.dimensions", "value": [info["width"], info["height"]], "threshold": list(size),
         "status": "pass" if [info["width"], info["height"]] == list(size) else "fail"},
        {"id": f"{label}.packets", "status": "pass" if packets == frames else "fail", "value": packets,
         "threshold": frames},
        {"id": f"{label}.timestamps_increasing", "status": "pass" if video.timestamps_increasing(path) else "fail",
         "value": None, "threshold": None},
        {"id": f"{label}.duration_ms", "value": round(measured, 3), "threshold": round(duration_ms, 3),
         "status": "pass" if abs(measured - duration_ms) <= VERIFY_LIMITS["durationToleranceMs"] else "fail"},
    ]
    if alpha_tag:
        checks.append({"id": f"{label}.vp9_alpha_mode", "status": "pass" if info["vp9_alpha"] else "fail",
                       "value": info["alpha_mode"], "threshold": True})
    else:
        moov = video.moov_before_mdat(path)
        checks.append({"id": f"{label}.moov_before_mdat", "status": "pass" if moov else "fail", "value": moov,
                       "threshold": True})
    return checks


def verify_package(package_dir: Path, progress: ProgressFn = _no_progress) -> dict[str, Any]:
    """把包里每个编码传输完整解码，和图集对比，返回报告（不写盘）。

    返回 qaEnvelope（``video2dsprite.verify.v1``），按 sha256 绑定 animation.json、图集和封面（inputs）与
    编码文件（outputs）。门槛不通过时 status 是 fail；包本身不可用时抛 ValueError。``progress`` 每个传输
    听到一次 ``decode`` 阶段。
    """
    manifest_path = package_dir / MANIFEST_FILE
    manifest = _read_object(manifest_path, "animation.json")
    if manifest.get("schemaVersion") not in ("2.0", "3.0"):
        raise ValueError("verify reads animation.json schemaVersion 3.0 (or 2.0)")
    media = package_media(manifest)
    checks: list[dict[str, Any]] = []
    stale = []
    for _, record in media:
        path = package_dir / str(record.get("file", ""))
        if not path.is_file() or core_files.sha256_file(path) != record.get("sha256"):
            stale.append(record.get("file"))
    checks.append({"id": "files_match_manifest", "status": "fail" if stale else "pass", "value": stale,
                   "threshold": []})
    encoded = [(role, record) for role, record in media if role not in ("poster", "atlas")]
    if not encoded:
        raise ValueError("verify needs an encoded transport; package with --formats webm and/or packed or --tiers")
    transports = {}
    if not stale:
        reference = atlas_frames(package_dir, manifest)
        count = manifest["frameCount"]
        fps = manifest_fps(manifest)
        duration = float(Fraction(count) / fps * 1000)
        loop = manifest.get("loop") is True
        for number, (role, record) in enumerate(encoded):
            progress("decode", number, len(encoded), f"{role} {record['file']}")
            path = package_dir / record["file"]
            decoded: Iterator[Frame]
            if role == "webm":
                frames_ref, frame_count, expected_ms = reference, count, duration
                decoded = video.iter_rgba(path, alpha="auto")  # an opaque stream must fail, not raise
                container = _container_checks(path, "webm", codec="vp9", size=manifest["encodedSize"],
                                              frames=frame_count, duration_ms=expected_ms, alpha_tag=True)
            else:
                geometry = {**record, "halfWidth": record.get("halfWidth", record["width"]),
                            "halfHeight": record.get("halfHeight", record["height"])}
                if role == "packedAlpha":
                    width, height = record["width"], record["height"]
                    frames_ref, frame_count, expected_ms = [f[:height, :width] for f in reference], count, duration
                else:
                    width, height = record["sourceWidth"], record["sourceHeight"]
                    content = {i: f[:height, :width] for i, f in enumerate(reference)}
                    frames_ref = tier_frames(content, range(count), record)
                    frame_count = len(frames_ref)
                    expected_ms = float(Fraction(frame_count) / parse_rate(record["fps"], "tier fps") * 1000)
                decoded = (video.unpack_packed_alpha(frame, geometry)
                           for frame in video.iter_rgba(path, alpha="off"))
                container = _container_checks(path, role, codec="h264",
                                              size=[2 * geometry["halfWidth"], geometry["halfHeight"]],
                                              frames=frame_count, duration_ms=expected_ms, alpha_tag=False)
            result = evaluate_transport(frames_ref, decoded, loop=loop, label=role)
            transports[role] = {"file": record["file"], **result["metrics"]}
            checks += container + result["checks"]
        progress("decode", len(encoded), len(encoded), "every transport decoded and compared with the atlas")
    status = "fail" if any(c["status"] == "fail" for c in checks) else \
        ("warn" if any(c["status"] == "warn" for c in checks) else "pass")
    manifest_ref = _file_ref(manifest_path)
    inputs = [manifest_ref] + [_file_ref(package_dir / record["file"]) for role, record in media
                               if role in ("poster", "atlas") and (package_dir / record["file"]).is_file()]
    outputs = [_file_ref(package_dir / record["file"]) for _, record in encoded
               if (package_dir / record["file"]).is_file()]
    return {
        "schema": VERIFY_SCHEMA, "status": status,
        "method": ("engine_export verify: full ffmpeg decode of every encoded file (WebM alpha through "
                   "libvpx-vp9, packed halves recombined from the red channel) compared frame by frame with the "
                   "lossless PNG atlas; ffprobe codec, dimensions, packets, decode timestamps, duration, "
                   "faststart and VP9 alpha tag"),
        "notProven": list(VERIFY_NOT_PROVEN),
        "checks": checks, "inputs": inputs, "outputs": outputs,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "manifestSha256": manifest_ref["sha256"], "transports": transports, "thresholds": dict(VERIFY_LIMITS),
    }


def verify(package_dir: str | os.PathLike[str], *, report: str | os.PathLike[str] | None = None,
           progress: ProgressFn | None = None) -> dict[str, Any]:
    """解码校验一个包，全部门槛通过才写报告（默认 ``<包>/verify-qa.json``），返回摘要（D26）。

    报告文件已存在时抛 ValueError；有门槛不通过时抛 QualityGateError、什么也不写，所以发布出去的报告
    从不会是 fail。摘要：``output``/``metadata``/``report``（报告路径）、``manifest``、``status``、
    ``checks``（检查项个数）、``transports``（排好序的传输名）。
    """
    folder = Path(package_dir)
    report_path = Path(report) if report else folder / VERIFY_FILE
    hear = progress or _no_progress
    if os.path.lexists(report_path):
        raise ValueError(f"report already exists: {report_path.name}; verify writes a new file")
    result = verify_package(folder, hear)
    failed = [c for c in result["checks"] if c["status"] == "fail"]
    if failed:
        details = "; ".join(f"{c['id']} {c['value']} (limit {c['threshold']})" for c in failed[:8])
        raise QualityGateError(f"verify failed {len(failed)} check(s): {details}; nothing was written")
    stage = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    try:
        core_files.write_json(stage, result)
        core_files.publish_file_no_replace(stage, report_path)
    finally:
        stage.unlink(missing_ok=True)
    written = str(report_path.resolve())
    hear("done", None, None, f"verify {result['status']}")
    return {"output": written, "metadata": written, "report": written,
            "manifest": str((folder / MANIFEST_FILE).resolve()), "status": result["status"],
            "checks": len(result["checks"]), "transports": sorted(result["transports"])}


# --------------------------------------------------------------------------- review (in place)

REVIEW_NOTE = ("review verdict recorded in place by engine_export.py review: animation.json reviewStatus, the "
               "QA review_verdict check and status, provenance.json; every packaged media file was re-hashed "
               "unchanged, so this decode report still describes them")


def _replace_json(path: Path, data: Any) -> None:
    """原子地改写包里的一个文档（先写在旁边，再 core_files.replace_file）。"""
    core_files.write_json(path, data, no_clobber=False)


def _verify_describes_media(package_dir: Path, report: Mapping[str, Any]) -> bool:
    """True when every file a verify report judged besides animation.json (poster, atlas, encoded files) still
    has the sha256 the report recorded, so its decode results describe the package's media as they are."""
    refs = [item for item in list(report.get("inputs") or []) + list(report.get("outputs") or [])
            if isinstance(item, dict) and item.get("path") != MANIFEST_FILE]
    if not refs:
        return False
    for item in refs:
        path = package_dir / str(item.get("path", ""))
        if not path.is_file() or core_files.sha256_file(path) != item.get("sha256"):
            return False
    return True


def _rebind_verify(package_dir: Path, manifest_path: Path, previous_sha: str | None) -> tuple[str | None, bool]:
    """审阅改写清单后，把 verify-qa.json 绑定到现在的 animation.json。

    报告原来绑定的是 ``previous_sha``（这次审阅替换掉的清单），或者不知道（中断后重试）而它判过的每个
    媒体文件都没变时才重新绑定。返回（报告路径或 None，是否改写了）；描述别的媒体的报告不动（None）。
    """
    verify_path = package_dir / VERIFY_FILE
    if not verify_path.is_file():
        return None, False
    report = _read_object(verify_path, VERIFY_FILE)
    new_ref = _file_ref(manifest_path)
    bound = report.get("manifestSha256")
    if bound == new_ref["sha256"]:
        return str(verify_path.resolve()), False
    if not ((previous_sha and bound == previous_sha) or _verify_describes_media(package_dir, report)):
        return None, False
    report = dict(report)
    report["inputs"] = [new_ref if item.get("path") == MANIFEST_FILE else item for item in report.get("inputs", [])]
    report["manifestSha256"] = new_ref["sha256"]
    report["manifestUpdates"] = [*(report.get("manifestUpdates") or []),
                                 {"at": core_files.utc_timestamp(), "previousSha256": bound,
                                  "sha256": new_ref["sha256"], "reason": REVIEW_NOTE}]
    _replace_json(verify_path, report)
    return str(verify_path.resolve()), True


def review(package_dir: str | os.PathLike[str], verdict: str | os.PathLike[str]) -> dict[str, Any]:
    """在已有的包里记一条 review_verdict.v1，不重新编码，返回摘要。

    结论必须绑定到包里的东西：``reviewedSha256`` 是包的 inputDigest（provenance.json）或切它用的挑帧结果的
    sha256；``fail_regenerate`` 和过期的结论照打包时一样拒绝。每个媒体文件（封面、图集、webm、packed、
    分档）必须和清单的 sha256 一致。依次改写 provenance.json、animation-qa.json 和 animation.json
    （reviewStatus、qa）；之后把 verify-qa.json 重新绑定到新的 animation.json（它的解码结果描述的是没变的
    媒体文件），并在 manifestUpdates 里记一笔。同一结论再记一次什么也不改，除非 verify-qa.json 还绑着旧
    清单（审阅在写完 animation.json 后中断了），所以重试总会收敛。摘要：``output``、``metadata``/
    ``manifest``、``reviewStatus``、``boundTo``、``status``、``changed``，有报告时加 ``verify``。
    """
    folder = Path(package_dir)
    verdict_path = Path(verdict)
    manifest_path = folder / MANIFEST_FILE
    manifest = _read_object(manifest_path, "animation.json")
    if manifest.get("schemaVersion") != SCHEMA_VERSION:
        raise ValueError(f"review records a verdict in an animation.json {SCHEMA_VERSION} package; repackage this one")
    provenance = _read_object(folder / PROVENANCE_FILE, "provenance.json")
    qa_file = folder / QA_FILE
    qa_doc = _read_object(qa_file, "animation-qa.json") if qa_file.is_file() else None
    stale = [record.get("file") for _, record in package_media(manifest)
             if not (folder / str(record.get("file", ""))).is_file()
             or core_files.sha256_file(folder / str(record["file"])) != record.get("sha256")]
    if stale:
        raise ValueError(f"the package changed since it was made ({', '.join(map(str, stale[:6]))}); repackage it")
    digest_value = provenance.get("inputDigest")
    if not isinstance(digest_value, str) or not _SHA256.fullmatch(digest_value):
        raise ValueError("provenance.json has no inputDigest to bind a review to")
    bindings = {"inputDigest": digest_value}
    selection = provenance["selection"] if isinstance(provenance.get("selection"), dict) else None
    if selection and isinstance(selection.get("sha256"), str):
        bindings = {"selection": selection["sha256"], **bindings}
    verdict_block = load_review(verdict_path, bindings)
    previous = provenance["review"] if isinstance(provenance.get("review"), dict) else None
    summary: dict[str, Any] = {"output": str(folder.resolve()), "metadata": str(manifest_path.resolve()),
                               "manifest": str(manifest_path.resolve()), "reviewStatus": verdict_block["status"],
                               "boundTo": verdict_block["boundTo"]}
    if previous and previous.get("sha256") == verdict_block["sha256"] \
            and manifest.get("reviewStatus") == verdict_block["status"]:
        # provenance.json and animation-qa.json are written before animation.json, so only verify-qa.json can lag
        verify_report, rebound = _rebind_verify(folder, manifest_path, None)
        if verify_report:
            summary["verify"] = verify_report
        return {**summary, "status": manifest["qa"]["status"], "changed": rebound}
    ref = _input_ref(verdict_path, "review")
    history = [item for item in provenance.get("reviewHistory") or [] if isinstance(item, dict)]
    # every verdict this package recorded, including one an interrupted review wrote into provenance.json only
    verdicts = {item.get("sha256") for item in history} | ({previous.get("sha256")} if previous else set())
    verdicts.discard(None)
    qa = dict(manifest["qa"])
    checks = [dict(check) for check in qa.get("checks", []) if check.get("id") != "review_verdict"]
    checks.append({"id": "review_verdict", "status": "pass" if verdict_block["status"] == "accepted" else "warn",
                   "value": verdict_block["status"], "threshold": "accepted"})
    qa["checks"] = checks
    qa["status"] = _qa_status(checks)
    qa["inputs"] = [item for item in qa.get("inputs", []) if item.get("sha256") not in verdicts
                    and item.get("sha256") != ref["sha256"]] + [{k: v for k, v in ref.items() if k != "role"}]
    provenance = dict(provenance)
    provenance["inputs"] = [item for item in provenance.get("inputs", []) if item.get("role") != "review"] + [ref]
    provenance["review"] = dict(verdict_block)
    last = history[-1] if history else {}
    if not (last.get("sha256") == verdict_block["sha256"] and last.get("status") == verdict_block["status"]
            and last.get("previousStatus") == manifest.get("reviewStatus")):   # not the retry of an interrupted review
        history.append({"at": core_files.utc_timestamp(), "tool": f"{TOOL_NAME} review",
                        "status": verdict_block["status"], "sha256": verdict_block["sha256"],
                        "previousStatus": manifest.get("reviewStatus")})
    provenance["reviewHistory"] = history
    old_manifest_sha = core_files.sha256_file(manifest_path)
    manifest = dict(manifest)
    manifest["reviewStatus"] = verdict_block["status"]
    manifest["qa"] = qa
    # animation.json is written last: until it says the new reviewStatus, a retry redoes every step
    _replace_json(folder / PROVENANCE_FILE, provenance)
    if qa_doc is not None:
        _replace_json(qa_file, qa)
    _replace_json(manifest_path, manifest)
    verify_report, _ = _rebind_verify(folder, manifest_path, old_manifest_sha)
    if verify_report:
        summary["verify"] = verify_report
    return {**summary, "status": qa["status"], "changed": True}
