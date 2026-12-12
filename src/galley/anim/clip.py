"""视频抠成帧：把生成的（或现成的）视频解码、色键抠图、等距抽帧，变成动画用的透明帧。

只做确定性的本机处理，不调任何模型。每一步是一个库函数（以后 `galley anim ...` 命令调它们）：

- `key_plan`：出视频之前，按定稿图挑抠图底色（品红、绿、蓝），给出写进视频提示词的背景句，
  并列出用这个底色时视频软边抠图仍会抠掉的设计色。
- `triage`：原始视频体检：尺寸、有理帧率、帧数、音轨、主体碰边的帧、背景色偏移，外加一张缩略总览图。
- `extract`：用 ffmpeg 解出 `frame_000000.png` 起的帧（从 0 数）。
- `clean`：色键抠图（默认软边），写 `clean_0000.png` 起的帧和 `matte-report.json`。
- `sample`：按帧数等距抽几套帧，整段共用一个缩放和平移（fixed envelope），写精灵图、条图、网格和预览 GIF。
- `process`：extract + clean + sample 一步做完，另写 `pipeline-meta.json`。

写文件的函数都要求一个新的输出目录：先在旁边的暂存目录里做，做完、质检过了才整体发布，失败什么也不留。
抠图默认是软边（soft matte）加清除被围住的背景色空洞、自动内部去溢色和透明度迟滞；
`MatteOptions(matte="binary", despill_mode="off")` 逐字节复刻上游旧版（cfed170）的抠图。
帧的解码、估色和抠图最多用 4 个线程（`workers`），输出字节和线程数无关。

阈值都是上游拿实测视频调出来的，不要改；行内注释里的 D20、B05、report v2 之类是上游的决策和报告编号。
写盘的报告（matte-report.json、raw-triage.json、pipeline-meta.json）格式和上游一致，`tool.name`
仍写上游的 `video2dsprite.py <子命令>`。

上游：video2dsprite/scripts/video2dsprite.py（agent-sprite-forge 0.7.0）。
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import shutil
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple, overload

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from galley.anim import matte as fm
from galley.anim import video as fa
from galley.core import files
from galley.core.files import StrPath
from galley.image import raster

U8 = NDArray[np.uint8]
F32 = NDArray[np.float32]
Mask = NDArray[np.bool_]
Array = NDArray[Any]
Log = Callable[[str], None]

TOOL_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
RAW_DIR, CLEAN_DIR = "frames-raw", "frames-clean"
PIPELINE_META, MATTE_REPORT = "pipeline-meta.json", "matte-report.json"
TRIAGE_REPORT, TRIAGE_SHEET = "raw-triage.json", "triage-sheet.png"
MATTE_REPORT_SCHEMA = "video2dsprite.matte_report.v1"
TRIAGE_SCHEMA = "video2dsprite.raw_triage.v1"
PROFILE_SCHEMA = "video2dsprite.character_profile.v1"

MATTES = ("soft", "dominance", "binary")
KEY_MODES = ("auto", "always", "magenta", "none")
POCKET_MODES = ("auto", "remove", "keep")
TEMPORAL_MODES = ("auto", "off", "alpha")
DECODERS = ("default", "libvpx-vp9")
ANCHORS = ("feet", "center")
REGISTRATIONS = ("fixed", "legacy-per-frame")

RING_SPILL_MAX = 0.01          # residue gate: outer-ring key share (report v2 P0-3; Forge cfed170 measured 0.70)
FLIPS_REFERENCE = 5.7          # sprite-gen default on the Ryo clip (report v2 table 4-B); one clip, so warn only
HYSTERESIS_BAND = (0.4, 0.6)
HYSTERESIS_MAX_STEP = 0.25
MAX_ERODE = 16
BORDER_MIN_PX = 4              # triage: subject pixels on the ring that flag a frame (Dusk qa-review-raw.py: > 3)
TRIAGE_THUMBS = 12
KEY_PLAN_CANDIDATES = ("magenta", "green", "blue")
KEY_WORKERS_MAX = 4               # threads that decode, estimate and matte frames (workers)
PARALLEL_MATTE_BUDGET_MPX = 8.0   # frame megapixels matted at once: soft_matte peaks near 112 MB per megapixel

_HEX = re.compile(r"^#?([0-9a-f]{6})$")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sample_indices(n_total: int, n_want: int) -> list[int]:
    """从 `n_total` 帧里等距取 `n_want` 个帧号（首尾都取）；要的不少于总数时全取。"""
    if n_total <= 0:
        return []
    if n_want >= n_total:
        return list(range(n_total))
    if n_want == 1:
        return [0]
    return [round(i * (n_total - 1) / (n_want - 1)) for i in range(n_want)]


def _round_key(values: Iterable[Any]) -> list[int]:
    """Whole-number RGB (half-up) for keyColor fields; forge_matte reports float keys."""
    return [math.floor(float(v) + 0.5) for v in values]


def _hex(rgb: Iterable[Any]) -> str:
    return "#" + "".join(f"{v:02x}" for v in _round_key(rgb))


def _short_list(values: Sequence[int], limit: int = 8) -> str:
    shown = ", ".join(str(v) for v in values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def _load_pixels(path: Path) -> tuple[U8, dict[str, Any]]:
    """A writable 8-bit straight RGBA array plus forge_core provenance (sha256, mode, conversion)."""
    image, info = raster.load_rgba(path)
    return np.array(image, dtype=np.uint8), info


class _FrameSequence(Sequence[U8]):
    """Frames on disk, read on demand: clip-level rules sample a clip without holding all of it."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    @overload
    def __getitem__(self, index: int) -> U8: ...

    @overload
    def __getitem__(self, index: slice) -> list[U8]: ...

    def __getitem__(self, index: int | slice) -> U8 | list[U8]:
        if isinstance(index, slice):
            return [_load_pixels(path)[0] for path in self.paths[index]]
        return _load_pixels(self.paths[index])[0]


class FrameInputError(RuntimeError):
    """帧输入不能用：目录里没有帧，或视频一帧也没解出来。"""


def frame_workers(requested: int | None, size: tuple[int, int], count: int) -> int:
    """逐帧处理用几个线程：`requested`（0 或 None 表示 min(4, CPU 数)），不超过帧数，
    同时抠图的帧加起来不超过 PARALLEL_MATTE_BUDGET_MPX 百万像素（4K 帧一次只抠一张）。"""
    cap = requested if requested else min(KEY_WORKERS_MAX, os.cpu_count() or 1)
    megapixels = max(size[0] * size[1] / 1e6, 1e-6)
    return max(1, min(int(cap), int(PARALLEL_MATTE_BUDGET_MPX // megapixels), count))


def ordered_map[T, R](function: Callable[[T], R], items: Sequence[T], workers: int) -> Generator[R]:
    """按顺序给出每个 item 的 `function(item)`，最多 `workers` 个线程同时算。

    逐帧的活（PNG 解码、估背景色、抠图、清空洞）互不相干，numpy 会释放 GIL，所以多线程的结果和单线程
    逐字节相同，四核上约快 3 倍。最多 2 x `workers` 个结果排队；出错时在调用方抛出，没开始的取消。
    """
    if workers <= 1 or len(items) <= 1:
        for item in items:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="video2dsprite") as pool:
        iterator = iter(items)
        pending = deque(pool.submit(function, item) for item in islice(iterator, 2 * workers))
        try:
            while pending:
                result = pending.popleft().result()
                for item in islice(iterator, 1):
                    pending.append(pool.submit(function, item))
                yield result
        finally:
            for future in pending:
                future.cancel()


def _frame_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


# --------------------------------------------------------------------------- extraction

def extract_frames(video: StrPath, out_dir: StrPath, fps: float | str = 0.0, start: float = 0.0,
                   duration: float | None = None, decoder: str = "default", *,
                   alpha: str = "auto") -> list[Path]:
    """把 `video` 解成 `out_dir/frame_000000.png` 起的帧（从 0 数，六位编号），直接写进 `out_dir`。

    `fps` 为 0 时保留每个源帧和它自己的时序，否则是数字或 "分子/分母"。`start` / `duration` 只留
    [start, start + duration) 秒内的帧（在输入端跳）。`alpha` 为 auto 时用 libvpx 解 WebM 的透明度；
    `decoder="libvpx-vp9"` 是上游旧版的写法，等同 auto。`out_dir` 里上次留下的帧先删掉。
    """
    video, out_dir = Path(video), Path(out_dir)
    if not video.is_file():
        raise FileNotFoundError(video)
    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {', '.join(DECODERS)}")
    if decoder == "libvpx-vp9" and alpha == "off":
        raise ValueError("--decoder libvpx-vp9 keeps alpha; it cannot be combined with --alpha off")
    _ensure_dir(out_dir)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    return fa.extract_frames(video, out_dir, fps=fps, start=start, duration=duration, alpha=alpha)


# --------------------------------------------------------------------------- legacy keyer

def chroma_key_rgba(im: Image.Image, dist: float = 55.0, despill: float = 0.0) -> Image.Image:
    """上游旧版（cfed170）的视频抠图（`matte="binary"`），即 matte.legacy_border_flood_key，逐位相同。

    偏品红、且 4 连通到画布边的像素变透明；被围住的背景色空洞保持不透明（`pockets="remove"` 才清）。
    `despill`（0..1）修正第一圈可见像素。
    """
    return fm.legacy_border_flood_key(im, dist, despill)


# --------------------------------------------------------------------------- registration

def content_bbox(im: Image.Image, alpha_min: int = 32) -> tuple[int, int, int, int] | None:
    """透明度大于 `alpha_min` 的像素的外框 (x0, y0, x1, y1)；没有时 None。"""
    arr = np.array(im.convert("RGBA"))
    mask = arr[:, :, 3] > alpha_min
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def normalize_sprite(
    im: Image.Image,
    cell: int = 128,
    body_height: int = 100,
    foot_y: int = 118,
    anchor: str = "feet",
) -> Image.Image:
    """旧的逐帧对位（`registration="legacy-per-frame"`）：每帧单独缩放到 `body_height` 高，放进格子。

    每帧缩放不同，会改变身体比例、抹掉蹲起这类动作；默认的 `fixed_envelope` 没有这个问题。
    """
    bb = content_bbox(im)
    canvas = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
    if not bb:
        return canvas
    crop = im.crop(bb)
    cw, ch = crop.size
    if ch <= 0 or cw <= 0:
        return canvas
    scale = body_height / float(ch)
    nw = max(1, round(cw * scale))
    nh = max(1, round(ch * scale))
    if nw > cell - 4:
        scale = (cell - 4) / float(cw)
        nw = max(1, round(cw * scale))
        nh = max(1, round(ch * scale))
    if nh > cell - 4:
        scale = (cell - 4) / float(ch)
        nw = max(1, round(cw * scale))
        nh = max(1, round(ch * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    if anchor == "center":
        x = (cell - nw) // 2
        y = (cell - nh) // 2
    else:
        x = (cell - nw) // 2
        y = max(foot_y - nh, 0)
        if y + nh > cell:
            y = max(0, cell - nh)
    canvas.paste(resized, (x, y))
    return canvas


def fixed_envelope(sprites: Sequence[Image.Image], cell: int, body_height: int,
                   foot_y: int, anchor: str) -> tuple[list[Image.Image], dict[str, Any]]:
    """整段只用一个缩放和平移（取所有帧的外框并集），动作原样保留。返回格子图和对位信息。"""
    if not sprites or cell < 4 or body_height < 1 or not 0 <= foot_y <= cell:
        raise ValueError("invalid frames, cell size, body height or foot line")
    size = sprites[0].size
    if any(im.size != size for im in sprites):
        raise ValueError("all frames must use one source canvas")
    boxes = [bb for im in sprites if (bb := im.getchannel("A").getbbox())]
    if not boxes:
        raise ValueError("all frames are empty")
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
           max(b[2] for b in boxes), max(b[3] for b in boxes))
    bw, bh = box[2] - box[0], box[3] - box[1]
    available_h = cell - 4 if anchor == "center" else min(cell - 4, foot_y)
    if available_h < 1:
        raise ValueError("foot-y leaves no space for the sprite")
    scale = min(body_height / bh, (cell - 4) / bw, available_h / bh)
    nw, nh = max(1, round(bw * scale)), max(1, round(bh * scale))
    x, y = (cell - nw) // 2, ((cell - nh) // 2 if anchor == "center" else foot_y - nh)
    frames = []
    for im in sprites:
        out = Image.new("RGBA", (cell, cell))
        # The shared crop retains deliberate changes in pose/height/contact.
        out.paste(im.crop(box).resize((nw, nh), Image.Resampling.LANCZOS), (x, y))
        frames.append(out)
    return frames, {"mode": "fixed-envelope", "sourceSize": list(size),
                    "unionRect": list(box), "scaleXY": [nw / bw, nh / bh],
                    "outputOffset": [x, y], "outputSize": [cell, cell]}


# --------------------------------------------------------------------------- matte settings

def _normalise_key(value: Any) -> str:
    """``auto``, a declared key name or ``#rrggbb`` (lower case); an RGB triple becomes ``#rrggbb``."""
    if isinstance(value, (list, tuple)):
        if len(value) != 3 or not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255
                                      for v in value):
            raise ValueError(f"an RGB key needs three whole numbers 0..255, got {value!r}")
        return "#" + "".join(f"{v:02x}" for v in value)
    text = str(value).strip().lower()
    if text == "auto" or text in fm.DECLARED_KEYS:
        return text
    match = _HEX.match(text)
    if not match:
        raise ValueError(f"unknown key {value!r}; use auto, magenta, green, blue or #rrggbb")
    return "#" + match.group(1)


@dataclass(frozen=True)
class MatteSettings:
    """`clean` 和 `process` 抠一段视频时最终用的设置（已经合并了角色抠图档案）。

    字段含义见上游 references/matte.md；`MatteOptions` 经 `matte_settings` 解析成它。
    """

    matte: str = "soft"
    key: str = "auto"
    key_mode: str = "auto"
    despill_mode: str = "auto"
    despill_radius: int = 1
    pockets: str = "auto"
    erode: int = 0
    unmix: bool | None = None
    protect_colors: tuple[str, ...] = ()
    protect_tol: float = 0.03
    temporal: str = "auto"
    local_background: int = 0
    params: dict[str, Any] | None = None
    dist: float = 55.0
    despill: float = 0.0
    strict: bool = False

    @classmethod
    def legacy(cls, dist: float = 55.0, key_mode: str = "auto", despill: float = 0.0) -> MatteSettings:
        """上游旧版（cfed170）的抠图：二值边框泛洪，加它的第一圈去溢色强度，别的都不做。"""
        return cls(matte="binary", key="magenta", key_mode=key_mode, despill_mode="off", pockets="keep",
                   temporal="off", dist=dist, despill=despill)

    @property
    def remove_pockets(self) -> bool:
        return self.pockets == "remove" or (self.pockets == "auto" and self.matte != "binary")

    @property
    def use_unmix(self) -> bool:
        return self.matte == "soft" if self.unmix is None else self.unmix

    @property
    def use_temporal(self) -> bool:
        """auto: the alpha hysteresis for soft and dominance alpha; binary alpha has no in-band values."""
        return self.temporal == "alpha" or (self.temporal == "auto" and self.matte != "binary")

    def validate(self) -> None:
        """检查设置自洽；不合法时抛 ValueError。"""
        for name, value, allowed in (("matte", self.matte, MATTES), ("key mode", self.key_mode, KEY_MODES),
                                     ("despill mode", self.despill_mode, fm.DESPILL_MODES),
                                     ("pockets", self.pockets, POCKET_MODES),
                                     ("temporal stability", self.temporal, TEMPORAL_MODES)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
        if _normalise_key(self.key) != self.key:
            raise ValueError(f"key {self.key!r} is not normalised; use auto, a key name or #rrggbb")
        if self.key_mode == "magenta" and self.key not in ("auto", "magenta"):
            raise ValueError("--key-mode magenta is the old spelling of 'always key magenta'; "
                             "use --key-mode always with another --key")
        if self.matte == "binary" and self.key not in ("auto", "magenta"):
            raise ValueError("--matte binary is the cfed170 magenta keyer; use --matte soft or "
                             "dominance for green, blue or #rrggbb keys")
        if self.unmix and self.matte != "soft":
            raise ValueError("--unmix belongs to the soft matte; the dominance alpha is a ramp, not a "
                             "coverage estimate, and binary alpha has nothing to un-mix")
        if self.local_background and self.matte != "soft":
            raise ValueError("--local-background belongs to the soft matte")
        if self.params is not None:
            if self.matte != "soft":
                raise ValueError("matte profile params are soft-matte KeyParams; the profile's mode is "
                                 f"{self.matte}")
            unknown = sorted(set(self.params) - set(fm.KeyParams().to_dict()))
            if unknown:
                raise ValueError(f"unknown KeyParams field(s) in the matte profile: {', '.join(unknown)}")
            fm.KeyParams(**{**fm.KeyParams().to_dict(), **self.params})
        if not (math.isfinite(self.despill) and 0 <= self.despill <= 1):
            raise ValueError("despill must be between 0 and 1")
        if not (math.isfinite(self.dist) and self.dist >= 0):
            raise ValueError("dist must be a finite distance >= 0")
        sizes: tuple[tuple[str, object, int], ...] = (
            ("despill radius", self.despill_radius, 64), ("erode", self.erode, MAX_ERODE),
            ("local background", self.local_background, 64))
        for label, size, limit in sizes:
            if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= limit:
                raise ValueError(f"{label} must be a whole number from 0 to {limit} px, got {size!r}")
        if not (math.isfinite(self.protect_tol) and self.protect_tol > 0):
            raise ValueError("protect tolerance must be a positive OKLab distance")
        if self.protect_colors:
            fm.protect_mask(np.zeros((1, 1, 3), np.uint8), list(self.protect_colors), self.protect_tol)


@dataclass(frozen=True)
class MatteOptions:
    """`clean` / `process` 的抠图选项（对应上游的命令行参数）。

    `matte`、`key`、`erode`、`unmix`、`despill_mode` 为 None 时取角色抠图档案（`profile`）钉住的值，
    没有档案时取默认（soft、auto、0、按抠图方式、auto）；显式给的值和档案不一致时照用，但记一条警告。
    - `key`：auto（在边框上找品红、绿、蓝）、背景色名或 `#rrggbb`（原样用）。
    - `key_mode`：auto 保留自带透明度的帧；always 每帧都抠；magenta 是 always + 品红的旧写法；none 原样复制。
    - `protect_colors`：永远不抠、不去溢色的设计色（`#rrggbb`），`protect_tol` 是 OKLab 距离。
    - `local_background`：软边抠图按局部背景均值抠的半径（像素，0 不用；上游命令行不带值时是 12）。
    - `reference`：定稿图；参与自动内部去溢色的判断，并列出视频抠图会抠掉的设计色。
    - `strict`：抠图质检有残留时报错、什么也不发布；否则照常发布并记警告。
    - `workers`：解码和抠图的线程数（0 = min(4, CPU 数)）；输出字节和它无关。
    - `dist`、`despill`：只属于 binary（旧版）抠图。
    """

    matte: str | None = None
    key: str | None = None
    erode: int | None = None
    unmix: bool | None = None
    despill_mode: str | None = None
    key_mode: str = "auto"
    despill_radius: int = 1
    pockets: str = "auto"
    protect_colors: tuple[str, ...] = ()
    protect_tol: float = 0.03
    temporal: str = "auto"
    local_background: int = 0
    profile: Path | None = None
    reference: Path | None = None
    strict: bool = False
    workers: int = 0
    dist: float | None = None
    despill: float | None = None


_PROFILE_FIELDS = (("matte", "mode", "--matte"), ("key", "key", "--key"), ("erode", "erode", "--erode"),
                   ("unmix", "unmix", "--unmix"), ("despill_mode", "despill", "--despill-mode"))


def load_matte_profile(path: StrPath) -> dict[str, Any]:
    """读角色抠图档案（video2dsprite.character_profile.v1）里 `matte` 那一块钉住的设置。

    返回 `{"path", "sha256", "id", "pinned", "params"}`；`pinned` 的键是 MatteSettings 的字段名。
    """
    path = Path(path)
    try:
        document = files.read_json(path, strict=True)  # UTF-8 with or without a BOM (D28)
    except ValueError as exc:
        raise ValueError(f"matte profile {path.name} is not valid JSON: {exc}") from None
    if not isinstance(document, dict) or document.get("schema") != PROFILE_SCHEMA:
        raise ValueError(f"matte profile {path.name} is not a {PROFILE_SCHEMA} document")
    matte = document.get("matte")
    if not isinstance(matte, dict) or any(name not in matte for _, name, _ in _PROFILE_FIELDS):
        raise ValueError(f"matte profile {path.name} needs matte.mode, key, erode, unmix and despill")
    erode = matte["erode"]
    if isinstance(erode, bool) or not isinstance(erode, (int, float)) or erode != int(erode) or erode < 0:
        raise ValueError(f"matte profile erode must be a whole number of px, got {erode!r}")
    if not isinstance(matte["unmix"], bool):
        raise ValueError("matte profile unmix must be true or false")
    params = matte.get("params")
    if params is not None and not isinstance(params, dict):
        raise ValueError("matte profile params must be a KeyParams object")
    pinned = {"matte": matte["mode"], "key": _normalise_key(matte["key"]), "erode": int(erode),
              "unmix": matte["unmix"], "despill_mode": matte["despill"]}
    return {"path": path, "sha256": files.sha256_file(path), "id": document.get("id"), "pinned": pinned,
            "params": params}


def matte_settings(options: MatteOptions, *,
                   warn: Log | None = None) -> tuple[MatteSettings, dict[str, Any] | None]:
    """把抠图选项解析成最终设置：先看显式给的值，再看角色抠图档案钉住的值，最后取默认。

    和档案矛盾的显式值照用，但通过 `warn` 报一条警告并记进档案的 `deviations`，因为这段视频的抠图
    会和这个角色的其他片段不一样（game-opus55 pixelate.py L472-477）。返回 (设置, 档案或 None)。
    """
    if isinstance(options.workers, bool) or not isinstance(options.workers, int) or options.workers < 0:
        raise ValueError(f"--workers needs a whole number >= 0, got {options.workers!r}")
    explicit = {"matte": options.matte, "key": None if options.key is None else _normalise_key(options.key),
                "erode": options.erode, "unmix": options.unmix, "despill_mode": options.despill_mode}
    values: dict[str, Any] = {name: value for name, value in explicit.items() if value is not None}
    profile = None
    params = None
    if options.profile:
        profile = load_matte_profile(options.profile)
        deviations = []
        for attribute, _, flag in _PROFILE_FIELDS:
            pinned = profile["pinned"][attribute]
            if explicit[attribute] is None:
                values[attribute] = pinned
            elif explicit[attribute] != pinned:
                deviations.append({"option": flag, "profile": pinned, "used": explicit[attribute]})
                if warn:
                    warn(f"{flag} {explicit[attribute]} deviates from the matte profile ({pinned}); this "
                         "clip's matte will differ from the character's other clips")
        profile["deviations"] = deviations
        params = profile["params"]
    matte = values.get("matte", "soft")
    if matte != "binary":
        for flag, value in (("--dist", options.dist), ("--despill", options.despill)):
            if value is not None:
                raise ValueError(f"{flag} belongs to the cfed170 keyer (--matte binary); the {matte} matte "
                                 "cleans edges itself (see --despill-mode)")
    settings = MatteSettings(
        **values, key_mode=options.key_mode, despill_radius=options.despill_radius, pockets=options.pockets,
        protect_colors=tuple(_normalise_key(c) for c in options.protect_colors), protect_tol=options.protect_tol,
        temporal=options.temporal, local_background=options.local_background, params=params,
        dist=55.0 if options.dist is None else options.dist,
        despill=0.0 if options.despill is None else options.despill, strict=options.strict)
    settings.validate()
    return settings, profile


# --------------------------------------------------------------------------- clip planning

def _local_key_dominance(rgb: Array, key_rgb: Array) -> Array:
    """How far colours lean to the key's channels: min(key channels) - max(other channels)."""
    key = np.asarray(key_rgb, np.float32)
    high, low = np.flatnonzero(key > 127.5), np.flatnonzero(key <= 127.5)
    pixels = np.asarray(rgb, np.float32)
    dominance: Array = pixels[..., high].min(axis=-1) - pixels[..., low].max(axis=-1)
    return dominance


def _detect_key(frames: Sequence[U8], picks: Sequence[int]) -> tuple[str, dict[str, Any]]:
    """The declared key (magenta, green or blue) whose border-ring estimate fits the sampled frames best."""
    scores = dict.fromkeys(fm.DECLARED_KEYS, 0.0)
    used = []
    for index in picks:
        pixels = frames[index]
        for name in fm.DECLARED_KEYS:
            _, info = fm.estimate_key(pixels, name)
            if info["use_native_alpha"]:
                break
            if info["valid"]:
                scores[name] += info["ring_share"]
        else:
            used.append(int(index))
    best = max(scores, key=lambda name: scores[name])
    detection = {"frames": used, "ring_share": {name: round(score, 6) for name, score in scores.items()}}
    if scores[best] <= 0:
        return "", detection
    return best, detection


class _ClipPlan(NamedTuple):
    """Clip-wide decisions taken before any frame is keyed (_plan_clip)."""

    paths: list[Path]
    sha256: list[str]
    declared: str
    keys: list[F32]
    passthrough: list[bool]
    estimates: list[dict[str, Any]]
    detection: dict[str, Any] | None
    decision: dict[str, Any] | None
    despill_applied: str
    params: fm.KeyParams | None
    warnings: list[str]
    at_risk: list[dict[str, Any]]
    temporal_active: bool
    temporal_reason: str | None


DespillSample = tuple[list[U8], list[int]]


def _estimate_frame(path: Path, declared: str,
                    settings: MatteSettings) -> tuple[str, tuple[int, ...], F32, dict[str, Any], bool]:
    """Per-frame plan facts (thread-safe): sha256, shape, the border-ring key estimate and passthrough."""
    pixels, info = _load_pixels(path)
    key_rgb, estimate = fm.estimate_key(pixels, declared)
    if settings.key_mode == "none":
        skip = True
    elif settings.key_mode != "auto":
        skip = False
    elif settings.matte == "binary":
        skip = bool((pixels[..., 3] < 255).any())  # the cfed170 rule: any transparency keeps the frame
    else:
        skip = bool(estimate["use_native_alpha"])
    return info["sha256"], pixels.shape, key_rgb, estimate, skip


def _plan_clip(paths: list[Path], settings: MatteSettings, reference: U8 | None,
               despill_sample: DespillSample | None = None, workers: int = 1) -> _ClipPlan:
    """Decide everything clip-wide before keying: the key per frame, native alpha, despill and params.

    ``despill_sample`` is ``(frames, source_indices)`` from the whole source clip; the
    auto interior despill rule then judges the clip rather than a trimmed window.
    Frames are read and estimated on ``workers`` threads (same results).
    """
    frames = _FrameSequence(paths)
    warnings: list[str] = []
    declared, detection = settings.key, None
    if declared == "auto":
        if settings.matte == "binary" or settings.key_mode in ("none", "magenta"):
            declared = "magenta"
        else:
            declared, detection = _detect_key(frames, sample_indices(len(frames), 5))
            if not declared:
                if detection["frames"]:
                    raise ValueError("no magenta, green or blue backdrop on the border ring of the sampled frames; "
                                     "pass --key #rrggbb (triage reports the backdrop) or --key-mode none")
                declared = "magenta"  # every sampled frame has native alpha: nothing to key
    explicit = declared.startswith("#")
    explicit_rgb = np.array([int(declared[i:i + 2], 16) for i in (1, 3, 5)], np.float32) if explicit else None
    keys: list[F32] = []
    passthrough: list[bool] = []
    estimates: list[dict[str, Any]] = []
    digests: list[str] = []
    shapes: set[tuple[int, ...]] = set()
    estimate_one = functools.partial(_estimate_frame, declared=declared, settings=settings)
    with contextlib.closing(ordered_map(estimate_one, paths, workers)) as stream:  # threads end before we go on
        for digest, shape, key_rgb, estimate, skip in stream:
            digests.append(digest)
            shapes.add(shape)
            keys.append(explicit_rgb.copy() if explicit_rgb is not None else key_rgb)
            passthrough.append(skip)
            estimates.append(estimate)  # unused for an explicit #rrggbb key (no key_estimate is reported)
    keyable = [i for i, skip in enumerate(passthrough) if not skip]
    if not explicit:
        valid = [keys[i] for i in keyable if estimates[i]["valid"]]
        invalid = [i for i in keyable if not estimates[i]["valid"]]
        if keyable and not valid and settings.matte != "binary":
            raise ValueError(f"no frame shows a {declared} backdrop on its border ring; check --key "
                             "(triage reports the backdrop) or pass --key #rrggbb")
        if valid and invalid:
            median = np.median(np.stack(valid), axis=0).astype(np.float32)
            for i in invalid:
                keys[i] = median
            warnings.append(f"the {declared} key estimate failed on {len(invalid)} frame(s) ({_short_list(invalid)}); "
                            f"they use the clip median key {_hex(median)}")
    clip_key: Array = (np.median(np.stack([keys[i] for i in keyable]), axis=0) if keyable
                       else np.asarray(keys[0], np.float32))
    pinned = (settings.params or {}).get("interior_despill")
    decision = None
    if keyable and (settings.matte == "soft" or settings.despill_mode == "auto"):
        if despill_sample is not None:
            frames_sampled, source_indices = despill_sample
            decision = fm.auto_interior_despill(reference, frames_sampled, key=declared, sample=len(frames_sampled))
            decision["clip_sample_frames"] = [source_indices[p] for p in decision["clip_sample_frames"]]
            decision["sampled_from"] = "source clip"
        else:
            decision = fm.auto_interior_despill(reference, _FrameSequence([paths[i] for i in keyable]), key=declared)
            decision["clip_sample_frames"] = [keyable[p] for p in decision["clip_sample_frames"]]
            decision["sampled_from"] = "keyed frames"
    applied = settings.despill_mode
    if applied == "auto":
        if settings.matte == "soft" and pinned is not None:
            applied = "all" if pinned else "edge"
            if decision is not None:
                decision["pinned_by_profile"] = bool(pinned)
        else:
            applied = "all" if decision is None or decision["interior_despill"] else "edge"
    params = None
    if settings.matte == "soft" and keyable:
        values = {**fm.KeyParams().to_dict(), **(settings.params or {}), "interior_despill": applied == "all"}
        if applied == "off":
            values["r_c"] = 0  # no colour-clean band either
        if not settings.use_unmix:
            values["unmix_from"] = 1.0  # candidate colour only, no luma un-mix
        params = fm.KeyParams(**values)
    owns_material = decision is not None and max(decision.get("clip_median_share", 0.0),
                                                 decision.get("reference_share", 0.0)) > fm.KEY_MATERIAL_SHARE_MAX
    if settings.matte == "soft" and owns_material and not settings.protect_colors:
        warnings.append("the subject owns key-coloured material, so interior despill stays off; the video soft "
                        "matte also keys light colours near the key (for example #b43cc8 against magenta): review "
                        "the frames, pass --protect-color for design colours, or regenerate on the key that "
                        "key-plan recommends")
    at_risk: list[dict[str, Any]] = []
    master: U8 | None = None
    if settings.matte == "soft" and keyable and reference is not None:
        master = reference
        if not (reference[..., 3] < 255).any():  # an input still on the key: key it with the still parameters
            keyed, still = fm.key_still(reference, quality="soft", key=declared)
            master = None if still["quality"] == "native_alpha" else np.asarray(keyed, dtype=np.uint8)
    if master is not None and (master[..., 3] < 255).any():
        _, risk = fm.protect_design_colours(master, clip_key, params=params or fm.DEFAULT_KEY_PARAMS)
        rows = sorted(risk["colors"], key=lambda row: -row["px"])
        if settings.protect_colors and rows:  # colours the run already protects are not at risk
            colours = np.array([[[int(row["from"][i:i + 2], 16) for i in (1, 3, 5)] for row in rows]], np.uint8)
            protected = fm.protect_mask(colours, list(settings.protect_colors), settings.protect_tol)[0]
            rows = [row for row, kept in zip(rows, protected, strict=True) if not kept]
        at_risk = rows[:8]
        if at_risk:
            warnings.append("design colours of the reference within the video matte's reach of the key: "
                            + ", ".join(f"{row['from']} ({row['px']} px)" for row in at_risk[:4])
                            + "; protect them with --protect-color or recolour them (suggestions in the matte report)")
    temporal_active, reason = settings.use_temporal, None
    if temporal_active and len(paths) < 2:
        temporal_active, reason = False, "a single frame has no neighbours"
    elif temporal_active and any(passthrough):
        temporal_active, reason = False, "native-alpha or unkeyed frames keep their own alpha"
    elif temporal_active and len(shapes) > 1:
        temporal_active, reason = False, "frames differ in size"
    return _ClipPlan(paths, digests, declared, keys, passthrough, estimates, detection, decision, applied, params,
                     warnings, at_risk, temporal_active, reason)


# --------------------------------------------------------------------------- keying

class _LocalAlphaHysteresis:
    """Streaming twin of forge_matte.temporal_alpha_hysteresis for 8-bit alpha (loop off).

    The library filters a whole clip held as float planes (about 0.5 GB for 145
    frames at 960^2); this keeps one frame of state and returns the same bytes
    (tests/anim/test_clip_matte.py compares them). Each pixel has a coverage
    state that flips only when alpha leaves the (0.4, 0.6) band on the other
    side; while it holds, alpha moves at most ``max_step`` per frame; a decisive
    change passes at once and alpha 0 always passes.

    It works on the 8-bit grid in integers: the band edges are the library's own
    float32 comparisons tabulated per alpha value, and a held step is a whole
    number of levels (63 for 0.25), so every result equals the library's rounded
    float result (an exhaustive test over every previous value, state and alpha
    proves it) at about half the cost.
    """

    def __init__(self, band: tuple[float, float] = HYSTERESIS_BAND, max_step: float = HYSTERESIS_MAX_STEP) -> None:
        lo, hi = float(band[0]), float(band[1])
        if not 0.0 <= lo < hi <= 1.0 or not max_step > 0:
            raise ValueError("band needs 0 <= lo < hi <= 1 and max_step > 0.")
        self.lo, self.hi = lo, hi
        self.max_step = math.floor(max_step * 255 + 1e-6) / 255  # a held step stays on the 8-bit grid
        self._step = math.floor(max_step * 255 + 1e-6)
        levels = np.arange(256, dtype=np.float32) / np.float32(255.0)  # the library's float32 planes
        self._on, self._off = levels >= hi, levels <= lo
        self._previous: NDArray[np.int16] | None = None
        self._state: Mask | None = None

    def push(self, alpha: Array) -> U8:
        """Filter the next uint8 alpha plane; the first frame passes unchanged."""
        source = np.asarray(alpha, np.uint8)
        if self._previous is None or self._state is None:
            self._previous, self._state = source.astype(np.int16), source >= 128  # plane >= 0.5
            return source.copy()
        decided = self._on[source] | (~self._off[source] & self._state)
        current = source.astype(np.int16)
        held = np.clip(current, self._previous - self._step, self._previous + self._step)
        result = np.where(decided == self._state, held, current)
        result[source == 0] = 0  # alpha 0 always passes: never invent coverage without colour
        self._previous, self._state = result, decided
        return result.astype(np.uint8)


def _absdiff(first: U8, second: U8) -> U8:
    """|first - second| of uint8 arrays without widening (max - min never wraps)."""
    difference: U8 = np.maximum(first, second) - np.minimum(first, second)
    return difference


def _local_still_mask(previous_rgb: U8, current_rgb: U8, tolerance: int = 20) -> Mask:
    """Pixels whose raw colour changed by at most ``tolerance`` (max channel): forge_matte.flip_count's motion rule."""
    still: Mask = _absdiff(previous_rgb, current_rgb).max(-1) <= tolerance
    return still


def _local_pair_flips(previous_alpha: U8, current_alpha: U8, still: Mask) -> int:
    """forge_matte.flip_count for one pair of 8-bit alpha planes: |a - b| / 255 > 0.25 is |a - b| >= 64.

    The library rebuilds the motion mask and float planes on every call; a clip
    counts flips twice per pair (before and after hysteresis), so the mask is
    built once (_local_still_mask). Equality with the library is tested.
    """
    return int(((_absdiff(previous_alpha, current_alpha) >= 64) & still).sum())


def _local_pair_flip_counts(previous_rgb: U8, current_rgb: U8, previous_before: U8,
                            before: U8, previous_after: U8, after: U8,
                            tolerance: int = 20) -> tuple[int, int]:
    """Flips of one frame pair before and after the hysteresis, as _local_pair_flips over _local_still_mask.

    A flip needs an alpha change of 64 or more AND a raw colour change of at most ``tolerance``; the colour
    test runs only at the pixels whose alpha changed (a thin rim), not over the whole frame. Equal counts.
    """
    changed_before = _absdiff(previous_before, before) >= 64
    changed_after = _absdiff(previous_after, after) >= 64
    rows, columns = np.nonzero(changed_before | changed_after)
    if rows.size == 0:
        return 0, 0
    still = _absdiff(previous_rgb[rows, columns], current_rgb[rows, columns]).max(-1) <= tolerance
    return int((changed_before[rows, columns] & still).sum()), int((changed_after[rows, columns] & still).sum())


def _visible_box(rgba: U8) -> tuple[int, int, int, int] | None:
    """Box of the alpha > 0 pixels: matte_qa and pocket removal read and change only these and their
    transparent or off-canvas neighbours, so running them on this crop is exact (tests prove it)."""
    return raster.subject_bbox(rgba[..., 3], 0)


def _local_matte_qa(rgba: U8, key_rgb: Array) -> dict[str, Any]:
    """forge_matte.matte_qa on the alpha > 0 crop: the same numbers, about twice as fast on video frames."""
    box = _visible_box(rgba)
    crop = np.zeros((1, 1, 4), np.uint8) if box is None else rgba[box[1]:box[3], box[0]:box[2]]
    return fm.matte_qa(crop, key_rgb)


def _local_remove_pockets(rgba: U8, key_rgb: Array) -> tuple[U8, int]:
    """forge_matte.remove_enclosed_pockets on the alpha > 0 crop, pasted back: the same pixels and count
    (a pocket is made of visible pixels, all inside the box)."""
    box = _visible_box(rgba)
    if box is None:
        return np.array(rgba, copy=True), 0
    x0, y0, x1, y1 = box
    cleaned, count = fm.remove_enclosed_pockets(rgba[y0:y1, x0:x1], key_rgb)
    out = np.array(rgba, copy=True)
    out[y0:y1, x0:x1] = cleaned
    return out, count


def _local_erode_alpha(rgba: U8, steps: int) -> U8:
    """Shrink the matte ``steps`` px: alpha becomes the minimum of its 4-neighbourhood ``steps`` times
    (edge pixels repeat outward), as game-opus55 pixelate.py _erode does against compression halos."""
    alpha = rgba[..., 3]
    for _ in range(steps):
        padded = np.pad(alpha, 1, mode="edge")
        alpha = np.minimum.reduce([padded[1:-1, 1:-1], padded[:-2, 1:-1], padded[2:, 1:-1],
                                   padded[1:-1, :-2], padded[1:-1, 2:]])
    out = rgba.copy()
    out[..., 3] = alpha
    out[alpha == 0, :3] = 0
    return out


def _key_frame(pixels: U8, key_rgb: F32, settings: MatteSettings, plan: _ClipPlan,
               guard: Mask | None) -> tuple[U8, dict[str, int]]:
    """Matte, enclosed-pocket removal and erosion for one RGBA frame (``guard``: protected pixels)."""
    stats = {"pockets_removed": 0, "protected_px": 0 if guard is None else int(guard.sum())}
    if settings.matte == "binary":
        keyed = np.array(fm.legacy_border_flood_key(pixels, settings.dist, settings.despill), dtype=np.uint8)
        if guard is not None:
            keyed[guard] = pixels[guard]
    elif settings.matte == "dominance":
        keyed = fm.dominance_matte(pixels, key_rgb, protect=guard)
    else:
        if plan.params is None:  # _plan_clip sets params for a soft matte with keyable frames
            raise RuntimeError("the soft matte has no KeyParams")
        keyed = fm.soft_matte(pixels, plan.params, key_rgb, local_background=settings.local_background,
                              protect=guard)
    if settings.remove_pockets:
        cleaned, stats["pockets_removed"] = _local_remove_pockets(keyed, key_rgb)
        if guard is not None:
            cleaned[guard] = keyed[guard]
        keyed = cleaned
    if settings.erode:
        keyed = _local_erode_alpha(keyed, settings.erode)
    return keyed, stats


_QA_METHOD = ("forge_matte.matte_qa on every frame against that frame's key: opaque key px (alpha >= 128 within "
              "RGB 48 of the key), enclosed key-coloured regions of >= 16 px and key-hued px are counted after the "
              "matte, pockets, erosion and hysteresis but before any despill pass (which could hide residue as an "
              "opaque grey blob); the outer visible ring's share with key dominance > 20 and the semi-transparent "
              "share are measured on the published frame. Flips are pixels whose alpha changes by more than 0.25 "
              "while the raw colour changes by at most 20 (forge_matte.flip_count). Counts are sums over frames, "
              "fractions the worst frame.")
_FRAME_FIELDS = ("opaque_key_px", "outer_ring_spill_fraction", "semitransparent_fraction", "enclosed_key_pockets",
                 "key_hued_px", "visible_px")


def _key_estimate_summary(plan: _ClipPlan) -> dict[str, Any] | None:
    """The clip-wide key estimate: median of the valid per-frame border-ring estimates."""
    keyable = [i for i, skip in enumerate(plan.passthrough) if not skip]
    if plan.declared.startswith("#") or not keyable:
        return None
    infos = [plan.estimates[i] for i in keyable]
    valid = [np.asarray(info["key"], np.float32) for info in infos if info["valid"]]
    declared_rgb = np.asarray(infos[0]["declared_rgb"], np.float32)
    median = np.median(np.stack(valid), axis=0) if valid else declared_rgb
    summary = {
        "declared": plan.declared, "declared_rgb": infos[0]["declared_rgb"],
        "key": [round(float(v), 2) for v in median],
        "source": "border_median" if valid else "declared",
        "valid": len(valid) == len(infos),
        "ring_share": round(min(info["ring_share"] for info in infos), 6),
        "coverage": round(min(info["coverage"] for info in infos), 6),
        "distance_from_declared": round(float(np.linalg.norm(median - declared_rgb)), 2),
        "spread": round(max((float(np.linalg.norm(key - median)) for key in valid), default=0.0), 2),
        "frames_estimated": len(infos),
        "invalid_frames": [i for i in keyable if not plan.estimates[i]["valid"]],
    }
    if plan.detection is not None:
        summary["detected"] = plan.detection
    return summary


def _matte_report(settings: MatteSettings, plan: _ClipPlan, rows: list[dict[str, Any]], outputs: list[Path],
                  output_sha256: list[str], flips: tuple[float, float] | None, profile: dict[str, Any] | None,
                  base: Path, tool: str) -> dict[str, Any]:
    """matte_report.v1 for a keyed clip, as a QA envelope (method, notProven, checks, hashed files)."""
    keyable = [i for i, skip in enumerate(plan.passthrough) if not skip]
    clip_key = np.median(np.stack([plan.keys[i] for i in keyable]), axis=0) if keyable else plan.keys[0]
    totals = {name: int(sum(row[name] for row in rows))
              for name in ("opaque_key_px", "enclosed_key_pockets", "pockets_removed", "key_hued_px")}
    worst = {name: float(max(row[name] for row in rows))
             for name in ("outer_ring_spill_fraction", "semitransparent_fraction")}
    checks: list[dict[str, Any]] = [
        {"id": "opaque_key_px", "status": "pass" if totals["opaque_key_px"] == 0 else "fail",
         "value": totals["opaque_key_px"], "threshold": 0},
        {"id": "enclosed_key_pockets", "status": "pass" if totals["enclosed_key_pockets"] == 0 else "fail",
         "value": totals["enclosed_key_pockets"], "threshold": 0},
        {"id": "outer_ring_spill_fraction",
         "status": "pass" if worst["outer_ring_spill_fraction"] <= RING_SPILL_MAX else "fail",
         "value": round(worst["outer_ring_spill_fraction"], 6), "threshold": RING_SPILL_MAX},
    ]
    temporal: dict[str, Any] = {"mode": "alpha" if settings.use_temporal else "off", "requested": settings.temporal,
                                "band": list(HYSTERESIS_BAND), "max_step": HYSTERESIS_MAX_STEP, "loop": False,
                                "active": plan.temporal_active}
    if plan.temporal_reason:
        temporal["skipped"] = plan.temporal_reason
    if flips is not None:
        temporal.update(flips_before=round(flips[0], 4), flips_after=round(flips[1], 4))
        checks.append({"id": "flips_per_frame_pair", "status": "pass" if flips[1] <= FLIPS_REFERENCE else "warn",
                       "value": round(flips[1], 4), "threshold": FLIPS_REFERENCE})
    statuses = {check["status"] for check in checks}
    status = ("fail" if "fail" in statuses else
              "warn" if "warn" in statuses or plan.warnings else "needs-visual-review")
    not_proven = [
        "Matte QA counts key residue only; edge quality, colour fidelity and identity need a visual review over "
        "light and dark backgrounds.",
        "The soft matte and these thresholds were tuned and verified on one clip (report v2 section 7); other keys, "
        "outline-free art and codecs are covered by synthetic tests only.",
    ]
    if settings.matte == "soft":
        not_proven.append("Light colours within the video matte's reach of the key (for example #b43cc8 against "
                          "magenta) are keyed out unless protected; clean residue numbers do not show they were kept.")
    if plan.temporal_active:
        not_proven.append("Alpha hysteresis lags in-band alpha changes by up to one frame.")
    report: dict[str, Any] = {
        "schema": MATTE_REPORT_SCHEMA,
        "mode": "none" if settings.key_mode == "none" else settings.matte,
        "key": _round_key(clip_key),
        "key_request": settings.key,
        "key_declared": plan.declared,
        "key_mode": settings.key_mode,
        "despill_mode": settings.despill_mode,
        "despill_applied": plan.despill_applied,
        "opaque_key_px": totals["opaque_key_px"],
        "outer_ring_spill_fraction": worst["outer_ring_spill_fraction"],
        "semitransparent_fraction": worst["semitransparent_fraction"],
        "enclosed_key_pockets": totals["enclosed_key_pockets"],
        "pockets": "remove" if settings.remove_pockets else "keep",
        "pockets_removed": totals["pockets_removed"],
        "key_hued_px": totals["key_hued_px"],
        "key_estimate": _key_estimate_summary(plan),
        "local_background": settings.local_background,
        "erode": settings.erode,
        "unmix": settings.use_unmix,
        "temporal": temporal,
        "frames_total": len(rows),
        "passthrough_frames": [row["index"] for row in rows if row["passthrough"]],
        "warnings": list(plan.warnings),
    }
    if flips is not None:
        report["flips_per_frame_pair"] = round(flips[1], 4)
    if plan.decision is not None:
        report["interior_despill"] = plan.decision
    if plan.params is not None:
        report["params"] = plan.params.to_dict()
    if settings.matte == "binary":
        report["legacy"] = {"dist": settings.dist, "despill": settings.despill}
    if settings.matte != "soft" and plan.despill_applied != "off":
        report["despill_radius"] = settings.despill_radius
    if settings.protect_colors:
        report["protect"] = {"colors": list(settings.protect_colors), "tol": settings.protect_tol,
                             "px": int(sum(row.get("protected_px", 0) for row in rows))}
    if plan.at_risk:
        report["design_colours_at_risk"] = plan.at_risk
    if profile is not None:
        report["profile"] = {"file": files.file_ref(profile["path"], base, sha256=profile["sha256"]),
                             "id": profile["id"], "pinned": profile["pinned"], "deviations": profile["deviations"]}
        if profile["params"] is not None:
            report["profile"]["params"] = profile["params"]
    report["frames"] = rows
    report.update({
        "status": status,
        "method": _QA_METHOD,
        "notProven": not_proven,
        "checks": checks,
        "inputs": [files.file_ref(path, base, sha256=digest)
                   for path, digest in zip(plan.paths, plan.sha256, strict=True)],
        "outputs": [files.file_ref(path, base, sha256=digest)
                    for path, digest in zip(outputs, output_sha256, strict=True)],
        "tool": {"name": tool, "version": TOOL_VERSION},
    })
    return report


def sample_source_frames(video: StrPath, total: int, sample: int = 16) -> DespillSample | None:
    """从整段视频里等距取最多 `sample` 帧（auto_interior_despill 的取法），返回 (帧, 帧号)。

    `process` 截取片段时把它交给 key_frames，于是内部去溢色按整段视频判断，而不是截下来的那一小段。
    """
    if total < 1:
        return None
    count, last = min(sample, total), total - 1
    picks = sorted({math.floor(k * last / max(1, count - 1) + 0.5) for k in range(count)})
    wanted = set(picks)
    frames: list[U8] = []
    indices: list[int] = []
    stream = fa.iter_rgba(video)
    try:
        for index, frame in enumerate(stream):
            if index in wanted:
                frames.append(frame)
                indices.append(index)
            if index >= picks[-1]:
                break
    finally:
        stream.close()
    return (frames, indices) if frames else None


def _matte_one(index: int, paths: Sequence[Path], settings: MatteSettings,
               plan: _ClipPlan) -> tuple[U8, U8, dict[str, int], Mask | None]:
    """Decode and key one frame (thread-safe): pixels, keyed frame, stats and the protect guard."""
    pixels, _ = _load_pixels(paths[index])
    if plan.passthrough[index]:
        return pixels, pixels.copy(), {"pockets_removed": 0}, None
    guard = None
    if settings.protect_colors:
        guard = fm.protect_mask(pixels[..., :3], list(settings.protect_colors), settings.protect_tol)
    keyed, stats = _key_frame(pixels, plan.keys[index], settings, plan, guard)
    return pixels, keyed, stats, guard


def key_frames(raw_dir: StrPath, clean_dir: StrPath, settings: MatteSettings | None = None, *,
               reference: U8 | None = None, profile: dict[str, Any] | None = None,
               despill_sample: DespillSample | None = None, tool: str = "video2dsprite.py clean",
               log: Log | None = None, workers: int | None = None) -> dict[str, Any]:
    """把 `raw_dir/frame_*.png`（没有时用 `raw_*.png`）抠成 `clean_dir/clean_0000.png` 起的帧，写 matte-report.json。

    先给整段做计划（每帧的背景色、自带透明度、自动内部去溢色规则），再逐帧：抠图、清被围住的空洞、
    收边、透明度迟滞、残留质检，dominance 和 binary 抠图最后再去溢色；同时只拿着一帧和上一帧的透明度。
    `reference`（定稿图 RGBA 数组）参与自动去溢色的判断，并列出视频抠图会抠掉的设计色；
    `despill_sample`（整段视频的帧和帧号，见 sample_source_frames）让这条规则按整段判断。
    返回抠图报告（video2dsprite.matte_report.v1，QA 信封）；`clean_dir` 里已有抠好的帧时拒绝。
    `workers` 个线程解码、估色、抠图（None 或 0：min(4, CPU 数)，见 frame_workers）；迟滞、质检和
    写盘按顺序做，所以字节和线程数无关。直接写进 `clean_dir`，不经过暂存目录（要发布用 `clean`）。
    """
    settings = settings or MatteSettings()
    settings.validate()
    raw_dir, clean_dir = Path(raw_dir), Path(clean_dir)
    paths = sorted(raw_dir.glob("frame_*.png")) or sorted(raw_dir.glob("raw_*.png"))
    if not paths:
        raise FrameInputError(f"no raw frames in {raw_dir} (expected frame_*.png or raw_*.png)")
    _ensure_dir(clean_dir)
    if any(clean_dir.glob("clean_*.png")) or (clean_dir / MATTE_REPORT).exists():
        raise FileExistsError(f"{clean_dir} already holds keyed frames; key into a new directory")
    workers = frame_workers(workers, _frame_size(paths[0]), len(paths))
    plan = _plan_clip(paths, settings, reference, despill_sample, workers)
    if log:
        for warning in plan.warnings:
            log(f"warning: {warning}")
    hysteresis = _LocalAlphaHysteresis() if plan.temporal_active else None
    rows: list[dict[str, Any]] = []
    outputs: list[Path] = []
    digests: list[str] = []
    flips_before = flips_after = 0.0
    pairs = 0
    previous: tuple[U8, U8, U8] | None = None
    post_despill = settings.matte != "soft" and plan.despill_applied != "off"
    matte_one = functools.partial(_matte_one, paths=paths, settings=settings, plan=plan)
    # closing() stops the threads before an error leaves key_frames (and staged_output removes the stage)
    with contextlib.closing(ordered_map(matte_one, range(len(paths)), workers)) as stream:
        for index, (pixels, matted, stats, guard) in enumerate(stream):
            keyed = matted
            key_rgb = plan.keys[index]
            before = keyed[..., 3].copy()
            if hysteresis is not None:
                keyed[..., 3] = hysteresis.push(before)
                keyed[keyed[..., 3] == 0, :3] = 0
            if previous is not None and previous[0].shape == pixels[..., :3].shape:
                pair = _local_pair_flip_counts(previous[0], pixels[..., :3], previous[1], before, previous[2],
                                               keyed[..., 3])
                flips_before += pair[0]
                flips_after += pair[1]
                pairs += 1
            previous = (pixels[..., :3], before, keyed[..., 3].copy())
            # Residue is counted before the despill pass: neutralising a key-coloured pocket
            # would hide it as an opaque grey or black blob instead of removing it.
            qa = _local_matte_qa(keyed, key_rgb)
            if post_despill and not plan.passthrough[index]:
                keyed, despilled = fm.despill(keyed, plan.despill_applied, settings.despill_radius, protect=guard,
                                              key=key_rgb)
                stats["despill_px"] = despilled["changed_px"]
                final = _local_matte_qa(keyed, key_rgb)
                qa = {**qa, **{name: final[name] for name in ("outer_ring_spill_fraction", "semitransparent_fraction",
                                                              "visible_px")}}
            target = clean_dir / f"clean_{index:04d}.png"
            raster.save_png(keyed, target)
            outputs.append(target)
            digests.append(files.sha256_file(target))
            rows.append({"index": index, "key": _round_key(key_rgb), "passthrough": plan.passthrough[index],
                         **{name: qa[name] for name in _FRAME_FIELDS}, **stats})
            if log and ((index + 1) % 25 == 0 or index + 1 == len(paths)):
                log(f"  keyed {index + 1}/{len(paths)}")
    flips = (flips_before / pairs, flips_after / pairs) if pairs else None
    report = _matte_report(settings, plan, rows, outputs, digests, flips, profile, clean_dir, tool)
    files.write_json(clean_dir / MATTE_REPORT, report)
    return report


def clean_frames(
    raw_dir: StrPath,
    clean_dir: StrPath,
    dist: float = 55.0,
    key_mode: str = "auto",
    despill: float = 0.0,
) -> list[Path]:
    """上游旧版（cfed170）的接口：用旧的二值抠图把 `raw_dir` 抠进 `clean_dir`（原地写）。

    像素和旧版输出相同（自带透明度的帧原样通过，透明度 0 处 RGB 清零）。`clean_dir` 里上次留下的
    帧先删掉，旁边写 matte-report.json。`clean` 和 `process` 用的是 key_frames 加软边抠图的默认设置。
    """
    clean_dir = _ensure_dir(Path(clean_dir))
    for old in clean_dir.glob("clean_*.png"):
        old.unlink()
    (clean_dir / MATTE_REPORT).unlink(missing_ok=True)
    key_frames(raw_dir, clean_dir, MatteSettings.legacy(dist, key_mode, despill))
    return sorted(clean_dir.glob("clean_*.png"))


def _check_matte_gate(report: dict[str, Any], settings: MatteSettings) -> str | None:
    """strict refuses frames whose matte QA failed; otherwise they are published with this warning."""
    failed = [f"{check['id']} {check['value']} (limit {check['threshold']})"
              for check in report["checks"] if check["status"] == "fail"]
    if not failed:
        return None
    message = "matte QA failed: " + "; ".join(failed)
    if settings.strict:
        raise ValueError(message + "; nothing was published (fix the key or protect colours, or drop --strict "
                                   "to publish the frames for review)")
    return f"{message}; the frames are published for review (--strict refuses them)"


# --------------------------------------------------------------------------- sampling and previews

_LEGACY_PREVIEW_MS = ((40, 25), (20, 40), (12, 60), (0, 80))


def preview_durations(count: int, duration: float | None = None,
                      requested: int | None = None) -> tuple[list[int], int]:
    """预览 GIF 每帧的时长（毫秒，加起来正好等于要求的总长），以及名义上的每帧 `gif_ms`。

    GIF 按百分之一秒存，所以 `duration` 秒先变成 round(duration * 100) 个百分秒，再用
    raster.frame_durations 分给各帧（每帧至少 10 毫秒），而不是把一个取整后的时长重复。没给时长时
    沿用旧版的预览速度（按要的帧数取 25、40、60 或 80 毫秒），列出的是 GIF 实际存下的整百分秒。
    """
    if count < 1:
        raise ValueError("a preview needs at least one frame")
    if duration is not None:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("playback-duration must be positive and finite")
        centiseconds = math.floor(duration * 100 + 0.5)
        if centiseconds < count:
            raise ValueError(f"--playback-duration {duration:g} s is too short for {count} preview frames "
                             "(GIF frames last at least 10 ms)")
        return [10 * c for c in raster.frame_durations(centiseconds, count)], max(10, round(duration * 1000 / count))
    nominal = next(ms for floor, ms in _LEGACY_PREVIEW_MS if (requested or count) >= floor)
    return [max(10, nominal // 10 * 10)] * count, nominal


def build_exports(
    sprites: Sequence[Image.Image],
    out_sprite_dir: Path,
    tag: str,
    n_frames: int,
    gif_ms: int | None = None,
    *,
    durations_ms: Sequence[int] | None = None,
) -> dict[str, Any]:
    """把一套精灵帧写成 `sprite_NN.png`、条图、网格图和预览 GIF（8 帧时另有 run-preview.gif）。

    返回各文件的路径（字符串）、帧数和 GIF 每帧时长。
    """
    _ensure_dir(out_sprite_dir)
    sub = _ensure_dir(out_sprite_dir / tag) if tag else out_sprite_dir
    for old in sub.glob("sprite_*.png"):
        old.unlink()
    # Sprites, strips and grids are straight-alpha RGBA with RGB zeroed under alpha 0 (Appendix D): the
    # LANCZOS resize leaves colour there, and paste() copies it (r2-conventions finding 4).
    paths = []
    for i, sp in enumerate(sprites):
        p = sub / f"sprite_{i + 1:02d}.png"
        raster.save_png(sp, p)
        paths.append(str(p))

    size = sprites[0].size[0]
    strip = Image.new("RGBA", (size * len(sprites), size), (0, 0, 0, 0))
    for i, sp in enumerate(sprites):
        strip.paste(sp, (i * size, 0))
    strip_path = out_sprite_dir / f"run-strip-{n_frames}.png"
    raster.save_png(strip, strip_path)

    cols = 8 if n_frames >= 16 else 4
    rows = math.ceil(len(sprites) / cols)
    grid = Image.new("RGBA", (size * cols, size * rows), (0, 0, 0, 0))
    for i, sp in enumerate(sprites):
        r, c = divmod(i, cols)
        grid.paste(sp, (c * size, r * size))
    grid_path = out_sprite_dir / f"run-grid-{n_frames}.png"
    raster.save_png(grid, grid_path)

    if durations_ms is None:
        if gif_ms is None:
            delays, gif_ms = preview_durations(len(sprites), requested=n_frames)
        else:
            delays = [max(10, int(gif_ms) // 10 * 10)] * len(sprites)
    else:
        delays = list(durations_ms)
        if gif_ms is None:
            gif_ms = max(10, round(sum(delays) / len(delays)))
    delays = [int(ms) for ms in delays]
    if len(delays) != len(sprites):
        raise ValueError("durations_ms needs one duration per sprite")

    frames_gif = []
    for sp in sprites:
        bg = Image.new("RGBA", sp.size, (30, 30, 40, 255))
        bg.paste(sp, (0, 0), sp)
        frames_gif.append(bg.convert("P", palette=Image.Palette.ADAPTIVE, colors=255))
    gif_path = out_sprite_dir / f"run-preview-{n_frames}.gif"
    frames_gif[0].save(
        gif_path,
        save_all=True,
        append_images=frames_gif[1:],
        duration=delays,
        loop=0,
        disposal=2,
    )

    # Legacy alias for 8-frame default
    if n_frames == 8:
        alias = out_sprite_dir / "run-preview.gif"
        shutil.copy2(gif_path, alias)

    return {
        "count": n_frames,
        "tag": tag,
        "sprites": paths,
        "strip": str(strip_path),
        "grid": str(grid_path),
        "gif": str(gif_path),
        "gif_ms": gif_ms,
        "gif_durations_ms": delays,
    }


def sample_and_export(
    clean_dir: StrPath,
    out_dir: StrPath,
    frame_counts: Sequence[int],
    cell: int = 128,
    body_height: int = 100,
    foot_y: int = 118,
    anchor: str = "feet",
    registration: str = "fixed",
    duration: float | None = None,
    *,
    log: Log | None = None,
) -> dict[str, Any]:
    """从 `clean_dir` 按每个帧数等距抽一套帧，写进 `out_dir/sprite`（直接写，不经暂存目录）。

    返回的路径都相对 `out_dir`。`duration` 是预览总秒数，没给时用旧版预览速度。
    """
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("playback-duration must be positive and finite")
    cleans = sorted(Path(clean_dir).glob("clean_*.png"))
    if not cleans:
        raise FrameInputError(f"no cleaned frames in {clean_dir}")
    out_dir = Path(out_dir)
    sprite_dir = _ensure_dir(out_dir / "sprite")
    n_total = len(cleans)
    original = [raster.load_rgba(path)[0] for path in cleans]
    registration_info: dict[str, Any]
    if registration == "legacy-per-frame":
        normalized = [normalize_sprite(im, cell, body_height, foot_y, anchor) for im in original]
        registration_info = {"mode": "legacy-per-frame",
                             "warning": "Per-frame resize changes body scale and erases contact motion."}
    else:
        normalized, registration_info = fixed_envelope(original, cell, body_height, foot_y, anchor)
    results = []
    for n_want in frame_counts:
        idxs = sample_indices(n_total, n_want)
        sprites = [normalized[idx] for idx in idxs]
        durations, gif_ms = preview_durations(len(sprites), duration) if duration else (None, None)
        tag = f"x{n_want}" if n_want != 8 else ""
        # Always also write under xN for consistency when n!=8;
        # for 8, write both root sprites and optional x8.
        if n_want == 8:
            # root-level sprite_01..08 for backwards compat
            info = build_exports(sprites, sprite_dir, tag="", n_frames=n_want, gif_ms=gif_ms, durations_ms=durations)
            # also x8 folder
            build_exports(sprites, sprite_dir, tag="x8", n_frames=n_want, gif_ms=gif_ms, durations_ms=durations)
        else:
            info = build_exports(sprites, sprite_dir, tag=tag, n_frames=n_want, gif_ms=gif_ms, durations_ms=durations)
        info["sprites"] = [files.manifest_path(Path(p), out_dir) for p in info["sprites"]]
        for name in ("strip", "grid", "gif"):
            info[name] = files.manifest_path(Path(info[name]), out_dir)
        info["indices"] = idxs
        info["requestedCount"] = n_want
        info["count"] = len(sprites)
        results.append(info)
        if log:
            log(f"exported {len(sprites)} frames (requested {n_want}) -> {info['gif']}")
    return {"total_clean": n_total, "registration": registration_info,
            "previewTiming": "specified-duration" if duration else "legacy-preview-only",
            "sets": results}


def write_readme(out_dir: Path, meta: dict[str, Any]) -> None:
    """在输出目录写一份 README.txt，列出目录里有什么。"""
    entries = [(f"{RAW_DIR}/", "decoded source frames, frame_000000.png onwards (0-based)"),
               (f"{CLEAN_DIR}/", f"keyed RGBA frames, clean_0000.png onwards, plus {MATTE_REPORT}"),
               ("sprite/", "sampled fixed-envelope sprites, strips, grids and preview GIFs"),
               (PIPELINE_META, "run metadata" + ("; its matte block is the matte report" if "matte" in meta else ""))]
    lines = ["video2dsprite output (provider-independent postprocessing)",
             "=========================================================="]
    lines += [f"{name:<20}{text}" for name, text in entries
              if name == PIPELINE_META or (out_dir / name.rstrip("/")).exists()]
    lines += [
        "",
        "Generation is separate: native tools, generate2dmedia API, or a supplied clip.",
        "Fixed-envelope registration is the default. Inspect source contact drift",
        "and loop seams; dense frames do not prove a seamless game-ready cycle.",
        "Review keyed frames over light and dark backgrounds before packaging.",
        "",
    ]
    (out_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- triage

def _border_subject(frame: U8, key_rgb: F32 | None, ring: int) -> dict[str, int]:
    """Subject pixels on each border strip: alpha >= 16 on a transparent frame; on a keyed frame the pixels
    farther than 48 (RGB) from the key that lean less than half as far to its channels as the key (not haze)."""
    height, width = frame.shape[:2]
    strips = {"top": frame[:ring], "bottom": frame[height - ring:], "left": frame[:, :ring],
              "right": frame[:, width - ring:]}
    counts = {}
    for edge, strip in strips.items():
        if key_rgb is None:
            subject = strip[..., 3] >= raster.ALPHA_GEOMETRY_THRESHOLD
        else:
            colour = strip[..., :3].astype(np.float32)
            far = np.sqrt(((colour - key_rgb) ** 2).sum(-1)) > fm.KEY_TOLERANCE
            haze = _local_key_dominance(colour, key_rgb) >= 0.5 * float(_local_key_dominance(key_rgb, key_rgb))
            subject = far & ~haze
        counts[edge] = int(subject.sum())
    return counts


def _thumbnail(frame: U8, size: int = 240) -> Image.Image:
    backdrop = Image.new("RGBA", (frame.shape[1], frame.shape[0]), (128, 128, 128, 255))
    backdrop.alpha_composite(Image.fromarray(frame))
    thumb = backdrop.convert("RGB")
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    return thumb


def _contact_sheet(thumbs: dict[int, Image.Image], flagged: set[int], fps: Fraction,
                   columns: int = 4) -> Image.Image:
    """Overview of evenly spaced raw frames; border-touching frames are outlined and labelled."""
    order = sorted(thumbs)
    cell_w = max(thumb.width for thumb in thumbs.values())
    cell_h = max(thumb.height for thumb in thumbs.values())
    label, pad = 14, 6
    rows = math.ceil(len(order) / columns)
    sheet = Image.new("RGB", (columns * (cell_w + pad) + pad, rows * (cell_h + label + pad) + pad), (32, 36, 44))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for n, index in enumerate(order):
        x = pad + (n % columns) * (cell_w + pad)
        y = pad + (n // columns) * (cell_h + label + pad)
        thumb = thumbs[index]
        sheet.paste(thumb, (x, y + label))
        touching = index in flagged
        draw.text((x, y), f"f{index:04d} {float(index / fps):.2f}s{' BORDER' if touching else ''}",
                  fill=(255, 96, 96) if touching else (225, 228, 235), font=font)
        if touching:
            draw.rectangle((x, y + label, x + thumb.width - 1, y + label + thumb.height - 1),
                           outline=(255, 64, 64), width=2)
    return sheet


def triage_clip(video: StrPath, out_dir: StrPath, *, key: str = "auto", border_px: int = 1,
                border_min_px: int = BORDER_MIN_PX, log: Log | None = None) -> dict[str, Any]:
    """给原始视频写 raw-triage.json（video2dsprite.raw_triage.v1）和 triage-sheet.png（直接写进 `out_dir`）。

    报告尺寸、有理帧率、解出的帧数、音轨和封面图、主体碰到边框的帧（被裁掉的手脚或道具：要重新生成
    视频，不能补边），以及背景色相对声明底色的偏移。要发布到新目录、带 strict 时用 `triage`。
    """
    video, out_dir = Path(video), Path(out_dir)
    if not video.is_file():
        raise FileNotFoundError(video)
    if border_px < 1 or border_min_px < 1:
        raise ValueError("--border-px and --border-min-px must be at least 1")
    info = fa.probe(video)
    declared = _normalise_key(key)
    detection: dict[str, Any] | None = None
    thumbs_at = set(sample_indices(info["nb_frames"] or 0, TRIAGE_THUMBS))
    touching: list[dict[str, Any]] = []
    estimates: list[tuple[int, dict[str, Any]]] = []
    thumbs: dict[int, Image.Image] = {}
    count = native_frames = 0
    stream = fa.iter_rgba(video)
    try:
        for index, frame in enumerate(stream):
            count += 1
            if index in thumbs_at:
                thumbs[index] = _thumbnail(frame)
            key_rgb = None
            if (frame[..., 3] < 255).any():
                native_frames += 1
            else:
                if declared == "auto":
                    found, detection = _detect_key([frame], [0])
                    declared = found or "magenta"
                    detection["found"] = bool(found)
                key_rgb, estimate = fm.estimate_key(frame, declared)
                estimates.append((index, estimate))
            edges = _border_subject(frame, key_rgb, border_px)
            if sum(edges.values()) >= border_min_px:
                touching.append({"index": index, "px": sum(edges.values()),
                                 "edges": {edge: n for edge, n in edges.items() if n}})
            if log and (index + 1) % 50 == 0:
                log(f"  scanned {index + 1} frames")
    finally:
        stream.close()
    if not count:
        raise FrameInputError(f"no frames decoded from {video.name}")
    fps_text = info["fps_rational"]
    if fps_text is None and info["duration"]:
        fps_text = raster.rational_fps(count, max(1, round(info["duration"] * 1000)))
    if fps_text is None:
        raise ValueError(f"{video.name} reports no frame rate or duration")
    drift = None
    if estimates:
        valid = [np.asarray(estimate["key"], np.float32) for _, estimate in estimates if estimate["valid"]]
        declared_rgb = np.asarray(estimates[0][1]["declared_rgb"], np.float32)
        median = np.median(np.stack(valid), axis=0) if valid else declared_rgb
        drift = {"declared": declared, "declaredRgb": estimates[0][1]["declared_rgb"],
                 "estimated": _round_key(median),
                 "distance": round(float(np.linalg.norm(median - declared_rgb)), 2),
                 "spread": round(max((float(np.linalg.norm(key - median)) for key in valid), default=0.0), 2),
                 "framesEstimated": len(estimates),
                 "invalidFrames": [index for index, estimate in estimates if not estimate["valid"]]}
        if detection is not None:
            drift["detected"] = detection
    flagged = [row["index"] for row in touching]
    checks: list[dict[str, Any]] = [
        {"id": "border_touch_frames", "status": "warn" if flagged else "pass", "value": flagged, "threshold": []},
        {"id": "audio_streams", "status": "warn" if info["audio_streams"] else "pass",
         "value": info["audio_streams"], "threshold": 0},
        {"id": "frame_count", "status": "pass" if count == info["nb_frames"] else "warn",
         "value": {"decoded": count, "container": info["nb_frames"]}, "threshold": "decoded == container"},
    ]
    if drift is None:
        checks.append({"id": "key_drift", "status": "skipped", "value": None, "threshold": None})
    else:
        drifting = bool(drift["invalidFrames"]) or drift["spread"] > fm.KEY_TOLERANCE / 2
        checks.append({"id": "key_drift", "status": "warn" if drifting else "pass",
                       "value": {"distance": drift["distance"], "spread": drift["spread"],
                                 "invalidFrames": len(drift["invalidFrames"])},
                       "threshold": {"spread": fm.KEY_TOLERANCE / 2, "invalidFrames": 0}})
    statuses = {check["status"] for check in checks}
    outputs = []
    if thumbs:
        sheet = out_dir / TRIAGE_SHEET
        raster.save_png(_contact_sheet(thumbs, set(flagged), Fraction(fps_text)), sheet)
        outputs.append(files.file_ref(sheet, out_dir))
    report: dict[str, Any] = {
        "schema": TRIAGE_SCHEMA,
        "size": [info["width"], info["height"]],
        "fps": fps_text,
        "frames": count,
        "audioStreams": info["audio_streams"],
        "borderTouchFrames": flagged,
        "codec": info["codec"],
        "pixFmt": info["pix_fmt"],
        "duration": info["duration"],
        "hasAlpha": info["has_alpha"],
        "nativeAlphaFrames": native_frames,
        "attachedPics": info["attached_pics"],
        "audio": info["audio"],
        "nbFramesContainer": info["nb_frames"],
        "border": {"ringPx": border_px, "minPx": border_min_px, "touches": touching},
        "rule": "If the raw clip crops a limb, weapon or prop inside the action you need, regenerate it; "
                "padding cannot restore missing pixels.",
        "status": "fail" if "fail" in statuses else "warn" if "warn" in statuses else "needs-visual-review",
        "method": (f"ffprobe stream listing (forge_av.probe), then every decoded frame (forge_av.iter_rgba): subject "
                   f"pixels on the outer {border_px} px ring are alpha >= 16 on transparent frames, else farther than "
                   "48 RGB from the frame's border-ring key estimate (forge_matte.estimate_key) and leaning less than "
                   f"half as far to the key's channels; a frame touches when {border_min_px} or more ring pixels are "
                   "subject. Key drift compares the per-frame estimates with the declared key."),
        "notProven": [
            "A clean border does not prove the subject is complete, on-model or that its motion is usable.",
            "Border touches are judged by colour on the outer ring; key-coloured props or haze at the border can "
            "hide or fake a touch.",
            "Audio and cover art are only reported; extract and process drop them.",
        ],
        "checks": checks,
        "inputs": [files.file_ref(video, out_dir)],
        "outputs": outputs,
        "tool": {"name": "video2dsprite.py triage", "version": TOOL_VERSION},
    }
    if drift is not None:  # a clip with native alpha has no backdrop key to drift
        report["keyDrift"] = drift
    if thumbs:
        report["overview"] = {"file": TRIAGE_SHEET, "frames": sorted(thumbs)}
    files.write_json(out_dir / TRIAGE_REPORT, report)
    return report


# --------------------------------------------------------------------------- key plan

def _keyed_master(pixels: U8) -> tuple[U8 | None, dict[str, Any]]:
    """The master with its backdrop removed, for listing design colours at risk (D33).

    A master with transparency is used as it is. An opaque master is keyed first, as ``clean
    --reference`` keys an opaque reference: on a magenta, green or blue backdrop (the declared key whose
    border-ring estimate is valid and holds at least half of the ring within 48 RGB) with
    forge_matte.key_still's soft matte;
    on another uniform backdrop (white, grey: at least half of the 8 px border ring within 48 RGB of its
    median) the subject is every pixel farther than 48 from that colour and more than 2 px inside it, as
    forge_matte.choose_key_color reads an opaque master. Otherwise (no uniform backdrop) None.
    """
    if (pixels[..., 3] < 255).any():
        return pixels, {"method": "alpha"}
    best: tuple[str, dict[str, Any]] | None = None
    for name in fm.DECLARED_KEYS:
        _, estimate = fm.estimate_key(pixels, name)
        if estimate["valid"] and estimate["ring_share"] >= 0.5 and (
                best is None or estimate["ring_share"] > best[1]["ring_share"]):
            best = (name, estimate)
    if best is not None:
        keyed, info = fm.key_still(pixels, quality="soft", key=best[0])
        if info["quality"] != "native_alpha":
            return np.asarray(keyed, dtype=np.uint8), {"method": "soft matte (forge_matte.key_still)",
                                                       "backdrop": best[0], "backdrop_rgb": _round_key(best[1]["key"])}
    height, width = pixels.shape[:2]
    ring = min(8, max(1, height // 2), max(1, width // 2))
    border = np.ones((height, width), bool)
    border[ring:height - ring, ring:width - ring] = False
    samples = pixels[..., :3][border].astype(np.float32)
    backdrop = np.median(samples, axis=0)
    if np.mean(np.sqrt(((samples - backdrop) ** 2).sum(-1)) <= fm.KEY_TOLERANCE) < 0.5:
        return None, {"method": "none", "reason": "the master has no transparency and no uniform backdrop"}
    near = np.sqrt(((pixels[..., :3].astype(np.float32) - backdrop) ** 2).sum(-1)) <= fm.KEY_TOLERANCE
    inside = raster.distance_to(near, 2) > 2
    if not inside.any():
        return None, {"method": "none", "reason": "the master is all backdrop"}
    keyed_pixels = pixels.copy()
    keyed_pixels[~inside] = 0
    return keyed_pixels, {"method": "backdrop distance", "backdrop_rgb": _round_key(backdrop)}


def key_plan(master: StrPath, candidates: Sequence[str] = KEY_PLAN_CANDIDATES, *,
             strict: bool = False) -> dict[str, Any]:
    """出视频之前，按定稿图推荐抠图底色（Dusk prepare-actors.py L18）。

    定稿图主体里超过 0.5% 的像素对某个底色的偏向度达到 40 时，这个底色被否掉（matte.choose_key_color）：
    紫色、紫罗兰、粉色的设计会否掉品红。返回推荐的底色（`key`、`hex`、`rgb`、`process_key`）、写进视频
    提示词的背景句（`background_sentence`）、每个候选的判定（`candidates`），以及用推荐底色时视频软边抠图
    仍会抠掉的设计色（`design_colours_at_risk`，每条 `{"from", "px", ...}`；定稿图不透明且没有均匀背景时
    为 None 并附 `note`）。不透明的定稿图先按它自己的背景抠掉（D33，见 _keyed_master），所以背景色不会被列出。
    所有候选都和设计撞色时 `status` 是 conflict：`strict` 时抛 ValueError，否则在 `warnings` 里说明。
    """
    names = [_normalise_key(candidate) for candidate in candidates]
    if not names or "auto" in names:
        raise ValueError("--candidates lists magenta, green, blue or #rrggbb keys")
    image, info = raster.load_rgba(master)
    pixels = np.asarray(image, dtype=np.uint8)
    choice = fm.choose_key_color(pixels, names)
    name = choice["key"] if choice["key"] in fm.DECLARED_KEYS else "key"
    plan: dict[str, Any] = {
        "master": {"path": Path(master).name, "sha256": info["sha256"]},
        "key": choice["key"], "hex": choice["hex"], "rgb": choice["rgb"], "status": choice["status"],
        "background_sentence": (f"Keep everything behind the subject a {choice['prompt_background']}: no floor, "
                                "contact shadow, horizon, reflection, background objects, text or "
                                f"{name}-coloured light."),
        "prompt_background": choice["prompt_background"],
        "process_key": choice["key"],
        "candidates": choice["candidates"],
        "rule": choice["rule"],
        "subject_px": choice["subject_px"],
    }
    subject, keying = _keyed_master(pixels)
    if subject is not None:
        _, risk = fm.protect_design_colours(subject, choice["rgb"])
        plan["design_colours_at_risk"] = sorted(risk["colors"], key=lambda row: -row["px"])[:8]
        plan["unprotectable_colours"] = risk["unprotectable"][:8]
    else:
        plan["design_colours_at_risk"] = None
        plan["note"] = f"{keying['reason']}; pass a keyed (RGBA) master to list design colours at risk"
    plan["master_keying"] = keying
    warnings = []
    if plan["status"] != "ok":
        message = (f"every candidate key fights the master's colours; {plan['key']} overlaps least "
                   "(protect or recolour the overlapping design colours)")
        if strict:
            raise ValueError(message)
        warnings.append(message)
    plan["warnings"] = warnings
    return plan


# --------------------------------------------------------------------------- publishing verbs

@dataclass(frozen=True)
class SampleOptions:
    """`sample` / `process` 的抽帧选项。

    - `frame_counts`：要抽的几套帧数（每个至少 1）。
    - `cell_size`、`body_height`、`foot_y`：格子边长、身体高度、脚底线（像素）。
    - `anchor`：feet（按脚底对齐）或 center。
    - `registration`：fixed（整段共用一个缩放，默认）或 legacy-per-frame（逐帧缩放，旧做法）。
    - `playback_duration`：预览 GIF 的总秒数，按帧精确分配；None 时用旧版预览速度。
    """

    frame_counts: tuple[int, ...] = (8, 16, 24, 48)
    cell_size: int = 128
    body_height: int = 100
    foot_y: int = 118
    anchor: str = "feet"
    registration: str = "fixed"
    playback_duration: float | None = None

    def validate(self) -> None:
        """检查选项；不合法时抛 ValueError。"""
        if not self.frame_counts:
            raise ValueError("at least one frame count required")
        for n in self.frame_counts:
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError(f"frame count must be >= 1, got {n}")
        if self.anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {', '.join(ANCHORS)}, got {self.anchor!r}")
        if self.registration not in REGISTRATIONS:
            raise ValueError(f"registration must be one of {', '.join(REGISTRATIONS)}, got {self.registration!r}")


@dataclass(frozen=True)
class _Warnings:
    """Collects warnings for the returned summary and forwards them to an optional log."""

    log: Log | None = None
    messages: list[str] = field(default_factory=list)

    def __call__(self, message: str) -> None:
        self.messages.append(message)
        if self.log:
            self.log(f"warning: {message}")


def _published(path: Path) -> str:
    return str(Path(path).resolve())


def _refuse_existing(final: Path) -> None:
    """Runs never overwrite: an existing output directory is refused and left exactly as it was."""
    if os.path.lexists(final):
        raise FileExistsError(f"{final} already exists; choose a new output directory (runs never overwrite)")


def _load_reference(path: Path | None) -> U8 | None:
    return None if path is None else _load_pixels(Path(path))[0]


def _fps_label(fps: float | str) -> str:
    rate = Fraction(str(fps).strip())
    return "passthrough" if rate == 0 else f"{rate.numerator}/{rate.denominator}"


def triage(video: StrPath, output_dir: StrPath, *, key: str = "auto", border_px: int = 1,
           border_min_px: int = BORDER_MIN_PX, strict: bool = False, log: Log | None = None) -> dict[str, Any]:
    """原始视频体检，发布到新目录 `output_dir`（raw-triage.json 和 triage-sheet.png，见 triage_clip）。

    主体碰边时记一条警告；`strict` 时抛 ValueError、什么也不发布。返回摘要：`output`、`metadata`
    （报告文件）、`sheet`（总览图或 None）、`status`、`size`、`fps`、`frames`、`audioStreams`、
    `borderTouchFrames`（碰边的帧数）、`keyDistance`（背景色偏移，没有时 None）、`warnings`。
    """
    final = Path(output_dir)
    _refuse_existing(final)
    warn = _Warnings(log)
    with files.staged_output(final) as stage:
        report = triage_clip(video, stage, key=key, border_px=border_px, border_min_px=border_min_px, log=log)
        touching = report["borderTouchFrames"]
        if touching:
            message = (f"the subject touches the border in {len(touching)} frame(s) ({_short_list(touching)}): "
                       "a cropped limb or prop; regenerate the clip if it is inside the action you need, never pad it")
            if strict:
                raise ValueError(message + "; nothing was published")
            warn(message)
    return {"output": _published(final), "metadata": _published(final / TRIAGE_REPORT),
            "sheet": _published(final / TRIAGE_SHEET) if "overview" in report else None, "status": report["status"],
            "size": report["size"], "fps": report["fps"], "frames": report["frames"],
            "audioStreams": report["audioStreams"], "borderTouchFrames": len(touching),
            "keyDistance": report["keyDrift"]["distance"] if "keyDrift" in report else None,
            "warnings": warn.messages}


def extract(video: StrPath, output_dir: StrPath, *, fps: float | str = 0, start: float = 0.0,
            duration: float | None = None, decoder: str = "default", alpha: str = "auto") -> dict[str, Any]:
    """把视频解成帧，发布到新目录 `output_dir`（参数见 extract_frames）。

    返回摘要：`output`、`metadata`（None）、`frames`（帧数）、`first`、`last`（首尾文件名）。
    """
    final = Path(output_dir)
    _refuse_existing(final)
    with files.staged_output(final) as stage:
        frames = extract_frames(video, stage, fps=fps, start=start, duration=duration, decoder=decoder, alpha=alpha)
    return {"output": _published(final), "metadata": None, "frames": len(frames), "first": frames[0].name,
            "last": frames[-1].name}


def clean(raw_dir: StrPath, output_dir: StrPath, options: MatteOptions | None = None, *,
          log: Log | None = None) -> dict[str, Any]:
    """把 `raw_dir` 里的帧抠图，发布到新目录 `output_dir`（clean_0000.png 起的帧和 matte-report.json）。

    抠图质检不过时：`options.strict` 抛 ValueError、什么也不发布；否则照常发布并记警告。返回摘要：
    `output`、`metadata`（抠图报告文件）、`frames`、`matte`、`key`、`status`、`flips_per_frame_pair`、
    `seconds_per_frame`、`warnings`（档案偏离、抠图计划和质检的警告）。
    """
    options = options or MatteOptions()
    warn = _Warnings(log)
    settings, profile = matte_settings(options, warn=warn)
    reference = _load_reference(options.reference)
    final = Path(output_dir)
    _refuse_existing(final)
    started = time.perf_counter()
    with files.staged_output(final) as stage:
        report = key_frames(raw_dir, stage, settings, reference=reference, profile=profile,
                            tool="video2dsprite.py clean", log=log, workers=options.workers)
        warn.messages.extend(report["warnings"])
        gate = _check_matte_gate(report, settings)
        if gate:
            warn(gate)
    return {"output": _published(final), "metadata": _published(final / MATTE_REPORT),
            "frames": report["frames_total"], "matte": report["mode"], "key": report["key"],
            "status": report["status"], "flips_per_frame_pair": report.get("flips_per_frame_pair"),
            "seconds_per_frame": round((time.perf_counter() - started) / report["frames_total"], 3),
            "warnings": warn.messages}


def sample(clean_dir: StrPath, output_dir: StrPath, options: SampleOptions | None = None, *,
           log: Log | None = None) -> dict[str, Any]:
    """从抠好的帧等距抽几套精灵帧，发布到新目录 `output_dir`（sprite/、pipeline-meta.json、README.txt）。

    pipeline-meta.json 里的路径都相对输出目录。返回摘要：`output`、`metadata`、`sets`（每套的 `count`、`gif`）。
    """
    options = options or SampleOptions()
    options.validate()
    clean_dir = Path(clean_dir)
    final = Path(output_dir)
    _refuse_existing(final)
    with files.staged_output(final) as stage:
        meta = sample_and_export(clean_dir, stage, options.frame_counts, cell=options.cell_size,
                                 body_height=options.body_height, foot_y=options.foot_y, anchor=options.anchor,
                                 registration=options.registration, duration=options.playback_duration, log=log)
        full = {"mode": "sample", "tool": {"name": "video2dsprite.py sample", "version": TOOL_VERSION},
                "clean_dir": files.manifest_path(clean_dir, stage), **meta}
        if (clean_dir / MATTE_REPORT).is_file():
            full["matte_report"] = files.file_ref(clean_dir / MATTE_REPORT, stage)
        files.write_json(stage / PIPELINE_META, full)
        write_readme(stage, full)
    return {"output": _published(final), "metadata": _published(final / PIPELINE_META),
            "sets": [{"count": s["count"], "gif": s["gif"]} for s in meta["sets"]]}


def process(video: StrPath, output_dir: StrPath, *, name: str = "clip", fps: float | str = 0, start: float = 0.0,
            duration: float | None = None, alpha: str = "auto", decoder: str = "default",
            matte: MatteOptions | None = None, sampling: SampleOptions | None = None,
            log: Log | None = None) -> dict[str, Any]:
    """视频 → 抠好的帧：解帧、抠图、抽帧一步做完，发布到新目录 `output_dir`。

    目录里有 frames-raw/（解出的帧）、frames-clean/（抠好的帧和 matte-report.json）、sprite/（抽出的几套帧）、
    pipeline-meta.json（它的 matte 一块就是抠图报告）和 README.txt。`fps`、`start`、`duration`、`alpha`、
    `decoder` 是解帧参数（见 extract_frames）；截取了片段时，自动内部去溢色仍按整段视频判断。`matte` 是抠图
    选项（软边抠图、保护颜色、角色抠图档案等，见 MatteOptions），`sampling` 是抽帧选项。抠图质检不过时
    `matte.strict` 抛 ValueError、什么也不发布，否则照常发布并记警告。

    返回摘要：`output`、`metadata`、`outputs`（各部分的绝对路径）、`frames`、`matte`（mode、status、key、
    opaque_key_px、enclosed_key_pockets、flips_per_frame_pair）、`sets`、`key_seconds_per_frame`、`warnings`。
    """
    matte = matte or MatteOptions()
    sampling = sampling or SampleOptions()
    warn = _Warnings(log)
    settings, profile = matte_settings(matte, warn=warn)
    sampling.validate()
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(video)
    reference = _load_reference(matte.reference)
    final = Path(output_dir)
    _refuse_existing(final)
    with files.staged_output(final) as stage:
        probe = fa.probe(video)
        if log:
            log(f"extract {video.name}")
        frames = extract_frames(video, stage / RAW_DIR, fps=fps, start=start, duration=duration,
                                decoder=decoder, alpha=alpha)
        trimmed = bool(start) or duration is not None
        wants_rule = settings.key_mode != "none" and (settings.matte == "soft" or settings.despill_mode == "auto")
        despill_sample = sample_source_frames(video, probe["nb_frames"] or 0) if trimmed and wants_rule else None
        if log:
            log(f"key {len(frames)} frames ({settings.matte} matte)")
        started = time.perf_counter()
        report = key_frames(stage / RAW_DIR, stage / CLEAN_DIR, settings, reference=reference, profile=profile,
                            despill_sample=despill_sample, tool="video2dsprite.py process", log=log,
                            workers=matte.workers)
        key_seconds = time.perf_counter() - started
        warn.messages.extend(report["warnings"])
        gate = _check_matte_gate(report, settings)
        if gate:
            warn(gate)
        if log:
            log(f"sample counts={list(sampling.frame_counts)}")
        meta_sample = sample_and_export(
            clean_dir=stage / CLEAN_DIR,
            out_dir=stage,
            frame_counts=sampling.frame_counts,
            cell=sampling.cell_size,
            body_height=sampling.body_height,
            foot_y=sampling.foot_y,
            anchor=sampling.anchor,
            registration=sampling.registration,
            duration=sampling.playback_duration,
            log=log,
        )
        outputs = {"frames_raw": RAW_DIR, "frames_clean": CLEAN_DIR, "matte_report": f"{CLEAN_DIR}/{MATTE_REPORT}",
                   "sprite": "sprite", "readme": "README.txt"}
        meta = {
            "skill": "video2dsprite",
            "platform": "provider-independent offline processor",
            "tool": {"name": "video2dsprite.py process", "version": TOOL_VERSION},
            "name": name,
            "video": files.file_ref(video, stage),
            "probe": {key: probe[key] for key in ("codec", "width", "height", "pix_fmt", "fps_rational",
                                                  "nb_frames", "duration", "has_alpha", "audio_streams",
                                                  "attached_pics")},
            "extract": {"fps": _fps_label(fps), "start": start, "duration": duration,
                        "alpha": "auto" if decoder == "libvpx-vp9" else alpha,
                        "naming": "frame_000000.png onwards (0-based)"},
            "raw_frames": len(frames),
            "cell_size": sampling.cell_size,
            "body_height": sampling.body_height,
            "foot_y": sampling.foot_y,
            "anchor": sampling.anchor,
            "matte": {**{key: value for key, value in report.items() if key not in ("inputs", "outputs")},
                      "report_file": outputs["matte_report"]},
            **meta_sample,
            "outputs": outputs,
        }
        files.write_json(stage / PIPELINE_META, meta)
        write_readme(stage, meta)
    return {"output": _published(final), "metadata": _published(final / PIPELINE_META),
            "outputs": {key: _published(final / relative) for key, relative in outputs.items()},
            "frames": len(frames),
            "matte": {key: report.get(key) for key in ("mode", "status", "key", "opaque_key_px",
                                                       "enclosed_key_pockets", "flips_per_frame_pair")},
            "sets": [{"count": s["count"], "gif": s["gif"]} for s in meta_sample["sets"]],
            "key_seconds_per_frame": round(key_seconds / len(frames), 3),
            "warnings": warn.messages}
