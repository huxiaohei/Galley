"""视频读写：用 ffmpeg / ffprobe 解码、编码、探测视频，并检查容器。

动画流水线里所有碰视频的地方都走这里：

* 能力检查：``ffmpeg_info()`` / ``encoder_problems()`` 实际跑一遍来证明能力，不信
  ``ffmpeg -encoders`` 的文字：一帧半透明的 VP9 要经编码、libvpx-vp9 解码后透明度还在，
  libx264 要真能编出能解回来的文件。``galley config check`` 用它。
* 探测：``probe()`` 描述真正的视频流。封面图（attached picture）和音轨只计数，不会当成视频。
* 解码：``extract_frames``、``iter_rgba``、``decode_rgba`` 保留原始时序（passthrough），
  WebM 的透明度用 libvpx 解（自带的 VP8/VP9 解码器会悄悄丢掉透明度平面）。
* 编码：VP9 透明 WebM；打包透明度的 H.264（左 RGB、右透明度，两半补成偶数像素，
  BT.709 有限范围，faststart）；和循环对齐的闭合 GOP H.264。帧率是有理数，上限 60。
  透明处的颜色先从边缘渗进来（edge bleed），4:2:0 色度下软边才不发黑；ffmpeg 缩放时预乘。
* 容器检查：moov 是否在 mdat 前、包数、时长、DTS 是否递增。

子进程一律关掉 stdin，输出按 UTF-8 解码（出错的字节替换掉）。失败抛 ``ForgeAVError``
（RuntimeError 的子类），带 ffmpeg 报错的 ASCII 结尾。编码结果字节确定，从不替换已有文件，
也不留下半截文件。要求 ffmpeg 5.1 以上。

ffmpeg / ffprobe 用 ``galley.core.media`` 查找（PATH 找不到时看 Homebrew 目录）；配置里写了
ffmpeg 的完整路径时先调 ``set_ffmpeg_path``。帧文件用 ``raster.load_rgba`` 读，编好的文件用
``files.publish_file_no_replace`` 发布（D30）。

上游：shared/forge_av.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import IO, Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from galley.core import files as core_files
from galley.core import media
from galley.core.errors import InputError
from galley.core.files import StrPath
from galley.image import raster

FORGE_AV_API_VERSION = "1"
DEFAULT_TIMEOUT = 300.0
MAX_FPS = 60
PACKED_LAYOUT = "rgb-left-alpha-right"
ALPHA_MODES = ("auto", "on", "off")
DECODE_PIXEL_BUDGET = 1 << 28  # about 1 GiB of RGBA frames
# Alpha encoders fill colour under alpha 0 up to this many px from the subject.
# Invisible after compositing, it halves soft-edge error from 4:2:0 chroma
# (antialiased 320 px sprite, translucent-edge RGB MAE 20.0 -> 4.2).
EDGE_BLEED_PX = 3

# The native VP8/VP9 decoders ignore WebM's alpha side channel; libvpx keeps it.
_ALPHA_DECODERS = {"vp8": "libvpx", "vp9": "libvpx-vp9"}
_ALPHA_PIX_FMT = re.compile(r"^(yuva|gbrap|ya\d|rgba|bgra|argb|abgr|ayuv|vuya|pal8)")
_FFMPEG_GLOBAL = ("-hide_banner", "-loglevel", "error", "-nostdin", "-n")
# Bitexact muxing (no random WebM UIDs, no version tags) plus the fixed encoder
# thread counts below make identical frames give identical bytes.
_DETERMINISTIC_MUX = ("-map_metadata", "-1", "-fflags", "+bitexact")
_BT709_TAGS = ("-color_range", "tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709")

Frame = NDArray[np.uint8]
Rate = int | float | str | Fraction | np.integer[Any]
FrameSource = StrPath | Image.Image | NDArray[Any]
Frames = StrPath | NDArray[Any] | Iterable[FrameSource]
"""编码器的输入：PNG 帧的文件夹，(帧, 高, 宽, 通道) 数组，或一串数组 / PIL 图 / 图片路径。"""

_ffmpeg_setting = {"configured": ""}  # set_ffmpeg_path 改它


class ForgeAVError(RuntimeError):
    """ffmpeg / ffprobe 找不到、失败、超时，或者产出了不能用的结果。"""


# ---------------------------------------------------------------- 找程序

def set_ffmpeg_path(configured: str = "") -> None:
    """用配置里写的 ffmpeg 完整路径（ffprobe 取它旁边的同名程序）；空字符串表示自动查找。"""
    _ffmpeg_setting["configured"] = configured


def ffmpeg_path() -> str:
    """ffmpeg 的完整路径；找不到时抛 ForgeAVError。"""
    return _tool("ffmpeg")


def ffprobe_path() -> str:
    """ffprobe 的完整路径；找不到时抛 ForgeAVError。"""
    return _tool("ffprobe")


def _tool(name: str) -> str:
    try:
        if name == "ffmpeg":
            return media.find_ffmpeg(_ffmpeg_setting["configured"], purpose="处理不了视频")
        return media.find_ffprobe(_ffmpeg_setting["configured"], purpose="读不了视频信息")
    except InputError as exc:
        raise ForgeAVError(exc.message) from exc


def _locate(name: str) -> tuple[str | None, str | None]:
    """(路径, None) 或 (None, 找不到的原因)。"""
    try:
        return _tool(name), None
    except ForgeAVError as exc:
        return None, str(exc)


# ---------------------------------------------------------------- processes

def run(cmd: Sequence[str | os.PathLike[str]], timeout: float = DEFAULT_TIMEOUT) -> str:
    """运行 ``cmd``，返回按 UTF-8 解码的 stdout（坏字节替换掉）。

    stdin 是关着的，ffmpeg 不会卡在等键盘输入上。程序不存在、超时、退出码非零时抛
    ForgeAVError，带 stderr 的结尾。
    """
    argv = [str(part) for part in cmd]
    try:
        proc = subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=_positive(timeout, "timeout"))
    except FileNotFoundError as exc:
        raise ForgeAVError(f"executable not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ForgeAVError(f"{Path(argv[0]).stem} timed out after {timeout:g} s") from exc
    if proc.returncode:
        raise ForgeAVError(_failure(argv, proc.returncode, proc.stderr or proc.stdout))
    return proc.stdout


class _Child:
    """A watched ffmpeg child process: killed on timeout or when left early.

    stderr goes to ``errors`` (a temporary file the caller opens and closes).
    """

    def __init__(self, argv: list[str], errors: IO[bytes], *, stdin: int, stdout: int, timeout: float) -> None:
        self.argv, self.timeout = argv, _positive(timeout, "timeout")
        self.expired = threading.Event()
        self._errors = errors
        try:
            self.proc = subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=errors)
        except FileNotFoundError as exc:
            raise ForgeAVError(f"executable not found: {argv[0]}") from exc
        self._timer = threading.Timer(self.timeout, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self) -> None:
        self.expired.set()
        self.proc.kill()

    def __enter__(self) -> _Child:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._timer.cancel()
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe:
                with contextlib.suppress(OSError):
                    pipe.close()

    def finish(self) -> None:
        """Wait for exit; raise ForgeAVError on a timeout or a non-zero status."""
        code = self.proc.wait()
        if self.expired.is_set():
            raise ForgeAVError(f"{Path(self.argv[0]).stem} timed out after {self.timeout:g} s")
        if code:
            self._errors.seek(0)
            raise ForgeAVError(_failure(self.argv, code, self._errors.read().decode("utf-8", "replace")))


def bounce(source: StrPath, out: StrPath, timeout: float = DEFAULT_TIMEOUT) -> Path:
    """原片后面接上它的倒放，写成 ``out``（H.264，近乎无损）：拿关键帧当尾帧拍的单次动作，视频停在打击的
    姿势上，倒放回去就是回收，打击点正好在正中。"""
    target = Path(out)
    run([ffmpeg_path(), "-y", "-v", "error", "-i", str(source), "-filter_complex",
         "[0:v]reverse[r];[0:v][r]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-an",
         "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(target)], timeout)
    return target


def join(parts: Sequence[StrPath], out: StrPath, *, bounce: bool = False,
         timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """分段拍的几段片子按顺序接成一段，写成 ``out``（H.264，近乎无损）；``bounce`` 时再接上整段的倒放。
    后一段的第一帧和前一段的最后一帧是同一张关键帧，接的时候去掉；各段换成第一段的大小和帧率。

    返回 ``{"path", "frames", "marks"}``：``frames`` 是接好后的帧数（估的，按各段的帧数和帧率算），
    ``marks`` 是每段的最后一帧（也就是每张关键帧）落在整段的第几成（帧号 / 帧数）。"""
    if not parts:
        raise ValueError("join needs at least one part")
    infos = [probe(p) for p in parts]
    width, height = infos[0]["width"], infos[0]["height"]
    rate = infos[0].get("fps_rational") or "30/1"
    base = float(Fraction(str(rate)))
    chains: list[str] = []
    counts: list[int] = []
    for i, info in enumerate(infos):
        own = float(Fraction(str(info.get("fps_rational") or rate)))
        frames = max(1, round(int(info.get("nb_frames") or 1) * base / own))
        counts.append(frames if i == 0 else max(1, frames - 1))
        trim = ",trim=start_frame=1" if i else ""
        chains.append(f"[{i}:v]fps={rate},scale={width}:{height},setsar=1{trim},setpts=PTS-STARTPTS[p{i}]")
    joined = "".join(f"[p{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0"
    if bounce:
        graph = ";".join([*chains, f"{joined}[j]", "[j]split[a][b]", "[b]reverse[r]",
                          "[a][r]concat=n=2:v=1:a=0[v]"])
    else:
        graph = ";".join([*chains, f"{joined}[v]"])
    argv = [ffmpeg_path(), "-y", "-v", "error"]
    for p in parts:
        argv += ["-i", str(p)]
    target = Path(out)
    run([*argv, "-filter_complex", graph, "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "8",
         "-pix_fmt", "yuv420p", str(target)], timeout)
    forward = sum(counts)
    total = forward * 2 if bounce else forward
    ends = [sum(counts[:i + 1]) - 1 for i in range(len(counts))]
    return {"path": str(target), "frames": total, "marks": [round(e / total, 6) for e in ends]}


def _feed(argv: list[str], chunks: Iterable[bytes], timeout: float) -> None:
    """Run ffmpeg with ``chunks`` streamed to stdin (one frame in memory at a time)."""
    with (tempfile.TemporaryFile() as errors,
          _Child(argv, errors, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, timeout=timeout) as child):
        stdin = child.proc.stdin
        if stdin is None:
            raise ForgeAVError("ffmpeg stdin is not a pipe")
        for chunk in chunks:
            try:
                stdin.write(chunk)
            except OSError:  # ffmpeg exited early (EPIPE, or EINVAL on Windows); stderr says why
                break
        with contextlib.suppress(OSError):
            stdin.close()
        child.finish()


def _unlink_settled(path: Path, *, attempts: int = 60, delay: float = 0.05) -> None:
    """Remove ``path`` if present. On Windows, retry for up to 3 s while another process holds it.

    A killed ffmpeg can release its output a moment after exiting, and real-time antivirus
    scans briefly lock fresh files. Without the retry, cleanup would leave a partial file behind.
    """
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if os.name != "nt" or attempt == attempts - 1:
                raise
            time.sleep(delay)


def _stream_frames(argv: list[str], shape: tuple[int, int, int],
                   timeout: float) -> Generator[Frame]:
    """Yield writable uint8 frames of ``shape`` from ffmpeg's rawvideo stdout."""
    size = shape[0] * shape[1] * shape[2]
    with (tempfile.TemporaryFile() as errors,
          _Child(argv, errors, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=timeout) as child):
        if child.proc.stdout is None:
            raise ForgeAVError("ffmpeg stdout is not a pipe")
        stdout = cast(_ReadInto, child.proc.stdout)  # Popen's default buffered reader has readinto
        while True:
            frame: Frame = np.empty(shape, np.uint8)
            got = _read_exact(stdout, memoryview(frame).cast("B"))
            if not got:
                break
            if got != size:
                child.finish()
                raise ForgeAVError(f"truncated frame from ffmpeg: {got} of {size} bytes")
            yield frame
        child.finish()


class _ReadInto(Protocol):
    def readinto(self, buffer: memoryview, /) -> int | None: ...


def _read_exact(stream: _ReadInto, view: memoryview) -> int:
    filled = 0
    while filled < len(view):
        count = stream.readinto(view[filled:])
        if not count:
            break
        filled += count
    return filled


def _failure(argv: Sequence[str], code: int, output: str) -> str:
    tail = output.strip()[-4000:].encode("ascii", "backslashreplace").decode("ascii")
    return f"{Path(argv[0]).stem} exited with status {code}: {tail or 'no error output'}"


def _ffprobe_json(args: Sequence[str]) -> dict[str, Any]:
    text = run([_tool("ffprobe"), "-v", "error", "-of", "json", *args])
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        raise ForgeAVError(f"ffprobe returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ForgeAVError("ffprobe returned JSON that is not an object")
    return data


# ---------------------------------------------------------------- 能力检查

def ffmpeg_info() -> dict[str, Any]:
    """找到 ffmpeg / ffprobe，并实际跑一遍证明它们能做什么（按这对程序的路径缓存）。

    键：``ffmpeg``、``ffprobe``（路径或 None）、``version``，以及 ``functional``：
    ``vp9_alpha``（一帧半透明的 VP9 经本模块的编码器和 libvpx-vp9 解码后透明度还在）、
    ``libx264``（本模块打包透明度的 H.264 能编出来并解回去）。``errors`` 说明每一项没通过的原因。
    返回的是副本，随便改。
    """
    return copy.deepcopy(_probe_capabilities(*_locate("ffmpeg"), *_locate("ffprobe")))


def encoder_problems() -> dict[str, str]:
    """视频编解码能力里缺了什么：空字典表示 ffmpeg、ffprobe、VP9 透明度、libx264 都能用。

    键是 ``ffmpeg``、``ffprobe``、``version``、``vp9_alpha``、``libx264`` 里没通过的几项，值是原因。
    给 ``galley config check`` 这类只想知道"能不能用、为什么不能用"的地方。
    """
    return dict(ffmpeg_info()["errors"])


@functools.lru_cache(maxsize=4)
def _probe_capabilities(ffmpeg: str | None, ffmpeg_missing: str | None,
                        ffprobe: str | None, ffprobe_missing: str | None) -> dict[str, Any]:
    errors: dict[str, str] = {}
    functional = {"vp9_alpha": False, "libx264": False}
    info: dict[str, Any] = {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "version": None,
                            "functional": functional, "errors": errors}
    if not ffprobe:
        errors["ffprobe"] = ffprobe_missing or "ffprobe not found"
    if not ffmpeg:
        errors["ffmpeg"] = ffmpeg_missing or "ffmpeg not found"
        return info
    try:
        banner = run([ffmpeg, "-hide_banner", "-version"], timeout=30).split()
        info["version"] = banner[2] if banner[:2] == ["ffmpeg", "version"] and len(banner) > 2 else None
    except ForgeAVError as exc:
        errors["version"] = str(exc)
    with tempfile.TemporaryDirectory(prefix="galley-video-probe-") as tmp:
        for name, check in (("vp9_alpha", _check_vp9_alpha), ("libx264", _check_libx264)):
            try:
                check(ffmpeg, Path(tmp))
                functional[name] = True
            except ForgeAVError as exc:
                errors[name] = str(exc)
    return info


def _probe_frame(size: int = 32) -> Frame:
    """Left half transparent, right half opaque orange."""
    frame = np.zeros((size, size, 4), np.uint8)
    frame[:, size // 2:] = (224, 96, 32, 255)
    return frame


def _check_vp9_alpha(ffmpeg: str, folder: Path, decoder: str = "libvpx-vp9") -> None:
    """Raise ForgeAVError unless a VP9 alpha frame round-trips through ``decoder``."""
    frame = _probe_frame()
    movie = folder / f"probe-{decoder}.webm"
    encode_vp9_alpha([frame], movie, 1, timeout=60)
    argv = [ffmpeg, *_FFMPEG_GLOBAL, "-c:v", decoder, "-i", str(movie),
            "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]
    decoded = list(_stream_frames(argv, (frame.shape[0], frame.shape[1], frame.shape[2]), 60))
    if len(decoded) != 1:
        raise ForgeAVError(f"VP9 alpha probe decoded {len(decoded)} frames, expected 1")
    alpha = decoded[0][..., 3].astype(np.float64)
    quarter = frame.shape[1] // 4
    clear, solid = alpha[:, :quarter].mean(), alpha[:, -quarter:].mean()
    if clear > 16 or solid < 239:
        raise ForgeAVError(f"VP9 alpha did not survive a {decoder} decode "
                           f"(transparent mean {clear:.0f}, opaque mean {solid:.0f})")


def _check_libx264(ffmpeg: str, folder: Path) -> None:
    """Raise ForgeAVError unless the libx264 packed encode decodes again."""
    movie = folder / "probe-libx264.mp4"
    width, height = encode_packed_alpha([_probe_frame()] * 2, movie, 1, keyint=1, timeout=60)["encodedSize"]
    argv = [ffmpeg, *_FFMPEG_GLOBAL, "-i", str(movie), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    decoded = list(_stream_frames(argv, (height, width, 3), 60))
    if len(decoded) != 2:
        raise ForgeAVError(f"libx264 probe decoded {len(decoded)} frames, expected 2")


# ---------------------------------------------------------------- probing

def probe(path: StrPath) -> dict[str, Any]:
    """描述 ``path`` 的主视频流；封面图（attached picture）跳过。

    键：``codec``；``width``/``height``（按容器旋转后的显示尺寸，也就是 decode_rgba 给出的大小）；
    ``pix_fmt``（ffprobe 原样报的，VP9 透明也显示 yuv420p）；``fps_rational``（"分子/分母" 或 None）；
    ``nb_frames``（容器里的帧数，没有时数包，见 ``nb_frames_source``）；``duration``（视频流的秒数，
    不是视频和音频里较长的那个）；``vp9_alpha``；``alpha_mode``（WebM 的 AlphaMode，VP8 或 VP9）；
    ``has_alpha``；``rotation``；``stream_index``；``audio_streams``（音轨数）和逐条的 ``audio``；
    ``attached_pics``（封面图流数）；``format``；``path``。
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    data = _ffprobe_json(["-show_streams", "-show_format", str(source)])
    streams: list[dict[str, Any]] = data.get("streams") or []
    video = _main_video_stream(streams, source)
    tags = {str(key).lower(): value for key, value in (video.get("tags") or {}).items()}
    codec, pix_fmt = video.get("codec_name"), video.get("pix_fmt")
    alpha_mode = str(tags.get("alpha_mode", "")).strip() == "1"
    rotation = _rotation(video, tags)
    width, height = int(video["width"]), int(video["height"])
    if rotation % 180 == 90:
        width, height = height, width
    index = int(video["index"])
    nb_frames, counted_by = _positive_int(video.get("nb_frames")), "container"
    if nb_frames is None:
        nb_frames, counted_by = _count_packets(source, index), "packets"
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    return {
        "path": str(source),
        "format": (data.get("format") or {}).get("format_name"),
        "stream_index": index,
        "codec": codec,
        "width": width,
        "height": height,
        "pix_fmt": pix_fmt,
        "fps_rational": _stream_fps(video),
        "nb_frames": nb_frames,
        "nb_frames_source": counted_by,
        "duration": _stream_duration(video, tags, data.get("format") or {}),
        "rotation": rotation,
        "vp9_alpha": codec == "vp9" and alpha_mode,
        "alpha_mode": alpha_mode,
        "has_alpha": alpha_mode or bool(pix_fmt and _ALPHA_PIX_FMT.match(pix_fmt)),
        "audio_streams": len(audio),
        "audio": [{"index": int(s["index"]), "codec": s.get("codec_name"),
                   "channels": s.get("channels"), "sample_rate": _positive_int(s.get("sample_rate")),
                   "duration": _seconds_or_none(s.get("duration"))} for s in audio],
        "attached_pics": sum(1 for s in streams if s.get("codec_type") == "video" and _is_attached_pic(s)),
    }


def _main_video_stream(streams: Sequence[Mapping[str, Any]], source: Path) -> Mapping[str, Any]:
    for stream in streams:
        if stream.get("codec_type") == "video" and not _is_attached_pic(stream):
            return stream
    raise ForgeAVError(f"no video stream in {source.name}")


def _is_attached_pic(stream: Mapping[str, Any]) -> bool:
    return bool((stream.get("disposition") or {}).get("attached_pic"))


def _rotation(stream: Mapping[str, Any], tags: Mapping[str, Any]) -> int:
    for item in stream.get("side_data_list") or []:
        if "rotation" in item:
            return round(float(item["rotation"])) % 360
    try:
        return round(float(tags.get("rotate", 0))) % 360
    except (TypeError, ValueError):
        return 0


def _stream_fps(stream: Mapping[str, Any]) -> str | None:
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(str(stream.get(key) or ""))
        except (ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return _rational(rate)
    return None


def _stream_duration(stream: Mapping[str, Any], tags: Mapping[str, Any], fmt: Mapping[str, Any]) -> float | None:
    seconds = _seconds_or_none(stream.get("duration"))
    if seconds is None and tags.get("duration"):
        seconds = _clock_seconds(str(tags["duration"]))  # Matroska per-track "HH:MM:SS.nnnnnnnnn"
    if seconds is None:
        seconds = _seconds_or_none(fmt.get("duration"))
    return seconds


def _clock_seconds(text: str) -> float | None:
    parts = text.strip().split(":")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        return None
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        return None
    return values[0] * 3600 + values[1] * 60 + values[2]


def _count_packets(source: Path, index: int) -> int:
    data = _ffprobe_json(["-select_streams", str(index), "-count_packets",
                          "-show_entries", "stream=nb_read_packets", str(source)])
    streams = data.get("streams") or [{}]
    return _positive_int(streams[0].get("nb_read_packets")) or 0


# ---------------------------------------------------------------- decoding

def extract_frames(path: StrPath, out_dir: StrPath, *, fps: Rate = 0, start: float = 0,
                   duration: float | None = None, alpha: str = "auto",
                   timeout: float = DEFAULT_TIMEOUT) -> list[Path]:
    """把主视频流解码成 ``out_dir/frame_000000.png`` 起的一串 PNG。

    文件按从 0 数的帧号命名（六位数字）。``fps=0`` 保留每一帧和它原本的时序（passthrough）；
    ``fps>0`` 重采样成这个恒定帧率（数字或 "分子/分母"）。``start``/``duration`` 只留时间戳落在
    [start, start + duration) 秒里的帧（精确定位）。``alpha``：``auto`` 源有透明度就保留（WebM 透明
    用 libvpx 解），``on`` 要求必须有，``off`` 丢掉。保留透明度时出 RGBA PNG，否则 RGB。``out_dir``
    可以已存在，但里面不能有 ``frame_*.png``；失败时把已经写出的帧删掉。
    """
    source = Path(path)
    info = probe(source)
    decoder, keep_alpha = _alpha_plan(info, alpha)
    rate = _fraction(fps, "fps", allow_zero=True)
    trim = _trim_args(start, duration)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.glob("frame_*.png")):
        raise FileExistsError(f"{target} already holds frame_*.png files; extract into a fresh directory")
    timing = ["-vf", f"fps={_rational(rate)}"] if rate else ["-fps_mode", "passthrough"]
    pattern = str(target).replace("%", "%%") + os.sep + "frame_%06d.png"  # image2 expands '%'
    argv = [_tool("ffmpeg"), *_FFMPEG_GLOBAL, *decoder, *trim, "-i", str(source),
            "-map", f"0:{info['stream_index']}", "-an", "-sn", "-dn", *timing,
            "-pix_fmt", "rgba" if keep_alpha else "rgb24", "-start_number", "0", pattern]
    try:
        run(argv, timeout=timeout)
        frames = sorted(target.glob("frame_*.png"), key=_natural_key)
        if not frames:
            raise ForgeAVError(f"no frames decoded from {source.name}; check start/duration")
    except BaseException:
        for leftover in target.glob("frame_*.png"):
            _unlink_settled(leftover)
        raise
    return frames


def iter_rgba(path: StrPath, *, size: Sequence[int] | None = None, alpha: str = "auto",
              start: float = 0, duration: float | None = None,
              timeout: float = DEFAULT_TIMEOUT) -> Generator[Frame]:
    """把主视频流逐帧给出，每帧是可写的 (H, W, 4) uint8 RGBA 数组。

    内存里同时只有一帧，长片段也能不受像素预算限制地检查。参数和 decode_rgba 一样。
    ``size=(宽, 高)`` 在 ffmpeg 里缩放（保留透明度时预乘）。像素原样给出：透明处的颜色不清零。
    提前退出循环（或调 ``close()``）会杀掉 ffmpeg。
    """
    source = Path(path)
    info = probe(source)
    decoder, keep_alpha = _alpha_plan(info, alpha)
    width, height = (int(info["width"]), int(info["height"])) if size is None else _size(size)
    filters = []
    if (width, height) != (info["width"], info["height"]):
        filters.append(premultiplied_scale_filter(width, height) if keep_alpha
                       else f"scale={width}:{height}:flags=lanczos")
    if not keep_alpha:
        filters.append("format=rgb24")  # discard any source alpha: the output is opaque
    argv = [_tool("ffmpeg"), *_FFMPEG_GLOBAL, *decoder, *_trim_args(start, duration), "-i", str(source),
            "-map", f"0:{info['stream_index']}", "-an", "-sn", "-dn",
            *(["-vf", ",".join(filters)] if filters else []), "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]
    return _stream_frames(argv, (height, width, 4), timeout)


def decode_rgba(path: StrPath, *, size: Sequence[int] | None = None, alpha: str = "auto",
                start: float = 0, duration: float | None = None,
                max_pixels: int = DECODE_PIXEL_BUDGET, timeout: float = DEFAULT_TIMEOUT) -> list[Frame]:
    """把主视频流整个解码成 (H, W, 4) uint8 RGBA 数组的列表。

    时序是 passthrough（每个编码帧一个数组）。``alpha``：``auto`` 流里有透明度就解出来（VP8/VP9
    WebM 走 libvpx），``on`` 遇到不透明的源抛 ValueError，``off`` 给不透明的帧。``start``/``duration``
    只留时间落在 [start, start + duration) 秒里的帧。``size=(宽, 高)`` 在 ffmpeg 里预乘缩放。
    解出的像素总数超过 ``max_pixels`` 时抛 ValueError；长片段改用 iter_rgba() 流式处理。
    """
    budget = int(_positive(max_pixels, "max_pixels"))
    stream = iter_rgba(path, size=size, alpha=alpha, start=start, duration=duration, timeout=timeout)
    frames: list[Frame] = []
    pixels = 0
    try:
        for frame in stream:
            pixels += frame.shape[0] * frame.shape[1]
            if pixels > budget:
                raise ValueError(f"decoding {Path(path).name} exceeds max_pixels={budget}; trim with "
                                 "start/duration, pass size=, or stream with iter_rgba()")
            frames.append(frame)
    finally:
        stream.close()
    if not frames:
        raise ForgeAVError(f"no frames decoded from {Path(path).name}; check start/duration")
    return frames


def _alpha_plan(info: Mapping[str, Any], alpha: str) -> tuple[list[str], bool]:
    """Return (decoder arguments, keep alpha) for an ``alpha`` mode."""
    if alpha not in ALPHA_MODES:
        raise ValueError(f"alpha must be one of: {', '.join(ALPHA_MODES)}")
    if alpha == "on" and not info["has_alpha"]:
        raise ValueError(f"{Path(info['path']).name} has no alpha channel "
                         f"({info['codec']}, {info['pix_fmt']}); alpha='on' needs a transparent source")
    if alpha == "off" or not info["has_alpha"]:
        return [], False
    decoder = _ALPHA_DECODERS.get(info["codec"]) if info["alpha_mode"] else None
    return (["-c:v", decoder] if decoder else []), True


def _trim_args(start: float, duration: float | None) -> list[str]:
    """Input-side -ss/-t: decode-accurate and selecting frames timed in [start, start + duration)."""
    begin = _seconds(start, "start", allow_zero=True)
    args = ["-ss", repr(begin)] if begin else []
    if duration is not None:
        args += ["-t", repr(_seconds(duration, "duration", allow_zero=False))]
    return args


# ---------------------------------------------------------------- encoding

def premultiplied_scale_filter(w: int, h: int) -> str:
    """缩放直通透明度 RGBA 而不出黑边的 ffmpeg 滤镜链。

    在 16 位平面 RGB 里先用透明度预乘颜色，lanczos 缩放，再反预乘，输出 8 位直通的 ``rgba``。
    普通的 ``scale`` 把颜色和透明度分开滤波，透明像素里清零的颜色会渗进软边
    （红 255 的圆边缘量出来约 120 而不是 255）。
    """
    width, height = _size((w, h))
    return (f"format=gbrap16le,premultiply=inplace=1:planes=7,scale={width}:{height}:flags=lanczos,"
            "unpremultiply=inplace=1:planes=7,format=rgba")


def packed_geometry(width: int, height: int) -> dict[str, Any]:
    """打包透明度的几何：每一半向右、向下补成偶数像素。

    ``width``/``height`` 是逻辑帧大小；``halfWidth``/``halfHeight`` 是编码后每一半的实际大小
    （403 -> 404）。运行时在 (0, 0, width, height) 取 RGB，在 (halfWidth, 0, width, height) 取透明度。
    """
    w, h = _size((width, height))
    half_w, half_h = w + (w & 1), h + (h & 1)
    return {"layout": PACKED_LAYOUT, "width": w, "height": h,
            "halfWidth": half_w, "halfHeight": half_h, "encodedSize": [2 * half_w, half_h]}


def unpack_packed_alpha(frame: NDArray[Any], geometry: Mapping[str, Any]) -> Frame:
    """从解码出的一帧打包图还原直通 RGBA（透明度从右半的红色通道读）。"""
    if geometry.get("layout", PACKED_LAYOUT) != PACKED_LAYOUT:
        raise ValueError(f"unsupported packed layout: {geometry.get('layout')}")
    w, h, half_w = int(geometry["width"]), int(geometry["height"]), int(geometry["halfWidth"])
    data = np.asarray(frame)
    if data.ndim != 3 or data.shape[2] < 3 or half_w < w or data.shape[0] < h or data.shape[1] < half_w + w:
        raise ValueError("frame is smaller than the packed geometry")
    out = np.empty((h, w, 4), np.uint8)
    out[..., :3] = data[:h, :w, :3]
    out[..., 3] = data[:h, half_w:half_w + w, 0]
    return out


def encode_vp9_alpha(frames_or_dir: Frames, out: StrPath, fps_rational: Rate, crf: int = 28, *,
                     keyint: int | None = None, max_fps: Rate = MAX_FPS,
                     timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """把直通透明度的 RGBA 帧编码成带原生透明度平面的 VP9 WebM。

    ``frames_or_dir``：PNG 帧的文件夹（按自然顺序），或一串 (H, W, 3|4) uint8 数组、PIL 图、
    图片路径，大小都一样；要缩放先自己缩（raster.resample_rgba）。透明处的颜色做边缘渗色
    （见 EDGE_BLEED_PX）。输出 yuva420p，标 BT.709 有限范围；要用 libvpx-vp9 解（decode_rgba 会）。
    ``keyint`` 必须整除帧数，关键帧才落在循环接缝上。帧率超过 ``max_fps``（最多 60）时每个时刻取
    最近的一帧，结果里记 ``fpsCapped`` 和用到的 ``inputIndices``。返回文件名、字节数、sha256、
    尺寸、时序和关键帧序号。
    """
    clip = _Clip(frames_or_dir, fps_rational, max_fps)
    quality, gop = _crf(crf, 63), _keyint(keyint, clip.count)
    argv = [_tool("ffmpeg"), *_FFMPEG_GLOBAL, *_raw_input(clip, "rgba"), "-filter_complex_threads", "1",
            "-filter_complex", f"[0:v]{_to_bt709('yuva420p')}[v]", "-map", "[v]", "-an",
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0", "-b:v", "0",
            "-crf", str(quality), "-row-mt", "1", "-threads", "2", *_BT709_TAGS,
            *(["-g", str(gop), "-keyint_min", str(gop)] if gop else []),
            "-fps_mode", "passthrough", *_DETERMINISTIC_MUX]
    target, keyframes = _encode_file(out, "webm", argv, (_edge_bleed(f).tobytes() for _, f in clip.frames()),
                                     clip.count, gop, timeout)
    return {**_digest(target), "mimeType": "video/webm", "codec": "vp9", "alpha": "native-vp9",
            "pixFmt": "yuva420p", "width": clip.size[0], "height": clip.size[1], "crf": quality,
            "keyint": gop, "keyframes": keyframes, **clip.timing()}


def encode_packed_alpha(frames: Frames, out: StrPath, fps_rational: Rate, crf: int = 18, *,
                        keyint: int | None = None, max_fps: Rate = MAX_FPS,
                        timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """把直通 RGBA 帧编码成打包透明度的 H.264（左 RGB、右透明度）。

    给不支持 VP9 透明的浏览器和 iOS 用，由合成器把两半拼回去。每一半向右、向下用黑色补成偶数像素
    （403 -> 404，见 packed_geometry）；RGB 保持直通，不预先合到黑底上，透明处的颜色做边缘渗色。
    H.264 Main、yuv420p、BT.709 有限范围、faststart、闭合 GOP。``frames``、``keyint``、``max_fps``
    同 encode_vp9_alpha。返回打包几何（``layout``、``width``、``height``、``halfWidth``、
    ``halfHeight``、``encodedSize``）、文件名、字节数、sha256、时序和关键帧序号。
    """
    clip = _Clip(frames, fps_rational, max_fps)
    quality, gop = _crf(crf, 51), _keyint(keyint, clip.count)
    geometry = packed_geometry(*clip.size)
    half = f"{geometry['halfWidth']}:{geometry['halfHeight']}:0:0:color=black"
    graph = (f"[0:v]split=2[c][a];[c]format=rgb24,pad={half}[c2];"
             f"[a]alphaextract,format=rgb24,pad={half}[a2];"
             f"[c2][a2]hstack=inputs=2,{_to_bt709('yuv420p')}[v]")
    argv = [_tool("ffmpeg"), *_FFMPEG_GLOBAL, *_raw_input(clip, "rgba"), "-filter_complex_threads", "1",
            "-filter_complex", graph, "-map", "[v]", "-an", *_x264_args(quality, gop, True),
            "-movflags", "+faststart", "-fps_mode", "passthrough", *_DETERMINISTIC_MUX]
    target, keyframes = _encode_file(out, "mp4", argv, (_edge_bleed(f).tobytes() for _, f in clip.frames()),
                                     clip.count, gop, timeout)
    return {**_digest(target), "mimeType": "video/mp4", "codec": "h264", "profile": "main", **geometry,
            "requiresCompositor": True, "crf": quality, "keyint": gop, "keyframes": keyframes, **clip.timing()}


def encode_h264_loop(frames: Frames, out: StrPath, fps_rational: Rate, *, keyint: int | None = None,
                     closed_gop: bool = True, crf: int = 18, max_fps: Rate = MAX_FPS,
                     timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """把不透明的循环编码成 H.264，GOP 和循环接缝对齐。

    ``keyint`` 默认等于循环长度（每圈一个闭合 GOP），且必须整除帧数，所以绕回第 0 帧的地方
    一定是 GOP 边界；关掉场景切换关键帧，并在写出的文件上核对关键帧位置。对齐是必要条件不是
    充分条件：每个关键帧处编码漂移仍会跳一下（hd2d 单 GOP：解码后接缝 3.90，相邻帧 p95 1.76；
    合成的遮罩循环在任何 keyint 下都约是 p95 的 2 倍，crf 12 时降到 1.7 倍）。要以解码后的文件
    为准，接缝不过关就调低 ``crf``。帧必须不透明、宽高为偶数。H.264 Main、yuv420p、BT.709 有限
    范围、faststart。
    """
    clip = _Clip(frames, fps_rational, max_fps)
    quality, gop = _crf(crf, 51), _keyint(keyint, clip.count, default=clip.count)
    width, height = clip.size
    if width % 2 or height % 2:
        raise ValueError(f"H.264 4:2:0 needs even dimensions, got {width}x{height}; crop or pad the frames")
    argv = [_tool("ffmpeg"), *_FFMPEG_GLOBAL, *_raw_input(clip, "rgb24"), "-filter_complex_threads", "1",
            "-filter_complex", f"[0:v]{_to_bt709('yuv420p')}[v]", "-map", "[v]", "-an",
            *_x264_args(quality, gop, bool(closed_gop)), "-movflags", "+faststart",
            "-fps_mode", "passthrough", *_DETERMINISTIC_MUX]
    target, keyframes = _encode_file(out, "mp4", argv, (_opaque_rgb(i, f).tobytes() for i, f in clip.frames()),
                                     clip.count, gop, timeout)
    return {**_digest(target), "mimeType": "video/mp4", "codec": "h264", "profile": "main",
            "width": width, "height": height, "crf": quality, "keyint": gop,
            "closedGop": bool(closed_gop), "keyframes": keyframes, **clip.timing()}


class _Clip:
    """Encoder input: lazily loaded frames of one size, with the fps cap applied."""

    def __init__(self, frames: Frames, fps_rational: Rate, max_fps: Rate) -> None:
        self.sources = _frame_sources(frames)
        first = _load_frame(self.sources[0])
        self.size = (int(first.shape[1]), int(first.shape[0]))
        self.input_fps = _fraction(fps_rational, "fps_rational")
        cap = _fraction(max_fps, "max_fps")
        if cap > MAX_FPS:
            raise ValueError(f"max_fps cannot exceed {MAX_FPS}")
        self.indices, self.fps = _fps_cap(len(self.sources), self.input_fps, cap)
        self.count = len(self.indices)

    def frames(self) -> Iterator[tuple[int, Frame]]:
        for index in self.indices:
            frame = _load_frame(self.sources[index])
            if (frame.shape[1], frame.shape[0]) != self.size:
                raise ValueError(f"frame {index} is {frame.shape[1]}x{frame.shape[0]}; "
                                 f"every frame must be {self.size[0]}x{self.size[1]}")
            yield index, frame

    def timing(self) -> dict[str, Any]:
        return {"frameCount": self.count, "fps": _rational(self.fps),
                "durationMs": float(Fraction(1000 * self.count) / self.fps),
                "fpsCapped": self.fps != self.input_fps, "inputFps": _rational(self.input_fps),
                "inputFrameCount": len(self.sources), "inputIndices": list(self.indices)}


def _fps_cap(count: int, fps: Fraction, cap: Fraction) -> tuple[list[int], Fraction]:
    """Keep every frame at or below ``cap``; otherwise pick the nearest frame per 1/cap tick."""
    if fps <= cap:
        return list(range(count)), fps
    total = max(1, math.floor(count * cap / fps + Fraction(1, 2)))
    return [min(count - 1, math.floor(k * fps / cap + Fraction(1, 2))) for k in range(total)], cap


def _encode_file(out: StrPath, muxer: str, argv: list[str], chunks: Iterable[bytes], frames: int,
                 keyint: int | None, timeout: float) -> tuple[Path, list[int]]:
    """Encode into a hidden sibling, verify packets and GOPs, then publish without replacing."""
    target = Path(out)
    if target.exists():
        raise FileExistsError(f"{target} already exists; video encoders never replace files")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{uuid.uuid4().hex[:12]}.partial")
    try:
        _feed([*argv, "-f", muxer, str(partial)], chunks, timeout)
        packets = _packets(partial, 0)
        if len(packets) != frames:
            raise ForgeAVError(f"encoder wrote {len(packets)} packets for {frames} frames")
        keyframes = _keyframes(packets)
        if keyint and keyframes != list(range(0, frames, keyint)):
            raise ForgeAVError(f"keyframes at {keyframes} do not follow keyint {keyint}")
        try:
            core_files.publish_file_no_replace(partial, target)  # fsynced copy, hard-linked into place
        except FileExistsError:
            raise FileExistsError(f"{target} appeared during encoding; refusing to replace it") from None
    finally:
        _unlink_settled(partial)
    return target, keyframes


def _raw_input(clip: _Clip, pix_fmt: str) -> list[str]:
    return ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-video_size", f"{clip.size[0]}x{clip.size[1]}",
            "-framerate", _rational(clip.fps), "-i", "pipe:0"]


def _to_bt709(pix_fmt: str) -> str:
    """Full-range RGB to limited-range BT.709 ``pix_fmt``, tagged on the frames.

    ffmpeg 8 ignores -color_primaries/-color_trc unless the frames carry them,
    hence setparams; the matching output options are kept for older builds.
    """
    return (f"scale=in_range=full:out_range=tv:out_color_matrix=bt709,format={pix_fmt},"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")


def _x264_args(crf: int, keyint: int | None, closed_gop: bool) -> list[str]:
    args = ["-c:v", "libx264", "-profile:v", "main", "-preset", "fast", "-crf", str(crf),
            "-threads", "2", "-pix_fmt", "yuv420p", *_BT709_TAGS]
    if keyint:
        args += ["-g", str(keyint), "-keyint_min", str(keyint), "-sc_threshold", "0"]
    return args + (["-flags", "+cgop"] if closed_gop else ["-x264-params", "open-gop=1"])


def _edge_bleed(frame: Frame) -> Frame:
    """Straight RGBA with the colour of transparent pixels bled in from visible ones.

    Colour under alpha 0 is zeroed, then pixels within EDGE_BLEED_PX of the
    subject take the alpha-weighted mean colour of their visible 3x3
    neighbours, ring by ring. They stay fully transparent, so nothing visible
    changes, but 4:2:0 chroma and codec blocks along soft edges stop averaging
    in false black. Alpha is never touched.
    """
    out: Frame = np.where(frame[..., 3:] == 0, 0, frame).astype(np.uint8, copy=False)
    seen = out[..., 3] > 0
    if seen.all() or not seen.any():
        return out
    rows, cols = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
    y0, y1 = max(0, rows[0] - EDGE_BLEED_PX), min(out.shape[0], rows[-1] + EDGE_BLEED_PX + 1)
    x0, x1 = max(0, cols[0] - EDGE_BLEED_PX), min(out.shape[1], cols[-1] + EDGE_BLEED_PX + 1)
    view, seen = out[y0:y1, x0:x1], seen[y0:y1, x0:x1].copy()
    weight = view[..., 3].astype(np.float32) / 255
    total = view[..., :3].astype(np.float32) * weight[..., None]
    for _ in range(EDGE_BLEED_PX):
        sums, counts = _box3(total), _box3(weight)
        fill = ~seen & (counts > 0)
        if not fill.any():
            break
        colour = sums[fill] / counts[fill][:, None]
        total[fill], weight[fill], seen[fill] = colour, 1.0, True
        view[..., :3][fill] = np.rint(colour).astype(np.uint8)
    return out


def _box3(values: NDArray[np.floating[Any]]) -> NDArray[np.floating[Any]]:
    """3x3 neighbourhood sums (zero padded) over the first two axes."""
    padded = np.pad(values, ((1, 1), (1, 1)) + ((0, 0),) * (values.ndim - 2))
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    sums: NDArray[np.floating[Any]] = rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]
    return sums


def _opaque_rgb(index: int, frame: Frame) -> Frame:
    if (frame[..., 3] != 255).any():
        raise ValueError(f"frame {index} has transparency; encode_h264_loop writes opaque video "
                         "(use encode_packed_alpha or encode_vp9_alpha for alpha)")
    return frame[..., :3]


def _frame_sources(frames: Frames) -> list[FrameSource]:
    if isinstance(frames, (str, os.PathLike)):
        folder = Path(frames)
        if not folder.is_dir():
            raise ValueError(f"frame directory not found: {folder}")
        found = sorted(folder.glob("*.png"), key=_natural_key)
        if not found:
            raise ValueError(f"no PNG frames in {folder}")
        return list[FrameSource](found)
    if isinstance(frames, np.ndarray) and frames.ndim != 4:
        raise ValueError("a frame array must be shaped (frames, height, width, channels)")
    sources: list[FrameSource] = list(frames)
    if not sources:
        raise ValueError("no frames to encode")
    return sources


def _load_frame(item: FrameSource) -> Frame:
    """One frame as a C-contiguous (H, W, 4) uint8 array; RGB input is opaque.

    A path goes through raster.load_rgba, so 16-bit grey keeps its high
    byte instead of clipping to white, palette and LA files get their alpha,
    and an animated file is refused (ValueError).
    """
    if isinstance(item, (str, os.PathLike)):
        array: NDArray[Any] = np.asarray(raster.load_rgba(item)[0])
    elif isinstance(item, Image.Image):
        array = np.asarray(item.convert("RGBA"))
    else:
        array = np.asarray(item)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError("frames must be uint8 arrays shaped (height, width, 3 or 4)")
        if array.shape[2] == 3:
            array = np.dstack([array, np.full(array.shape[:2], 255, np.uint8)])
    return np.ascontiguousarray(array, dtype=np.uint8)


# ---------------------------------------------------------------- container checks

def moov_before_mdat(path: StrPath) -> bool:
    """MP4 顶层的 ``moov`` 盒子在 ``mdat`` 前面（faststart）时为真。

    只读盒子头。不是 ISO-BMFF/MP4 文件、或盒子被截断时抛 ValueError。
    """
    first: dict[str, int] = {}
    for kind, offset in _top_level_boxes(Path(path)):
        first.setdefault(kind, offset)
    return "moov" in first and "mdat" in first and first["moov"] < first["mdat"]


def packet_count(path: StrPath) -> int:
    """主视频流的包数（本模块编出的文件一帧一个包）。"""
    return len(_video_packets(Path(path)))


def duration_ms(path: StrPath) -> float:
    """主视频流的播放时长，毫秒。

    按包算 max(pts + duration) - min(pts)，音轨和封面图不会把它拉长；算不出时用 probe() 的时长。
    """
    starts: list[float] = []
    ends: list[float] = []
    for packet in _video_packets(Path(path)):
        pts = _seconds_or_none(packet.get("pts_time"))
        if pts is not None:
            starts.append(pts)
            ends.append(pts + (_seconds_or_none(packet.get("duration_time")) or 0.0))
    if starts and max(ends) > min(starts):
        return round((max(ends) - min(starts)) * 1000, 6)
    seconds = probe(path)["duration"]
    if seconds is None:
        raise ForgeAVError(f"duration of {Path(path).name} is unknown")
    return float(seconds) * 1000


def timestamps_increasing(path: StrPath) -> bool:
    """主视频流的解码时间戳严格递增时为真。

    H.264 的 B 帧会让包顺序里的 PTS 乱序，所以要递增的是 DTS（某个包没有 DTS 时用 PTS）。
    """
    stamps: list[float] = []
    for packet in _video_packets(Path(path)):
        stamp = _seconds_or_none(packet.get("dts_time"))
        if stamp is None:
            stamp = _seconds_or_none(packet.get("pts_time"))
        if stamp is None:
            return False
        stamps.append(stamp)
    return bool(stamps) and all(a < b for a, b in itertools.pairwise(stamps))


def _video_packets(source: Path) -> list[dict[str, Any]]:
    """Packets of the main video stream in decode order (one ffprobe pass)."""
    if not source.is_file():
        raise FileNotFoundError(source)
    data = _ffprobe_json(["-show_entries", "stream=index,codec_type:stream_disposition=attached_pic:"
                          "packet=stream_index,pts_time,dts_time,duration_time,flags", str(source)])
    index = int(_main_video_stream(data.get("streams") or [], source)["index"])
    return [packet for packet in data.get("packets") or [] if packet.get("stream_index") == index]


def _packets(source: Path, index: int) -> list[dict[str, Any]]:
    """Packets of stream ``index`` in decode order."""
    data = _ffprobe_json(["-select_streams", str(index), "-show_entries",
                          "packet=pts_time,dts_time,duration_time,flags", str(source)])
    packets: list[dict[str, Any]] = data.get("packets") or []
    return packets


def _keyframes(packets: Sequence[Mapping[str, Any]]) -> list[int]:
    """Presentation-order indices of keyframe packets."""
    order = sorted(packets, key=lambda p: _seconds_or_none(p.get("pts_time")) or 0.0)
    return [i for i, packet in enumerate(order) if "K" in str(packet.get("flags", ""))]


def _top_level_boxes(source: Path) -> list[tuple[str, int]]:
    boxes: list[tuple[str, int]] = []
    total = source.stat().st_size
    with source.open("rb") as handle:
        offset = 0
        while offset < total:
            handle.seek(offset)
            header = handle.read(8)
            if len(header) < 8:
                raise ValueError(f"truncated MP4 box header at byte {offset}")
            size, kind = int.from_bytes(header[:4], "big"), header[4:]
            if not all(32 <= byte < 127 for byte in kind):
                raise ValueError(f"{source.name} is not an ISO-BMFF/MP4 file")
            if size == 1:
                large = handle.read(8)
                if len(large) < 8:
                    raise ValueError(f"truncated MP4 box header at byte {offset}")
                size = int.from_bytes(large, "big")
            elif size == 0:
                size = total - offset
            if size < 8 or offset + size > total:
                raise ValueError(f"invalid or truncated MP4 box {kind.decode('ascii')!r} at byte {offset}")
            boxes.append((kind.decode("ascii"), offset))
            offset += size
    return boxes


# ---------------------------------------------------------------- values

def _digest(path: Path) -> dict[str, Any]:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha.hexdigest()}


def _fraction(value: object, name: str, *, allow_zero: bool = False) -> Fraction:
    """Parse a positive rate given as int, float, Fraction or 'num/den' text."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction, np.integer)):
        raise TypeError(f"{name} must be a number or a 'num/den' string")
    number: int | float | str | Fraction = int(value) if isinstance(value, np.integer) else value
    try:
        rate = Fraction(str(number).strip()) if isinstance(number, (str, float)) else Fraction(number)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{name} must be a rational like 24 or '30000/1001', got {value!r}") from None
    if rate < 0 or (rate == 0 and not allow_zero):
        raise ValueError(f"{name} must be positive, got {value!r}")
    return rate


def _rational(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


def _keyint(value: object, frames: int, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("keyint must be a whole number of frames")
    keyint = int(value)
    if not 1 <= keyint <= frames:
        raise ValueError(f"keyint must be between 1 and the clip length ({frames} frames)")
    if frames % keyint:
        raise ValueError(f"keyint {keyint} does not divide the {frames}-frame loop; "
                         "keyframes must land on the loop wrap")
    return keyint


def _crf(value: object, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= maximum:
        raise ValueError(f"crf must be a whole number from 0 to {maximum}")
    return int(value)


def _size(size: Iterable[object]) -> tuple[int, int]:
    values: list[int] = []
    for v in size:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"size must be (width, height) in positive whole pixels, got {size!r}")
        values.append(int(v))
    if len(values) != 2:
        raise ValueError(f"size must be (width, height) in positive whole pixels, got {size!r}")
    return values[0], values[1]


def _positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _seconds(value: float, name: str, *, allow_zero: bool) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} and finite seconds")
    return number


def _seconds_or_none(value: object) -> float | None:
    if not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _positive_int(value: object) -> int | None:
    if not isinstance(value, (int, float, str)):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number > 0 else None


def _natural_key(path: Path) -> list[int | str]:
    return [int(part) if i % 2 else part for i, part in enumerate(re.split(r"(\d+)", path.name))]
