"""短音效的本机处理：解码、去静音、截短、淡入淡出、响度对齐、测量、画波形频谱图、读写 wav。

声音一律用 float32 的一维数组表示：单声道、采样率 SR、取值 -1..1。只依赖 numpy、Pillow 和标准库；
mp3 交给外部的 ffmpeg 解码。ComfyUI 节点和命令行（galley fix / qc）用的是这里同一组函数。
"""
from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict

from galley.core.errors import InputError, UpstreamError

SR = 44100
Audio = npt.NDArray[np.float32]

CLIP_LEVEL = 0.999       # 样本绝对值到这么大就算削波
MIN_SAMPLES = SR // 1000  # 处理后至少留 1 毫秒，免得截成空的
MAX_BOOST_DB = 30.0      # 响度对齐时最多放大这么多，免得把底噪当声音拉响
CUT_WINDOW_S = 0.05      # 在目标时长前后这么多秒里找最安静的地方截断
CUT_FRAME_S = 0.005      # 判断"安静"用的小段长度
QUIET_RATIO = 4.0        # 能量不超过最安静处的这么多倍，就算"够安静"
EARLY_S = 0.1            # "前 0.1 秒占了多少能量"
FOCUS_S = 0.05           # "能量最集中的 50 毫秒"
FFMPEG_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")


# ---------------------------------------------------------------- 参数
class ProcessParams(BaseModel):
    """本机处理的参数。节点上的控件、命令行的 galley fix、.json 记录里的 process.params 都是这一组。"""
    model_config = ConfigDict(extra="ignore")
    silence_db: float = -50     # 头尾低于这个电平的算静音，去掉
    fade_in_ms: float = 2
    fade_out_ms: float = 8
    loudness: float = -16       # 目标响度（短片段近似 LUFS）
    normalize: bool = True      # 关掉就不做响度对齐（只限峰值）
    peak_db: float = -1         # 峰值上限
    trim_start_ms: float = 0    # 去掉开头静音以后，再多截掉开头多少毫秒
    length: float = 0           # 截到多长（秒）；0 表示按清单写的时长
    pitch: float = 0            # 变调（半音），靠重采样实现，时长会跟着变
    gain_db: float = 0          # 对齐响度以后再加减多少


class QCLimits(BaseModel):
    """质检的判定线。"""
    model_config = ConfigDict(extra="ignore")
    max_diff: float = 0.1       # 和清单时长差多少秒以内算合格
    max_lead_ms: float = 5      # 开头静音最多多少毫秒
    peak_margin: float = 0.1    # 峰值可以超过上限多少 dB（量化误差）


# ---------------------------------------------------------------- 基础换算
def db(v: float) -> float:
    return 20 * math.log10(max(float(v), 1e-12))


def _amp(level_db: float) -> float:
    return float(10 ** (level_db / 20))


def _f32(x: npt.ArrayLike) -> Audio:
    out: Audio = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    return out


def resample(x: Audio, sr_from: int, sr_to: int) -> Audio:
    """线性插值重采样。短音效够用；不做抗混叠滤波。"""
    if sr_from == sr_to or len(x) == 0:
        return _f32(x)
    n_out = max(1, round(len(x) * sr_to / sr_from))
    pos = np.arange(n_out, dtype=np.float64) * (sr_from / sr_to)
    return _f32(np.interp(pos, np.arange(len(x), dtype=np.float64), x.astype(np.float64)))


# ---------------------------------------------------------------- 读写和解码
def _pcm_to_float(frames: bytes, width: int, channels: int) -> Audio:
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise InputError("bad_wav", f"不支持 {width * 8} 位的 wav")
    if channels > 1:
        data = data[: len(data) // channels * channels].reshape(-1, channels).mean(axis=1)
    return _f32(data)


def _read_wav_file(f: Any) -> tuple[Audio, int]:
    try:
        with wave.open(f, "rb") as w:
            sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise InputError("bad_wav", f"读不了这个 wav：{e}") from e
    return _pcm_to_float(frames, width, ch), sr


def read_wav(path: Path) -> Audio:
    """读 wav，转成单声道、SR。"""
    try:
        with Path(path).open("rb") as f:
            x, sr = _read_wav_file(f)
    except OSError as e:
        raise InputError("bad_wav", f"读不了 {path}：{e}") from e
    return resample(x, sr, SR)


def to_wav_bytes(x: Audio) -> bytes:
    pcm = np.rint(np.clip(x, -1.0, 32767 / 32768) * 32768).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path: Path, x: Audio) -> None:
    """写 wav：单声道、44.1 kHz、16 位。"""
    Path(path).write_bytes(to_wav_bytes(x))


def find_ffmpeg(configured: str = "") -> str:
    """找 ffmpeg：配置里写了就用它，否则按 PATH、/opt/homebrew/bin、/usr/local/bin 的顺序找。"""
    if configured:
        p = Path(configured).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise InputError("no_ffmpeg", f"配置里写的 ffmpeg 不存在或不能执行：{p}")
    found = shutil.which("ffmpeg")
    if found:
        return found
    for d in FFMPEG_DIRS:
        p = Path(d) / "ffmpeg"
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise InputError("no_ffmpeg", (
        "找不到 ffmpeg，解码不了 mp3。请先安装（brew install ffmpeg），"
        "或在 config.yaml 里写 ffmpeg: <完整路径>；也可以把音效的 output_format 改成 pcm_44100（要较高档的套餐）"))


def decode(data: bytes, fmt: str, *, ffmpeg: str = "") -> Audio:
    """把接口返回的字节解码成单声道、SR 的声音。fmt 是请求时的 output_format（如 mp3_44100_128、pcm_44100）。"""
    kind, _, rest = fmt.partition("_")
    if kind == "pcm":
        try:
            sr = int(rest.split("_")[0])
        except ValueError as e:
            raise InputError("bad_format", f"看不懂的 pcm 格式：{fmt}") from e
        return resample(_pcm_to_float(data[: len(data) // 2 * 2], 2, 1), sr, SR)
    if kind == "wav" or data[:4] == b"RIFF":
        x, sr = _read_wav_file(io.BytesIO(data))
        return resample(x, sr, SR)
    exe = find_ffmpeg(ffmpeg)
    try:
        done = subprocess.run([exe, "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR),
                               "pipe:1"], input=data, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise InputError("decode_failed", f"ffmpeg 运行失败：{e}") from e
    if done.returncode != 0 or not done.stdout:
        msg = done.stderr.decode("utf-8", "replace").strip()[:300]
        raise UpstreamError("decode_failed", f"接口返回的声音解码不了（{fmt}）：{msg or '没有输出'}")
    return _pcm_to_float(done.stdout[: len(done.stdout) // 2 * 2], 2, 1)


# ---------------------------------------------------------------- 响度
def _biquad(x: npt.NDArray[np.float64], b: tuple[float, float, float],
            a: tuple[float, float, float]) -> npt.NDArray[np.float64]:
    b0, b1, b2 = (v / a[0] for v in b)
    a1, a2 = a[1] / a[0], a[2] / a[0]
    y = np.empty_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for i, v in enumerate(x.tolist()):
        out = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, v, y1, out
        y[i] = out
    return y


def _k_weight(x: Audio) -> npt.NDArray[np.float64]:
    """BS.1770 的 K 加权：一段高架滤波加一段高通，系数按 SR 现算（RBJ 公式，参数同 pyloudnorm）。"""
    g, q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    a_ = 10 ** (g / 40)
    w0 = 2 * math.pi * fc / SR
    alpha, c = math.sin(w0) / (2 * q), math.cos(w0)
    sq = 2 * math.sqrt(a_) * alpha
    shelf_b = (a_ * ((a_ + 1) + (a_ - 1) * c + sq), -2 * a_ * ((a_ - 1) + (a_ + 1) * c),
               a_ * ((a_ + 1) + (a_ - 1) * c - sq))
    shelf_a = ((a_ + 1) - (a_ - 1) * c + sq, 2 * ((a_ - 1) - (a_ + 1) * c), (a_ + 1) - (a_ - 1) * c - sq)
    q2, fc2 = 0.5003270373238773, 38.13547087602444
    w0 = 2 * math.pi * fc2 / SR
    alpha, c = math.sin(w0) / (2 * q2), math.cos(w0)
    hp_b = ((1 + c) / 2, -(1 + c), (1 + c) / 2)
    hp_a = (1 + alpha, -2 * c, 1 - alpha)
    return _biquad(_biquad(x.astype(np.float64), shelf_b, shelf_a), hp_b, hp_a)


def loudness(x: Audio) -> float:
    """短片段近似 LUFS：K 加权后对整条求均方，不分块、不门限。只用来让几条短音效彼此对齐。
    全静音返回 -inf。"""
    if len(x) == 0:
        return -math.inf
    ms = float(np.mean(_k_weight(x) ** 2))
    return -0.691 + 10 * math.log10(ms) if ms > 0 else -math.inf


# ---------------------------------------------------------------- 处理
def _first_above(x: Audio, level: float) -> int | None:
    idx = np.flatnonzero(np.abs(x) > level)
    return int(idx[0]) if len(idx) else None


def _last_above(x: Audio, level: float) -> int | None:
    idx = np.flatnonzero(np.abs(x) > level)
    return int(idx[-1]) if len(idx) else None


def _quiet_cut(x: Audio, length_s: float) -> int:
    """在 [length - 窗口, length + 窗口] 里找截断处，返回样本下标。
    先量出窗口里 5 毫秒能量最小的值，再在能量不超过它 4 倍（6 dB）的点里取离目标最近的：
    一路衰减的尾巴直接截在目标处，目标处正好有另一声响时才挪到旁边安静的地方。"""
    n = len(x)
    target = round(length_s * SR)
    lo = max(MIN_SAMPLES, round((length_s - CUT_WINDOW_S) * SR))
    hi = min(n, round((length_s + CUT_WINDOW_S) * SR))
    if hi <= lo:
        return min(n, max(MIN_SAMPLES, target))
    half = max(1, int(CUT_FRAME_S * SR) // 2)
    sq = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    points = np.arange(lo, hi + 1, max(1, SR // 1000))
    a, b = np.maximum(0, points - half), np.minimum(n, points + half)
    energy = (sq[b] - sq[a]) / np.maximum(1, b - a)
    quiet = points[energy <= energy.min() * QUIET_RATIO + 1e-15]
    return min(int(quiet[np.argmin(np.abs(quiet - target))]), n)


def _fade(x: Audio, fade_in_ms: float, fade_out_ms: float) -> Audio:
    y = x.copy()
    n_in = min(len(y), int(SR * max(0.0, fade_in_ms) / 1000))
    n_out = min(len(y), int(SR * max(0.0, fade_out_ms) / 1000))
    if n_in:
        y[:n_in] *= np.linspace(0.0, 1.0, n_in, endpoint=False, dtype=np.float32)
    if n_out:
        y[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
    return y


def process(x: Audio, target_s: float | None, p: ProcessParams) -> tuple[Audio, dict[str, Any]]:
    """对原始声音按顺序做：去开头静音 → 再截开头 → 变调 → 截到目标时长 → 去结尾静音 → 淡入淡出 → 响度对齐、限峰值。
    返回（处理后的声音，每一步做了什么）。原始声音不改。"""
    y = _f32(x)
    info: dict[str, Any] = {"params": p.model_dump(), "source_s": round(len(y) / SR, 4)}
    level = _amp(p.silence_db)
    head = _first_above(y, level)
    if head is None:
        info["silent"] = True  # 整条都低于静音线：不去头尾，后面的质检会把它标成不合格
        head = 0
    extra = int(SR * max(0.0, p.trim_start_ms) / 1000)
    start = min(head + extra, max(0, len(y) - MIN_SAMPLES))
    y = y[start:]
    info["trim_head_ms"] = round(start / SR * 1000, 1)
    if p.pitch:
        factor = 2 ** (p.pitch / 12)
        y = resample(y, round(SR * factor), SR)
        info["pitch"] = p.pitch
    length = p.length if p.length > 0 else (target_s or 0)
    if length > 0 and len(y) > round(length * SR) + MIN_SAMPLES:
        cut = _quiet_cut(y, length)
        info["cut_at_s"] = round(cut / SR, 4)
        info["cut_dropped_s"] = round((len(y) - cut) / SR, 4)
        y = y[:cut]
    if not info.get("silent"):
        tail = _last_above(y, level)
        if tail is not None and tail + 1 < len(y):
            info["trim_tail_ms"] = round((len(y) - tail - 1) / SR * 1000, 1)
            y = y[: max(MIN_SAMPLES, tail + 1)]
    y = _fade(y, p.fade_in_ms, p.fade_out_ms)
    gain = p.gain_db
    if p.normalize:
        now = loudness(y)
        if math.isfinite(now):
            boost = p.loudness - now
            if boost > MAX_BOOST_DB:
                boost = MAX_BOOST_DB
                info["boost_capped"] = True
            gain += boost
    y = _f32(y * _amp(gain))
    info["gain_db"] = round(gain, 2)
    limit = _amp(p.peak_db)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > limit:
        y = _f32(y * (limit / peak))
        info["peak_limited_db"] = round(db(limit / peak), 2)
    info["loudness_reached"] = p.normalize and "peak_limited_db" not in info and "boost_capped" not in info
    if len(y) < MIN_SAMPLES:
        y = _f32(np.concatenate([y, np.zeros(MIN_SAMPLES - len(y), dtype=np.float32)]))
    return y, info


# ---------------------------------------------------------------- 测量
def measure(x: Audio, target_s: float | None, p: ProcessParams | None = None,
            limits: QCLimits | None = None) -> dict[str, Any]:
    """本机质检：只量数字，不评价好不好听。返回 {"kind": "sound", "ok", "fails": [中文句子], "metrics"}。"""
    p = p or ProcessParams()
    limits = limits or QCLimits()
    n = len(x)
    dur = n / SR
    level = _amp(p.silence_db)
    head = _first_above(x, level)
    lead_ms = (head if head is not None else n) / SR * 1000
    peak = float(np.max(np.abs(x))) if n else 0.0
    clipped = int(np.count_nonzero(np.abs(x) >= CLIP_LEVEL))
    energy = x.astype(np.float64) ** 2
    total = float(energy.sum())
    early = float(energy[: int(EARLY_S * SR)].sum()) / total if total > 0 else 0.0
    w = max(1, int(FOCUS_S * SR))
    if total > 0 and n > w:
        sums = np.convolve(energy, np.ones(w), mode="valid")
        focus_start = int(np.argmax(sums))
    else:
        focus_start = 0
    lufs = loudness(x)
    metrics: dict[str, Any] = {
        "duration_s": round(dur, 4),
        "target_s": target_s,
        "diff_s": round(dur - target_s, 4) if target_s else None,
        "lead_silence_ms": round(lead_ms, 1),
        "peak_db": round(db(peak), 2),
        "clipped_samples": clipped,
        "loudness": round(lufs, 2) if math.isfinite(lufs) else None,
        "early_energy_pct": round(early * 100, 1),
        "focus_ms": [round(focus_start / SR * 1000), round((focus_start + w) / SR * 1000)],
    }
    fails: list[str] = []
    if head is None:
        fails.append(f"整条声音都低于 {p.silence_db:g} dB，几乎听不见")
    if target_s and abs(dur - target_s) > limits.max_diff:
        word = "长" if dur > target_s else "短"
        fails.append(f"时长 {dur:.2f} 秒，比清单写的 {target_s:g} 秒{word}了 {abs(dur - target_s):.2f} 秒"
                     f"（允许差 {limits.max_diff:g} 秒）")
    if head is not None and lead_ms > limits.max_lead_ms:
        fails.append(f"开头有 {lead_ms:.0f} 毫秒的空当（最多 {limits.max_lead_ms:g} 毫秒）")
    if db(peak) > p.peak_db + limits.peak_margin:
        fails.append(f"峰值 {db(peak):.1f} dB，超过上限 {p.peak_db:g} dB")
    if clipped:
        fails.append(f"有 {clipped} 个样本削波（破音）")
    return {"kind": "sound", "ok": not fails, "fails": fails, "metrics": metrics}


# ---------------------------------------------------------------- 画图
_FONT_FILES = ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
               "/System/Library/Fonts/PingFang.ttc", "C:/Windows/Fonts/msyh.ttc",
               "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
W, H = 900, 440
_PAD = 50
_WAVE = (30, 190)    # 波形区的上下边
_SPEC = (205, 375)   # 频谱区的上下边
_F_LO, _F_HI = 50.0, 20000.0
_COLORS = np.array([[12, 12, 24], [70, 30, 120], [200, 60, 80], [250, 170, 50], [255, 250, 200]], dtype=np.float64)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for f in _FONT_FILES:
        if Path(f).is_file():
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _spectrogram(x: Audio, cols: int, rows: int) -> npt.NDArray[np.uint8]:
    n_fft, hop = 1024, 64
    pad = np.concatenate([np.zeros(n_fft // 2, np.float32), x, np.zeros(n_fft // 2, np.float32)])
    frames = max(1, (len(pad) - n_fft) // hop + 1)
    win = np.hanning(n_fft)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    idx = np.minimum(idx, len(pad) - 1)
    mag = np.abs(np.fft.rfft(pad[idx] * win, axis=1))  # [帧, 频率]
    level = 20 * np.log10(np.maximum(mag, 1e-9))
    level = np.clip((level - (level.max() - 80)) / 80, 0, 1)
    freqs = np.geomspace(_F_HI, _F_LO, rows)  # 上面是高频
    bins = np.minimum(np.rint(freqs / (SR / n_fft)).astype(int), mag.shape[1] - 1)
    cols_idx = np.minimum((np.arange(cols) * frames / cols).astype(int), frames - 1)
    grid = level[cols_idx][:, bins].T  # [行, 列]
    stops = np.linspace(0, 1, len(_COLORS))
    rgb = np.stack([np.interp(grid, stops, _COLORS[:, c]) for c in range(3)], axis=-1)
    out: npt.NDArray[np.uint8] = rgb.astype(np.uint8)
    return out


def preview(x: Audio, qc: dict[str, Any] | None = None, title: str = "") -> Image.Image:
    """波形加频谱的图，给听不了声音的人看。上半是波形（红线是 −1 dB，蓝线是清单时长），下半是频谱，底部是数字。"""
    img = Image.new("RGB", (W, H), (250, 250, 246))
    d = ImageDraw.Draw(img)
    small, normal = _font(13), _font(15)
    metrics = (qc or {}).get("metrics", {})
    target = metrics.get("target_s")
    dur = max(len(x) / SR, 1e-3)
    span = max(dur, float(target or 0)) * 1.05
    plot_w = W - 2 * _PAD

    def tx(t: float) -> float:
        return _PAD + t / span * plot_w

    d.text((_PAD, 6), title, fill=(30, 30, 30), font=normal)
    top, bottom = _WAVE
    mid = (top + bottom) / 2
    half = (bottom - top) / 2
    d.rectangle((_PAD, top, W - _PAD, bottom), outline=(200, 200, 200))
    d.line((_PAD, mid, W - _PAD, mid), fill=(220, 220, 220))
    for lvl in (_amp(-1.0),):
        for sign in (-1, 1):
            d.line((_PAD, mid - sign * lvl * half, W - _PAD, mid - sign * lvl * half), fill=(230, 120, 120))
    px = max(1, int(tx(dur) - _PAD))
    edges = np.linspace(0, len(x), px + 1).astype(int)
    for i in range(px):
        seg = x[edges[i]: max(edges[i + 1], edges[i] + 1)]
        if len(seg) == 0:
            continue
        lo, hi = float(seg.min()), float(seg.max())
        d.line((_PAD + i, mid - hi * half, _PAD + i, mid - lo * half), fill=(40, 90, 160))
    stop, sbottom = _SPEC
    spec = _spectrogram(x, px, sbottom - stop)
    img.paste(Image.fromarray(spec, "RGB"), (_PAD, stop))
    d.rectangle((_PAD, stop, W - _PAD, sbottom), outline=(200, 200, 200))
    for f in (100, 1000, 10000):
        y = stop + (math.log(_F_HI) - math.log(f)) / (math.log(_F_HI) - math.log(_F_LO)) * (sbottom - stop)
        label = f"{f // 1000}k" if f >= 1000 else str(f)
        d.text((6, y - 7), label, fill=(90, 90, 90), font=small)
        d.line((_PAD - 4, y, _PAD, y), fill=(90, 90, 90))
    if target:
        x0 = tx(float(target))
        d.line((x0, top, x0, sbottom), fill=(60, 140, 230), width=2)
    step = 0.05 if span <= 0.6 else (0.1 if span <= 1.5 else 0.5)
    t = 0.0
    while t <= span + 1e-9:
        x0 = tx(t)
        d.line((x0, sbottom, x0, sbottom + 4), fill=(90, 90, 90))
        d.text((x0 - 10, sbottom + 5), f"{t * 1000:.0f}", fill=(90, 90, 90), font=small)
        t += step
    d.text((W - _PAD + 4, sbottom + 5), "毫秒", fill=(90, 90, 90), font=small)
    if metrics:
        line = (f"时长 {metrics.get('duration_s', 0):.3f} 秒"
                + (f"（清单 {target:g}）" if target else "")
                + f"   开头空当 {metrics.get('lead_silence_ms', 0):g} 毫秒   峰值 {metrics.get('peak_db', 0):g} dB"
                + f"   响度 {metrics.get('loudness')}   前0.1秒能量 {metrics.get('early_energy_pct', 0):g}%")
        d.text((_PAD, sbottom + 22), line, fill=(30, 30, 30), font=small)
        fails = (qc or {}).get("fails") or []
        verdict = "合格" if not fails else "不合格：" + "；".join(fails)
        d.text((_PAD, sbottom + 40), verdict[:90], fill=(30, 130, 60) if not fails else (200, 40, 40), font=small)
    return img


def compare(images: list[Image.Image], names: list[str]) -> Image.Image:
    """几张预览图竖着拼成一张，每张上面写文件名。"""
    if not images:
        raise InputError("nothing_to_compare", "没有可以拼的图")
    label_h = 24
    out = Image.new("RGB", (max(im.width for im in images), sum(im.height + label_h for im in images)),
                    (255, 255, 255))
    d = ImageDraw.Draw(out)
    font = _font(15)
    y = 0
    for im, name in zip(images, names, strict=True):
        d.text((8, y + 3), name, fill=(0, 0, 0), font=font)
        out.paste(im, (0, y + label_h))
        y += im.height + label_h
    return out
