"""像素格子：把模型画的"像素画"图变成真正的 1 倍精灵，把视频帧读回这个精灵自己的格子上。

上游：shared/forge_pixelgrid.py（agent-sprite-forge 0.7.0）。

图片模型画像素画时，画的是大小不一、也不落在整数格子上的大方块；视频模型再把人物挪离原来的格子。
这里把两者都变成真正的像素：

1. ``snap_picture``：找出图自己的格子（边缘轮廓；每个轴的格宽先由 FFT 给出，谐波折回一半、是另一轴整数倍的
   除回去，再用梳子精确到千分之几像素；FFT 没有明显峰值时取最细的强自相关周期；然后沿轮廓峰值弹性行走，
   或用一张会弯的规则格子），每格取一种颜色：格子内部的中位数；大部分是底色的格子透明。
   ``merge_palette`` 再在 OKLab 里从最近的一对开始合并格子颜色，所以少见的颜色（眼睛）能保住自己的位置。
2. ``lock_palette`` / ``close_outline`` / ``drop_key_mixed`` / ``remove_islands`` / ``fill_single_holes``：
   对齐后的精灵或帧上的小修补。这里没有任何把两种颜色混起来的操作。
3. ``enlarge``：把 1 倍精灵按一张精确的格子放大成图（最近邻、整数倍）：给图片模型画下一个视角的参考、
   下一个角色的画风锚、一段视频的第一帧。
4. ``lattice_shift`` + ``snap_frame``：第一帧是这种图的视频（prepare_i2v_input.py --pixel-art）格子是已知的。
   每帧都在这一张格子上读，它就是游戏自己的格子：不动的东西留在原格，动的东西在它所在的地方读，每种颜色
   换成精灵调色板里最近的颜色。
5. ``find_cycle`` / ``pick_cycle`` / ``pick_motion``：从帧本身找出一个循环的帧，或者按动了多少均匀挑出一个
   动作的帧。
6. ``head_lock``：帧里的头和精灵的头几乎一样时，把精灵的头（整像素）贴上去，脸就不会抖。
7. ``fewer_colours`` / ``rule_outline`` / ``boots`` / ``fit_lattice`` / ``read_lattice`` / ``to_palette``：主形象和由它
   做出来的东西。柔和着色的精灵保留色相（用 k-means，不用两两合并）；描边按规则闭合；再次画出已知精灵的图
   （有一处改动，或旁边多了个人）按那个精灵自己的格子读，图上的一格就是精灵的一格。

只依赖 numpy。精灵和帧都是透明度只有 0 和 255 的 uint8 RGBA 数组。
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA = "forge.pixelgrid.v1"
FLOOR = 10.0              # a channel step below this is noise, not an edge
KEY_DISTANCE = 70.0       # RGB distance to the key colour that is still background in a still picture
VIDEO_KEY_DISTANCE = 110.0  # ... in a video frame (compression pulls the key toward the figure)
PERIOD_MIN, PERIOD_MAX = 3, 80
WALK_MIN = 8              # cells under this many px are snapped on the bent lattice, not by the walk
STRONG_PEAK = 0.5         # an autocorrelation peak this strong against the strongest is a period, not noise
FFT_DETREND = 64          # px: the moving average an edge profile loses before its FFT
HARMONIC = 0.6            # an FFT peak whose half frequency is this strong against it is a harmonic: the cell is twice
FFT_SURE = 3.0            # an FFT peak this strong against its band's median is a grid; a weaker one falls back
COMB_SPAN = 0.1           # the comb looks for the cell within this share of the FFT's
COMB_STEP = 0.002         # px between the cells the comb tries
MERGE_GAP = 0.035         # OKLab distance under which two cell colours always merge
PURE = 48.0               # RGB distance to a cell's colour that still counts as that colour (the purity of a snap)
TILE = 12                 # cells of one tile of the bent lattice
TILE_SURE = 0.25          # how much more change a tile's best shift must lie on than its average shift
FLAT_SPREAD = 40.0        # a video cell whose inner part spreads more than this (max channel std) is "not flat"
LOCK_SHARE = 0.45         # the share of a head's cells that must already be equal before it is locked
UNMIX_PENALTY = 40.0      # RGB distance a full share of key costs when an edge cell is explained as
                          # palette colour + key
UNMIX_MOST = 0.5          # an edge cell of a video frame that is more key than this goes
UNMIX_CLEAR = 0.15        # a share of key that is counted as "this cell was mixed"
UNMIX_PASSES = 3          # rings of edge cells that are unmixed, each bared by the one before
UNMIX_LEFT = 28.0         # RGB distance an explanation as colour + key may leave over and still be believed
NEAR4 = ((-1, 0), (1, 0), (0, -1), (0, 1))

type RGBA = NDArray[np.uint8]
type Mask = NDArray[np.bool_]
type Floats = NDArray[np.float64]


# --------------------------------------------------------------------------- colour

def to_oklab(rgb: Any) -> Floats:
    """sRGB 0..255 ``(..., 3)`` 转 OKLab，float64 ``(..., 3)``。"""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    l_ = 0.4122214708 * c[..., 0] + 0.5363325363 * c[..., 1] + 0.0514459929 * c[..., 2]
    m_ = 0.2119034982 * c[..., 0] + 0.6806995451 * c[..., 1] + 0.1073969566 * c[..., 2]
    s_ = 0.0883024619 * c[..., 0] + 0.2817188376 * c[..., 1] + 0.6299787005 * c[..., 2]
    l_, m_, s_ = np.cbrt(l_), np.cbrt(m_), np.cbrt(s_)
    lab: Floats = np.stack([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_], axis=-1)
    return lab


def from_oklab(lab: Any) -> Floats:
    """OKLab ``(..., 3)`` 转 sRGB 0..255，float64 ``(..., 3)``，截断到色域内。"""
    lab = np.asarray(lab, np.float64)
    l_ = lab[..., 0] + 0.3963377774 * lab[..., 1] + 0.2158037573 * lab[..., 2]
    m_ = lab[..., 0] - 0.1055613458 * lab[..., 1] - 0.0638541728 * lab[..., 2]
    s_ = lab[..., 0] - 0.0894841775 * lab[..., 1] - 1.2914855480 * lab[..., 2]
    l_, m_, s_ = l_ ** 3, m_ ** 3, s_ ** 3
    c = np.stack([4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                  -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                  -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_], axis=-1)
    c = np.clip(c, 0.0, 1.0)
    rgb: Floats = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255.0
    return rgb


def measure_key(rgb: NDArray[Any], ring: int = 8) -> Floats:
    """图或帧的平涂底色：四周 ``ring`` 像素宽的一圈的中位数。"""
    a = np.asarray(rgb, np.float64)[..., :3]
    edge = np.concatenate([a[:ring].reshape(-1, 3), a[-ring:].reshape(-1, 3), a[:, :ring].reshape(-1, 3),
                           a[:, -ring:].reshape(-1, 3)])
    key: Floats = np.median(edge, axis=0)
    return key


def palette_of(rgba: RGBA) -> RGBA:
    """精灵用到的颜色，排好序，uint8 ``(n, 3)``。"""
    op = rgba[..., 3] > 0
    return np.array(sorted({tuple(int(v) for v in c) for c in rgba[op][:, :3]}), dtype=np.uint8).reshape(-1, 3)


def merge_palette(colours: NDArray[Any], count: int, gap: float = MERGE_GAP) -> tuple[RGBA, NDArray[np.intp]]:
    """在 OKLab 里从最近的一对开始合并格子颜色 ``(n, 3)``，直到剩 ``count`` 种；比 ``gap`` 还近的一对总要合并。

    返回调色板（从暗到亮，uint8）和每个输入颜色的调色板序号。
    """
    uniq, inverse, counts = np.unique(np.asarray(colours, np.uint8).reshape(-1, 3), axis=0, return_inverse=True,
                                      return_counts=True)
    lab = to_oklab(uniq)
    weight = counts.astype(np.float64)
    total = len(uniq)
    group = np.arange(total)
    alive = np.ones(total, dtype=bool)
    left = total

    def nearest(c: int) -> tuple[Floats, int, float]:
        d = ((lab - lab[c]) ** 2).sum(axis=1)
        d[~alive] = np.inf
        d[c] = np.inf
        j = int(d.argmin())
        return d, j, float(d[j])

    near_d = np.full(total, np.inf)
    near_j = np.zeros(total, dtype=np.int64)
    if total > 1:
        for c in range(total):
            _, near_j[c], near_d[c] = nearest(c)
    while left > 1:
        a = int(near_d.argmin())
        b = int(near_j[a])
        if left <= count and near_d[a] >= gap * gap:
            break
        if b < a:
            a, b = b, a
        lab[a] = (lab[a] * weight[a] + lab[b] * weight[b]) / (weight[a] + weight[b])
        weight[a] += weight[b]
        group[group == b] = a
        alive[b] = False
        near_d[b] = np.inf
        left -= 1
        if left == 1:
            break
        d, near_j[a], near_d[a] = nearest(a)
        stale = alive & ((near_j == a) | (near_j == b))
        stale[a] = False
        rest = alive & ~stale
        closer = rest & (d < near_d)
        near_d[closer] = d[closer]
        near_j[closer] = a
        near_j[rest & (d == near_d) & (a < near_j)] = a
        for c in np.where(stale)[0]:
            _, near_j[c], near_d[c] = nearest(int(c))
    ids = [int(g) for g in np.where(alive)[0]]
    order = sorted(ids, key=lambda g: lab[g][0])
    palette = np.clip(from_oklab(lab[order]) + 0.5, 0, 255).astype(np.uint8)
    remap = {g: k for k, g in enumerate(order)}
    index = np.array([remap[int(g)] for g in group])[inverse.reshape(-1)]
    return palette, index


def lock_palette(rgba: RGBA, palette: NDArray[Any]) -> tuple[RGBA, dict[str, Any]]:
    """每个不透明颜色换成 ``palette`` 里最近的颜色（OKLab）。返回精灵和挪动情况 ``{"cells", "moved", "worst"}``。"""
    out = rgba.copy()
    op = out[..., 3] > 0
    if not op.any():
        return out, {"cells": 0, "moved": 0, "worst": 0.0}
    pal = np.asarray(palette, np.uint8).reshape(-1, 3)
    d = ((to_oklab(out[op][:, :3])[:, None, :] - to_oklab(pal)[None, :, :]) ** 2).sum(axis=2)
    out[op, :3] = pal[d.argmin(axis=1)]
    far = np.sqrt(d.min(axis=1))
    return out, {"cells": int(op.sum()), "moved": int((far > 0.02).sum()), "worst": round(float(far.max()), 4)}


# --------------------------------------------------------------------------- the grid of a still picture

def _smooth(p: NDArray[Any], k: int = 3) -> Floats:
    return np.convolve(p, np.ones(k) / k, mode="same")


def edge_profile(a: NDArray[Any], axis: int, lo: int, hi: int) -> Floats:
    """沿 ``axis``（1：列与列之间）每条边界上的颜色变化，在另一轴的 [lo, hi) 上求和；小于 FLOOR 的算噪声，再平滑。"""
    if axis == 1:
        d = np.abs(a[lo:hi, 1:] - a[lo:hi, :-1]).max(axis=2)
    else:
        d = np.abs(a[1:, lo:hi] - a[:-1, lo:hi]).max(axis=2)
    d = np.where(d < FLOOR, 0.0, d)
    return _smooth(d.sum(axis=0 if axis == 1 else 1))


def change_profile(a: NDArray[Any], axis: int, lo: int, hi: int) -> Floats:
    """和 ``edge_profile`` 一样，但不加工：所有通道的变化求和，什么都不丢、也不平滑。

    FFT 和梳子读的是这一条：平滑会削弱 5、6 像素的节奏，让它的两倍反而胜出。
    """
    if axis == 1:
        profile: Floats = np.abs(a[lo:hi, 1:] - a[lo:hi, :-1]).sum(axis=2).sum(axis=0)
    else:
        profile = np.abs(a[1:, lo:hi] - a[:-1, lo:hi]).sum(axis=2).sum(axis=1)
    return profile


def _autocorrelation(p: NDArray[Any], top: int) -> Floats:
    q = p - p.mean()
    top = min(top, len(q) - 2)
    return np.array([0.0] + [float((q[:-lag] * q[lag:]).sum() / max(1, len(q) - lag)) for lag in range(1, top + 1)])


def find_period(profile: NDArray[Any], lo: int = PERIOD_MIN, hi: int = PERIOD_MAX) -> tuple[float, int]:
    """边缘轮廓的格子周期（像素）。

    取自相关峰值够强的最细的那个滞后（周期在它的倍数上也会出现峰，倍数不会比它细），再用它各倍数附近的峰
    细化。返回 ``(周期, 用了几个倍数)``；轮廓没有周期时是 ``(0.0, 0)``。
    """
    ac = _autocorrelation(profile, hi * 8 + 4)
    hi = min(hi, len(ac) - 2)
    found = [(lag, ac[lag]) for lag in range(max(2, lo), hi + 1)
             if ac[lag] > 0 and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]]
    if not found:
        return 0.0, 0
    top = max(v for _, v in found)
    lag = min(lg for lg, v in found if v >= STRONG_PEAK * top)
    period, used = float(lag), 1
    for k in range(2, 9):
        centre = round(period * k)
        if centre + 3 >= len(ac):
            break
        window = ac[centre - 2:centre + 3]
        period, used = (centre - 2 + int(np.argmax(window))) / k, k
    return round(period, 3), used


def find_period_coarse(profile: NDArray[Any], lo: int = WALK_MIN, hi: int = PERIOD_MAX) -> float:
    """弹性行走的起始周期（格子 ``lo`` 像素及以上）。

    取第一个强自相关峰，再用两倍、三倍滞后处的峰细化。没有时是 0.0。
    """
    ac = _autocorrelation(profile, hi * 3 + 2)
    hi = min(hi, len(ac) - 2)
    if hi <= lo:
        return 0.0
    best = float(ac[lo:hi + 1].max())
    first = next((lag for lag in range(lo + 1, hi)
                  if ac[lag] >= 0.55 * best and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]),
                 lo + int(ac[lo:hi + 1].argmax()))
    period = float(first)
    for k in (2, 3):
        centre = round(period * k)
        reach = max(2, round(period * 0.2))
        a, b = max(1, centre - reach), min(len(ac) - 1, centre + reach)
        if b > a:
            j = a + int(ac[a:b + 1].argmax())
            if ac[j] >= 0.3 * ac[first]:
                period = j / k
    return period


def _detrend(p: NDArray[Any], width: int = FFT_DETREND) -> Floats:
    """``p`` 减去它 ``width`` 像素的滑动平均（两端镜像）：剩下的是格子的尖峰。"""
    p = np.asarray(p, np.float64)
    w = max(3, min(width, len(p) // 2) | 1)
    padded = np.pad(p, w // 2, mode="reflect")
    detrended: Floats = p - np.convolve(padded, np.ones(w) / w, mode="valid")[:len(p)]
    return detrended


def fft_cell(profile: NDArray[Any], lo: float = PERIOD_MIN, hi: float = PERIOD_MAX) -> tuple[float, float]:
    """用 FFT 从边缘轮廓求格宽（像素）。

    在 ``lo`` .. ``hi`` 像素的格宽对应的频率里取最强的，用抛物线细化（5.6 像素的格子就是 5.6），这个峰如果是
    谐波（它的半频几乎一样强）就折回一半频率。返回 ``(格宽, 强度：峰值比上频带中位数)``；轮廓太短或太平时
    是 ``(0.0, 0.0)``。
    """
    p = np.asarray(profile, np.float64)
    n = len(p)
    if n < 4 * lo:
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(_detrend(p) * np.hanning(n)))
    k_lo, k_hi = max(1, math.ceil(n / hi)), min(len(spec) - 2, math.floor(n / lo))
    if k_hi <= k_lo or spec[k_lo:k_hi + 1].max() <= 1e-9:
        return 0.0, 0.0
    band = spec[k_lo:k_hi + 1]
    k = k_lo + int(np.argmax(band))
    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    kf = float(k) + (0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0)
    half = round(kf / 2)
    if half >= k_lo and spec[half] > HARMONIC * spec[k]:
        kf /= 2
    return n / kf, float(spec[k] / (np.median(band) + 1e-9))


def comb_cell(profile: NDArray[Any], cell: float, span: float = COMB_SPAN, step: float = COMB_STEP) -> float:
    """在 ``cell`` 附近（±``span`` 比例内）把格宽精确到千分之几像素。

    每 P 像素一个齿的梳子在轮廓上滑过每个相位，齿落在变化最多处的那个 P 胜出。80 格里每格差 0.1 像素，
    到另一头就差 8 像素，所以要拟合得很准；只在 FFT 给的格宽附近找，是为了不让两倍格宽的梳子（它的每个齿
    也落在边上）混进来。
    """
    q = np.clip(_smooth(_detrend(profile)), 0.0, None)
    n = len(q)
    xs = np.arange(n, dtype=np.float64)
    best, best_score = float(cell), -1.0
    for per in np.arange(cell * (1.0 - span), cell * (1.0 + span), step):
        count = int((n - 1) / per)
        if count < 2:
            continue
        at = np.arange(0.0, per, 0.25)[:, None] + np.arange(count)[None, :] * per
        inside = at < n - 1
        score = (np.interp(at, xs, q) * inside).sum(axis=1) / np.maximum(inside.sum(axis=1), 1)
        j = int(score.argmax())
        if score[j] > best_score:
            best, best_score = float(per), float(score[j])
    return best


def find_cells(profile_x: NDArray[Any], profile_y: NDArray[Any], lo: float = PERIOD_MIN,
               hi: float = PERIOD_MAX) -> dict[str, Any]:
    """由图的边缘轮廓求每个轴的格宽：先 FFT，再梳子。

    图片模型画的方块是方的，所以一个轴的 FFT 格宽是另一个轴的整数倍（2、3……，它看到的是一串相同的方块）时
    要除回去。返回 ``{"cell": [x, y]（没找到的是 0.0）, "fft": [x, y], "strength": [x, y]}``。
    """
    (cx, sx), (cy, sy) = fft_cell(profile_x, lo, hi), fft_cell(profile_y, lo, hi)
    fft = [round(cx, 3), round(cy, 3)]
    if min(cx, cy) > 0:
        big, small = max(cx, cy), min(cx, cy)
        times = round(big / small)
        if times >= 2 and abs(big / small - times) < 0.15 * times:
            cx, cy = (cx / times, cy) if cx > cy else (cx, cy / times)
        cx, cy = comb_cell(profile_x, cx), comb_cell(profile_y, cy)
    return {"cell": [round(cx, 3), round(cy, 3)], "fft": fft, "strength": [round(sx, 2), round(sy, 2)]}


def grid_lines(profile: NDArray[Any], period: float, lo: int, hi: int) -> tuple[list[float], int]:
    """[lo, hi] 上的格线：从最强的峰出发向两边弹性行走，每一步有轮廓峰就吸附过去，所以能跟住漂移的格子。

    第 k 条线是第 k 个像素之前的边界。返回 ``(格线, 吸附到峰的次数)``。
    """
    p = profile
    peaks = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] > 0]
    inside = [i for i in peaks if lo <= i <= hi]
    if not inside or period <= 0:
        return [], 0
    strongest = sorted((p[i] for i in peaks), reverse=True)[:20]
    threshold = 0.2 * float(np.median(strongest))
    lines = [max(inside, key=lambda i: p[i]) + 1.0]
    snapped = 1

    def step(pos: float, sign: int, per: float) -> tuple[float, bool]:
        predicted = pos + sign * per
        reach = max(1, round(per * 0.3))
        a, b = max(0, round(predicted - 1) - reach), min(len(p) - 1, round(predicted - 1) + reach)
        if b <= a:
            return predicted, False
        j = a + int(p[a:b + 1].argmax())
        return (j + 1.0, True) if p[j] >= threshold else (predicted, False)

    for sign in (1, -1):
        pos, per = lines[0], period
        gaps: list[float] = []
        while lo - period <= pos + sign * per <= hi + period:
            new, ok = step(pos, sign, per)
            if ok:
                snapped += 1
                gaps.append(abs(new - pos))
                per = 0.5 * period + 0.5 * float(np.mean(gaps[-4:]))
            pos = new
            lines.append(pos)
    return sorted(lines), snapped


def _profile_at(p: NDArray[Any], pos: Any) -> Floats:
    """轮廓在浮点格线位置上的值（第 k 条线是第 k 个像素之前的边界：下标 k - 1）。"""
    values: Floats = np.interp(np.asarray(pos, np.float64) - 1.0, np.arange(len(p)), p, left=0.0, right=0.0)
    return values


def _regular_lattice(p: NDArray[Any], lo: int, hi: int, period: float) -> tuple[float, float]:
    """落在最多颜色变化上的规则格子（周期在 ``period`` 的 3% 以内，以及它的第一条线）。"""
    best = (-1.0, period, float(lo))
    for per in np.arange(period * 0.97, period * 1.03 + 1e-9, 0.005):
        k = np.arange(0, int((hi - lo) / per) + 2)
        for phase in np.arange(0, per, 0.25):
            score = float(_profile_at(p, lo + phase + k * per).mean())
            if score > best[0]:
                best = (score, float(per), float(lo + phase))
    return best[1], best[2]


def _tile_shift(p: NDArray[Any], origin: float, per: float, k0: int, k1: int, centre: float) -> tuple[float, float]:
    """在 ``centre`` 半格以内、让第 k0..k1 条线落在最多变化上的偏移，以及有多确定。"""
    k = np.arange(k0, k1 + 1)
    shifts = centre + np.arange(-per / 2, per / 2, 0.25)
    score = np.array([_profile_at(p, origin + k * per + d).mean() for d in shifts])
    mean = float(score.mean())
    if mean <= 1e-6:
        return centre, 0.0
    j = int(score.argmax())
    return float(shifts[j]), float(score[j] / mean - 1.0)


def _shift_field(profiles: Sequence[NDArray[Any]], origin: float, per: float, bands: int, windows: int,
                 step: int) -> Floats:
    """一族格线在分块网格（bands x windows）上的偏移，从最确定的块向外长：每块只在已完成的邻块所说位置的
    半格以内找自己的偏移。"""
    first = np.zeros((bands, windows))
    for b in range(bands):
        for w in range(windows):
            first[b, w] = _tile_shift(profiles[b], origin, per, w * step, w * step + TILE, 0.0)[1]
    shift = np.zeros((bands, windows))
    sure = np.zeros((bands, windows))
    done = np.zeros((bands, windows), dtype=bool)
    start_b, start_w = (int(v) for v in np.unravel_index(int(first.argmax()), first.shape))
    heap = [(-first[start_b, start_w], start_b, start_w)]
    queued = {(start_b, start_w)}
    while heap:
        _, b, w = heapq.heappop(heap)
        near = [(bb, ww) for bb in (b - 1, b, b + 1) for ww in (w - 1, w, w + 1)
                if 0 <= bb < bands and 0 <= ww < windows and done[bb, ww]]
        centre = 0.0
        if near:
            weight = np.array([sure[t] + 0.05 for t in near])
            centre = float((np.array([shift[t] for t in near]) * weight).sum() / weight.sum())
        d, c = _tile_shift(profiles[b], origin, per, w * step, w * step + TILE, centre)
        shift[b, w], sure[b, w] = (d, c) if c >= TILE_SURE else (centre, 0.0)
        done[b, w] = True
        for bb in (b - 1, b, b + 1):
            for ww in (w - 1, w, w + 1):
                if 0 <= bb < bands and 0 <= ww < windows and not done[bb, ww] and (bb, ww) not in queued:
                    queued.add((bb, ww))
                    heapq.heappush(heap, (-first[bb, ww], bb, ww))
    out = shift.copy()
    for b in range(bands):
        for w in range(windows):
            box = (slice(max(0, b - 1), b + 2), slice(max(0, w - 1), w + 2))
            weight = sure[box] + 0.05
            weight[min(b, 1), min(w, 1)] += 1.0
            out[b, w] = (shift[box] * weight).sum() / weight.sum()
    return out


def _sample_cells(a: NDArray[Any], background: Mask, left: Floats, right: Floats, top: Floats,
                  bottom: Floats) -> tuple[RGBA, RGBA, NDArray[np.float32]]:
    """每格一种颜色（内部的中位数）、它的不透明度和纯度：内部和这格颜色相同的比例。``left`` .. ``bottom`` 是
    格子的四条线，各是 (rows, cols)。"""
    height, width = a.shape[:2]
    rows, cols = left.shape
    colour = np.zeros((rows, cols, 3), dtype=np.uint8)
    alpha = np.zeros((rows, cols), dtype=np.uint8)
    purity = np.zeros((rows, cols), dtype=np.float32)
    for j in range(rows):
        for i in range(cols):
            mx = max(1.0, (right[j, i] - left[j, i]) * 0.2)
            my = max(1.0, (bottom[j, i] - top[j, i]) * 0.2)
            xa, ya = max(0, round(left[j, i] + mx)), max(0, round(top[j, i] + my))
            xb = min(width, max(round(right[j, i] - mx), xa + 1))
            yb = min(height, max(round(bottom[j, i] - my), ya + 1))
            if xa >= width or ya >= height or xb <= 0 or yb <= 0:
                continue
            keep = ~background[ya:yb, xa:xb].reshape(-1)
            if keep.mean() <= 0.5:
                continue
            block = a[ya:yb, xa:xb].reshape(-1, 3)[keep]
            median = np.median(block, axis=0)
            colour[j, i] = median.round().astype(np.uint8)
            alpha[j, i] = 255
            purity[j, i] = float((np.sqrt(((block - median) ** 2).sum(axis=1)) < PURE).mean())
    return colour, alpha, purity


def _mean_step(lines: Floats, lo: int, hi: int) -> float:
    """落在 [lo, hi] 上的格线之间的平均距离（不到三条时用全部格线）。"""
    inside = lines[(lines >= lo - 1) & (lines <= hi + 1)]
    return float(np.diff(inside if len(inside) >= 3 else lines).mean())


def _walk_cells(a: NDArray[Any], background: Mask, profile_x: Floats, profile_y: Floats,
                period_x: float, period_y: float, box: tuple[int, int, int, int]) -> dict[str, Any] | None:
    x0, x1, y0, y1 = box
    lines_x, snapped_x = grid_lines(profile_x, period_x, x0, x1)
    lines_y, snapped_y = grid_lines(profile_y, period_y, y0, y1)
    if len(lines_x) < 3 or len(lines_y) < 3:
        return None
    lx, ly = np.asarray(lines_x), np.asarray(lines_y)
    left, right = np.tile(lx[:-1], (len(ly) - 1, 1)), np.tile(lx[1:], (len(ly) - 1, 1))
    top, bottom = np.tile(ly[:-1, None], (1, len(lx) - 1)), np.tile(ly[1:, None], (1, len(lx) - 1))
    colour, alpha, purity = _sample_cells(a, background, left, right, top, bottom)
    return {"colour": colour, "alpha": alpha, "purity": purity, "snapped": [snapped_x, snapped_y],
            "period": [period_x, period_y], "cell": [_mean_step(lx, x0, x1), _mean_step(ly, y0, y1)]}


def _lattice_cells(a: NDArray[Any], background: Mask, period_x: float, period_y: float,
                   box: tuple[int, int, int, int]) -> dict[str, Any]:
    """一张会弯的规则格子：格子数由格子本身定，只有它落在哪里按局部（每块 TILE 格）量，所以漂移几个像素的
    格子不会多出格子。"""
    height, width = a.shape[:2]
    x0, x1, y0, y1 = box
    change_x = np.abs(a[:, 1:] - a[:, :-1]).max(axis=2)
    change_x = np.where(change_x < FLOOR, 0.0, change_x)
    change_y = np.abs(a[1:] - a[:-1]).max(axis=2)
    change_y = np.where(change_y < FLOOR, 0.0, change_y)
    per_x, origin_x = _regular_lattice(_smooth(change_x[y0:y1].sum(axis=0)), x0, x1, period_x)
    per_y, origin_y = _regular_lattice(_smooth(change_y[:, x0:x1].sum(axis=1)), y0, y1, period_y)
    origin_x -= 2 * per_x
    origin_y -= 2 * per_y
    cols, rows = int((x1 - origin_x) / per_x) + 3, int((y1 - origin_y) / per_y) + 3
    step = max(1, TILE // 2)
    windows, bands = max(1, (cols - TILE) // step + 2), max(1, (rows - TILE) // step + 2)
    band_rows = [(round(origin_y + b * step * per_y), round(origin_y + (b * step + TILE) * per_y))
                 for b in range(bands)]
    band_cols = [(round(origin_x + w * step * per_x), round(origin_x + (w * step + TILE) * per_x))
                 for w in range(windows)]
    profiles_x = [_smooth(change_x[max(0, r0):max(1, min(height, r1))].sum(axis=0)) for r0, r1 in band_rows]
    profiles_y = [_smooth(change_y[:, max(0, c0):max(1, min(width, c1))].sum(axis=1)) for c0, c1 in band_cols]
    field_x = _shift_field(profiles_x, origin_x, per_x, bands, windows, step)
    field_y = _shift_field(profiles_y, origin_y, per_y, windows, bands, step).T
    cell_rows, cell_cols = np.arange(rows) + 0.5, np.arange(cols) + 0.5
    centres_b, centres_w = np.arange(bands) * step + TILE / 2.0, np.arange(windows) * step + TILE / 2.0

    def spread(field: Floats) -> Floats:
        along = np.array([np.interp(cell_cols, centres_w, field[b]) for b in range(field.shape[0])])
        return np.array([np.interp(cell_rows, centres_b, along[:, i]) for i in range(len(cell_cols))]).T

    left = np.tile(origin_x + np.arange(cols) * per_x, (rows, 1)) + spread(field_x)
    top = np.tile((origin_y + np.arange(rows) * per_y)[:, None], (1, cols)) + spread(field_y)
    colour, alpha, purity = _sample_cells(a, background, left, left + per_x, top, top + per_y)
    return {"colour": colour, "alpha": alpha, "purity": purity, "snapped": None, "period": [per_x, per_y],
            "cell": [per_x, per_y]}


def snap_picture(rgb: NDArray[Any], *, colors: int = 32, gap: float = MERGE_GAP, key: Any = None,
                 key_distance: float = KEY_DISTANCE, period: float | None = None,
                 method: str = "auto") -> dict[str, Any]:
    """把平涂底色上的一张模型画的像素画图变成 1 倍精灵。

    两种格子：``walk``（格线一次一个周期地跟着图自己的峰走：适合大而不匀的格子）和 ``lattice``（一张会弯的
    规则格子：适合小于 WALK_MIN 像素的格子，那时跟着每个峰走会多出格子）。``method`` 为 "auto" 时，最细的
    周期小于 WALK_MIN 像素就用 lattice，否则用 walk。（纯度，即格子里和这格颜色相同的像素比例，只报告、
    不作为评判：格线多了反而更纯。）

    起始格宽取 ``find_cells`` 的结果（人物边缘轮廓的 FFT，再用梳子）；它的峰太弱（低于 FFT_SURE）时，照旧
    取最细的强自相关周期。

    返回 ``{"sprite": 裁到人物的 RGBA uint8, "method", "period": [px, py]（找格子时的起点）, "cell": [px, py]
    （量出来的人物上格子的平均大小：图片模型的方块常常不是正方的）, "purity": {方法: 平均值}, "snapped",
    "finder": "fft"、"autocorrelation" 或 "given", "fft": find_cells 的结果（给了 ``period`` 时是 None）,
    "key": [r, g, b], "palette": uint8 (n, 3)}``。图上没有人物或找不到格子时抛 ValueError。
    """
    if method not in ("auto", "walk", "lattice"):
        raise ValueError("method must be auto, walk or lattice")
    a = np.asarray(rgb, np.float32)[..., :3]
    key = measure_key(a) if key is None else np.asarray(key, np.float64)
    background = np.sqrt(((a - key) ** 2).sum(axis=2)) < key_distance
    ys, xs = np.where(~background)
    if len(xs) < 16:
        raise ValueError("the picture has no figure on its key colour")
    box = (int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1)
    x0, x1, y0, y1 = box
    profile_x, profile_y = edge_profile(a, 1, y0, y1), edge_profile(a, 0, x0, x1)
    span_x, span_y = profile_x[max(0, x0 - 2):x1 + 2], profile_y[max(0, y0 - 2):y1 + 2]
    found = None
    if period:
        fine_x = fine_y = coarse_x = coarse_y = float(period)
        finder = "given"
    else:
        found = find_cells(change_profile(a, 1, y0, y1)[max(0, x0 - 2):x1 + 2],
                           change_profile(a, 0, x0, x1)[max(0, y0 - 2):y1 + 2])
        if min(found["cell"]) > 0 and min(found["strength"]) >= FFT_SURE:
            fine_x, fine_y = found["cell"]
            coarse_x, coarse_y = fine_x, fine_y
            finder = "fft"
        else:
            fine_x, fine_y = find_period(span_x)[0], find_period(span_y)[0]
            coarse_x, coarse_y = find_period_coarse(span_x), find_period_coarse(span_y)
            finder = "autocorrelation"
    if min(fine_x, fine_y) <= 0:
        raise ValueError("no pixel grid was found in the picture")
    if method == "auto":
        method = "lattice" if min(fine_x, fine_y) < WALK_MIN else "walk"
    if method == "walk":
        grid = _walk_cells(a, background, profile_x, profile_y, coarse_x or fine_x, coarse_y or fine_y, box)
    else:
        grid = _lattice_cells(a, background, fine_x, fine_y, box)
    if grid is None or not (grid["alpha"] > 0).any():
        raise ValueError("no pixel grid was found in the picture")
    chosen = method
    purity = {method: float(grid["purity"][grid["alpha"] > 0].mean())}
    opaque = grid["alpha"] > 0
    palette, index = merge_palette(grid["colour"][opaque], colors, gap)
    sprite = np.zeros((*opaque.shape, 4), dtype=np.uint8)
    sprite[opaque, :3] = palette[index]
    sprite[opaque, 3] = 255
    sprite = crop_to_figure(sprite)
    return {"sprite": sprite, "method": chosen, "period": [round(float(v), 3) for v in grid["period"]],
            "cell": [round(float(v), 3) for v in grid["cell"]],
            "purity": {name: round(v, 4) for name, v in purity.items()}, "snapped": grid["snapped"],
            "finder": finder, "fft": found, "key": [round(v) for v in key], "palette": palette_of(sprite)}


# --------------------------------------------------------------------------- small fixes of a sprite or frame

def edge_mask(opaque: Mask) -> Mask:
    """碰到外面（四邻）或画布边缘的不透明格子。"""
    padded = np.pad(opaque, 1, constant_values=False)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return opaque & ~inner


def outline_colour(rgba: RGBA) -> tuple[int, int, int] | None:
    """轮廓边上最多格子用的颜色：描边闭合的精灵的描边色。精灵是空的时是 None。"""
    edge = edge_mask(rgba[..., 3] > 0)
    if not edge.any():
        return None
    colours, counts = np.unique(rgba[edge][:, :3], axis=0, return_counts=True)
    r, g, b = (int(v) for v in colours[int(counts.argmax())])
    return r, g, b


def close_outline(rgba: RGBA, line: Sequence[int]) -> int:
    """碰到外面的有色格子都改成描边色（原地修改）。返回改了多少格。"""
    opaque = rgba[..., 3] > 0
    is_line = opaque & (rgba[..., 0] == line[0]) & (rgba[..., 1] == line[1]) & (rgba[..., 2] == line[2])
    hit = edge_mask(opaque) & ~is_line
    rgba[hit, :3] = np.asarray(line, np.uint8)
    return int(hit.sum())


def _key_share(cell: Floats, neighbour: Floats, key: Floats) -> float | None:
    """``cell`` 是 ``neighbour`` 和底色的混合（底色占三分之一以上）时，底色所占的比例；否则 None。"""
    span = key - neighbour
    length = float((span ** 2).sum())
    if length < 1.0:
        return None
    t = float(((cell - neighbour) * span).sum()) / length
    residual = float(np.sqrt(((cell - (neighbour + t * span)) ** 2).sum()))
    return t if 0.3 <= t <= 1.05 and residual < 28.0 else None


def _mixed_with_key(cell: Floats, neighbour: Floats, key: Floats) -> bool:
    """``cell`` 是不是 ``neighbour`` 和底色的混合（底色占三分之一以上）？"""
    return _key_share(cell, neighbour, key) is not None


def drop_key_mixed(rgba: RGBA, key: Sequence[float] | NDArray[Any],
                   line: Sequence[int] | None = None) -> dict[str, int]:
    """反复处理边上那些底色和人物混出来的格子（原地修改），直到边上没有为止。

    去掉后会让内部格子露出来的格子取它最暗的不透明邻居的颜色，其余的去掉。给了 ``line``（描边色）时，边上
    是描边色混了不超过四分之三底色的格子，是被底色盖住一半的描边格：取描边色并保留。返回
    ``{"removed", "darkened"}``。
    """
    key_rgb = np.asarray(key, np.float64)
    height, width = rgba.shape[:2]
    removed = darkened = 0
    ink = None if line is None else np.asarray(line, np.float64)[:3]
    for _ in range(4):
        opaque = rgba[..., 3] > 0
        edge = edge_mask(opaque)
        todo = []
        for y, x in zip(*np.nonzero(edge), strict=True):
            cell = rgba[y, x, :3].astype(np.float64)
            if ink is not None:
                share = _key_share(cell, ink, key_rgb)
                if share is not None and share <= 0.75:
                    rgba[y, x, :3] = np.round(ink)
                    darkened += 1
                    continue
            near = [(y + dy, x + dx) for dy, dx in NEAR4
                    if 0 <= y + dy < height and 0 <= x + dx < width and opaque[y + dy, x + dx]]
            inner = [q for q in near if not edge[q]]
            if any(_mixed_with_key(cell, rgba[q][:3].astype(np.float64), key_rgb) for q in (inner or near)):
                todo.append((y, x, near, inner))
        if not todo:
            break
        for y, x, near, inner in todo:
            if inner:
                darkest = min(near, key=lambda q: int(rgba[q][0]) * 3 + int(rgba[q][1]) * 6 + int(rgba[q][2]))
                rgba[y, x, :3] = rgba[darkest][:3]
                darkened += 1
            else:
                rgba[y, x] = 0
                removed += 1
    return {"removed": removed, "darkened": darkened}


def components(opaque: Mask) -> list[list[tuple[int, int]]]:
    """不透明格子的 8 连通分组，每组是 ``(y, x)`` 的列表。"""
    height, width = opaque.shape
    seen = np.zeros_like(opaque)
    out = []
    for y0 in range(height):
        for x0 in range(width):
            if opaque[y0, x0] and not seen[y0, x0]:
                group, stack = [], [(y0, x0)]
                seen[y0, x0] = True
                while stack:
                    y, x = stack.pop()
                    group.append((y, x))
                    for yy in (y - 1, y, y + 1):
                        for xx in (x - 1, x, x + 1):
                            if 0 <= yy < height and 0 <= xx < width and opaque[yy, xx] and not seen[yy, xx]:
                                seen[yy, xx] = True
                                stack.append((yy, xx))
                out.append(group)
    return out


def remove_islands(rgba: RGBA, smallest: int = 8) -> int:
    """不是人物本身、又少于 ``smallest`` 格的小块去掉（原地修改）。返回去掉的格数。"""
    groups = components(rgba[..., 3] > 0)
    if not groups:
        return 0
    figure = max(groups, key=len)
    removed = 0
    for group in groups:
        if group is not figure and len(group) < smallest:
            for y, x in group:
                rgba[y, x] = 0
            removed += len(group)
    return removed


def fill_single_holes(rgba: RGBA) -> int:
    """四邻都不透明的透明格子取四邻里最多的颜色（原地修改）。返回补了多少格。"""
    opaque = rgba[..., 3] > 0
    height, width = opaque.shape
    filled = 0
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if not opaque[y, x] and opaque[y - 1, x] and opaque[y + 1, x] and opaque[y, x - 1] and opaque[y, x + 1]:
                near = [tuple(int(v) for v in rgba[q]) for q in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))]
                rgba[y, x] = max(set(near), key=near.count)
                filled += 1
    return filled


def crop_to_figure(rgba: RGBA) -> RGBA:
    """裁到不透明内容的外框。"""
    rows, cols = np.where(rgba[..., 3] > 0)
    return rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def enlarge(rgba: RGBA, scale: int, background: Sequence[int] | NDArray[Any], margin: int = 0,
            size: int | None = None) -> RGBA:
    """把 1 倍精灵画成一张精确格子上的 RGB 图。

    每个精灵像素是 ``scale`` 像素见方的方块（最近邻），放在纯色背景上，四周留 ``margin`` 格；或者放在
    ``size`` 像素见方的画布中间、对齐到整格。放不下时抛 ValueError。
    """
    scale = int(scale)
    height, width = rgba.shape[:2]
    if size is None:
        canvas = np.empty(((height + 2 * margin) * scale, (width + 2 * margin) * scale, 3), dtype=np.uint8)
        left = top = margin * scale
    else:
        if width * scale > size or height * scale > size:
            raise ValueError(f"a {width}x{height} sprite at {scale}x does not fit a {size} px square")
        canvas = np.empty((size, size, 3), dtype=np.uint8)
        left, top = (size - width * scale) // 2, (size - height * scale) // 2
        left, top = left - left % scale, top - top % scale
    canvas[...] = np.asarray(background, np.uint8)
    big = np.repeat(np.repeat(rgba, scale, axis=0), scale, axis=1)
    region = canvas[top:top + height * scale, left:left + width * scale]
    mask = big[..., 3] > 0
    region[mask] = big[mask][:, :3]
    return canvas


def feet_point(rgba: RGBA) -> tuple[int, int]:
    """站立精灵的脚点：最下面三行的中点，落在最后一行上。"""
    opaque = rgba[..., 3] > 0
    rows = np.where(opaque.any(axis=1))[0]
    last = int(rows.max())
    cols = np.where(opaque[max(0, last - 2):last + 1].any(axis=0))[0]
    return round((int(cols.min()) + int(cols.max())) / 2.0), last


# --------------------------------------------------------------------------- video frames on a known lattice

def _cells(frame: NDArray[np.float32], x0: int, y0: int, width: int, height: int,
           scale: int) -> NDArray[np.float32]:
    quarter = max(1, scale // 4)
    inner = slice(quarter, scale - quarter)
    block = frame[y0:y0 + height * scale, x0:x0 + width * scale]
    return block.reshape(height, scale, width, scale, 3)[:, inner][:, :, :, inner]


def lattice_shift(frame: NDArray[Any], x0: int, y0: int, width: int, height: int, scale: int, key: Any,
                  key_distance: float = VIDEO_KEY_DISTANCE) -> tuple[int, int]:
    """格子在半格以内（每个方向大于 -scale/2、至多 scale/2 像素）挪多少，``frame`` 的格子最平：返回 ``(sx, sy)``。

    比 (x0, y0) 早 1 像素的格子是 -1，而不是 scale - 1（那样每格都会读到下一格）。格子内部在偏离真格子几个
    像素时仍然是平的，所以在和最平的一样平的偏移里取离 (0, 0) 最近的。在 (x0 + sx, y0 + sy) 读的调用方要给
    向后的偏移留出空间（pixel_motion.py 给帧四周补一格）。
    """
    frame = np.asarray(frame, np.float32)[..., :3]
    key = np.asarray(key, np.float32)
    found = []
    for sy in range(scale):
        for sx in range(scale):
            c = _cells(frame, x0 + sx, y0 + sy, width, height, scale)
            subject = (np.sqrt(((c - key) ** 2).sum(axis=-1)) > key_distance).mean(axis=(1, 3)) > 0.5
            if subject.any():
                found.append((float(c.std(axis=(1, 3)).max(axis=-1)[subject].mean()), sx, sy))
    if not found:
        return 0, 0
    low = min(f[0] for f in found)
    best = min((f for f in found if f[0] <= low + 0.5),
               key=lambda f: (max(min(f[1], scale - f[1]), min(f[2], scale - f[2])), f[0]))
    shift_x, shift_y = (int(s - scale if 2 * s > scale else s) for s in best[1:])
    return shift_x, shift_y


def _unmix(cells: Any, key: Any, palette: Any) -> tuple[NDArray[np.intp], Floats, Floats]:
    r = np.asarray(cells, np.float64).reshape(-1, 1, 3)
    p = np.asarray(palette, np.float64).reshape(1, -1, 3)
    d = np.asarray(key, np.float64).reshape(1, 1, 3) - p
    share = np.clip(((r - p) * d).sum(axis=2) / np.maximum((d ** 2).sum(axis=2), 1.0), 0.0, 1.0)
    left = np.sqrt(((r - (p + share[..., None] * d)) ** 2).sum(axis=2))
    best = (left + UNMIX_PENALTY * share).argmin(axis=1)
    rows = np.arange(len(best))
    return best, share[rows, best], left[rows, best]


def unmix_edge(cells: Any, key: Any, palette: Any) -> tuple[NDArray[np.intp], Floats]:
    """把视频帧边上的格子解释成调色板颜色混上底色。

    对每个格子颜色 ``(n, 3)``：代价最小的解释所用的调色板序号和底色比例（0 .. 1）。代价是剩下的 RGB 距离，
    加上满比例底色时的 UNMIX_PENALTY，所以调色板里有的颜色还是它自己，被盖住一半的描边格又是描边色，
    而不是调色板里最近的紫色。
    """
    best, share, _ = _unmix(cells, key, palette)
    return best, share


def drop_key_tinted(rgba: RGBA, key: Any, rare: int = 3) -> int:
    """精灵边上残留的底色（原地修改）。

    只有轮廓边上的格子才有、又是精灵另一种颜色明显混了底色的少见颜色：这样的格子取那种颜色，底色多过颜色时
    去掉。返回改了多少格。不处理的话，精灵调色板里会有一种带底色的颜色，它的每段视频的每一帧边缘都会被锁到
    这个颜色上。（设计里有和底色同色相的颜色时，要换一种底色，这里和别处都一样。）
    """
    opaque = rgba[..., 3] > 0
    if not opaque.any():
        return 0
    edge = edge_mask(opaque)[opaque]
    colours, inverse, counts = np.unique(rgba[opaque][:, :3], axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    on_edge = np.bincount(inverse, weights=edge.astype(np.float64), minlength=len(colours))
    suspect = (counts <= max(rare, int(0.002 * opaque.sum()))) & (on_edge == counts)
    if not suspect.any() or suspect.all():
        return 0
    others = colours[~suspect]
    best, share, left = _unmix(colours[suspect], key, others)
    ys, xs = np.nonzero(opaque)
    changed = 0
    for n, colour in enumerate(np.nonzero(suspect)[0]):
        if share[n] < UNMIX_CLEAR or left[n] >= UNMIX_LEFT:
            continue                                   # a colour of its own, not a tint
        cells = inverse == colour
        if share[n] > UNMIX_MOST:
            rgba[ys[cells], xs[cells]] = 0
        else:
            rgba[ys[cells], xs[cells], :3] = others[best[n]]
        changed += int(cells.sum())
    return changed


def snap_frame(frame: NDArray[Any], x0: int, y0: int, width: int, height: int, scale: int, key: Any,
               palette: NDArray[Any], key_distance: float = VIDEO_KEY_DISTANCE,
               key_mixed: bool = True) -> tuple[RGBA, dict[str, int]]:
    """在左上角为 (x0, y0) 的格子上读一帧视频：``width`` x ``height`` 格，每格 ``scale`` 像素。

    每格取内部的中位数；大部分是底色的格子透明；每种颜色换成 ``palette`` 里最近的颜色（OKLab）。``key_mixed``
    时先把轮廓边上的格子拆开（unmix_edge）：压缩会把底色混进运动人物的边缘，只靠调色板会把这些格子变成一圈
    最像底色的颜色；底色多过人物的边格去掉，露出来的格子再拆。返回 RGBA 帧和 ``{"cells", "notFlat",
    "keyMixed": 去掉的或明显去掉了底色的边格数}``。
    """
    frame = np.asarray(frame, np.float32)[..., :3]
    key = np.asarray(key, np.float32)
    c = _cells(frame, x0, y0, width, height, scale)
    subject = (np.sqrt(((c - key) ** 2).sum(axis=-1)) > key_distance).mean(axis=(1, 3)) > 0.5
    spread = c.std(axis=(1, 3)).max(axis=-1)
    median = np.median(c.transpose(0, 2, 1, 3, 4).reshape(height, width, -1, 3), axis=2)
    report = {"cells": int(subject.sum()), "notFlat": int((spread[subject] > FLAT_SPREAD).sum()), "keyMixed": 0}
    pal = np.asarray(palette, np.uint8).reshape(-1, 3)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    done = np.zeros((height, width), dtype=bool)
    if key_mixed:
        for _ in range(UNMIX_PASSES):
            ys, xs = np.nonzero(edge_mask(subject) & ~done)
            if not len(ys):
                break
            best, share = unmix_edge(median[ys, xs], key, pal)
            keep = share <= UNMIX_MOST
            out[ys[keep], xs[keep], :3] = pal[best[keep]]
            done[ys[keep], xs[keep]] = True
            subject[ys[~keep], xs[~keep]] = False
            report["keyMixed"] += int((~keep).sum()) + int((share[keep] > UNMIX_CLEAR).sum())
            if keep.all():
                break
    rest = subject & ~done
    if rest.any():
        d = ((to_oklab(median[rest])[:, None, :] - to_oklab(pal)[None, :, :]) ** 2).sum(axis=2)
        out[rest, :3] = pal[d.argmin(axis=1)]
    out[subject, 3] = 255
    return out, report


def frame_distance(a: NDArray[Any], b: NDArray[Any]) -> int:
    """两帧有多少格不同。"""
    return int((a != b).any(axis=2).sum())


def moving_span(frames: Sequence[NDArray[Any]], share: float = 0.25) -> tuple[int, int]:
    """动作前的那个静止帧和动作后的那个静止帧：两者之间人物逐帧真的在动。

    （不是"和第一帧不同"：人物停在离起点一格的地方，就会一直算到片尾。）一步改变的格数超过这段视频第三大的
    一步的 ``share`` 倍才算在动，这样一两个毛刺定不了标准。
    """
    steps = [frame_distance(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    top = sorted(steps)[-3] if len(steps) >= 3 else max(steps, default=0)
    busy = [i for i, step in enumerate(steps) if step > share * top] if top else []
    return (busy[0], busy[-1] + 1) if busy else (0, len(frames) - 1)


def find_cycle(frames: Sequence[NDArray[Any]], shortest: int = 10, longest: int = 46) -> dict[str, Any]:
    """从帧本身找出视频的循环。

    周期是平均来说帧最相像的那个滞后，起点是和一个周期后的帧最像的那一帧。返回 ``{"period", "start",
    "closure", "scores"}``（帧号从 0 数）；视频太短时 "period" 是 0。
    """
    first, last = moving_span(frames)
    scores: dict[int, float] = {}
    for lag in range(shortest, longest + 1):
        pairs = [frame_distance(frames[i], frames[i + lag]) for i in range(first, last - lag)]
        if len(pairs) >= min(lag, 12):
            scores[lag] = float(np.mean(pairs))
    if not scores:
        return {"period": 0, "start": first, "closure": 0, "scores": {}}
    period = min(scores, key=lambda lag: scores[lag])
    starts = [(frame_distance(frames[i], frames[i + period]), i) for i in range(first + 2, last - period - 1)]
    closure, start = min(starts) if starts else (frame_distance(frames[first], frames[first + period]), first)
    return {"period": int(period), "start": int(start), "closure": int(closure),
            "scores": {int(k): round(v, 1) for k, v in sorted(scores.items())}}


def pick_cycle(start: int, period: int, count: int) -> list[int]:
    """一个循环里均匀分布的 ``count`` 帧。"""
    return [start + round(j * period / count) for j in range(count)]


def pick_motion(frames: Sequence[NDArray[Any]], count: int, first: int | None = None,
                last: int | None = None) -> list[int]:
    """``first`` 到 ``last`` 之间一个动作的 ``count`` 帧，按动了多少等距挑：快的部分比停顿分到更多帧。

    默认范围是动作区间（以静止帧开头和结尾）。
    """
    lo, hi = moving_span(frames)
    first = lo if first is None else first
    last = hi if last is None else last
    if last <= first or count < 2:
        return [first]
    steps = np.array([frame_distance(frames[i], frames[i + 1]) for i in range(first, last)], dtype=np.float64) + 1.0
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    targets = np.linspace(0.0, travelled[-1], count)
    picked = [first + int(np.abs(travelled - t).argmin()) for t in targets]
    out: list[int] = []
    for pick in picked:                               # no frame twice: move a repeat to the next free frame
        i = pick
        while i in out and i < last:
            i += 1
        if i not in out:
            out.append(i)
    return sorted(out)


def head_lock(frame: RGBA, sprite: RGBA, head: Mask, at: Sequence[int], *,
              line: Sequence[int] | None = None, share: float = LOCK_SHARE, reach: int = 10) -> dict[str, Any]:
    """把精灵自己的头放到帧里头所在的地方（原地修改）。

    ``head`` 是精灵上的布尔掩码；``at`` 是精灵在帧画布上的 (x, y)。在 ``reach`` 以内找头部格子已经相同最多的
    整像素偏移；至少 ``share`` 的格子相同时，去掉帧自己在那里的头（头部颜色的格子，再去掉旁边已经没有有色格子
    的描边格；举过头顶的刀留着），贴上精灵的头。返回 ``{"offset": [dx, dy], "share", "locked"}``。
    """
    hy, hx = np.nonzero(head)
    height, width = frame.shape[:2]
    best = (-1, 0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            ys, xs = hy + at[1] + dy, hx + at[0] + dx
            if ys.min() < 0 or xs.min() < 0 or ys.max() >= height or xs.max() >= width:
                continue
            same = int((frame[ys, xs] == sprite[hy, hx]).all(axis=1).sum())
            if same > best[0]:
                best = (same, dx, dy)
    same, dx, dy = best
    info = {"offset": [dx, dy], "share": round(max(same, 0) / max(1, len(hy)), 3), "locked": False}
    if same < 0 or same / len(hy) < share:
        return info
    ys, xs = hy + at[1] + dy, hx + at[0] + dx
    lines = {tuple(int(v) for v in line)} if line is not None else set()
    colours = {tuple(int(v) for v in c) for c in sprite[hy, hx][:, :3]} - lines
    under = np.zeros((height, width), dtype=bool)
    under[ys, xs] = True
    bottom, left, right = int(ys.max()) - 3, max(0, int(xs.min()) - 1), min(width, int(xs.max()) + 2)
    for y in range(0, max(0, bottom)):
        for x in range(left, right):
            if frame[y, x, 3] and not under[y, x] and tuple(int(v) for v in frame[y, x, :3]) in colours:
                frame[y, x] = 0
    frame[ys, xs] = sprite[hy, hx]
    for y in range(0, max(0, bottom)):
        for x in range(left, right):
            if frame[y, x, 3] and not under[y, x] and tuple(int(v) for v in frame[y, x, :3]) in lines:
                near = frame[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 4)
                if not any(c[3] and tuple(int(v) for v in c[:3]) not in lines for c in near):
                    frame[y, x] = 0
    frame[ys, xs] = sprite[hy, hx]
    info["locked"] = True
    return info


# --------------------------------------------------------------------------- a master and what is made from it

LINE_DARK = 48.0          # a cell at most this light, or 24 above the line colour, is a cell of the dark outline
EQUAL = 60.0              # channel differences (summed) under which a picture's cell is the cell of the sprite it shows
NEAR_KEY = 1.8            # an edge cell nearer to the key colour than this many KEY_DISTANCEs is key left on the edge
LEG_SHARE = 0.16          # a column this tall (a share of the sprite's height) above the ground is a leg,
                          # not a blade's tip
FEW_COLOURS = 16          # a palette of at most this many colours ...
FEW_HUE = 3.0             # ... counts hue this much more than lightness when it is brought down (fewer_colours)
FLAT_RANGE = 36.0         # the range of a cell's colours (max - min of every channel, summed) under which
                          # the cell is flat
SPILL = 20.0              # an edge cell whose key channels lead the others by more than this carries key
                          # (the package's gate)
SPILL_BALANCE = 0.5       # ... for a key of two channels, only where min/max of those two is at least this
CLEAR = 0.2               # OKLab distance from which two colours are clearly apart (what a doubled row shows)
_LIGHT = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def lightness(rgb: Any) -> NDArray[np.float32]:
    """颜色或精灵各格的亮度（luma，0..255）。"""
    luma: NDArray[np.float32] = np.asarray(rgb, np.float32)[..., :3] @ _LIGHT
    return luma


def fewer_colours(colours: Any, count: int, rounds: int = 30, hue: float = 1.0, common: bool = False) -> RGBA:
    """把颜色 ``(n, 3)`` 减到至多 ``count`` 种。

    在 OKLab 里做 k-means，起点是最远点采样，所以每种色相都有一个中心、每次结果一样；每个中心取它那组颜色
    RGB 的中位数。（一次次合并最近的一对会把深海军蓝、棕和黑并到一起：那是 ``merge_palette``，适合小精灵的
    几种平涂色，不适合柔和着色的。）``hue`` 是两个色度轴相对亮度的权重：大于 1 时，灰阶的台阶会先合并，而
    淡肤色不会被淹没在里面，十几色的调色板需要这样。``common`` 时中心取那组里最常见的颜色而不是中位数：
    几种平涂色仍是图里原有的颜色（每个通道各自取中位数可能得到一个没有格子用的颜色）。``count`` 或 ``rounds``
    小于 1 时抛 ValueError。
    """
    colours = np.asarray(colours, np.uint8).reshape(-1, 3)
    if count < 1:
        raise ValueError("count is at least 1")
    lab = np.asarray(to_oklab(colours.astype(np.float32)), np.float64) * np.array([1.0, hue, hue])
    uniq = np.unique(np.round(lab, 4), axis=0)
    if len(uniq) <= count:
        same: RGBA = colours.copy()
        return same
    seeds = [uniq[0]]
    dist = ((uniq - seeds[0]) ** 2).sum(axis=1)
    for _ in range(count - 1):
        seeds.append(uniq[int(dist.argmax())])
        dist = np.minimum(dist, ((uniq - seeds[-1]) ** 2).sum(axis=1))
    centres = np.array(seeds, np.float64)
    near: NDArray[np.intp] | None = None
    for _ in range(rounds):
        now = ((lab[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        if near is not None and (now == near).all():
            break
        near = now
        for k in range(count):
            if (near == k).any():
                centres[k] = lab[near == k].mean(axis=0)
    if near is None:
        raise ValueError("rounds is at least 1")
    out: RGBA = colours.copy()
    for k in range(count):
        if (near == k).any():
            if common:
                members, counts = np.unique(colours[near == k], axis=0, return_counts=True)
                out[near == k] = members[int(counts.argmax())]
            else:
                out[near == k] = np.round(np.median(colours[near == k], axis=0))
    return out


def _shows(cells: RGBA) -> Floats:
    """每格多一行会显出多少：它所在的同色竖条变长多少（n 行的条是 1/n），乘上这条和上下的区分有多明显
    （0..1：上下两个 OKLab 距离里小的那个除以 CLEAR；外面算 1）。另一种颜色上的一行线每格是 1；长条里的一格，
    或柔和着色的一级台阶里的一格，几乎是 0。"""
    height, width = cells.shape[:2]
    lab = to_oklab(cells[..., :3])
    out = np.zeros((height, width), dtype=np.float64)

    def apart(y: int, x: int, other: int) -> float:
        if other < 0 or other >= height or cells[other, x, 3] == 0:
            return 1.0
        return min(1.0, float(np.sqrt(((lab[y, x] - lab[other, x]) ** 2).sum())) / CLEAR)

    for x in range(width):
        y = 0
        while y < height:
            end = y + 1
            while end < height and (cells[end, x] == cells[y, x]).all():
                end += 1
            if cells[y, x, 3] > 0:
                out[y:end, x] = min(apart(y, x, y - 1), apart(end - 1, x, end)) / (end - y)
            y = end
    return out


def _doubled(cells: RGBA, row: int, line: Sequence[int] | None) -> tuple[RGBA, RGBA, NDArray[np.int64]]:
    """第 ``row`` 行加倍后变成的两行，以及每列是哪段在变长（0：这格自己的，1：下面那段，-1：上面那段）。

    两行都是这一行本身，除非那样会让描边变成两格粗：``line`` 色的格子上面挨着外面、它下面的副本又哪儿都不挨着
    外面时，副本取下面那格的颜色；反过来也一样。这样长的是人物的内部，不是描边。
    """
    height, width = cells.shape[:2]
    upper, lower = cells[row].copy(), cells[row].copy()
    grown = np.zeros(width, dtype=np.int64)
    if line is None:
        return upper, lower, grown
    ink = np.asarray(line, np.uint8)
    empty = np.zeros((width, 4), dtype=np.uint8)
    here = cells[row]
    above = cells[row - 1] if row > 0 else empty
    below = cells[row + 1] if row + 1 < height else empty
    opaque = here[:, 3] > 0
    padded = np.pad(opaque, 1, constant_values=False)
    inked = opaque & (here[:, :3] == ink).all(axis=1) & padded[:-2] & padded[2:]        # ... with a cell on both sides

    def inside(cells_: RGBA) -> Mask:
        filled: Mask = (cells_[:, 3] > 0) & ~(cells_[:, :3] == ink).all(axis=1)
        return filled

    take_below = inked & (above[:, 3] == 0) & inside(below)
    take_above = inked & (below[:, 3] == 0) & inside(above)
    lower[take_below] = below[take_below]
    upper[take_above] = above[take_above]
    grown[take_below], grown[take_above] = 1, -1
    return upper, lower, grown


def doubling_cost(rgba: RGBA, line: Sequence[int] | None = None) -> Floats:
    """每一行加倍会显出多少：这一行各格上、在那里变长的那段多一行显出的量（``_shows``）之和。

    给了 ``line`` 时描边不长，见 ``_doubled``。横穿眼睛、腰带或细刀的行代价高，横穿平涂色和竖直描边的行便宜。
    """
    cells = np.asarray(rgba, np.uint8)
    height, width = cells.shape[:2]
    shows = _shows(cells)
    columns = np.arange(width)
    return np.array([shows[np.clip(row + _doubled(cells, row, line)[2], 0, height - 1), columns].sum()
                     for row in range(height)], dtype=np.float64)


def add_rows(rgba: RGBA, count: int, line: Sequence[int] | None = None) -> tuple[RGBA, list[int]]:
    """不重画地把精灵加高 ``count`` 行。

    把人物切成 ``count`` 段等高的部分，每段里把加倍后最不显眼的一行（``doubling_cost``）加倍，所以人物均匀地
    变高，一行宽的线仍是一行，给了 ``line``（描边色）时描边仍是一格粗。返回精灵和输入里被加倍的行号。
    """
    cells = np.asarray(rgba, np.uint8)
    height = cells.shape[0]
    count = int(min(max(0, count), height))
    if count == 0:
        return cells.copy(), []
    cost = doubling_cost(cells, line)
    edges = np.linspace(0, height, count + 1)
    picks = []
    for k in range(count):
        lo = round(edges[k])
        hi = max(lo + 1, round(edges[k + 1]))
        part = cost[lo:hi]
        cheapest = np.where(part <= part.min() + 1e-9)[0]
        picks.append(lo + int(cheapest[len(cheapest) // 2]))
    rows: list[RGBA] = []
    for row in range(height):
        if row in picks:
            rows.extend(_doubled(cells, row, line)[:2])
        else:
            rows.append(cells[row])
    return np.ascontiguousarray(np.stack(rows)), picks


def add_columns(rgba: RGBA, count: int, line: Sequence[int] | None = None) -> tuple[RGBA, list[int]]:
    """另一个轴上的 ``add_rows``：把精灵加宽 ``count`` 列。"""
    wider, picks = add_rows(np.swapaxes(np.asarray(rgba, np.uint8), 0, 1), count, line)
    return np.ascontiguousarray(np.swapaxes(wider, 0, 1)), picks


def feet_runs(rgba: RGBA) -> tuple[list[tuple[int, int]], int]:
    """站立人物的脚所在的连续格段（起始列，结束列），以及脚所在的行。

    拿在一侧的武器或法杖也可能碰到地面。脚所在的行是至少六格宽的最低一行；在它和它上一行的格段里，脚是这样的
    格段：有一列至少有精灵高度的 LEG_SHARE 那么高（刀尖很低），至少三格宽，并且至少是这类格段里最宽那段的
    0.6（法杖很细；转过身的人物远侧的腿比近侧的略窄）。没有格段符合时取最宽的那段。
    """
    opaque = rgba[..., 3] > 0
    wide = np.where(opaque.sum(axis=1) >= 6)[0]
    if not len(wide):
        x, y = feet_point(rgba)
        return [(int(x), int(x))], int(y)
    base = int(wide.max())
    need = max(8, round(LEG_SHARE * opaque.shape[0]))
    band = opaque[max(0, base - 1):base + 1].any(axis=0)

    def tall(x: int) -> int:
        y = base if opaque[base, x] else base - 1
        count = 0
        while y >= 0 and opaque[y, x]:
            count += 1
            y -= 1
        return count

    runs: list[tuple[int, int]] = []
    start = None
    for x, on in enumerate([*list(band), False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x - 1))
            start = None
    legs = [r for r in runs if max(tall(x) for x in range(r[0], r[1] + 1)) >= need]
    widest = max((r[1] - r[0] + 1 for r in legs), default=0)
    feet = [r for r in legs if r[1] - r[0] + 1 >= max(3, math.ceil(0.6 * widest))]
    if not feet:
        feet = [max(runs, key=lambda r: r[1] - r[0])]
    return feet, base


def boots(rgba: RGBA) -> tuple[float, int]:
    """站立人物双脚的中点（列号，可能是半格）和最低行：人物站的点，拿在一侧的武器不会挪动它（见 ``feet_runs``）。"""
    runs, base = feet_runs(rgba)
    return (runs[0][0] + runs[-1][1]) / 2.0, base


def drop_key_near(rgba: RGBA, key: Any, times: float = NEAR_KEY, passes: int = 3) -> int:
    """一圈一圈去掉边上仍然接近底色的格子（原地修改）。

    轮廓边上的格子可能底色多过人物，却没被算成背景。返回去掉了多少格。
    """
    key = np.asarray(key, np.float32)
    dropped = 0
    for _ in range(passes):
        opaque = rgba[..., 3] > 0
        near = opaque & edge_mask(opaque) & (np.sqrt(((rgba[..., :3].astype(np.float32) - key) ** 2).sum(axis=2))
                                              < times * KEY_DISTANCE)
        if not near.any():
            break
        rgba[near, 3] = 0
        dropped += int(near.sum())
    return dropped


def key_lead(rgb: Any, key: Any) -> NDArray[np.float32]:
    """颜色里底色的那几个通道比其他通道高出多少：min(底色的通道) - max(其他通道)。

    这是成品包残留检查（forge_matte.matte_qa）用的量。底色有两个通道时（品红）只在那两个通道平衡处算：
    深红比绿色高出同样多，但它不是溢色。
    """
    key = np.asarray(key, np.float32)[:3]
    high = key > 127.5
    colours = np.asarray(rgb, np.float32)[..., :3]
    if high.all() or not high.any():
        return np.zeros(colours.shape[:-1], dtype=np.float32)
    lead: NDArray[np.float32] = colours[..., high].min(axis=-1) - colours[..., ~high].max(axis=-1)
    if int(high.sum()) == 2:
        two = colours[..., high]
        lead = np.where(two.min(axis=-1) / np.maximum(two.max(axis=-1), 1.0) >= SPILL_BALANCE, lead, 0.0)
    return lead


def drop_key_spill(rgba: RGBA, key: Any, passes: int = 3) -> dict[str, int]:
    """处理按成品包检查的量（``key_lead`` 超过 SPILL）带着底色的边格（原地修改）。

    每格解释成人物别处有的颜色加一部分底色（``unmix_edge``）：底色多过人物的去掉，其余取那种颜色。有深色描边
    的画风能遮住染色的边，没有描边的会露出来，这样的格子有百分之一成品包就不合格。返回
    ``{"removed", "recoloured"}``。
    """
    removed = recoloured = 0
    for _ in range(passes):
        opaque = rgba[..., 3] > 0
        spill = opaque & edge_mask(opaque) & (key_lead(rgba, key) > SPILL)
        if not spill.any():
            break
        palette = (np.unique(rgba[opaque & ~spill][:, :3], axis=0) if (opaque & ~spill).any()
                   else np.zeros((0, 3), np.uint8))
        clean = palette[key_lead(palette, key) <= SPILL] if len(palette) else palette
        cells = np.argwhere(spill)
        if not len(clean):
            rgba[spill, 3] = 0
            removed += len(cells)
            break
        best, share = unmix_edge(rgba[spill][:, :3], key, clean)
        gone = share > UNMIX_MOST
        rgba[cells[gone, 0], cells[gone, 1], 3] = 0
        rgba[cells[~gone, 0], cells[~gone, 1], :3] = clean[best[~gone]]
        removed += int(gone.sum())
        recoloured += int((~gone).sum())
    return {"removed": removed, "recoloured": recoloured}


def drop_key_holes(rgba: RGBA, key: Any, times: float = NEAR_KEY, most: int = 3) -> int:
    """去掉人物内部仍然接近底色的格子（原地修改）。

    人物里一两格宽的空隙（环的内圈、宝石和镶座之间）读出来是底色混上邻居，它不是边格。只去掉至多 ``most``
    格的小组：更大片接近底色的是人物自己的颜色，那是底色选得不好。返回去掉了多少格。
    """
    key = np.asarray(key, np.float32)
    near = (rgba[..., 3] > 0) & (np.sqrt(((rgba[..., :3].astype(np.float32) - key) ** 2).sum(axis=2))
                                 < times * KEY_DISTANCE)
    dropped = 0
    for group in components(near):
        if len(group) <= most:
            for j, i in group:
                rgba[j, i, 3] = 0
            dropped += len(group)
    return dropped


def ink_key_mixed(rgba: RGBA, key: Any, line: Sequence[int], most: int = 3) -> int:
    """人物里任何地方是描边色混了八分之一到四分之三底色的格子，改成描边色（原地修改）。

    两部分之间的窄缝（头发和旁边的法杖）会画成这样的混合，它不是边格。留着的话，这一格就成了精灵调色板里的
    一种颜色，视频帧里每个被压缩染上底色的边格都会读成它。只处理至多 ``most`` 格的小组：这条颜色线上更大的
    一片（品红底上的紫色斗篷）是人物自己的颜色。返回改了多少格。
    """
    key = np.asarray(key, np.float64)
    ink = np.asarray(line, np.float64)[:3]
    span = key - ink
    length = float((span ** 2).sum())
    if length < 1.0:
        return 0
    cells = rgba[..., :3].astype(np.float64)
    share = ((cells - ink) * span).sum(axis=2) / length
    left = np.sqrt(((cells - (ink + share[..., None] * span)) ** 2).sum(axis=2))
    blend = (rgba[..., 3] > 0) & (share >= 0.125) & (share <= 0.75) & (left < 28.0)
    inked = 0
    for group in components(blend):
        if len(group) <= most:
            for j, i in group:
                rgba[j, i, :3] = np.round(ink)
            inked += len(group)
    return inked


def _sides(opaque: Mask) -> NDArray[np.int32]:
    """每格的四个邻居里有几个不透明。"""
    p = np.pad(opaque, 1, constant_values=False)
    return p[:-2, 1:-1].astype(np.int32) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]


def _beside(mask: Mask) -> Mask:
    """四邻里有 ``mask`` 格子的格子。"""
    out = np.zeros_like(mask)
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def rule_outline(rgba: RGBA, line: Sequence[int] | None = None,
                 only: NDArray[Any] | None = None) -> tuple[RGBA, dict[str, Any]]:
    """按规则把精灵的描边做成一条闭合的线。

    只靠一边或者不靠任何边挂在人物上的深色格子是碎点，去掉；亮的格子裸露在边上时，在它外面画线（人物什么都
    不丢）；边上的每个深色格子都取同一种描边色（``line``，不给时取精灵边上最常见的颜色）。``only``（精灵格子的
    掩码）把规则限制在这些格子和由它们长出来的格子上，精灵的其余部分完全不动。返回裁到人物的新精灵和
    ``{"line", "specks", "bareCells", "lineCellsAdded", "closed", "offset": 输入的 (0, 0) 格在结果里的位置}``。
    精灵是空的时抛 ValueError。
    """
    out = np.pad(np.asarray(rgba, np.uint8), ((1, 1), (1, 1), (0, 0)))
    where = (np.ones(out.shape[:2], dtype=bool) if only is None
             else np.pad(np.asarray(only, bool), 1, constant_values=False))
    colour = line if line is not None else outline_colour(rgba)
    if colour is None:
        raise ValueError("the sprite is empty")
    line_rgb = np.asarray(colour, np.float32)[:3]
    limit = max(LINE_DARK, float(lightness(line_rgb)) + 24.0)
    opaque = out[..., 3] > 0
    specks = 0
    while True:
        hang = opaque & where & (lightness(out) <= limit) & (_sides(opaque) <= 1)
        if not hang.any():
            break
        out[hang, 3] = 0
        specks += int(hang.sum())
        opaque = out[..., 3] > 0
    bare = edge_mask(opaque) & where & (lightness(out) > limit)
    grow = _beside(bare) & ~opaque
    out[grow, :3] = np.round(line_rgb)
    out[grow, 3] = 255
    opaque = out[..., 3] > 0
    edge = edge_mask(opaque)
    dark = opaque & (lightness(out) <= limit)
    out[edge & dark & (where | grow), :3] = np.round(line_rgb)
    closed = not (edge & ~dark & (where | grow)).any()
    ys, xs = np.where(opaque)
    if not len(xs):
        raise ValueError("the sprite is empty")
    x0, y0 = int(xs.min()), int(ys.min())
    sprite = np.ascontiguousarray(out[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1])
    return sprite, {"line": [round(float(v)) for v in line_rgb], "specks": specks,
                    "bareCells": int(bare.sum()), "lineCellsAdded": int(grow.sum()), "closed": bool(closed),
                    "offset": [1 - x0, 1 - y0]}


def _middles(rgb: NDArray[np.float32], cell: float, ox: float, oy: float, cols: int,
             rows: int) -> NDArray[np.float32]:
    """格子每格中间的颜色（那里九个点的平均）：快，供搜索用。"""
    xs = np.clip((ox + (np.arange(cols) + 0.5) * cell).astype(np.int64), 2, rgb.shape[1] - 3)
    ys = np.clip((oy + (np.arange(rows) + 0.5) * cell).astype(np.int64), 2, rgb.shape[0] - 3)
    out = np.zeros((rows, cols, 3), dtype=np.float32)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            out += rgb[np.ix_(ys + dy, xs + dx)]
    return out / 9.0


def _stretch_middle(value: Callable[[int], int], count: int, slack: int, half: float) -> float:
    """0 附近、``value`` 保持在 ``count - slack`` 以上的那段整像素的中点，两边各至多走到 ``half``。"""
    lo = hi = 0
    while lo > -half and value(lo - 1) >= count - slack:
        lo -= 1
    while hi < half and value(hi + 1) >= count - slack:
        hi += 1
    return (lo + hi) / 2.0


def fit_lattice(rgb: NDArray[Any], ruler: RGBA, cell: float, at: Sequence[int] = (0, 0), *, spread: float = 1.0,
                reach: float = 36.0) -> dict[str, Any]:
    """一个已知的 1 倍精灵（``ruler``）在一张把它放大了的图里的位置。

    图的格子预计约 ``cell`` 像素，标尺的 (0, 0) 格在从图左上角起的格子的第 ``at`` 格（图片模型对"照原样画出
    附图"给的图就是这样，略有挪动和缩放）。先在 ``reach`` 像素以内找标尺格子中点相同最多的位置；再按严格计数
    在 ``spread`` 像素以内重新找格宽和位置：一格的内半部分里散开的九个点全都相同才算相同，所以横穿精灵漂移
    的格子会丢格。一格是平的，好几个格宽和位置和最好的一样好：取每段这样的区间的中点，那才是格子真正所在。
    返回按严格计数的 ``{"cell", "offset": [x, y]（格子左上角的像素位置）, "equal", "cells", "share"}``。
    """
    a = np.asarray(rgb, np.float32)[..., :3]
    ruler = np.asarray(ruler, np.uint8)
    rows, cols = ruler.shape[:2]
    on = ruler[..., 3] > 0
    want = ruler[..., :3].astype(np.float32)
    total = int(on.sum())
    high, wide = a.shape[0] - 1, a.shape[1] - 1

    def loose(c: float, ox: float, oy: float) -> int:
        got = _middles(a, c, ox + at[0] * c, oy + at[1] * c, cols, rows)
        return int(((np.abs(got - want).sum(axis=2) < EQUAL) & on).sum())

    def strict(c: float, ox: float, oy: float) -> int:
        xs = ox + (at[0] + np.arange(cols) + 0.5) * c
        ys = oy + (at[1] + np.arange(rows) + 0.5) * c
        worst = np.zeros((rows, cols), dtype=np.float32)
        for dy in (-0.25 * c, 0.0, 0.25 * c):
            for dx in (-0.25 * c, 0.0, 0.25 * c):
                got = a[np.ix_(np.clip(ys + dy, 0, high).astype(np.int64), np.clip(xs + dx, 0, wide).astype(np.int64))]
                worst = np.maximum(worst, np.abs(got - want).sum(axis=2))
        return int(((worst < EQUAL) & on).sum())

    step = max(1.0, round(cell / 5.0))
    best = (-1, float(cell), 0.0, 0.0)
    for c in np.arange(cell - spread, cell + spread + 1e-6, 0.1):
        for oy in np.arange(-reach, reach + 1e-6, step):
            for ox in np.arange(-reach, reach + 1e-6, step):
                n = loose(float(c), float(ox), float(oy))
                if n > best[0]:
                    best = (n, float(c), float(ox), float(oy))
    _, c0, x0, y0 = best
    mid_x, mid_y = at[0] + cols / 2.0, at[1] + rows / 2.0          # the ruler's middle in cells: it stays put when the
    px, py = x0 + mid_x * c0, y0 + mid_y * c0                      # cell size changes
    slack = max(1, round(0.005 * total))
    sizes = [float(c) for c in np.arange(cell - spread, cell + spread + 1e-6, 0.05)]
    found = []
    for c in sizes:
        found.append(max((strict(c, px + dx - mid_x * c, py + dy - mid_y * c), -abs(dx) - abs(dy), float(dx), float(dy))
                         for dy in np.arange(-step, step + 1e-6, 1.0) for dx in np.arange(-step, step + 1e-6, 1.0)))
    top = max(n for n, _, _, _ in found)
    peak = max(range(len(sizes)), key=lambda i: (found[i][0], -abs(sizes[i] - cell)))
    lo = hi = peak
    while lo > 0 and found[lo - 1][0] >= top - slack:
        lo -= 1
    while hi < len(sizes) - 1 and found[hi + 1][0] >= top - slack:
        hi += 1
    c1 = (sizes[lo] + sizes[hi]) / 2.0
    near = min(range(len(sizes)), key=lambda i: abs(sizes[i] - c1))
    x1, y1 = px + found[near][2] - mid_x * c1, py + found[near][3] - mid_y * c1
    count = strict(c1, x1, y1)
    x1 += _stretch_middle(lambda d: strict(c1, x1 + d, y1), count, slack, cell)
    y1 += _stretch_middle(lambda d: strict(c1, x1, y1 + d), count, slack, cell)
    count = strict(c1, x1, y1)
    return {"cell": round(c1, 3), "offset": [round(x1, 2), round(y1, 2)], "equal": int(count), "cells": total,
            "share": round(count / float(max(1, total)), 4)}


def _flat_cells(a: NDArray[np.float32], cell: float, ox: float, oy: float, cols: int, rows: int, points: int = 5,
                inner: float = 0.25) -> Mask:
    """格子里哪些格是平的：一格内半部分里散开的 25 个点的颜色彼此在 FLAT_RANGE 以内（各通道的极差之和）。"""
    low: NDArray[np.float32] | None = None
    high: NDArray[np.float32] | None = None
    for fy in np.linspace(inner, 1.0 - inner, points):
        ys = np.clip(oy + (np.arange(rows) + fy) * cell, 0, a.shape[0] - 1).astype(np.int64)
        for fx in np.linspace(inner, 1.0 - inner, points):
            xs = np.clip(ox + (np.arange(cols) + fx) * cell, 0, a.shape[1] - 1).astype(np.int64)
            got = a[np.ix_(ys, xs)]
            low = got if low is None else np.minimum(low, got)
            high = got if high is None else np.maximum(high, got)
    assert low is not None and high is not None          # points >= 1: at least one sample
    flat: Mask = (high - low).sum(axis=2) < FLAT_RANGE
    return flat


def lattice_phase(rgb: NDArray[Any], cell: float, offset: Sequence[float], box: Sequence[int]) -> dict[str, Any]:
    """格子挪多少（整像素，每个方向半格以内），``box`` 里的格子最平。

    ``box`` 是（起始列、起始行、结束列、结束行，单位是左上角在 ``offset`` 的格子的格）。图片模型在第一个人物
    旁边画的第二个人物格子大小一样，但不一定落在第一个人物的格子上：差半格时，读出来的每格都是两格的混合。
    一样好的偏移里取中间那个。返回 ``{"shift": [dx, dy], "flat", "flatUnshifted", "cells"}``。``box`` 里一格都
    没有时抛 ValueError。
    """
    a = np.asarray(rgb, np.float32)[..., :3]
    col0, row0, col1, row1 = (int(v) for v in box)
    cols, rows = col1 - col0, row1 - row0
    if cols < 1 or rows < 1:
        raise ValueError("the box holds no cell")

    def flat(dx: float, dy: float) -> int:
        return int(_flat_cells(a, cell, offset[0] + dx + col0 * cell, offset[1] + dy + row0 * cell, cols, rows).sum())

    half = int(cell // 2)
    score, _, best_x, best_y = max((flat(x, y), -abs(x) - abs(y), x, y)
                                   for y in range(-half, half + 1) for x in range(-half, half + 1))
    slack = max(1, round(0.005 * score))
    dx = best_x + _stretch_middle(lambda d: flat(best_x + d, best_y), score, slack, half)
    dy = best_y + _stretch_middle(lambda d: flat(dx, best_y + d), score, slack, half)
    return {"shift": [float(dx), float(dy)], "flat": flat(dx, dy), "flatUnshifted": flat(0, 0), "cells": cols * rows}


def read_lattice(rgb: NDArray[Any], cell: float, offset: Sequence[float], cols: int, rows: int,
                 inner: float = 0.2) -> NDArray[np.float32]:
    """把格子的每格读成一种颜色：内部的中位数（float32，rows x cols x 3）。落在图外的格子是黑色。"""
    a = np.asarray(rgb, np.float32)[..., :3]
    out = np.zeros((rows, cols, 3), dtype=np.float32)
    m = inner * cell
    for j in range(rows):
        y0, y1 = round(offset[1] + j * cell + m), round(offset[1] + (j + 1) * cell - m)
        if y1 <= 0 or y0 >= a.shape[0]:
            continue
        for i in range(cols):
            x0, x1 = round(offset[0] + i * cell + m), round(offset[0] + (i + 1) * cell - m)
            part = a[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
            if part.size:
                out[j, i] = np.median(part.reshape(-1, 3), axis=0)
    return out


def to_palette(colours: Any, palette: Any, near: float = 0.05, extra: int = 8) -> tuple[RGBA, int]:
    """把颜色换成精灵调色板里的颜色：离调色板某色的 OKLab 距离小于 ``near`` 的换成那个颜色。

    其余的是新颜色，减到至多 ``extra`` 种（``extra`` 为 0 时它们也取调色板最近的颜色：不加新颜色）。
    返回颜色和新颜色的种数。
    """
    colours = np.asarray(colours, np.uint8).reshape(-1, 3)
    palette = np.asarray(palette, np.uint8).reshape(-1, 3)
    if not len(colours):
        return colours.copy(), 0
    lab = np.asarray(to_oklab(colours.astype(np.float32)), np.float64)
    pal = np.asarray(to_oklab(palette.astype(np.float32)), np.float64)
    dist = ((lab[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
    index, how = dist.argmin(axis=1), np.sqrt(dist.min(axis=1))
    out = colours.copy()
    close = how < near
    out[close] = palette[index[close]]
    new = 0
    if (~close).any():
        if extra < 1:
            out[~close] = palette[index[~close]]
        else:
            out[~close] = fewer_colours(colours[~close], extra)
            new = len(np.unique(out[~close], axis=0))
    return out, new
