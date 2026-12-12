"""颜色锁定：把视频每一帧里的设计颜色锁回原画的颜色（OKLab），压住帧间的颜色漂移。

图生视频模型会让颜色一帧一帧地漂：皮靴这一帧发橄榄绿、下一帧发酱红，动着的手染上背景色的粉。锁定作用在
后期（或对位）之后的直通透明度 RGBA 帧上，只改色度（OKLab 的 a、b），不改亮度，所以 HD 的明暗保留、
不会出现色阶断层：

1. 按高度分的原画颜色：原画的实心内部从脚到头切成五个互相重叠的高度带，每个带单独做 OKLab k-means，
   这样靴子的像素只能匹配到靴子高度的颜色，手只能匹配到手那个高度的颜色。
2. 匹配：每个可见像素取自己所在带和相邻带里最近的原画颜色；距离在 0.6 x MATCH 以内完全锁定，超过
   MATCH 不锁。它的偏移是它的色度减去那个颜色的色度。
3. 局部锁定：每个像素的偏移在身高 3% 的范围内、对匹配到同一原画颜色的像素求平均（归一化的盒式滤波），
   再把这个局部漂移减掉：整只变成酱红的靴子回来了，另一只靴子、旁边的裤腿和细纹理不动。
4. 吸附：仍在 SNAP 以内的像素向原画颜色的色度拉一部分（软的，最多 SNAP_STRENGTH）；更远的不动。锁定
   增加的色度不超过 max(0.02, 像素自身色度的一半)，灰色不会被染成棕色。
5. 时间平滑：源颜色和不透明度比上一帧几乎没变的像素，保留上一帧输出色度的一半（静止部分不闪；动着的
   部分从不混合，所以没有拖影）。循环动作从最后一帧预热。

``measure`` 给出锁定前后的数字：每对相邻帧的色相跳变数（亮度相近、色度跳了 0.03 以上的像素），以及
每个颜色区域的平均色度在整段里的离散程度。``measure_folders`` 是对帧目录的同一个量法（上游命令行的
``measure``）。``foreign_drift`` 是质检的颜色关卡。后期（``finish.run.finish_clip`` 的 ``colour_lock``）
调 ``master_colours`` 和 ``lock_frames``。

上游：video2dsprite/scripts/colour_lock.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from galley.image import raster
from galley.image.pixel import palette as fp

type U8 = NDArray[np.uint8]
type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]
type Mask = NDArray[np.bool_]

TOOL_NAME = "colour_lock"
TOOL_VERSION = raster.UPSTREAM_VERSION
BANDS = 5                   # height bands of the master palette (feet to head), overlapping
BAND_COLOURS = 12           # colours learned per band
BAND_OVERLAP = 0.5          # each band also learns from half a band above and below
MASTER_SAMPLES = 20000      # interior master pixels sampled per band (seeded)
L_WEIGHT = 1.0              # lock: lightness weight of the colour distance (the lock never changes
                            # lightness, so it is as reliable a cue for the design part as the chroma)
CHROMA_GAIN = 0.02          # the lock may add at most max(0.02, half the pixel's chroma) of chroma: a grey
                            # never turns brown, a drifted brown still comes back
MEASURE_L_WEIGHT = 0.5      # measure(): lightness weight of the region distance (fixed definition)
MATCH = 0.12                # a pixel this close to a master colour is locked to it (fully up to 0.6 x MATCH)
SMOOTH = 0.03               # offset smoothing radius as a share of the body height
SNAP = 0.06                 # per-pixel pull radius (OKLab)
SNAP_STRENGTH = 0.35        # chroma share pulled toward the master colour at distance 0
STILL_DE = 0.04             # temporal: source colour change below this (and alpha within 5%) is still
STILL_ALPHA = 13
TEMPORAL_KEEP = 0.5         # still pixels keep this share of the previous output's chroma
FLIP_AB = 0.03              # measure(): a chroma jump this large between frames is a hue flip ...
FLIP_L = 0.05               # ... when the lightness moved less than this (the same surface)
MEASURE_MATCH = 0.10        # measure(): region membership radius (fixed, independent of the lock's MATCH)
METHOD = ("colour_lock v2: master colours = OKLab k-means, 12 per height band (5 overlapping bands from the feet to "
          "the top of the master's solid interior); a frame pixel matches the nearest colour of its band and the "
          "neighbouring bands (OKLab distance), locked fully within 0.072 and not beyond 0.12; its chroma offset is "
          "averaged over the pixels matched to the same colour within 3% of the body height and removed; pixels within "
          "0.06 of their colour are pulled up to 35% of the way in chroma; chroma grows by at most max(0.02, half the "
          "pixel's chroma); lightness never changes; still pixels (source dE < 0.04, alpha within 5%) keep 50% of the "
          "previous output's chroma; cycles warm up from the last frame")


class ColourLockError(ValueError):
    """输入不能用（原画不透明、帧尺寸不一致等）。"""


# --------------------------------------------------------------------------- body bands

def _rgba(image: Any) -> U8:
    if isinstance(image, (str, Path)):
        return np.asarray(raster.load_rgba(Path(image))[0], np.uint8)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ColourLockError(f"expected an RGB(A) image, got shape {array.shape}")
    if array.shape[2] == 3:
        array = np.dstack([array, np.full(array.shape[:2], 255, np.uint8)])
    return array.astype(np.uint8)


def body_rows(alpha: NDArray[Any]) -> tuple[float, float] | None:
    """实心身体（透明度 >= 128，一行至少 2 像素）的（头顶行, 脚底行），空图返回 None。"""
    solid = np.asarray(alpha) >= 128
    counts = solid.sum(axis=1)
    rows = np.flatnonzero(counts >= 2)
    if rows.size == 0:
        rows = np.flatnonzero(counts > 0)
        if rows.size == 0:
            return None
    return float(rows[0]), float(rows[-1] + 1)


def height_map(shape: tuple[int, int], rows: tuple[float, float]) -> F64:
    """每个像素的相对高度：脚底线是 0，头顶是 1（截到 -0.2..1.2）。"""
    top, feet = rows
    span = max(1.0, feet - top)
    y = np.arange(shape[0], dtype=np.float64) + 0.5
    return np.broadcast_to(np.clip((feet - y) / span, -0.2, 1.2)[:, None], shape)


def _band_of(height: F64) -> I64:
    return np.clip(np.floor(height * BANDS), 0, BANDS - 1).astype(np.int64)


@dataclass(frozen=True)
class MasterColours:
    """原画的设计颜色：OKLab 中心，以及每个颜色是在哪个高度带学到的。"""

    lab: F64         # (K, 3)
    band: I64        # (K,)

    def __len__(self) -> int:
        return len(self.lab)


def master_colours(master: Any, *, per_band: int = BAND_COLOURS, seed: int = 0) -> MasterColours:
    """按高度带从原画的实心内部（透明度 >= 250，再往里缩 1 像素，和背景混色的边不算）学颜色。

    ``master`` 是 RGBA 数组或图片路径。完全不透明的原画（没抠图）、空图、实心像素太少时抛 ColourLockError。"""
    pixels = _rgba(master)
    alpha = pixels[..., 3]
    if (alpha == 255).all():
        raise ColourLockError("the colour-lock master has no transparency; pass the keyed master (RGBA)")
    rows = body_rows(alpha)
    if rows is None:
        raise ColourLockError("the colour-lock master is empty")
    solid = alpha >= 250
    interior = solid.copy()
    interior[1:] &= solid[:-1]
    interior[:-1] &= solid[1:]
    interior[:, 1:] &= solid[:, :-1]
    interior[:, :-1] &= solid[:, 1:]
    if interior.sum() < 64:
        interior = alpha >= 128
    heights = height_map(alpha.shape, rows)
    rng = np.random.default_rng(seed)
    labs, bands = [], []
    for band in range(BANDS):
        low, high = (band - BAND_OVERLAP) / BANDS, (band + 1 + BAND_OVERLAP) / BANDS
        if band == 0:
            low = -1.0
        if band == BANDS - 1:
            high = 2.0
        chosen = interior & (heights >= low) & (heights < high)
        samples = pixels[..., :3][chosen]
        if len(samples) < 8:
            continue
        if len(samples) > MASTER_SAMPLES:
            samples = samples[np.sort(rng.choice(len(samples), MASTER_SAMPLES, replace=False))]
        palette = fp.build_palette(np.ascontiguousarray(samples).reshape(1, -1, 3), int(per_band), seed=seed)
        labs.append(palette.lab.astype(np.float64))
        bands.append(np.full(len(palette), band, np.int64))
    if not labs:
        raise ColourLockError("the colour-lock master has too few solid pixels")
    return MasterColours(np.concatenate(labs), np.concatenate(bands))


def _as_master(value: Any) -> MasterColours:
    if isinstance(value, MasterColours):
        return value
    lab = np.asarray(value, np.float64).reshape(-1, 3)   # plain centres: every colour in every band
    return MasterColours(np.repeat(lab, BANDS, axis=0), np.tile(np.arange(BANDS), len(lab)))


def _assign(lab: F64, band: I64, master: MasterColours, l_weight: float = L_WEIGHT) -> tuple[I64, F64]:
    """Nearest master colour among the pixel's band and the neighbouring bands (lightness weighted)."""
    weights = np.array([l_weight, 1.0, 1.0])
    best = np.zeros(len(lab), np.int64)
    best_d = np.full(len(lab), np.inf)
    for start in range(0, len(master), 16):
        block = master.lab[start:start + 16]
        allowed = np.abs(master.band[start:start + 16][None, :] - band[:, None]) <= 1
        distance = (((lab[:, None, :] - block[None]) ** 2) * weights).sum(-1)
        distance = np.where(allowed, distance, np.inf)
        index = distance.argmin(1)
        value = distance[np.arange(len(lab)), index]
        better = value < best_d
        best = np.where(better, index + start, best)
        best_d = np.where(better, value, best_d)
    return best, np.sqrt(best_d)


def _box(values: F64, radius: int) -> F64:
    """Separable box sum over (2r+1)^2 windows with zero padding (numpy only)."""
    if radius <= 0:
        return values
    out = values
    for axis in (0, 1):
        padded = np.pad(out, [(radius + 1, radius) if a == axis else (0, 0) for a in range(out.ndim)])
        summed = np.cumsum(padded, axis=axis)
        size = out.shape[axis]
        upper = np.take(summed, np.arange(2 * radius + 1, 2 * radius + 1 + size), axis=axis)
        lower = np.take(summed, np.arange(0, size), axis=axis)
        out = upper - lower
    return out


# --------------------------------------------------------------------------- the lock

REGION_PRIOR = 2.0          # px of zero offset mixed into every local average (few matched px: little change)


def _region_offsets(shape: tuple[int, int], visible: Mask, index: I64, membership: F64,
                    offset: F64, radius: int) -> F64:
    """The local mean chroma offset of every visible pixel among the pixels matched to the same master
    colour within ``radius`` px (normalized box filter per colour, so a boot's drift is averaged over that
    boot only, never with the neighbouring bracer or leggings)."""
    height, width = shape
    ys, xs = np.nonzero(visible)
    smooth = np.zeros((len(ys), 2))
    for colour in np.unique(index[membership > 0]):
        own = np.flatnonzero(index == colour)
        members = own[membership[own] > 0]
        y0, y1 = max(0, int(ys[members].min()) - radius), min(height, int(ys[members].max()) + radius + 1)
        x0, x1 = max(0, int(xs[members].min()) - radius), min(width, int(xs[members].max()) + radius + 1)
        weight = np.zeros((y1 - y0, x1 - x0))
        field = np.zeros((y1 - y0, x1 - x0, 2))
        weight[ys[members] - y0, xs[members] - x0] = membership[members]
        field[ys[members] - y0, xs[members] - x0] = offset[members] * membership[members, None]
        total, summed = _box(weight, radius), _box(field, radius)
        inside = own[(ys[own] >= y0) & (ys[own] < y1) & (xs[own] >= x0) & (xs[own] < x1)]
        at_y, at_x = ys[inside] - y0, xs[inside] - x0
        smooth[inside] = summed[at_y, at_x] / (total[at_y, at_x] + REGION_PRIOR)[:, None]
    return smooth


def _lock_one(frame: U8, master: MasterColours, strength: float) -> tuple[F64, dict[str, Any]]:
    """Local lock and snap of one frame; returns OKLab (H, W, 3) and the frame's numbers."""
    lab = fp.to_oklab(frame[..., :3]).astype(np.float64)
    alpha = frame[..., 3]
    visible = alpha > 0
    stats = {"matched": 0, "meanShift": 0.0, "maxShift": 0.0}
    rows = body_rows(alpha)
    if rows is None or strength <= 0:
        return lab, stats
    heights = height_map(alpha.shape, rows)
    points = lab[visible]
    index, distance = _assign(points, _band_of(heights[visible]), master)
    own = np.clip((MATCH - distance) / (0.4 * MATCH), 0.0, 1.0)     # how much this pixel is locked
    membership = own * (alpha[visible] >= 128)                       # solid pixels measure the drift
    offset = points[:, 1:] - master.lab[index, 1:]
    smooth = _region_offsets(alpha.shape, visible, index, membership, offset,
                             max(1, round(SMOOTH * (rows[1] - rows[0]))))
    shifted = points.copy()
    shifted[:, 1:] -= strength * own[:, None] * smooth
    weights = np.array([L_WEIGHT, 1.0, 1.0])
    after = np.sqrt((((shifted - master.lab[index]) ** 2) * weights).sum(-1))
    pull = strength * SNAP_STRENGTH * np.clip(1.0 - after / SNAP, 0.0, 1.0)
    shifted[:, 1:] += pull[:, None] * (master.lab[index, 1:] - shifted[:, 1:])
    chroma = np.sqrt((points[:, 1:] ** 2).sum(-1))
    gain = np.sqrt((shifted[:, 1:] ** 2).sum(-1)) - chroma
    allowed = np.maximum(CHROMA_GAIN, 0.5 * chroma)
    scale = np.where(gain > allowed, allowed / np.maximum(gain, 1e-12), 1.0)
    shifted[:, 1:] = points[:, 1:] + scale[:, None] * (shifted[:, 1:] - points[:, 1:])
    moved = np.sqrt(((shifted[:, 1:] - points[:, 1:]) ** 2).sum(-1))
    lab[visible] = shifted
    stats = {"matched": int((membership > 0).sum()), "meanShift": float(moved.mean()) if moved.size else 0.0,
             "maxShift": float(moved.max()) if moved.size else 0.0}
    return lab, stats


def lock_frames(frames: Sequence[U8], master: Any, *, strength: float = 1.0, loop: bool = False,
                temporal: bool = True) -> tuple[list[U8], dict[str, Any]]:
    """把直通透明度的 RGBA 帧（同一画布）锁到原画颜色上；透明度和亮度从不改变。

    ``master`` 是 ``master_colours`` 的结果（或一组 OKLab 中心）。``strength`` 0..1。``loop`` 表示循环动作，
    第 0 帧的时间平滑从最后一帧预热。返回锁定后的帧和统计（``frames``、``meanShift``、``maxShift``、
    ``temporalHeldPx`` 等）。"""
    master = _as_master(master)
    if not frames:
        return [], {"frames": 0}
    if not 0.0 <= float(strength) <= 1.0:
        raise ColourLockError("colour-lock strength must be 0..1")
    shape = frames[0].shape
    if any(np.asarray(frame).shape != shape for frame in frames):
        raise ColourLockError("colour-lock frames must share one canvas")
    locked, per_frame = [], []
    for frame in frames:
        lab, stats = _lock_one(np.asarray(frame, np.uint8), master, float(strength))
        locked.append(lab)
        per_frame.append(stats)
    held = 0
    if temporal and len(frames) > 1 and strength > 0:
        sources = [fp.to_oklab(np.asarray(frame)[..., :3]).astype(np.float64) for frame in frames]
        alphas = [np.asarray(frame)[..., 3].astype(np.int16) for frame in frames]
        previous = (len(frames) - 1, locked[-1].copy()) if loop else None
        for index in range(len(frames)):
            if previous is not None:
                before, output = previous
                still = ((((sources[index] - sources[before]) ** 2).sum(-1) < STILL_DE ** 2)
                         & (np.abs(alphas[index] - alphas[before]) < STILL_ALPHA)
                         & (alphas[index] > 0) & (alphas[before] > 0))
                if still.any():
                    keep = TEMPORAL_KEEP * float(strength)
                    current = locked[index]
                    current[..., 1:][still] += keep * (output[..., 1:][still] - current[..., 1:][still])
                    held += int(still.sum())
            previous = (index, locked[index])
    out = []
    for frame, lab in zip(frames, locked, strict=True):
        result = np.array(frame, np.uint8, copy=True)
        visible = result[..., 3] > 0
        result[..., :3][visible] = fp.from_oklab(lab[visible])
        out.append(result)
    stats = {"frames": len(frames), "masterColours": len(master), "strength": float(strength),
             "meanShift": round(float(np.mean([item["meanShift"] for item in per_frame])), 5),
             "maxShift": round(float(max(item["maxShift"] for item in per_frame)), 5),
             "temporalHeldPx": held, "temporal": bool(temporal)}
    return out, stats


# --------------------------------------------------------------------------- measurement

def measure(frames: Sequence[U8], master: Any, *, loop: bool = False,
            min_share: float = 0.005) -> dict[str, Any]:
    """RGBA 帧对原画颜色的颜色闪烁。

    ``hueFlipsPerPair``：相邻两帧里都实心（透明度 >= 128）、OKLab 亮度变化小于 FLIP_L 而色度（a, b）变化
    大于 FLIP_AB 的像素数，按帧对平均。``regionSpread*``：每个原画颜色区域（在 MEASURE_MATCH 以内匹配到它的
    像素），在至少一半的帧里占实心像素 ``min_share`` 以上的，算它每帧平均色度到整段平均值的均方根距离；
    给出平均、最大和最差的几个区域。``foreignShare``：离所在带的每个原画颜色都超过 2 x MEASURE_MATCH 的
    实心像素的平均占比（渗色、染色、设计里没有的颜色）。"""
    master = _as_master(master)
    labs, solids, regions = [], [], []
    for item in frames:
        frame = np.asarray(item)
        lab = fp.to_oklab(frame[..., :3]).astype(np.float64)
        solid = frame[..., 3] >= 128
        index = np.full(solid.shape, -1, np.int64)
        distance = np.full(solid.shape, np.inf)
        rows = body_rows(frame[..., 3])
        if rows is not None and solid.any():
            heights = height_map(solid.shape, rows)
            index[solid], distance[solid] = _assign(lab[solid], _band_of(heights[solid]), master,
                                                    MEASURE_L_WEIGHT)
        labs.append(lab)
        solids.append(solid)
        regions.append((index, distance))
    pairs = [(i - 1, i) for i in range(1, len(frames))]
    if loop and len(frames) > 2:
        pairs.append((len(frames) - 1, 0))
    flips = []
    for first, second in pairs:
        both = solids[first] & solids[second]
        d_l = np.abs(labs[second][..., 0] - labs[first][..., 0])
        d_ab = np.sqrt(((labs[second][..., 1:] - labs[first][..., 1:]) ** 2).sum(-1))
        flips.append(int((both & (d_l < FLIP_L) & (d_ab > FLIP_AB)).sum()))
    k = len(master)
    means = np.full((len(frames), k, 2), np.nan)
    shares = np.zeros((len(frames), k))
    foreign = []
    for f, ((index, distance), lab, solid) in enumerate(zip(regions, labs, solids, strict=True)):
        total = max(1, int(solid.sum()))
        member = solid & (distance < MEASURE_MATCH)
        foreign.append(float((solid & (distance >= 2 * MEASURE_MATCH)).sum()) / total)
        counts = np.bincount(index[member], minlength=k)
        shares[f] = counts / total
        for channel in (1, 2):
            sums = np.bincount(index[member], weights=lab[..., channel][member], minlength=k)
            means[f, :, channel - 1] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    stable = (shares >= min_share).mean(0) >= 0.5
    spreads = {}
    for region in np.flatnonzero(stable):
        values = means[:, region][~np.isnan(means[:, region]).any(1)]
        if len(values) >= 2:
            spreads[int(region)] = float(np.sqrt(((values - values.mean(0)) ** 2).sum(1).mean()))
    worst = sorted(spreads.items(), key=lambda item: -item[1])[:5]
    return {"frames": len(frames), "pairs": len(pairs),
            "hueFlipsPerPair": round(float(np.mean(flips)) if flips else 0.0, 2),
            "regions": len(spreads),
            "regionSpreadMean": round(float(np.mean(list(spreads.values()))) if spreads else 0.0, 5),
            "regionSpreadMax": round(float(max(spreads.values())) if spreads else 0.0, 5),
            "worstRegions": [{"region": region, "band": int(master.band[region]),
                              "masterLab": [round(float(v), 4) for v in master.lab[region]],
                              "spread": round(spread, 5)} for region, spread in worst],
            "foreignShare": round(float(np.mean(foreign)) if foreign else 0.0, 5)}


FOREIGN_AB = 0.06           # foreign_drift(): a solid pixel 0.06 or more (OKLab a, b) from every master colour of its
FOREIGN_CHROMA = 0.05       # band and the neighbouring bands, with chroma above 0.05, shows a hue the design lacks
FOREIGN_ALPHA = 160         # foreign_drift(): solid pixels (alpha >= 160) only; soft edges mix with the backdrop
DRIFT_MIN_SHARE = 0.02      # foreign_drift(): regions under 2% of the solid pixels do not count for the drift


def foreign_drift(frame: U8, master: Any) -> dict[str, float]:
    """一帧 RGBA 对原画颜色的渗色和漂移（质检的颜色关卡）。

    ``foreign``：色相在那个高度上没有任何原画颜色有的实心像素占比：色度大于 FOREIGN_CHROMA，且在（a, b）上
    离所在带和相邻带的每个原画颜色都至少 FOREIGN_AB（靴子上渗的紫或绿、发粉的手、发青的刀刃）；不看亮度，
    所以明暗不算。``drift``：占实心像素 DRIFT_MIN_SHARE 以上的原画颜色区域里，最大的平均色度偏移（一整块
    部件偏了色，这是 ``lock_frames`` 能纠正的）。"""
    master = _as_master(master)
    frame = np.asarray(frame)
    solid = frame[..., 3] >= FOREIGN_ALPHA
    rows = body_rows(frame[..., 3])
    if rows is None or not solid.any():
        return {"foreign": 0.0, "drift": 0.0}
    lab = fp.to_oklab(frame[..., :3][solid]).astype(np.float64)
    bands = _band_of(height_map(solid.shape, rows)[solid])
    total = len(lab)
    nearest_ab = np.full(total, np.inf)
    for start in range(0, len(master), 16):
        block = master.lab[start:start + 16, 1:]
        allowed = np.abs(master.band[start:start + 16][None, :] - bands[:, None]) <= 1
        distance = np.sqrt(((lab[:, None, 1:] - block[None]) ** 2).sum(-1))
        nearest_ab = np.minimum(nearest_ab, np.where(allowed, distance, np.inf).min(1))
    chroma = np.sqrt((lab[:, 1:] ** 2).sum(-1))
    foreign = float(((chroma > FOREIGN_CHROMA) & (nearest_ab >= FOREIGN_AB)).sum()) / total
    index, distance = _assign(lab, bands, master, MEASURE_L_WEIGHT)
    member = distance < MEASURE_MATCH
    counts = np.bincount(index[member], minlength=len(master))
    drift = 0.0
    big = counts >= max(3, DRIFT_MIN_SHARE * total)
    if big.any():
        sums_a = np.bincount(index[member], weights=lab[member, 1] - master.lab[index[member], 1],
                             minlength=len(master))
        sums_b = np.bincount(index[member], weights=lab[member, 2] - master.lab[index[member], 2],
                             minlength=len(master))
        drift = float(np.sqrt((sums_a[big] / counts[big]) ** 2 + (sums_b[big] / counts[big]) ** 2).max())
    return {"foreign": round(foreign, 5), "drift": round(drift, 5)}




# --------------------------------------------------------------------------- frame folders

def load_frames(folder: Path) -> list[U8]:
    """一个帧目录（后期或对位的输出目录取它的 frames/）里的 PNG，按文件名排序，读成 RGBA 数组。"""
    folder = Path(folder)
    if (folder / "frames").is_dir():
        folder = folder / "frames"
    files = sorted(path for path in folder.glob("*.png") if path.is_file())
    if not files:
        raise ColourLockError(f"no PNG frames in {folder}")
    return [np.asarray(raster.load_rgba(path)[0], np.uint8) for path in files]


def measure_folders(frames: Sequence[Path], master: Path, *, loop: bool = False) -> dict[str, Any]:
    """几个帧目录各自对原画颜色的颜色闪烁（上游命令行的 ``measure``）。

    ``master`` 是抠好的原画（RGBA PNG）。返回 ``{"tool", "master", "masterColours", "sets"}``，``sets`` 里每个
    目录一项：目录名加上 ``measure`` 的结果。``loop`` 时把最后一帧到第一帧也算一对。"""
    colours = master_colours(Path(master))
    result: dict[str, Any] = {"tool": {"name": TOOL_NAME, "version": TOOL_VERSION}, "master": Path(master).name,
                              "masterColours": len(colours), "sets": []}
    for folder in frames:
        result["sets"].append({"frames": Path(folder).name, **measure(load_frames(Path(folder)), colours,
                                                                      loop=loop)})
    return result
