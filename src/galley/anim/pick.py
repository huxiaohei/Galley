"""单次动作剪辑时的取帧：找拖影帧、相邻两帧跳得太大时在中间补一帧、解析手写的帧号。

2026-12-13 按《三国守御录》关羽出手（Seedance + 关键帧）的反馈加的：
- 模型会自己画拖影：刀被拉成半透明的一片、和刀柄断开（和主体断开的一块），或者一道很大的刀光（轮廓比前后
  几帧大出一截）。手绘的攻击本来就是举刀直接接砍到位，所以这些帧整帧跳过，不去修。
- 起手太快时，按固定步长取帧会让"站姿 → 刀举过头顶"一步跨过去；在中间补一帧，时间从前一帧里分出来，总时长不变。

阈值按那段片子（第 61–63 帧和倒放里的 226–228 帧是拖影）和管亥的四个动作（没有拖影）量出来定的，见 CLAUDE.md。
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SOLID = 100            # 量轮廓变化时"有东西"的透明度
PRESENT = 16           # 量面积、找断开的块时"有东西"的透明度（半透明的拖影也算）
SMEAR_GROWTH = 1.12    # 面积比前后各 SMEAR_WINDOW 帧的中位数大出这么多：一道大刀光（实测 1.17、1.47，正常 < 1.05）
SMEAR_PIECE = 0.05     # 和主体断开的一块占主体的比例超过它：甩出去的刀片（实测 0.29，正常 0）
SMEAR_WINDOW = 4
PIECE_SCALE = 4        # 找断开的块时先缩小几倍（压掉一两个像素的碎点，也快）
JUMP_CHANGE = 0.78     # 相邻两帧轮廓变化（两帧不重合的部分 / 较大那帧的面积）超过它算跳得太大
JUMP_GAIN = 0.9        # 补的那帧要让前后两步都降到原来的这么多以下，否则补了也一样跳
MIN_TICKS = 2          # 补帧时每帧至少留几个 tick（60 Hz 下约 33 毫秒）

_ITEM = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+))?\s*$")


def parse_frames(text: str) -> list[int]:
    """"45,48,51" 或 "61-63,70" 写的帧号（finish/frames 的编号，从 0 起）展开成列表，保留顺序。
    写法不对时抛 ValueError。"""
    frames: list[int] = []
    for raw in str(text).replace("，", ",").split(","):
        if not raw.strip():
            continue
        match = _ITEM.match(raw)
        if match is None:
            raise ValueError(f"帧号写成 45,48,51 或 61-63 这样；看不懂 {raw.strip()!r}")
        a = int(match.group(1))
        b = int(match.group(2)) if match.group(2) is not None else a
        frames.extend(range(a, b + 1) if b >= a else range(a, b - 1, -1))
    return frames


def mirrored(frames: Iterable[int], count: int) -> set[int]:
    """"原片 + 倒放"的片子里，这些帧连同倒放里的同一帧（count - 1 - i）。"""
    chosen = {int(i) for i in frames}
    return chosen | {count - 1 - i for i in chosen if 0 <= i < count}


def _alpha(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))[..., 3]


def _labels(mask: np.ndarray) -> np.ndarray:
    """四连通的连通块编号（0 是空），只用 numpy：每块取块里最小的编号，反复向邻居传到不再变。"""
    h, w = mask.shape
    big = h * w + 1
    labels = np.where(mask, np.arange(1, h * w + 1).reshape(h, w), big)
    while True:
        padded = np.pad(labels, 1, constant_values=big)
        least = np.minimum.reduce([labels, padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        least = np.where(mask, least, big)
        if np.array_equal(least, labels):
            return np.where(mask, labels, 0)
        labels = least


def detached_share(alpha: np.ndarray) -> float:
    """和最大那块断开的第二大块占最大那块的比例（只有一块时是 0）。"""
    h, w = alpha.shape
    small = Image.fromarray(((alpha > PRESENT) * 255).astype(np.uint8)).resize(
        (max(1, w // PIECE_SCALE), max(1, h // PIECE_SCALE)))
    labels = _labels(np.asarray(small) > 127)
    sizes = np.sort(np.bincount(labels.ravel())[1:])[::-1]
    sizes = sizes[sizes > 0]
    return float(sizes[1] / sizes[0]) if len(sizes) > 1 else 0.0


def smear_frames(frames: Sequence[Path]) -> list[dict[str, Any]]:
    """本地量出来的拖影帧：``[{"frame", "why", "value"}]``，why 是 piece（和主体断开的一块）或 growth（轮廓变大）。"""
    alphas = [_alpha(p) for p in frames]
    areas = np.array([int((a > PRESENT).sum()) for a in alphas], dtype=float)
    found = []
    for i, alpha in enumerate(alphas):
        if areas[i] == 0:
            continue
        piece = detached_share(alpha)
        if piece > SMEAR_PIECE:
            found.append({"frame": i, "why": "piece", "value": round(piece, 3)})
            continue
        near = [areas[j] for j in range(max(0, i - SMEAR_WINDOW), min(len(alphas), i + SMEAR_WINDOW + 1))
                if j != i and areas[j] > 0]
        if near:
            growth = float(areas[i] / np.median(near))
            if growth > SMEAR_GROWTH:
                found.append({"frame": i, "why": "growth", "value": round(growth, 3)})
    return found


class Outline:
    """按需读帧、算两帧轮廓的变化（不重合的部分 / 较大那帧的面积），读过的帧留着。"""

    def __init__(self, frames: Sequence[Path]) -> None:
        self.frames = frames
        self._masks: dict[int, np.ndarray] = {}

    def mask(self, i: int) -> np.ndarray:
        if i not in self._masks:
            self._masks[i] = _alpha(self.frames[i]) > SOLID
        return self._masks[i]

    def change(self, a: int, b: int) -> float:
        x, y = self.mask(a), self.mask(b)
        size = max(int(x.sum()), int(y.sum()))
        return float((x ^ y).sum() / size) if size else 0.0


def fill_jumps(outline: Outline, indices: Sequence[int], ticks: Sequence[int], *, skip: Iterable[int] = (),
               keep: Iterable[int] = ()) -> tuple[list[int], list[int], list[int]]:
    """相邻两帧轮廓变化超过 JUMP_CHANGE 时，从两帧之间挑一帧补进去，总时长不变：时间从前一帧分一半；前一帧
    不能拆（``keep`` 里的输出帧，按开始的 tick，比如打击点那帧连同它的定住；或者太短）时从后一帧的开头分。

    挑让前后两步里较大的那步最小的那帧，要降到原来的 JUMP_GAIN 以下才补；``skip`` 里的帧不补。
    返回（帧号、每帧 tick、补进去的帧）。"""
    out, tk = list(indices), list(ticks)
    banned = set(skip)
    frozen = set(keep)
    added: list[int] = []
    changed = True
    while changed:
        changed = False
        starts = [sum(tk[:k]) for k in range(len(tk))]
        for k in range(len(out) - 1):
            a, b = out[k], out[k + 1]
            front = starts[k] not in frozen and tk[k] >= 2 * MIN_TICKS
            back = starts[k + 1] not in frozen and tk[k + 1] >= 2 * MIN_TICKS
            if abs(b - a) < 2 or not (front or back):
                continue
            jump = outline.change(a, b)
            if jump <= JUMP_CHANGE:
                continue
            step = 1 if b > a else -1
            between = [m for m in range(a + step, b, step) if m not in banned]
            if not between:
                continue
            best = min(between, key=lambda m: max(outline.change(a, m), outline.change(m, b)))
            if max(outline.change(a, best), outline.change(best, b)) > JUMP_GAIN * jump:
                continue
            out.insert(k + 1, best)
            if front:
                first = (tk[k] + 1) // 2
                tk[k:k + 1] = [first, tk[k] - first]
            else:
                first = tk[k + 1] // 2
                tk[k + 1:k + 2] = [first, tk[k + 1] - first]
            added.append(best)
            changed = True
            break
    return out, tk, added
