"""调节奏：把选好的源帧排成一条播放时间线，写成 forge-frame-selection/v2 帧选择。

用 `RetimeOptions` 选播放哪些源帧（四选一）：
  selection   一份 v1/v2 帧选择（例如挑循环的结果）
  spans       逗号分隔：a:b（不含 b）、a:b:step（step 为负时倒放）、k（一帧）、k*n（第 k 帧定格 n 次）
  frame_range [A, B)，按 max_frames 均匀取样（默认全取）
  time_map    三点时间映射 S/P@MS/E：源位置 S 在 0 毫秒、P 在 MS 毫秒（打击点）、E 在结尾；位置是从 0 数
              的帧号，带 s 后缀时是秒。要配 duration，按 output_fps 取样。

时长（整数毫秒，总和精确）：默认按源帧率；或 duration 毫秒；或 ticks（60 Hz 的行，写 in/hit/end 事件）；
或 stride 和 speed 给走路定节奏（每个循环的时长 = 1000 x stride / speed）。impact_source、hold_source
把 impactMs、holdMs 放在源帧最接近的输出帧上。走路从不往返，出招的收招从不倒放。步态（最宽的着地）
和动作（伸得最远）会建议一个接触帧。结果的状态是 'selected-needs-visual-review'。

auto_oneshot（配 frame_range 和 duration）给生成器放成慢动作的单次动作重新定节奏：运动能量（相邻帧预乘
画面的平均变化）找出起动、动的几段和收住（姿势回到接近第一帧）；动作中间静止的定格只留头 2 帧和最后
一帧；再用 keys 的 NAME=SRC@F[+HOLDms] 把源帧 SRC 钉在总时长的 F 处（hit=31@0.4+60：打击落在 40%，
定住 60 毫秒，也就是顿帧；跳跃用 takeoff=34@0.22 land=73@0.72），关键帧之间均匀压缩，按 output_fps 的
网格取样（默认源帧率；12.5 或 25/2 是 80 毫秒一帧）。相邻相同的帧合成一个更长的帧。事件：in、hit（名叫
hit 的关键帧）、其他关键帧的 custom:<名字>、event_sources 的 NAME=SRC 经同样的时间扭曲映射（cancel=80），
以及 end。

注意 ``fps`` 是这些帧的源帧率（视频是 30 就给 30）。

上游：video2dsprite/scripts/retime.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import bisect
import itertools
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from galley.anim import loop as gait_loop
from galley.anim import pick
from galley.core import files
from galley.image import raster

type Json = dict[str, Any]
type Array = npt.NDArray[Any]

RETIME_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
GAIT_KINDS = ("gait", "walk", "run")
AMBIENT_KINDS = ("idle", "hover")
STRIKE_KINDS = ("attack", "cast")
OTHER_KINDS = ("hurt", "guard", "victory", "defeat", "fx", "other")
KINDS = GAIT_KINDS + AMBIENT_KINDS + STRIKE_KINDS + OTHER_KINDS
EVENT_NAMES = ("in", "tell", "hit", "active_end", "cancel", "chain", "impact", "hold", "end", "sfx",
               "step_l", "step_r")
TICK_HZ = 60
_MAP = re.compile(r"^\s*([0-9.]+s?)\s*/\s*([0-9.]+s?)\s*@\s*([0-9]+)\s*/\s*([0-9.]+s?)\s*$")
_EVENT = re.compile(r"^\s*([A-Za-z_]+|custom:\S+)\s*@\s*([0-9]+)(t?)\s*$")
_KEY = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_-]*)\s*=\s*([0-9]+)\s*@\s*([0-9]*\.?[0-9]+)"
                  r"\s*(?:\+\s*([0-9]+)\s*(?:ms)?)?\s*$")
_EVENT_SOURCE = re.compile(r"^\s*([A-Za-z_]+|custom:\S+)\s*=\s*([0-9]+)\s*$")
AUTO_FLOOR = 0.15           # auto-oneshot: a step (mean |change| 0-255) below this is still, whatever the clip ...
AUTO_ACTIVE = 0.20          # ... and below this share of the clip's 90th-percentile step
AUTO_SETTLE = 0.15          # the settle: the pose stays within 15% of its largest excursion from the first frame
AUTO_HOLD_KEEP = 2          # source frames kept of every static hold inside the action (a beat; the rest is cut)


# --------------------------------------------------------------------------- frame choice

def parse_spans(text: str, count: int) -> list[int]:
    """把 spans 字符串（a:b、a:b:step、k、k*n，逗号分隔）展开成精确的源帧号列表；越界或写法不对时抛 ValueError。"""
    indices: list[int] = []
    for raw in str(text).split(","):
        item = raw.strip()
        try:
            if not item:
                raise ValueError
            if "*" in item:
                frame, _, repeat = item.partition("*")
                times = int(repeat)
                if times < 1:
                    raise ValueError
                values = [int(frame)] * times
            elif ":" in item:
                parts = [int(part) for part in item.split(":")]
                if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] == 0):
                    raise ValueError
                values = list(range(*parts))
                if not values:
                    raise ValueError(f"span {item!r} is empty: the end is exclusive; use a:b:-1 to play backwards")
            else:
                values = [int(item)]
        except ValueError as error:
            raise ValueError(str(error) if str(error) else
                             f"--spans item {item!r} must be a:b, a:b:step, k or k*n") from None
        indices.extend(values)
    bad = [i for i in indices if not 0 <= i < count]
    if bad:
        raise ValueError(f"--spans frames {bad[:5]} are outside the {count} source frames")
    return indices


def sample_range(start: int, end: int, count: int | None) -> list[int]:
    """[start, end) 均匀取样成 ``count`` 帧，首尾都包含；``count`` 为 None 或不少于帧数时全取。"""
    frames = end - start
    if count is None or count >= frames:
        return list(range(start, end))
    if count < 1:
        raise ValueError("--max-frames must be at least 1")
    if count == 1:
        return [start]
    return [start + gait_loop.round_half_up(Fraction(k * (frames - 1), count - 1)) for k in range(count)]


def _map_position(token: str, fps: Fraction) -> Fraction:
    """A --map key in source frames; an 's' suffix means seconds at the source fps."""
    try:
        return Fraction(token[:-1]) * fps if token.endswith("s") else Fraction(token)
    except ValueError:
        raise ValueError(f"--map key {token!r} must be a number of frames, or seconds with an s suffix") from None


def three_key_map(text: str, duration: int, output_fps: Fraction, fps: Fraction,
                  count: int) -> tuple[list[int], int, Json]:
    """三点时间映射的源帧号列表和打击点所在的输出帧。

    输出第 k 帧从 frame_durations(duration, n) 的第 k 个边界开始；打击帧是开始时间最接近 MS 的那帧，
    显示源位置 P。关键点之间按输出帧线性插值，一半往上进到源帧。"""
    match = _MAP.match(str(text))
    if not match:
        raise ValueError("--map must be START/PEAK@MS/END, e.g. 16/40@350/138 or 0.65s/1.65s@350/5.75s")
    start, peak, end = (_map_position(match.group(i), fps) for i in (1, 2, 4))
    impact_ms = int(match.group(3))
    if not start <= peak <= end:
        raise ValueError("--map keys must not go backwards: START <= PEAK <= END")
    if end > count - 1:
        raise ValueError(f"--map END is source frame {float(end):.2f}, past the last frame {count - 1}")
    if not 0 <= impact_ms < duration:
        raise ValueError("--map impact ms must lie inside [0, --duration)")
    n = gait_loop.round_half_up(Fraction(duration) * output_fps / 1000)
    if n < 2:
        raise ValueError("--map needs at least 2 output frames: raise --duration or --output-fps")
    k = min(n - 1, gait_loop.round_half_up(Fraction(impact_ms * n, duration)))
    positions = []
    for i in range(n):
        if i <= k:
            position = start + (peak - start) * Fraction(i, k) if k else peak
        else:
            position = peak + (end - peak) * Fraction(i - k, n - 1 - k)
        positions.append(min(count - 1, max(0, gait_loop.round_half_up(position))))
    return positions, k, {"start": float(start), "peak": float(peak), "end": float(end), "impactMs": impact_ms,
                          "outputFrames": n, "impactFrame": k}


# --------------------------------------------------------------------------- timing

def scaled_edges(weights: Sequence[int], total: int) -> list[int]:
    """Cumulative edges for ``total`` split in proportion to ``weights`` (half-up rounding,
    exact sum; equal weights give raster.frame_durations)."""
    cumulative = np.concatenate([[0], np.cumsum(weights)]).astype(object)
    whole = int(cumulative[-1])
    return [(2 * int(c) * total + whole) // (2 * whole) for c in cumulative]


def durations_from_edges(edges: Sequence[int], unit: str) -> list[int]:
    durations = [b - a for a, b in itertools.pairwise(edges)]
    if any(d < 1 for d in durations):
        raise ValueError(f"{len(durations)} frames cannot each get at least one {unit} from that total")
    return durations


def tick_durations(ticks: Sequence[int], hz: int) -> tuple[list[int], list[int]]:
    """Integer ms per frame from per-frame ticks on the ``hz`` grid, and the tick edges."""
    edges = np.concatenate([[0], np.cumsum(ticks)]).astype(int).tolist()
    ms = [(2 * t * 1000 + hz) // (2 * hz) for t in edges]
    return [b - a for a, b in itertools.pairwise(ms)], edges


def parse_ticks(text: str, frames: int, weights: Sequence[int]) -> list[int]:
    """--ticks N (split over the frames in proportion to their current durations) or one
    tick count per frame."""
    try:
        values = [int(v) for v in str(text).split(",")]
    except ValueError:
        raise ValueError("--ticks must be a total tick count or one integer per frame") from None
    if len(values) == 1 and frames > 1:
        if values[0] < frames:
            raise ValueError(f"--ticks {values[0]} cannot give each of {frames} frames a tick")
        return durations_from_edges(scaled_edges(weights, values[0]), "tick")
    if len(values) != frames or any(v < 1 for v in values):
        raise ValueError(f"--ticks lists {len(values)} values for {frames} frames; each frame needs >= 1 tick")
    return values


def frame_starts(durations: Sequence[int]) -> list[int]:
    return [0, *itertools.accumulate(int(value) for value in durations)]


def nearest_position(indices: Sequence[int], source: int, flag: str) -> int:
    """Output position whose source frame is nearest ``source`` (earliest on ties)."""
    if not min(indices) <= source <= max(indices):
        raise ValueError(f"{flag} {source} lies outside the selected source frames {min(indices)}-{max(indices)}")
    return min(range(len(indices)), key=lambda position: (abs(indices[position] - source), position))


# --------------------------------------------------------------------------- policy rules

def check_policy(kind: str, policy: str, indices: Sequence[int], impact: int | None) -> list[str]:
    """检查两条循环规则（走路不往返、只往前播；出招收招不倒放），违反时抛 ValueError，否则返回用到的规则。"""
    backwards = [p for p in range(len(indices) - 1) if indices[p + 1] < indices[p]]
    if kind in GAIT_KINDS:
        if policy == "pingpong":
            raise ValueError("walks never ping-pong: a mirrored gait slides its feet backwards (moonwalk); "
                             "ship a full cycle (gait_loop select) with --policy cycle")
        if backwards:
            p = backwards[0]
            raise ValueError(f"a walk cycle plays forward: output frames {p}-{p + 1} go from source "
                             f"{indices[p]} back to {indices[p + 1]}")
        return ["walks never ping-pong", "walk frames play forward"]
    if kind in STRIKE_KINDS:
        if policy == "pingpong":
            raise ValueError("recoveries never reverse: pingpong would replay the strike backwards as its "
                             "recovery; export a one-shot that recovers forward and return to idle in the engine")
        late = [p for p in backwards if impact is None or p >= impact]
        if late:
            p = late[0]
            raise ValueError(f"recoveries never reverse: output frames {p}-{p + 1} play source {indices[p]} back to "
                             f"{indices[p + 1]}" + (" after the impact" if impact is not None else "")
                             + "; take later source frames for the recovery")
        return ["recoveries never reverse"]
    return []


# --------------------------------------------------------------------------- events and contact

def parse_event(text: str, tick_mode: bool) -> Json:
    """NAME@MS, or NAME@Nt (ticks) in tick mode."""
    match = _EVENT.match(str(text))
    if not match:
        raise ValueError(f"--event must be NAME@MS or NAME@Nt, got {text!r}")
    name, value, ticks = match.group(1), int(match.group(2)), bool(match.group(3))
    if name not in EVENT_NAMES and not name.startswith("custom:"):
        raise ValueError(f"event name {name!r} must be one of {', '.join(EVENT_NAMES)} or custom:<name>")
    if ticks:
        if not tick_mode:
            raise ValueError(f"--event {text}: tick times need --ticks")
        return {"name": name, "tick": value}
    return {"name": name, "atMs": value}


def place_event(event: Json, starts: Sequence[int], tick_edges: Sequence[int] | None, hz: int) -> Json:
    """Resolve an event to atMs (snapped to the tick grid in tick mode), its tick and its frame."""
    total = starts[-1]
    if tick_edges is not None:
        tick = event["tick"] if "tick" in event else gait_loop.round_half_up(Fraction(event["atMs"] * hz, 1000))
        if not 0 <= tick <= tick_edges[-1]:
            raise ValueError(f"event {event['name']} at tick {tick} is outside 0..{tick_edges[-1]}")
        at_ms = (2 * tick * 1000 + hz) // (2 * hz)
        return {"name": event["name"], "atMs": int(at_ms), "frame": _frame_at(tick_edges, tick), "tick": int(tick)}
    at_ms = event["atMs"]
    if not 0 <= at_ms <= total:
        raise ValueError(f"event {event['name']} at {at_ms} ms is outside 0..{total} ms")
    return {"name": event["name"], "atMs": int(at_ms), "frame": _frame_at(starts, at_ms)}


def _frame_at(edges: Sequence[int], value: int) -> int:
    """The frame showing at ``value`` on a timeline of frame ``edges`` (the last frame at the end)."""
    return min(len(edges) - 2, bisect.bisect_right(edges, value) - 1)


def suggest_contact(clip: gait_loop.Clip, kind: str, indices: Sequence[int], starts: Sequence[int]) -> Json | None:
    """建议的接触帧。步态：着地最宽（两腿张开的接触姿势）；动作：比第一帧伸得最远（出招或后仰的极点）。
    其余种类返回 None。"""
    if kind in AMBIENT_KINDS or kind == "fx":
        return None
    distinct = list(dict.fromkeys(indices))
    masks = {i: clip.rgba(i)[..., 3] > raster.BODY_ALPHA_THRESHOLD for i in distinct}
    body = float(np.nanmedian(clip.heights[distinct])) if np.isfinite(clip.heights[distinct]).any() else 0.0
    scores = {}
    if kind in GAIT_KINDS:
        band = max(2, gait_loop.round_half_up(gait_loop.BAND_FRACTION * body))
        for i, mask in masks.items():
            if mask.any():
                ground = raster.ground_row(mask)
                columns = np.nonzero(mask[max(0, ground - band):ground].any(axis=0))[0]
                scores[i] = float(columns[-1] - columns[0] + 1)
        method = "widest ground contact: column span of the alpha band above each frame's ground line"
    else:
        first = raster.subject_bbox(masks[distinct[0]])
        if first is None:
            return None
        for i, mask in masks.items():
            box = raster.subject_bbox(mask)
            if box is not None:
                scores[i] = float(max(first[0] - box[0], box[2] - first[2], first[1] - box[1]))
        method = "largest reach: how far the body box extends left, right or up beyond the first selected frame"
    if not scores or max(scores.values()) <= 0:
        return None
    first_position = {index: position for position, index in reversed(list(enumerate(indices)))}
    best = max(scores, key=lambda i: (scores[i], -first_position[i]))
    position = first_position[best]
    return {"outputFrame": position, "sourceIndex": int(best), "atMs": int(starts[position]),
            "score": scores[best], "method": method}


# --------------------------------------------------------------------------- automatic one-shot retiming

def tick_grid(rate: Fraction) -> tuple[int, int]:
    """输出帧率对应的（tick 频率, 每帧几个 tick）：一帧正好是整数个 60 Hz tick 时（12、15、20、30、60 fps）用
    60 Hz，否则用帧率自己的分数（24 fps：24 Hz x 1；12.5 fps：25 Hz x 2，正好 80 毫秒）。"""
    rate = Fraction(rate)
    if rate <= 0:
        raise ValueError("the output frame rate must be positive")
    per = Fraction(TICK_HZ) / rate
    if per.denominator == 1:
        return TICK_HZ, int(per)
    return int(rate.numerator), int(rate.denominator)


def parse_key(text: str) -> Json:
    """解析关键帧 ``NAME=SRC@FRACTION[+HOLDms]`` -> {name, source, at, holdMs}；比例必须在 0 和 1 之间（不含）。"""
    match = _KEY.match(str(text))
    if not match:
        raise ValueError(f"--key must be NAME=SOURCE@FRACTION[+HOLDms], such as hit=31@0.4+60; got {text!r}")
    at = float(match.group(3))
    if not 0.0 < at < 1.0:
        raise ValueError(f"--key {text}: the fraction must lie strictly between 0 and 1")
    return {"name": match.group(1), "source": int(match.group(2)), "at": at,
            "holdMs": int(match.group(4)) if match.group(4) else 0}


def parse_event_source(text: str) -> tuple[str, int]:
    match = _EVENT_SOURCE.match(str(text))
    if not match:
        raise ValueError(f"--event-source must be NAME=SOURCE (a source frame), such as cancel=80; got {text!r}")
    name = match.group(1)
    if name not in EVENT_NAMES and not name.startswith("custom:"):
        raise ValueError(f"event name {name!r} must be one of {', '.join(EVENT_NAMES)} or custom:<name>")
    return name, int(match.group(2))


def motion_profile(clip: gait_loop.Clip, start: int, end: int) -> Json:
    """[start, end) 的运动能量：``steps[i]`` 是进入第 start+i 帧时的平均绝对变化（0-255，在缩小的预乘 RGBA
    副本上、裁到这些帧的并集，steps[0] = 0），``pose[i]`` 是同样的量但和第 start 帧比。"""
    if clip.reduced is None:
        raise ValueError("motion_profile needs load_clip(..., keep_reduced=True)")
    f = clip.reduction
    boxes = clip.boxes[start:end]
    finite = np.isfinite(boxes).all(axis=1)
    if not finite.any():
        raise ValueError("every frame of the range is blank")
    x0, y0 = int(np.nanmin(boxes[finite, 0]) // f), int(np.nanmin(boxes[finite, 1]) // f)
    x1, y1 = int(-(-np.nanmax(boxes[finite, 2]) // f)), int(-(-np.nanmax(boxes[finite, 3]) // f))
    crops = [np.asarray(clip.reduced[i], np.float32)[y0:y1, x0:x1] for i in range(start, end)]
    steps = np.zeros(len(crops))
    pose = np.zeros(len(crops))
    for i in range(1, len(crops)):
        steps[i] = float(np.abs(crops[i] - crops[i - 1]).mean())
        pose[i] = float(np.abs(crops[i] - crops[0]).mean())
    return {"steps": steps, "pose": pose}


def detect_phases(steps: Array, pose: Array) -> Json:
    """从运动能量找起动、收住和静止的定格（都相对区间开头）。

    某帧"在动"：它和左右邻居的平均步长不低于 max(AUTO_FLOOR, AUTO_ACTIVE x 第 90 百分位步长)。起动是第一个在动的帧；
    收住是"最后一个在动的帧"和"姿势从此一直在最大偏离的 AUTO_SETTLE 以内（回到静止）的第一帧"里较晚的那个。
    定格是起动到收住之间连续不动的段（定住的出招或蓄力：生成器的缓慢漂移和重复帧都低于"在动"的门槛）。"""
    count = len(steps)
    padded = np.concatenate([[steps[min(1, count - 1)]], steps, [steps[-1]]])
    smooth = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
    smooth[0] = 0.0
    active = max(AUTO_FLOOR, AUTO_ACTIVE * float(np.percentile(smooth[1:], 90))) if count > 1 else AUTO_FLOOR
    moving = smooth >= active
    if not moving.any():
        return {"onset": 0, "settle": count - 1, "holds": [], "active": active, "moving": False}
    onset = int(np.flatnonzero(moving)[0])
    last = int(np.flatnonzero(moving)[-1])
    peak = float(pose.max())
    settle = count - 1
    if peak > 0:
        near = pose <= AUTO_SETTLE * peak
        after = np.flatnonzero(~near[onset:])
        if after.size and int(after[-1]) + onset + 1 < count:
            settle = int(after[-1]) + onset + 1
    settle = max(last, min(settle, count - 1))
    holds = []
    run = None
    for i in range(onset, settle + 1):
        if not moving[i]:
            run = [i, i] if run is None else [run[0], i]
        elif run is not None:
            holds.append(tuple(run))
            run = None
    if run is not None and run[1] < settle:
        holds.append(tuple(run))
    return {"onset": onset, "settle": settle, "holds": holds, "active": round(active, 4), "moving": True}


def auto_oneshot(steps: Array, pose: Array, start: int, *, duration_ms: int, rate: Fraction,
                 keys: Sequence[Json] = (), event_sources: Sequence[tuple[str, int]] = (),
                 skip: Iterable[int] = ()) -> Json:
    """自动调节奏的单次动作：播放的源帧、每帧 tick 数和事件。

    ``steps``/``pose`` 覆盖源帧 start、start+1……；``keys`` 里是绝对源帧号。输出从起动前一帧（静止姿势）开始，
    到收住那帧结束。``skip`` 里的源帧（绝对帧号，如拖影帧）不播，前后两帧直接接上；首尾两帧和 keys 不跳。"""
    phases = detect_phases(steps, pose)
    first = max(0, phases["onset"] - 1)
    last = phases["settle"]
    kept = []
    key_frames = {int(key["source"]) - start for key in keys}
    skipped = {int(i) - start for i in skip} - key_frames - {first, last}
    cut = 0
    hold_runs = []
    for a, b in phases["holds"]:
        if b - a + 1 > AUTO_HOLD_KEEP + 1:
            hold_runs.append((a, b))
    for i in range(first, last + 1):   # a hold keeps its first frames (a beat) and its last (the way out)
        if i in skipped:
            continue
        inside = next(((a, b) for a, b in hold_runs if a <= i <= b), None)
        if inside is not None and i - inside[0] >= AUTO_HOLD_KEEP and i != inside[1] and i not in key_frames:
            cut += 1
            continue
        kept.append(i)
    hz, per = tick_grid(rate)
    frame_ms = Fraction(1000, 1) / Fraction(rate)
    frames = max(2, round(Fraction(duration_ms) / frame_ms))
    # keys: (output frame, kept position, hold frames, name); the first and the last frame are implicit keys
    pins = [(0, 0, 0, "start")]
    for key in sorted(keys, key=lambda item: item["source"]):
        local = int(key["source"]) - start
        if not first <= local <= last:
            raise ValueError(f"--key {key['name']}={key['source']} lies outside the motion "
                             f"{start + first}-{start + last}; check the source frame")
        position = kept.index(local) if local in kept else min(range(len(kept)), key=lambda p: abs(kept[p] - local))
        frame = round(key["at"] * frames)
        frame = min(max(frame, pins[-1][0] + pins[-1][2] + 1), frames - 2)
        if position <= pins[-1][1]:
            raise ValueError(f"--key {key['name']} does not come after the previous key in the source")
        hold = round(Fraction(int(key.get("holdMs", 0))) / frame_ms)
        pins.append((frame, position, hold, key["name"]))
    pins.append((frames - 1, len(kept) - 1, 0, "end"))
    for a, b in itertools.pairwise(pins):
        if b[0] <= a[0] + a[2] - 1 or b[1] < a[1]:
            raise ValueError(f"the keys {a[3]} and {b[3]} leave no frames between them; lengthen --duration")
    positions = []
    for (frame_a, pos_a, hold_a, _), (frame_b, pos_b, _, _) in itertools.pairwise(pins):
        base = frame_a + max(0, hold_a - 1)   # the last output frame that shows the key itself
        for k in range(frame_a, frame_b):
            if k <= base:
                positions.append(pos_a)
            else:
                share = Fraction(k - base, frame_b - base)
                positions.append(min(pos_b, gait_loop.round_half_up(pos_a + (pos_b - pos_a) * share)))
    positions.append(len(kept) - 1)
    indices: list[int] = []
    ticks: list[int] = []
    for position in positions:   # equal neighbours merge into one longer frame
        source = start + kept[position]
        if indices and indices[-1] == source:
            ticks[-1] += per
        else:
            indices.append(source)
            ticks.append(per)
    edges = np.concatenate([[0], np.cumsum(ticks)]).astype(int).tolist()
    frame_of = {}   # output frame (before merging) -> tick
    tick = 0
    for k in range(len(positions)):
        frame_of[k] = tick
        tick += per
    events = [{"name": "in", "tick": 0}]
    for frame, _pos, _hold, name in pins[1:-1]:
        events.append({"name": "hit" if name == "hit" else (name if name in EVENT_NAMES else f"custom:{name}"),
                       "tick": frame_of[frame]})
    for name, source in event_sources:
        local = source - start
        later = [k for k, position in enumerate(positions) if kept[position] >= local]
        if later:
            events.append({"name": name, "tick": frame_of[later[0]]})
    events.append({"name": "end", "tick": edges[-1]})
    impact = next((frame_of[frame] for frame, _p, _h, name in pins if name == "hit"), None)
    info = {"onset": start + phases["onset"], "settle": start + phases["settle"], "first": start + first,
            "holds": [[start + a, start + b] for a, b in phases["holds"]], "cutFrames": cut,
            "skipped": sorted(start + i for i in skipped if first <= i <= last),
            "sourceFrames": last - first + 1, "activeStep": phases["active"],
            "outputFps": gait_loop.fps_text(Fraction(rate)), "tickHz": hz, "ticksPerFrame": per,
            "keys": [{"name": name, "frame": frame, "tick": frame_of[frame], "holdFrames": hold}
                     for frame, _p, hold, name in pins[1:-1]]}
    return {"indices": indices, "ticks": ticks, "edges": edges, "events": events, "hz": hz, "impactTick": impact,
            "info": info}


# --------------------------------------------------------------------------- options

@dataclass(frozen=True)
class RetimeOptions:
    """一次调节奏的全部选项（见模块说明）。

    选帧四选一：``selection``、``spans``、``frame_range``、``time_map``。时长最多选一种：``duration``、
    ``ticks``（总 tick 数，或每帧一个 tick 数的列表/逗号串）、``stride`` + ``speed``。
    ``auto_oneshot`` 时必须给 ``frame_range`` 和 ``duration``，打击点用 ``keys``。
    """

    kind: str | None = None                    # 动作种类（KINDS），默认取选择文件里的
    selection: Path | None = None
    spans: str | None = None
    frame_range: tuple[int, int] | None = None
    time_map: str | None = None                # START/PEAK@MS/END
    max_frames: int | None = None              # frame_range 均匀取样到几帧
    duration: int | None = None                # 总时长，毫秒
    output_fps: Any = None                     # time_map 和 auto_oneshot 的输出帧率，默认源帧率
    ticks: str | int | Sequence[int] | None = None
    tick_hz: int = TICK_HZ
    stride: float | None = None                # 走路：每个循环走多少世界单位
    speed: float | None = None                 # 走路：这个节奏下每秒走多少世界单位
    cycles: int | None = None                  # 选择里有几个步态循环，默认取选择文件里的，否则 1
    impact_source: int | None = None           # 打击点的源帧 -> impactMs
    hold_source: int | None = None             # 定住姿势的源帧 -> holdMs
    events: Sequence[str] = field(default_factory=tuple)         # NAME@MS，ticks 模式下也可 NAME@Nt
    policy: str | None = None                  # cycle / pingpong / oneshot，默认走路、待机 cycle，其余 oneshot
    auto_oneshot: bool = False
    keys: Sequence[str] = field(default_factory=tuple)           # auto_oneshot：NAME=SRC@F[+HOLDms]
    event_sources: Sequence[str] = field(default_factory=tuple)  # auto_oneshot：NAME=SRC
    skip: Sequence[int] = field(default_factory=tuple)           # auto_oneshot：不播的源帧（拖影帧）
    fill_jumps: bool = False                   # auto_oneshot：相邻两帧跳得太大时在中间补一帧（pick.fill_jumps）

    @property
    def ticks_text(self) -> str | None:
        """``ticks`` 统一成逗号串（空的当作没给）。"""
        if self.ticks is None or isinstance(self.ticks, str):
            return self.ticks or None
        if isinstance(self.ticks, int):
            return str(self.ticks)
        return ",".join(str(int(value)) for value in self.ticks) or None


def _check_choice(opts: RetimeOptions) -> None:
    given = [name for name, value in (("selection", opts.selection), ("spans", opts.spans),
                                      ("frame_range", opts.frame_range), ("time_map", opts.time_map))
             if value is not None]
    if len(given) != 1:
        raise ValueError("choose the played frames with exactly one of selection, spans, frame_range or time_map"
                         + (f" (got {', '.join(given)})" if given else ""))
    if opts.kind is not None and opts.kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if opts.policy is not None and opts.policy not in gait_loop.LOOP_POLICIES:
        raise ValueError(f"policy must be one of {', '.join(gait_loop.LOOP_POLICIES)}")


def _frame_range(opts: RetimeOptions, count: int) -> tuple[int, int]:
    if opts.frame_range is None:
        raise ValueError("a frame range is required")
    start, end = (int(value) for value in opts.frame_range)
    if not 0 <= start < end:
        raise ValueError(f"the frame range needs 0 <= start < endExclusive, got {start}:{end}")
    if end > count:
        raise ValueError(f"--range ends after the last of {count} frames")
    return start, end


# --------------------------------------------------------------------------- command

def _choose_frames(opts: RetimeOptions, frames_dir: Path, clip: gait_loop.Clip, fps: Fraction) -> Json:
    """The played source frames from exactly one of selection, spans, frame_range or time_map."""
    count = clip.count
    chosen: Json = {"selection": None, "weights": None, "impact": None, "map": None}
    if opts.selection is not None:
        selection = gait_loop.read_selection(opts.selection)
        gait_loop.verify_selection(selection, opts.selection, frames_dir, clip)
        chosen.update(selection=selection, indices=list(selection["indices"]), weights=list(selection["durations"]),
                      source=f"selection {Path(opts.selection).name}")
    elif opts.spans is not None:
        chosen.update(indices=parse_spans(opts.spans, count), source=f"spans {opts.spans}")
    elif opts.frame_range is not None:
        start, end = _frame_range(opts, count)
        indices = sample_range(start, end, opts.max_frames)
        chosen.update(indices=indices, source=f"range {start}:{end}"
                      + (f" sampled to {len(indices)}" if opts.max_frames else ""))
    else:
        if opts.duration is None:
            raise ValueError("--map needs --duration (ms)")
        if opts.impact_source is not None:
            raise ValueError("--map already places the impact at its PEAK; drop --impact-source")
        if opts.ticks_text or opts.stride is not None or opts.speed is not None:
            raise ValueError("--map times its frames with --duration; drop --ticks/--stride/--speed")
        output_fps = gait_loop.parse_fps(opts.output_fps) if opts.output_fps else fps
        indices, impact, info = three_key_map(str(opts.time_map), opts.duration, output_fps, fps, count)
        chosen.update(indices=indices, impact=impact, map=info, source=f"three-key map {opts.time_map} over "
                      f"{opts.duration} ms at {gait_loop.fps_text(output_fps)} fps")
    if opts.max_frames is not None and opts.frame_range is None:
        raise ValueError("--max-frames applies to --range")
    return chosen


def _timing(opts: RetimeOptions, kind: str, chosen: Json, fps: Fraction) -> Json:
    """Integer durations from one of ticks, stride/speed or duration; else the
    selection's durations or source timing. Uneven input durations keep their proportions."""
    n = len(chosen["indices"])
    base = chosen["weights"] or [1] * n
    ticks_text = opts.ticks_text
    flags = [flag for flag, value in (("--duration", opts.duration if chosen["map"] is None else None),
                                      ("--ticks", ticks_text),
                                      ("--stride/--speed", opts.stride is not None or opts.speed is not None))
             if value]
    if len(flags) > 1:
        raise ValueError(f"choose one timing: {', '.join(flags)}")
    result: Json = {"ticks": None, "tick_edges": None, "cadence": None}
    if ticks_text:
        result["ticks"] = parse_ticks(ticks_text, n, base)
        result["durations"], result["tick_edges"] = tick_durations(result["ticks"], opts.tick_hz)
    elif opts.stride is not None or opts.speed is not None:
        if kind not in GAIT_KINDS:
            raise ValueError("--stride/--speed set a walk cadence; use them with --kind walk, run or gait")
        if (opts.stride is None or opts.speed is None or not (math.isfinite(opts.stride) and math.isfinite(opts.speed))
                or opts.stride <= 0 or opts.speed <= 0):
            raise ValueError("cadence needs both --stride and --speed as positive numbers (world units, units/s)")
        selection = chosen["selection"]
        cycles = opts.cycles or (selection["raw"].get("cycles") if selection else None) or 1
        if type(cycles) is not int or cycles < 1:
            raise ValueError("the gait cycle count must be a whole number >= 1 (--cycles)")
        exact = Fraction(str(opts.stride)) * 1000 / Fraction(str(opts.speed))
        total = gait_loop.round_half_up(exact * cycles)
        result["durations"] = durations_from_edges(scaled_edges(base, total), "ms")
        cadence_ms = Fraction(total, cycles)
        result["cadence"] = {"cadenceMs": int(cadence_ms) if cadence_ms.denominator == 1 else float(cadence_ms),
                             "strideWorldUnits": opts.stride, "speedRef": opts.speed, "cycles": cycles,
                             "exactCadenceMs": float(exact)}
    elif opts.duration is not None:
        if opts.duration < n:
            raise ValueError(f"--duration {opts.duration} ms cannot give each of {n} frames 1 ms")
        result["durations"] = durations_from_edges(scaled_edges(base, opts.duration), "ms")
    else:
        result["durations"] = list(chosen["weights"]) if chosen["weights"] else gait_loop.source_durations(n, fps)
    result["starts"] = frame_starts(result["durations"])
    return result


def _build_events(opts: RetimeOptions, timeline: Json, impact: int | None, hold: int | None) -> list[Json]:
    """hit (impact) and hold events; tick mode adds in and end (unless an end@... event is given);
    plus every option event. Sorted by time."""
    edges, starts = timeline["tick_edges"], timeline["starts"]
    events: list[Json] = []
    if edges is not None:
        events.append({"name": "in", "tick": 0})
    for name, position in (("hit", impact), ("hold", hold)):
        if position is not None:
            events.append({"name": name, "tick": edges[position]} if edges is not None
                          else {"name": name, "atMs": starts[position]})
    custom = [parse_event(text, edges is not None) for text in opts.events]
    if edges is not None and not any(event["name"] == "end" for event in custom):
        events.append({"name": "end", "tick": edges[-1]})
    placed = [place_event(event, starts, edges, opts.tick_hz) for event in events + custom]
    return sorted(placed, key=lambda event: (event["atMs"], event["name"]))


def _retime_auto(frames_dir: Path, out: Path, fps: Fraction, opts: RetimeOptions) -> Json:
    """auto_oneshot: motion-energy retiming of a one-shot (see the module help)."""
    if opts.frame_range is None:
        raise ValueError("--auto-oneshot needs --range A:B (the source frames of the one-shot)")
    if opts.duration is None or opts.duration < 2:
        raise ValueError("--auto-oneshot needs --duration MS, the game length of the one-shot")
    if opts.ticks_text or opts.stride is not None or opts.speed is not None or opts.max_frames is not None:
        raise ValueError("--auto-oneshot times its frames itself: drop --ticks, --stride, --speed and --max-frames")
    if opts.impact_source is not None or opts.hold_source is not None:
        raise ValueError("--auto-oneshot pins source frames with --key (hit=SRC@0.4+60), not --impact-source")
    kind = opts.kind or "other"
    if kind in GAIT_KINDS or kind in AMBIENT_KINDS:
        raise ValueError(f"--auto-oneshot retimes one-shots; {kind} is a loop (use gait_loop select)")
    if opts.policy not in (None, "oneshot"):
        raise ValueError("--auto-oneshot writes a oneshot policy")
    clip = gait_loop.load_clip(Path(frames_dir), fps, 1, allow_blank=True, keep_reduced=True)
    start, end = _frame_range(opts, clip.count)
    if end - start < 3:
        raise ValueError("--auto-oneshot needs at least 3 source frames")
    rate = gait_loop.parse_fps(opts.output_fps) if opts.output_fps else fps
    profile = motion_profile(clip, start, end)
    keys = [parse_key(text) for text in opts.keys]
    names = [key["name"] for key in keys]
    if len(set(names)) != len(names):
        raise ValueError("every --key needs its own name")
    result = auto_oneshot(profile["steps"], profile["pose"], start, duration_ms=int(opts.duration), rate=rate,
                          keys=keys, event_sources=[parse_event_source(text) for text in opts.event_sources],
                          skip=opts.skip)
    indices, ticks, hz = result["indices"], result["ticks"], result["hz"]
    info = result["info"]
    if opts.fill_jumps:
        indices, ticks, added = pick.fill_jumps(pick.Outline(clip.paths), indices, ticks, skip=opts.skip,
                                                keep=[] if result["impactTick"] is None else [result["impactTick"]])
        info["filled"] = added
    durations, edges = tick_durations(ticks, hz)
    starts = frame_starts(durations)
    total = starts[-1]
    impact = None if result["impactTick"] is None else _frame_at(edges, result["impactTick"])
    rules = check_policy(kind, "oneshot", indices, impact)
    custom = [parse_event(text, True) for text in opts.events]
    events = sorted((place_event(event, starts, edges, hz) for event in result["events"] + custom),
                    key=lambda event: (event["atMs"], event["name"]))
    contact = suggest_contact(clip, kind, indices, starts)
    extra: Json = {"ticks": ticks, "tickHz": hz, "auto": info}
    if impact is not None:
        extra["impactMs"] = int(starts[impact])
    if contact:
        extra["suggestedContact"] = contact
    method = (f"retime --auto-oneshot: range {start}:{end}, motion {info['first']}-{info['settle']} "
              f"({info['sourceFrames']} source frames, {info['cutFrames']} static hold frames cut), keys "
              + (", ".join(f"{key['name']}@{key['frame']}" for key in info["keys"]) or "none")
              + f"; {len(indices)} frames, {total} ms on {hz} Hz ticks")
    review = ("Check the retimed one-shot at speed: the anticipation, the hit frame and its hold, the recovery and "
              "the last frame back at rest are suggestions from motion energy, not approval.")
    with files.staged_output(out) as stage:
        document = gait_loop.build_selection(clip, stage, indices, durations, policy="oneshot", method=method,
                                             review=review, kind=kind, events=events, extra=extra,
                                             window=(start, end))
        gait_loop.write_selection_files(stage, {"selection.json": document})
        rows = [{"frame": p, "sourceIndex": int(i), "startMs": int(starts[p]), "durationMs": int(durations[p]),
                 "ticks": int(ticks[p]), "startTick": int(edges[p])} for p, i in enumerate(indices)]
        checks: list[Json] = [
                  {"id": "durations-sum", "status": "pass", "value": total, "threshold": int(opts.duration)},
                  {"id": "integer-durations", "status": "pass", "value": min(durations), "threshold": 1},
                  {"id": "policy-rules", "status": "pass", "value": rules or ["none for this kind"]},
                  {"id": "visual-review", "status": "needs-visual-review", "value": None}]
        steps = [round(float(value), 3) for value in profile["steps"]]
        report = {"schema": "video2dsprite.retime_report.v1",
                  "tool": {"name": "retime", "version": RETIME_VERSION},
                  "frames": {"directory": gait_loop.directory_ref(clip.directory, stage), "count": clip.count,
                             "fps": gait_loop.fps_text(fps)},
                  "kind": kind, "policy": "oneshot", "source": f"auto-oneshot range {start}:{end}", "map": None,
                  "cadence": None, "timeline": rows, "events": events, "suggestedContact": contact, "rules": rules,
                  "auto": {**info, "durationMs": int(opts.duration), "motionSteps": steps,
                           "pose": [round(float(value), 3) for value in profile["pose"]]},
                  "qa": gait_loop.qa_envelope("needs-visual-review", method, checks,
                                              gait_loop.frame_refs(clip, stage, sorted(set(indices))),
                                              [gait_loop.file_ref(stage / "selection.json", stage)],
                                              tool={"name": "retime", "version": RETIME_VERSION})}
        gait_loop.write_selection_files(stage, {"retime-report.json": report})
    summary: Json = {"output": str(out), "selection": str(out / "selection.json"),
                     "metadata": str(out / "retime-report.json"), "frames": len(indices), "durationMs": total,
                     "policy": "oneshot",
                     "auto": {key: info[key] for key in ("onset", "settle", "first", "cutFrames", "sourceFrames",
                                                         "skipped", "filled") if key in info}}
    if impact is not None:
        summary["impactMs"] = int(starts[impact])
    return summary


def retime(frames_dir: Path, output_dir: Path, *, fps: Any, options: RetimeOptions) -> Json:
    """调节奏：按 ``options`` 选帧、定时长，把 selection.json 和 retime-report.json 写进新目录 ``output_dir``。

    ``fps`` 是 ``frames_dir`` 里这些帧的源帧率（数字或 ``N/D``）。返回摘要（output、selection、metadata、
    frames、durationMs、policy，有打击点时 impactMs，auto_oneshot 时还有 auto）。违反循环规则（走路往返、
    收招倒放）、参数不对、帧被改过、输出目录已存在时抛 ValueError（或 FileExistsError），什么都不写。
    """
    opts = options
    _check_choice(opts)
    out = Path(output_dir)
    rate = gait_loop.parse_fps(fps)
    if opts.auto_oneshot:
        return _retime_auto(Path(frames_dir), out, rate, opts)
    if opts.tick_hz < 1:
        raise ValueError("--tick-hz must be at least 1")
    if opts.cycles is not None and opts.cycles < 1:
        raise ValueError("--cycles must be at least 1")
    clip = gait_loop.load_clip(Path(frames_dir), rate, 1, allow_blank=True)
    chosen = _choose_frames(opts, Path(frames_dir), clip, rate)
    selection, indices = chosen["selection"], chosen["indices"]
    kind = opts.kind or (selection["raw"].get("kind") if selection else None)
    if kind not in KINDS:
        raise ValueError(f"--kind is required (one of {', '.join(KINDS)})")
    timeline = _timing(opts, kind, chosen, rate)
    durations, starts, ticks = timeline["durations"], timeline["starts"], timeline["ticks"]
    total = starts[-1]
    impact = (nearest_position(indices, opts.impact_source, "--impact-source") if opts.impact_source is not None
              else chosen["impact"])
    hold = nearest_position(indices, opts.hold_source, "--hold-source") if opts.hold_source is not None else None
    default_policy = "cycle" if kind in GAIT_KINDS or kind in AMBIENT_KINDS else "oneshot"
    policy = opts.policy or (selection["policy"] if selection and selection["policy"] else default_policy)
    rules = check_policy(kind, policy, indices, impact)
    events = _build_events(opts, timeline, impact, hold)
    contact = suggest_contact(clip, kind, indices, starts)

    extra: Json = {}
    if impact is not None:
        extra["impactMs"] = int(starts[impact])
    if hold is not None:
        extra["holdMs"] = int(starts[hold])
    if timeline["cadence"]:
        extra.update({key: timeline["cadence"][key] for key in ("cadenceMs", "strideWorldUnits", "speedRef", "cycles")})
    elif selection and selection["raw"].get("cycles"):
        extra["cycles"] = selection["raw"]["cycles"]
    if ticks is not None:
        extra.update({"ticks": ticks, "tickHz": opts.tick_hz})
    if contact:
        extra["suggestedContact"] = contact
    method = f"retime: {chosen['source']}; {len(indices)} frames, {total} ms" + (
        f" on {opts.tick_hz} Hz ticks" if ticks is not None else "")
    review = ("Check the retimed clip at speed: the impact and hold frames, the recovery and the contact frame are "
              "pixel suggestions, not approval.")
    with files.staged_output(out) as stage:
        document = gait_loop.build_selection(clip, stage, indices, durations, policy=policy, method=method,
                                             review=review, kind=kind, events=events, extra=extra)
        gait_loop.write_selection_files(stage, {"selection.json": document})
        rows = [{"frame": p, "sourceIndex": int(i), "startMs": int(starts[p]), "durationMs": int(durations[p]),
                 **({"ticks": int(ticks[p]), "startTick": int(timeline["tick_edges"][p])} if ticks is not None else {})}
                for p, i in enumerate(indices)]
        checks: list[Json] = [{"id": "durations-sum", "status": "pass", "value": total, "threshold": total},
                  {"id": "integer-durations", "status": "pass", "value": min(durations), "threshold": 1},
                  {"id": "policy-rules", "status": "pass", "value": rules or ["none for this kind"]},
                  {"id": "visual-review", "status": "needs-visual-review", "value": None}]
        if opts.impact_source is not None and impact is not None:
            checks.insert(2, {"id": "impact-nearest-source", "status": "pass",
                              "value": abs(indices[impact] - opts.impact_source)})
        report = {"schema": "video2dsprite.retime_report.v1",
                  "tool": {"name": "retime", "version": RETIME_VERSION},
                  "frames": {"directory": gait_loop.directory_ref(clip.directory, stage), "count": clip.count,
                             "fps": gait_loop.fps_text(rate)},
                  "kind": kind, "policy": policy, "source": chosen["source"], "map": chosen["map"],
                  "cadence": timeline["cadence"], "timeline": rows, "events": events, "suggestedContact": contact,
                  "rules": rules,
                  "qa": gait_loop.qa_envelope("needs-visual-review", method, checks,
                                              gait_loop.frame_refs(clip, stage, indices),
                                              [gait_loop.file_ref(stage / "selection.json", stage)],
                                              tool={"name": "retime", "version": RETIME_VERSION})}
        gait_loop.write_selection_files(stage, {"retime-report.json": report})
    summary: Json = {"output": str(out), "selection": str(out / "selection.json"),
                     "metadata": str(out / "retime-report.json"), "frames": len(indices), "durationMs": total,
                     "policy": policy}
    if impact is not None:
        summary["impactMs"] = int(starts[impact])
    return summary


def retime_oneshot(frames_dir: Path, output_dir: Path, *, fps: Any, frame_range: tuple[int, int], duration: int,
                   keys: Sequence[str] = (), kind: str = "other", output_fps: Any = None,
                   events: Sequence[str] = (), event_sources: Sequence[str] = (), skip: Sequence[int] = (),
                   fill_jumps: bool = False) -> Json:
    """单次动作的自动调节奏（上游的 --auto-oneshot）：把源帧 [start, end) 压到 ``duration`` 毫秒。

    打击点等关键帧用 ``keys`` 显式给（``"hit=31@0.4+60"``：源帧 31 落在总时长的 40%，定住 60 毫秒）；
    不给时只按运动能量自动找起动、收住并剪掉中间的定格。``fps`` 是源帧率，``output_fps`` 是输出网格
    （默认源帧率）。``skip`` 里的源帧不播；``fill_jumps`` 时相邻两帧跳得太大就在中间补一帧。
    等于 ``retime(..., options=RetimeOptions(auto_oneshot=True, ...))``。
    """
    return retime(frames_dir, output_dir, fps=fps, options=RetimeOptions(
        kind=kind, frame_range=frame_range, duration=duration, output_fps=output_fps, auto_oneshot=True,
        keys=tuple(keys), events=tuple(events), event_sources=tuple(event_sources), skip=tuple(skip),
        fill_jumps=fill_jumps))
