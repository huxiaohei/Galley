"""抠图基准：在真实视频上复现 report v2 的表 4-A（缺陷）和 4-B（稳定性、保真度、速度）。

只在本机手动跑：读环境变量 FORGE_BENCH_CLIP（视频，或解码好的 frame_0001.png ... 目录），自动内部去溢色
规则要的参考图从 FORGE_BENCH_REFERENCE 读（可不给）。帧号从 0 数；默认窗口 57:88 就是报告里的 57-87。

    FORGE_BENCH_CLIP=<grok-native.mp4 或 frames-raw 目录> uv run pytest -s -m bench tests/benchmarks/keyer_bench.py

`-s` 时会打印两张表。代码里也可以直接调 `run_bench(...)` 再 `format_tables(...)`。

方法：`legacy`（cfed170 视频抠图，despill 0.5：报告里的 Forge 一栏）、`soft`（soft_matte 加自动内部
去溢色：冻结的 v13 原型）、`soft+hysteresis`（再加 temporal_alpha_hysteresis）、`soft-local`
（local_background）、`dominance`。

指标移植自审计的 edge_metrics.py（没有真值，都是代理指标）：K 是原始帧 16 像素边框的中位数；defBG 是
|C-K| <= 24，defFG 是 |C-K| >= 180；边缘带是离 defBG 和非 defBG 都在 4 像素以内的像素，只由原始帧算出，
所有方法共用。E = alpha * max(0, min(R,B) - G)，按输出颜色算。翻转：边缘带里原始颜色变化 <= 20（最大
通道差）而透明度变化 > 0.25 的像素，按每对帧计。

上游：agent-sprite-forge 0.7.0 的 tests/benchmarks/keyer_bench.py。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from galley.anim import matte as fm
from galley.core.media import find_ffmpeg, find_ffprobe
from galley.image import raster

Array = npt.NDArray[Any]
METHODS = ("legacy", "soft", "soft+hysteresis", "soft-local", "dominance")
DEF_BG, DEF_FG, BAND_R, REF_R = 24.0, 180.0, 4, 6


# --------------------------------------------------------------------------- frames

def _video_size(clip: Path) -> tuple[int, int]:
    probe = subprocess.run([find_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "json", str(clip)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def load_frames(clip: Path, wanted: set[int]) -> tuple[dict[int, Array], int]:
    """按 0 起的帧号取 RGB 帧（只取 `wanted` 里的），并给出片段的总帧数。目录里放 frame_0001.png ...。"""
    if clip.is_dir():
        paths = sorted(clip.glob("frame_*.png")) or sorted(clip.glob("*.png"))
        found = {index: np.asarray(Image.open(paths[index]).convert("RGB")) for index in sorted(wanted)
                  if index < len(paths)}
        return found, len(paths)
    width, height = _video_size(clip)
    size = width * height * 3
    process = subprocess.Popen([find_ffmpeg(), "-v", "error", "-i", str(clip), "-map", "0:v:0", "-f", "rawvideo",
                                "-pix_fmt", "rgb24", "pipe:1"], stdout=subprocess.PIPE)
    frames: dict[int, Array] = {}
    count = 0
    assert process.stdout is not None
    try:
        while (chunk := process.stdout.read(size)) and len(chunk) == size:
            if count in wanted:
                frames[count] = np.frombuffer(chunk, np.uint8).reshape(height, width, 3).copy()
            count += 1
    finally:
        process.stdout.close()
        process.wait()
    return frames, count


# --------------------------------------------------------------------------- report v2 edge metrics (port)

def _grow(mask: Array, radius: int) -> Array:
    result = mask.copy()
    for _ in range(radius):
        grown = result.copy()
        grown[:, 1:] |= result[:, :-1]
        grown[:, :-1] |= result[:, 1:]
        step = grown.copy()
        step[1:] |= grown[:-1]
        step[:-1] |= grown[1:]
        result = step
    return result


def _luma(rgb: Array) -> Array:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _cbcr(rgb: Array) -> Array:
    y = _luma(rgb)
    return np.stack([(rgb[..., 2] - y) * 0.564, (rgb[..., 0] - y) * 0.713], axis=-1)


class RawFrame:
    """一张原始帧上算好的、各方法共用的量：背景色 K、defBG / defFG、边缘带、深处主体等。"""

    def __init__(self, rgb: Array) -> None:
        self.rgb = rgb.astype(np.float32)
        ring = np.zeros(rgb.shape[:2], bool)
        ring[:16] = ring[-16:] = True
        ring[:, :16] = ring[:, -16:] = True
        self.K = np.median(self.rgb[ring].reshape(-1, 3), axis=0)
        dk = np.sqrt(((self.rgb - self.K) ** 2).sum(-1))
        self.def_bg, self.def_fg = dk <= DEF_BG, dk >= DEF_FG
        self.band = _grow(self.def_bg, BAND_R) & _grow(~self.def_bg, BAND_R)
        self.deep = self.def_fg & ~_grow(~self.def_fg, 3)
        self.Y = _luma(self.rgb)
        self.YK = float(_luma(self.K[None, None, :])[0, 0])
        self.luma_fg = np.abs(self.Y - self.YK) >= 0.5 * max(self.YK, 255.0 - self.YK)
        self.ref_c = _cbcr(self.rgb)
        self.m_raw = np.minimum(self.rgb[..., 0], self.rgb[..., 2]) - self.rgb[..., 1]
        self.m_K = float(min(self.K[0], self.K[2]) - self.K[1])


def _offchroma(raw: RawFrame, colour: Array, alpha: Array) -> Array:
    ys, xs = np.nonzero(raw.band & (alpha >= 0.1))
    height, width = alpha.shape
    chroma = _cbcr(colour[ys, xs])
    best = np.full(len(ys), np.inf, np.float32)
    for dy in range(-REF_R, REF_R + 1):
        for dx in range(-REF_R, REF_R + 1):
            yy, xx = np.clip(ys + dy, 0, height - 1), np.clip(xs + dx, 0, width - 1)
            usable = raw.deep[yy, xx]
            if usable.any():
                distance = np.sqrt(((chroma - raw.ref_c[yy, xx]) ** 2).sum(-1))
                np.minimum(best, np.where(usable, distance, np.inf), out=best)
    return np.where(np.isfinite(best), best * alpha[ys, xs], 0.0)


def frame_metrics(raw: RawFrame, rgba: Array, forge_core: ModuleType = raster) -> dict[str, Any]:
    """一帧抠图结果的 report v2 指标；`forge_core` 是提供 `label_components` 的模块（默认 raster）。"""
    colour = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    excess = np.maximum(0.0, np.minimum(colour[..., 0], colour[..., 2]) - colour[..., 1])
    fringe = alpha * excess
    band = raw.band
    labels, count = forge_core.label_components(alpha > 0, 8)
    areas = np.bincount(labels.ravel())[1:] if count else np.zeros(0, int)
    specks = int(((areas < 64).sum() - (areas.max() < 64)) if count > 1 else 0)
    recon = np.abs(alpha * _luma(colour) + (1 - alpha) * raw.YK - raw.Y)
    return {
        "spill_px8": int((fringe[band] > 8).sum()),
        "spill_px24": int((fringe[band] > 24).sum()),
        "spill_px24_all": int((fringe > 24).sum()),
        "leak_px": int((raw.def_bg & (alpha > 0.15)).sum()),
        "keyhue_opaque_px": int(((alpha >= 0.5) & (raw.m_raw >= 0.5 * raw.m_K)).sum()),
        "keyblob_px": int(((alpha >= 0.5) & (excess >= 100)).sum()),
        "offchroma_px16": int((_offchroma(raw, colour, alpha) > 16).sum()),
        "specks": specks,
        "erosion_luma_px": int((raw.luma_fg & (alpha < 0.5)).sum()),
        "luma_recon_err": float(recon[band].mean()),
        "partial_frac": float(((alpha[band] > 0) & (alpha[band] < 1)).mean()),
    }


def pair_flips(first: RawFrame, second: RawFrame, alpha_a: Array, alpha_b: Array) -> int:
    """一对相邻帧之间的翻转像素数（边缘带内、原始颜色几乎没变、透明度变化 > 0.25）。"""
    changed = np.abs(first.rgb - second.rgb).max(-1) <= 20
    return int(((first.band | second.band) & changed & (np.abs(alpha_a - alpha_b) > 0.25)).sum())


# --------------------------------------------------------------------------- bench

def run_bench(clip: Path, window: range, reference: Path | None = None,
              methods: tuple[str, ...] = METHODS) -> dict[str, Any]:
    """在 `clip` 的 `window` 帧上跑各抠图方法，返回决定、参数和每种方法的指标均值（`summary`）。"""
    if len(window) < 2:
        raise ValueError(f"The window needs at least two frames (0-based); got {window!r}.")
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}.")
    wanted = set(window)
    probe_frames, count = load_frames(clip, {0})
    count = count or len(probe_frames)
    samples = sorted({int(np.floor(k * (count - 1) / 15 + 0.5)) for k in range(16)})
    frames, _ = load_frames(clip, wanted | set(samples))
    missing = sorted(wanted - set(frames))
    if missing:
        raise ValueError(f"The clip has {count} frames; window frames {missing[:5]} are missing.")
    reference_rgb = np.asarray(Image.open(reference).convert("RGB")) if reference else None
    decision = fm.auto_interior_despill(reference_rgb, [frames[index] for index in samples])
    decision["clip_sample_frames"] = samples  # clip frame numbers, not positions in the sample list
    params = fm.KeyParams(interior_despill=decision["interior_despill"])
    keyers: dict[str, Callable[[Array], Array]] = {
        "legacy": lambda rgb: np.asarray(fm.legacy_border_flood_key(rgb, 55.0, 0.5)),
        "soft": lambda rgb: fm.soft_matte(rgb, params),
        "soft-local": lambda rgb: fm.soft_matte(rgb, params, local_background=True),
        "dominance": lambda rgb: fm.dominance_matte(rgb, fm.estimate_key(rgb)[0]),
    }
    raws = {index: RawFrame(frames[index]) for index in window}
    outputs: dict[str, list[Array]] = {}
    seconds: dict[str, float] = {}
    for method in methods:
        base = "soft" if method == "soft+hysteresis" else method
        if base not in outputs:
            keyed: list[Array] = []
            times: list[float] = []
            for index in window:
                start = time.perf_counter()
                keyed.append(keyers[base](frames[index]))
                times.append(time.perf_counter() - start)
            outputs[base], seconds[base] = keyed, float(np.median(times))
        if method == "soft+hysteresis":
            start = time.perf_counter()
            outputs[method] = fm.temporal_alpha_hysteresis(outputs["soft"])
            seconds[method] = seconds["soft"] + (time.perf_counter() - start) / len(window)
    summary: dict[str, dict[str, Any]] = {}
    for method in methods:
        rows = [frame_metrics(raws[index], rgba, raster) for index, rgba in zip(window, outputs[method], strict=True)]
        alphas = [rgba[..., 3].astype(np.float32) / 255.0 for rgba in outputs[method]]
        flips = [pair_flips(raws[a], raws[b], alphas[k], alphas[k + 1])
                 for k, (a, b) in enumerate(pairwise(window))]
        row = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        row.update({"flips_per_pair": float(np.mean(flips)), "seconds_per_frame": seconds[method],
                    "leak_frames_nonzero": int(sum(r["leak_px"] > 0 for r in rows))})
        summary[method] = row
    return {"clip": str(clip), "frames": [window.start, window.stop], "decision": decision,
            "params": params.to_dict(), "summary": summary,
            "method": "report v2 edge_metrics.py port: raw-derived band, no ground truth (proxies)"}


TABLE_4A = [("visible fringe px (band E>8)", "spill_px8"), ("obvious fringe px (band E>24)", "spill_px24"),
            ("frame px E>24", "spill_px24_all"), ("leak px", "leak_px"),
            ("key-hued raw kept opaque px", "keyhue_opaque_px"), ("off-chroma px >16", "offchroma_px16"),
            ("specks (< 64 px)", "specks")]
TABLE_4B = [("flips per frame pair", "flips_per_pair"), ("luma recon error", "luma_recon_err"),
            ("band semi-transparent share", "partial_frac"), ("erosion (luma bound) px", "erosion_luma_px"),
            ("seconds per frame", "seconds_per_frame")]


def format_tables(result: dict[str, Any]) -> str:
    """把 `run_bench` 的结果排成 report v2 的表 4-A、4-B（Markdown）。"""
    methods = list(result["summary"])
    lines: list[str] = []
    for title, table in (("Table 4-A defects", TABLE_4A), ("Table 4-B stability, fidelity, speed", TABLE_4B)):
        lines += [f"{title} (frames {result['frames'][0]}:{result['frames'][1]}, mean per frame)", "",
                  "| metric | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
        for label, key in table:
            cells = [f"{result['summary'][method][key]:.3f}" if key in ("luma_recon_err", "partial_frac",
                                                                        "seconds_per_frame")
                     else f"{result['summary'][method][key]:.1f}" for method in methods]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append(f"interior despill: {json.dumps(result['decision'])}")
    return "\n".join(lines)


@pytest.mark.bench
def test_keyer_bench_soft_matte_window() -> None:
    """A2-T8: on FORGE_BENCH_CLIP frames 57:88 the soft matte reports fringe 0 and leak 0 (tables printed with -s)."""
    clip = os.environ.get("FORGE_BENCH_CLIP")
    if not clip:
        pytest.skip("set FORGE_BENCH_CLIP to the Ryo clip or its frames-raw directory")
    reference = os.environ.get("FORGE_BENCH_REFERENCE")
    result = run_bench(Path(clip), range(57, 88), Path(reference) if reference else None)
    print(format_tables(result))
    for method in ("soft", "soft+hysteresis"):
        row = result["summary"][method]
        assert row["spill_px8"] == 0 and row["leak_px"] == 0, (method, row)
    assert result["summary"]["soft+hysteresis"]["flips_per_pair"] <= 5.7

