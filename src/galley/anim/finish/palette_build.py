"""给像素后期用的共用调色板：一个角色（或整个阵容）所有动作一起学一套 OKLab k-means++ 调色板，保留色排前面，
同一个种子结果固定。各段像素后期用 ``palette=`` 指向它，整个阵容的颜色就是同一套。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 ``palette build`` 子命令。
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from galley.anim.finish.common import (
    U8,
    FinishError,
    frame_files,
    load_frame,
    pack_rgb,
    publish_files,
    refuse_existing,
    remove_stage,
    stage_dir,
)
from galley.core.files import StrPath
from galley.image.pixel import palette as fp

DEFAULT_COLORS = 255        # palette build: 255 colours + transparent index 255 (game-opus55: 47 fixed + 208 learned)
PALETTE_FRAMES_PER_SET = 12     # palette build: frames sampled per set (evenly spaced)
PALETTE_SAMPLES_PER_SET = 22000  # palette build: opaque pixels sampled per set (pixelate.py budget)
METHOD = ("finish_frames palette build v1: per set up to 12 evenly spaced frames and 22000 opaque "
          "pixels (alpha >= 128, seeded draw), forge_palette.build_palette weighted k-means++ in OKLab "
          "with the reserved colours fixed first; fit = OKLab dE of the samples to the palette")
NOT_PROVEN = ("the fit to frames that were not sampled",
              "the fit at the finished size when full-size frames were sampled (sample hd finishes at "
              "the pixel target height for the closest fit)")


def _sample_set(files: Sequence[Path], frames_per_set: int, samples_per_set: int,
                rng: np.random.Generator) -> tuple[U8, int]:
    """Opaque colours (alpha >= 128) of up to ``frames_per_set`` evenly spaced frames, at most
    ``samples_per_set`` in total, drawn without replacement by ``rng``."""
    if len(files) > frames_per_set:
        picks = np.unique(np.floor(np.linspace(0, len(files) - 1, frames_per_set) + 0.5).astype(np.int64))
        files = [files[int(index)] for index in picks]
    budget = max(1, samples_per_set // len(files))
    parts = []
    for path in files:
        pixels = load_frame(path)[0]
        opaque = pixels[..., :3][pixels[..., 3] >= 128]
        if len(opaque) > budget:
            opaque = opaque[np.sort(rng.choice(len(opaque), budget, replace=False))]
        parts.append(opaque.reshape(-1, 3))
    return np.concatenate(parts) if parts else np.zeros((0, 3), np.uint8), len(files)


def build_cast_palette(frame_dirs: Sequence[StrPath], colors: int = DEFAULT_COLORS, *,
                       reserve: Sequence[str] = (), seed: int = 0, frames_per_set: int = PALETTE_FRAMES_PER_SET,
                       samples_per_set: int = PALETTE_SAMPLES_PER_SET, name: str | None = None
                       ) -> tuple[fp.Palette, dict[str, Any]]:
    """在所有帧目录（一个动作目录、对位或后期的输出目录）上一起学一套 OKLab k-means++ 调色板。

    每个目录给同样多的像素（pixelate.py：每个素材约 22000），长片段不会压过短片段。``reserve`` 的颜色占序号
    0..r-1；序号 255 留给透明，所以 ``colors`` 是 2..255。结果只取决于帧、它们的顺序和 ``seed``。返回调色板和
    统计（每个目录的采样数、贴合度）。"""
    if isinstance(colors, bool) or not 2 <= int(colors) <= 255:
        raise FinishError("--colors must be 2..255 (index 255 stays transparent)")
    if frames_per_set < 1 or samples_per_set < 1:
        raise FinishError("frames and samples per set must be at least 1")
    rng = np.random.default_rng(int(seed))
    parts, sets = [], []
    for raw in frame_dirs:
        folder = Path(raw)
        if not folder.is_dir():
            raise FinishError(f"frames folder not found: {folder}")
        if (folder / "frames").is_dir():
            folder = folder / "frames"
        files = frame_files(folder)
        if not files:
            raise FinishError(f"no PNG frames in {folder}")
        samples, used = _sample_set(files, frames_per_set, samples_per_set, rng)
        parts.append(samples)
        sets.append({"folder": str(folder), "frames": len(files), "framesSampled": used, "samples": len(samples)})
    samples = np.concatenate(parts) if parts else np.zeros((0, 3), np.uint8)
    if not len(samples):
        raise FinishError("no opaque pixels (alpha >= 128) to learn a palette from")
    try:
        palette = fp.build_palette(samples, int(colors), reserved=list(reserve) or None, seed=int(seed))
    except fp.PaletteError as error:
        raise FinishError(str(error)) from None
    palette = palette.replace(name=name or palette.name,
                              source=f"finish_frames palette build: OKLab k-means++ over {len(sets)} set(s), "
                                     f"{int(colors)} colours, seed {int(seed)}")
    fit = fp.fit_report(samples[None, ...], palette)
    stats = {"sets": sets, "samples": len(samples), "uniqueColors": int(np.unique(pack_rgb(samples)).size),
             "fit": {"meanDeltaE": fit["mean_delta_e"], "p95DeltaE": fit["p95_delta_e"],
                     "maxDeltaE": fit["max_delta_e"]}}
    return palette, stats


def write_cast_palette(frame_dirs: Sequence[StrPath], out: StrPath, *, colors: int = DEFAULT_COLORS,
                       reserve: Sequence[str] = (), seed: int = 0, frames_per_set: int = PALETTE_FRAMES_PER_SET,
                       samples_per_set: int = PALETTE_SAMPLES_PER_SET, name: str | None = None) -> dict[str, Any]:
    """学一套共用调色板（``build_cast_palette``）并写成新文件 ``out``（上游命令行的 ``palette build``）。

    格式按扩展名：.json（palette.v1）、.gpl、.hex、.pal。``out`` 已存在时抛 FileExistsError（从不覆盖）。
    返回摘要：路径、颜色数、保留色数、采样统计、贴合度和说明。"""
    target = Path(out)
    fmt = target.suffix.lower().lstrip(".")
    if fmt not in fp.PALETTE_FORMATS:
        raise FinishError(f"--out must end in .json, .gpl, .hex or .pal, got {target.name}")
    final = refuse_existing(target)
    palette, stats = build_cast_palette(frame_dirs, colors, reserve=reserve, seed=seed, frames_per_set=frames_per_set,
                                        samples_per_set=samples_per_set, name=name)
    stage = stage_dir(final)
    try:
        fp.write_palette(palette, stage / final.name, fmt)
        publish_files([(stage / final.name, final)])
    finally:
        remove_stage(stage)
    return {
        "status": "pass", "output": str(final), "format": fmt, "colors": len(palette), "requested": colors,
        "reserved": int(sum(palette.reserved)), "transparentIndex": palette.transparent_index, "seed": seed,
        "sets": len(stats["sets"]), "framesSampled": sum(item["framesSampled"] for item in stats["sets"]),
        "samples": stats["samples"], "uniqueColors": stats["uniqueColors"], "fit": stats["fit"],
        "qa": {"method": METHOD, "notProven": list(NOT_PROVEN)},
    }
