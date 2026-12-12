"""hibit 后期（hi-bit 工作室的做法，核心在 ``galley.image.pixel.hibit``）：在 HD 的对位上做出高位像素画。

- 每个角色一套调色板（给定的，或在源图像素的亮度加权 RGB 上做 k-means++，默认 16 色），外加一个从图里取的
  描边颜色，在 palette.json 里叫 "outline"，同一角色的下一段用这个 palette.json 就沿用它；
- 8x8 超采样后每个子像素取最近的调色板颜色，每个输出像素取覆盖它那一格最多的颜色（多数决，从不混色；
  覆盖不到 ``coverage`` 的格子透明），带时间迟滞（``majority_map``）；
- ``hibit_clean``：孤立像素并进四邻的多数色，对比强烈的（眼睛、高光）保留；脱离身体的 1 像素小岛去掉；
- 二值透明度和 1 像素描边。不提亮、不抖动、不锁颜色（一套角色调色板已经把颜色钉住了）。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 hibit 模式。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from galley.anim.finish.common import U8, Box, FinishError, load_frame, resolve_palette
from galley.anim.finish.hd import Grid, reduce_frame
from galley.image.pixel import hibit as fh
from galley.image.pixel import palette as fp

HIBIT_COLORS = fh.CHARACTER_COLORS   # hibit without a palette: 16 learned colours (+ the outline colour)
HIBIT_SUPERSAMPLE = 8               # hibit: 8x8 indexed sub-pixels vote for every output pixel
HIBIT_COVERAGE = fh.COVERAGE        # hibit: a cell less than 45% covered is transparent
HIBIT_OUTLINES = ("auto", "selective", "dark", "none")   # or a #RRGGBB colour
HIBIT_SAMPLES = 200000              # hibit palette: opaque source pixels sampled across the clip

METHOD = ("finish_frames hibit v1 (the hi-bit studio recipe, forge_hibit): the hd registration; one palette per "
          "character (given, or k-means++ on luminance-weighted RGB of up to 200000 opaque source pixels, 16 "
          "colours by default); every sub-pixel of an 8x8 supersampled box downscale takes its nearest palette "
          "colour and every output pixel the colour covering most of its cell (a majority vote, never a blend; "
          "under 45% coverage transparent; the previous frame's colour kept while it holds 80% of the winner, "
          "an opaque cell kept down to 33%); forge_palette.quantize_sequence and cleanup_alpha; "
          "forge_hibit.clean_isolated (a lone pixel takes its 4-neighbours' majority unless 90 apart in "
          "luminance-weighted RGB, so eyes and glints stay; 1 px islands dropped), 2 passes; a 1 px outline "
          "outside the 4-connected silhouette in a colour taken from the image (auto: the dominant saturated "
          "hue, OKLab L 0.22), a given #RRGGBB, the palette's dark shade (selective) or its darkest colour "
          "(dark); the target height includes the outline; no lift, no dither, binary alpha; flicker counted "
          "against the smooth box frames, held vs the same majority without hysteresis")
NOT_PROVEN = ("hysteresis follows file order: the seam pair of a loop window chosen later is not held",
              "the palette's fit to the character's other clips (finish them with --palette and this "
              "clip's palette.json)",
              "that the outline colour reads against the game's backgrounds (auto takes it from the sprite)")
_PLAIN_OUTLINES = ("selective", "dark", "none")


@dataclass
class HibitSpec:
    """hibit 源图那一遍要用的：拿来比对的身体颜色（调色板去掉描边色和透明位）、它们的调色板序号、覆盖率门槛。"""

    colours: U8                  # (n, 3) uint8
    indices: NDArray[np.int64]   # (n,) palette index of each colour
    coverage: float


def normalize_outline(outline: str | None) -> str:
    """hibit 的描边设置：None 是 auto；auto / selective / dark / none 原样；颜色统一写成 #rrggbb。"""
    value = "auto" if outline is None else str(outline)
    if value in HIBIT_OUTLINES:
        return value
    try:
        return fh.hex_of(fh.parse_hex(value))
    except ValueError:
        raise FinishError(f"hibit outline must be one of {', '.join(HIBIT_OUTLINES)} or a #RRGGBB colour, "
                          f"got {value!r}") from None


def hibit_layout(pal: fp.Palette) -> tuple[U8, NDArray[np.int64], int | None]:
    """（身体颜色, 它们的调色板序号, 描边色的序号或 None）：描边色是名叫 "outline" 的颜色；透明位从来不是身体色。"""
    outline_index = next((i for i, name in enumerate(pal.names) if name == "outline"), None)
    body = [i for i in range(len(pal)) if i not in (outline_index, pal.transparent_index)]
    if not body:
        raise FinishError("the hibit palette has no body colours")
    return pal.rgb[body].copy(), np.array(body, np.int64), outline_index


def hibit_samples(files: Sequence[Path], rest_frame: int, rest: tuple[U8, dict[str, Any]],
                  budget: int = HIBIT_SAMPLES, seed: int = 0) -> U8:
    """整段里均匀分布的不透明（透明度 >= 128）源像素，休息帧一定在内。"""
    rng = np.random.default_rng(int(seed))
    picks = sorted(set(np.linspace(0, len(files) - 1, num=min(len(files), 12)).round().astype(int).tolist())
                   | {rest_frame})
    per = max(1, budget // len(picks))
    chunks = []
    for index in picks:
        pixels = rest[0] if index == rest_frame else load_frame(files[index])[0]
        solid = pixels[..., :3][pixels[..., 3] >= 128]
        if len(solid) > per:
            solid = solid[rng.choice(len(solid), size=per, replace=False)]
        chunks.append(solid)
    samples = np.concatenate(chunks) if chunks else np.zeros((0, 3), np.uint8)
    if len(samples) == 0:
        raise FinishError("hibit: the clip has no opaque pixels to learn a palette from")
    return samples


def hibit_palette(samples: U8, colors: int, outline: str, seed: int, base: U8 | None = None) -> fp.Palette:
    """角色调色板：``base``（给定调色板的颜色）或 ``samples`` 的 k-means++，再加一个名叫 "outline" 的描边色
    （auto：从图里取；#RRGGBB：照给的；selective、dark、none：不加）。"""
    try:
        colours = np.asarray(base, np.uint8).reshape(-1, 3) if base is not None \
            else fh.kmeans_palette(samples, colors, seed=seed)
    except ValueError as error:
        raise FinishError(f"hibit palette: {error}") from None
    body = len(colours)
    names: list[str | None] = [None] * body
    extra = None
    if outline not in _PLAIN_OUTLINES:
        if outline == "auto":
            counts = np.bincount(fh.index_rgb(samples, colours).ravel(), minlength=body)
            extra = fh.auto_outline_color(colours, counts)
        else:
            extra = fh.parse_hex(outline)
        colours = np.vstack([colours, np.array([extra], np.uint8)])
        names.append("outline")
    if len(colours) > 255:
        raise FinishError("a hibit palette has at most 254 body colours plus the outline colour")
    learned = "the given palette's colours" if base is not None else (
        f"k-means++ on luminance-weighted RGB of {len(samples)} opaque source pixel(s), seed {int(seed)}")
    source = (f"finish_frames hibit: {body} body colour(s) ({learned}); outline {outline}"
              + ("" if extra is None else f" {fh.hex_of(extra)}"))
    triples = tuple((int(r), int(g), int(b)) for r, g, b in colours.tolist())
    return fp.Palette(triples, names=tuple(names), transparent_index=255, source=source)


def hibit_character_palette(palette: Any, colors: int | None, outline: str, seed: int,
                            samples: U8) -> tuple[fp.Palette, Path | None, Path | None, bool]:
    """（调色板, 原样使用的给定调色板的路径, 被加上描边色的给定调色板的路径, 是不是新学的）。给定的调色板已经
    有 "outline" 颜色时保留它（描边 auto，或同一个 #RRGGBB）：角色的第二段原样沿用第一段的 palette.json。"""
    if palette is None:
        return hibit_palette(samples, HIBIT_COLORS if colors is None else int(colors), outline, seed), None, None, True
    given, path = resolve_palette(palette)
    named = next((i for i, name in enumerate(given.names) if name == "outline"), None)
    if named is not None or outline in _PLAIN_OUTLINES:
        if named is not None and outline.startswith("#") and fh.hex_of(given.rgb[named]) != outline:
            raise FinishError(f"the palette's outline colour is {fh.hex_of(given.rgb[named])}, not {outline}; drop "
                              "--outline to keep it, or give a palette without an outline colour")
        return given, path, None, False
    body = [i for i in range(len(given)) if i != given.transparent_index]
    derived = hibit_palette(samples, 0, outline, seed, base=given.rgb[body])
    return derived.replace(source=f"{given.source}; {derived.source}"), None, path, False


def majority_map(pixels: U8, visible: Box | None, anchor_src: Sequence[float], subgrid: Grid, spec: HibitSpec,
                 previous: NDArray[np.int32] | None, *, with_plain: bool = False
                 ) -> tuple[NDArray[np.int32], NDArray[np.int32] | None]:
    """一帧的多数决序号图（对上一帧 ``previous`` 做迟滞），以及 ``with_plain`` 时不带迟滞的同一多数决。
    序号是 ``spec.colours`` 里的位置，-1 透明。"""
    sub = reduce_frame(pixels, visible, anchor_src, subgrid)
    indexed = fh.index_rgba(sub, spec.colours, 128)
    held = fh.mode_downsample_blocks(indexed, HIBIT_SUPERSAMPLE, len(spec.colours), coverage=spec.coverage,
                                     previous=previous)
    free = fh.mode_downsample_blocks(indexed, HIBIT_SUPERSAMPLE, len(spec.colours),
                                     coverage=spec.coverage) if with_plain else None
    return held, free


def hibit_clean(idx: fp.IndexMap, pal: fp.Palette) -> tuple[fp.IndexMap, int]:
    """在调色板序号图上做 ``hibit.clean_isolated``：孤立像素取四邻的多数色，除非和它差到保留对比（眼睛、高光
    保留）；脱离身体的 1 像素小岛去掉。返回新图和改了几个像素。"""
    slot = pal.transparent_index
    if slot is None:
        raise FinishError("the hibit cleanup needs a palette with a transparent index")
    data = np.where(idx == slot, fh.TRANSPARENT, idx.astype(np.int32))
    cleaned = fh.clean_isolated(data, pal.rgb)
    out = np.where(cleaned < 0, slot, cleaned).astype(idx.dtype)
    return out, int((out != idx).sum())
