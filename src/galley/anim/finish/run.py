"""后期的入口：把对位好的一段帧做成游戏用的帧，``mode`` 选 hd（默认）/ pixel / hibit。

``finish_clip`` 读对位的输出目录（或它的 frames/），按休息姿势定比例（目标高度，或同一角色另一段的
finish.json 加面积修正），在钉住锚点的网格上缩小，按模式出图、量质检，在新的输出目录里写
frames/（以及 frames-<k>x/）、review-contact.png、finish.json，像素和 hibit 还有 palette.json。成品帧沿用源
帧的文件名，所以在对位帧上做的循环挑选和重定时对它们照样有效。输出目录必须不存在，暂存后一次发布，
质检失败时什么也不发布。``colour_lock`` 只用于 hd 和 pixel（见 ``galley.anim.colour_lock``）。

- ``canvas``（WxH）：每帧放在固定大小的格子里，锚点在同一点（``canvas_anchor`` X,Y，或脚底居中）；
  放不下的会缩小（告警）。
- ``display_sizes``：1x,2x 这样的显示倍数，每个尺寸都从源帧重新算，不从别的尺寸放大。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 hd、pixel、hibit 三个子命令。
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from galley.anim import colour_lock as cl
from galley.anim.finish import hd, hibit, pixel
from galley.anim.finish.common import (
    ANCHORS,
    CONTACT_FILE,
    CONTOUR,
    FINISH_FILE,
    FINISH_SCHEMA,
    HYGIENE_FLOOR,
    LOOP_POLICIES,
    MODES,
    OUTLINE_PX,
    OUTPUT_MIN_RUN,
    PALETTE_FILE,
    PALETTED,
    PIXEL_ALPHA,
    REST_HEIGHT_TOLERANCE,
    REST_MIN_RUN,
    SHEET_FILE,
    TOOL_NAME,
    TOOL_VERSION,
    U8,
    Body,
    FinishError,
    ProgressFn,
    ScalePlan,
    bbox,
    build_indexed_sheet,
    canvas_window,
    contact_indices,
    contact_sheet,
    cut_window,
    factor_label,
    fit_scale,
    flicker,
    load_frame,
    measure_body,
    no_progress,
    pack_rgb,
    parse_canvas,
    parse_display_sizes,
    parse_point,
    plan_scale,
    qa_check,
    qa_envelope,
    quantize_maps,
    refuse_existing,
    resolve_frames,
    resolve_palette,
    size_dir,
    source_extents,
    union_box,
)
from galley.core import files as core_files
from galley.core.files import StrPath
from galley.image import raster
from galley.image.pixel import hibit as fh
from galley.image.pixel import palette as fp

COMMON_NOT_PROVEN = (
    "identity, pose and readability at the finished size (look at review-contact.png and the frames)",
    "that the target height suits the game camera and the rest of the cast (run lineup)",
    "loop seams and timing (gait_loop, retime); finished frames keep the source names")
LOCK_NOT_PROVEN = ("that every locked colour belongs to the master's design part it matched (look at the "
                   "frames: the lock only moves chroma toward colours found at the same body height)")
LOCK_KEYS = ("hueFlipsPerPair", "regionSpreadMean", "regionSpreadMax", "foreignShare")

type Store = dict[float, list[U8]]


@dataclass(frozen=True)
class _Settings:
    """校验过、补上默认值的模式参数。"""

    mode: str
    outline: str | None
    downscale: str | None
    contrast: float | None
    saturation: float | None
    shade_gap: float | None
    coverage: float | None
    cell: tuple[int, int] | None
    cell_anchor: tuple[int, int] | None

    @property
    def hibit(self) -> bool:
        return self.mode == "hibit"

    @property
    def outline_px(self) -> int:
        return OUTLINE_PX if self.mode in PALETTED and self.outline != "none" else 0

    @property
    def crisp(self) -> bool:
        return self.mode == "pixel" and self.downscale == "crisp"

    @property
    def bold(self) -> bool:
        return self.mode == "pixel" and bool(self.crisp or self.outline_px or self.contrast != 1.0
                                             or self.saturation != 1.0)


def _settings(mode: str, *, anchor: str, loop_policy: str, palette: Any, colors: int | None, reserve: Sequence[str],
              indexed: bool, margin: float, downscale: str | None, contrast: float | None,
              saturation: float | None, outline: str | None, shade_gap: float | None, coverage: float | None,
              colour_lock_master: Any, lock_strength: float, canvas: Any, canvas_anchor: Any) -> _Settings:
    if mode not in MODES:
        raise FinishError(f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    if anchor not in ANCHORS:
        raise FinishError(f"anchor must be one of {', '.join(ANCHORS)}, got {anchor!r}")
    if loop_policy not in LOOP_POLICIES:
        raise FinishError(f"loop policy must be one of {', '.join(LOOP_POLICIES)}, got {loop_policy!r}")
    pixel_only = (palette, colors, downscale, contrast, saturation, outline, shade_gap, coverage)
    if mode == "hd" and (any(value is not None for value in pixel_only) or reserve or indexed):
        raise FinishError("palette, colors, reserve, indexed sheets, downscale, contrast, saturation, outline, the "
                          "shade gap and coverage belong to the pixel finish or the hibit finish")
    if mode == "pixel" and coverage is not None:
        raise FinishError("coverage belongs to the hibit finish (the pixel finish cuts alpha at 0.5)")
    if mode == "hibit":
        foreign = [name for name, value in (("downscale", downscale), ("contrast", contrast),
                                            ("saturation", saturation), ("the shade gap", shade_gap),
                                            ("the colour lock", colour_lock_master)) if value is not None]
        if reserve:
            foreign.append("reserve")
        if foreign:
            raise FinishError(f"{', '.join(foreign)} belong to the pixel finish; hibit takes a palette or colors, "
                              "coverage and an outline (its one character palette pins the colours)")
        outline = hibit.normalize_outline(outline)
        coverage = hibit.HIBIT_COVERAGE if coverage is None else float(coverage)
        if not (math.isfinite(coverage) and 0.05 <= coverage <= 0.95):
            raise FinishError(f"coverage must be 0.05..0.95 (the share of a cell that makes it opaque), "
                              f"got {coverage!r}")
    if palette is not None and (colors is not None or reserve):
        raise FinishError("colors and reserve build a palette; drop them when a palette is given")
    if colors is not None and (isinstance(colors, bool) or not 2 <= int(colors) <= 255):
        raise FinishError("colors must be 2..255 (the transparent index needs a free slot)")
    if not (math.isfinite(float(margin)) and float(margin) >= 0):
        raise FinishError("the hysteresis margin must be >= 0")
    if mode == "pixel":
        downscale = "crisp" if downscale is None else str(downscale)
        outline = "selective" if outline is None else str(outline)
        contrast = pixel.LIFT_CONTRAST if contrast is None else float(contrast)
        saturation = pixel.LIFT_SATURATION if saturation is None else float(saturation)
        if downscale not in pixel.DOWNSCALES:
            raise FinishError(f"downscale must be one of {', '.join(pixel.DOWNSCALES)}, got {downscale!r}")
        if outline not in pixel.OUTLINES:
            raise FinishError(f"outline must be one of {', '.join(pixel.OUTLINES)}, got {outline!r}")
        for name, value in (("contrast", contrast), ("saturation", saturation)):
            if not (math.isfinite(value) and 0.5 <= value <= 2.0):
                raise FinishError(f"{name} must be 0.5..2 (1 is no change), got {value!r}")
        shade_gap = pixel.SHADE_GAP if shade_gap is None else float(shade_gap)
        if not (math.isfinite(shade_gap) and 0.0 <= shade_gap <= 0.3):
            raise FinishError(f"the shade gap must be 0..0.3 (OKLab dE; 0 is off), got {shade_gap!r}")
    if not 0.0 <= float(lock_strength) <= 1.0:
        raise FinishError("the colour-lock strength must be 0..1")
    cell = parse_canvas(canvas)
    cell_anchor = parse_point(canvas_anchor)
    if cell_anchor is not None and cell is None:
        raise FinishError("a canvas anchor needs a canvas (--canvas WxH)")
    if cell is not None and cell_anchor is not None and not (0 <= cell_anchor[0] <= cell[0]
                                                              and 0 <= cell_anchor[1] <= cell[1]):
        raise FinishError(f"canvas anchor {cell_anchor} lies outside the {cell[0]}x{cell[1]} canvas")
    return _Settings(mode, outline, downscale, contrast, saturation, shade_gap, coverage, cell, cell_anchor)


# --------------------------------------------------------------------------- the source pass

@dataclass
class _Pass:
    """One pass over the source frames: per display size the box frames, the cleaned frames and, for the
    crisp pixel downscale or the hibit majority downscale, the colour frames (cleaned alpha, cluster colour;
    or majority palette colour with its own alpha)."""

    small: Store
    cleaned: Store
    crisp: Store | None
    hygiene: dict[float, dict[str, int]]
    sources: list[dict[str, Any]]
    plain: Store | None = None   # hibit: the majority without hysteresis (flicker QA)

    def all_stores(self) -> list[Store]:
        return [store for store in (self.small, self.cleaned, self.crisp, self.plain) if store is not None]


def _source_pass(files: Sequence[Path], rest_frame: int, rest: tuple[U8, dict[str, Any]],
                 source_size: tuple[int, int], anchor_src: Sequence[float], grids: Sequence[hd.Grid], crisp: bool,
                 seed_frame: int | None, spec: hibit.HibitSpec | None, progress: ProgressFn) -> _Pass:
    """Every display size is derived from the source frame, never from another size. ``seed_frame`` (cycles:
    the last frame, pingpong: frame 1) seeds the crisp or hibit hysteresis of frame 0. ``progress`` hears one
    ``downscale`` stage per frame."""
    small: Store = {grid.factor: [] for grid in grids}
    cleaned: Store = {grid.factor: [] for grid in grids}
    colour: Store | None = {grid.factor: [] for grid in grids} if crisp or spec is not None else None
    hygiene = {grid.factor: dict.fromkeys(hd.HYGIENE_KEYS, 0) for grid in grids}
    held_crisp: dict[float, Any] = dict.fromkeys(grid.factor for grid in grids)
    held_hibit: dict[float, Any] = dict.fromkeys(grid.factor for grid in grids)
    subgrids = {grid.factor: hd.supersampled(grid, hibit.HIBIT_SUPERSAMPLE if spec is not None else pixel.SUPERSAMPLE)
                for grid in grids}
    plain: Store | None = {grid.factor: [] for grid in grids} if spec is not None else None

    def load(index: int) -> tuple[U8, dict[str, Any]]:
        pixels, info = rest if index == rest_frame else load_frame(files[index])
        if (int(pixels.shape[1]), int(pixels.shape[0])) != source_size:
            raise FinishError(f"{files[index].name} is {pixels.shape[1]}x{pixels.shape[0]}, not {source_size[0]}x"
                              f"{source_size[1]}: registered frames share one canvas")
        return pixels, info

    if colour is not None and seed_frame is not None and len(files) > 1:
        pixels, _info = load(seed_frame)
        visible = bbox(pixels[..., 3] > 0)
        for grid in grids:
            if spec is not None:
                held_hibit[grid.factor] = hibit.majority_map(pixels, visible, anchor_src, subgrids[grid.factor],
                                                             spec, None)[0]
            else:
                sub = hd.reduce_frame(pixels, visible, anchor_src, subgrids[grid.factor])
                held_crisp[grid.factor] = pixel.crisp_choice(pixel.crisp_clusters(sub), None)
        del pixels
    sources: list[dict[str, Any]] = []
    for index, path in enumerate(files):
        progress("downscale", index, len(files), None)
        pixels, info = load(index)
        sources.append({"sourceFile": path.name, "sourceSha256": info["sha256"]})
        visible = bbox(pixels[..., 3] > 0)
        for grid in grids:
            reduced = hd.reduce_frame(pixels, visible, anchor_src, grid)
            clean, report = hd.clean_frame(reduced)
            small[grid.factor].append(reduced)
            cleaned[grid.factor].append(clean)
            for key in hygiene[grid.factor]:
                hygiene[grid.factor][key] += int(report[key])
            if spec is not None and colour is not None and plain is not None:
                chosen, free = hibit.majority_map(pixels, visible, anchor_src, subgrids[grid.factor], spec,
                                                  held_hibit[grid.factor], with_plain=True)
                assert free is not None
                held_hibit[grid.factor] = chosen
                colour[grid.factor].append(fh.render(chosen, spec.colours))
                plain[grid.factor].append(fh.render(free, spec.colours))
            elif colour is not None:
                sub = hd.reduce_frame(pixels, visible, anchor_src, subgrids[grid.factor])
                choice = pixel.crisp_choice(pixel.crisp_clusters(sub), held_crisp[grid.factor])
                held_crisp[grid.factor] = choice
                colour[grid.factor].append(pixel.crisp_frame(choice, clean))
        del pixels
    progress("downscale", len(files), len(files), None)
    return _Pass(small, cleaned, colour, hygiene, sources, plain)


# --------------------------------------------------------------------------- colour lock

def _master_for_lock(master: Any, rest_pixels: U8) -> tuple[cl.MasterColours, dict[str, Any]]:
    """colour_lock.master_colours of ``rest`` (the rest frame), an RGBA image path or an RGBA array."""
    try:
        if isinstance(master, str) and master.strip().lower() == "rest":
            return cl.master_colours(rest_pixels), {"source": "rest"}
        if isinstance(master, (str, os.PathLike)):
            path = Path(master)
            if not path.is_file():
                raise FinishError(f"--colour-lock master not found: {path}")
            return cl.master_colours(path), {"path": path}
        return cl.master_colours(np.asarray(master)), {"source": "array"}
    except cl.ColourLockError as error:
        raise FinishError(str(error)) from None


def _lock_sizes(store: Store, sizes: Sequence[dict[str, Any]], master: cl.MasterColours, *,
                strength: float, loop: bool) -> dict[str, Any]:
    """在每个尺寸的帧上做颜色锁定（就地替换 ``store``）；1 倍尺寸另外量锁定前后的闪烁。"""
    doc: dict[str, Any] = {"strength": float(strength), "method": cl.METHOD, "sizes": {}}
    for entry in sizes:
        factor = entry["factor"]
        before = cl.measure(store[factor], master, loop=loop) if factor == 1.0 else None
        store[factor], stats = cl.lock_frames(store[factor], master, strength=float(strength), loop=loop)
        item: dict[str, Any] = {"stats": stats}
        if before is not None:
            after = cl.measure(store[factor], master, loop=loop)
            item.update(before={key: before[key] for key in LOCK_KEYS}, after={key: after[key] for key in LOCK_KEYS})
        doc["sizes"][entry["label"]] = item
    return doc


# --------------------------------------------------------------------------- cropping

def _canvas_fit_check(plan: ScalePlan, outline_px: int, cell: tuple[int, int], fitted: float | None = None
                      ) -> dict[str, Any]:
    value: dict[str, Any] = {"targetHeight": round(plan.target_height + 2 * outline_px, 3)}
    if fitted is not None:
        value["fittedHeight"] = round(fitted, 3)
    return qa_check("canvas-fit", value, list(cell), False, warn=True,
                    note="the clip did not fit the canvas at the target; it was finished smaller")


def _crop(passed: _Pass, grids: Sequence[hd.Grid], settings: _Settings, anchor: str
          ) -> tuple[list[dict[str, Any]], float | None]:
    """Crop each size to the union of its visible pixels (plus the outline) plus 1 px, or place it on the
    canvas; the anchor moves with the crop (and to the outline's bottom edge for the feet anchor). Returns the
    sizes, or the factor that would make the content fit when it does not fit the canvas."""
    outline_px, cell, cell_anchor = settings.outline_px, settings.cell, settings.cell_anchor
    sizes: list[dict[str, Any]] = []
    for grid in grids:
        visible = passed.crisp if settings.hibit else passed.cleaned
        assert visible is not None
        box = union_box(visible[grid.factor], HYGIENE_FLOOR)
        if box is None:
            raise FinishError("every frame is empty at the finished size; check the input frames and the target")
        content = (box[0] - outline_px, box[1] - outline_px, box[2] + outline_px, box[3] + outline_px)
        pin = (grid.anchor[0], grid.anchor[1] + (outline_px if anchor == "feet" else 0))
        if cell is None:
            window = (content[0] - 1, content[1] - 1, content[2] + 1, content[3] + 1)
            if not outline_px:   # the v1 rule: the crop never leaves the full grid
                window = (max(0, window[0]), max(0, window[1]), min(grid.size[0], window[2]),
                          min(grid.size[1], window[3]))
        else:
            size_cell = (max(4, round(cell[0] * grid.factor)), max(4, round(cell[1] * grid.factor)))
            size_anchor = None if cell_anchor is None else (round(cell_anchor[0] * grid.factor),
                                                            round(cell_anchor[1] * grid.factor))
            placed, _, factor_needed = canvas_window(content, pin, size_cell, size_anchor)
            if placed is None:
                return sizes, factor_needed
            window = placed
        for store in passed.all_stores():
            store[grid.factor] = [cut_window(frame, window) for frame in store[grid.factor]]
        sizes.append({"factor": grid.factor, "label": factor_label(grid.factor), "dir": size_dir(grid.factor),
                      "scale": grid.scale, "size": [window[2] - window[0], window[3] - window[1]],
                      "anchor": [pin[0] - window[0], pin[1] - window[1]],
                      "targetHeight": None})
    return sizes, None


# --------------------------------------------------------------------------- the paletted finishes

def _paletted_size_qa(frames_in: list[U8], motion: list[U8], plain_frames: list[U8] | None, pal: fp.Palette,
                      settings: _Settings, loop_policy: str, margin: float, shades: Any,
                      outline_index: int | None) -> tuple[list[U8], dict[str, Any]]:
    """一个尺寸的量化、清理、描边和质检数字（pixel 和 hibit）。返回成品帧和质检字典（含序号图 ``maps``）。"""
    bold, is_hibit = settings.bold, settings.hibit
    maps, stats, baseline = quantize_maps(frames_in, pal, loop_policy, float(margin),
                                          orphans=0 if (bold or is_hibit) else pixel.PIXEL_ORPHANS,
                                          baseline_frames=plain_frames)
    lone = sum(item["orphans_fixed_px"] for item in stats)
    outlined_px = 0
    if bold or is_hibit:   # the flicker is counted before the outline, which only follows the silhouette
        clean_map = hibit.hibit_clean if is_hibit else pixel.clean_lone_pixels
        cleaned_maps = [clean_map(frame, pal) for frame in maps]
        lone += sum(fixed for _, fixed in cleaned_maps)
        maps = [frame for frame, _ in cleaned_maps]
        baseline = [clean_map(frame, pal)[0] for frame in baseline]
    loop = loop_policy == "cycle"
    held = flicker(maps, motion, transparent=pal.transparent_index, loop=loop)
    plain = flicker(baseline, motion, transparent=pal.transparent_index, loop=loop)
    if settings.outline_px:
        assert settings.outline is not None
        if is_hibit and settings.outline not in ("selective", "dark"):
            outlined = [pixel.add_outline(frame, pal, "fixed", fixed_index=outline_index) for frame in maps]
        else:
            outlined = [pixel.add_outline(frame, pal, settings.outline, shades) for frame in maps]
        outlined_px = sum(ring for _, ring in outlined)
        maps = [frame for frame, _ in outlined]
    outputs = [fp.render_indices(frame, pal) for frame in maps]
    reduction = None
    if held is not None and plain is not None and plain["noiseFlipsPerPair"]:
        reduction = round(1.0 - held["noiseFlipsPerPair"] / plain["noiseFlipsPerPair"], 4)
    per_frame_colours = [int(np.unique(pack_rgb(frame[..., :3][frame[..., 3] > 0])).size) for frame in outputs]
    return outputs, {"flicker": held, "perFrameNearest": plain, "noiseFlipReduction": reduction,
                     "specksRemoved": int(sum(item["despeckled_px"] for item in stats)),
                     "lonePixelsFixed": int(lone),
                     "heldIndexPx": int(sum(item["held_index_px"] for item in stats)),
                     "heldAlphaPx": int(sum(item["held_alpha_px"] for item in stats)),
                     "outlinePx": int(outlined_px), "coloursPerFrameMax": max(per_frame_colours),
                     "maps": maps}


# --------------------------------------------------------------------------- finish_clip

def finish_clip(frames_dir: StrPath, out_dir: StrPath, *, mode: str = "hd",
                target_height: float | None, scale_ref: Mapping[str, Any] | StrPath | None = None,
                palette: Any = None, rest_frame: int = 0, anchor: str = "feet",
                display_sizes: str | Sequence[Any] = (1.0,), colors: int | None = None,
                reserve: Sequence[str] = (), seed: int = 0, loop_policy: str = "cycle",
                margin: float = fp.HYSTERESIS_MARGIN, area_norm: bool = True, indexed_sheet: bool = False,
                pattern: str = "*.png", clip: str | None = None, character: str | None = None,
                role: str | None = None, strict: bool = False, downscale: str | None = None,
                contrast: float | None = None, saturation: float | None = None, outline: str | None = None,
                canvas: str | Sequence[Any] | None = None, canvas_anchor: str | Sequence[Any] | None = None,
                colour_lock: Any = None, lock_strength: float = 1.0, shade_gap: float | None = None,
                coverage: float | None = None, progress: ProgressFn = no_progress) -> dict[str, Any]:
    """把一段对位好的帧做成成品，写进 ``out_dir``（必须不存在；暂存，质检通过后才发布）。

    ``mode``：``hd``（默认）、``pixel`` 或 ``hibit``。``target_height``（1 倍时休息姿势身体的输出像素，有描边时
    含描边）和 ``scale_ref``（同一角色另一段的 finish.json、它的目录或读进来的字典）恰好给一个，定缩放比例。
    ``palette``（pixel 和 hibit）是调色板文件、``Palette`` 或调色板字典；不给时学 ``colors`` 个颜色（pixel：
    从成品帧学 32 色，``reserve`` 的颜色排前面；hibit：从源像素学 16 色）。只有 pixel 有：``downscale``
    （crisp 或 box）、``contrast`` 和 ``saturation``（提亮，1 是关）、``shade_gap``（学出来的调色板里任意两色的
    OKLab 距离不小于它，0 是关）；默认就是 bold 后期。``outline``：pixel 是 selective（默认）、dark、none；
    hibit 是 auto（默认，从图里取色）、#RRGGBB、selective、dark、none。只有 hibit 有：``coverage``（格子覆盖
    低于它就透明，默认 0.45）。``canvas``（WxH）和 ``canvas_anchor``（X,Y）把每帧放在固定的格子里。
    ``colour_lock``（hd 和 pixel：抠好的原画路径、RGBA 数组或 "rest"）把设计颜色锁回原画，``lock_strength``
    0..1。``strict`` 时质检告警也算失败。``progress`` 收到各阶段：load、palette（hibit）、downscale（每帧）、
    colour-lock、quantize、qa、publish。

    返回摘要（输出路径、比例、尺寸、锚点、调色板、质检，告警列在 ``qa.warnings``）。参数或输入不对、质检
    失败时抛 FinishError；输出目录已存在时抛 FileExistsError。
    """
    settings = _settings(mode, anchor=anchor, loop_policy=loop_policy, palette=palette, colors=colors,
                         reserve=reserve, indexed=indexed_sheet, margin=margin, downscale=downscale,
                         contrast=contrast, saturation=saturation, outline=outline, shade_gap=shade_gap,
                         coverage=coverage, colour_lock_master=colour_lock, lock_strength=lock_strength,
                         canvas=canvas, canvas_anchor=canvas_anchor)
    is_hibit, outline_px, cell = settings.hibit, settings.outline_px, settings.cell
    factors = parse_display_sizes(display_sizes)
    folder, files, registration = resolve_frames(frames_dir, pattern)
    if isinstance(rest_frame, bool) or not 0 <= int(rest_frame) < len(files):
        raise FinishError(f"rest frame {rest_frame} is outside the clip (0..{len(files) - 1})")
    rest_frame = int(rest_frame)
    if Path(out_dir).name in ("", ".", ".."):
        raise FinishError(f"the output folder needs a name: {out_dir}")
    final = refuse_existing(out_dir, "output")
    loop = loop_policy == "cycle"

    progress("load", None, len(files), f"{mode} finish of {len(files)} registered frames")
    rest_pixels, rest_info = load_frame(files[rest_frame])
    if (rest_pixels[..., 3] == 255).all():
        raise FinishError(f"{files[rest_frame].name} has no transparency: key the clip (video2dsprite.py process or "
                          "clean) and register it (register_clip.py apply) before finishing")
    body = measure_body(rest_pixels[..., 3])
    if body is None:
        raise FinishError(f"rest frame {rest_frame} ({files[rest_frame].name}) has no body above 50% alpha")
    anchor_src = (body.stance_x, float(body.ground)) if anchor == "feet" else body.centroid
    body_target = None
    if target_height is not None:
        body_target = float(target_height) - 2 * outline_px
        if not body_target > 0:
            raise FinishError(f"target height {target_height} leaves no body inside a {outline_px} px outline")
    plan = plan_scale(body, body_target, scale_ref, area_norm=area_norm, character=character)
    checks: list[dict[str, Any]] = list(plan.checks)
    lock = None if colour_lock is None else _master_for_lock(colour_lock, rest_pixels)
    source_size = (int(rest_pixels.shape[1]), int(rest_pixels.shape[0]))
    if cell is not None:
        extents = source_extents(files, anchor_src)
        fitted = fit_scale(extents, plan.scale, cell, settings.cell_anchor, outline_px + 1)
        if fitted < plan.scale * (1.0 - 1e-9):
            fitted *= 0.995
            checks.append(_canvas_fit_check(plan, outline_px, cell, body.height * fitted + 2 * outline_px))
            plan = ScalePlan(fitted, plan.source, body.height * fitted, plan.reference, plan.reference_path,
                             plan.checks)
    for factor in factors:
        scale = plan.scale * factor
        if scale > 1.0 + 1e-9:
            what = "the target" if factor == 1.0 else f"display size {factor_label(factor)}"
            raise FinishError(f"{what} would upscale: scale {scale:.4f} > 1 ({plan.target_height * factor:.1f} px "
                              f"from a {body.height} px rest pose); finishing never upscales, so lower the target "
                              "or regenerate the source larger")
    seed_frame = {"cycle": len(files) - 1, "pingpong": 1}.get(loop_policy) if len(files) > 1 else None
    rest = (rest_pixels, rest_info)
    pal: fp.Palette | None = None
    palette_path: Path | None = None    # a given palette used as is (referenced, not rewritten)
    palette_base: Path | None = None    # hibit: a given palette that got an outline colour (palette.json is new)
    built = False
    spec: hibit.HibitSpec | None = None
    outline_index: int | None = None
    if is_hibit:   # the palette comes first: the hibit downscale indexes the source pixels against it
        assert settings.outline is not None and settings.coverage is not None
        progress("palette", None, None, "the character palette from the source pixels" if palette is None
                 else "the given palette")
        pal, palette_path, palette_base, built = hibit.hibit_character_palette(
            palette, colors, settings.outline, int(seed), hibit.hibit_samples(files, rest_frame, rest, seed=int(seed)))
        body_colours, body_indices, outline_index = hibit.hibit_layout(pal)
        spec = hibit.HibitSpec(body_colours, body_indices, settings.coverage)

    sizes, passed = _place(files, rest_frame, rest, source_size, anchor_src, factors, settings, anchor, seed_frame,
                           spec, progress, plan, checks)
    plan = passed[1]
    passed_frames = passed[0]
    small, cleaned, hygiene, sources = (passed_frames.small, passed_frames.cleaned, passed_frames.hygiene,
                                        passed_frames.sources)

    # The colour lock (hd: the cleaned frames; pixel: the colours that get quantized).
    lock_doc = None
    if lock is not None:
        progress("colour-lock", None, None, "design colours held on the master's")
        store = cleaned if passed_frames.crisp is None else passed_frames.crisp
        lock_doc = _lock_sizes(store, sizes, lock[0], strength=float(lock_strength), loop=loop)

    shade_merged = 0
    quantized: dict[float, list[U8]] = {}
    pivot = None
    if is_hibit:   # already on the palette's body colours; quantize_sequence maps them to indices (no lift)
        assert passed_frames.crisp is not None
        quantized = {entry["factor"]: passed_frames.crisp[entry["factor"]] for entry in sizes}
    if mode == "pixel":
        assert settings.contrast is not None and settings.saturation is not None
        colour_source = passed_frames.crisp if passed_frames.crisp is not None else cleaned
        pivot = pixel.lift_pivot(colour_source[1.0][rest_frame])
        for entry in sizes:
            quantized[entry["factor"]] = [pixel.lift_frame(frame, settings.contrast, settings.saturation, pivot)
                                          for frame in colour_source[entry["factor"]]]
        if palette is not None:
            pal, palette_path = resolve_palette(palette)
        else:
            pal, shade_merged = pixel.learn_palette(
                quantized[1.0], colors=colors, reserve=reserve, seed=int(seed), clip_frames=len(files),
                spaced_gap=(settings.shade_gap or 0.0) if settings.bold else 0.0)
            built = True
    if mode in PALETTED and (pal is None or pal.transparent_index is None):
        raise FinishError(f"the {mode} finish needs a palette with a transparent index (at most 255 colours)")

    count = len(files)
    if pal is not None:
        progress("quantize", None, None, f"{len(pal)} palette colours, hysteresis, cleanup and outline")
    outputs: dict[float, list[U8]] = {}
    size_qa: dict[float, dict[str, Any]] = {}
    shades = pixel.outline_shades(pal) if pal is not None and outline_px and settings.outline == "selective" else None
    for entry in sizes:
        factor = entry["factor"]
        if pal is None:
            outputs[factor] = cleaned[factor]
            size_qa[factor] = hd.size_qa(cleaned[factor], small[factor], hygiene[factor], loop=loop)
        else:
            plain_frames = passed_frames.plain[factor] if is_hibit and passed_frames.plain is not None else None
            # hibit: motion is judged on the smooth (box) frames, since its colour frames already carry the hold
            motion = cleaned[factor] if is_hibit else quantized[factor]
            outputs[factor], size_qa[factor] = _paletted_size_qa(
                quantized[factor], motion, plain_frames, pal, settings, loop_policy, margin, shades, outline_index)
        alpha_values = np.unique(np.concatenate([np.unique(frame[..., 3]) for frame in outputs[factor]]))
        size_qa[factor]["alphaBinary"] = bool(np.isin(alpha_values, (0, 255)).all())
        size_qa[factor]["emptyFrames"] = [index for index, frame in enumerate(outputs[factor])
                                          if not (frame[..., 3] > CONTOUR).any()]

    progress("qa", None, None, None)
    base = outputs[1.0]
    nominal = plan.target_height + 2 * outline_px
    qa1 = size_qa[1.0]
    checks += _finish_checks(base[rest_frame], nominal, sizes, size_qa, plan, pal, base, lock_doc, mode)
    not_proven = list(COMMON_NOT_PROVEN)
    not_proven += list(pixel.NOT_PROVEN) if mode == "pixel" else list(hibit.NOT_PROVEN) if is_hibit \
        else [hd.NOT_PROVEN]
    if lock_doc is not None:
        not_proven.append(LOCK_NOT_PROVEN)
    measured = measure_body(base[rest_frame][..., 3], OUTPUT_MIN_RUN)
    rest_output = {"heightPx": round(nominal, 4), "areaPx": round(body.area * plan.scale ** 2, 3),
                   "bodyHeightPx": round(plan.target_height, 4), "outlinePx": outline_px,
                   "measuredHeightPx": None if measured is None else measured.height,
                   "measuredAreaPx": None if measured is None else measured.area}

    progress("publish", None, None, None)
    with core_files.staged_output(final) as stage:
        written: list[Path] = []
        records: list[dict[str, Any]] = []
        for entry in sizes:
            factor = entry["factor"]
            (stage / entry["dir"]).mkdir()
            for index, (frame, path) in enumerate(zip(outputs[factor], files, strict=True)):
                target = stage / entry["dir"] / path.name
                raster.save_png(frame, target)
                written.append(target)
                if factor == 1.0:
                    records.append({"file": f"{entry['dir']}/{path.name}", "sha256": core_files.sha256_file(target),
                                    **sources[index], "opaquePx": int((frame[..., 3] > CONTOUR).sum())})
        shown = contact_indices(count)
        raster.save_png(contact_sheet([base[index] for index in shown]), stage / CONTACT_FILE)
        written.append(stage / CONTACT_FILE)
        palette_doc = None
        if pal is not None:
            if palette_path is None:
                fp.write_palette(pal, stage / PALETTE_FILE, "json")
                written.append(stage / PALETTE_FILE)
                palette_ref = core_files.file_ref(stage / PALETTE_FILE, stage)
            else:
                palette_ref = core_files.file_ref(palette_path, stage)
            palette_doc = {**palette_ref, "colors": len(pal), "built": built,
                           "reserved": int(sum(pal.reserved)), "transparentIndex": pal.transparent_index}
            if is_hibit:
                palette_doc["outlineIndex"] = outline_index
                palette_doc["outlineColor"] = None if outline_index is None else fh.hex_of(pal.rgb[outline_index])
                palette_doc["derivedFrom"] = None if palette_base is None else core_files.file_ref(palette_base, stage)
        sheet_doc = None
        if pal is not None and indexed_sheet:
            slot = pal.transparent_index
            assert slot is not None
            sheet, columns, rows = build_indexed_sheet(qa1["maps"], slot)
            fp.save_indexed_png(sheet, pal, stage / SHEET_FILE, slot)
            written.append(stage / SHEET_FILE)
            sheet_doc = {**core_files.file_ref(stage / SHEET_FILE, stage), "columns": columns, "rows": rows,
                         "frameSize": list(sizes[0]["size"]), "frames": count, "transparentIndex": slot}
        inputs = [{"path": core_files.manifest_path(path, stage), "sha256": source["sourceSha256"]}
                  for path, source in zip(files, sources, strict=True)]
        if registration is not None:
            inputs.append(core_files.file_ref(registration, stage))
        if plan.reference_path is not None:
            inputs.append(core_files.file_ref(plan.reference_path, stage))
        for given in (palette_path, palette_base):
            if given is not None:
                inputs.append(core_files.file_ref(given, stage))
        if lock is not None and lock_doc is not None:
            lock_path = lock[1].get("path")
            if lock_path is not None:
                lock_ref = core_files.file_ref(lock_path, stage)
                inputs.append(lock_ref)
                lock_doc["master"] = lock_ref
            else:
                lock_doc["master"] = {"source": lock[1].get("source")}
        output_refs = [core_files.file_ref(path, stage) for path in written]
        failed = [item["id"] for item in checks if item["status"] == "fail"]
        warned = [item["id"] for item in checks if item["status"] == "warn"]
        if failed:
            raise FinishError(f"finish QA failed ({', '.join(failed)}); nothing was published")
        if strict and warned:
            raise FinishError(f"finish QA warned under --strict ({', '.join(warned)}); nothing was published")
        method = hd.METHOD if mode == "hd" else hibit.METHOD if is_hibit else (
            pixel.BOLD_METHOD if settings.bold else pixel.PLAIN_METHOD)
        if lock_doc is not None:
            method += "; then " + cl.METHOD
        qa = qa_envelope(checks, method, not_proven, inputs, output_refs)
        display = []
        for entry in sizes:
            item = {key: entry[key] for key in ("label", "dir", "scale", "size", "anchor", "targetHeight")}
            item["flicker"] = size_qa[entry["factor"]]["flicker"]
            item["alphaBinary"] = size_qa[entry["factor"]]["alphaBinary"]
            display.append(item)
        document = {
            "schema": FINISH_SCHEMA,
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
            "mode": mode,
            "clip": clip or final.name,
            "character": character,
            "role": role,
            "source": {"frames": core_files.manifest_path(folder, stage), "count": count,
                       "size": list(source_size), "pattern": pattern,
                       "registration": None if registration is None else core_files.file_ref(registration, stage)},
            "rest": _rest_doc(rest_frame, body),
            "anchorMode": anchor,
            "anchorSource": list(anchor_src),
            "scale": plan.scale,
            "scaleSource": plan.source,
            "targetHeight": nominal,
            "scaleRef": None if plan.reference is None else {
                **({} if plan.reference_path is None else core_files.file_ref(plan.reference_path, stage)),
                **plan.reference},
            "size": list(sizes[0]["size"]),
            "anchor": list(sizes[0]["anchor"]),
            "canvas": None if cell is None else {
                "size": list(cell), "anchor": list(sizes[0]["anchor"]),
                "requestedAnchor": None if settings.cell_anchor is None else list(settings.cell_anchor)},
            "engine": {"sourceSize": list(sizes[0]["size"]), "sourceAnchor": list(sizes[0]["anchor"]),
                       "sampling": "nearest" if mode in PALETTED else "linear", "pixelArt": mode in PALETTED,
                       "note": "engine_export.py package --clean-dir <out>/frames --source-size W,H --source-anchor "
                               "X,Y (no --registration; add --pixel-art --sampling nearest for pixel and hibit)"},
            "resampler": "box",
            "restOutput": rest_output,
            "displaySizes": display,
            "palette": palette_doc,
            "pixel": None if mode != "pixel" else _pixel_doc(settings, qa1, loop_policy, margin, pivot, built,
                                                             shade_merged),
            "hibit": None if spec is None or palette_doc is None else _hibit_doc(
                settings, qa1, loop_policy, margin, spec, palette_doc["outlineColor"]),
            "colourLock": lock_doc,
            "indexedSheet": sheet_doc,
            "loopPolicy": loop_policy,
            "frames": records,
            "flicker": qa1["flicker"],
            "specksRemoved": qa1["specksRemoved"],
            "alphaBinary": qa1["alphaBinary"],
            "review": {"path": CONTACT_FILE, "frames": shown},
            "qa": qa,
        }
        core_files.write_json(stage / FINISH_FILE, document)
    return _summary(final, qa, warned, qa1, mode, count, nominal, plan, sizes, pal, palette_path, sheet_doc,
                    outline_index, lock_doc)


def _place(files: Sequence[Path], rest_frame: int, rest: tuple[U8, dict[str, Any]], source_size: tuple[int, int],
           anchor_src: Sequence[float], factors: Sequence[float], settings: _Settings, anchor: str,
           seed_frame: int | None, spec: hibit.HibitSpec | None, progress: ProgressFn, plan: ScalePlan,
           checks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], tuple[_Pass, ScalePlan]]:
    """缩小并裁好每个尺寸；放不进固定画布时缩小重来（最多 3 次）。返回尺寸列表、这一遍的帧和最终的比例。"""
    cell, outline_px = settings.cell, settings.outline_px
    for _attempt in range(3):
        grids = [hd.full_grid(source_size, anchor_src, plan.scale * factor, factor) for factor in factors]
        passed = _source_pass(files, rest_frame, rest, source_size, anchor_src, grids, settings.crisp, seed_frame,
                              spec, progress)
        sizes, retry = _crop(passed, grids, settings, anchor)
        if retry is None:
            break
        assert cell is not None
        shrink = max(0.5, min(0.98, retry * 0.98))
        if not any(item["id"] == "canvas-fit" for item in checks):
            checks.append(_canvas_fit_check(plan, outline_px, cell))
        plan = ScalePlan(plan.scale * shrink, plan.source, plan.target_height * shrink, plan.reference,
                         plan.reference_path, plan.checks)
    else:
        assert cell is not None
        raise FinishError(f"the clip does not fit the {cell[0]}x{cell[1]} canvas; give a bigger canvas")
    for item in checks:
        if item["id"] == "canvas-fit":
            item["value"]["fittedHeight"] = round(plan.target_height + 2 * outline_px, 3)
    for entry in sizes:
        entry["targetHeight"] = plan.target_height * entry["factor"] + 2 * outline_px
    return sizes, (passed, plan)


def _finish_checks(rest_out: U8, nominal: float, sizes: Sequence[dict[str, Any]],
                   size_qa: dict[float, dict[str, Any]], plan: ScalePlan, pal: fp.Palette | None,
                   base: Sequence[U8], lock_doc: dict[str, Any] | None, mode: str) -> list[dict[str, Any]]:
    """成品的质检项：不放大、休息身高、空帧、闪烁、颜色锁定；hd 的透明度清理，或像素的缩小倍数、二值透明度、
    调色板贴合、迟滞。"""
    checks: list[dict[str, Any]] = []
    measured = measure_body(rest_out[..., 3], OUTPUT_MIN_RUN)
    error = None if measured is None else abs(measured.height - nominal)
    checks.append(qa_check("no-upscale", round(max(entry["scale"] for entry in sizes), 6), 1.0, True))
    checks.append(qa_check("rest-height", None if error is None else round(error, 3), REST_HEIGHT_TOLERANCE,
                           error is not None and error <= REST_HEIGHT_TOLERANCE, warn=True,
                           note="|measured - nominal| rest-pose body height at 1x (outline included), output px"))
    qa1 = size_qa[1.0]
    checks.append(qa_check("empty-frames", qa1["emptyFrames"], 0, not qa1["emptyFrames"], warn=True))
    checks.append(qa_check("flicker", qa1["flicker"], None, None))
    if lock_doc is not None:
        checks.append(qa_check("colour-lock", lock_doc["sizes"].get("1x"), None, None))
    if pal is None or mode == "hd":
        checks.append(qa_check("alpha-hygiene", qa1["hygiene"], None, None))
        return checks
    reduction_factor = 1.0 / plan.scale
    checks.append(qa_check("pixel-reduction", round(reduction_factor, 3), pixel.PIXEL_MIN_REDUCTION,
                           reduction_factor >= pixel.PIXEL_MIN_REDUCTION, warn=True,
                           note="source px per output px; pixel art comes from about 8-12x"))
    binary = all(size_qa[f]["alphaBinary"] for f in size_qa)
    checks.append(qa_check("alpha-binary", binary, True, binary))
    used = np.unique(np.concatenate([pack_rgb(frame[..., :3][frame[..., 3] > 0]) for frame in base]))
    off = int((~np.isin(used, pack_rgb(pal.rgb))).sum())
    checks.append(qa_check("palette-fit", {"colorsUsed": int(used.size), "paletteColors": len(pal),
                                           "offPaletteColors": off,
                                           "coloursPerFrameMax": qa1["coloursPerFrameMax"]}, 0,
                           off == 0 and used.size <= len(pal) and qa1["coloursPerFrameMax"] <= len(pal)))
    if qa1["perFrameNearest"] is not None:
        held, plain = qa1["flicker"]["noiseFlipsPerPair"], qa1["perFrameNearest"]["noiseFlipsPerPair"]
        checks.append(qa_check("hysteresis", {"noiseFlipsPerPair": held, "perFrameNearest": plain,
                                              "reduction": qa1["noiseFlipReduction"]}, "<= per-frame nearest",
                               held <= plain, warn=True))
    return checks


def _rest_doc(rest_frame: int, body: Body) -> dict[str, Any]:
    return {"frame": rest_frame, "topPx": body.top, "feetPx": body.ground, "heightPx": body.height,
            "areaPx": body.area, "stanceX": body.stance_x, "centroid": list(body.centroid), "minRun": REST_MIN_RUN}


def _pixel_doc(settings: _Settings, qa1: dict[str, Any], loop_policy: str, margin: float, pivot: float | None,
               built: bool, shade_merged: int) -> dict[str, Any]:
    bold = settings.bold
    return {"alphaThreshold": PIXEL_ALPHA, "dither": False, "loopPolicy": loop_policy, "margin": float(margin),
            "alphaBand": list(fp.ALPHA_BAND), "orphans": pixel.PIXEL_CLEAN_PASSES if bold else pixel.PIXEL_ORPHANS,
            "despeckle": True, "downscale": settings.downscale,
            "supersample": pixel.SUPERSAMPLE if settings.crisp else 1,
            "lift": {"contrast": settings.contrast, "saturation": settings.saturation,
                     "pivotL": None if pivot is None else round(pivot, 5)},
            "outline": settings.outline, "outlinePx": qa1["outlinePx"],
            "featureDeltaL": pixel.FEATURE_DELTA_L if bold else None,
            "shadeGap": settings.shade_gap if (built and bold) else None, "shadeMerged": shade_merged,
            "coloursPerFrameMax": qa1["coloursPerFrameMax"],
            "noiseFlipReduction": qa1["noiseFlipReduction"], "perFrameNearest": qa1["perFrameNearest"],
            "heldIndexPx": qa1["heldIndexPx"], "heldAlphaPx": qa1["heldAlphaPx"],
            "lonePixelsFixed": qa1["lonePixelsFixed"]}


def _hibit_doc(settings: _Settings, qa1: dict[str, Any], loop_policy: str, margin: float, spec: hibit.HibitSpec,
               outline_color: str | None) -> dict[str, Any]:
    return {"schema": fh.SCHEMA, "alphaThreshold": PIXEL_ALPHA, "dither": False, "loopPolicy": loop_policy,
            "margin": float(margin), "supersample": hibit.HIBIT_SUPERSAMPLE, "coverage": settings.coverage,
            "holdShare": fh.HOLD_SHARE, "coverageHold": fh.COVERAGE_HOLD, "keepContrast": fh.KEEP_CONTRAST,
            "rgbWeights": [round(float(v), 6) for v in fh.RGB_WEIGHTS], "despeckle": True,
            "outline": settings.outline, "outlineColor": outline_color, "outlinePx": qa1["outlinePx"],
            "bodyColors": len(spec.colours), "coloursPerFrameMax": qa1["coloursPerFrameMax"],
            "noiseFlipReduction": qa1["noiseFlipReduction"], "plainMajority": qa1["perFrameNearest"],
            "heldIndexPx": qa1["heldIndexPx"], "lonePixelsFixed": qa1["lonePixelsFixed"]}


def _summary(final: Path, qa: dict[str, Any], warned: list[str], qa1: dict[str, Any], mode: str, count: int,
             nominal: float, plan: ScalePlan, sizes: Sequence[dict[str, Any]], pal: fp.Palette | None,
             palette_path: Path | None, sheet_doc: dict[str, Any] | None, outline_index: int | None,
             lock_doc: dict[str, Any] | None) -> dict[str, Any]:
    flips: dict[str, Any] = {"alpha": None, "index": None, "noise": None, "edge": None}
    if qa1["flicker"] is not None:
        flips = {"alpha": qa1["flicker"]["alphaFlipsPerPair"], "index": qa1["flicker"]["indexFlipsPerPair"],
                 "noise": qa1["flicker"]["noiseFlipsPerPair"], "edge": qa1["flicker"]["edgeFlipsPerPair"]}
    if mode in PALETTED:
        plain = qa1["perFrameNearest"]
        flips["noisePerFrameNearest"] = None if plain is None else plain["noiseFlipsPerPair"]
        flips["edgePerFrameNearest"] = None if plain is None else plain["edgeFlipsPerPair"]
        flips["noiseReduction"] = qa1["noiseFlipReduction"]
    summary_qa: dict[str, Any] = {"status": qa["status"], "flipsPerPair": flips, "specksRemoved": qa1["specksRemoved"],
                                  "alphaBinary": qa1["alphaBinary"], "warnings": warned}
    if mode in PALETTED:
        summary_qa["lonePixelsFixed"] = qa1["lonePixelsFixed"]
        summary_qa["coloursPerFrameMax"] = qa1["coloursPerFrameMax"]
        summary_qa["outlinePx"] = qa1["outlinePx"]
    if mode == "hibit" and pal is not None:
        summary_qa["outlineColor"] = None if outline_index is None else fh.hex_of(pal.rgb[outline_index])
    if lock_doc is not None:
        summary_qa["colourLock"] = lock_doc["sizes"].get("1x")
    return {
        "status": qa["status"], "output": str(final), "metadata": str(final / FINISH_FILE), "mode": mode,
        "frames": count, "targetHeight": round(nominal, 4), "scale": round(plan.scale, 8),
        "scaleSource": plan.source, "size": list(sizes[0]["size"]), "anchor": list(sizes[0]["anchor"]),
        "displaySizes": [{"label": entry["label"], "dir": str(final / entry["dir"]), "size": entry["size"],
                          "anchor": entry["anchor"]} for entry in sizes],
        "paletteColors": None if pal is None else len(pal),
        "palette": None if pal is None else str(palette_path.resolve() if palette_path else final / PALETTE_FILE),
        "contact": str(final / CONTACT_FILE),
        "indexedSheet": None if sheet_doc is None else str(final / SHEET_FILE),
        "qa": summary_qa,
    }
