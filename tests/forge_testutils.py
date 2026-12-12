"""动画测试共用的辅助函数（上游 agent-sprite-forge 0.7.0 的 tests/forge_testutils.py 改造）。

合成图、可选工具（ffmpeg）的跳过、真实素材的校验、契约校验。都是确定的、不联网的；缺可选工具时抛
``unittest.SkipTest``，pytest 记为跳过。
"""
from __future__ import annotations

import functools
import hashlib
import json
import unittest
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from PIL import Image

from galley.anim import schema, video

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "anim"
REAL_FIXTURES_DIR = FIXTURES_DIR / "real"
SHARED_SCHEMAS_DIR = REPO_ROOT / "src" / "galley" / "anim" / "schemas"

__all__ = [
    "FIXTURES_DIR", "REAL_FIXTURES_DIR", "REPO_ROOT", "SHARED_SCHEMAS_DIR",
    "assert_valid_contract", "contract_errors", "make_magenta_sheet", "real_fixture", "require_ffmpeg",
]


# --------------------------------------------------------------------------- synthetic images

@overload
def make_magenta_sheet(rows: int = 2, cols: int = 2, cell: int | tuple[int, int] = 64, *,
                       key: tuple[int, int, int] = (255, 0, 255),
                       color: tuple[int, int, int] = (40, 160, 210),
                       outline: tuple[int, int, int] = (20, 30, 40),
                       margin: int = 12, fringe: bool = False, spill_px: int = 0,
                       return_boxes: Literal[False] = False) -> Image.Image: ...


@overload
def make_magenta_sheet(rows: int = 2, cols: int = 2, cell: int | tuple[int, int] = 64, *,
                       key: tuple[int, int, int] = (255, 0, 255),
                       color: tuple[int, int, int] = (40, 160, 210),
                       outline: tuple[int, int, int] = (20, 30, 40),
                       margin: int = 12, fringe: bool = False, spill_px: int = 0,
                       return_boxes: Literal[True]) -> tuple[Image.Image, list[list[int]]]: ...


def make_magenta_sheet(rows: int = 2, cols: int = 2, cell: int | tuple[int, int] = 64, *,
                       key: tuple[int, int, int] = (255, 0, 255),
                       color: tuple[int, int, int] = (40, 160, 210),
                       outline: tuple[int, int, int] = (20, 30, 40),
                       margin: int = 12, fringe: bool = False, spill_px: int = 0,
                       return_boxes: bool = False) -> Image.Image | tuple[Image.Image, list[list[int]]]:
    """Build a deterministic, fully opaque chroma-key sheet with one subject per cell.

    Each subject is an outlined rectangle body with a head block, inset ``margin``
    (at least 4) px from its cell; subject ``i`` (row-major) is shifted right by
    ``i % 3`` px so the frames differ. ``fringe`` adds a 1 px ring mixed 50/50 with
    the key colour, like compression contamination. ``spill_px`` extends the first
    subject across its cell's right border by that many pixels (a cross-cell tail
    that ends in the next cell's empty margin, so it never touches that subject).

    Returns an RGBA image, or ``(image, boxes)`` when ``return_boxes`` is true, where
    ``boxes`` lists each subject's ``[x0, y0, x1, y1)`` box (fringe excluded).
    """
    cell_w, cell_h = (cell, cell) if isinstance(cell, int) else cell
    if rows < 1 or cols < 1 or margin < 4 or min(cell_w, cell_h) - 2 * margin < 8:
        raise ValueError("need rows, cols >= 1, margin >= 4 and room for an 8 px subject")
    if spill_px and (cols < 2 or not 0 < spill_px <= margin - 2):
        raise ValueError("spill_px needs a second column and must end in that cell's margin (<= margin - 2)")
    pixels = np.empty((rows * cell_h, cols * cell_w, 4), np.uint8)
    pixels[...] = (*key, 255)
    key_rgb = np.array(key, np.uint16)
    boxes: list[list[int]] = []
    for index in range(rows * cols):
        row, col = divmod(index, cols)
        x0 = col * cell_w + margin + index % 3
        y0 = row * cell_h + margin
        x1 = (col + 1) * cell_w - margin + index % 3
        y1 = (row + 1) * cell_h - margin
        if index == 0 and spill_px:
            x1 = cell_w + spill_px
        head = (x1 - x0) // 3
        if fringe:
            ring = pixels[y0 - 1:y1 + 1, x0 - 1:x1 + 1, :3]
            ring[...] = ((key_rgb + np.array(outline, np.uint16)) // 2).astype(np.uint8)
        pixels[y0:y1, x0:x1, :3] = outline
        pixels[y0 + 1:y1 - 1, x0 + 1:x1 - 1, :3] = color
        pixels[y0 + 3:y0 + 3 + head, x0 + head:x0 + 2 * head, :3] = outline
        boxes.append([x0, y0, x1, y1])
    image = Image.fromarray(pixels)  # uint8 HxWx4 is RGBA in every supported Pillow
    return (image, boxes) if return_boxes else image


# --------------------------------------------------------------------------- optional tools

def require_ffmpeg(*, ffprobe: bool = True) -> str:
    """ffmpeg 的路径；找不到 ffmpeg（或 ffprobe）时跳过这个测试。查找和 ``galley.anim.video`` 用的是同一套。"""
    info = video.ffmpeg_info()
    ffmpeg = info.get("ffmpeg")
    if not ffmpeg or (ffprobe and not info.get("ffprobe")):
        problems = video.encoder_problems()
        reason = "; ".join(f"{k}: {v}" for k, v in problems.items() if k in ("ffmpeg", "ffprobe"))
        raise unittest.SkipTest(f"ffmpeg and ffprobe are not both available ({reason or 'not found'})")
    return str(ffmpeg)


# --------------------------------------------------------------------------- real fixtures

@functools.cache
def _verified_real_fixtures() -> dict[str, str]:
    provenance = json.loads((REAL_FIXTURES_DIR / "PROVENANCE.json").read_text(encoding="utf-8"))
    return {entry["file"]: entry["sha256"] for entry in provenance["fixtures"]}


def real_fixture(name: str) -> Path:
    """Return a real-art fixture after checking it against ``PROVENANCE.json``.

    Real fixtures are owner-generated and test-only; anything not listed with a
    matching sha256 is refused so unrecorded art cannot slip into the suite.
    """
    expected = _verified_real_fixtures().get(name)
    if expected is None:
        raise AssertionError(f"{name} is not listed in {REAL_FIXTURES_DIR / 'PROVENANCE.json'}")
    path = REAL_FIXTURES_DIR / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise AssertionError(f"{name} sha256 {actual} does not match PROVENANCE.json {expected}")
    return path


# --------------------------------------------------------------------------- contracts

def contract_errors(instance: Any, domain: str, name: str, *, skill: str | None = None) -> list[str]:
    """Readable violations of one contract, checked by galley's own schema evaluator."""
    return list(schema.contract_errors(instance, domain, name, schema_dir=SHARED_SCHEMAS_DIR))


def assert_valid_contract(instance: Any, domain: str, name: str, *, skill: str | None = None) -> None:
    errors = contract_errors(instance, domain, name, skill=skill)
    if errors:
        raise AssertionError(f"Document violates {domain}/{name}:\n  " + "\n  ".join(errors))
