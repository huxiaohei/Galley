"""Shared test helpers for the Agent Sprite Forge suite.

The public names below are frozen after Wave A; add new helpers to your own test
module instead of changing these. Test modules import this file directly
(``from forge_testutils import load_script``): pytest's default import mode and
``python -m unittest discover tests`` both put ``tests/`` on ``sys.path``.

Everything here is deterministic and offline. Optional tools are skipped with
``unittest.SkipTest``, which pytest and unittest both report as a skip.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, overload

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "anim"
REAL_FIXTURES_DIR = FIXTURES_DIR / "real"
SHARED_SCHEMAS_DIR = REPO_ROOT / "src" / "galley" / "anim" / "schemas"
SKILLS_DIR = REPO_ROOT / "_not_ported"

# upstream name (agent-sprite-forge 0.7.0) -> galley module
MODULES = {
    "forge_core": "galley.image.raster", "forge_palette": "galley.image.pixel.palette",
    "forge_pixelgrid": "galley.image.pixel.grid", "forge_hibit": "galley.image.pixel.hibit",
    "forge_av": "galley.anim.video", "forge_matte": "galley.anim.matte", "forge_schema": "galley.anim.schema",
    "prepare_i2v_input": "galley.anim.prepare", "register_clip": "galley.anim.register",
    "gait_loop": "galley.anim.loop", "retime": "galley.anim.retime", "colour_lock": "galley.anim.colour_lock",
    "finish_frames": "galley.anim.finish.frames", "pixel_motion": "galley.anim.finish.pixel_looks",
    "engine_export": "galley.anim.export", "validate_animation": "galley.anim.validate",
    "animation_review": "galley.anim.review", "video2dsprite": "galley.anim.clip",
}
_BY_PATH: dict[str, str] = {}

__all__ = [
    "FIXTURES_DIR", "MODULES", "REAL_FIXTURES_DIR", "REPO_ROOT", "SHARED_SCHEMAS_DIR",
    "assert_cli_help", "assert_valid_contract", "contract_errors", "load_script", "load_shared", "make_magenta_sheet",
    "real_fixture", "require_ffmpeg", "require_node", "require_resvg", "run_cli", "script_path",
]


# --------------------------------------------------------------------------- scripts and CLIs

def _galley_module(name: str) -> str:
    stem = name.removesuffix(".py")
    if stem not in MODULES:
        raise FileNotFoundError(f"{stem} was not ported to galley")
    return MODULES[stem]


def script_path(skill: str, name: str) -> Path:
    """The galley module file that holds upstream ``name`` (``skill`` is ignored)."""
    module = importlib.import_module(_galley_module(name))
    path = Path(str(module.__file__))
    _BY_PATH[str(path)] = module.__name__
    return path


def load_script(skill: str, name: str, *, fresh: bool = False) -> ModuleType:
    """Import the galley module that holds upstream ``name``; ``fresh`` executes a new copy."""
    return _load(_galley_module(name), fresh)


def load_shared(name: str, *, fresh: bool = False) -> ModuleType:
    return _load(_galley_module(name), fresh)


def _load(module_name: str, fresh: bool) -> ModuleType:
    module = importlib.import_module(module_name)
    if not fresh:
        return module
    spec = importlib.util.spec_from_file_location(module_name, module.__file__)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name}")
    copy = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = copy
    try:
        spec.loader.exec_module(copy)
    finally:
        sys.modules[module_name] = module
    return copy


def run_cli(argv: Sequence[str | os.PathLike[str]], encoding: str | None = None, *,
            cwd: str | os.PathLike[str] | None = None, env: Mapping[str, str] | None = None,
            timeout: float = 300.0, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``python <argv...>`` in a subprocess and return the completed process.

    ``argv`` starts with the script path (see ``script_path``). ``encoding`` sets the
    child's PYTHONIOENCODING (for example ``"cp1252"`` or ``"cp950"``; default
    UTF-8), so a console that cannot encode the output makes the child fail as it
    would for a user. Output is decoded with that same encoding, replacing
    undecodable bytes. The child never writes ``__pycache__`` into skill folders.
    ``env`` entries override the inherited environment.
    """
    child_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": encoding or "utf-8"}
    if env:
        child_env.update(env)
    codec = child_env["PYTHONIOENCODING"].split(":", 1)[0] or "utf-8"
    completed = subprocess.run(
        [sys.executable, *_as_module(argv)],
        input=None if input_text is None else input_text.encode(codec),
        capture_output=True, cwd=cwd, env=child_env, timeout=timeout, check=False)
    return subprocess.CompletedProcess(
        completed.args, completed.returncode,
        completed.stdout.decode(codec, errors="replace"),
        completed.stderr.decode(codec, errors="replace"))


def _as_module(argv: Sequence[str | os.PathLike[str]]) -> list[str]:
    parts = [os.fspath(part) for part in argv]
    if parts and parts[0] in _BY_PATH:
        return ["-m", _BY_PATH[parts[0]], *parts[1:]]
    return parts


def assert_cli_help(skill: str, name: str, encodings: Sequence[str] = ("cp1252", "cp950")) -> None:
    """Assert that ``--help`` exits 0 with ASCII-only output under each console encoding."""
    path = script_path(skill, name)
    for encoding in encodings:
        result = run_cli([path, "--help"], encoding, timeout=120)
        if result.returncode != 0:
            raise AssertionError(f"{path.name} --help exited {result.returncode} under {encoding}:\n{result.stderr}")
        if not result.stdout.strip():
            raise AssertionError(f"{path.name} --help printed nothing under {encoding}")
        if not result.stdout.isascii():
            raise AssertionError(f"{path.name} --help output is not ASCII under {encoding}")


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
    """Return the ffmpeg path, or skip the test when ffmpeg (or ffprobe) is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or (ffprobe and not shutil.which("ffprobe")):
        raise unittest.SkipTest("ffmpeg and ffprobe are not both on PATH")
    return ffmpeg


def require_node() -> str:
    """Return the node path, or skip the test when node is missing."""
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node is not on PATH")
    return node


def require_resvg() -> ModuleType:
    """Return the ``resvg_py`` module, or skip the test when it is not installed."""
    try:
        return importlib.import_module("resvg_py")
    except ImportError:
        raise unittest.SkipTest("resvg-py is not installed (pip install -r requirements-codeart.txt)") from None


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
    schema = importlib.import_module("galley.anim.schema")
    return list(schema.contract_errors(instance, domain, name, schema_dir=SHARED_SCHEMAS_DIR))


def assert_valid_contract(instance: Any, domain: str, name: str, *, skill: str | None = None) -> None:
    errors = contract_errors(instance, domain, name, skill=skill)
    if errors:
        raise AssertionError(f"Document violates {domain}/{name}:\n  " + "\n  ".join(errors))
