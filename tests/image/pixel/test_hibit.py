"""高位像素收尾：``galley.image.pixel.hibit`` 的核心函数，以及 ``finish_clip`` 的 hibit 模式。

上游：tests/test_hibit.py（agent-sprite-forge 0.7.0）。合成的、确定的画面：一个平涂角色（身体三个平涂色阶、
深色眼睛、红围巾、抗锯齿的软边，透明处底色是品红），随帧号左右摆动，就像 hibit 主形象提示词让模型画的
那种无描线平涂图。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from galley.anim.finish import common as fc
from galley.anim.finish import hibit as fhb
from galley.anim.finish.run import finish_clip
from galley.image.pixel import hibit as fh
from galley.image.pixel import palette as fp

type RGBA = NDArray[np.uint8]

MAGENTA = (255, 0, 255)
BODY = ((40, 70, 150), (70, 120, 210), (150, 200, 250))    # shadow, base, highlight: flat tones of one material
SKIN, EYE, SCARF = (240, 200, 160), (20, 16, 30), (210, 50, 60)
STUDIO_ORANGE = (0xF1, 0x6E, 0x2E)


def _disc(px: NDArray[np.float32], py: NDArray[np.float32], cx: float, cy: float,
          r: float) -> NDArray[np.float32]:
    out: NDArray[np.float32] = np.hypot(px - cx, py - cy) - r
    return out


def flat_character(phase: float = 0.0, size: tuple[int, int] = (240, 240), soft: float = 1.5) -> RGBA:
    width, height = size
    py, px = np.mgrid[0:height, 0:width].astype(np.float32) + 0.5
    sway = 4.0 * math.sin(2 * math.pi * phase)
    cx, ground = width / 2 + sway, height - 20.0
    body = np.hypot((px - cx) / 46, (py - (ground - 70)) / 70) - 1.0
    tone = np.where(px < cx - 16, 0, np.where(px > cx + 18, 2, 1))       # crisp angular light and shadow shapes
    layers: list[tuple[NDArray[np.float32], tuple[int, int, int] | None]] = [
        (body * 46, None), (_disc(px, py, cx, ground - 160, 34), SKIN),
        (_disc(px, py, cx + 12, ground - 165, 5.5), EYE),
        (np.maximum(np.abs(py - (ground - 128)) - 7, np.abs(px - cx) - 40), SCARF)]
    rgb = np.zeros((height, width, 3), np.float32)
    alpha = np.zeros((height, width), np.float32)
    for distance, colour in layers:
        cover = np.clip(0.5 - distance / soft, 0.0, 1.0)
        paint = np.array(BODY, np.float32)[tone] if colour is None else np.broadcast_to(np.array(colour, np.float32),
                                                                                         rgb.shape)
        total = cover + alpha * (1 - cover)
        rgb = (paint * cover[..., None] + rgb * (alpha * (1 - cover))[..., None]) / np.maximum(total, 1e-6)[..., None]
        alpha = total
    a8 = np.clip(np.floor(alpha * 255 + 0.5), 0, 255).astype(np.uint8)
    rgb8 = np.clip(np.floor(rgb + 0.5), 0, 255).astype(np.uint8)
    rgb8[a8 == 0] = MAGENTA
    return np.dstack([rgb8, a8])


def write_clip(folder: Path, count: int = 6) -> Path:
    folder.mkdir(parents=True)
    for index in range(count):
        Image.fromarray(flat_character(index / count)).save(folder / f"frame_{index:06d}.png")
    return folder


def frames_of(folder: Path) -> list[RGBA]:
    return [np.asarray(Image.open(path).convert("RGBA")) for path in sorted(folder.glob("*.png"))]


def colours_of(frame: RGBA) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in c) for c in frame[..., :3][frame[..., 3] > 0]}


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_clip(tmp_path_factory.mktemp("hibit") / "idle")


# --------------------------------------------------------------------------- hibit core

def test_kmeans_palette_recovers_flat_colours_and_is_deterministic() -> None:
    rng = np.random.default_rng(3)
    colours = np.array([(20, 30, 40), (200, 60, 50), (90, 180, 120), (240, 230, 200)], np.uint8)
    pixels = colours[rng.integers(0, 4, 5000)]
    first = fh.kmeans_palette(pixels, 4, seed=1)
    assert np.array_equal(first, fh.kmeans_palette(pixels, 4, seed=1))
    assert {tuple(c) for c in first.tolist()} == {tuple(c) for c in colours.tolist()}
    luma = first.astype(np.float32) @ fh.LUMA
    assert np.all(np.diff(luma) >= 0)                               # sorted dark -> light
    assert len(fh.kmeans_palette(pixels, 9, seed=1)) == 4             # never more colours than the image has


def test_kmeans_palette_refuses_no_pixels_and_bad_k() -> None:
    with pytest.raises(ValueError, match="no opaque pixels"):
        fh.kmeans_palette(np.zeros((0, 3), np.uint8), 4)
    with pytest.raises(ValueError, match="k must be"):
        fh.kmeans_palette(np.zeros((4, 3), np.uint8), 0)


def test_majority_downsample_votes_never_blends_and_cuts_low_coverage() -> None:
    sub = np.full((8, 16), -1, np.int32)
    sub[:, :8] = 0
    sub[:3, :8] = 1                       # 24 of 64 sub-pixels: the minority loses, no in-between colour appears
    sub[:2, 8:] = 2                       # 16 of 64 covered: under the 45% coverage cut, transparent
    out = fh.mode_downsample_blocks(sub, 8, 3)
    assert out.tolist() == [[0, -1]]
    sub[:4, 8:] = 2                       # 32 of 64: covered enough
    assert fh.mode_downsample_blocks(sub, 8, 3).tolist() == [[0, 2]]


def test_majority_hysteresis_keeps_a_close_previous_colour_and_a_thinning_edge() -> None:
    sub = np.zeros((8, 8), np.int32)
    sub[:, :4] = 1
    sub[0, 4] = 1                         # 33 vs 31: a near tie
    assert fh.mode_downsample_blocks(sub, 8, 2).tolist() == [[1]]
    assert fh.mode_downsample_blocks(sub, 8, 2, previous=np.array([[0]])).tolist() == [[0]]   # held
    edge = np.full((8, 8), -1, np.int32)
    edge[:5, :5] = 0                      # 25/64 = 39%: under 45%, but a cell that was opaque stays down to 33%
    assert fh.mode_downsample_blocks(edge, 8, 1).tolist() == [[-1]]
    assert fh.mode_downsample_blocks(edge, 8, 1, previous=np.array([[0]])).tolist() == [[0]]


def test_clean_isolated_merges_specks_keeps_eyes_and_drops_islands() -> None:
    palette = np.array([(60, 120, 200), (70, 128, 206), (15, 12, 25)], np.uint8)
    idx = np.zeros((7, 7), np.int32)
    idx[2, 2] = 1                         # a speck of a near colour: merged
    idx[4, 4] = 2                         # a dark eye: kept
    idx = np.pad(idx, 2, constant_values=-1)
    idx[0, 0] = 0                         # a 1 px island off the body: dropped
    out = fh.clean_isolated(idx, palette)
    assert out[4, 4] == 0 and out[6, 6] == 2 and out[0, 0] == -1


def test_auto_outline_colour_comes_from_the_image_and_is_never_the_studio_orange() -> None:
    blue = np.array([(40, 70, 150), (70, 120, 210), (150, 200, 250), (240, 200, 160)], np.uint8)
    colour = fh.auto_outline_color(blue, [500, 900, 300, 200])
    lab = fh.to_oklab(np.array(colour, np.uint8))
    assert abs(lab[0] - 0.22) < 0.02                                  # very dark
    hue = math.degrees(math.atan2(lab[2], lab[1])) % 360
    assert 200 <= hue <= 290, hue                                     # the sprite's dominant (blue) hue
    assert colour != STUDIO_ORANGE
    grey = np.array([(60, 60, 60), (128, 128, 128), (200, 200, 200)], np.uint8)
    cool = fh.to_oklab(np.array(fh.auto_outline_color(grey), np.uint8))
    assert cool[0] < 0.3 and math.hypot(cool[1], cool[2]) < 0.06      # no saturated colour: a cool near-black


def test_plate_crop_shade_maps_and_plate_pixelize() -> None:
    assert fh.plate_crop(1774, 887, 480, 270) == (98, 0, 1675, 887)
    assert fh.plate_crop(1000, 1000, 480, 270, y_frac=1.0) == (0, 438, 1000, 1000)
    palette = np.array([(10, 10, 20), (60, 60, 90), (130, 130, 170), (230, 230, 250)], np.uint8)
    dark, light = fh.shade_maps(palette)
    luma = palette.astype(np.float64) @ fh.LUMA.astype(np.float64)
    assert all(luma[dark[i]] < luma[i] or dark[i] == i for i in range(4))
    assert all(luma[light[i]] > luma[i] or light[i] == i for i in range(4))
    painting = np.zeros((90, 160, 3), np.uint8)
    painting[:45] = (230, 120, 110)
    painting[45:] = (40, 90, 80)
    painting[60:70, 40:60] = (240, 220, 90)
    idx, pal = fh.pixelize_plate(painting, 48, 27, colors=6, seed=2)
    assert idx.shape == (27, 48) and (idx >= 0).all() and len(pal) <= 6


def test_pixelize_rgba_outline_modes() -> None:
    still = flat_character()
    idx, pal, info = fh.pixelize_rgba(still, 40, colors=8)
    assert idx.shape[0] == 40 and info["outline"]["mode"] == "auto" and info["outline"]["index"] == len(pal) - 1
    ring = fh.outline_ring(np.where(idx == len(pal) - 1, -1, idx))
    assert ((idx == len(pal) - 1) == ring).all()                      # the outline is exactly the 1 px ring
    plain, plain_pal, plain_info = fh.pixelize_rgba(still, 40, colors=8, outline="none")
    assert plain_info["outline"] is None and plain_info["colors"] == len(plain_pal)
    fixed = fh.pixelize_rgba(still, 40, colors=8, outline="#123456")[2]
    assert fixed["outline"]["color"] == "#123456"
    with pytest.raises(ValueError, match="no opaque pixels"):
        fh.pixelize_rgba(np.zeros((8, 8, 4), np.uint8), 40)
    with pytest.raises(ValueError, match="too small"):
        fh.pixelize_rgba(still, 5)
    assert fh.render(plain, plain_pal)[..., 3].max() == 255


# --------------------------------------------------------------------------- finish_clip hibit

def test_hibit_finish_is_palette_exact_binary_with_an_image_outline(clip: Path, tmp_path: Path) -> None:
    summary = finish_clip(clip, tmp_path / "hibit", mode="hibit", target_height=40)
    assert summary["mode"] == "hibit" and summary["qa"]["alphaBinary"] is True
    pal = fp.read_palette(tmp_path / "hibit" / fc.PALETTE_FILE)
    assert "outline" in pal.names and len(pal) <= fhb.HIBIT_COLORS + 1
    outline = tuple(int(v) for v in pal.rgb[pal.names.index("outline")])
    assert outline != STUDIO_ORANGE and summary["qa"]["outlineColor"] == fh.hex_of(outline)
    allowed = {tuple(c) for c in pal.rgb.tolist()}
    frames = frames_of(tmp_path / "hibit" / "frames")
    for frame in frames:
        assert colours_of(frame) <= allowed
        assert set(np.unique(frame[..., 3]).tolist()) <= {0, 255}
        solid = frame[..., 3] > 0
        inner = solid & ~(np.pad(solid, 1)[2:, 1:-1] & np.pad(solid, 1)[:-2, 1:-1]
                          & np.pad(solid, 1)[1:-1, 2:] & np.pad(solid, 1)[1:-1, :-2])
        rim = {tuple(int(v) for v in c) for c in frame[..., :3][inner]}
        assert outline in rim                                         # the 1 px rim is the outline colour
    eye_like = {c for frame in frames for c in colours_of(frame)
                if c != outline and sum(abs(a - b) for a, b in zip(c, EYE, strict=True)) < 60}
    assert eye_like, "the 1-2 px dark eye must survive the majority vote and the lone-pixel cleanup"
    document = json.loads((tmp_path / "hibit" / fc.FINISH_FILE).read_text(encoding="utf-8"))
    assert document["hibit"]["supersample"] == 8 and document["hibit"]["coverage"] == fhb.HIBIT_COVERAGE
    assert document["engine"]["sampling"] == "nearest" and document["engine"]["pixelArt"] is True
    assert document["palette"]["outlineColor"] == fh.hex_of(outline)
    assert document["qa"]["method"].startswith("finish_frames hibit v1")


def test_hibit_second_clip_reuses_the_palette_and_a_fixed_outline_colour(clip: Path, tmp_path: Path) -> None:
    finish_clip(clip, tmp_path / "first", mode="hibit", target_height=40)
    first = fp.read_palette(tmp_path / "first" / fc.PALETTE_FILE)
    again = finish_clip(clip, tmp_path / "again", mode="hibit", target_height=40,
                        palette=tmp_path / "first" / fc.PALETTE_FILE)
    assert again["palette"].endswith(fc.PALETTE_FILE) and not (tmp_path / "again" / fc.PALETTE_FILE).exists()
    assert again["qa"]["outlineColor"] == fh.hex_of(first.rgb[first.names.index("outline")])
    fixed = finish_clip(clip, tmp_path / "fixed", mode="hibit", target_height=40, outline="#123456", colors=8)
    assert fixed["qa"]["outlineColor"] == "#123456" and fixed["paletteColors"] <= 9
    none = finish_clip(clip, tmp_path / "none", mode="hibit", target_height=40, outline="none")
    assert none["qa"]["outlinePx"] == 0
    with pytest.raises(fc.FinishError, match="outline colour is"):
        finish_clip(clip, tmp_path / "clash", mode="hibit", target_height=40, outline="#123456",
                    palette=tmp_path / "first" / fc.PALETTE_FILE)


def test_hibit_refuses_pixel_options_and_hd_refuses_coverage(clip: Path, tmp_path: Path) -> None:
    options: list[dict[str, Any]] = [{"downscale": "box"}, {"contrast": 1.2}, {"shade_gap": 0.04},
                                        {"colour_lock": "rest"}, {"reserve": ["#ff0000"]}]
    for option in options:
        with pytest.raises(fc.FinishError, match="pixel finish"):
            finish_clip(clip, tmp_path / "bad", mode="hibit", target_height=40, **option)
    with pytest.raises(fc.FinishError, match="hibit outline"):
        finish_clip(clip, tmp_path / "bad", mode="hibit", target_height=40, outline="orange-ish")
    with pytest.raises(fc.FinishError, match="coverage"):
        finish_clip(clip, tmp_path / "bad", mode="hibit", target_height=40, coverage=1.5)
    with pytest.raises(fc.FinishError, match="pixel finish"):
        finish_clip(clip, tmp_path / "bad", target_height=40, coverage=0.5)
    with pytest.raises(fc.FinishError, match="hibit finish"):
        finish_clip(clip, tmp_path / "bad", mode="pixel", target_height=40, coverage=0.5)
    assert not (tmp_path / "bad").exists()


def test_hibit_indexed_sheet_with_coverage(clip: Path, tmp_path: Path) -> None:
    """上游经命令行跑的那条（``hibit --outline auto --coverage 0.5 --indexed-sheet``），改成直接调库函数。"""
    summary = finish_clip(clip, tmp_path / "sheet", mode="hibit", target_height=36, outline="auto",
                          coverage=0.5, indexed_sheet=True)
    assert summary["mode"] == "hibit" and summary["indexedSheet"]
    assert (tmp_path / "sheet" / fc.SHEET_FILE).is_file()
