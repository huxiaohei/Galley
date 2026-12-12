"""视频抠成帧的抠图测试（galley.anim.clip 的 clean / process，B05-T2、T3、T6），用合成片段。

场景来自 tests/fixtures/anim/keys/make_key_fixtures.py 的确定性生成器。上游旧版（cfed170）的视频抠图和
clean 步骤原样抄在下面，作为 `matte="binary"` 的对照。基准测试（标记 bench，默认跳过）读 FORGE_BENCH_CLIP
（report v2 里的 Ryo 片段），复用 tests/benchmarks/keyer_bench.py 的边缘指标。
"""
from __future__ import annotations

import json
import math
import os
import statistics
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from galley.anim import clip
from galley.anim import matte as fm
from galley.anim import video as fa
from galley.core import files
from galley.image import raster
from tests.benchmarks import keyer_bench
from tests.fixtures.anim.keys import make_key_fixtures as fx
from tests.forge_testutils import assert_valid_contract, require_ffmpeg

SKILL = "video2dsprite"
MAGENTA, PURPLE = (255, 0, 255), (180, 60, 200)
U8 = NDArray[np.uint8]
Array = NDArray[Any]


# --------------------------------------------------------------------------- cfed170 oracle (verbatim)

_CFED170_MAGENTA = np.array([255, 0, 255], dtype=np.float32)


def _cfed170_near_magenta_mask(rgb: Array, dist: float = 55.0) -> Array:
    f = rgb.astype(np.float32)
    d = np.linalg.norm(f - _CFED170_MAGENTA, axis=2)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    pinkish = (r > 160) & (b > 160) & (g < 140) & ((r + b) / 2 - g > 40)
    mask: Array = (d <= dist) | pinkish
    return mask


def _cfed170_chroma_key_rgba(im: Image.Image, dist: float = 55.0, despill: float = 0.0) -> Image.Image:
    if not math.isfinite(despill) or not 0 <= despill <= 1:
        raise ValueError("despill must be between 0 and 1")
    rgba = im.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3]
    h, w = rgb.shape[:2]
    key = _cfed170_near_magenta_mask(rgb, dist=dist)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        if key[y, x]:
            visited[y, x] = True
            q.append((x, y))
    for x in range(w):
        for y in (0, h - 1):
            if key[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if key[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((x, y))
    while q:
        x, y = q.popleft()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx] and key[ny, nx]:
                visited[ny, nx] = True
                q.append((nx, ny))
    out = arr.copy()
    out[visited, 3] = 0
    adjacent = np.zeros_like(visited)
    adjacent[1:] |= visited[:-1]
    adjacent[:-1] |= visited[1:]
    adjacent[:, 1:] |= visited[:, :-1]
    adjacent[:, :-1] |= visited[:, 1:]
    channels = out[:, :, :3].astype(np.float32)
    spill = np.maximum(0, np.minimum(channels[:, :, 0], channels[:, :, 2]) - channels[:, :, 1])
    fringe = ~visited & adjacent & (out[:, :, 3] > 0) & (spill > 20)
    if despill and fringe.any():
        fr = out[fringe].astype(np.float32)
        amount = spill[fringe] * despill
        fr[:, 0] = np.clip(fr[:, 0] - amount, 0, 255)
        fr[:, 2] = np.clip(fr[:, 2] - amount, 0, 255)
        out[fringe] = fr.astype(np.uint8)
    out[out[:, :, 3] == 0, :3] = 0
    return Image.fromarray(out, "RGBA")


def _cfed170_clean_frames(raw_dir: Path, clean_dir: Path, dist: float = 55.0, key_mode: str = "auto",
                          despill: float = 0.0) -> list[Path]:
    clean_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for i, path in enumerate(sorted(raw_dir.glob("frame_*.png"))):
        rgba = Image.open(path).convert("RGBA")
        native_alpha = int(np.asarray(rgba.getchannel("A")).min()) < 255
        cleaned = rgba if key_mode == "none" or (key_mode == "auto" and native_alpha) \
            else _cfed170_chroma_key_rgba(rgba, dist=dist, despill=despill)
        out = clean_dir / f"clean_{i:04d}.png"
        cleaned.save(out)
        outs.append(out)
    return outs


# --------------------------------------------------------------------------- helpers

def write_raw(folder: Path, frames: list[Array]) -> Path:
    folder.mkdir(parents=True)
    for index, frame in enumerate(frames):
        Image.fromarray(np.asarray(frame)).save(folder / f"frame_{index:06d}.png")
    return folder


def load(path: Path) -> U8:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()


def clean_frame(folder: Path, index: int) -> U8:
    return load(folder / f"clean_{index:04d}.png")


def report_of(folder: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((folder / "matte-report.json").read_text(encoding="utf-8"))
    return report


def run_clean(raw: Path, out: Path, **options: Any) -> tuple[dict[str, Any], list[str]]:
    """Key ``raw`` into ``out`` with clip.clean; return the matte report written there and the warnings."""
    result = clip.clean(raw, out, clip.MatteOptions(**options))
    return report_of(out), result["warnings"]


def body_frames(count: int = 3, size: int = 96, key: tuple[int, int, int] = MAGENTA) -> list[Array]:
    """An outlined navy body on a flat key, one px further right each frame."""
    frames = []
    for index in range(count):
        rgb = np.empty((size, size, 3), np.uint8)
        rgb[...] = key
        rgb[16:size - 16, 20 + index:size - 30 + index] = fx.OUTLINE
        rgb[18:size - 18, 22 + index:size - 32 + index] = fx.NAVY
        frames.append(rgb)
    return frames


def flicker_frames(count: int = 8) -> list[Array]:
    """A static body whose 1 px rim alternates between two colours 18 apart (codec-like jitter).

    The dominance matte turns them into alpha 0.95 and 0.65: a flip every pair that hysteresis can hold.
    """
    frames = []
    for index in range(count):
        rgb = np.empty((48, 48, 3), np.uint8)
        rgb[...] = MAGENTA
        rgb[10:38, 10:38] = fx.NAVY
        rim = (100, 74, 100) if index % 2 == 0 else (118, 56, 118)
        rgb[9, 10:38] = rgb[38, 10:38] = rim
        rgb[10:38, 9] = rgb[10:38, 38] = rim
        frames.append(rgb)
    return frames


# --------------------------------------------------------------------------- B05-T2 matte modes

def test_ring_hole_keyed(tmp_path: Path) -> None:
    """report v2 P0-1 (16 of 145 Ryo frames shipped enclosed key holes): the default matte keys the hole."""
    scene = fx.enclosed_hole_ring()
    hole = scene["hole"]
    assert int(hole.sum()) >= 300
    raw = write_raw(tmp_path / "raw", [scene["rgb"], fx.chroma_420(scene["rgb"]), scene["rgb"]])
    report, _ = run_clean(raw, tmp_path / "soft")
    for index in range(3):
        assert clean_frame(tmp_path / "soft", index)[..., 3][hole].max() == 0
    assert report["enclosed_key_pockets"] == 0 and report["opaque_key_px"] == 0
    assert report["status"] == "needs-visual-review" and report["mode"] == "soft"
    # The cfed170 keyer (legacy switch) keeps the hole, and the residue QA says so.
    legacy, warnings = run_clean(raw, tmp_path / "binary", matte="binary", despill_mode="off")
    assert clean_frame(tmp_path / "binary", 0)[..., 3][hole].min() == 255
    assert legacy["enclosed_key_pockets"] == 3 and legacy["status"] == "fail"
    assert any("matte QA failed" in warning for warning in warnings)
    # The same keyer with pocket removal clears it.
    fixed, _ = run_clean(raw, tmp_path / "binary-pockets", matte="binary", pockets="remove")
    assert clean_frame(tmp_path / "binary-pockets", 0)[..., 3][hole].max() == 0
    assert fixed["pockets_removed"] == 3 and fixed["enclosed_key_pockets"] == 0


def test_residue_is_counted_before_despill(tmp_path: Path) -> None:
    """A kept key pocket neutralised by despill 'all' is opaque grey residue; QA still counts it."""
    raw = write_raw(tmp_path / "raw", [fx.enclosed_hole_ring()["rgb"]])
    report, _ = run_clean(raw, tmp_path / "out", matte="binary", despill_mode="all")
    assert report["despill_applied"] == "all" and report["frames"][0]["despill_px"] > 0
    assert report["opaque_key_px"] > 0 and report["enclosed_key_pockets"] == 1 and report["status"] == "fail"


def test_purple_costume_kept(tmp_path: Path) -> None:
    """report v2 P0-1 acceptance: a real purple costume (180, 60, 200) is never dug out.

    Pocket removal keeps it under any matte. The video soft matte keys light purples near magenta
    (A2 handoff section 8), so the run protects them with protect_colors and says so when it does not.
    """
    rgb, interior = fx.purple_material(purple=PURPLE)
    raw = write_raw(tmp_path / "raw", [rgb, rgb])
    protected, warnings = run_clean(raw, tmp_path / "protected", protect_colors=("#b43cc8",))
    keyed = clean_frame(tmp_path / "protected", 0)
    assert np.array_equal(keyed[..., :3][interior], rgb[interior]) and (keyed[..., 3][interior] == 255).all()
    assert protected["interior_despill"]["interior_despill"] is False and protected["protect"]["px"] > 0
    assert protected["status"] == "needs-visual-review" and warnings == []
    legacy, _ = run_clean(raw, tmp_path / "binary", matte="binary", pockets="remove", despill_mode="off")
    keyed = clean_frame(tmp_path / "binary", 0)
    assert legacy["pockets_removed"] == 0 and np.array_equal(keyed[..., :3][interior], rgb[interior])
    unprotected, warnings = run_clean(raw, tmp_path / "unprotected")
    assert any("owns key-coloured material" in warning for warning in warnings) and unprotected["status"] == "warn"
    master = np.zeros((96, 96, 4), np.uint8)
    master[8:88, 16:80] = (*fx.NAVY, 255)
    master[20:60, 16:44] = (*PURPLE, 255)
    Image.fromarray(master).save(tmp_path / "master.png")
    named, warnings = run_clean(raw, tmp_path / "named", reference=tmp_path / "master.png")
    assert named["design_colours_at_risk"][0]["from"] == "#b43cc8"
    assert any("#b43cc8 (1120 px)" in warning for warning in warnings)
    on_key = np.empty((96, 96, 3), np.uint8)  # the image-to-video input still: the master on the key
    on_key[...] = MAGENTA
    on_key[8:88, 16:80] = fx.OUTLINE
    on_key[10:86, 18:78] = fx.NAVY
    on_key[20:60, 22:44] = PURPLE
    Image.fromarray(on_key).save(tmp_path / "input.png")
    opaque, _ = run_clean(raw, tmp_path / "opaque-reference", reference=tmp_path / "input.png")
    assert opaque["design_colours_at_risk"][0]["from"] == "#b43cc8"
    assert opaque["interior_despill"]["reference_share"] > fm.KEY_MATERIAL_SHARE_MAX
    dark, interior_dark = fx.purple_material(purple=(120, 40, 140))
    raw_dark = write_raw(tmp_path / "raw-dark", [dark])
    run_clean(raw_dark, tmp_path / "dark")
    keyed = clean_frame(tmp_path / "dark", 0)
    assert np.array_equal(keyed[..., :3][interior_dark], dark[interior_dark])


def _binary_frames() -> list[Array]:
    sheet = fx.legacy_sheet(256, 2)
    native = np.zeros((128, 128, 4), np.uint8)
    native[16:112, 16:112] = fx.native_alpha(96)["rgba"]
    native[0:4, 0:128] = (200, 30, 220, 0)  # hidden RGB under alpha 0
    return [sheet[:128, :128, :3], sheet[128:, 128:, :3], fx.enclosed_hole_ring(128)["rgb"],
            fx.grok_jpeg_pink(128)["rgb"], native]


@pytest.mark.parametrize(("dist", "despill", "key_mode"),
                         [(55.0, 0.0, "auto"), (70.0, 0.5, "auto"), (55.0, 1.0, "magenta")])
def test_binary_matches_cfed170(tmp_path: Path, dist: float, despill: float, key_mode: str) -> None:
    """B05-T2: matte binary with despill_mode off is the cfed170 clean step, pixel for pixel.

    Output PNGs follow the I/O convention (RGB zeroed under alpha 0), which only touches the hidden
    colour of frames that keep their native alpha.
    """
    raw = write_raw(tmp_path / "raw", _binary_frames())
    oracle = _cfed170_clean_frames(raw, tmp_path / "oracle", dist, key_mode, despill)
    report, _ = run_clean(raw, tmp_path / "cli", matte="binary", despill_mode="off", dist=dist, despill=despill,
                          key_mode=key_mode)
    library = clip.clean_frames(raw, tmp_path / "library", dist, key_mode, despill)
    assert len(library) == len(oracle) == 5
    for index, expected_path in enumerate(oracle):
        expected = load(expected_path)
        expected[expected[..., 3] == 0, :3] = 0
        assert np.array_equal(clean_frame(tmp_path / "cli", index), expected), index
        assert np.array_equal(load(library[index]), expected), index
    assert report["pockets"] == "keep" and report["temporal"]["mode"] == "off"
    assert report["legacy"] == {"dist": dist, "despill": despill}
    assert report["passthrough_frames"] == ([4] if key_mode == "auto" else [])


def test_meta_matte_block_validates(tmp_path: Path) -> None:
    """A0 contract: matte-report.json is a video2dsprite.matte_report.v1 document and a QA envelope."""
    raw = write_raw(tmp_path / "raw", body_frames(3))
    report, _ = run_clean(raw, tmp_path / "out")
    assert_valid_contract(report, "video", "matte_report_v1", skill=SKILL)
    assert_valid_contract(report, "common", "qaEnvelope", skill=SKILL)
    assert all(isinstance(v, int) for v in report["key"]) and report["key"] == [255, 0, 255]
    assert set(report["params"]) == set(fm.KeyParams().to_dict())
    assert report["key_estimate"]["source"] == "border_median" and report["key_estimate"]["valid"]
    assert [ref["path"] for ref in report["inputs"]] == [f"../raw/frame_{i:06d}.png" for i in range(3)]
    for ref in report["outputs"]:
        assert files.sha256_file(tmp_path / "out" / ref["path"]) == ref["sha256"]
    assert report["tool"] == {"name": "video2dsprite.py clean", "version": clip.TOOL_VERSION}


def test_clean_is_deterministic(tmp_path: Path) -> None:
    """plan Appendix D: the same frames and options give the same bytes (frames and report)."""
    raw = write_raw(tmp_path / "raw", body_frames(3))
    run_clean(raw, tmp_path / "a")
    run_clean(raw, tmp_path / "b")
    for name in ["matte-report.json", "clean_0000.png", "clean_0001.png", "clean_0002.png"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


@pytest.mark.ffmpeg
def test_process_meta_matte_block_validates(tmp_path: Path) -> None:
    """pipeline-meta.json's matte block is the matte report (without the file lists) and validates."""
    require_ffmpeg()
    video = tmp_path / "clip.mp4"
    fa.encode_h264_loop(body_frames(6, size=64), video, "12/1", crf=12)
    clip.process(video, tmp_path / "work", sampling=clip.SampleOptions(frame_counts=(6,)))
    meta = json.loads((tmp_path / "work" / "pipeline-meta.json").read_text(encoding="utf-8"))
    assert_valid_contract(meta["matte"], "video", "matte_report_v1", skill=SKILL)
    assert meta["matte"]["report_file"] == "frames-clean/matte-report.json"
    assert "inputs" not in meta["matte"] and "outputs" not in meta["matte"]
    assert report_of(tmp_path / "work" / "frames-clean")["checks"] == meta["matte"]["checks"]


def test_green_key_detected_and_keyed(tmp_path: Path) -> None:
    """key auto finds a green backdrop on the border ring (Dusk keys per actor: magenta or green)."""
    frames = []
    for index in range(3):
        rgb = np.empty((96, 96, 3), np.int16)
        rgb[...] = (12, 230, 30)
        for channel in range(3):
            rgb[..., channel] += fx.hash_noise((96, 96), 3, seed=40 + 3 * index + channel)
        rgb[24:72, 24:72] = fx.OUTLINE
        rgb[26:70, 26:70] = fx.NAVY
        frames.append(np.clip(rgb, 0, 255).astype(np.uint8))
    report, _ = run_clean(write_raw(tmp_path / "raw", frames), tmp_path / "out")
    assert report["key_declared"] == "green" and np.abs(np.subtract(report["key"], (12, 230, 30))).max() <= 3
    assert report["key_estimate"]["detected"]["ring_share"]["green"] == 3.0
    keyed = clean_frame(tmp_path / "out", 1)
    assert keyed[0, 0, 3] == 0 and (keyed[30:66, 30:66, 3] == 255).all()
    assert report["opaque_key_px"] == 0 and report["status"] == "needs-visual-review"


def test_explicit_hex_key_used_as_given(tmp_path: Path) -> None:
    """#rrggbb is used as given: no border estimate (key_estimate null), every frame keyed with it."""
    raw = write_raw(tmp_path / "raw", body_frames(2, key=(202, 80, 177)))
    report, _ = run_clean(raw, tmp_path / "out", key="#CA50B1")
    assert report["key"] == [202, 80, 177] and report["key_estimate"] is None and report["key_request"] == "#ca50b1"
    assert clean_frame(tmp_path / "out", 0)[0, 0, 3] == 0


def test_native_alpha_frames_pass_through(tmp_path: Path) -> None:
    """key_mode auto keeps frames that already carry real transparency (VP9 alpha WebM)."""
    native = fx.native_alpha(64)["rgba"]
    report, _ = run_clean(write_raw(tmp_path / "raw", [native, native]), tmp_path / "out")
    assert np.array_equal(clean_frame(tmp_path / "out", 0), native)
    assert report["passthrough_frames"] == [0, 1] and report["temporal"]["active"] is False
    assert "native-alpha" in report["temporal"]["skipped"]
    none, _ = run_clean(write_raw(tmp_path / "raw-key", body_frames(2)), tmp_path / "none", key_mode="none")
    assert none["mode"] == "none" and clean_frame(tmp_path / "none", 0)[0, 0, 3] == 255


@pytest.mark.parametrize(("options", "message"), [
    ({"matte": "binary", "key": "green"}, "magenta keyer"),
    ({"dist": 60.0}, "--dist belongs to the cfed170 keyer"),
    ({"despill": 0.5}, "--despill belongs to the cfed170 keyer"),
    ({"matte": "dominance", "local_background": fm.LOCAL_BACKGROUND_RADIUS}, "--local-background belongs to the soft"),
    ({"matte": "dominance", "unmix": True}, "--unmix belongs to the soft matte"),
    ({"key_mode": "magenta", "key": "green"}, "old spelling"),
    ({"erode": 99}, "erode must be a whole number"),
    ({"protect_colors": ("#zzzzzz",)}, "unknown key"),
    ({"key": "pink"}, "unknown key"),
    ({"workers": -1}, "--workers"),
    ({"matte": "feathered"}, "matte must be one of"),
])
def test_matte_option_conflicts_are_errors(tmp_path: Path, options: dict[str, Any], message: str) -> None:
    """Contradictory or unknown keying options fail before any output exists."""
    raw = write_raw(tmp_path / "raw", body_frames(1))
    with pytest.raises(ValueError, match=message):
        clip.clean(raw, tmp_path / "out", clip.MatteOptions(**options))
    assert not (tmp_path / "out").exists()


def test_despill_modes_unmix_and_erode(tmp_path: Path) -> None:
    """despill_mode drives KeyParams.interior_despill (off also drops the colour band); erode shrinks alpha."""
    raw = write_raw(tmp_path / "raw", body_frames(2))
    auto, _ = run_clean(raw, tmp_path / "auto")
    assert auto["despill_applied"] == "all" and auto["params"]["interior_despill"] is True
    decision = auto["interior_despill"]
    assert decision["interior_despill"] is True and decision["sampled_from"] == "keyed frames"
    edge, _ = run_clean(raw, tmp_path / "edge", despill_mode="edge")
    assert edge["params"]["interior_despill"] is False and edge["params"]["r_c"] == 6
    off, _ = run_clean(raw, tmp_path / "off", despill_mode="off", unmix=False)
    assert off["params"]["r_c"] == 0 and off["params"]["unmix_from"] == 1.0 and off["unmix"] is False
    eroded, _ = run_clean(raw, tmp_path / "eroded", erode=1)
    plain, shrunk = clean_frame(tmp_path / "auto", 0)[..., 3], clean_frame(tmp_path / "eroded", 0)[..., 3]
    ys, xs = np.nonzero(plain)
    ys2, xs2 = np.nonzero(shrunk)
    assert (ys2.min(), xs2.min(), ys2.max(), xs2.max()) == (ys.min() + 1, xs.min() + 1, ys.max() - 1, xs.max() - 1)
    assert eroded["erode"] == 1
    dominance, _ = run_clean(raw, tmp_path / "dominance", matte="dominance", despill_mode="edge", despill_radius=2)
    assert dominance["despill_radius"] == 2 and "params" not in dominance and dominance["opaque_key_px"] == 0
    local, _ = run_clean(raw, tmp_path / "local", local_background=fm.LOCAL_BACKGROUND_RADIUS)
    assert local["local_background"] == fm.LOCAL_BACKGROUND_RADIUS


# --------------------------------------------------------------------------- B05-T3 temporal stability

def test_temporal_alpha_cuts_synthetic_flips_by_40_percent(tmp_path: Path) -> None:
    """report v2 P2-1: alpha hysteresis cuts flips per frame pair by at least 40% on a jittering rim."""
    raw = write_raw(tmp_path / "raw", flicker_frames())
    held, _ = run_clean(raw, tmp_path / "held", matte="dominance")
    temporal = held["temporal"]
    assert temporal["mode"] == "alpha" and temporal["requested"] == "auto" and temporal["active"]
    assert temporal["flips_before"] >= 100 and temporal["flips_after"] <= 0.6 * temporal["flips_before"]
    assert held["flips_per_frame_pair"] == temporal["flips_after"]
    raw_alpha = [clean_frame(tmp_path / "held", index)[..., 3] for index in range(8)]
    assert all(np.array_equal(a > 0, raw_alpha[0] > 0) for a in raw_alpha)  # never invents or drops coverage
    free, _ = run_clean(raw, tmp_path / "free", matte="dominance", temporal="off")
    assert free["temporal"]["mode"] == "off" and free["flips_per_frame_pair"] == temporal["flips_before"]
    assert {c["id"]: c["status"] for c in free["checks"]}["flips_per_frame_pair"] == "warn"


def test_streaming_hysteresis_matches_library() -> None:
    """The streaming hysteresis returns forge_matte.temporal_alpha_hysteresis's bytes (loop off)."""
    sequence = fx.noisy_static_sequence(frames=10, size=48)["alphas"]
    rng = np.random.default_rng(5)
    for alphas in ([np.floor(a * 255 + 0.5).astype(np.uint8) for a in sequence],
                   [rng.integers(0, 256, (24, 24), dtype=np.uint8) for _ in range(9)],
                   [np.where(rng.random((16, 16)) < 0.3, 0, rng.integers(90, 170, (16, 16))).astype(np.uint8)
                    for _ in range(7)]):
        expected = fm.temporal_alpha_hysteresis(alphas)
        stream = clip._LocalAlphaHysteresis()
        for frame, reference in zip(alphas, expected, strict=True):
            assert np.array_equal(stream.push(frame), reference)


def test_pair_flips_match_library() -> None:
    """_local_pair_flips with one motion mask per pair equals forge_matte.flip_count."""
    rng = np.random.default_rng(11)
    for _ in range(6):
        alphas = [rng.integers(0, 256, (20, 30), dtype=np.uint8) for _ in range(2)]
        raws = [rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)]
        raws.append(np.clip(raws[0].astype(np.int16) + rng.integers(-30, 31, (20, 30, 3)), 0, 255).astype(np.uint8))
        still = clip._local_still_mask(raws[0], raws[1])
        assert clip._local_pair_flips(alphas[0], alphas[1], still) == fm.flip_count(alphas, raw=raws)


@pytest.mark.ffmpeg
def test_trimmed_process_decides_despill_on_the_whole_clip(tmp_path: Path) -> None:
    """The clip-level despill rule samples the source clip, not the trimmed window (auto_interior_despill)."""
    require_ffmpeg()
    frames = []
    for index in range(24):
        rgb = np.empty((64, 64, 3), np.uint8)
        rgb[...] = MAGENTA
        rgb[8:56, 12:52] = fx.OUTLINE
        rgb[10:54, 14:50] = fx.NAVY
        if index < 4:
            rgb[20:44, 22:42] = PURPLE  # key-coloured material only at the start
        frames.append(rgb)
    video = tmp_path / "clip.mp4"
    fa.encode_h264_loop(frames, video, "12/1", crf=10)
    clip.process(video, tmp_path / "trim", duration=3 / 12, sampling=clip.SampleOptions(frame_counts=(3,)))
    decision = report_of(tmp_path / "trim" / "frames-clean")["interior_despill"]
    assert decision["sampled_from"] == "source clip" and decision["clip_sample_frames"][-1] == 23
    assert decision["interior_despill"] is True
    clip.clean(tmp_path / "trim" / "frames-raw", tmp_path / "window")
    window = report_of(tmp_path / "window")["interior_despill"]
    assert window["sampled_from"] == "keyed frames" and window["interior_despill"] is False


# --------------------------------------------------------------------------- B05-T6 matte profile and key plan

def _profile(**matte: Any) -> dict[str, Any]:
    return {"schema": "video2dsprite.character_profile.v1", "id": "traveler", "sourceSize": [96, 96],
            "sourceAnchor": [48, 80], "registration": {"scale": 1.0, "anchorMode": "feet"},
            "matte": {"mode": "soft", "key": "magenta", "erode": 1, "unmix": False, "despill": "edge", **matte},
            "clips": {"idle": {"padding": [0, 0, 0, 0], "sourceSize": [96, 96], "sourceAnchor": [48, 80]}}}


def test_profile_pins_settings(tmp_path: Path) -> None:
    """game-opus55 pixelate.py L472-477: a profile pins key, erode, unmix and despill; deviations warn."""
    profile = _profile(params={"r_c": 4})
    assert_valid_contract(profile, "video", "character_profile_v1", skill=SKILL)
    (tmp_path / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    still = body_frames(1)[0]  # static: an eroded silhouette that moves counts as flips (matte.md)
    raw = write_raw(tmp_path / "raw", [still, still])
    pinned, warnings = run_clean(raw, tmp_path / "pinned", profile=tmp_path / "profile.json")
    assert warnings == []
    assert (pinned["mode"], pinned["key_request"], pinned["erode"], pinned["unmix"], pinned["despill_mode"]) == \
        ("soft", "magenta", 1, False, "edge")
    assert pinned["params"]["r_c"] == 4 and pinned["params"]["unmix_from"] == 1.0
    assert pinned["params"]["interior_despill"] is False and pinned["despill_applied"] == "edge"
    assert pinned["profile"]["deviations"] == [] and pinned["profile"]["file"]["path"] == "../profile.json"
    assert pinned["profile"]["pinned"]["despill_mode"] == "edge"
    deviating, warnings = run_clean(raw, tmp_path / "deviating", profile=tmp_path / "profile.json",
                                    despill_mode="all", erode=1)
    assert warnings == ["--despill-mode all deviates from the matte profile (edge); this clip's matte will differ "
                        "from the character's other clips"]
    assert deviating["despill_mode"] == "all" and deviating["params"]["interior_despill"] is True
    assert deviating["profile"]["deviations"] == [{"option": "--despill-mode", "profile": "edge", "used": "all"}]
    assert deviating["status"] == "needs-visual-review"  # a deviation is reported, not a QA failure
    (tmp_path / "pinned-auto.json").write_text(json.dumps(_profile(despill="auto", params={"interior_despill": False})),
                                               encoding="utf-8")
    auto, _ = run_clean(raw, tmp_path / "auto", profile=tmp_path / "pinned-auto.json")
    assert auto["despill_applied"] == "edge" and auto["interior_despill"]["pinned_by_profile"] is False
    (tmp_path / "bad.json").write_text(json.dumps({**profile, "schema": "video2dsprite.registration_job.v1"}),
                                       encoding="utf-8")
    with pytest.raises(ValueError, match=r"character_profile\.v1"):
        clip.clean(raw, tmp_path / "bad", clip.MatteOptions(profile=tmp_path / "bad.json"))
    assert not (tmp_path / "bad").exists()


def test_profile_mode_rules(tmp_path: Path) -> None:
    """Profile params are soft-matte KeyParams; a binary profile cannot pin unmix."""
    (tmp_path / "binary.json").write_text(json.dumps(_profile(mode="binary", unmix=True)), encoding="utf-8")
    with pytest.raises(ValueError, match="--unmix belongs to the soft matte"):
        clip.matte_settings(clip.MatteOptions(profile=tmp_path / "binary.json"))
    (tmp_path / "params.json").write_text(json.dumps(_profile(params={"t_fg": 30.0, "bogus": 1})), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown KeyParams field"):
        clip.matte_settings(clip.MatteOptions(profile=tmp_path / "params.json"))


def _master(scarf: tuple[int, int, int] | None) -> U8:
    master = np.zeros((96, 96, 4), np.uint8)
    master[8:88, 16:80] = (*fx.NAVY, 255)
    if scarf is not None:
        master[20:60, 16:44] = (*scarf, 255)
    return master


def test_key_plan_rejects_magenta_for_pink_master(tmp_path: Path) -> None:
    """Dusk prepare-actors.py L18: a pink design rejects magenta; key-plan gives the key and the prompt sentence."""
    Image.fromarray(_master((230, 60, 140))).save(tmp_path / "pink.png")
    plan = clip.key_plan(tmp_path / "pink.png")
    assert plan["key"] == "green" and plan["status"] == "ok" and plan["warnings"] == []
    assert plan["process_key"] == "green" and {row["key"]: row["rejected"] for row in plan["candidates"]}["magenta"]
    assert "green (#00ff00)" in plan["background_sentence"] and "green-coloured light" in plan["background_sentence"]
    assert plan["master"]["path"] == "pink.png" and plan["design_colours_at_risk"] == []
    json.dumps(plan)  # the plan is plain JSON
    Image.fromarray(_master(None)).save(tmp_path / "navy.png")
    assert clip.key_plan(tmp_path / "navy.png")["key"] == "magenta"
    conflict = clip.key_plan(tmp_path / "pink.png", ["magenta"])
    assert conflict["status"] == "conflict" and "fights the master" in conflict["warnings"][0]
    with pytest.raises(ValueError, match="fights the master"):
        clip.key_plan(tmp_path / "pink.png", ["magenta"], strict=True)
    with pytest.raises(ValueError, match="candidates"):
        clip.key_plan(tmp_path / "pink.png", ["auto"])


def test_key_plan_names_design_colours_the_video_matte_would_key(tmp_path: Path) -> None:
    """With magenta forced, a purple master lists the colour to protect or recolour."""
    Image.fromarray(_master(PURPLE)).save(tmp_path / "purple.png")
    risky = clip.key_plan(tmp_path / "purple.png", ["magenta"])["design_colours_at_risk"]
    assert risky[0]["from"] == "#b43cc8" and risky[0]["px"] == 1120


# --------------------------------------------------------------------------- bench (opt-in)

@pytest.mark.bench
def test_bench_ryo_clip_default_matte(tmp_path: Path) -> None:
    """B05-T2/T3 bench on FORGE_BENCH_CLIP (the Ryo clip of report v2, 145 frames):
    fringe 0 and leak 0 on frames 57-87 (report v2 metrics), leak 0 and no enclosed pockets on all frames,
    at most 5.7 flips per frame pair, the soft keyer at most 0.8 s per 960^2 frame, and the whole keying
    pass (plan, decode, matte, pockets, hysteresis, QA, PNG write; default threads) at most 0.8 s per frame."""
    video = os.environ.get("FORGE_BENCH_CLIP")
    if not video:
        pytest.skip("set FORGE_BENCH_CLIP to the Ryo grok-native.mp4")
    require_ffmpeg()
    raw = tmp_path / "raw"
    frames = clip.extract_frames(Path(video), raw)
    reference = os.environ.get("FORGE_BENCH_REFERENCE")
    reference_pixels = load(Path(reference)) if reference else None
    started = time.perf_counter()
    report = clip.key_frames(raw, tmp_path / "clean", clip.MatteSettings(), reference=reference_pixels)
    pipeline_seconds = (time.perf_counter() - started) / len(frames)
    pocket_frames = [row["index"] for row in report["frames"] if row["enclosed_key_pockets"]]
    assert pocket_frames == [] and report["opaque_key_px"] == 0, pocket_frames
    rgb = {index: np.asarray(Image.open(path).convert("RGB")) for index, path in enumerate(frames)}
    keyed = {index: clean_frame(tmp_path / "clean", index) for index in rgb}
    leaks = [index for index in rgb
             if int((keyer_bench.RawFrame(rgb[index]).def_bg & (keyed[index][..., 3] > 38)).sum())]
    assert leaks == [], leaks  # alpha > 0.15 on definite backdrop, every frame
    window = range(57, 88)
    raws = {index: keyer_bench.RawFrame(rgb[index]) for index in window}
    rows = [keyer_bench.frame_metrics(raws[index], keyed[index], raster) for index in window]
    fringe = sum(row["spill_px8"] for row in rows)
    leak = sum(row["leak_px"] for row in rows)
    alphas = {index: keyed[index][..., 3].astype(np.float32) / 255.0 for index in window}
    flips = statistics.mean(keyer_bench.pair_flips(raws[a], raws[a + 1], alphas[a], alphas[a + 1])
                            for a in window[:-1])
    params = fm.KeyParams(**report["params"])
    seconds = []
    for index in list(window)[:6]:
        start = time.perf_counter()
        fm.soft_matte(rgb[index], params, np.asarray(report["frames"][index]["key"], np.float32))
        seconds.append(time.perf_counter() - start)
    keyer_seconds = statistics.median(seconds)
    summary = {"fringe": fringe, "leak": leak, "flips": round(flips, 3), "keyer_s": round(keyer_seconds, 3),
               "pipeline_s_per_frame": round(pipeline_seconds, 3), "decision": report["interior_despill"],
               "workers": clip.frame_workers(None, (rgb[0].shape[1], rgb[0].shape[0]), len(frames))}
    print(json.dumps(summary))
    assert fringe == 0 and leak == 0, summary
    assert flips <= 5.7, summary
    assert keyer_seconds <= 0.8, summary
    assert pipeline_seconds <= 0.8, summary  # B05-T2: the whole keying pass, default settings (threads)


# --------------------------------------------------------------------------- integration: keying-pass speed (exact)

class _FloatHysteresisOracle:
    """The B05 streaming hysteresis before integration (float32 planes), verbatim: the integer
    _LocalAlphaHysteresis must return its bytes."""

    def __init__(self, band: tuple[float, float] = (0.4, 0.6), max_step: float = 0.25) -> None:
        self.lo, self.hi = float(band[0]), float(band[1])
        self.max_step = math.floor(max_step * 255 + 1e-6) / 255
        self._previous: Array | None = None
        self._state: Array | None = None

    def push(self, alpha: Array) -> U8:
        source = np.asarray(alpha, np.uint8)
        plane = source.astype(np.float32) / np.float32(255.0)
        if self._previous is None or self._state is None:
            self._previous, self._state = plane, plane >= 0.5
            return source.copy()
        decided = np.where(plane >= self.hi, True, np.where(plane <= self.lo, False, self._state))
        held = np.clip(plane, self._previous - self.max_step, self._previous + self.max_step)
        result = np.where(decided == self._state, held, plane)
        result = np.where(plane == 0, 0.0, result).astype(np.float32)
        result = (np.floor(result * 255 + 0.5) / 255).astype(np.float32)
        self._previous, self._state = result, decided
        return np.floor(result * 255.0 + 0.5).astype(np.uint8)


def test_integer_hysteresis_equals_the_float_one_everywhere() -> None:
    """Every previous value, coverage state and new alpha (256 x 2 x 256): the integer filter equals the
    float32 one bit for bit, so the library equality of test_streaming_hysteresis_matches_library holds."""
    previous = np.repeat(np.arange(256, dtype=np.uint8), 512)
    state = np.tile(np.repeat(np.array([False, True]), 256), 256)
    alpha = np.tile(np.arange(256, dtype=np.uint8), 512)
    oracle, fast = _FloatHysteresisOracle(), clip._LocalAlphaHysteresis()
    oracle._previous = (previous.astype(np.float32) / np.float32(255.0))
    oracle._state = state.copy()
    fast._previous, fast._state = previous.astype(np.int16), state.copy()
    assert np.array_equal(oracle.push(alpha), fast.push(alpha))
    assert np.array_equal(oracle._state, fast._state)
    rng = np.random.default_rng(9)
    oracle, fast = _FloatHysteresisOracle(), clip._LocalAlphaHysteresis()
    base = rng.integers(0, 256, (40, 50)).astype(np.int16)
    for _ in range(30):
        noisy = np.clip(base + rng.integers(-90, 91, base.shape) * (rng.random(base.shape) < 0.4), 0, 255)
        frame = noisy.astype(np.uint8)
        frame[rng.random(base.shape) < 0.05] = 0
        assert np.array_equal(oracle.push(frame), fast.push(frame))


def test_crop_and_rim_helpers_equal_the_library() -> None:
    """matte_qa and pocket removal on the alpha > 0 crop, and flips counted on the alpha-change rim, give
    exactly the library's numbers and pixels (edge-touching, blank, noisy and pocketed frames)."""
    rng = np.random.default_rng(17)
    key = np.array([255, 0, 255], np.float32)
    frames = [np.zeros((9, 9, 4), np.uint8)]
    for _ in range(14):
        frame = np.zeros((40, 50, 4), np.uint8)
        y0, x0 = int(rng.integers(0, 12)), int(rng.integers(0, 15))
        frame[y0:rng.integers(20, 41), x0:rng.integers(30, 51)] = (*rng.integers(0, 256, 3), rng.integers(1, 256))
        frame[rng.integers(0, 40, 40), rng.integers(0, 50, 40)] = (250, 4, 251, 255)
        frame[20:26, 20:26] = (255, 0, 255, 255)
        frame[frame[..., 3] == 0] = 0
        frames.append(frame)
    for frame in frames:
        full, crop = fm.matte_qa(frame, key), clip._local_matte_qa(frame, key)
        assert dict(full.items()) == dict(crop.items())
        cleaned, count = fm.remove_enclosed_pockets(frame, key)
        fast, fast_count = clip._local_remove_pockets(frame, key)
        assert count == fast_count and np.array_equal(cleaned, fast)
    for _ in range(8):
        raws = [rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)]
        raws.append(np.clip(raws[0].astype(np.int16) + rng.integers(-30, 31, (20, 30, 3)), 0, 255).astype(np.uint8))
        alphas = [rng.integers(0, 256, (20, 30), dtype=np.uint8) for _ in range(4)]
        still = clip._local_still_mask(raws[0], raws[1])
        expected = (clip._local_pair_flips(alphas[0], alphas[1], still),
                    clip._local_pair_flips(alphas[2], alphas[3], still))
        assert clip._local_pair_flip_counts(raws[0], raws[1], alphas[0], alphas[1], alphas[2], alphas[3]) == expected


def test_threads_give_the_same_bytes(tmp_path: Path) -> None:
    """The keying pass decodes, estimates and mattes on threads; the frames and matte-report.json are the
    bytes of a one-thread run (soft and dominance, with hysteresis and pockets)."""
    frames = body_frames(6)
    for frame in frames[::2]:
        frame[40:46, 40:46] = MAGENTA  # an enclosed pocket the matte must remove
    raw = write_raw(tmp_path / "raw", frames)
    for matte in ("soft", "dominance"):
        one, _ = run_clean(raw, tmp_path / f"{matte}-1", matte=matte, workers=1)
        many, _ = run_clean(raw, tmp_path / f"{matte}-3", matte=matte, workers=3)
        assert one == many
        for index in range(len(frames)):
            assert (tmp_path / f"{matte}-1" / f"clean_{index:04d}.png").read_bytes() == \
                (tmp_path / f"{matte}-3" / f"clean_{index:04d}.png").read_bytes()
    assert clip.frame_workers(1, (960, 960), 145) == 1
    assert clip.frame_workers(None, (960, 960), 145) == min(clip.KEY_WORKERS_MAX, os.cpu_count() or 1)
    assert clip.frame_workers(8, (3840, 2160), 145) == 1  # 8.3 Mpx frames key one at a time
    assert clip.frame_workers(4, (960, 960), 2) == 2


def test_a_failing_frame_stops_the_threads_and_publishes_nothing(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """An error on one frame stops the keying threads before the stage is removed: no thread is left
    running, nothing is published and no stage folder remains."""
    raw = write_raw(tmp_path / "raw", body_frames(8))
    real = raster.save_png
    written: list[Path] = []

    def failing(image: Any, path: Path, **kwargs: Any) -> None:
        written.append(path)
        if len(written) == 3:
            raise OSError("disk full")
        real(image, path, **kwargs)

    monkeypatch.setattr(raster, "save_png", failing)
    with pytest.raises(OSError, match="disk full"):
        clip.clean(raw, tmp_path / "out", clip.MatteOptions(workers=3))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["raw"]
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("video2dsprite")]


# --------------------------------------------------------------------------- integration: key-plan (D33)

def _opaque_master(backdrop: tuple[int, int, int], scarf: tuple[int, int, int] = PURPLE) -> U8:
    master = np.empty((96, 96, 4), np.uint8)
    master[...] = (*backdrop, 255)
    master[8:88, 16:80] = (*fx.NAVY, 255)
    master[20:60, 16:44] = (*scarf, 255)
    return master


def test_key_plan_keys_an_opaque_master_first(tmp_path: Path) -> None:
    """D33: an opaque master is keyed on its own backdrop first (as clean with a reference keys an opaque
    reference), so its design colours at risk are listed and the backdrop never is."""
    Image.fromarray(_master(PURPLE)).save(tmp_path / "rgba.png")
    reference = clip.key_plan(tmp_path / "rgba.png", ["magenta"])["design_colours_at_risk"]
    assert reference[0]["from"] == "#b43cc8"
    for name, backdrop, method in (("on-magenta", MAGENTA, "soft matte (forge_matte.key_still)"),
                                   ("on-green", (0, 255, 0), "soft matte (forge_matte.key_still)"),
                                   ("on-white", (255, 255, 255), "backdrop distance")):
        Image.fromarray(_opaque_master(backdrop)).save(tmp_path / f"{name}.png")
        plan = clip.key_plan(tmp_path / f"{name}.png", ["magenta"])
        risky = {row["from"]: row["px"] for row in plan["design_colours_at_risk"]}
        assert plan["master_keying"]["method"] == method, plan["master_keying"]
        # the scarf touches the backdrop: keying un-mixes (soft) or trims (distance, 2 px) its outer column
        assert "#b43cc8" in risky and 0.9 * reference[0]["px"] <= risky["#b43cc8"] <= reference[0]["px"], risky
        assert "#ff00ff" not in risky and "#00ff00" not in risky and "note" not in plan
    noisy = np.random.default_rng(3).integers(0, 256, (64, 64, 4), dtype=np.uint8)
    noisy[..., 3] = 255
    Image.fromarray(noisy).save(tmp_path / "scene.png")
    plan = clip.key_plan(tmp_path / "scene.png")
    assert plan["design_colours_at_risk"] is None and "no uniform backdrop" in plan["note"]
