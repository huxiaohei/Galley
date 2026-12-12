"""视频抠成帧（galley.anim.clip）：对位、旧版抠图接口、预览时长、发布约定、体检、解帧和 process（B05）。

抠图本身的测试在 tests/anim/test_clip_matte.py。
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image, ImageSequence

from galley.anim import clip
from tests.forge_testutils import assert_valid_contract, require_ffmpeg

SKILL = "video2dsprite"
U8 = NDArray[np.uint8]


def frame(box: tuple[int, int, int, int] = (10, 10, 22, 28), color: tuple[int, int, int, int] = (40, 160, 210, 255),
          size: tuple[int, int] = (32, 32)) -> Image.Image:
    im = Image.new("RGBA", size)
    im.paste(color, box)
    return im


def bbox(im: Image.Image) -> tuple[int, int, int, int]:
    box = clip.content_bbox(im)
    assert box is not None
    return box


# --------------------------------------------------------------------------- registration and legacy keyer

def test_shared_scale_preserves_crouch_and_lift() -> None:
    originals = [frame(), frame((10, 18, 22, 28)), frame((10, 6, 22, 24))]
    output, info = clip.fixed_envelope(originals, 64, 48, 58, "feet")
    boxes = [bbox(im) for im in output]
    assert info["mode"] == "fixed-envelope"
    assert boxes[1][3] - boxes[1][1] < (boxes[0][3] - boxes[0][1]) * .75
    assert boxes[2][3] < boxes[0][3]


def test_rgba_alpha_not_squared_in_normalize_or_sheet(tmp_path: Path) -> None:
    original = frame(color=(20, 40, 60, 128))
    fixed, _ = clip.fixed_envelope([original], 32, 18, 28, "feet")
    info = clip.build_exports(fixed, tmp_path, "", 1)
    strip = Image.open(info["strip"]).convert("RGBA")
    assert strip.getchannel("A").getextrema()[1] == 128
    assert clip.normalize_sprite(original, 32, 18, 28).getchannel("A").getextrema()[1] == 128


def test_common_source_canvas_required() -> None:
    with pytest.raises(ValueError, match="one source canvas"):
        clip.fixed_envelope([frame(), frame(size=(40, 40))], 64, 48, 58, "feet")


def test_chroma_preserves_enclosed_costume_magenta() -> None:
    im = Image.new("RGBA", (32, 32), (255, 0, 255, 255))
    im.paste((20, 40, 60, 255), (8, 8, 24, 28))
    im.paste((255, 0, 255, 255), (12, 12, 20, 20))
    keyed = clip.chroma_key_rgba(im)
    corner = keyed.getpixel((0, 0))
    assert isinstance(corner, tuple) and corner[3] == 0
    assert keyed.getpixel((15, 15)) == (255, 0, 255, 255)


def test_native_alpha_preserved_and_stale_clean_frames_removed(tmp_path: Path) -> None:
    raw, cleaned = tmp_path / "raw", tmp_path / "clean"
    raw.mkdir()
    cleaned.mkdir()
    frame(color=(255, 0, 255, 128)).save(raw / "frame_0001.png")
    frame().save(cleaned / "clean_0099.png")
    paths = clip.clean_frames(raw, cleaned, despill=1)
    assert len(list(cleaned.glob("*.png"))) == 1
    assert Image.open(paths[0]).getpixel((15, 15)) == (255, 0, 255, 128)


def test_opt_in_despill_changes_only_boundary_rgb_preserving_alpha() -> None:
    im = Image.new("RGBA", (12, 12), (255, 0, 255, 255))
    # Dark violet is below key threshold, representative of compressed fringe.
    im.paste((120, 50, 130, 255), (3, 3, 9, 10))
    untouched = clip.chroma_key_rgba(im)
    corrected = clip.chroma_key_rgba(im, despill=.5)
    assert untouched.getpixel((3, 5)) == (120, 50, 130, 255)
    assert corrected.getpixel((3, 5)) == (85, 50, 95, 255)
    assert corrected.getpixel((5, 5)) == (120, 50, 130, 255)
    assert np.array_equal(np.asarray(corrected.getchannel("A")), np.asarray(untouched.getchannel("A")))
    with pytest.raises(ValueError):
        clip.chroma_key_rgba(im, despill=1.2)


def test_actual_count_and_specified_duration_reported(tmp_path: Path) -> None:
    cleaned = tmp_path / "clean"
    cleaned.mkdir()
    for i in range(3):
        frame().save(cleaned / f"clean_{i:04d}.png")
    meta = clip.sample_and_export(cleaned, tmp_path / "out", [8], duration=.6)
    assert meta["sets"][0]["count"] == 3
    assert meta["sets"][0]["requestedCount"] == 8
    assert meta["sets"][0]["gif_ms"] == 200


# --------------------------------------------------------------------------- helpers

KEY = (255, 0, 255)
NAVY, OUTLINE = (30, 40, 90), (20, 24, 32)


def subject_frames(count: int, size: int = 64, touch: tuple[int, ...] = ()) -> list[U8]:
    """Opaque RGB frames: an outlined navy body stepping 1 px right per frame on a magenta key.

    Frames listed in ``touch`` stretch the body to the right border (a cropped limb).
    """
    frames = []
    for index in range(count):
        rgb = np.empty((size, size, 3), np.uint8)
        rgb[...] = KEY
        x0, x1 = 16 + index % 4, 40 + index % 4
        if index in touch:
            x1 = size
        rgb[12:size - 12, x0:x1] = OUTLINE
        rgb[14:size - 14, x0 + 2:x1 - 2] = NAVY
        frames.append(rgb)
    return frames


def write_raw_frames(folder: Path, frames: list[U8]) -> Path:
    folder.mkdir(parents=True)
    for index, rgb in enumerate(frames):
        Image.fromarray(rgb).save(folder / f"frame_{index:06d}.png")
    return folder


def write_clip(path: Path, frames: list[U8], fps: int = 12, audio: bool = False) -> Path:
    """Encode RGB frames as H.264 yuv420p MP4 (optionally with an AAC sine track) with ffmpeg."""
    ffmpeg = require_ffmpeg()
    height, width = frames[0].shape[:2]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-shortest", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True,
                   capture_output=True, timeout=120)
    return path


def no_stage_left(parent: Path) -> bool:
    return not any(".stage-" in path.name for path in parent.iterdir())


def strings(document: Any) -> Iterator[str]:
    if isinstance(document, dict):
        for value in document.values():
            yield from strings(value)
    elif isinstance(document, list):
        for value in document:
            yield from strings(value)
    elif isinstance(document, str):
        yield document


# ----------------------------------------------------------------- publishing conventions

def test_clean_refuses_existing_output(tmp_path: Path) -> None:
    """plan Appendix D: an existing output directory is refused and left exactly as it was."""
    raw = write_raw_frames(tmp_path / "raw", subject_frames(3))
    out = tmp_path / "clean"
    out.mkdir()
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        clip.clean(raw, out)
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"] and no_stage_left(tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        clip.sample(raw, out)
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


def test_strict_matte_failure_publishes_nothing(tmp_path: Path) -> None:
    """plan Appendix D: strict refuses key residue; the binary keyer keeps an enclosed hole (report v2 P0-1)."""
    frames = subject_frames(3)
    for rgb in frames:
        rgb[24:36, 26:32] = KEY  # a key-coloured hole enclosed by the body
    raw = write_raw_frames(tmp_path / "raw", frames)
    out = tmp_path / "clean"
    with pytest.raises(ValueError, match="matte QA failed") as raised:
        clip.clean(raw, out, clip.MatteOptions(matte="binary", despill_mode="off", strict=True))
    assert "enclosed_key_pockets" in str(raised.value)
    assert not out.exists() and no_stage_left(tmp_path)
    # without strict the frames are published for review
    result = clip.clean(raw, out, clip.MatteOptions(matte="binary", despill_mode="off"))
    assert any(w.startswith("matte QA failed") for w in result["warnings"])
    assert result["status"] == "fail" and len(list(out.glob("clean_*.png"))) == 3


def test_clean_accepts_raw_named_frames(tmp_path: Path) -> None:
    """Live validation 2026-10-06: a folder of raw_*.png gave 'no raw frames'; frame_*.png still wins."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for index, rgb in enumerate(subject_frames(2)):
        Image.fromarray(rgb).save(raw / f"raw_{index:04d}.png")
    result = clip.clean(raw, tmp_path / "clean")
    assert result["frames"] == 2 and len(list((tmp_path / "clean").glob("clean_*.png"))) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(clip.FrameInputError, match=r"frame_\*\.png or raw_\*\.png"):
        clip.clean(empty, tmp_path / "c2")


def test_summary_names_output_and_metadata(tmp_path: Path) -> None:
    """The summary names the output and metadata paths (report v2 P1-7)."""
    raw = write_raw_frames(tmp_path / "raw", subject_frames(4))
    result = clip.clean(raw, tmp_path / "clean")
    assert Path(result["output"]) == (tmp_path / "clean").resolve()
    assert Path(result["metadata"]) == (tmp_path / "clean" / "matte-report.json").resolve()
    sampled = clip.sample(tmp_path / "clean", tmp_path / "sampled", clip.SampleOptions(frame_counts=(2, 4)))
    assert Path(sampled["metadata"]).is_file() and [s["count"] for s in sampled["sets"]] == [2, 4]


def test_sample_options_are_checked(tmp_path: Path) -> None:
    """Frame counts are whole numbers >= 1 and at least one is given; anchor and registration are known names."""
    for options, message in ((clip.SampleOptions(frame_counts=()), "at least one frame count"),
                             (clip.SampleOptions(frame_counts=(4, 0)), "frame count must be >= 1"),
                             (clip.SampleOptions(anchor="head"), "anchor must be one of"),
                             (clip.SampleOptions(registration="loose"), "registration must be one of")):
        with pytest.raises(ValueError, match=message):
            clip.sample(tmp_path, tmp_path / "out", options)
    assert not (tmp_path / "out").exists()


def test_sample_meta_paths_are_output_relative(tmp_path: Path) -> None:
    """MAP-24 style portability: pipeline-meta.json holds no absolute or staging paths."""
    raw = write_raw_frames(tmp_path / "raw", subject_frames(4))
    clip.clean(raw, tmp_path / "clean")
    out = tmp_path / "sampled"
    clip.sample(tmp_path / "clean", out, clip.SampleOptions(frame_counts=(4,)))
    meta = json.loads((out / "pipeline-meta.json").read_text(encoding="utf-8"))
    assert meta["clean_dir"] == "../clean" and meta["matte_report"]["path"] == "../clean/matte-report.json"
    for text in strings(meta):
        assert not Path(text).is_absolute() and "stage" not in text, text
    for path in [*meta["sets"][0]["sprites"], meta["sets"][0]["gif"], meta["sets"][0]["strip"]]:
        assert (out / path).is_file(), path
    assert "README.txt" in {p.name for p in out.iterdir()}


def soft_edged_frame(index: int) -> Image.Image:
    """A dark ellipse body with a faint bright rim (a soft key edge); RGB is already zero under alpha 0."""
    height, width = 128, 96
    pixels = np.zeros((height, width, 4), np.uint8)
    y, x = np.mgrid[:height, :width]
    cx, cy, rx, ry = 48 + index % 3, 64, 20, 44
    inside = (x - cx) ** 2 / rx ** 2 + (y - cy) ** 2 / ry ** 2 <= 1
    rim = ((x - cx) ** 2 / (rx + 3) ** 2 + (y - cy) ** 2 / (ry + 3) ** 2 <= 1) & ~inside
    pixels[inside] = (20, 24, 32, 255)
    pixels[rim] = (250, 240, 200, 24)
    return Image.fromarray(pixels, "RGBA")


def colour_under_alpha_0(image: Image.Image | Path) -> int:
    """How many fully transparent pixels still carry RGB."""
    if isinstance(image, Path):
        with Image.open(image) as opened:
            pixels = np.asarray(opened.convert("RGBA"))
    else:
        pixels = np.asarray(image.convert("RGBA"))
    return int(((pixels[..., 3] == 0) & pixels[..., :3].any(axis=2)).sum())


def test_sample_zeroes_rgb_under_alpha_0(tmp_path: Path) -> None:
    """r2-conventions finding 4: sample (and process, which calls it) wrote sprites, strips and grids with a plain
    Image.save after the LANCZOS resize, so alpha-0 pixels kept colour (6,2,1,0). Appendix D: RGB is zero there."""
    frames = [soft_edged_frame(index) for index in range(8)]
    fixed, _ = clip.fixed_envelope(frames, 128, 100, 118, "feet")
    assert sum(colour_under_alpha_0(sprite) for sprite in fixed) > 0  # the resize does leave colour behind
    cleaned = tmp_path / "clean"
    cleaned.mkdir()
    for index, image in enumerate(frames):
        image.save(cleaned / f"clean_{index:04d}.png")
    out = tmp_path / "sampled"
    clip.sample(cleaned, out, clip.SampleOptions(frame_counts=(4, 8)))
    written = {p.relative_to(out).as_posix(): colour_under_alpha_0(p) for p in sorted((out / "sprite").rglob("*.png"))}
    assert {"sprite/sprite_01.png", "sprite/x8/sprite_08.png", "sprite/x4/sprite_04.png", "sprite/run-strip-8.png",
            "sprite/run-grid-8.png", "sprite/run-strip-4.png", "sprite/run-grid-4.png"} <= set(written)
    assert written == dict.fromkeys(written, 0)


# --------------------------------------------------------------------------- B05-T7 preview timing

def test_preview_durations_sum_exactly(tmp_path: Path) -> None:
    """Dusk build-clips.py L8: per-frame GIF delays sum exactly to the requested preview length."""
    durations, nominal = clip.preview_durations(24, 2.0)
    assert sum(durations) == 2000 and set(durations) == {80, 90} and nominal == 83
    assert all(ms % 10 == 0 for ms in durations)  # GIF stores whole centiseconds
    assert clip.preview_durations(3, 0.6) == ([200, 200, 200], 200)
    assert clip.preview_durations(48) == ([20] * 48, 25)  # cfed170 asked for 25 ms; GIF stores 20
    with pytest.raises(ValueError, match="too short"):
        clip.preview_durations(24, 0.1)
    cleaned = tmp_path / "clean"
    cleaned.mkdir()
    for index in range(7):
        frame((4 + index, 10, 18 + index, 28)).save(cleaned / f"clean_{index:04d}.png")
    meta = clip.sample_and_export(cleaned, tmp_path / "out", [7], duration=1.0)
    entry = meta["sets"][0]
    assert sum(entry["gif_durations_ms"]) == 1000 and len(entry["gif_durations_ms"]) == 7
    with Image.open(tmp_path / "out" / entry["gif"]) as gif:
        stored = [page.info["duration"] for page in ImageSequence.Iterator(gif)]
    assert stored == entry["gif_durations_ms"] and sum(stored) == 1000


# --------------------------------------------------------------------------- B05-T5 triage

@pytest.mark.ffmpeg
def test_triage_flags_border_frames_and_audio(tmp_path: Path) -> None:
    """Dusk qa-review-raw.py L9-26, report v2 3.5: border-touching frames and the audio stream are reported."""
    video = write_clip(tmp_path / "clip.mp4", subject_frames(12, touch=(4, 5, 9)), audio=True)
    out = tmp_path / "triage"
    result = clip.triage(video, out)
    warning = " ".join(result["warnings"])
    assert "touches the border in 3 frame(s) (4, 5, 9)" in warning and "never pad" in warning
    report = json.loads((out / "raw-triage.json").read_text(encoding="utf-8"))
    assert_valid_contract(report, "video", "raw_triage_v1", skill=SKILL)
    assert report["borderTouchFrames"] == [4, 5, 9] and report["audioStreams"] == 1
    assert report["size"] == [64, 64] and report["fps"] == "12/1" and report["frames"] == 12
    assert report["border"]["touches"][0]["edges"] == {"right": 40}
    checks = {check["id"]: check["status"] for check in report["checks"]}
    assert checks == {"border_touch_frames": "warn", "audio_streams": "warn", "frame_count": "pass",
                      "key_drift": "pass"} and report["status"] == "warn"
    assert report["keyDrift"]["declared"] == "magenta" and report["keyDrift"]["distance"] < 10
    assert report["inputs"][0]["path"] == "../clip.mp4" and report["outputs"][0]["path"] == "triage-sheet.png"
    with Image.open(out / "triage-sheet.png") as sheet:
        assert sheet.mode == "RGB" and sheet.width > 4 * 64
    assert result["borderTouchFrames"] == 3 and result["audioStreams"] == 1 and Path(result["metadata"]).is_file()
    assert result["sheet"] == str((out / "triage-sheet.png").resolve())


@pytest.mark.ffmpeg
def test_triage_clean_clip_and_strict_refusal(tmp_path: Path) -> None:
    """A clean clip passes; strict publishes nothing when the subject touches the border."""
    clean_clip = write_clip(tmp_path / "clean.mp4", subject_frames(8))
    result = clip.triage(clean_clip, tmp_path / "ok")
    report = json.loads((tmp_path / "ok" / "raw-triage.json").read_text(encoding="utf-8"))
    assert report["borderTouchFrames"] == [] and report["audioStreams"] == 0
    assert report["status"] == "needs-visual-review" and result["warnings"] == []
    cropped = write_clip(tmp_path / "cropped.mp4", subject_frames(8, touch=(2,)))
    with pytest.raises(ValueError, match="nothing was published"):
        clip.triage(cropped, tmp_path / "strict", strict=True)
    assert not (tmp_path / "strict").exists() and no_stage_left(tmp_path)


# --------------------------------------------------------------------------- extraction and process

@pytest.mark.ffmpeg
def test_extract_names_frames_from_zero_and_trims_input_side(tmp_path: Path) -> None:
    """A5 BREAKING: 0-based frame_000000.png names and input-side [start, start + duration) trimming;
    an existing output directory is refused."""
    video = write_clip(tmp_path / "clip.mp4", subject_frames(8))
    whole = clip.extract(video, tmp_path / "all")
    assert whole["frames"] == 8 and whole["first"] == "frame_000000.png" and whole["last"] == "frame_000007.png"
    assert whole["metadata"] is None and Path(whole["output"]) == (tmp_path / "all").resolve()
    out = tmp_path / "frames"
    result = clip.extract(video, out, start=2 / 12, duration=3 / 12)
    assert sorted(p.name for p in out.iterdir()) == ["frame_000000.png", "frame_000001.png", "frame_000002.png"]
    assert result["frames"] == 3
    with pytest.raises(FileExistsError, match="already exists"):
        clip.extract(video, out)
    assert len(list(out.iterdir())) == 3


@pytest.mark.ffmpeg
def test_process_publishes_once_with_portable_meta(tmp_path: Path) -> None:
    """report v2 P1-7: process returns the metadata path and an output list; nothing absolute is stored."""
    video = write_clip(tmp_path / "clip.mp4", subject_frames(8), audio=True)
    out = tmp_path / "work"
    result = clip.process(video, out, sampling=clip.SampleOptions(frame_counts=(4, 8), playback_duration=0.5))
    assert Path(result["metadata"]) == (out / "pipeline-meta.json").resolve()
    assert set(result["outputs"]) == {"frames_raw", "frames_clean", "matte_report", "sprite", "readme"}
    assert all(Path(path).exists() for path in result["outputs"].values())
    assert result["frames"] == 8 and result["matte"]["mode"] == "soft"
    meta = json.loads((out / "pipeline-meta.json").read_text(encoding="utf-8"))
    for text in strings(meta):
        assert not Path(text).is_absolute() and "stage-" not in text, text
    assert meta["video"]["path"] == "../clip.mp4" and meta["probe"]["audio_streams"] == 1
    assert meta["extract"]["naming"].startswith("frame_000000.png") and meta["raw_frames"] == 8
    for entry in meta["sets"]:
        assert sum(entry["gif_durations_ms"]) == 500 and len(entry["gif_durations_ms"]) == entry["count"]
    assert sorted(p.name for p in (out / "frames-raw").iterdir())[0] == "frame_000000.png"
    with pytest.raises(FileExistsError, match="already exists"):
        clip.process(video, out)


@pytest.mark.ffmpeg
def test_process_strict_failure_publishes_nothing(tmp_path: Path) -> None:
    """plan Appendix D: a strict matte QA failure leaves no output directory and no stage behind."""
    frames = subject_frames(4)
    for rgb in frames:
        rgb[24:36, 26:32] = KEY
    video = write_clip(tmp_path / "clip.mp4", frames)
    out = tmp_path / "work"
    with pytest.raises(ValueError, match="nothing was published"):
        clip.process(video, out, matte=clip.MatteOptions(matte="binary", despill_mode="off", strict=True),
                     sampling=clip.SampleOptions(frame_counts=(4,)))
    assert not out.exists() and no_stage_left(tmp_path)
