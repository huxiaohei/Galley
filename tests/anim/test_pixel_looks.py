"""galley.anim.finish.pixel_looks：1x 像素 sprite 从图生视频做出的动作。

视频是合成的（forge_pixel_fixtures）：任务自己的输入图，sprite 按整格挪动，再编码成 H.264，所以读回来的帧带着
压缩噪声、落在已知的格子上。要跑 ffmpeg 的测试带 ffmpeg 标记。

上游：video2dsprite/tests/test_pixel_motion.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from galley.anim import video as av
from galley.anim.finish import pixel_looks as motion
from galley.anim.finish.pixel_looks import FinishOptions, MotionError
from tests.forge_pixel_fixtures import (
    COLOURS,
    HEAD_ROWS,
    LINE,
    RGBA,
    on_canvas,
    toy_sprite,
    video_frame,
    walk_frames,
    with_arm,
    with_blade,
)
from tests.forge_testutils import require_ffmpeg

CANVAS = (640, 360)
MINE = (4, 3)             # cells of room this test draws its poses in


def rgba(path: Path) -> RGBA:
    return np.asarray(Image.open(path).convert("RGBA"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def pose(number: int, size: tuple[int, int], at: tuple[int, int]) -> RGBA:
    """One of four poses of the toy sprite on a canvas: at rest, one cell up, and both with an arm held out."""
    sprite = toy_sprite()
    up = number in (1, 3)
    canvas = on_canvas(sprite, size, (at[0], at[1] - 1 if up else at[1]))
    return with_arm(canvas, (at[0] + 12, at[1] + (10 if up else 11))) if number >= 2 else canvas


def finish(folder: Path, out: Path, name: str = "x", **options: Any) -> dict[str, Any]:
    return motion.finish_motion(folder, out, name=name, options=FinishOptions(**options))


def test_fitting_scale_takes_the_largest_scale_whose_room_fits() -> None:
    job = {"referenceCanvas": [1280, 720], "margin": 20.0, "sourceSize": [24, 52], "sourceAnchor": [12.0, 52.0],
           "referenceRoot": [640.0, 620.0], "padding": [5, 9, 5, 3], "referenceScale": 10}
    assert motion.fitting_scale(job) == 9          # the 52 + 9 cells above the root must fit its 600 px
    assert motion.fitting_scale({**job, "padding": [0, 0, 0, 0]}) == 10


def test_action_room_leaves_half_the_height_above_with_the_feet_low() -> None:
    job = {"referenceCanvas": [1280, 720], "margin": 20.0, "sourceSize": [60, 57], "sourceAnchor": [27.5, 57.0],
           "referenceRoot": [640.5, 620.0], "padding": [13, 10, 13, 3], "referenceScale": 9}
    room = motion.action_room(job)                   # at 9 a raised blade left the picture: 11 cells were free above
    assert room is not None
    assert room["scale"] == 7 and room["above"] >= 0.5 * 57 and room["root"][1] > 620       # the feet go down
    assert room["padding"][3] == 3 and min(room["padding"][0], room["padding"][2]) >= 30      # all the canvas holds
    big = {**job, "sourceSize": [111, 108], "sourceAnchor": [55.5, 108.0], "padding": [24, 19, 24, 6],
           "referenceScale": 5}
    tall = motion.action_room(big)                   # half its height would need cells of 4 px: 5 px, with what fits
    assert tall is not None
    assert tall["scale"] == motion.SMALL_CELL and 0.18 * 108 <= tall["above"] < 0.5 * 108
    assert motion.action_room({**job, "sourceSize": [600, 340], "sourceAnchor": [300.0, 340.0]}) is None


def test_loop_lengths_give_an_idle_one_second_at_least() -> None:
    assert motion.loop_lengths("idle", 24.0) == (24, 48) and motion.loop_lengths("idle_breathe", 30.0) == (30, 60)
    assert motion.loop_lengths("walk", 24.0) == (10, 46) and motion.loop_lengths(None, 24.0) == (10, 46)
    assert motion.loop_lengths("idle", 24.0, 12, None) == (12, 46)
    assert motion.loop_lengths("idle", 24.0, None, 30) == (24, 30)


def test_steer_picks_leaves_cut_and_blurred_frames_and_ends_nearest_the_stance() -> None:
    sprite = toy_sprite()
    size, at = (24, 30), (4, 3)
    rest = on_canvas(sprite, size, at)
    held = with_arm(rest, (at[0] + 12, at[1] + 11))                       # the clip stops on the strike for a while
    frames = ([rest] * 8 + [with_arm(rest, (at[0] + 12, at[1] + 6 + i % 6)) for i in range(14)] + [held] * 4
              + [rest] * 4)
    faults = {12: (True, 5), 13: (True, 5), 17: (False, 30), 18: (False, 2)}           # 12, 13 cut off; 17 blurred
    record = {"frames": [{"cells": 100, "notFlat": faults.get(i, (False, 5))[1],
                          "touchesEdge": faults.get(i, (False, 5))[0]} for i in range(len(frames))]}
    picks, moved = motion.steer_picks([7, 12, 17, 22], record, frames, keep_last=False)
    assert picks == [7, 11, 18, 26] and [m["why"] for m in moved] == ["cut off", "sharper", "nearer the stance"]
    # a named end stays
    assert motion.steer_picks([7, 12, 17, 22], record, frames, keep_last=True)[0] == [7, 11, 18, 22]


def shimmering_idle(sprite: RGBA, size: tuple[int, int], at: tuple[int, int], count: int,
                    every: int = 1) -> list[RGBA]:
    """An idle's drawings: an arm beside the body that swings, and a body whose colours shimmer from drawing to
    drawing."""
    drawings = []
    for n in range(count):
        drawing = with_arm(on_canvas(sprite, size, at), (at[0] + 14, at[1] + 10 + (n // every) % 2))
        inside = drawing[at[1] + 10:at[1] + 16, at[0] + 4:at[0] + 11]
        inside[(np.indices(inside.shape[:2]).sum(axis=0) + n) % 3 == 0, :3] = COLOURS[n % len(COLOURS)]
        drawings.append(drawing)
    return drawings


def test_body_lock_stills_an_idles_body_and_leaves_what_moves() -> None:
    sprite = toy_sprite()
    size, at = (24, 30), (4, 3)
    head = np.zeros(sprite.shape[:2], dtype=bool)
    head[:HEAD_ROWS] = sprite[:HEAD_ROWS, :, 3] > 0
    drawings = shimmering_idle(sprite, size, at, 8)
    body = motion.still_body(drawings, sprite, at, head)
    assert not body[:HEAD_ROWS].any() and body[10:16, 4:11].all() and not body[9:16, 12:14].any()   # not near the arm
    for drawing in drawings:
        arm = drawing[at[1] + 10:at[1] + 15, at[0] + 14:at[0] + 16].copy()
        assert motion.lock_body(drawing, sprite, at, body)["locked"]
        view = drawing[at[1]:at[1] + 24, at[0]:at[0] + 16]
        assert (view[body] == sprite[body]).all()                                  # the body stands still
        assert (drawing[at[1] + 10:at[1] + 15, at[0] + 14:at[0] + 16] == arm).all()  # the arm is as it was drawn
    bob = np.roll(shimmering_idle(sprite, size, at, 1)[0], -1, axis=0)             # the whole figure one cell up: a bob
    assert motion.figure_offset(bob, sprite, at) == (0, -1)
    assert motion.lock_body(bob, sprite, at, body)["offset"] == [0, -1]            # the lock goes up with it
    view = bob[at[1] - 1:at[1] + 23, at[0]:at[0] + 16]
    assert (view[body] == sprite[body]).all() and not bob[at[1] + 23, at[0]:at[0] + 16, 3].any()     # still one cell up
    assert motion.figure_offset(drawings[0], sprite, at) == (0, 0)                 # an arm that swings is no bob


def test_own_colours_only_says_when_the_residue_gate_counts_the_sprites_own_colours() -> None:
    purplish = toy_sprite()
    purplish[(purplish[..., :3] == np.asarray(LINE)).all(axis=2) & (purplish[..., 3] > 0), :3] = (123, 96, 118)
    drawing = on_canvas(purplish, (24, 30), (4, 3))
    mine = motion.own_colours_only([drawing], purplish, None, "magenta")
    assert mine == {"ownColoursOnly": True, "leaningColours": 1, "gateOverridden": False}
    stray = drawing.copy()
    stray[8, 9] = (250, 0, 250, 255)                                                # key left on the figure
    assert motion.own_colours_only([stray], purplish, None, "magenta")["ownColoursOnly"] is False


def test_default_room_is_the_actions_room_or_a_share_of_the_sprite_inside_the_canvas() -> None:
    job = {"referenceScale": 12, "referenceOffset": [478, 116], "sourceSize": [24, 42],
           "workRegion": [478, 116, 766, 620]}
    assert motion.room_limits(job, (1280, 720)) == (39, 9, 41, 7)
    # the sprite's larger side, half its height (as
    assert motion.default_room(job, (1280, 720)) == (39, 9, 41, 6)
    wide = {**job, "workRegion": [100, 20, 1200, 700]}                     # far as the canvas goes), a little below
    assert motion.default_room(wide, (1280, 720)) == (39, 9, 41, 7)       # a larger work region wins where it is larger
    small = {**job, "sourceSize": [10, 12], "workRegion": [478, 116, 598, 260]}
    assert motion.default_room(small, (1280, 720)) == (12, 6, 12, 2)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A prepared job, the clip a video model would give back for it, and the frames read from it."""
    require_ffmpeg()
    root = tmp_path_factory.mktemp("pixel-motion")
    sprite = toy_sprite()
    Image.fromarray(sprite, "RGBA").save(root / "hero.png")
    job_dir = root / "job"
    prepared = motion.prepare_sprite(root / "hero.png", job_dir, action="walk", canvas=CANVAS, subject="a toy knight",
                                     facing="front", extra="The legs step in turn.")
    job = read_json(job_dir / "registration_job.json")
    scale, (ox, oy) = job["referenceScale"], job["referenceOffset"]
    size = (16 + 2 * MINE[0], 24 + 2 * MINE[1])
    corner = (ox - MINE[0] * scale, oy - MINE[1] * scale)
    key = (int(rgba(job_dir / "input.png")[0, 0, 0]), int(rgba(job_dir / "input.png")[0, 0, 1]),
           int(rgba(job_dir / "input.png")[0, 0, 2]))
    order = [0] * 6 + [(i // 3) % 4 for i in range(60)] + [0] * 6
    frames = [video_frame(pose(n, size, MINE), scale, corner, CANVAS, key) for n in range(4)]
    assert (frames[0] == rgba(job_dir / "input.png")).all()                  # the clip starts on the job's own picture
    av.encode_h264_loop([frames[n] for n in order], root / "clip.mp4", "24/1", crf=10)
    read = motion.read_clip(root / "clip.mp4", job_dir, root / "frames")
    return {"root": root, "job": job, "prepared": prepared, "order": order, "read": read}


@pytest.mark.ffmpeg
def test_prepare_adds_the_pixel_paragraph_and_keeps_a_whole_scale(clip: dict[str, Any]) -> None:
    job, prepared = clip["job"], clip["prepared"]
    assert job["pixelArt"] is True and isinstance(job["referenceScale"], int)
    assert prepared["scale"] == job["referenceScale"]
    prompt = Path(prepared["prompt"]).read_text(encoding="utf-8")
    assert motion.PIXEL_PARAGRAPH + " The legs step in turn." in prompt and "a toy knight" in prompt
    assert prepared["scaleLowered"] is None and prepared["warnings"] == []
    with pytest.raises(MotionError, match="exists already"):
        motion.prepare_sprite(clip["root"] / "hero.png", clip["root"] / "job", action="walk")


@pytest.mark.ffmpeg
def test_frames_puts_every_frame_back_on_the_sprites_grid_and_palette(clip: dict[str, Any]) -> None:
    read, root = clip["read"], clip["root"]
    assert read["frames"] == 72 and read["fps"] == "24/1" and read["firstFrameDiffers"] == 0 and read["warnings"] == []
    assert read["cycle"]["period"] == 12 and read["cycle"]["closure"] == 0
    assert read["output"] == str((root / "frames").resolve())                      # the published folder, not the stage
    record = read_json(root / "frames" / "frames.json")
    assert record["schema"] == motion.FRAMES_SCHEMA and record["lattice"].startswith("the first frame")
    assert record["sprite"]["colours"] == 7 and record["framesTouchingEdge"] == [] and len(record["frames"]) == 72
    size, at = tuple(record["canvas"]), tuple(record["spriteAt"])
    assert (rgba(root / "frames" / "sprite.png") == toy_sprite()).all()
    for index, number in enumerate(clip["order"]):
        assert (rgba(root / "frames" / "frames" / f"frame_{index:03d}.png") == pose(number, size, at)).all(), index
    assert max(r["notFlat"] for r in record["frames"]) == 0 and (root / "frames" / "frames-sheet.png").is_file()


@pytest.mark.ffmpeg
def test_frames_reads_a_clip_whose_lattice_lies_a_little_before_the_jobs_where_the_sprite_is(tmp_path: Path) -> None:
    require_ffmpeg()
    sprite = toy_sprite()
    Image.fromarray(sprite, "RGBA").save(tmp_path / "hero.png")
    motion.prepare_sprite(tmp_path / "hero.png", tmp_path / "job", action="walk", canvas=CANVAS, scale=8,
                          subject="a toy knight")
    job = read_json(tmp_path / "job" / "registration_job.json")
    scale, (ox, oy) = job["referenceScale"], job["referenceOffset"]
    size = (16 + 2 * MINE[0], 24 + 2 * MINE[1])
    first = rgba(tmp_path / "job" / "input.png")[0, 0]
    key = (int(first[0]), int(first[1]), int(first[2]))
    # the model drew everything 3 px up and to the left
    corner = (ox - MINE[0] * scale - 3, oy - MINE[1] * scale - 3)
    frames = [video_frame(pose(n, size, MINE), scale, corner, CANVAS, key)
              for n in (0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0)]
    av.encode_h264_loop(frames, tmp_path / "clip.mp4", "24/1", crf=10)
    read = motion.read_clip(tmp_path / "clip.mp4", tmp_path / "job", tmp_path / "frames")
    assert scale == 8 and read["firstFrameDiffers"] == 0 and read["warnings"] == []
    record = read_json(tmp_path / "frames" / "frames.json")
    assert all(-8 < v < 0 for v in record["frames"][0]["shift"])                 # a shift backwards, not 5 px forward
    at = tuple(record["spriteAt"])
    assert (rgba(tmp_path / "frames" / "frames" / "frame_000.png") == pose(0, tuple(record["canvas"]), at)).all()
    assert (rgba(tmp_path / "frames" / "frames" / "frame_007.png") == pose(2, tuple(record["canvas"]), at)).all()


@pytest.mark.ffmpeg
def test_finish_picks_one_cycle_cleans_it_and_packages_it(clip: dict[str, Any]) -> None:
    root = clip["root"]
    out = root / "walk"
    done = finish(root / "frames", out, "toy_walk", count=4, ms=100, closed_outline=True, head_rows=HEAD_ROWS)
    assert done["frames"] == 4 and done["loopPolicy"] == "cycle" and done["durationsMs"] == [100] * 4
    assert done["picked"]["mode"] == "cycle" and done["picked"]["period"] == 12 and done["headLocked"] == [True] * 4
    assert done["package"] == str(out.resolve() / "package")
    record = read_json(root / "frames" / "frames.json")
    info = read_json(out / "motion.json")
    x0, y0, x1, y1 = info["trimmedTo"]
    size, at = tuple(record["canvas"]), tuple(record["spriteAt"])
    # the drawings and one cell around them
    assert info["frameSize"] == [x1 - x0, y1 - y0] == [16 + 2, 24 + 1 + 2]
    assert info["anchor"] == [record["anchor"][0] - x0, record["anchor"][1] - y0]
    drawn = [rgba(out / "clean" / f"frame_{n:03d}.png") for n in range(4)]
    for picture, index in zip(drawn, done["videoFrames"], strict=True):
        assert (picture == pose(clip["order"][index], size, at)[y0:y1, x0:x1]).all()
    assert len({picture.tobytes() for picture in drawn}) == 4                        # one drawing of each pose
    strip = rgba(out / "strip.png")
    assert strip.shape[:2] == (y1 - y0, 4 * (x1 - x0)) and (strip[:, :x1 - x0] == drawn[0]).all()
    selection = read_json(out / "selection.json")
    assert selection["schema"] == "forge-frame-selection/v2" and selection["sourceIndices"] == [0, 1, 2, 3]
    assert selection["durations_ms"] == [100] * 4 and selection["loopPolicy"] == "cycle" and selection["events"] == []
    manifest = read_json(out / "package" / "animation.json")
    assert manifest["frameCount"] == 4 and manifest["durationsMs"] == [100] * 4
    assert manifest["sourceSize"] == info["frameSize"]
    assert manifest["sourceAnchor"] == info["anchor"] and (out / "review.png").is_file()
    with pytest.raises(MotionError, match="exists already"):
        finish(root / "frames", out, "toy_walk")


@pytest.mark.ffmpeg
def test_finish_takes_named_frames_with_events_mirrored_and_untrimmed(clip: dict[str, Any]) -> None:
    root = clip["root"]
    out = root / "hit"
    done = finish(root / "frames", out, "toy_hit", pick=[6, 9, 12], ms_list=[60, 90, 150], events=[("hit", 60)],
                  loop="oneshot", flip=True, trim=False, package=False)
    record = read_json(root / "frames" / "frames.json")
    size, at = tuple(record["canvas"]), tuple(record["spriteAt"])
    assert done["videoFrames"] == [6, 9, 12] and done["loopPolicy"] == "oneshot" and done["package"] is None
    assert done["frameSize"] == list(size) and done["anchor"] == [size[0] - record["anchor"][0], record["anchor"][1]]
    for n, index in enumerate(done["videoFrames"]):
        assert (rgba(out / "clean" / f"frame_{n:03d}.png") == pose(clip["order"][index], size, at)[:, ::-1]).all()
    selection = read_json(out / "selection.json")
    assert selection["events"] == [{"name": "hit", "atMs": 60}] and selection["durations_ms"] == [60, 90, 150]
    assert not (out / "package").exists()
    action = finish(root / "frames", root / "step", "toy_step", mode="action", first=6, last=18, count=3, total_ms=250,
                    package=False)
    assert action["picked"]["mode"] == "action" and action["videoFrames"][0] == 6 and action["videoFrames"][-1] == 18
    assert action["durationsMs"] == [83, 84, 83] and action["loopPolicy"] == "cycle"       # walk is a loop action


@pytest.mark.ffmpeg
def test_finish_takes_a_neighbour_when_a_drawings_head_cannot_be_locked(clip: dict[str, Any], tmp_path: Path) -> None:
    root = clip["root"]
    spoiled = tmp_path / "frames"
    shutil.copytree(root / "frames", spoiled)
    record = read_json(spoiled / "frames.json")
    (x, y), bad = record["spriteAt"], 13                          # the cycle's second drawing: its face boils away
    frame = rgba(spoiled / "frames" / f"frame_{bad:03d}.png").copy()
    head = frame[y:y + HEAD_ROWS, x:x + 16]
    head[head[..., 3] > 0] = (238, 208, 96, 255)
    Image.fromarray(frame, "RGBA").save(spoiled / "frames" / f"frame_{bad:03d}.png")
    done = finish(spoiled, tmp_path / "walk", "toy_walk", count=4, closed_outline=True, head_rows=HEAD_ROWS,
                  package=False)
    assert done["videoFrames"] == [10, 14, 16, 19] and done["headLocked"] == [True] * 4
    info = read_json(tmp_path / "walk" / "motion.json")
    assert info["clean"][1]["insteadOf"] == bad and "insteadOf" not in info["clean"][0]
    named = finish(spoiled, tmp_path / "named", "toy_named", pick=[10, 13, 16, 19], head_rows=HEAD_ROWS, package=False)
    assert named["videoFrames"] == [10, 13, 16, 19] and named["headLocked"] == [True, False, True, True]


@pytest.mark.ffmpeg
def test_refusals(clip: dict[str, Any], tmp_path: Path) -> None:
    root = clip["root"]
    frames_dir = root / "frames"
    refusals: list[tuple[str, dict[str, Any], str]] = [
        ("f1", {"pick": [3, 99]}, "outside 0..71"),
        ("f2", {"events": [("hit", -1)]}, "NAME, MS"),
        ("f3", {"head_rows": 24}, "head_rows"),
        ("f6", {"head_box": (0, 0, 17, 9)}, "head_box"),
        ("f5", {"ms": 100, "total_ms": 400}, "one of ms, ms_list and total_ms"),
        ("f8", {"head_rows": 9, "head_box": (0, 0, 16, 9)}, "one of head_rows and head_box"),
        ("f9", {"line": "red"}, "#rrggbb"),
    ]
    for folder, options, words in refusals:
        with pytest.raises(MotionError, match=words):
            finish(frames_dir, tmp_path / folder, **options)
    boxed = finish(frames_dir, tmp_path / "boxed", "toy_box", count=4, head_box=(0, 0, 16, 9), package=False)
    assert boxed["headLocked"] == [True] * 4
    with pytest.raises(MotionError, match=r"holds no frames\.json"):
        finish(root / "job", tmp_path / "f4")
    assert not any((tmp_path / name).exists() for name in ("f1", "f2", "f3", "f4", "f5", "f6", "f8", "f9"))
    # a run that fails after its drawings were written (the package refuses the name) leaves nothing behind either
    with pytest.raises(MotionError, match="nothing was written"):
        finish(frames_dir, tmp_path / "f7", "bad name", count=4)
    assert not (tmp_path / "f7").exists() and not list(tmp_path.glob(".f7*"))
    smooth = tmp_path / "smooth-job"
    shutil.copytree(root / "job", smooth)
    job = read_json(smooth / "registration_job.json")
    (smooth / "registration_job.json").write_text(json.dumps({**job, "pixelArt": False}), encoding="utf-8")
    with pytest.raises(MotionError, match="pixel_art"):
        motion.read_clip(root / "clip.mp4", smooth, tmp_path / "r1")
    with pytest.raises(MotionError, match="does not fit the video canvas"):
        motion.read_clip(root / "clip.mp4", root / "job", tmp_path / "r2", room=(90, 3, 3, 3))
    with pytest.raises(MotionError, match="does not exist"):
        motion.read_clip(tmp_path / "none.mp4", root / "job", tmp_path / "r3")
    assert not any((tmp_path / name).exists() for name in ("r1", "r2", "r3"))


# --------------------------------------------------------------------------- prepare: the root is the feet

def test_prepare_roots_the_sprite_at_its_feet_and_not_at_a_blade(tmp_path: Path) -> None:
    armed = with_blade(toy_sprite(), 8)                         # 24 wide: the picture's middle is not the feet's
    Image.fromarray(armed, "RGBA").save(tmp_path / "armed.png")
    prepared = motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "job", action="attack", canvas=CANVAS)
    assert prepared["anchor"] == [8 + 8.0, 24.0]
    job = read_json(tmp_path / "job" / "registration_job.json")
    assert job["anchorMode"] == "explicit" and job["sourceAnchor"] == [16.0, 24.0]
    named = motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "named", action="attack", canvas=CANVAS,
                                  anchor=(12, 24))
    assert named["anchor"] == [12.0, 24.0]
    assert motion.PIXEL_PARAGRAPH in Path(named["prompt"]).read_text(encoding="utf-8")
    assert prepared["keyColor"] == "magenta" and motion.quiet_key(armed) == "magenta"
    # a lit, purplish edge: on magenta the package would count it
    purplish = armed.copy()
    ring = (purplish[..., 3] > 0) & (purplish[..., :3] == np.asarray(LINE)).all(axis=2)
    purplish[ring, :3] = (123, 96, 118)
    green = (purplish[..., 3] > 0) & (purplish[..., :3] == np.asarray((92, 160, 84))).all(axis=2)
    purplish[green, :3] = (226, 178, 132)                      # no green of its own: green is a key it does not fight
    Image.fromarray(purplish, "RGBA").save(tmp_path / "purplish.png")
    quiet = motion.prepare_sprite(tmp_path / "purplish.png", tmp_path / "quiet", action="attack", canvas=CANVAS)
    assert quiet["keyColor"] == "green" and motion.quiet_key(purplish) == "green" and quiet["warnings"] == []
    leans = motion.key_leanings(purplish)
    assert leans["magenta"][0] > 0.9 and leans["green"] == (0.0, 0.0) and leans["blue"][1] > motion.OWN_MOST
    asked = motion.prepare_sprite(tmp_path / "purplish.png", tmp_path / "asked", action="attack", canvas=CANVAS,
                                  key="magenta")
    assert asked["keyColor"] == "magenta" and "lean to the magenta key" in asked["warnings"][0]
    drawn = motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "drawn", action="attack", canvas=CANVAS,
                                  outline="drawn")                      # a look without an outline
    words = Path(drawn["prompt"]).read_text(encoding="utf-8")
    assert motion.PIXEL_PARAGRAPH_DRAWN in words and "the dark outline" not in words
    with pytest.raises(MotionError, match="anchor is X,Y"):
        motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "bad", action="attack", canvas=CANVAS, anchor=(12.0,))
    with pytest.raises(MotionError, match="outline"):
        motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "bad", action="attack", outline="thick")
    with pytest.raises(MotionError, match="prepare failed"):
        motion.prepare_sprite(tmp_path / "armed.png", tmp_path / "bad", action="no_such_action", canvas=CANVAS)
    assert not (tmp_path / "bad").exists()


# --------------------------------------------------------------------------- measure: a walk before it is picked

def frames_folder(folder: Path, frames: list[RGBA], sprite: RGBA, at: tuple[int, int]) -> Path:
    """What read_clip writes, from frames that are on the grid already (no clip, no ffmpeg)."""
    (folder / "frames").mkdir(parents=True)
    for n, frame in enumerate(frames):
        Image.fromarray(frame, "RGBA").save(folder / "frames" / f"frame_{n:03d}.png")
    Image.fromarray(sprite, "RGBA").save(folder / "sprite.png")
    record = {"schema": motion.FRAMES_SCHEMA, "clip": {"frames": len(frames), "fps": "24/1"},
              "sprite": {"path": "sprite.png"}, "spriteAt": list(at), "anchor": [at[0] + 8.0, at[1] + 24.0],
              "canvas": [frames[0].shape[1], frames[0].shape[0]], "job": {"action": "walk", "actionKind": "loop"},
              "keyColor": "magenta"}
    (folder / "frames.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_measure_finds_the_footfalls_the_step_the_speed_and_the_drawings_to_take(tmp_path: Path) -> None:
    frames, sprite, at = walk_frames(steps=6, pairs=4, still=4)
    folder = frames_folder(tmp_path / "walk", frames, sprite, at)
    out = tmp_path / "measure"
    found = motion.measure_walk_frames(folder, out)
    assert found["facing"] == "right" and found["footfalls"] == [4 + 6 * n for n in range(8)]
    assert found["stepFrames"] == 6.0
    assert found["onTwos"] is False and found["repeatingFrames"] == 0 and found["warnings"] == []
    # the standing foot goes back one cell a frame, 24 frames a second
    assert found["speedPxPerSecond"] == 24.0
    # even steps, the latest pair
    assert [found["stepPair"][k] for k in ("from", "to", "cellsThatDiffer")] == [34, 46, 0]
    assert found["marks"].startswith("footfalls") and found["stepByLags"] == [6, 12]
    assert found["pick"] == [34, 35, 37, 38, 40, 41, 43, 44] and found["msList"] == [42, 83] * 4
    assert found["finish"] == {"pick": [34, 35, 37, 38, 40, 41, 43, 44], "ms_list": [42, 83, 42, 83, 42, 83, 42, 83],
                               "loop": "cycle"}
    record = read_json(out / "measure.json")
    assert record["schema"] == motion.WALK_SCHEMA and record["legsShow"] == found["pick"]
    assert record["stepSeconds"] == 0.25 and record["finish"] == found["finish"]
    with Image.open(out / "legs.png") as legs:
        assert legs.width > 4 * 16
    assert sorted(p.name for p in out.iterdir()) == ["legs.png", "measure.json"]
    three = motion.measure_walk_frames(folder, tmp_path / "three", per_step=3, show=[4, 10, 16])
    assert three["pick"] == [34, 36, 38, 40, 42, 44] and three["msList"] == [83] * 6
    done = finish(folder, tmp_path / "set", "toy_walk", package=False, **found["finish"])
    assert done["videoFrames"] == found["pick"] and done["durationsMs"] == found["msList"]
    assert done["loopPolicy"] == "cycle"


def test_measure_reads_a_walk_to_the_left_and_a_clip_on_twos(tmp_path: Path) -> None:
    frames, sprite, at = walk_frames(steps=6, pairs=4, still=4, facing="left")
    left = motion.measure_walk_frames(frames_folder(tmp_path / "left", frames, sprite, at), tmp_path / "m-left")
    assert left["facing"] == "left" and left["footfalls"] == [4 + 6 * n for n in range(8)]
    assert left["speedPxPerSecond"] == 24.0
    single, sprite, at = walk_frames(steps=6, pairs=4, still=2)
    ones = motion.measure_walk_frames(frames_folder(tmp_path / "ones", single, sprite, at), tmp_path / "m-ones")
    frames, sprite, at = walk_frames(steps=6, pairs=4, still=2, twice=True)
    twos = motion.measure_walk_frames(frames_folder(tmp_path / "twos", frames, sprite, at), tmp_path / "m-twos")
    assert twos["onTwos"] is True and twos["stepFrames"] == 12.0 and twos["speedPxPerSecond"] == 12.0
    # never a frame and its repeat
    assert all(b - a >= 2 for a, b in zip(twos["pick"], twos["pick"][1:], strict=False))
    # the same drawings
    assert [frames[k].tobytes() for k in twos["pick"]] == [single[k].tobytes() for k in ones["pick"]]
    assert ones["msList"] == [42, 83] * 4 and twos["msList"] == [83, 167] * 4 and sum(twos["msList"]) == 1000
    still = [frames[0]] * 30
    none = motion.measure_walk_frames(frames_folder(tmp_path / "still", still, sprite, at), tmp_path / "m-still")
    assert none["pick"] is None and none["finish"] is None and "no step was found" in none["warnings"][0]
    poled, sprite, at = walk_frames(steps=6, pairs=4, still=4, pole=True)           # a staff set on the ground in front
    staff = motion.measure_walk_frames(frames_folder(tmp_path / "pole", poled, sprite, at), tmp_path / "m-pole")
    assert staff["footfalls"] == left["footfalls"] and staff["speedPxPerSecond"] == 24.0 and staff["warnings"] == []
    with pytest.raises(MotionError, match="per_step"):
        motion.measure_walk_frames(tmp_path / "left", tmp_path / "m1", per_step=1)
    with pytest.raises(MotionError, match=r"outside 0\.\."):
        motion.measure_walk_frames(tmp_path / "left", tmp_path / "m2", show=[3, 999])
    with pytest.raises(MotionError, match=r"holds no frames\.json"):
        motion.measure_walk_frames(tmp_path, tmp_path / "m3")
    with pytest.raises(MotionError, match="facing"):
        motion.measure_walk_frames(tmp_path / "left", tmp_path / "m4", facing="up")
    assert not any((tmp_path / name).exists() for name in ("m1", "m2", "m3", "m4"))


# --------------------------------------------------------------------------- breath: an idle made from the sprite

def test_breath_lowers_the_upper_part_by_one_cell_and_keeps_the_feet(tmp_path: Path) -> None:
    sprite = toy_sprite()
    Image.fromarray(sprite, "RGBA").save(tmp_path / "hero.png")
    out = tmp_path / "idle"
    done = motion.breath_idle(tmp_path / "hero.png", out, name="hero_idle")
    assert done["frames"] == 2 and done["durationsMs"] == [620, 520] and done["loopPolicy"] == "cycle"
    assert done["frameSize"] == [16 + 2, 24 + 2] and done["anchor"] == [8.0 + 1, 24 + 1]        # one empty cell around
    assert done["output"] == str(out.resolve())
    row = done["rowTakenOut"]
    assert 17 <= row < 21                                       # a row of the lower legs
    still, down = rgba(out / "clean" / "frame_000.png"), rgba(out / "clean" / "frame_001.png")
    assert not still[0].any() and not still[-1].any() and not still[:, 0].any() and not still[:, -1].any()
    still, down = still[1:-1, 1:-1], down[1:-1, 1:-1]
    assert (still == sprite).all()
    assert (down[1:row + 1] == sprite[:row]).all() and not down[0, :, 3].any()        # what is above came down one cell
    assert (down[row + 1:] == sprite[row + 1:]).all()                                 # what is below stands
    info = read_json(out / "motion.json")
    assert info["schema"] == motion.MOTION_SCHEMA and info["picked"]["mode"] == "breath"
    assert info["anchor"] == [9.0, 25.0]
    assert info["videoFrames"] == [] and info["frames"] is None and info["totalMs"] == 1140
    selection = read_json(out / "selection.json")
    assert selection["durations_ms"] == [620, 520] and selection["loopPolicy"] == "cycle"
    manifest = read_json(out / "package" / "animation.json")
    assert manifest["frameCount"] == 2 and manifest["sourceAnchor"] == [9.0, 25.0] and (out / "review.png").is_file()
    qa = read_json(out / "package" / "animation-qa.json")
    # no drawing touches its frame
    assert [c["status"] for c in qa["checks"] if c["id"] == "edge_touch_frames"] == ["pass"]


def test_breath_brings_a_hanging_blade_down_whole_and_takes_its_options(tmp_path: Path) -> None:
    armed = with_blade(toy_sprite(), 8)
    Image.fromarray(armed, "RGBA").save(tmp_path / "armed.png")
    (tmp_path / "armed.json").write_text(json.dumps({"key": "green"}), encoding="utf-8")
    out = tmp_path / "idle"
    done = motion.breath_idle(tmp_path / "armed.png", out, name="armed_idle", durations=[500, 400], rows=(18, 20),
                              package=False)
    assert done["anchor"] == [17.0, 25] and done["durationsMs"] == [500, 400] and done["rowTakenOut"] in (18, 19)
    down = rgba(out / "clean" / "frame_001.png")[1:-1, 1:-1]
    row = done["rowTakenOut"]
    blade, moved = armed[:, :8], down[:, :8]                    # the blade's columns left of the body
    # the whole blade one cell lower; its tip's last
    assert (moved[1:] == blade[:-1]).all() and not moved[0, :, 3].any()
    assert (down[row + 1:, 8:] == armed[row + 1:, 8:]).all()                # row is cut at the ground; the feet stand
    assert tuple(int(v) for v in moved[-1, 1, :3]) == LINE                  # the blade is still drawn in its own colour
    assert not (out / "package").exists()
    with pytest.raises(MotionError, match="two whole durations"):
        motion.breath_idle(tmp_path / "armed.png", tmp_path / "b1", name="x", durations=[500])
    with pytest.raises(MotionError, match="rows is A,B"):
        motion.breath_idle(tmp_path / "armed.png", tmp_path / "b2", name="x", rows=(18,))
    with pytest.raises(MotionError, match="no row to take out"):
        motion.breath_idle(tmp_path / "armed.png", tmp_path / "b3", name="x", rows=(30, 40))
    with pytest.raises(MotionError, match="does not exist"):
        motion.breath_idle(tmp_path / "none.png", tmp_path / "b4", name="x")
    assert not any((tmp_path / name).exists() for name in ("b1", "b2", "b3", "b4"))


# --------------------------------------------------------------------------- finish: an idle

def idle_folder(folder: Path, frames: list[RGBA], sprite: RGBA, at: tuple[int, int],
                job: dict[str, str] | None = None) -> Path:
    frames_folder(folder, frames, sprite, at)
    record = read_json(folder / "frames.json")
    record["job"] = job or {"action": "idle", "actionKind": "loop"}
    (folder / "frames.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_finish_gives_an_idle_one_second_at_least_and_a_still_body(tmp_path: Path) -> None:
    sprite = toy_sprite()
    size, at = (24, 30), (4, 3)
    # 3 s at 24 fps: the arm swings every quarter second
    frames = shimmering_idle(sprite, size, at, 72, every=6)
    folder = idle_folder(tmp_path / "frames", frames, sprite, at)
    done = finish(folder, tmp_path / "idle", "toy_idle", count=6, head_rows=HEAD_ROWS, package=False)
    assert done["picked"]["mode"] == "cycle" and done["picked"]["shortest"] == 24 and done["picked"]["period"] >= 24
    assert done["bodyLocked"] == [True] * 6 and done["headLocked"] == [True] * 6
    info = read_json(tmp_path / "idle" / "motion.json")
    assert info["bodyLock"]["from"] == "auto" and info["bodyLock"]["cells"] > 0
    x0, y0 = info["trimmedTo"][:2]
    assert done["breathed"] == [False] * 3 + [True] * 3 and done["picked"]["breath"]["lowered"] == [3, 4, 5]
    for n in range(6):                         # the shimmer is gone from the body; the loop's second half breathes out
        drawn = rgba(tmp_path / "idle" / "clean" / f"frame_{n:03d}.png")
        down = 1 if n >= 3 else 0
        body = drawn[at[1] - y0 + 10 + down:at[1] - y0 + 16 + down, at[0] - x0 + 4:at[0] - x0 + 11]
        assert (body == sprite[10:16, 4:11]).all(), n
    assert done["warnings"] == [] and done["drift"]["worst"] < motion.IDLE_DRIFT          # a shimmer is no redraw
    still = finish(folder, tmp_path / "still", "toy_idle", count=6, breathe="off", package=False)
    assert still["breathed"] is None and "breath" not in still["picked"]
    with pytest.raises(MotionError, match="breathe='on' is for a loop"):
        finish(folder, tmp_path / "f2", pick=[0, 1, 2], breathe="on")
    off = finish(folder, tmp_path / "off", "toy_idle", count=6, body_lock="off", package=False)
    assert off["bodyLocked"] is None
    boxed = finish(folder, tmp_path / "boxed", "toy_idle", pick=[0, 1, 2], body_box=(4, 10, 11, 16), package=False)
    assert boxed["bodyLocked"] == [True] * 3
    with pytest.raises(MotionError, match="body_box"):
        finish(folder, tmp_path / "f1", body_box=(0, 0, 17, 9))
    assert not (tmp_path / "f1").exists() and not (tmp_path / "f2").exists()


def test_drift_of_counts_what_a_model_redrew_and_not_a_bob() -> None:
    sprite = toy_sprite()
    size, at = (24, 30), (4, 3)
    rest = on_canvas(sprite, size, at)
    assert motion.drift_of(rest, sprite, at) == 0.0
    assert motion.drift_of(np.roll(rest, -1, axis=0), sprite, at) == 0.0                 # the figure one cell up
    redrawn = rest.copy()
    body = redrawn[at[1] + 8:at[1] + 18, at[0] + 2:at[0] + 14]
    body[(body[..., 3] > 0) & ~(body[..., :3] == np.asarray(LINE)).all(axis=2), :3] = (60, 200, 220)   # a new colour
    cells = int((sprite[..., 3] > 0).sum())
    changed = int(((sprite[8:18, 2:14, 3] > 0) & ~(sprite[8:18, 2:14, :3] == np.asarray(LINE)).all(axis=2)).sum())
    assert motion.drift_of(redrawn, sprite, at) == round(changed / cells, 4) > motion.IDLE_DRIFT
    lost = rest.copy()
    lost[at[1] + 20:at[1] + 24, at[0]:at[0] + 16] = 0                                    # the feet are gone
    assert 0 < motion.drift_of(lost, sprite, at) < motion.IDLE_DRIFT


def test_finish_says_when_an_idle_clip_redrew_the_figure(tmp_path: Path) -> None:
    sprite = toy_sprite()
    size, at = (30, 30), (10, 3)
    frames = []
    for i in range(48):
        frame = on_canvas(sprite, size, at)
        if i % 12:                                   # between two rests the model swings the cloth out: shapes the lock
            frame[at[1] + 8:at[1] + 22, at[0] - 6:at[0], :3] = COLOURS[i % len(COLOURS)]       # cannot give back
            frame[at[1] + 8:at[1] + 22, at[0] - 6:at[0], 3] = 255
        frames.append(frame)
    folder = idle_folder(tmp_path / "frames", frames, sprite, at)
    done = finish(folder, tmp_path / "idle", "toy_idle", count=6, package=False)
    assert done["drift"]["mean"] > motion.IDLE_DRIFT and "the clip redrew the figure" in done["warnings"][0]
    info = read_json(tmp_path / "idle" / "motion.json")
    assert info["warnings"] == done["warnings"] and len(info["drift"]) == len(info["clipDrift"]) == 6
    shimmer = shimmering_idle(sprite, size, at, 48, every=6)            # colours only: the lock gives them back
    calm = idle_folder(tmp_path / "calm", shimmer, sprite, at)
    quiet = finish(calm, tmp_path / "quiet", "toy_idle", count=6, package=False)
    assert quiet["warnings"] == [] and quiet["drift"]["mean"] < quiet["drift"]["clipMean"]


def test_prepare_asks_a_pixel_idle_for_the_figure_as_it_is(tmp_path: Path) -> None:
    Image.fromarray(toy_sprite(), "RGBA").save(tmp_path / "hero.png")
    done = motion.prepare_sprite(tmp_path / "hero.png", tmp_path / "job", action="idle", canvas=CANVAS)
    words = Path(done["prompt"]).read_text(encoding="utf-8")
    assert "The figure stays exactly as in the first frame" in words and "the clothes keep their shape" in words
    assert "two slow sways of the loose ends" in words and "breathing is clearly visible" not in words
    assert "nothing is added" in words and "scarf" not in words       # named, a scarf was given to a robot
    assert done["room"] is None                                       # an idle does not reach out
    assert not any("weak-amplitude" in w for w in done["warnings"])   # nearly still on purpose: the breath comes later


def test_breathe_drawing_gives_a_clips_drawing_the_sprites_breath() -> None:
    sprite = toy_sprite()
    size, at = (30, 30), (4, 3)
    down, info = motion.breath_drawing(sprite)
    drawing = with_arm(on_canvas(sprite, size, at), (at[0] + 17, at[1] + 10))       # a swaying end beside the sprite
    motion.breathe_drawing(drawing, sprite, at, info["rowTakenOut"])
    assert (drawing[at[1]:at[1] + 24, at[0]:at[0] + 16] == down).all()               # the sprite's own breath ...
    arm = with_arm(np.zeros((30, 30, 4), np.uint8), (at[0] + 17, at[1] + 10))       # ... and what sways comes down too
    assert (drawing[at[1] + 11:at[1] + 15, at[0] + 17:at[0] + 21]
            == arm[at[1] + 10:at[1] + 14, at[0] + 17:at[0] + 21]).all()


def test_finish_keeps_a_held_action_on_its_pose_and_ends_a_oneshot_at_the_stance(tmp_path: Path) -> None:
    sprite = toy_sprite()
    size, at = (24, 30), (4, 3)
    rest = on_canvas(sprite, size, at)
    held = with_arm(rest, (at[0] + 12, at[1] + 11))
    cells = [(y, x) for y in range(at[1] + 11, at[1] + 15) for x in range(at[0] + 12, at[0] + 16)
             if (held[y, x] != rest[y, x]).any()]
    drift = []                                    # after the pose the clip drifts back by two cells a frame: no motion
    for k in range(1, 7):
        frame = held.copy()
        for y, x in cells[:2 * k]:
            frame[y, x] = rest[y, x]
        drift.append(frame)
    frames = [rest] * 8 + [with_arm(rest, (at[0] + 12, at[1] + 6 + i % 6)) for i in range(14)] + [held] * 6 + drift
    for kind, action, to_stance in (("oneshot", "attack", True), ("hold", "victory", False)):
        folder = idle_folder(tmp_path / f"frames-{kind}", frames, sprite, at, {"action": action, "actionKind": kind})
        done = finish(folder, tmp_path / f"set-{kind}", "toy", mode="action", count=5, package=False)
        ended = any(m["why"] == "nearer the stance" for m in done["picked"].get("moved", []))
        assert ended is to_stance, kind                                  # a victory keeps its pose at the end
