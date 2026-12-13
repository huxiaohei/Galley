"""单次动作的取帧：拖影帧、补帧、手写帧号，以及剪辑和质检怎么用它们。"""
from __future__ import annotations

import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from galley.anim import job as J
from galley.anim import pick
from galley.anim import pipeline as P
from galley.anim import retime as R
from galley.core.errors import InputError
from tests.anim.test_keyframe import _keyed_job


def test_parse_frames_keeps_order_and_expands_ranges() -> None:
    assert pick.parse_frames("45,48, 51-53，60") == [45, 48, 51, 52, 53, 60]
    assert pick.parse_frames("63-61") == [63, 62, 61]
    assert pick.parse_frames("") == []
    with pytest.raises(ValueError, match="61-63"):
        pick.parse_frames("61..63")


def test_mirrored_adds_the_same_frame_of_the_reversed_half() -> None:
    assert pick.mirrored([61, 62], 290) == {61, 62, 227, 228}


def _body(draw: ImageDraw.ImageDraw, x: int = 40) -> None:
    draw.rectangle((x, 20, x + 30, 90), fill=(40, 120, 200, 255))


def _frames(tmp_path: Path) -> list[Path]:
    paths = []
    for i in range(12):
        image = Image.new("RGBA", (160, 110))
        draw = ImageDraw.Draw(image)
        _body(draw, 40 + i)
        if i == 5:   # 甩出去的一片刀光，和身体断开
            draw.rectangle((110, 10, 150, 30), fill=(255, 255, 255, 120))
        if i == 8:   # 一道大刀光贴着身体，轮廓大出一截
            draw.rectangle((48 + 30, 20, 48 + 50, 90), fill=(230, 220, 255, 200))
        path = tmp_path / f"frame_{i:06d}.png"
        image.save(path)
        paths.append(path)
    return paths


def test_smear_frames_finds_detached_pieces_and_sudden_growth(tmp_path: Path) -> None:
    found = pick.smear_frames(_frames(tmp_path))
    assert [(f["frame"], f["why"]) for f in found] == [(5, "piece"), (8, "growth")]


def test_detached_share_ignores_a_single_body() -> None:
    alpha = np.zeros((40, 40), np.uint8)
    alpha[5:35, 10:20] = 255
    assert pick.detached_share(alpha) == 0.0


class FakeOutline(pick.Outline):
    """轮廓变化 = 帧号差 x 0.2（跳 4 帧以上就超过 JUMP_CHANGE）。"""

    def __init__(self) -> None:
        super().__init__([])

    def change(self, a: int, b: int) -> float:
        return abs(b - a) * 0.2


def test_fill_jumps_splits_the_frame_before_a_big_jump() -> None:
    out, ticks, added = pick.fill_jumps(FakeOutline(), [0, 5, 7], [5, 5, 5])
    assert added and out[:2] == [0, out[1]] and 0 < out[1] < 5
    assert sum(ticks) == 15 and min(ticks) >= pick.MIN_TICKS
    assert out[-2:] == [5, 7]


def test_fill_jumps_borrows_from_the_next_frame_when_the_hit_is_kept() -> None:
    out, ticks, _ = pick.fill_jumps(FakeOutline(), [0, 5], [10, 5], keep=[0])
    assert out[0] == 0 and ticks[0] == 10        # 打击点那帧和它的定住不拆
    assert len(out) == 3 and sum(ticks) == 15


def test_fill_jumps_never_uses_skipped_frames() -> None:
    out, _ticks, added = pick.fill_jumps(FakeOutline(), [0, 5], [5, 5], skip=[1, 2, 3, 4])
    assert out == [0, 5] and added == []


def test_auto_oneshot_skips_frames_but_keeps_keys() -> None:
    steps = np.array([0.0] * 3 + [5.0] * 10 + [0.0] * 3)
    pose = np.cumsum(steps)
    plain = R.auto_oneshot(steps, pose, 0, duration_ms=2000, rate=Fraction(12))
    skipped = R.auto_oneshot(steps, pose, 0, duration_ms=2000, rate=Fraction(12), skip=[6, 7, 8],
                             keys=[{"name": "hit", "source": 7, "at": 0.5}])
    assert {6, 8}.isdisjoint(skipped["indices"]) and 7 in skipped["indices"]
    assert skipped["info"]["skipped"] == [6, 8]
    assert 6 in plain["indices"]


def test_qc_smears_maps_sheet_cells_to_source_frames() -> None:
    qc = {"issues": [
        {"text": "第 3 帧和第 5 帧的头顶刀刃旁出现浅色扇形刀光。", "clause": "no-extras"},
        {"text": "第 2–4 帧刀光。", "clause": "no-extras"},
        {"text": "第 1 帧脸被挡住。", "clause": "face-visible"},
        {"text": "第 99 帧", "clause": "no-extras"}]}
    assert P.qc_smears(qc, [45, 53, 61, 145, 228]) == {53, 61, 145, 228}
    assert P.qc_smears(None, [1]) == set()


def _cut_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, smears: Sequence[int] = ()) -> J.AnimJob:
    job = _keyed_job(tmp_path)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"v")
    J.add_take(job, clip, J.Take(file="", bounced=True, smears=list(smears)))
    frames = job.path("finish", "frames")
    frames.mkdir(parents=True)
    for i in range(20):
        Image.new("RGBA", (4, 4)).save(frames / f"{i:04d}.png")
    monkeypatch.setattr(P, "_source_fps", lambda job: "24/1")
    return J.finish(job, P.FINISH, "k", {"frames": str(frames)})


def _fake(calls: list[dict[str, Any]]) -> Any:
    def fake(src: Path, out: Path, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps({"sourceIndices": [0, 9, 19]}), encoding="utf-8")
        return {"frames": 3, "durationMs": 700, "auto": {"skipped": list(kw.get("skip") or [])}}
    return fake


def test_cut_skips_qc_smears_and_manual_frames_mirrored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _cut_job(tmp_path, monkeypatch, smears=[4])
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(R, "retime_oneshot", _fake(calls))
    monkeypatch.setattr(pick, "smear_frames", lambda paths: [])
    job = P.cut(job, skip=[6])
    assert calls[-1]["skip"] == (4, 6, 13, 15) and calls[-1]["fill_jumps"]
    assert job.read().steps[P.CUT].result["source_indices"] == [0, 9, 19]
    P.cut(job, skip=[6], smears=False)
    assert calls[-1]["skip"] == (6, 13)        # 不跳拖影时质检报的也不跳


def test_cut_by_hand_written_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _cut_job(tmp_path, monkeypatch)
    calls: list[dict[str, Any]] = []

    def fake(src: Path, out: Path, *, fps: Any, options: R.RetimeOptions) -> dict[str, Any]:
        calls.append({"spans": options.spans, "impact": options.impact_source})
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps({"sourceIndices": [0, 10, 19]}), encoding="utf-8")
        return {"frames": 3, "durationMs": 670}
    monkeypatch.setattr(R, "retime", fake)
    job = P.cut(job, frames=[0, 10, 19])
    assert calls == [{"spans": "0,10,19", "impact": 10}]
    assert job.read().steps[P.CUT].result["manual"] is True
    with pytest.raises(InputError, match="二选一"):
        P.cut(job, frames=[0, 10], skip=[3])
    with pytest.raises(InputError, match="不在"):
        P.cut(job, frames=[0, 99])
