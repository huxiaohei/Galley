"""举兵器的动作不出画（2026-12-13 试用反馈）：头顶留空、碰边容忍、每段视频按自己的摆放对位、
不花钱的命令不去要新视频。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from galley.anim import job as J
from galley.anim import pipeline as P
from galley.anim import register as RC
from galley.anim import runner
from galley.anim.actions import ACTIONS, RAISED_HEADROOM
from galley.anim.briefs import AnimAction, parse_anim_briefs
from galley.core.errors import InputError
from tests.anim.test_register import placed, prepare, register, write_frames


def _top_room(job: dict[str, Any]) -> tuple[float, float]:
    """输入图里人物头顶上方空着多少像素、人物多高（按 job 的摆放算）。"""
    with Image.open(Path(job["_dir"]) / "input.png") as im:
        rgb = np.asarray(im.convert("RGB")).astype(int)
    key = np.array([255, 0, 255])
    rows = np.where((np.abs(rgb - key).sum(axis=2) > 30).any(axis=1))[0]
    return float(rows[0] - job["margin"]), float(rows[-1] - rows[0] + 1)


def _prepared(tmp_path: Path, name: str, **options: Any) -> dict[str, Any]:
    path, job = prepare(tmp_path, name, canvas=(320, 180), key="magenta", **options)
    job["_dir"] = str(path.parent)
    return job


def test_headroom_keeps_room_above_the_head(tmp_path: Path) -> None:
    plain = _prepared(tmp_path, "plain", action="attack")
    roomy = _prepared(tmp_path, "roomy", action="attack", headroom=RAISED_HEADROOM)
    room, height = _top_room(roomy)
    assert room >= RAISED_HEADROOM * height - 1
    assert _top_room(plain)[0] < RAISED_HEADROOM * _top_room(plain)[1]   # 不留空时头顶挤着上边
    assert roomy["referenceScale"] < plain["referenceScale"] and roomy["headroom"] == RAISED_HEADROOM
    assert roomy["referenceRoot"][1] > plain["referenceRoot"][1]            # 脚底放低了
    # 头顶的空也算进工作区域：提示词里允许动作用到那里
    assert roomy["padding"][1] > plain["padding"][1]
    with pytest.raises(ValueError, match="headroom"):
        _prepared(tmp_path, "bad", action="attack", headroom=3.0)


def test_raised_actions_default_to_headroom() -> None:
    assert {name for name, t in ACTIONS.items() if t.headroom > 0} == {"attack", "cast", "victory"}


def test_briefs_take_a_headroom(tmp_path: Path) -> None:
    text = ("character: hero\nmaster: hero.png\nactions:\n"
            "  - {id: attack, action: attack, brief: 劈一刀, headroom: 0.6}\n  - {id: walk, action: walk, brief: 走}\n")
    listing = parse_anim_briefs(text, folder=tmp_path)
    assert listing.get("attack").headroom == 0.6 and listing.get("walk").headroom is None
    with pytest.raises(InputError):
        parse_anim_briefs(text.replace("0.6", "2"), folder=tmp_path)


def _edge_frames(job_path: Path, tip: int) -> list[Any]:
    """原样摆好的一帧，再从人物头顶往上画一根 tip 像素宽的细线一直碰到视频的上边（刀尖出画）。"""
    frame = placed(job_path).copy()
    rows, cols = np.where(frame[..., 3] > 16)
    x = int(cols.mean())
    frame[: rows.min() + 1, x:x + tip] = (90, 90, 90, 255)
    return [placed(job_path), frame]


def test_small_edge_touch_can_be_tolerated(tmp_path: Path) -> None:
    job_path, _job = prepare(tmp_path, "edge", action="attack", canvas=(320, 180), key="magenta")
    frames = write_frames(tmp_path / "edge-frames", _edge_frames(job_path, 1))
    with pytest.raises(RC.RegistrationQAError, match="max_edge_share"):
        register(tmp_path, job_path, frames, "strict")
    document, _ = register(tmp_path, job_path, frames, "tolerant", max_edge_share=0.05)
    check = {c["id"]: c for c in document["qa"]["checks"]}["video-edge-touch"]
    assert check["status"] == "warn" and 0 < check["edgeShare"] <= 0.05
    wide = write_frames(tmp_path / "wide-frames", _edge_frames(job_path, 40))
    with pytest.raises(RC.RegistrationQAError):
        register(tmp_path, job_path, wide, "too-much", max_edge_share=0.001)


# ---------------------------------------------------------------- 流程层
def _job(tmp_path: Path, action: str = "attack", **more: Any) -> J.AnimJob:
    master = tmp_path / "hero.png"
    pixels = np.zeros((72, 64, 4), np.uint8)
    pixels[8:68, 20:44] = (40, 110, 200, 255)
    Image.fromarray(pixels).save(master)
    base = J.create(master, tmp_path / "out", character="hero", key="#ff00ff")
    return J.for_action(base, AnimAction(id=action, action=action, brief="劈一刀", **more))


@pytest.mark.parametrize(("action", "more", "expected"), [
    ("attack", {}, RAISED_HEADROOM), ("walk", {}, 0.0), ("attack", {"headroom": 0.7}, 0.7)])
def test_prepare_uses_the_action_headroom(tmp_path: Path, action: str, more: dict[str, Any],
                                          expected: float) -> None:
    job = P.prepare(_job(tmp_path, action, **more))
    assert json.loads(job.path(P.JOB_FILE).read_text(encoding="utf-8"))["headroom"] == expected


def test_each_take_keeps_its_placement(tmp_path: Path) -> None:
    job = P.prepare(_job(tmp_path))
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"one")
    P.load_clip(job, clip)
    take = job.read().takes[0]
    own = P.take_job_file(job, take)
    assert own != job.path(P.JOB_FILE) and own.read_bytes() == job.path(P.JOB_FILE).read_bytes()
    job.path(P.JOB_FILE).write_text("{}", encoding="utf-8")     # 之后换了摆放
    assert P.take_job_file(job, take).read_bytes() == own.read_bytes() != b"{}"


def test_no_pay_commands_use_the_takes_they_have(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _job(tmp_path)
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"one")
    P.load_clip(job, clip)

    calls: list[str] = []

    def step(name: str) -> Any:
        def run(j: J.AnimJob, *args: Any, **kwargs: Any) -> J.AnimJob:
            calls.append(name)
            return j
        return run

    settings = type("S", (), {"ffmpeg": None})()
    monkeypatch.setattr(runner, "load_settings", lambda: settings)
    monkeypatch.setattr(runner, "action_job", lambda opts: job)
    monkeypatch.setattr(runner, "load_anim_briefs", lambda path: type("B", (), {"finish": "hd"})())
    monkeypatch.setattr(P, "expand", lambda j, *a, **k: j)
    monkeypatch.setattr(P, "prepare", lambda j, **k: j)
    monkeypatch.setattr(P, "use_takes", step("use"))
    for name in ("generate", "gates", "matte", "register", "finish", "cut", "review"):
        monkeypatch.setattr(P, name, step(name))
    job.update(lambda r: setattr(r, "prompt", {"key": "k"}))
    opts = runner.RunOptions(briefs="x.yaml", item="attack", root=str(tmp_path))
    runner.run_chain(opts, None, tag="t")
    assert calls[0] == "use" and "generate" not in calls and "register" in calls
