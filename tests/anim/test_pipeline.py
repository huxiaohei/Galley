"""动画流程：动作扩写、生成视频、载入视频、接受，以及本机几步的前置检查。云端一律用假的。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from galley.anim import job as J
from galley.anim import pipeline as P
from galley.anim.briefs import AnimAction
from galley.core.config import Target
from galley.core.errors import InputError
from galley.providers.base import ChatResult, Message, VideoRequest, VideoResult


class FakeChat:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, profile: str, messages: list[Message], *, tag: str,
             json_mode: bool = False) -> tuple[ChatResult, Target]:
        self.calls += 1
        text = json.dumps({"subject": "a muscular bandit chief with a broad sabre", "facing": "right",
                           "motion": "raises the sabre and chops down once"})
        return ChatResult(text=text, input_tokens=1, output_tokens=1, raw={}), Target(provider="p", model="m")


class FakeVideo:
    def __init__(self) -> None:
        self.requests: list[VideoRequest] = []

    def video(self, profile: str, req: VideoRequest, *, tag: str) -> tuple[VideoResult, Target]:
        self.requests.append(req)
        data = f"clip{len(self.requests)}".encode()
        return (VideoResult(data=data, seconds=6, last_frame_used=req.last_frame is not None, cost=0.85),
                Target(provider="aihubmix", model="wan2.7-i2v"))


def _job(tmp_path: Path, action: str = "attack") -> J.AnimJob:
    master = tmp_path / "hero.png"
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(master)
    return J.for_action(J.create(master, tmp_path / "out"), AnimAction(id=action, action=action, brief="劈一刀"))


def _prepared(job: J.AnimJob) -> None:
    job.path(P.PREPARE).mkdir(exist_ok=True)
    Image.new("RGB", (32, 32), (0, 255, 0)).save(job.path(P.INPUT))
    job.path(P.PROMPT).write_text("a bandit chops once", encoding="utf-8")


def test_expand_reuses_the_model_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P, "action_note", lambda action: "ONE compact attack")
    job, chat = _job(tmp_path), FakeChat()
    first = P.expand(job, chat, tag="t")
    prompt = job.read().prompt
    assert prompt is not None and prompt["facing"] == "right" and prompt["extra"].startswith("raises")
    assert P.expand(job, chat, tag="t") == first and chat.calls == 1
    fixed = P.expand(job, chat, fixes=["never-turn"], tag="t")   # 加修正语句不用再问模型
    assert chat.calls == 1 and fixed.token != first.token
    prompt = job.read().prompt
    assert prompt is not None and "RIGHT" in prompt["extra"] and prompt["fixes"] == ["never-turn"]
    P.expand(job, chat, feedback="刀要更大", tag="t")
    assert chat.calls == 2


def test_generate_tops_up_takes_without_paying_twice(tmp_path: Path) -> None:
    job, video = _job(tmp_path), FakeVideo()
    with pytest.raises(InputError):
        P.generate(job, video, tag="t")
    _prepared(job)
    one = P.generate(job, video, n=1, tag="t")
    again = P.generate(job, video, n=1, tag="t")
    assert len(video.requests) == 1 and one == again
    P.generate(job, video, n=2, tag="t")
    record = job.read()
    assert len(video.requests) == 2 and len(record.takes) == 2 and record.cost == pytest.approx(1.7)
    assert video.requests[0].last_frame is not None and video.requests[0].duration == P.TAKE_SECONDS
    assert job.take_path(1).read_bytes() == b"clip2" and record.takes[0].model == "aihubmix:wan2.7-i2v"
    job.path(P.PROMPT).write_text("a bandit chops twice", encoding="utf-8")   # 提示词变了：重新生成
    P.generate(job, video, n=1, tag="t")
    assert len(video.requests) == 3


def test_generate_sends_a_short_prompt_for_length_limited_models(tmp_path: Path) -> None:
    job, video = _job(tmp_path), FakeVideo()
    _prepared(job)
    subject = "a muscular bandit chief with a broad sabre and a red sash"
    job.path(P.PROMPT).write_text(f"Animate this EXACT isolated {subject}. Keep it.\nRaise and chop.\n"
                                  "Body only: no sparks.\nAvoid: dust.", encoding="utf-8")

    def change(r: J.AnimRecord) -> None:
        r.prompt = {"subject": subject}
    job.update(change)
    P.generate(job, video, tag="t")
    assert video.requests[0].short_prompt == ("Animate this EXACT isolated muscular bandit chief. Keep it.\n"
                                              "Raise and chop.\nAvoid: dust.")


def test_hold_actions_send_no_last_frame(tmp_path: Path) -> None:
    job, video = _job(tmp_path, "defeat"), FakeVideo()
    _prepared(job)
    P.generate(job, video, tag="t")
    assert video.requests[0].last_frame is None


def test_load_clip_and_accept(tmp_path: Path) -> None:
    job = _job(tmp_path)
    clip = tmp_path / "outside.mp4"
    clip.write_bytes(b"x")
    P.load_clip(job, clip)
    P.load_clip(job, clip)
    assert len(job.read().takes) == 1 and job.read().takes[0].source == "loaded"
    with pytest.raises(InputError):
        P.load_clip(job, tmp_path / "nope.mp4")
    with pytest.raises(InputError):
        P.accept(job, 3)
    P.accept(job, 0)
    assert job.read().accepted == 0


def test_local_steps_need_their_inputs(tmp_path: Path) -> None:
    job = _job(tmp_path)
    with pytest.raises(InputError, match="准备"):
        P.gates(job)
    _prepared(job)
    job.path(P.JOB_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(InputError, match="还没有视频"):
        P.gates(job)
    with pytest.raises(InputError, match="后期"):
        P.finish(job, mode="watercolour")
    with pytest.raises(InputError, match="register"):
        P.finish(job)


def test_contact_sheet_lays_frames_in_rows(tmp_path: Path) -> None:
    paths = []
    for i in range(10):
        path = tmp_path / f"f{i}.png"
        Image.new("RGBA", (40, 80), (255, 0, 0, 255)).save(path)
        paths.append(path)
    out = P.contact_sheet(paths, tmp_path / "sheet.png", columns=4, cell=50)
    with Image.open(out) as sheet:
        assert sheet.size == (200, 150)
        assert sheet.getpixel((25, 25)) == (255, 0, 0) and sheet.getpixel((175, 125)) == (128, 128, 128)


@pytest.mark.parametrize(("start", "files", "indices", "expected"), [
    (0, ["f0.png", "f1.png", "f2.png", "f3.png"], [1, 3, 3], ["f1.png", "f3.png", "f3.png"]),  # 调节奏：列出全部帧
    (36, ["f36.png", "f37.png", "f38.png"], [36, 38, 37], ["f36.png", "f38.png", "f37.png"]),  # 挑循环：只列窗口里的帧
])
def test_selected_frames_follow_the_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: int,
                                           files: list[str], indices: list[int], expected: list[str]) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"start": start, "sourceFiles": files, "sourceIndices": indices}))
    results = {P.FINISH: {"frames": str(tmp_path / "frames")}, P.CUT: {"selection": str(selection)}}
    monkeypatch.setattr(P, "_step_result", lambda job, step: results[step])
    job = J.AnimJob(dir=tmp_path, stage=P.CUT, token="t")
    assert [p.name for p in P._selected_frames(job)] == expected


def test_single_action_godot_files_carry_the_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_godot(packages: list[Path], target: Path, *, name: str, default: str) -> dict[str, Any]:
        seen.update(name=name, default=default)
        return {}

    import galley.anim.export as ex
    import galley.anim.export_godot as eg
    job = _job(tmp_path)
    job.update(lambda r: setattr(r, "character", "hero"))
    monkeypatch.setattr(eg, "export_godot", fake_godot)
    monkeypatch.setattr(ex, "package", lambda options: {})
    monkeypatch.setattr(ex.PackageOptions, "create", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(P, "_step_result", lambda j, step: {"frames": str(tmp_path), "selection": "s.json"})
    P.export(job, formats=("png",), godot=True)
    assert seen == {"name": "hero-attack", "default": "hero-attack"}
