"""按动作选视频模型、关键帧、关掉声音（2026-12-13《三国守御录》第三份请求）。云端一律用假的。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from galley.anim import job as J
from galley.anim import pick, retime, runner
from galley.anim import pipeline as P
from galley.anim.briefs import AnimAction, parse_anim_briefs
from galley.core import files
from galley.core.config import Settings, video_profile
from galley.core.errors import InputError
from galley.image import raster
from galley.providers.base import VideoRequest
from galley.providers.video.unified import UnifiedVideoProvider
from tests.anim.test_pipeline import FakeVideo, _prepared
from tests.anim.test_register import make_master, prepare

BRIEFS = """character: guanyu
master: guanyu.png
actions:
  - {id: attack, action: attack, brief: 双手劈刀, model: kling-video-o1, keyframe: keys/strike.png, hit: 0.4}
  - {id: idle, action: idle, brief: 站着}
"""


# ---------------------------------------------------------------- 清单
def test_briefs_take_model_and_keyframe_relative_to_the_list(tmp_path: Path) -> None:
    briefs = parse_anim_briefs(BRIEFS, folder=tmp_path)
    attack = briefs.get("attack")
    assert attack.model == "kling-video-o1"
    assert attack.keyframe == str((tmp_path / "keys" / "strike.png").resolve())
    assert briefs.get("idle").model is None and briefs.get("idle").keyframe is None


def test_loop_actions_reject_a_keyframe(tmp_path: Path) -> None:
    text = BRIEFS.replace("action: idle, brief: 站着", "action: idle, brief: 站着, keyframe: k.png")
    with pytest.raises(InputError, match="keyframe"):
        parse_anim_briefs(text, folder=tmp_path)


# ---------------------------------------------------------------- 模型名
def _settings() -> Settings:
    return Settings.model_validate({
        "providers": {
            "hub": {"type": "openai_compatible", "base_url": "https://hub.test/v1",
                    "video_models": ["wan2.7-i2v", "kling-*"]},
            "other": {"type": "openai_compatible", "base_url": "https://o.test/v1", "video_models": ["wan*"]}},
        "profiles": {"video": ["hub:wan2.7-i2v"]}, "comfy_root": "~/ComfyUI", "config_dir": "/tmp/galley-test"})


def test_video_profile_resolves_bare_model_names() -> None:
    s = _settings()
    assert video_profile(s, "video") == "video"
    assert video_profile(s, "hub:anything") == "hub:anything"
    assert video_profile(s, "kling-video-o1") == "hub:kling-video-o1"
    with pytest.raises(InputError, match="video_models"):
        video_profile(s, "minimax-h3-max")
    with pytest.raises(InputError, match="好几家"):
        video_profile(s, "wan2.7-i2v")


def test_run_options_pick_the_model(tmp_path: Path) -> None:
    (tmp_path / "briefs.yaml").write_text(BRIEFS, encoding="utf-8")
    opts = runner.RunOptions(briefs=str(tmp_path / "briefs.yaml"), item="attack", root=str(tmp_path / "out"))
    assert runner.video_model(opts) == "kling-video-o1"                      # 清单里的
    assert runner.video_model(opts.model_copy(update={"model": "hub:x"})) == "hub:x"   # --model 优先
    assert runner.video_model(opts.model_copy(update={"item": "idle"})) == "video"     # 都没写


# ---------------------------------------------------------------- 关掉声音
def test_requests_turn_audio_off_unless_params_drop_it() -> None:
    from galley.core.config import ProviderConfig

    provider = UnifiedVideoProvider("hub", ProviderConfig.model_validate(
        {"type": "openai_compatible", "base_url": "https://hub.test/v1", "video_models": ["*"]}), "k")
    frame = Image.new("RGB", (8, 8))
    body, _ = provider.body(VideoRequest(prompt="p", first_frame=frame, duration=6), model="m")
    assert body["generate_audio"] is False
    body, _ = provider.body(VideoRequest(prompt="p", first_frame=frame, duration=6,
                                         params={"generate_audio": None}), model="minimax-h3-max")
    assert "generate_audio" not in body


# ---------------------------------------------------------------- 准备输入
def _strike() -> np.ndarray[Any, Any]:
    """原画上把一只胳膊往右上方伸出去：当"砍到位"的关键帧。"""
    pixels = make_master().copy()
    pixels[8:20, 44:62] = (180, 180, 190, 255)
    return pixels


def test_prepare_places_the_keyframe_like_the_master(tmp_path: Path) -> None:
    raster.save_png(_strike(), tmp_path / "strike.png")
    _path, plain = prepare(tmp_path, "plain", action="attack", key="magenta")
    path, job = prepare(tmp_path, "keyed", action="attack", key="magenta", keyframe=tmp_path / "strike.png")
    assert job["referenceScale"] == plain["referenceScale"] and job["referenceOffset"] == plain["referenceOffset"]
    assert job["keyframe"]["path"] == "keyframe.png"
    with Image.open(path.parent / "keyframe.png") as im:
        assert im.mode == "RGB" and im.size == tuple(job["referenceCanvas"])
    prompt = (path.parent / "prompt.txt").read_text(encoding="utf-8")
    assert "final frame" in prompt and "never move back" in prompt
    # 工作区域包住关键帧里伸出去的胳膊
    assert job["workRegion"][1] <= plain["workRegion"][1] and job["workRegion"][2] >= plain["workRegion"][2]


def test_prepare_rejects_a_keyframe_of_another_shape(tmp_path: Path) -> None:
    raster.save_png(np.zeros((30, 64, 4), np.uint8), tmp_path / "wide.png")
    with pytest.raises(ValueError, match="share one canvas"):
        prepare(tmp_path, "bad", action="attack", key="magenta", keyframe=tmp_path / "wide.png")


# ---------------------------------------------------------------- 生成、倒放、剪辑
def _keyed_job(tmp_path: Path, action: str = "attack") -> J.AnimJob:
    master = tmp_path / "hero.png"
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(master)
    return J.for_action(J.create(master, tmp_path / "out"),
                        AnimAction(id=action, action=action, brief="劈一刀", keyframe=str(tmp_path / "k.png")))


def test_generate_sends_the_keyframe_and_bounces_oneshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_bounce(raw: Path, out: Path) -> Path:
        out.write_bytes(raw.read_bytes() + b"+reversed")
        return out
    monkeypatch.setattr(P, "_bounce", fake_bounce)
    job, video = _keyed_job(tmp_path), FakeVideo()
    _prepared(job)
    plain_key = P.take_key("a bandit chops once", files.sha256_file(job.path(P.INPUT)), profile="video",
                           seconds=P.TAKE_SECONDS, resolution="720p", last_frame=True)
    Image.new("RGB", (32, 32), (255, 0, 0)).save(job.path(P.KEYFRAME))
    P.generate(job, video, tag="t")
    last = video.requests[0].last_frame
    assert last is not None and last.getpixel((0, 0)) == (255, 0, 0)   # 尾帧是关键帧，不是输入图
    take = job.read().takes[0]
    assert take.bounced and take.keyframe and take.prompt_key != plain_key
    assert job.take_path(0).read_bytes() == b"clip1+reversed"
    assert job.path(P.raw_file(take)).read_bytes() == b"clip1"


def test_hold_actions_use_the_keyframe_without_bouncing(tmp_path: Path) -> None:
    job, video = _keyed_job(tmp_path, "defeat"), FakeVideo()
    _prepared(job)
    Image.new("RGB", (32, 32), (255, 0, 0)).save(job.path(P.KEYFRAME))
    P.generate(job, video, tag="t")
    assert video.requests[0].last_frame is not None and not job.read().takes[0].bounced


def test_cut_pins_the_hit_to_the_middle_of_a_bounced_take(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _keyed_job(tmp_path)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"v")
    J.add_take(job, clip, J.Take(file="", bounced=True))
    frames = job.path("finish", "frames")
    frames.mkdir(parents=True)
    for i in range(20):
        (frames / f"{i:04d}.png").write_bytes(b"")
    job = J.finish(job, P.FINISH, "k", {"frames": str(frames)})
    monkeypatch.setattr(P, "_source_fps", lambda job: "24/1")
    calls: list[dict[str, Any]] = []

    def fake_retime(src: Path, out: Path, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps({"suggestedContact": {"sourceIndex": 3}}), encoding="utf-8")
        return {"frames": 8, "durationMs": 700, "suggestedContact": {"sourceIndex": 3}}
    monkeypatch.setattr(retime, "retime_oneshot", fake_retime)
    monkeypatch.setattr(pick, "smear_frames", lambda paths: [{"frame": 2, "why": "piece", "value": 0.3}])
    P.cut(job)
    assert calls[-1]["keys"] == [f"hit=10@{P.KEYFRAME_HIT}+80"]
    assert calls[-1]["skip"] == (2, 17)   # 倒放里的同一帧（20 - 1 - 2）一起跳
