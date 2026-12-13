"""分段拍：几张关键帧按顺序各拍一段、接起来（2026-12-13《三国守御录》第六份请求）。云端一律用假的。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from galley.anim import job as J
from galley.anim import pick, retime
from galley.anim import pipeline as P
from galley.anim import video as AV
from galley.anim.briefs import AnimAction, KeyPose, parse_anim_briefs
from galley.core.errors import InputError
from galley.image import raster
from galley.providers.base import VideoRequest
from tests.anim.test_pipeline import FakeChat, FakeVideo
from tests.anim.test_register import make_master, prepare

BRIEFS = """character: guanyu
master: guanyu.png
actions:
  - id: attack
    action: attack
    brief: 抡刀劈下
    keyframes:
      - {image: keys/windup.png, brief: 把刀抡到头顶, share: 0.6}
      - {image: keys/strike.png, brief: 弓步劈到右前方, hit: true}
"""


# ---------------------------------------------------------------- 清单
def test_briefs_read_keyframes_relative_to_the_list(tmp_path: Path) -> None:
    attack = parse_anim_briefs(BRIEFS, folder=tmp_path).get("attack")
    assert attack.segments == 2
    assert [k.image for k in attack.keyframes or []] == [
        str((tmp_path / "keys" / n).resolve()) for n in ("windup.png", "strike.png")]
    assert attack.shares() == pytest.approx([0.6, 0.4])   # 没写的平分剩下的
    assert AnimAction(id="a", action="attack", brief="b",
                      keyframes=[KeyPose(image="x", brief="y")]).shares() is None


@pytest.mark.parametrize(("change", "message"), [
    ("brief: 抡刀劈下\n    keyframe: k.png", "只能写一个"),
    ("action: attack", "action: idle"),
    ("hit: true}", "share: 0.5}"),
    ("brief: 把刀抡到头顶, share: 0.6}", "brief: 把刀抡到头顶, share: 0.6, hit: true}"),
])
def test_briefs_reject_bad_keyframes(tmp_path: Path, change: str, message: str) -> None:
    if change.startswith("action"):
        text, expect = BRIEFS.replace(change, message), "循环动作"
    elif change.startswith("hit"):
        text, expect = BRIEFS.replace(change, message), "超过 1"
    elif "keyframe: k.png" in change:
        text, expect = BRIEFS.replace("brief: 抡刀劈下", change), message
    else:
        text, expect = BRIEFS.replace(change, message), "最后一张"
    with pytest.raises(InputError, match=expect):
        parse_anim_briefs(text, folder=tmp_path)


# ---------------------------------------------------------------- 准备输入
def _pose(dx: int) -> np.ndarray[Any, Any]:
    pixels = make_master().copy()
    pixels[8:20, 44 + dx:62] = (180, 180, 190, 255)
    return pixels


def test_prepare_writes_one_prompt_and_keyframe_per_segment(tmp_path: Path) -> None:
    raster.save_png(_pose(0), tmp_path / "windup.png")
    raster.save_png(_pose(6), tmp_path / "strike.png")
    _path, plain = prepare(tmp_path, "plain", action="attack", key="magenta")
    path, job = prepare(tmp_path, "seg", action="attack", key="magenta",
                        keyframes=[tmp_path / "windup.png", tmp_path / "strike.png"],
                        segment_extras=["swings the blade overhead", "steps and chops"], segment_duration=4)
    folder = path.parent
    assert job["referenceScale"] == plain["referenceScale"] and job["referenceOffset"] == plain["referenceOffset"]
    assert [k["path"] for k in job["keyframes"]] == ["keyframe_01.png", "keyframe_02.png"]
    assert [(s["first"], s["last"]) for s in job["segments"]] == [
        ("input.png", "keyframe_01.png"), ("keyframe_01.png", "keyframe_02.png")]
    first = (folder / "segment_01.txt").read_text(encoding="utf-8")
    second = (folder / "segment_02.txt").read_text(encoding="utf-8")
    assert "part 1 of 2" in first and "swings the blade overhead" in first and "steps and chops" not in first
    assert "part 2 of 2" in second and "4-second take" in second
    assert "# segment 2" in (folder / "prompt.txt").read_text(encoding="utf-8")
    assert job["workRegion"][2] >= plain["workRegion"][2]   # 包住伸出去的胳膊


def test_prepare_refuses_both_keyframe_forms(tmp_path: Path) -> None:
    raster.save_png(_pose(0), tmp_path / "k.png")
    with pytest.raises(ValueError, match="either keyframe or keyframes"):
        prepare(tmp_path, "bad", action="attack", keyframe=tmp_path / "k.png", keyframes=[tmp_path / "k.png"])


# ---------------------------------------------------------------- 扩写
def _segment_job(tmp_path: Path, action: str = "attack") -> J.AnimJob:
    master = tmp_path / "hero.png"
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(master)
    poses = [KeyPose(image=str(tmp_path / "k1.png"), brief="抡到头顶"),
             KeyPose(image=str(tmp_path / "k2.png"), brief="劈到右前方")]
    return J.for_action(J.create(master, tmp_path / "out"),
                        AnimAction(id=action, action=action, brief="抡刀劈下", keyframes=poses))


def test_expand_asks_once_per_segment_and_keeps_segment_notes_apart(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P, "action_note", lambda action: "ONE compact attack")
    job, chat = _segment_job(tmp_path), FakeChat()
    P.expand(job, chat, tag="t")
    assert chat.calls == 3   # 整个动作一次（主体、朝向），每段一次
    prompt = job.read().prompt
    assert prompt is not None and [s["brief"] for s in prompt["segments"]] == ["抡到头顶", "劈到右前方"]
    P.expand(job, chat, tag="t")
    assert chat.calls == 3
    P.expand(job, chat, tag="t", segment_fixes={1: ["never-turn"]}, segment_feedback={1: "刀头再低一点"})
    assert chat.calls == 4   # 只有第 2 段要重问
    segments = (job.read().prompt or {})["segments"]
    assert segments[1]["fixes"] == ["never-turn"] and "RIGHT" in segments[1]["extra"]
    assert segments[0]["fixes"] == [] and "RIGHT" not in segments[0]["extra"]
    P.expand(job, chat, tag="t")   # 没给的段沿用上次记下的
    assert (job.read().prompt or {})["segments"][1]["feedback"] == "刀头再低一点" and chat.calls == 4


# ---------------------------------------------------------------- 生成和接起来
def _segments_prepared(job: J.AnimJob) -> None:
    prep = job.path(P.PREPARE)
    prep.mkdir(exist_ok=True)
    for name, colour in (("input.png", (0, 255, 0)), ("keyframe_01.png", (255, 0, 0)),
                         ("keyframe_02.png", (0, 0, 255))):
        Image.new("RGB", (32, 32), colour).save(prep / name)
    segments = []
    for i, (first, last) in enumerate((("input.png", "keyframe_01.png"), ("keyframe_01.png", "keyframe_02.png"))):
        (prep / f"segment_0{i + 1}.txt").write_text(f"part {i + 1}", encoding="utf-8")
        segments.append({"first": first, "last": last, "durationS": 4.0,
                         "prompt": {"path": f"segment_0{i + 1}.txt"}})
    job.path(P.PROMPT).write_text("both parts", encoding="utf-8")
    (prep / P.JOB_NAME).write_text(json.dumps({"segments": segments, "keyframes": [
        {"path": "keyframe_01.png", "sha256": "a"}, {"path": "keyframe_02.png", "sha256": "b"}]}), encoding="utf-8")


@pytest.fixture
def fake_join(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    joins: list[list[str]] = []

    def join(parts: list[Path], out: Path, *, bounce: bool = False) -> dict[str, Any]:
        joins.append([Path(p).name for p in parts])
        out.write_bytes(b"+".join(Path(p).read_bytes() for p in parts) + (b"+reversed" if bounce else b""))
        return {"path": str(out), "frames": 40, "marks": [0.2, 0.475]}
    monkeypatch.setattr(AV, "join", join)
    return joins


def _colour(image: Image.Image | None) -> Any:
    assert image is not None
    return image.getpixel((0, 0))


def test_generate_shoots_each_segment_and_joins_them(tmp_path: Path, fake_join: list[list[str]]) -> None:
    job, video = _segment_job(tmp_path), FakeVideo()
    _segments_prepared(job)
    P.generate(job, video, tag="t")
    firsts = [_colour(r.first_frame) for r in video.requests]
    lasts = [_colour(r.last_frame) for r in video.requests]
    assert firsts == [(0, 255, 0), (255, 0, 0)] and lasts == [(255, 0, 0), (0, 0, 255)]
    assert [r.duration for r in video.requests] == [4, 4] and [r.prompt for r in video.requests] == ["part 1", "part 2"]
    record = job.read()
    assert [(p.segment, p.file) for p in record.parts] == [(0, "parts/seg1_01.mp4"), (1, "parts/seg2_01.mp4")]
    assert record.cost == pytest.approx(1.7)   # 钱记在每段上，接成的那段不再记
    take = record.takes[0]
    assert take.source == "joined" and take.bounced and take.cost == 0 and take.marks == [0.2, 0.475]
    assert take.parts == ["parts/seg1_01.mp4", "parts/seg2_01.mp4"]
    assert job.take_path(0).read_bytes() == b"clip1+clip2+reversed"
    assert job.path(P.placement_dir(take), P.JOB_NAME).is_file()   # 这段视频按它自己的摆放对位

    P.generate(job, video, tag="t")   # 同样的请求不再花钱
    assert len(video.requests) == 2 and len(job.read().takes) == 1


def test_reroll_one_segment_keeps_the_other(tmp_path: Path, fake_join: list[list[str]]) -> None:
    job, video = _segment_job(tmp_path), FakeVideo()
    _segments_prepared(job)
    P.generate(job, video, tag="t")
    P.generate(job, video, tag="t", reroll=[1])
    assert len(video.requests) == 3 and _colour(video.requests[2].first_frame) == (255, 0, 0)
    assert fake_join[-1] == ["seg1_01.mp4", "seg2_02.mp4"]
    assert job.read().takes[1].parts == ["parts/seg1_01.mp4", "parts/seg2_02.mp4"]


def test_hold_actions_join_without_bouncing(tmp_path: Path, fake_join: list[list[str]]) -> None:
    job = _segment_job(tmp_path, "defeat")
    _segments_prepared(job)
    P.generate(job, FakeVideo(), tag="t")
    assert not job.read().takes[0].bounced and job.take_path(0).read_bytes() == b"clip1+clip2"


def test_reroll_needs_a_segmented_action(tmp_path: Path) -> None:
    from tests.anim.test_pipeline import _job, _prepared

    job = _job(tmp_path)
    _prepared(job)
    with pytest.raises(InputError, match="不是分段拍"):
        P.generate(job, FakeVideo(), tag="t", reroll=[0])


@pytest.mark.skipif(not AV.ffmpeg_path() or not AV.ffprobe_path(), reason="ffmpeg/ffprobe not found")
def test_join_drops_the_shared_frame_and_bounces(tmp_path: Path) -> None:
    clips = []
    for i, colour in enumerate(("red", "blue")):
        clip = tmp_path / f"p{i}.mp4"
        subprocess.run([AV.ffmpeg_path(), "-y", "-v", "error", "-f", "lavfi", "-i",
                        f"color=c={colour}:size=64x48:rate=24:duration=0.5", "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", str(clip)], check=True, capture_output=True)
        clips.append(clip)
    out = AV.join(clips, tmp_path / "joined.mp4", bounce=True)
    info = AV.probe(out["path"])
    assert info["nb_frames"] == out["frames"] == 2 * (12 + 11)   # 第二段的第一帧去掉了
    assert out["marks"] == pytest.approx([11 / 46, 22 / 46], abs=1e-4)
    frames = [f.astype(int) for f in AV.decode_rgba(Path(out["path"]))]
    assert frames[0][0, 0, 0] > 200 and frames[22][0, 0, 2] > 200 and frames[-1][0, 0, 0] > 200


# ---------------------------------------------------------------- 剪辑
def test_share_keys_pin_middle_keyframes() -> None:
    assert P.share_keys([0.2, 0.475], [0.6, 0.4], count=40, point=0.4, hit=20) == ["key1=8@0.24"]
    assert P.share_keys([0.2, 0.475], [0.6, 0.4], count=40, point=0.4, hit=5) == []   # 落在打击点之后就不钉


def test_segment_of_mirrors_the_bounced_half() -> None:
    marks = [0.2, 0.475]
    assert [P.segment_of(i, marks, 40) for i in (0, 8, 9, 19, 21, 30, 39)] == [0, 0, 1, 1, 1, 0, 0]


def test_cut_adds_share_keys_for_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    master = tmp_path / "hero.png"
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(master)
    poses = [KeyPose(image="a", brief="抡", share=0.6), KeyPose(image="b", brief="劈")]
    job = J.for_action(J.create(master, tmp_path / "out"),
                       AnimAction(id="attack", action="attack", brief="b", keyframes=poses))
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"v")
    J.add_take(job, clip, J.Take(file="", bounced=True, marks=[0.2, 0.475], parts=["x", "y"]))
    frames = job.path("finish", "frames")
    frames.mkdir(parents=True)
    for i in range(40):
        (frames / f"{i:04d}.png").write_bytes(b"")
    job = J.finish(job, P.FINISH, "k", {"frames": str(frames)})
    monkeypatch.setattr(P, "_source_fps", lambda job: "24/1")
    monkeypatch.setattr(pick, "smear_frames", lambda paths: [{"frame": 8, "why": "piece", "value": 0.3}])
    calls: list[dict[str, Any]] = []

    def fake_retime(src: Path, out: Path, **kw: Any) -> dict[str, Any]:
        calls.append(kw)
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text("{}", encoding="utf-8")
        return {"frames": 8, "durationMs": 700}
    monkeypatch.setattr(retime, "retime_oneshot", fake_retime)
    P.cut(job)
    assert calls[-1]["keys"] == [f"hit=20@{P.KEYFRAME_HIT}+80", "key1=8@0.24"]
    assert 8 not in calls[-1]["skip"] and 31 in calls[-1]["skip"]   # 钉住的关键帧不跳，倒放里的镜像照跳


# ---------------------------------------------------------------- 看图质检
def test_segment_qc_brief_names_cells_and_the_seam() -> None:
    action = AnimAction(id="a", action="attack", brief="抡刀劈下",
                        keyframes=[KeyPose(image="a", brief="抡到头顶"), KeyPose(image="b", brief="劈下")])
    cells = [(0, False), (0, False), (1, False), (1, False), (1, True), (0, True)]
    text = P.segment_qc_brief(action, "抡刀劈下", cells, bounced=True)
    assert "第 1 段（第 1–2 格）只做这一步：抡到头顶" in text and "第 2 段（第 3–4 格）" in text
    assert "第 2 格和第 3 格之间" in text and "第 5 格以后是整段倒放" in text
    assert P.issue_segments("第 3–4 帧刀反了", cells) == [2]
    assert P.issue_segments("第 2 格和第 3 格之间跳了一下", cells) == [1, 2]


def test_provider_raises_short_requests_to_the_model_minimum() -> None:
    from galley.core.config import ProviderConfig
    from galley.providers.video.unified import UnifiedVideoProvider

    provider = UnifiedVideoProvider("hub", ProviderConfig.model_validate(
        {"type": "openai_compatible", "base_url": "https://hub.test/v1", "video_models": ["*"]}), "k")
    frame = Image.new("RGB", (8, 8))
    body, _ = provider.body(VideoRequest(prompt="p", first_frame=frame, duration=4, params={"min_seconds": 5}),
                            model="m")
    assert body["duration"] == 5 and "min_seconds" not in body
    body, _ = provider.body(VideoRequest(prompt="p", first_frame=frame, duration=4), model="m")
    assert body["duration"] == 4
