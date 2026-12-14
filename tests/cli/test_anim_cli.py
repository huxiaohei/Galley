"""galley anim：估价、选项的保存和沿用、不花钱的命令不许调模型。处理链用替身，不联网、不解视频。"""
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from galley import cli
from galley.anim import job as J
from galley.anim import pipeline
from galley.anim import runner as anim_runner
from galley.core.errors import InputError
from tests.conftest import write_cfg

runner = CliRunner()
BRIEFS = """character: hero
master: hero.png
actions:
  - {id: attack, action: attack, brief: 劈一刀}
"""


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = write_cfg(tmp_path, profiles={"text": ["aihubmix:txt"], "vision": ["aihubmix:txt"],
                                        "video": ["aihubmix:wan2.7-i2v"]},
                    pricing={"aihubmix:wan2.7-i2v": {"per_second": 0.1}}, data_dir=str(tmp_path / "data"))
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg))
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(tmp_path / "hero.png")
    (tmp_path / "briefs.yaml").write_text(BRIEFS, encoding="utf-8")
    return tmp_path


def _fake_chain(calls: list[dict[str, Any]]) -> Any:
    def chain(opts: anim_runner.RunOptions, router: Any, *, tag: str, fixes: list[str] | None = None,
              feedback: str = "", qc: bool = False, **segment: Any) -> J.AnimJob:
        calls.append({"opts": opts, "router": router, "fixes": fixes, "feedback": feedback, "qc": qc, **segment})
        root = Path(opts.root)
        base = J.create(root.parent / "hero.png", root, character="hero")
        from galley.anim.briefs import AnimAction
        job = J.for_action(base, AnimAction(id="attack", action="attack", brief="劈一刀"))
        if not job.read().takes:
            clip = root.parent / "clip.mp4"
            clip.write_bytes(b"video")
            J.add_take(job, clip, J.Take(file="", source="loaded"))
        J.finish(job, pipeline.CUT, "k", {"kind": "oneshot", "frames": 8, "duration_ms": 667})
        J.finish(job, pipeline.REVIEW, "k", {"sheet": "s.png", "preview": "p.gif", "qc": None})
        return job
    return chain


def test_dry_run_estimates_video_seconds(setup: Path) -> None:
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--n", "2",
                                "--no-qc", "--dry-run", "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["dry_run"] and data["estimate"] == pytest.approx(2 * 6 * 0.1)


def test_max_cost_stops_before_paying(setup: Path) -> None:
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--no-qc",
                                "--max-cost", "0.1", "--json"])
    assert r.exit_code == 9, r.output


def test_unknown_item_is_a_local_error(setup: Path) -> None:
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "walk", "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "unknown_item"


def test_run_saves_options_and_recut_reuses_them(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(anim_runner, "run_chain", _fake_chain(calls))
    clip = setup / "given.mp4"
    clip.write_bytes(b"v")
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--clip", str(clip),
                                "--out", str(setup / "out"), "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    folder = Path(data["job"])
    assert data["accepted"] == 1 and data["cut"]["frames"] == 8 and data["sheet"] == "s.png"
    saved = json.loads((folder / anim_runner.OPTIONS).read_text(encoding="utf-8"))
    assert saved["clips"] == [str(clip.resolve())] and saved["item"] == "attack"

    r = runner.invoke(cli.app, ["anim", "recut", str(folder), "--seconds", "0.6", "--hit", "0.35", "--json"])
    assert r.exit_code == 0, r.output
    last = calls[-1]
    assert last["router"] is None and last["opts"].cut_seconds == 0.6 and last["opts"].hit == 0.35
    assert last["opts"].clips == saved["clips"]          # 没改的选项照旧
    again = json.loads((folder / anim_runner.OPTIONS).read_text(encoding="utf-8"))
    assert again["cut_seconds"] == 0.6


def test_run_keeps_options_when_a_later_step_fails(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(opts: anim_runner.RunOptions, router: Any, **_: Any) -> J.AnimJob:
        raise ValueError("no gait period: the motion does not repeat")
    monkeypatch.setattr(anim_runner, "run_chain", broken)
    clip = setup / "given.mp4"
    clip.write_bytes(b"v")
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--clip", str(clip),
                                "--out", str(setup / "out"), "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "anim_step_failed"
    saved = list((setup / "out").rglob(anim_runner.OPTIONS))
    assert len(saved) == 1 and saved[0].parent.name == "attack"   # 视频已经花了钱，retake、recut 还能接着做
    _, opts = anim_runner.load_options(saved[0].parent)
    assert opts.item == "attack" and opts.clips == [str(clip.resolve())]


def test_retake_needs_something_to_change_and_a_generated_job(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anim_runner, "run_chain", _fake_chain([]))
    clip = setup / "given.mp4"
    clip.write_bytes(b"v")
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--clip", str(clip),
                                "--out", str(setup / "out"), "--json"])
    folder = json.loads(r.stdout)["job"]
    r = runner.invoke(cli.app, ["anim", "retake", folder, "--fix", "never-turn", "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "anim_clip_job"


def test_commands_need_a_run_folder(setup: Path) -> None:
    for args in (["recut", str(setup)], ["accept", str(setup), "--take", "1"], ["final", str(setup)]):
        r = runner.invoke(cli.app, ["anim", *args, "--json"])
        assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "anim_no_options", args


def test_free_commands_refuse_to_call_models() -> None:
    with pytest.raises(InputError, match="花钱"):
        anim_runner.need(None).chat("text", [], tag="t")


def test_model_option_and_brief_model_drive_the_estimate(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import write_cfg

    cfg = write_cfg(setup, providers={"aihubmix": {"type": "openai_compatible", "base_url": "https://example.test/v1",
                                                   "api_key_env": "GALLEY_API_KEY",
                                                   "video_models": ["wan2.7-i2v", "kling-*"]}},
                    profiles={"text": ["aihubmix:txt"], "vision": ["aihubmix:txt"], "video": ["aihubmix:wan2.7-i2v"]},
                    pricing={"aihubmix:wan2.7-i2v": {"per_second": 0.1},
                             "aihubmix:kling-video-o1": {"per_second": 0.2}}, data_dir=str(setup / "data"))
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg))
    args = ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--no-qc", "--dry-run", "--json"]
    r = runner.invoke(cli.app, [*args, "--model", "kling-video-o1"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["model"] == "kling-video-o1" and data["estimate"] == pytest.approx(6 * 0.2)
    (setup / "briefs.yaml").write_text(BRIEFS.replace("brief: 劈一刀}", "brief: 劈一刀, model: kling-video-o1}"),
                                       encoding="utf-8")
    data = json.loads(runner.invoke(cli.app, args).stdout)
    assert data["model"] == "kling-video-o1" and data["estimate"] == pytest.approx(6 * 0.2)


SEGMENT_BRIEFS = """character: hero
master: hero.png
actions:
  - id: attack
    action: attack
    brief: 抡刀劈下
    keyframes:
      - {image: k1.png, brief: 抡到头顶}
      - {image: k2.png, brief: 劈下}
"""


def test_dry_run_lists_each_segment(setup: Path) -> None:
    (setup / "briefs.yaml").write_text(SEGMENT_BRIEFS, encoding="utf-8")
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--no-qc",
                                "--dry-run", "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    rows = [(s["segment"], s["brief"], s["seconds"]) for s in data["segments"]]
    assert rows == [(1, "抡到头顶", 4.0), (2, "劈下", 4.0)]
    assert data["segments"][0]["estimate"] == pytest.approx(0.4)
    assert data["estimate"] == pytest.approx(2 * 4 * 0.1)   # 两段各 4 秒，不是一段 6 秒


def test_retake_one_segment(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (setup / "briefs.yaml").write_text(SEGMENT_BRIEFS, encoding="utf-8")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(anim_runner, "run_chain", _fake_chain(calls))
    opts = anim_runner.RunOptions(briefs=str(setup / "briefs.yaml"), item="attack", root=str(setup / "out"))
    folder = anim_runner.action_job(opts).dir
    anim_runner.save_options(folder, opts)
    r = runner.invoke(cli.app, ["anim", "retake", str(folder), "--segment", "2", "--fix", "never-turn",
                                "--note", "刀头低一点", "--json"])
    assert r.exit_code == 0, r.output
    last = calls[-1]
    assert last["segment"] == 1 and last["segment_fixes"] == ["never-turn"] and last["segment_feedback"] == "刀头低一点"
    assert last["fixes"] == [] and last["feedback"] == ""   # 整个动作的那份不动
    r = runner.invoke(cli.app, ["anim", "retake", str(folder), "--segment", "3", "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "anim_bad_segment"


def test_final_passes_the_key_residue_override(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(anim_runner, "run_chain", _fake_chain([]))
    clip = setup / "given.mp4"
    clip.write_bytes(b"v")
    r = runner.invoke(cli.app, ["anim", "run", str(setup / "briefs.yaml"), "--item", "attack", "--clip", str(clip),
                                "--out", str(setup / "out"), "--json"])
    folder = json.loads(r.stdout)["job"]
    seen: list[bool] = []

    def export(job: J.AnimJob, *, formats: tuple[str, ...], godot: bool, name: str,
               allow_key_residue: bool) -> J.AnimJob:
        seen.append(allow_key_residue)
        return J.finish(job, pipeline.PACKAGE, "k", {"package": "p", "godot": None})

    monkeypatch.setattr(pipeline, "export", export)
    for extra, expected in (([], False), (["--allow-key-residue"], True)):
        r = runner.invoke(cli.app, ["anim", "final", folder, *extra, "--json"])
        assert r.exit_code == 0, r.output
        assert seen[-1] is expected
