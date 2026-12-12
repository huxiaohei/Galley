"""动画任务目录和动作清单。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from galley.anim import job as J
from galley.anim.briefs import ACTION_KINDS, AnimAction, load_anim_briefs, parse_anim_briefs
from galley.core.errors import InputError

REPO = Path(__file__).resolve().parents[2]


def _master(path: Path, colour: tuple[int, int, int, int] = (200, 40, 40, 255)) -> Path:
    Image.new("RGBA", (32, 48), colour).save(path)
    path.with_suffix(".json").write_text(json.dumps({"item": "hero", "brief": "拿刀的英雄"}), encoding="utf-8")
    return path


def test_example_briefs_parse() -> None:
    briefs = load_anim_briefs(REPO / "examples/anim/briefs.yaml")
    assert briefs.character == "hj_boss_guanhai" and briefs.master_path().is_file()
    attack = briefs.get("attack")
    assert attack.kind == "oneshot" and attack.seconds == 0.7 and attack.hit == 0.4
    assert briefs.get("walk").kind == "loop" and briefs.get("defeat").kind == "hold"
    assert set(ACTION_KINDS) >= {a.action for a in briefs.actions}


@pytest.mark.parametrize("bad", [
    "character: a\nmaster: m.png\nactions: [{id: x, action: dance, brief: b}]",
    "character: a\nmaster: m.png\nactions: [{id: x, action: walk, brief: b}, {id: x, action: run, brief: c}]",
    "character: a\nmaster: m.png\nactions: [{id: x, action: attack, brief: b, hit: 1.5}]",
    "character: a\nmaster: m.png\nkey: magenta\nactions: [{id: x, action: walk, brief: b}]",
    "character: a\nmaster: m.png\nactions: [{id: 'a b', action: walk, brief: b}]",
    "items: []",
])
def test_bad_briefs_are_refused(bad: str) -> None:
    with pytest.raises(InputError):
        parse_anim_briefs(bad, folder=Path("."))


def test_unknown_item_lists_choices() -> None:
    briefs = parse_anim_briefs("character: a\nmaster: m.png\nactions: [{id: x, action: walk, brief: b}]",
                               folder=Path("."))
    with pytest.raises(InputError) as e:
        briefs.get("y")
    assert e.value.details == {"available": ["x"]}


def test_master_and_action_dirs(tmp_path: Path) -> None:
    master = _master(tmp_path / "hero.png")
    out = tmp_path / "out"
    base = J.create(master, out, key="#00ff00")
    assert base.dir == (out / "hero" / J.MASTER_DIR).resolve()
    record = base.read()
    assert record.character == "hero" and record.master_brief == "拿刀的英雄" and record.key == "#00ff00"
    attack = J.for_action(base, AnimAction(id="attack", action="attack", brief="劈"))
    assert attack.dir.name == "attack" and (attack.dir / J.MASTER).is_file()
    assert attack.read().action is not None and attack.stage == "action"
    # 同一个原画、同一个动作再来一次：还是同一个目录，指纹不变
    again = J.for_action(J.create(master, out, key="#00ff00"), AnimAction(id="attack", action="attack", brief="劈"))
    assert again == attack
    # 改了动作描述：指纹变了，下游失效
    other = J.for_action(base, AnimAction(id="attack", action="attack", brief="横扫"))
    assert other.token != attack.token


def test_takes_and_step_cache(tmp_path: Path) -> None:
    master = _master(tmp_path / "hero.png")
    job = J.for_action(J.create(master, tmp_path / "out"), AnimAction(id="walk", action="walk", brief="走"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    first = J.add_take(job, clip, J.Take(file="", cost=0.7, seconds=5))
    second = J.add_take(job, clip, J.Take(file="", cost=0.7, seconds=5, score=0.9))
    assert (first, second) == (0, 1) and job.read().cost == pytest.approx(1.4)
    assert job.take_path(1).name == "take_02.mp4" and job.accepted_take()[0] == 1

    out, key, done = J.cached(job, "matte", {"soft": 2})
    assert done is None
    J.fresh_dir(out)
    keyed = J.finish(job, "matte", key, {"frames": 3})
    assert keyed.stage == "matte" and keyed.token == key
    assert J.cached(job, "matte", {"soft": 2})[2] == {"frames": 3}
    assert J.cached(job, "matte", {"soft": 3})[2] is None
    shutil.rmtree(out)
    assert J.cached(job, "matte", {"soft": 2})[2] is None   # 输出没了就重算


def test_new_master_retires_old_work(tmp_path: Path) -> None:
    master = _master(tmp_path / "hero.png")
    out = tmp_path / "out"
    job = J.for_action(J.create(master, out), AnimAction(id="walk", action="walk", brief="走"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    J.add_take(job, clip, J.Take(file=""))
    _master(master, (10, 10, 200, 255))
    fresh = J.for_action(J.create(master, out), AnimAction(id="walk", action="walk", brief="走"))
    assert fresh.dir == job.dir and fresh.read().takes == []
    assert len(list((job.dir / "_old").glob("*/takes/take_01.mp4"))) == 1
    with pytest.raises(InputError):
        fresh.accepted_take()
