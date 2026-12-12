"""动画节点：审阅面板的数据、初检报告的文字，以及几个节点的输入声明。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from galley.anim import job as J
from galley.anim.briefs import AnimAction
from galley.nodes.anim import review, steps
from galley.nodes.anim.common import ANIM


def _job(tmp_path: Path) -> J.AnimJob:
    master = tmp_path / "hero.png"
    Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(master)
    job = J.for_action(J.create(master, tmp_path / "out"),
                       AnimAction(id="attack", action="attack", brief="劈一刀"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    for _ in range(2):
        J.add_take(job, clip, J.Take(file="", source="generated", prompt_key="k", model="m"))
    gates = [({"status": "rejected", "failed": ["identity-calm"], "gates": ["identity"]}, 0.4),
             ({"status": "kept", "failed": [], "gates": []}, 0.9)]

    def change(r: J.AnimRecord) -> None:
        for take, (g, score) in zip(r.takes, gates, strict=True):
            take.gates = g
            take.score = score
        r.takes[0].qc = {"issues": [{"level": "must", "text": "脸被刀挡住", "clause": "face-visible"}]}
    job.update(change)
    return job


def test_panel_lists_takes_and_suggests_clauses(tmp_path: Path) -> None:
    job = _job(tmp_path)
    data = review.panel(job)
    assert data["accepted"] == 1 and not data["pinned"] and data["kind"] == "oneshot"
    first = data["takes"][0]
    assert first["failed"] == ["identity-calm"] and first["suggested"][0] == "identity-lock"
    assert "face-visible" in first["suggested"]
    assert data["labels"]["face-visible"]


def test_gates_text_marks_the_chosen_take(tmp_path: Path) -> None:
    text = steps._gates_text(_job(tmp_path))
    lines = text.splitlines()
    assert lines[0].startswith(" 第 1 段") and "identity-calm" in lines[0]
    assert lines[1].startswith(" 第 2 段") and "0.90" in lines[1]


def test_step_nodes_take_and_return_the_job() -> None:
    for node in (steps.GalleyAnimPrepare, steps.GalleyAnimGates, steps.GalleyAnimMatte, steps.GalleyAnimRegister,
                 steps.GalleyAnimFinish, steps.GalleyAnimCut, review.GalleyAnimReview):
        assert node.RETURN_TYPES[0] == ANIM
        assert node.INPUT_TYPES()["required"]["anim"][0] == ANIM
    assert review.GalleyAnimExport.OUTPUT_NODE
