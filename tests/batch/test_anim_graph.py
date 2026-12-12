"""动画的批量：逐个动作处理、初检没过时带修正语句自动重拍、停下来等人接受、导出。处理链用替身。"""
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from galley.anim import job as J
from galley.anim import pipeline, runner
from galley.anim.briefs import load_anim_briefs
from galley.batch import anim_graph as G
from galley.batch.image_graph import BatchStatus
from galley.core.config import Settings
from galley.core.errors import InputError
from galley.core.ledger import Ledger

BRIEFS = """character: hero
master: hero.png
actions:
  - {id: walk, action: walk, brief: 向右走}
  - {id: attack, action: attack, brief: 劈一刀}
"""


class FakeChain:
    """按动作和第几轮决定初检结果：verdicts[动作] 依次是每一轮的 (kept, 换算后的分类)。"""

    def __init__(self, verdicts: dict[str, list[tuple[bool, list[str]]]]) -> None:
        self.verdicts = verdicts
        self.calls: list[dict[str, Any]] = []

    def __call__(self, opts: runner.RunOptions, router: Any, *, tag: str, fixes: list[str] | None = None,
                 feedback: str = "", qc: bool = False) -> J.AnimJob:
        self.calls.append({"item": opts.item, "router": router, "fixes": fixes, "n": opts.n, "tag": tag})
        briefs = load_anim_briefs(Path(opts.briefs))
        base = J.create(briefs.master_path(), Path(opts.root), character=briefs.character)
        job = J.for_action(base, briefs.get(opts.item))
        if router is not None:
            rounds = [c for c in self.calls if c["item"] == opts.item and c["router"] is not None]
            kept, gates = self.verdicts[opts.item][len(rounds) - 1]
            clip = Path(opts.root) / f"{opts.item}{len(rounds)}.mp4"
            clip.parent.mkdir(parents=True, exist_ok=True)
            clip.write_bytes(clip.name.encode())
            index = J.add_take(job, clip, J.Take(file="", prompt_key=str(fixes)))

            def change(r: J.AnimRecord) -> None:
                r.takes[index].gates = {"status": "kept" if kept else "rejected", "gates": gates, "failed": []}
                r.takes[index].score = 0.9 if kept else 0.3
            job.update(change)
        sheet = job.dir / "sheet.png"
        Image.new("RGB", (40, 20), (90, 90, 90)).save(sheet)
        J.finish(job, pipeline.REVIEW, "k", {"sheet": str(sheet), "preview": str(job.dir / "p.gif"), "qc": None})
        return job


class Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                 verdicts: dict[str, list[tuple[bool, list[str]]]]) -> None:
        self.tmp = tmp_path
        Image.new("RGBA", (16, 24), (200, 0, 0, 255)).save(tmp_path / "hero.png")
        (tmp_path / "briefs.yaml").write_text(BRIEFS, encoding="utf-8")
        self.chain = FakeChain(verdicts)
        settings = Settings(comfy_root=tmp_path, config_dir=tmp_path, data_dir=tmp_path / "data")
        self.deps = G.Deps(settings=settings, ledger=Ledger(tmp_path / "data" / "ledger.jsonl", {}),
                           router=object(), chain=self.chain)
        self.exported: list[str] = []

        def export(job: J.AnimJob, *, formats: tuple[str, ...] = ("png",), godot: bool = False,
                   name: str = "") -> J.AnimJob:
            self.exported.append(job.dir.name)
            return J.finish(job, pipeline.PACKAGE, "k", {"package": str(job.dir / "package")})
        monkeypatch.setattr(pipeline, "export", export)
        monkeypatch.setattr(pipeline, "cast_check", lambda jobs: {"status": "pass", "actions": len(jobs)})

    def start(self, **kw: Any) -> BatchStatus:
        data: dict[str, Any] = {"kind": "anim", "batch_id": "hero_set", "briefs": "briefs.yaml", "godot": False,
                                "max_retakes": 2, **kw}
        path = self.tmp / "anim.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        return G.start_batch(path, self.tmp / "batches", deps=self.deps)

    @property
    def dir(self) -> Path:
        return self.tmp / "batches" / "hero_set"


def _items(st: BatchStatus) -> dict[str, Any]:
    return {i.id: i for i in st.items}


def test_failed_gates_retake_with_clauses_then_wait_for_accept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch, {"walk": [(True, [])], "attack": [(False, ["turn"]), (True, [])]})
    st = env.start()
    assert st.stage == "awaiting_selection"
    items = _items(st)
    assert items["walk"].status == "generated" and items["walk"].candidates == 1
    assert items["attack"].status == "generated" and items["attack"].attempts == 2
    retake = [c for c in env.chain.calls if c["item"] == "attack"][1]
    assert retake["fixes"] == ["never-turn"] and retake["tag"] == "hero_set/attack/2"
    assert [n.label for n in st.numbers] == ["walk#1", "attack#1", "attack#2"]
    assert st.sheet_path and Path(st.sheet_path).is_file()


def test_gives_up_when_no_new_clause_helps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch, {"walk": [(False, ["turn"]), (False, ["turn"])], "attack": [(True, [])]})
    st = env.start()
    walk = _items(st)["walk"]
    assert walk.status == "needs_review" and walk.attempts == 2     # 第二轮同样的分类：没有新的修正语句，不再拍


def test_accept_exports_each_action_without_paying(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch, {"walk": [(True, [])], "attack": [(False, ["turn"]), (True, [])]})
    env.start()
    with pytest.raises(InputError, match="恰好选一段"):
        G.resume_batch(env.dir, {"pick": {"walk": [1]}}, deps=env.deps)
    st = G.resume_batch(env.dir, {"pick": {"walk": [1], "attack": [1]}}, deps=env.deps)
    assert st.stage == "finished" and st.manifest_path
    assert sorted(env.exported) == ["attack", "walk"]
    finals = [c for c in env.chain.calls if c["router"] is None]
    assert len(finals) == 2 and all(c["fixes"] is None for c in finals)
    attack = J.open_job(env.dir / "anim" / "hero" / "attack").read()
    assert attack.accepted == 0                                            # 接受的是第 1 段（从 0 数）


def test_rerun_adds_takes_for_the_same_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch, {"walk": [(True, []), (True, [])], "attack": [(True, [])]})
    env.start()
    st = G.rerun_batch(env.dir, ["walk"], deps=env.deps)
    assert st.stage == "awaiting_selection" and _items(st)["walk"].candidates == 2
    assert [c["n"] for c in env.chain.calls if c["item"] == "walk"] == [1, 2]


def test_batch_cli_dispatches_on_kind(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("kind: anim\nbatch_id: x\n", encoding="utf-8")
    assert G.is_anim_manifest(path)
    path.write_text("batch_id: x\nworkflow: w.json\n", encoding="utf-8")
    assert not G.is_anim_manifest(path) and not G.is_anim_batch(tmp_path)
