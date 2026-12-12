"""音效在命令行里的用法：galley run --item / regen / fix / qc / final / compare。ComfyUI 用替身，不联网、不花钱。"""
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from galley import cli
from galley.core.paths import REPO_ROOT
from galley.sound import candidates, dsp
from galley.sound.dsp import ProcessParams, QCLimits
from tests.conftest import write_cfg
from tests.sound.test_dsp import hit

runner = CliRunner()
BRIEFS = """asset_type: sound_effect
items:
  - {id: hit_1, brief: 箭钉进木头的一声笃, duration: 0.15}
  - {id: hit_4, brief: 一声脆雷, duration: 0.4}
"""


class FakeComfy:
    """模拟 ComfyUI 跑音效预设：按 gen.duration 存一条候选。"""
    instances: ClassVar[list["FakeComfy"]] = []

    def __init__(self, base_url: str, *a: Any, **k: Any) -> None:
        self.submitted: dict[str, Any] = {}
        FakeComfy.instances.append(self)

    def object_info(self) -> dict[str, Any]:
        return {}

    def submit(self, wf: dict[str, Any]) -> str:
        self.submitted = wf
        return "pid"

    def wait(self, pid: str, timeout: float) -> dict[str, Any]:
        wf = self.submitted
        save, gen, expand = wf["save"]["inputs"], wf["gen"]["inputs"], wf["expand"]["inputs"]
        target = float(gen["duration"])
        src = hit(lead_s=0.02, body_s=candidates.requested_seconds(target))
        y, info, qc = candidates.render(src, target, ProcessParams(), QCLimits())
        record = {"item": expand["item"], "brief": expand["brief"], "duration": target, "prompt": "p",
                  "feedback": [x for x in expand["feedback"].splitlines() if x], "process": info, "qc": qc,
                  "provider": "el", "model": "sfx", "generated_at": "2026-12-10T00:00:00+00:00",
                  "license": {"name": "Terms", "url": "https://x.test"}, "cost": 0.001}
        wav = candidates.save_candidate(Path(save["subfolder"]), save["name"], src, y, record)
        return {"outputs": {"save": {"images": [], "galley_files": [str(wav)]}}}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = write_cfg(tmp_path, comfy_root=str(tmp_path / "comfy"),
                    profiles={"text": ["p:txt"], "sound": ["el:sfx"]},
                    pricing={"el:sfx": {"per_second": 0.002}})
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg))
    (tmp_path / "briefs.yaml").write_text(BRIEFS, encoding="utf-8")
    wf = json.loads((REPO_ROOT / "workflows" / "sound" / "sound_effect.json").read_text(encoding="utf-8"))
    wf["expand"]["inputs"]["briefs_path"] = str(tmp_path / "briefs.yaml")
    wf["style"]["inputs"]["path"] = str(REPO_ROOT / "examples" / "sound" / "style_card.yaml")
    wf["save"]["inputs"].update(subfolder=str(tmp_path / "sfx"), name="sfx")
    (tmp_path / "sfx.json").write_text(json.dumps(wf, ensure_ascii=False), encoding="utf-8")
    FakeComfy.instances = []
    monkeypatch.setattr(cli.common, "ComfyClient", FakeComfy)
    return tmp_path


def _run(*args: str) -> dict[str, Any]:
    r = runner.invoke(cli.app, [*args, "--json"])
    assert r.exit_code == 0, r.output
    out: dict[str, Any] = json.loads(r.stdout)
    return out


def test_run_item_fills_duration_and_reports(project: Path) -> None:
    d = _run("run", "--preset", str(project / "sfx.json"), "--item", "hit_1")
    wf = FakeComfy.instances[-1].submitted
    assert wf["gen"]["inputs"]["duration"] == 0.15 and wf["save"]["inputs"]["name"] == "hit_1"
    assert wf["expand"]["inputs"]["asset_type"] == "sound_effect"
    (row,) = d["sounds"]
    assert row["path"] == str(project / "sfx" / "hit_1_00001.wav") and row["ok"] is True
    assert Path(row["preview"]).is_file()
    rec = json.loads((project / "sfx" / "hit_1_00001.json").read_text())
    assert rec["preset"] == str(project / "sfx.json")


def test_dry_run_and_max_cost(project: Path) -> None:
    r = runner.invoke(cli.app, ["run", "--preset", str(project / "sfx.json"), "--item", "hit_4", "--dry-run"])
    assert r.exit_code == 0 and "估算费用 0.0014 美元" in r.stderr  # 0.4 秒要 0.7 秒 × 0.002
    r = runner.invoke(cli.app, ["run", "--preset", str(project / "sfx.json"), "--item", "hit_4",
                                "--max-cost", "0.001", "--json"])
    assert r.exit_code == 9 and FakeComfy.instances[-1].submitted == {}


def test_regen_fix_qc_final_compare(project: Path) -> None:
    _run("run", "--preset", str(project / "sfx.json"), "--item", "hit_1")
    first = project / "sfx" / "hit_1_00001.wav"
    d = _run("regen", str(first), "--note", "更闷一点")
    wf = FakeComfy.instances[-1].submitted
    assert wf["gen"]["inputs"]["duration"] == 0.15 and wf["expand"]["inputs"]["feedback"] == "更闷一点"
    assert wf["proc"]["inputs"]["source"] == "" and d["sounds"][0]["path"].endswith("hit_1_00002.wav")

    before = first.read_bytes()
    calls = len(FakeComfy.instances)
    d = _run("fix", str(first), "--gain", "-3", "--length", "0.1")
    assert d["sounds"][0]["path"].endswith("hit_1_00003.wav") and d["cost"] == 0.0
    assert first.read_bytes() == before and len(FakeComfy.instances) == calls  # 不经过 ComfyUI

    dsp.write_wav(first, hit(lead_s=0.05, body_s=0.5))
    d = _run("qc", str(first))
    assert d["sounds"][0]["ok"] is False and any("空当" in f for f in d["sounds"][0]["fails"])

    d = _run("final", str(project / "sfx" / "hit_1_00002.wav"))
    assert d["path"] == str(project / "sfx" / "hit_1.wav") and d["credits"].startswith("| hit_1.wav |")

    d = _run("compare", str(first), str(project / "sfx" / "hit_1_00002.wav"))
    assert Path(d["path"]).is_file()


def test_fix_rejects_mixed_options(project: Path) -> None:
    _run("run", "--preset", str(project / "sfx.json"), "--item", "hit_1")
    wav = project / "sfx" / "hit_1_00001.wav"
    r = runner.invoke(cli.app, ["fix", str(wav), "--issue", "1", "--json"])
    assert r.exit_code == 3 and "只对图片有用" in json.loads(r.stdout)["error"]["message"]
    r = runner.invoke(cli.app, ["fix", str(wav), "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "nothing_to_fix"
    png = project / "a.png"
    png.write_bytes(b"")
    r = runner.invoke(cli.app, ["fix", str(png), "--gain", "1", "--json"])
    assert r.exit_code == 3 and "只对音效" in json.loads(r.stdout)["error"]["message"]
