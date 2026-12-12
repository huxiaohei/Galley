"""序列帧在命令行里的用法：galley run --item（序列帧的项）/ galley slice / galley final。

ComfyUI 用替身，不联网、不花钱。
"""
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from PIL import Image
from typer.testing import CliRunner

from galley import cli
from galley.core.paths import REPO_ROOT
from galley.image import sprite_sheet as sprite
from tests.conftest import write_cfg
from tests.image.test_sprite_sheet import WALK, make_sheet

runner = CliRunner()
BRIEFS = """items:
  - id: walk
    cols: 3
    rows: 2
    anchor: bottom
    loop: true
    fps: 10
    same_as_ref: true
    brief: 士兵向右走路
    frames: [一, 二, 三, 四, 五%s]
  - id: boom
    cols: 2
    rows: 2
    brief: 炸开
    frames: [一, 二, 三, 四]
"""


class FakeComfy:
    """模拟 ComfyUI 里「保存资产」做的事：存一张序列图，按 sheet 节点上的切法在旁边写对齐图和预览动图。"""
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
        save, sheet = wf["save"]["inputs"], wf["sheet"]["inputs"]
        folder = Path(save["subfolder"])
        folder.mkdir(parents=True, exist_ok=True)
        png = folder / f"{save['name']}_00001.png"
        make_sheet(WALK).save(png)
        spec = sprite.make_spec(**{k: sheet[k] for k in ("cols", "rows", "anchor", "fps", "loop", "background")})
        record = {"brief": wf["expand"]["inputs"]["brief"], "item": wf["expand"]["inputs"]["item"],
                  "size": wf["gen"]["inputs"]["size"], "file": png.name, "sheet": sprite.process(png, spec)}
        png.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return {"outputs": {"save": {"images": [], "galley_files": [str(png)]}}}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = write_cfg(tmp_path, comfy_root=str(tmp_path / "comfy"),
                    profiles={"image": ["p:img"], "image_edit": ["p:edit"], "text": ["p:txt"], "vision": ["p:vis"]},
                    pricing={"p:img": {"per_image": 0.04}, "p:edit": {"per_image": 0.05}})
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg))
    (tmp_path / "briefs.yaml").write_text(BRIEFS % ", 六", encoding="utf-8")
    wf = json.loads((REPO_ROOT / "workflows" / "image" / "sprite_sheet.json").read_text(encoding="utf-8"))
    wf["expand"]["inputs"]["briefs_path"] = str(tmp_path / "briefs.yaml")
    wf["sheet"]["inputs"]["background"] = "#6a994e"
    wf["save"]["inputs"].update(subfolder=str(tmp_path / "imgs"), name="anim")
    (tmp_path / "anim.json").write_text(json.dumps(wf, ensure_ascii=False), encoding="utf-8")
    FakeComfy.instances = []
    monkeypatch.setattr(cli.common, "ComfyClient", FakeComfy)
    return tmp_path


def _run(*args: str) -> dict[str, Any]:
    r = runner.invoke(cli.app, [*args, "--json"])
    assert r.exit_code == 0, r.output
    out: dict[str, Any] = json.loads(r.stdout)
    return out


def test_run_sheet_item_fills_layout_and_canvas(project: Path) -> None:
    d = _run("run", "--preset", str(project / "anim.json"), "--item", "walk")
    wf = FakeComfy.instances[-1].submitted
    sheet = wf["sheet"]["inputs"]
    assert (sheet["cols"], sheet["rows"], sheet["anchor"], sheet["fps"], sheet["loop"]) == (3, 2, "bottom", 10, True)
    assert sheet["background"] == "#6a994e"  # 预览底色是项目在预设里配的，不动
    assert wf["gen"]["inputs"]["size"] == "1536x1024" and wf["save"]["inputs"]["name"] == "walk"
    brief = wf["expand"]["inputs"]["brief"]
    assert "3 列 2 行共 6 个" in brief and "参考图里的同一个人物" in brief and "第 6 格：六" in brief
    assert wf["expand"]["inputs"]["asset_type"] == "sprite_sheet" and wf["ref"]["inputs"]["shrink"] is False
    (img,) = d["images"]
    folder = project / "imgs"
    assert img["sheet"]["aligned"] == str(folder / "walk_00001.aligned.png")
    assert img["sheet"]["preview"] == str(folder / "walk_00001.preview.gif") and Path(img["sheet"]["preview"]).is_file()
    assert img["sheet"]["frames"] == 6 and img["sheet"]["frame_size"] == [36, 66]
    # 换一项：排法变了，画布跟着变
    _run("run", "--preset", str(project / "anim.json"), "--item", "boom", "--dry-run")
    r = runner.invoke(cli.app, ["run", "--preset", str(project / "anim.json"), "--item", "boom", "--dry-run"])
    dry = json.loads(r.stdout)
    assert dry["gen"]["inputs"]["size"] == "1024x1024" and dry["sheet"]["inputs"]["cols"] == 2
    assert dry["sheet"]["inputs"]["anchor"] == "center" and dry["sheet"]["inputs"]["loop"] is False


def test_short_frames_is_refused_before_submit(project: Path) -> None:
    (project / "briefs.yaml").write_text(BRIEFS % "", encoding="utf-8")
    r = runner.invoke(cli.app, ["run", "--preset", str(project / "anim.json"), "--item", "walk", "--json"])
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 3 and err["code"] == "bad_briefs" and "少了 1 条" in err["message"]
    assert FakeComfy.instances[-1].submitted == {}  # 没有提交，不花钱


def test_sheet_item_needs_sheet_node(project: Path) -> None:
    wf = json.loads((REPO_ROOT / "workflows" / "image" / "text_to_asset_qc.json").read_text(encoding="utf-8"))
    wf["expand"]["inputs"]["briefs_path"] = str(project / "briefs.yaml")
    (project / "tower.json").write_text(json.dumps(wf), encoding="utf-8")
    r = runner.invoke(cli.app, ["run", "--preset", str(project / "tower.json"), "--item", "walk", "--json"])
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 3 and err["code"] == "preset_node_missing" and "sprite_sheet" in err["message"]


def test_regen_and_fix_keep_the_layout_of_the_image(project: Path) -> None:
    """预设里存的切法可能是别的项的：修图、重出时按这张图自己记录里的来。"""
    _run("run", "--preset", str(project / "anim.json"), "--item", "walk")
    cand = project / "imgs" / "walk_00001.png"
    record = json.loads(cand.with_suffix(".json").read_text(encoding="utf-8"))
    record.update(preset=str(project / "anim.json"), item="")  # 当作不是从清单里选的
    cand.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    for args in (["fix", str(cand), "--note", "第 3 格的刀改成银色"], ["regen", str(cand), "--note", "步子迈大一点"]):
        r = runner.invoke(cli.app, [*args, "--dry-run"])
        assert r.exit_code == 0, r.output
        wf = json.loads(r.stdout)
        assert (wf["sheet"]["inputs"]["cols"], wf["sheet"]["inputs"]["anchor"]) == (3, "bottom")
        assert wf["sheet"]["inputs"]["fps"] == 10 and wf["save"]["inputs"]["name"] == "walk"


def test_slice_points_at_the_odd_frame(tmp_path: Path) -> None:
    """拿一张某帧明显偏小的图来切：检查能指出是第几帧。没有记录的图要写 --cols --rows。"""
    blobs: list[tuple[int, int, int, int] | None] = list(WALK)
    blobs[3] = (50, 60, 70, 90)
    png = tmp_path / "odd.png"
    make_sheet(blobs).save(png)
    r = runner.invoke(cli.app, ["slice", str(png), "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "no_sheet_layout"
    d = _run("slice", str(png), "--cols", "3", "--rows", "2", "--anchor", "bottom", "--fps", "8", "--loop",
             "--bg", "#6a994e")
    sheet = d["sheet"]
    assert d["cost"] == 0.0 and sheet["fps"] == 8 and sheet["loop"] is True
    assert [(c["check"], c["frames"]) for c in sheet["checks"]] == [("size", [4]), ("baseline", [])]
    assert Path(sheet["aligned"]).is_file() and Path(sheet["preview"]).is_file()
    assert not png.with_suffix(".json").exists()  # 本来没有记录的，不凭空造一个
    text = runner.invoke(cli.app, ["slice", str(png), "--cols", "3", "--rows", "2", "--anchor", "bottom"]).stdout
    assert "第 4 帧比别的帧矮 40%" in text and "odd.preview.gif" in text
    r = runner.invoke(cli.app, ["slice", sheet["aligned"], "--cols", "3", "--rows", "2", "--json"])
    assert r.exit_code == 3  # 对齐后的图不是原图


def test_slice_reuses_and_updates_record(project: Path) -> None:
    _run("run", "--preset", str(project / "anim.json"), "--item", "walk")
    cand = project / "imgs" / "walk_00001.png"
    d = _run("slice", str(cand), "--fps", "24", "--once")
    assert (d["sheet"]["cols"], d["sheet"]["anchor"], d["sheet"]["fps"], d["sheet"]["loop"]) == (3, "bottom", 24, False)
    saved = json.loads(cand.with_suffix(".json").read_text(encoding="utf-8"))["sheet"]
    assert saved["fps"] == 24 and saved["background"] == "#6a994e" and saved["preview"] == "walk_00001.preview.gif"


def test_final_exports_frames(project: Path) -> None:
    _run("run", "--preset", str(project / "anim.json"), "--item", "walk")
    cand = project / "imgs" / "walk_00001.png"
    d = _run("final", str(cand))
    folder = project / "imgs"
    assert d["path"] == str(folder / "walk.png") and d["frames_image"] == str(folder / "walk.frames.png")
    info = json.loads((folder / "walk.frames.json").read_text(encoding="utf-8"))
    # 帧信息和清单一致
    assert (info["frames"], info["fps"], info["loop"], info["anchor"]) == (6, 10, True, "bottom")
    assert (info["frame_width"], info["frame_height"], info["cols"], info["rows"]) == (36, 66, 3, 2)
    with Image.open(folder / "walk.frames.png") as im:
        assert im.size == (108, 132)
    d = _run("final", str(cand), "--force", "--layout", "row", "--split")
    info = json.loads((folder / "walk.frames.json").read_text(encoding="utf-8"))
    assert (info["cols"], info["rows"]) == (6, 1) and d["frames_dir"] == str(folder / "walk.frames")
    assert len(list((folder / "walk.frames").iterdir())) == 6


def test_final_sheet_options_need_a_sheet(tmp_path: Path) -> None:
    png = tmp_path / "tower_00001.png"
    Image.new("RGBA", (8, 8)).save(png)
    png.with_suffix(".json").write_text("{}", encoding="utf-8")
    r = runner.invoke(cli.app, ["final", str(png), "--split", "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "not_a_sheet"
    assert not (tmp_path / "tower.png").exists()


def test_fit_skips_sheet_sidecars(project: Path) -> None:
    _run("run", "--preset", str(project / "anim.json"), "--item", "walk")
    r = runner.invoke(cli.app, ["fit", str(project / "imgs"), "--dry-run", "--json"])
    assert [Path(f["file"]).name for f in json.loads(r.stdout)["files"]] == ["walk_00001.png"]
