import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import requests
import responses
from typer.testing import CliRunner

from galley import cli
from galley.core.errors import ExecutionError, TimeoutError_
from galley.core.paths import REPO_ROOT
from tests.conftest import write_cfg

runner = CliRunner()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = write_cfg(tmp_path, comfy_root=str(tmp_path / "comfy"), comfy_url="http://comfy.test:8188")
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    return p


@pytest.fixture
def tmp_wf(tmp_path: Path) -> Path:
    wf = {
        "gen": {"class_type": "GalleyCloudGenerate", "inputs": {"n": 1, "prompt": "x", "tag": ""}},
        "ref": {"class_type": "LoadImage", "inputs": {"image": f"@upload{{{tmp_path / 'r.png'}}}"}},
        "save": {"class_type": "GalleySaveAsset", "inputs": {"tag": "keep"}},
    }
    (tmp_path / "r.png").write_bytes(b"png")
    p = tmp_path / "wf.json"
    p.write_text(json.dumps(wf))
    return p


class StubComfy:
    instances: ClassVar[list["StubComfy"]] = []
    wait_exc: ClassVar[BaseException | None] = None

    def __init__(self, base_url: str, *a: Any, **k: Any) -> None:
        self.calls: list[str] = []
        self.submitted: dict[str, Any] = {}
        StubComfy.instances.append(self)

    def upload(self, path: Path) -> str:
        self.calls.append("upload")
        return "server_r.png"

    def submit(self, wf: dict[str, Any]) -> str:
        self.calls.append("submit")
        self.submitted = wf
        return "pid123"

    def object_info(self) -> dict[str, Any]:
        self.calls.append("object_info")
        return {"X": {"input": {"required": {"v": ["STRING", {"default": ""}]}}, "output": ["STRING"],
                      "output_name": ["out"]}}

    def wait(self, pid: str, timeout: float) -> dict[str, Any]:
        self.calls.append("wait")
        if StubComfy.wait_exc:
            raise StubComfy.wait_exc
        return {"outputs": {}}

    def download_outputs(self, entry: dict[str, Any], dest: Path) -> list[Path]:
        self.calls.append("download")
        dest.mkdir(parents=True, exist_ok=True)
        png, js = dest / "a_00001.png", dest / "a_00001.json"
        png.write_bytes(b"x")
        js.write_text(json.dumps({"tag": "t", "provider": "p"}))
        self.dest = dest
        return [png, js]


@pytest.fixture
def stub_comfy(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> type[StubComfy]:
    StubComfy.instances, StubComfy.wait_exc = [], None
    monkeypatch.setattr(cli.common, "ComfyClient", StubComfy)
    return StubComfy


# ---- run
def test_run_dry_run_prints_patched(tmp_wf: Path, tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--set", "gen.n=4", "--tag", "T1", "--dry-run"])
    assert r.exit_code == 0, r.output
    wf = json.loads(r.stdout)
    assert wf["gen"]["inputs"]["n"] == 4
    assert wf["gen"]["inputs"]["tag"] == "T1" and wf["save"]["inputs"]["tag"] == "keep"


def test_run_dry_run_auto_tag(tmp_wf: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--dry-run"])
    tag = json.loads(r.stdout)["gen"]["inputs"]["tag"]
    assert tag.startswith("run/") and len(tag) == len("run/") + 8


def test_run_bad_set_exit_3_lists_keys(tmp_wf: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--set", "gen.zzz=1", "--dry-run"])
    assert r.exit_code == 3
    assert "n" in r.stderr and "prompt" in r.stderr


def test_run_uploads_then_submits(stub_comfy: type[StubComfy], tmp_wf: Path, tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--out", str(tmp_path / "o"), "--tag", "T"])
    assert r.exit_code == 0, r.output
    c = stub_comfy.instances[-1]
    assert c.calls == ["upload", "submit", "wait", "download"]
    assert c.submitted["ref"]["inputs"]["image"] == "server_r.png"
    assert c.submitted["gen"]["inputs"]["tag"] == "T"
    assert r.stdout.strip().splitlines() == [str(tmp_path / "o" / "a_00001.png")]
    assert "pid123" in r.stderr


def test_run_json_success_shape(stub_comfy: type[StubComfy], tmp_wf: Path, tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--out", str(tmp_path / "o"), "--json"])
    assert r.exit_code == 0
    d = json.loads(r.stdout)
    png = str(tmp_path / "o" / "a_00001.png")
    assert {k: d[k] for k in ("ok", "prompt_id", "files", "meta")} == {
        "ok": True, "prompt_id": "pid123", "files": [png], "meta": [{"tag": "t", "provider": "p"}]}
    # 新加的字段：花了多少钱（按账本），每张图的质检结果（这里的记录里没有质检）
    assert d["cost"] == 0.0 and d["tag"].startswith("run/")
    assert d["images"] == [{"path": png, "record": png[:-4] + ".json", "score": None, "passed": None,
                            "threshold": None, "issues": [], "image_cost": None}]


def test_run_default_out_uses_date_and_tag(
        stub_comfy: type[StubComfy], tmp_wf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--tag", "mytag"])
    assert r.exit_code == 0
    parts = stub_comfy.instances[-1].dest.parts
    assert parts[0] == "outputs" and parts[-1] == "mytag" and len(parts[1]) == 10


def test_run_timeout_exit_5_mentions_prompt_id(stub_comfy: type[StubComfy], tmp_wf: Path) -> None:
    stub_comfy.wait_exc = TimeoutError_("comfy_wait_timeout", "等待超时：pid123",
                                        {"prompt_id": "pid123", "resume": "galley comfy wait pid123"})
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--json"])
    assert r.exit_code == 5
    assert "pid123" in r.stderr and "galley comfy wait pid123" in r.stderr
    d = json.loads(r.stdout)
    assert d["ok"] is False and d["error"]["details"]["prompt_id"] == "pid123"


def test_run_execution_error_exit_6(stub_comfy: type[StubComfy], tmp_wf: Path) -> None:
    stub_comfy.wait_exc = ExecutionError("comfy_execution_failed", "节点 gen 执行失败")
    assert runner.invoke(cli.app, ["run", str(tmp_wf)]).exit_code == 6


def test_run_interrupt_exit_130(stub_comfy: type[StubComfy], tmp_wf: Path) -> None:
    stub_comfy.wait_exc = KeyboardInterrupt()
    r = runner.invoke(cli.app, ["run", str(tmp_wf)])
    assert r.exit_code == 130 and "galley comfy wait pid123" in r.stderr


def test_json_error_shape(tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["run", str(tmp_path / "nope.json"), "--json"])
    assert r.exit_code == 3
    d = json.loads(r.stdout)
    assert d["ok"] is False and set(d["error"]) == {"code", "message", "details"}
    assert d["error"]["code"] == "workflow_not_found"


def test_usage_error_exit_2() -> None:
    assert runner.invoke(cli.app, ["run"]).exit_code == 2


# ---- comfy wait
def test_comfy_wait_downloads(stub_comfy: type[StubComfy], tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["comfy", "wait", "pidX", "--out", str(tmp_path / "w"), "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["prompt_id"] == "pidX"
    assert stub_comfy.instances[-1].calls == ["wait", "download"]


# ---- comfy install
def test_comfy_install_creates_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "ComfyUI"
    root.mkdir()
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root)])
    assert r.exit_code == 0, r.output
    nodes = root / "custom_nodes" / "galley_nodes"
    wfs = root / "user" / "default" / "workflows" / "Galley"
    assert nodes.is_symlink() and nodes.resolve() == (REPO_ROOT / "comfyui").resolve()
    assert wfs.is_symlink() and wfs.resolve() == (REPO_ROOT / "build" / "editor-workflows").resolve()
    assert not (root / "custom_nodes" / "galley").exists()
    assert "重启" in r.stderr
    # 幂等
    r2 = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root), "--json"])
    assert r2.exit_code == 0
    assert [x["status"] for x in json.loads(r2.stdout)["links"]] == ["exists", "exists"]


def test_comfy_install_repoints_legacy_workflow_link(tmp_path: Path) -> None:
    # 早期版本把编辑器目录链到 workflows/（API 格式，编辑器打不开）或 workflows/editor/；
    # 重装时自动改指 build/editor-workflows/
    root = tmp_path / "ComfyUI"
    wfs = root / "user" / "default" / "workflows" / "Galley"
    wfs.parent.mkdir(parents=True)
    wfs.symlink_to(REPO_ROOT / "workflows", target_is_directory=True)
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root), "--json"])
    assert r.exit_code == 0, r.output
    assert [x["status"] for x in json.loads(r.stdout)["links"]] == ["created", "updated"]
    assert wfs.resolve() == (REPO_ROOT / "build" / "editor-workflows").resolve()
    wfs.unlink()
    wfs.symlink_to(REPO_ROOT / "workflows" / "editor", target_is_directory=True)  # 已经不存在的旧目录
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root), "--json"])
    assert [x["status"] for x in json.loads(r.stdout)["links"]] == ["exists", "updated"]


def test_comfy_install_replaces_folder_named_before_rename(tmp_path: Path) -> None:
    # 改名前侧边栏里的文件夹叫 game_art：是指向本仓库的链接就换成 Galley；别人的同名文件夹不碰
    root = tmp_path / "ComfyUI"
    wf_dir = root / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "game_art").symlink_to(REPO_ROOT / "workflows" / "editor", target_is_directory=True)
    (wf_dir / "GameArt").symlink_to(REPO_ROOT / "workflows", target_is_directory=True)
    (root / "custom_nodes").mkdir(parents=True)
    # 旧节点包指向的 comfy_nodes/ 已经不存在了，悬空的链接也要去掉
    (root / "custom_nodes" / "game_art_nodes").symlink_to(REPO_ROOT / "comfy_nodes", target_is_directory=True)
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root), "--json"])
    assert r.exit_code == 0, r.output
    assert [x["status"] for x in json.loads(r.stdout)["links"]] == ["created", "created", "removed", "removed",
                                                                     "removed"]
    assert not (wf_dir / "game_art").is_symlink() and (wf_dir / "Galley").is_symlink()
    assert not (wf_dir / "GameArt").is_symlink() and not (root / "custom_nodes" / "game_art_nodes").is_symlink()

    other = tmp_path / "ComfyUI2" / "user" / "default" / "workflows"
    (other / "game_art").mkdir(parents=True)
    (other / "game_art" / "mine.json").write_text("{}")
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(tmp_path / "ComfyUI2"), "--json"])
    assert r.exit_code == 0 and (other / "game_art" / "mine.json").is_file()


def test_comfy_install_refuses_foreign_symlink(tmp_path: Path) -> None:
    root = tmp_path / "ComfyUI"
    (root / "custom_nodes").mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    (root / "custom_nodes" / "galley_nodes").symlink_to(other)
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root)])
    assert r.exit_code == 3 and "不会覆盖" in r.stderr
    assert (root / "custom_nodes" / "galley_nodes").resolve() == other.resolve()
    assert not (root / "user").exists()  # 先检查后动手：另一条链接也没建


def test_comfy_install_refuses_real_dir_and_missing_root(tmp_path: Path) -> None:
    root = tmp_path / "ComfyUI"
    (root / "custom_nodes" / "galley_nodes").mkdir(parents=True)
    assert runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root)]).exit_code == 3
    assert runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(tmp_path / "no")]).exit_code == 3


# ---- comfy export-editor
def test_comfy_export_editor_writes_graph_files(stub_comfy: type[StubComfy], tmp_path: Path) -> None:
    src = tmp_path / "wfs"
    src.mkdir()
    (src / "a.json").write_text(json.dumps({"n1": {"class_type": "X", "inputs": {"v": "@repo/q"}}}))
    r = runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(src), "--json"])
    assert r.exit_code == 0, r.output
    dest = src / "editor" / "a.json"
    assert json.loads(r.stdout)["written"] == [str(dest)]
    graph = json.loads(dest.read_text(encoding="utf-8"))
    assert graph["nodes"][0]["type"] == "X" and graph["nodes"][0]["widgets_values"] == ["@repo/q"]
    assert graph["links"] == []
    # 重复导出不会把 editor/ 里的产物当成输入
    assert runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(src)]).exit_code == 0
    assert sorted(p.name for p in (src / "editor").iterdir()) == ["a.json"]


def test_comfy_export_editor_empty_dir(stub_comfy: type[StubComfy], tmp_path: Path) -> None:
    r = runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(tmp_path)])
    assert r.exit_code == 3 and "没有" in r.stderr


# ---- config check
CB = "http://comfy.test:8188"


@responses.activate
def test_config_check_all_ok(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "sk-secret")
    responses.get("https://example.test/v1/models", json={"data": [{"id": "img-model-a"}, {"id": "txt-model"}]})
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 0, r.output
    assert "✗" not in r.stdout and r.stdout.count("✓") == 4
    assert responses.calls[0].request.headers["Authorization"] == "Bearer sk-secret"
    assert "sk-secret" not in r.stdout + r.stderr


@responses.activate
def test_config_check_reports_missing_key(cfg: Path) -> None:
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3
    line = next(x for x in r.stdout.splitlines() if x.startswith("✗"))
    assert "COMFYUI_LLM_BASE_KEY" in line
    assert ".env" in r.stdout
    assert not any("example.test" in (c.request.url or "") for c in responses.calls)  # 无密钥不探活


@responses.activate
def test_config_check_base_url_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = write_cfg(tmp_path, comfy_url="http://comfy.test:8188",
                  providers={"aihubmix": {"type": "openai_compatible", "base_url_env": "COMFYUI_LLM_BASE_URL",
                                          "api_key_env": "COMFYUI_LLM_BASE_KEY"}})
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    (tmp_path / ".env").write_text("COMFYUI_LLM_BASE_KEY=k\nCOMFYUI_LLM_BASE_URL=https://proxy.test/v1\n")
    responses.get("https://proxy.test/v1/models", json={"data": [{"id": "img-model-a"}, {"id": "txt-model"}]})
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 0, r.output
    assert "proxy.test" in r.stdout


@responses.activate
def test_config_check_reports_missing_base_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = write_cfg(tmp_path, comfy_url="http://comfy.test:8188",
                  providers={"aihubmix": {"type": "openai_compatible", "base_url_env": "COMFYUI_LLM_BASE_URL",
                                          "api_key_env": "COMFYUI_LLM_BASE_KEY"}})
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3
    line = next(x for x in r.stdout.splitlines() if x.startswith("✗"))
    assert "COMFYUI_LLM_BASE_URL" in line


def _ok_comfy() -> None:
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})


@responses.activate
def test_config_check_rejects_non_model_list_response(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # base_url 少了 /v1 时，官网 /models 页面也会返回 200（HTML），不能算通过
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", body="<html>models page</html>",
                  content_type="text/html")
    _ok_comfy()
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3
    line = next(x for x in r.stdout.splitlines() if x.startswith("✗"))
    assert "模型列表" in line
    assert "/v1" in r.stdout  # 修复建议提示检查 /v1


@responses.activate
def test_config_check_rejects_json_without_data_list(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", json={"message": "hello"})
    _ok_comfy()
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3


@responses.activate
def test_config_check_reports_profile_models_missing_upstream(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", json={"data": [{"id": "txt-model"}]})
    _ok_comfy()
    r = runner.invoke(cli.app, ["config", "check", "--json"])
    assert r.exit_code == 3
    d = json.loads(r.stdout)
    bad = [c for c in d["checks"] if not c["ok"]]
    assert len(bad) == 1 and "img-model-a" in bad[0]["message"] and "txt-model" not in bad[0]["message"]


@responses.activate
def test_config_check_accepts_declared_unlisted_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 有的厂商 /models 不列出出图模型，但接口实际可用：在 provider 里声明 unlisted_models 即视为可用
    p = write_cfg(tmp_path, comfy_url="http://comfy.test:8188",
                  providers={"aihubmix": {"type": "openai_compatible", "base_url": "https://example.test/v1",
                                          "api_key_env": "COMFYUI_LLM_BASE_KEY", "unlisted_models": ["img-model-a"]}})
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", json={"data": [{"id": "txt-model"}]})
    _ok_comfy()
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 0, r.output
    assert "img-model-a" in r.stdout  # 输出里说明哪些模型是按声明放行的


@responses.activate
def test_config_check_upstream_unreachable_exit_4(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", body=requests.ConnectionError("down"))
    responses.get(f"{CB}/api/system_stats", body=requests.ConnectionError("down"))
    r = runner.invoke(cli.app, ["config", "check", "--json"])
    assert r.exit_code == 4
    d = json.loads(r.stdout)
    assert d["ok"] is False and [c["ok"] for c in d["checks"] if not c["warn"]] == [True, False, False]


@responses.activate
def test_config_check_nodes_missing_and_auth_rejected(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "k")
    responses.get("https://example.test/v1/models", status=401)
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"Other": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3
    assert "galley comfy install" in r.stdout and "密钥被拒绝" in r.stdout


# ---- 折入修复
def test_entry_point_help() -> None:
    r = runner.invoke(cli.app, ["--help"])
    assert r.exit_code == 0 and "config" in r.stdout and "comfy" in r.stdout


def test_install_oserror_maps_to_io_error_exit_3(tmp_path: Path) -> None:
    root = tmp_path / "ComfyUI"
    (root / "user" / "default").mkdir(parents=True)
    (root / "user" / "default" / "workflows").write_text("i am a file")
    r = runner.invoke(cli.app, ["comfy", "install", "--comfy-root", str(root), "--json"])
    assert r.exit_code == 3
    assert json.loads(r.stdout)["error"]["code"] == "io_error"
    assert "Traceback" not in r.stderr


def test_run_out_unwritable_exit_3(
        stub_comfy: type[StubComfy], tmp_wf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: StubComfy, entry: dict[str, Any], dest: Path) -> list[Path]:
        raise PermissionError(13, "Permission denied", str(dest))
    monkeypatch.setattr(StubComfy, "download_outputs", boom)
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--out", str(tmp_path / "o"), "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "io_error"


def test_interrupt_json_emits_error_object(stub_comfy: type[StubComfy], tmp_wf: Path) -> None:
    stub_comfy.wait_exc = KeyboardInterrupt()
    r = runner.invoke(cli.app, ["run", str(tmp_wf), "--json"])
    assert r.exit_code == 130 and json.loads(r.stdout)["error"]["code"] == "interrupted"


def _sprite(path: Path, top: int, bottom: int) -> None:
    from PIL import Image
    img = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    img.paste((200, 60, 60, 255), (40, top, 60, bottom))
    img.save(path)


def test_fit_adjusts_only_out_of_range_and_backs_up(tmp_path: Path) -> None:
    from PIL import Image

    from galley.image import subject
    _sprite(tmp_path / "small.png", 60, 140)   # 占 40%：要放大
    _sprite(tmp_path / "ok.png", 30, 170)      # 占 70%：不动
    Image.new("RGB", (20, 20), "red").save(tmp_path / "icon.png")  # 没有透明底：不动
    (tmp_path / "small.json").write_text('{"brief": "x"}', encoding="utf-8")
    ok_before = (tmp_path / "ok.png").read_bytes()
    res = runner.invoke(cli.app, ["fit", str(tmp_path), "--json"])
    assert res.exit_code == 0, res.output
    rows = {Path(r["file"]).name: r for r in json.loads(res.stdout)["files"]}
    assert rows["small.png"]["action"] == "fit" and rows["ok.png"]["action"] == rows["icon.png"]["action"] == "skip"
    with Image.open(tmp_path / "small.png") as im:
        assert abs((subject.subject_ratio(im) or 0) - 0.7) < 0.02
    assert (tmp_path / "ok.png").read_bytes() == ok_before
    with Image.open(tmp_path / "_fit_backup" / "small.png") as im:
        assert abs((subject.subject_ratio(im) or 0) - 0.4) < 0.01  # 备份的是原图
    assert json.loads((tmp_path / "small.json").read_text(encoding="utf-8"))["resize"]["from"] == 0.4
    assert json.loads((tmp_path / "_fit_backup" / "small.json").read_text(encoding="utf-8")) == {"brief": "x"}


def test_fit_dry_run_changes_nothing(tmp_path: Path) -> None:
    _sprite(tmp_path / "small.png", 60, 140)
    before = (tmp_path / "small.png").read_bytes()
    res = runner.invoke(cli.app, ["fit", str(tmp_path / "small.png"), "--dry-run"])
    assert res.exit_code == 0 and "会调整" in res.output
    assert (tmp_path / "small.png").read_bytes() == before and not (tmp_path / "_fit_backup").exists()


def test_fit_missing_path_exit_3(tmp_path: Path) -> None:
    assert runner.invoke(cli.app, ["fit", str(tmp_path / "nope.png")]).exit_code == 3


@responses.activate
def test_config_check_sound_provider_needs_key_and_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = write_cfg(tmp_path, comfy_url=CB, providers={"el": {"type": "elevenlabs_sfx", "base_url": "https://el.test/v1",
                                                            "api_key_env": "EL_KEY"}},
                  profiles={"sound": ["el:sfx"]}, ffmpeg=str(tmp_path / "no-ffmpeg"))
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    monkeypatch.setenv("EL_KEY", "secret-el")
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 3
    assert "✓ provider el：已设置密钥 EL_KEY" in r.stdout and "✗ ffmpeg" in r.stdout
    assert "secret-el" not in r.stdout + r.stderr
    assert not any("el.test" in str(c.request.url) for c in responses.calls)  # 不去探模型列表


@responses.activate
def test_config_check_says_sound_model_is_declared_not_probed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 音效模型和出图同一家：不在 /models 里，按 sound_models 声明放行，并照实说接口没查
    p = write_cfg(tmp_path, comfy_url=CB,
                  providers={"aihubmix": {"type": "openai_compatible", "base_url": "https://example.test/v1",
                                          "api_key_env": "COMFYUI_LLM_BASE_KEY", "sound_models": ["eleven_*"]}},
                  profiles={"text": ["aihubmix:txt-model"], "sound": [
                      {"provider": "aihubmix", "model": "eleven_sfx", "params": {"output_format": "pcm_44100"}}]},
                  pricing={"aihubmix:txt-model": {"per_1k_input_tokens": 0.001}})
    monkeypatch.setenv("GALLEY_CONFIG", str(p))
    monkeypatch.setenv("COMFYUI_LLM_BASE_KEY", "sk-secret")
    responses.get("https://example.test/v1/models", json={"data": [{"id": "txt-model"}]})
    responses.get(f"{CB}/api/system_stats", json={})
    responses.get(f"{CB}/api/object_info", json={"GalleyCloudGenerate": {}})
    r = runner.invoke(cli.app, ["config", "check"])
    assert r.exit_code == 0, r.output
    assert "配置的 1 个模型都可用；音效模型 eleven_sfx 按 sound_models 声明放行" in r.stdout and "没查" in r.stdout
    assert "! 单价：aihubmix:eleven_sfx 没有配单价" in r.stdout
    assert "ffmpeg" not in r.stdout  # pcm 不用解码


def _sfx_wf(tmp_path: Path) -> Path:
    wf = {"gen": {"class_type": "GalleySoundGenerate", "inputs": {"prompt": "p", "duration": 0.15, "profile": "sound",
                                                             "tag": ""}}}
    p = tmp_path / "sfx.json"
    p.write_text(json.dumps(wf), encoding="utf-8")
    return p


def test_dry_run_without_price_says_unknown_not_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = write_cfg(tmp_path, profiles={"sound": ["aihubmix:eleven_sfx"]}, pricing={})
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg_path))
    r = runner.invoke(cli.app, ["run", str(_sfx_wf(tmp_path)), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "估不出来" in r.stderr and "aihubmix:eleven_sfx 没有配单价" in r.stderr
    # 带 --max-cost 时不放行
    r = runner.invoke(cli.app, ["run", str(_sfx_wf(tmp_path)), "--dry-run", "--max-cost", "0.01", "--json"])
    assert r.exit_code == 3 and json.loads(r.stdout)["error"]["code"] == "no_pricing"


def test_dry_run_estimate_rounds_up_to_billing_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = write_cfg(tmp_path, profiles={"sound": ["aihubmix:eleven_sfx"]},
                         pricing={"aihubmix:eleven_sfx": {"per_second": 0.0022, "second_step": 1}})
    monkeypatch.setenv("GALLEY_CONFIG", str(cfg_path))
    r = runner.invoke(cli.app, ["run", str(_sfx_wf(tmp_path)), "--dry-run", "--max-cost", "0.01"])
    assert r.exit_code == 0 and "估算费用 0.0022 美元" in r.stderr


def test_comfy_export_editor_only_with_sets_and_out(stub_comfy: type[StubComfy], tmp_path: Path) -> None:
    src = tmp_path / "wfs"
    src.mkdir()
    for name in ("a", "b"):
        (src / f"{name}.json").write_text(json.dumps({"n1": {"class_type": "X", "inputs": {"v": "@repo/q"}}}))
    dest = tmp_path / "proj" / "sfx.json"
    r = runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(src), "--only", "b",
                                "--set", "n1.v=/proj/card.yaml", "--out", str(dest), "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["written"] == [str(dest)] and not (src / "editor").exists()
    assert json.loads(dest.read_text(encoding="utf-8"))["nodes"][0]["widgets_values"] == ["/proj/card.yaml"]
    assert runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(src), "--only", "zzz"]).exit_code == 3
    assert runner.invoke(cli.app, ["comfy", "export-editor", "--src", str(src), "--out", str(dest)]).exit_code == 2
