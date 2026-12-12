import importlib.util
from pathlib import Path
from typing import Any

import pytest
import yaml

from galley.core.paths import REPO_ROOT

REPO = REPO_ROOT

# 依赖 torch 的测试（ComfyUI 节点相关）在没有 torch 的环境里整体跳过收集
collect_ignore: list[str] = []
if importlib.util.find_spec("torch") is None:
    collect_ignore += ["nodes", "test_workflows.py"]


@pytest.fixture(autouse=True)
def _isolate(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # HOME 不放在 tmp_path 里：动画算法的测试会检查 tmp_path 下"什么都没留下"
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("GALLEY_CONFIG", raising=False)
    # 先 set 再 del，确保 load_settings 写入 os.environ 的 .env 值在测试后被还原
    monkeypatch.setenv("GALLEY_API_KEY", "x")
    monkeypatch.delenv("GALLEY_API_KEY")
    monkeypatch.setenv("GALLEY_BASE_URL", "x")
    monkeypatch.delenv("GALLEY_BASE_URL")


def write_cfg(tmp_path: Path, **overrides: Any) -> Path:
    cfg = {
        "providers": {"aihubmix": {"type": "openai_compatible", "base_url": "https://example.test/v1",
                                   "api_key_env": "GALLEY_API_KEY"}},
        "profiles": {"image": ["aihubmix:img-model-a"], "text": ["aihubmix:txt-model"]},
        "pricing": {"aihubmix:img-model-a": {"per_image": 0.04}},
        "comfy_root": "~/ComfyUI",
    }
    cfg.update(overrides)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p
