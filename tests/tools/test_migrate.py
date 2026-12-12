"""迁移脚本：预览不动文件；配置复制到新目录，只改名字不碰密钥的值；项目文件改名前先备份。"""
import json
from pathlib import Path

import pytest

from tools import migrate_from_game_art as mig


def test_rewrite_text_covers_every_old_name() -> None:
    text = json.dumps({
        "class_type": "GAQCReview", "title": "GA QC Review", "type": "GA_META",
        "properties": {"ga_id": "qc", "ga_final_cleanup": True}, "path": "game_art_qc/x.png",
        "route": "/game_art/save_final", "style": "@repo/examples/style_cards/sanguo_chibi.yaml",
        "sfx": "@repo/examples/sfx/briefs.yaml", "wf": "@repo/workflows/sound_effect.json",
        "keep": "game_art/sfx", "other": "GAP"})
    new, n = mig.rewrite_text(text)
    obj = json.loads(new)
    assert obj["class_type"] == "GalleyQCReview" and obj["title"] == "Galley QC Review"
    assert obj["type"] == "GALLEY_META" and obj["properties"] == {"galley_id": "qc", "galley_final_cleanup": True}
    assert obj["path"] == "galley_qc/x.png" and obj["route"] == "/galley/save_final"
    assert obj["style"] == "@repo/examples/image/style_cards/sanguo_chibi.yaml"
    assert obj["sfx"] == "@repo/examples/sound/briefs.yaml" and obj["wf"] == "@repo/workflows/sound/sound_effect.json"
    # 使用者自己的保存位置、无关的词不动
    assert obj["keep"] == "game_art/sfx" and obj["other"] == "GAP"
    assert n == 10


def test_env_only_renames_keys() -> None:
    text = "# c\nCOMFYUI_LLM_BASE_KEY=sk-secret\nexport COMFYUI_LLM_BASE_URL = https://x\nOTHER=COMFYUI_LLM_BASE_KEY\n"
    new, n = mig.rewrite_env(text)
    assert n == 2
    assert new == "# c\nGALLEY_API_KEY=sk-secret\nexport GALLEY_BASE_URL = https://x\nOTHER=COMFYUI_LLM_BASE_KEY\n"


def test_home_preview_then_apply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old, new = tmp_path / ".game_art", tmp_path / ".galley"
    old.mkdir()
    (old / "config.yaml").write_text("data_dir: ~/.game_art\napi_key_env: COMFYUI_LLM_BASE_KEY\n")
    (old / ".env").write_text("COMFYUI_LLM_BASE_KEY=sk-secret\n")
    (old / ".env").chmod(0o600)
    (old / "ledger.jsonl").write_text("{}\n")
    args = ["--old-home", str(old), "--new-home", str(new)]
    assert mig.main(args) == 0
    assert not new.exists()
    out = capsys.readouterr().out
    assert "sk-secret" not in out and "预览" in out
    assert mig.main([*args, "--apply"]) == 0
    assert (new / "config.yaml").read_text() == "data_dir: ~/.galley\napi_key_env: GALLEY_API_KEY\n"
    assert (new / ".env").read_text() == "GALLEY_API_KEY=sk-secret\n" and (new / ".env").stat().st_mode & 0o777 == 0o600
    assert (new / "ledger.jsonl").read_text() == "{}\n" and (old / ".env").is_file()  # 旧目录原样留着
    assert "sk-secret" not in capsys.readouterr().out
    (new / "ledger.jsonl").write_text("new\n")
    assert mig.main([*args, "--apply"]) == 0
    assert (new / "ledger.jsonl").read_text() == "new\n"  # 已有的不覆盖


def test_project_backup_and_rewrite(tmp_path: Path) -> None:
    proj = tmp_path / "game"
    (proj / "art").mkdir(parents=True)
    preset = proj / "art" / "tower.json"
    preset.write_text('{"nodes": [{"type": "GACloudGenerate"}]}')
    (proj / "art" / "plain.json").write_text('{"a": 1}')
    home = ["--old-home", str(tmp_path / "none"), "--new-home", str(tmp_path / "n")]
    assert mig.main([*home, "--project", str(proj)]) == 0
    assert "GACloudGenerate" in preset.read_text()
    assert mig.main([*home, "--project", str(proj), "--apply"]) == 0
    assert preset.read_text() == '{"nodes": [{"type": "GalleyCloudGenerate"}]}'
    backups = list(proj.glob("_migrate_backup_*/art/tower.json"))
    assert len(backups) == 1 and "GACloudGenerate" in backups[0].read_text()
    assert not list(proj.glob("_migrate_backup_*/art/plain.json"))
    assert mig.main([*home, "--project", str(tmp_path / "missing")]) == 3
