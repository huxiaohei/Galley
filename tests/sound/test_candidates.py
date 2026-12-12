import json
from pathlib import Path

import numpy as np
import pytest

from galley.core.errors import InputError
from galley.prompting.briefs import parse_briefs
from galley.sound import candidates, dsp
from galley.sound.dsp import SR, ProcessParams, QCLimits
from tests.sound.test_dsp import hit


def make_candidate(folder: Path, name: str = "hit_1", target: float = 0.2) -> Path:
    src = hit(lead_s=0.02)
    y, info, qc = candidates.render(src, target, ProcessParams(), QCLimits())
    record = {"item": name, "duration": target, "provider": "elevenlabs", "model": "sfx_v3",
              "generated_at": "2026-12-10T08:00:00+00:00",
              "license": {"name": "Terms", "url": "https://x.test/terms"}, "process": info, "qc": qc}
    return candidates.save_candidate(folder, name, src, y, record)


def test_requested_seconds() -> None:
    assert candidates.requested_seconds(0.15) == 0.5
    assert candidates.requested_seconds(0.4) == 0.7
    assert candidates.requested_seconds(1.0) == 1.3
    assert candidates.requested_seconds(0.25) == 0.6


def test_next_number_counts_every_kind(tmp_path: Path) -> None:
    for f in ("hit_1_00001.png", "hit_1_00001.json", "hit_1_00003.wav", "hit_10_00009.wav", "other.wav"):
        (tmp_path / f).write_bytes(b"")
    assert candidates.next_number(tmp_path, "hit_1") == 4
    assert candidates.next_number(tmp_path / "none", "hit_1") == 1


def test_save_candidate_writes_four_files(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    assert wav.name == "hit_1_00001.wav"
    for f in ("hit_1_00001.src.wav", "hit_1_00001.json", "hit_1_00001.preview.png"):
        assert (tmp_path / f).is_file()
    rec = json.loads((tmp_path / "hit_1_00001.json").read_text())
    assert rec["kind"] == "sound" and rec["source"] == "hit_1_00001.src.wav" and rec["qc"]["ok"]


def test_fix_file_redoes_from_source_with_new_number(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    before = wav.read_bytes()
    new = candidates.fix_file(wav, {"gain_db": -6})
    assert new.name == "hit_1_00002.wav" and wav.read_bytes() == before
    rec = json.loads(new.with_suffix(".json").read_text())
    assert rec["from"] == "hit_1_00001.wav" and rec["fix"] == {"gain_db": -6.0}
    assert rec["process"]["params"]["gain_db"] == -6
    again = candidates.fix_file(new, {"length": 0.1})
    rec2 = json.loads(again.with_suffix(".json").read_text())
    assert rec2["process"]["params"]["gain_db"] == -6 and rec2["process"]["params"]["length"] == 0.1
    assert len(dsp.read_wav(again)) / SR == pytest.approx(0.1, abs=0.06)


def test_fix_without_ops_or_source(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    with pytest.raises(InputError) as e:
        candidates.fix_file(wav, {})
    assert e.value.code == "nothing_to_fix"
    candidates.source_of(wav).unlink()
    with pytest.raises(InputError) as e:
        candidates.fix_file(wav, {"gain_db": 1})
    assert e.value.code == "no_source"


def test_requalify_rewrites_qc(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    dsp.write_wav(wav, np.ones(int(0.5 * SR), np.float32))
    qc = candidates.requalify(wav)
    assert not qc["ok"]
    assert json.loads(wav.with_suffix(".json").read_text())["qc"] == qc


def test_finalize_writes_credits(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    dest, backup, line = candidates.finalize(wav, "hit_1", force=False)
    assert dest.name == "hit_1.wav" and backup is None and wav.is_file()
    assert line == ("| hit_1.wav | AI 生成（elevenlabs:sfx_v3，2026-12-10），描述和提示词见 hit_1.json | "
                    "Terms https://x.test/terms |")
    assert json.loads(dest.with_suffix(".json").read_text())["credits"] == line
    assert not (tmp_path / "hit_1.src.wav").exists()
    with pytest.raises(InputError):
        candidates.finalize(wav, "hit_1", force=False)


def test_credits_say_which_relay_and_unverified_license(tmp_path: Path) -> None:
    record = {"provider": "aihubmix", "model": "sfx_v3", "via": "aihubmix.com", "generated_at": "2026-12-10T08:00:00"}
    line = candidates.credits_line(tmp_path / "hit_1.wav", record)
    assert "AI 生成（aihubmix:sfx_v3，经 aihubmix.com，2026-12-10）" in line and "授权没有核实" in line


def test_src_wav_is_not_a_candidate(tmp_path: Path) -> None:
    wav = make_candidate(tmp_path)
    with pytest.raises(InputError):
        candidates.fix_file(candidates.source_of(wav), {"gain_db": 1})


def test_compare_image(tmp_path: Path) -> None:
    a, b = make_candidate(tmp_path), make_candidate(tmp_path)
    assert candidates.compare_image([a, b]).height == 2 * (dsp.H + 24)


def test_briefs_sound_items_need_duration() -> None:
    ok = parse_briefs("asset_type: sound_effect\nitems:\n  - {id: hit_1, brief: 笃, duration: 0.15}\n")
    assert ok.items[0].duration == 0.15
    with pytest.raises(InputError, match="duration"):
        parse_briefs("asset_type: sound_effect\nitems:\n  - {id: hit_1, brief: 笃}\n")
    with pytest.raises(InputError, match=r"0\.1–4"):
        parse_briefs("asset_type: sound_effect\nitems:\n  - {id: hit_1, brief: 笃, duration: 5}\n")
