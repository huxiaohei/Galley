import json
import pathlib
import sys
import types
from typing import Any

import numpy as np
import pytest

from galley.core.config import Pricing, ProviderConfig, Settings, Target
from galley.nodes import common, routes
from galley.nodes import registry as nodes
from galley.nodes.image.save_asset import finalize_asset
from galley.nodes.tensors import audio_to_np, np_to_audio
from galley.providers.base import SoundRequest, SoundResult
from galley.sound import dsp
from galley.sound.dsp import SR
from tests.sound.test_dsp import hit


class FakeSoundRouter:
    def __init__(self, tmp: pathlib.Path) -> None:
        self.settings = Settings(
            providers={"el": ProviderConfig(type="elevenlabs_sfx", base_url="https://x.test",
                                            license={"name": "Terms", "url": "https://x.test/t"})},
            pricing={"el:sfx": Pricing(per_second=0.002)}, comfy_root=tmp, config_dir=tmp, data_dir=tmp)
        self.calls: list[SoundRequest] = []

    def sound(self, profile: str, req: SoundRequest, *, tag: str) -> tuple[SoundResult, Target]:
        self.calls.append(req)
        data = dsp.to_wav_bytes(hit(lead_s=0.02, body_s=req.duration))
        return SoundResult(data=data, format="wav_44100", seconds=req.duration), \
            Target(provider="el", model="sfx", params={"prompt_influence": 0.6})


@pytest.fixture
def dirs(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, pathlib.Path]:
    out, temp = tmp_path / "out", tmp_path / "temp"
    out.mkdir()
    temp.mkdir()
    fp = types.ModuleType("folder_paths")
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(out), raising=False)
    monkeypatch.setattr(fp, "get_temp_directory", lambda: str(temp), raising=False)
    monkeypatch.setitem(sys.modules, "folder_paths", fp)
    return {"out": out, "temp": temp}


@pytest.fixture
def router(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> FakeSoundRouter:
    r = FakeSoundRouter(tmp_path)
    monkeypatch.setattr(common, "get_router", lambda: r)
    return r


def test_audio_tensor_roundtrip() -> None:
    x = hit(body_s=0.1)
    a = np_to_audio(x, SR)
    assert tuple(a["waveform"].shape) == (1, 1, len(x))
    y, sr = audio_to_np(a)
    assert sr == SR and np.allclose(x, y)


def test_generate_asks_for_padded_length_and_records(router: FakeSoundRouter) -> None:
    a, meta = nodes.GalleySoundGenerate().run(prompt="bow twang", duration=0.15, meta={"item": "hit_1", "negative": ""})
    assert router.calls[0].duration == 0.5
    assert meta["duration"] == 0.15 and meta["requested_s"] == 0.5 and meta["cost"] == pytest.approx(0.001)
    assert meta["license"] == {"name": "Terms", "url": "https://x.test/t"} and meta["item"] == "hit_1"
    assert meta["params"] == {"prompt_influence": 0.6, "duration_seconds": 0.5} and "negative" not in meta
    assert audio_to_np(a)[0].shape[0] > 0


def run_chain(router: FakeSoundRouter, dirs: dict[str, pathlib.Path], **proc: Any) -> dict[str, Any]:
    a, meta = nodes.GalleySoundGenerate().run(prompt="p", duration=0.2, meta={"item": "hit_1"})
    res = nodes.GalleySoundProcess().run(audio=a, meta=meta, **proc)
    y, src, m = res["result"]
    assert res["ui"]["images"][0]["type"] == "temp"
    ui: dict[str, Any] = nodes.GalleySaveSound().save(audio=y, source=src, meta=m, subfolder="sfx", name="hit_1")["ui"]
    return ui


def test_process_and_save_chain(router: FakeSoundRouter, dirs: dict[str, pathlib.Path]) -> None:
    ui = run_chain(router, dirs)
    wav = pathlib.Path(ui["galley_files"][0])
    assert wav == dirs["out"] / "sfx" / "hit_1_00001.wav"
    for f in ("hit_1_00001.src.wav", "hit_1_00001.json", "hit_1_00001.preview.png"):
        assert (wav.parent / f).is_file()
    rec = json.loads(wav.with_suffix(".json").read_text())
    assert rec["qc"]["ok"], rec["qc"]["fails"]
    assert rec["qc_limits"]["max_lead_ms"] == 5 and rec["process"]["params"]["loudness"] == -16
    assert ui["images"][0] == {"filename": "hit_1_00001.preview.png", "subfolder": "sfx", "type": "output"}
    assert ui["galley_sound"][0]["ok"] is True


def test_redo_does_not_ask_upstream(router: FakeSoundRouter, dirs: dict[str, pathlib.Path]) -> None:
    wav = pathlib.Path(run_chain(router, dirs)["galley_files"][0])
    node = nodes.GalleySoundProcess()
    assert node.check_lazy_status(source=str(wav), audio=None, meta=None) == []
    assert node.check_lazy_status(source="", audio=None, meta=None) == ["audio", "meta"]
    res = node.run(source=str(wav), gain_db=-6)
    y, src, meta = res["result"]
    assert meta["from"] == "hit_1_00001.wav" and meta["cost"] == 0.0 and meta["fix"]["gain_db"] == -6
    assert meta["item"] == "hit_1" and meta["duration"] == 0.2
    nodes.GalleySaveSound().save(audio=y, source=src, meta=meta, subfolder="sfx", name="hit_1")
    assert (wav.parent / "hit_1_00002.wav").is_file() and len(router.calls) == 1


def test_save_outside_output_dir_shows_temp_copy(router: FakeSoundRouter, dirs: dict[str, pathlib.Path],
                                                  tmp_path: pathlib.Path) -> None:
    a, meta = nodes.GalleySoundGenerate().run(prompt="p", duration=0.2)
    y, src, m = nodes.GalleySoundProcess().run(audio=a, meta=meta)["result"]
    ui = nodes.GalleySaveSound().save(audio=y, source=src, meta=m, subfolder=str(tmp_path / "game"), name="x")["ui"]
    assert ui["images"][0]["type"] == "temp" and (tmp_path / "game" / "x_00001.wav").is_file()


def test_finalize_wav_in_editor(router: FakeSoundRouter, dirs: dict[str, pathlib.Path]) -> None:
    wav = pathlib.Path(run_chain(router, dirs)["galley_files"][0])
    run_chain(router, dirs)
    dest, replaced, removed = finalize_asset(str(wav), "sfx", "hit_1", dirs["out"], cleanup=True)
    assert dest.name == "hit_1.wav" and not replaced and removed == 2
    rec = json.loads(dest.with_suffix(".json").read_text())
    assert rec["credits"].startswith("| hit_1.wav | AI 生成（el:sfx，")
    assert sorted(f.name for f in dest.parent.iterdir()) == ["hit_1.json", "hit_1.wav"]


def test_briefs_route_returns_duration() -> None:
    items = routes.briefs_items(text="asset_type: sound_effect\nitems:\n  - {id: a, brief: 笃, duration: 0.15}\n")
    assert items["items"][0]["duration"] == 0.15 and items["items"][0]["asset_type"] == "sound_effect"
