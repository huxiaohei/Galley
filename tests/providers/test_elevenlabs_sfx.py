import json
import pathlib
from collections.abc import Iterator

import pytest
import responses as rsps

from galley.core.config import ProviderConfig, Settings, Target, model_choices
from galley.core.errors import InputError, UpstreamError
from galley.providers.base import SoundRequest
from galley.providers.elevenlabs_sfx import ElevenLabsSFXProvider
from galley.providers.registry import get_provider, get_sound_provider

BASE = "https://api.el.test/v1"


@pytest.fixture
def mocked() -> Iterator[rsps.RequestsMock]:
    with rsps.RequestsMock() as m:
        yield m


@pytest.fixture
def prov() -> ElevenLabsSFXProvider:
    return ElevenLabsSFXProvider("el", ProviderConfig(type="elevenlabs_sfx", base_url=BASE, timeout=5), "k")


def test_request_shape_and_audio_bytes(prov: ElevenLabsSFXProvider, mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/sound-generation", body=b"ID3fake", content_type="audio/mpeg")
    req = SoundRequest(prompt="bow twang", duration=0.5,
                       params={"output_format": "mp3_44100_128", "prompt_influence": 0.6})
    r = prov.sound(req, model="eleven_text_to_sound_v3")
    call = mocked.calls[0].request
    assert call.url == f"{BASE}/sound-generation?output_format=mp3_44100_128"
    assert call.headers["xi-api-key"] == "k"
    body = json.loads(call.body or b"{}")
    assert body == {"text": "bow twang", "duration_seconds": 0.5, "model_id": "eleven_text_to_sound_v3",
                    "loop": False, "prompt_influence": 0.6}
    assert r.data == b"ID3fake" and r.format == "mp3_44100_128" and r.seconds == 0.5


def test_default_format_is_mp3(prov: ElevenLabsSFXProvider, mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/sound-generation", body=b"x", content_type="audio/mpeg")
    assert prov.sound(SoundRequest(prompt="p", duration=1), model="m").format == "mp3_44100_128"


def test_json_instead_of_audio_is_upstream_error(prov: ElevenLabsSFXProvider, mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/sound-generation", json={"detail": "quota"})
    with pytest.raises(UpstreamError) as e:
        prov.sound(SoundRequest(prompt="p", duration=1), model="m")
    assert e.value.code == "not_audio" and "quota" in e.value.details["body"]


def test_http_error_keeps_body(prov: ElevenLabsSFXProvider, mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/sound-generation", status=401, json={"detail": {"message": "invalid key"}})
    with pytest.raises(UpstreamError) as e:
        prov.sound(SoundRequest(prompt="p", duration=1), model="m")
    assert e.value.code == "http_401" and "invalid key" in e.value.message


def _settings(tmp_path: pathlib.Path) -> Settings:
    return Settings(
        providers={"el": ProviderConfig(type="elevenlabs_sfx", base_url=BASE, api_key_env="EL_KEY"),
                   "oa": ProviderConfig(type="openai_compatible", base_url=BASE)},
        profiles={"text": [Target(provider="oa", model="t")], "sound": [Target(provider="el", model="s")]},
        comfy_root=tmp_path, config_dir=tmp_path, data_dir=tmp_path)


def test_registry_and_choices(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(tmp_path)
    monkeypatch.setenv("EL_KEY", "k")
    assert isinstance(get_sound_provider(s, "el"), ElevenLabsSFXProvider)
    with pytest.raises(InputError):
        get_sound_provider(s, "oa")
    with pytest.raises(InputError):
        get_provider(s, "el")
    assert model_choices(s) == ["text", "oa:t"]
    assert model_choices(s, kind="sound") == ["sound", "el:s"]


def _relay(tmp_path: pathlib.Path) -> Settings:
    """中转站：同一家既有文字模型，又在 sound_models 里声明了音效模型。"""
    return Settings(
        providers={"hub": ProviderConfig(type="openai_compatible", base_url=BASE, api_key_env="HUB_KEY",
                                         sound_models=["eleven_text_to_sound_*"],
                                         models=["extra", "eleven_text_to_sound_v2"])},
        profiles={"text": [Target(provider="hub", model="t")],
                  "sound": [Target(provider="hub", model="eleven_text_to_sound_v3")]},
        comfy_root=tmp_path, config_dir=tmp_path, data_dir=tmp_path)


def test_relay_shares_address_and_key(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                                      mocked: rsps.RequestsMock) -> None:
    s = _relay(tmp_path)
    monkeypatch.setenv("HUB_KEY", "k")
    mocked.post(f"{BASE}/sound-generation", body=b"x", content_type="audio/mpeg")
    get_sound_provider(s, "hub").sound(SoundRequest(prompt="p", duration=1), model="eleven_text_to_sound_v3")
    headers = mocked.calls[0].request.headers
    # 中转站认哪个头没有文档：两个都带
    assert headers["xi-api-key"] == "k" and headers["Authorization"] == "Bearer k"
    assert model_choices(s) == ["text", "hub:t", "hub:extra"]
    assert model_choices(s, kind="sound") == ["sound", "hub:eleven_text_to_sound_v3", "hub:eleven_text_to_sound_v2"]


def test_direct_sends_only_xi_api_key(prov: ElevenLabsSFXProvider, mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/sound-generation", body=b"x", content_type="audio/mpeg")
    prov.sound(SoundRequest(prompt="p", duration=1), model="m")
    assert "Authorization" not in mocked.calls[0].request.headers


def test_router_refuses_non_sound_model_on_relay(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from galley.core.ledger import Ledger
    from galley.providers.router import Router

    s = _relay(tmp_path)
    monkeypatch.setenv("HUB_KEY", "k")
    with pytest.raises(InputError) as e:  # 没有发出任何请求（没开 mock，发了会报连接错误）
        Router(s, Ledger(tmp_path / "l.jsonl", s.pricing)).sound("hub:t", SoundRequest(prompt="p", duration=1), tag="t")
    assert e.value.code == "not_sound_model"
