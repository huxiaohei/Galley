import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import responses as rsps
from PIL import Image

from galley.core.config import ProviderConfig, Settings, Target, model_choices
from galley.core.errors import InputError, UpstreamError
from galley.core.ledger import Ledger
from galley.providers.base import VideoRequest
from galley.providers.registry import get_video_provider
from galley.providers.router import Router
from galley.providers.video.unified import UnifiedVideoProvider, video_base_url

BASE = "https://hub.test/ai/v1"


@pytest.fixture
def mocked() -> Iterator[rsps.RequestsMock]:
    with rsps.RequestsMock() as m:
        yield m


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s

    def __call__(self) -> float:
        return self.now


def cfg(**kw: object) -> ProviderConfig:
    return ProviderConfig.model_validate({"type": "openai_compatible", "base_url": "https://hub.test/v1",
                                          "video_models": ["wan*"], "timeout": 5, **kw})


def frame() -> Image.Image:
    return Image.new("RGB", (8, 8), (255, 0, 255))


def provider(clock: FakeClock) -> UnifiedVideoProvider:
    return UnifiedVideoProvider("hub", cfg(), "k", sleep=clock.sleep, clock=clock)


def test_base_url_is_derived_from_the_openai_one() -> None:
    assert video_base_url(cfg(), "https://hub.test/v1") == BASE
    assert video_base_url(cfg(), "https://hub.test/v1/") == BASE
    assert video_base_url(cfg(video_base_url="https://v.test/x/"), "https://hub.test/v1") == "https://v.test/x"


def test_submit_poll_download(mocked: rsps.RequestsMock) -> None:
    clock = FakeClock()
    mocked.post(f"{BASE}/videos", json={"id": "t1", "status": "in_progress"})
    mocked.get(f"{BASE}/videos/t1", json={"id": "t1", "status": "in_progress"})
    mocked.get(f"{BASE}/videos/t1", json={"id": "t1", "status": "completed", "usage": {"cost": 0.705}})
    mocked.get(f"{BASE}/videos/t1/content", body=b"mp4bytes", content_type="video/mp4")
    req = VideoRequest(prompt="swing", first_frame=frame(), last_frame=frame(), duration=5.0,
                       params={"poll_seconds": 3, "seed": None})
    r = provider(clock).image_to_video(req, model="wan2.7-i2v")
    sent = mocked.calls[0].request
    assert sent.headers["Authorization"] == "Bearer k"
    body = json.loads(sent.body or b"{}")
    assert body["model"] == "wan2.7-i2v" and body["duration"] == 5 and body["resolution"] == "720p"
    assert "seed" not in body and "poll_seconds" not in body
    assert [f["frame_type"] for f in body["frame_images"]] == ["first_frame", "last_frame"]
    assert body["frame_images"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert r.data == b"mp4bytes" and r.seconds == 5 and r.cost == 0.705 and r.last_frame_used
    assert r.raw["task_id"] == "t1" and clock.sleeps == [3.0, 3.0]


def test_model_without_last_frame_support_and_veo_style_params(mocked: rsps.RequestsMock) -> None:
    clock = FakeClock()
    mocked.post(f"{BASE}/videos", json={"id": "t2", "status": "completed"})
    mocked.get(f"{BASE}/videos/t2/content", body=b"v", content_type="video/mp4")
    req = VideoRequest(prompt="p", first_frame=frame(), last_frame=frame(), duration=6,
                       params={"last_frame": False, "resolution": None, "aspect_ratio": "16:9"})
    r = provider(clock).image_to_video(req, model="veo-3.1-fast")
    body = json.loads(mocked.calls[0].request.body or b"{}")
    assert len(body["frame_images"]) == 1 and "resolution" not in body and body["aspect_ratio"] == "16:9"
    assert not r.last_frame_used and r.cost is None


def test_failed_task_and_timeout(mocked: rsps.RequestsMock) -> None:
    clock = FakeClock()
    mocked.post(f"{BASE}/videos", json={"id": "t3", "status": "failed", "error": "content policy"})
    with pytest.raises(UpstreamError) as e:
        provider(clock).image_to_video(VideoRequest(prompt="p", first_frame=frame(), duration=5), model="wan")
    assert e.value.code == "video_failed" and "content policy" in e.value.message
    mocked.post(f"{BASE}/videos", json={"id": "t4", "status": "pending"})
    mocked.get(f"{BASE}/videos/t4", json={"id": "t4", "status": "pending"})
    req = VideoRequest(prompt="p", first_frame=frame(), duration=5, params={"poll_seconds": 10, "max_wait": 25})
    with pytest.raises(UpstreamError) as e:
        provider(clock).image_to_video(req, model="wan")
    assert e.value.code == "video_timeout" and e.value.details["task_id"] == "t4"


def test_content_that_is_not_video(mocked: rsps.RequestsMock) -> None:
    mocked.post(f"{BASE}/videos", json={"id": "t5", "status": "completed"})
    mocked.get(f"{BASE}/videos/t5/content", json={"error": "expired"})
    with pytest.raises(UpstreamError) as e:
        provider(FakeClock()).image_to_video(VideoRequest(prompt="p", first_frame=frame(), duration=5), model="wan")
    assert e.value.code == "not_video"


def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate({
        "providers": {"hub": {"type": "openai_compatible", "base_url": "https://hub.test/v1", "api_key_env": "HUBK",
                              "video_models": ["wan*"], "models": ["wan2.7-i2v", "gpt-x"]}},
        "profiles": {"text": [{"provider": "hub", "model": "gpt-x"}],
                     "video": [{"provider": "hub", "model": "wan2.7-i2v", "params": {"duration": 5}}]},
        "pricing": {"hub:wan2.7-i2v": {"per_second": 0.1}},
        "comfy_root": tmp_path, "config_dir": tmp_path, "data_dir": tmp_path})


def test_video_models_get_their_own_dropdown(tmp_path: Path) -> None:
    s = settings(tmp_path)
    assert model_choices(s) == ["text", "hub:gpt-x"]
    assert model_choices(s, kind="video") == ["video", "hub:wan2.7-i2v"]


def test_registry_needs_declared_video_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUBK", "k")
    s = settings(tmp_path)
    assert isinstance(get_video_provider(s, "hub"), UnifiedVideoProvider)
    s.providers["hub"].video_models = []
    with pytest.raises(InputError):
        get_video_provider(s, "hub")


def test_router_records_upstream_cost_and_blocks_non_video_models(tmp_path: Path, mocked: rsps.RequestsMock,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUBK", "k")
    s = settings(tmp_path)
    ledger = Ledger(tmp_path / "ledger.jsonl", s.pricing)
    router = Router(s, ledger)
    mocked.post(f"{BASE}/videos", json={"id": "t6", "status": "completed", "usage": {"cost": 0.7}})
    mocked.get(f"{BASE}/videos/t6/content", body=b"v", content_type="video/mp4")
    result, target = router.video("video", VideoRequest(prompt="p", first_frame=frame(), duration=5), tag="anim/x")
    assert target.model == "wan2.7-i2v" and result.seconds == 5
    assert ledger.spent("anim/") == pytest.approx(0.7)  # 上游报的实际费用，不是 5 秒 x 0.1
    s.profiles["bad"] = [Target(provider="hub", model="gpt-x")]
    with pytest.raises(InputError) as e:
        router.video("bad", VideoRequest(prompt="p", first_frame=frame(), duration=5), tag="anim/y")
    assert e.value.code == "not_video_model"


def test_kling_gets_the_short_prompt_when_the_full_one_is_too_long(mocked: rsps.RequestsMock) -> None:
    clock = FakeClock()
    mocked.post(f"{BASE}/videos", json={"id": "t3", "status": "completed"})
    mocked.get(f"{BASE}/videos/t3/content", body=b"v", content_type="video/mp4")
    req = VideoRequest(prompt="x" * 2600, short_prompt="short", first_frame=frame(), duration=5)
    r = provider(clock).image_to_video(req, model="kling-video-o1")
    body = json.loads(mocked.calls[0].request.body or b"{}")
    assert body["prompt"] == "short" and r.prompt_shortened


def test_prompt_limits_from_params_and_refusal_before_sending(mocked: rsps.RequestsMock) -> None:
    clock = FakeClock()
    long = VideoRequest(prompt="x" * 30, short_prompt="y" * 20, first_frame=frame(), duration=5,
                        params={"max_prompt": 10})
    with pytest.raises(InputError, match="最多 10 个；压缩后还有 20 个") as e:
        provider(clock).image_to_video(long, model="wan2.7-i2v")
    assert e.value.code == "prompt_too_long" and not mocked.calls
    mocked.post(f"{BASE}/videos", json={"id": "t4", "status": "completed"})
    mocked.get(f"{BASE}/videos/t4/content", body=b"v", content_type="video/mp4")
    free = long.model_copy(update={"params": {"max_prompt": 0}})   # 0 = 不限，kling 的内置上限也能这样关掉
    r = provider(clock).image_to_video(free, model="kling-video-o1")
    body = json.loads(mocked.calls[0].request.body or b"{}")
    assert body["prompt"] == "x" * 30 and "max_prompt" not in body and not r.prompt_shortened
