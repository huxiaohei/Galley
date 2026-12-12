"""按配置实例化 provider。"""
from __future__ import annotations

from galley.core.config import Settings
from galley.core.errors import InputError
from galley.providers.base import Provider, SoundProvider, VideoProvider
from galley.providers.elevenlabs_sfx import ElevenLabsSFXProvider
from galley.providers.openai_compat import OpenAICompatProvider
from galley.providers.video.unified import UnifiedVideoProvider


def get_provider(settings: Settings, name: str) -> Provider:
    cfg = settings.providers.get(name)
    if cfg is None:
        raise InputError("unknown_provider", f"未配置的 provider: {name}")
    if cfg.type == "openai_compatible":
        resolved = cfg.model_copy(update={"base_url": settings.base_url(name)})
        return OpenAICompatProvider(name, resolved, settings.api_key(name))
    raise InputError("unknown_provider_type",
                     f"provider {name} 的 type 不支持: {cfg.type}（可用: openai_compatible）")


def get_sound_provider(settings: Settings, name: str) -> SoundProvider:
    cfg = settings.providers.get(name)
    if cfg is None:
        raise InputError("unknown_provider", f"未配置的 provider: {name}")
    # 直连 ElevenLabs，或中转站在 sound_models 里声明了音效模型（同一个地址和密钥，走 ElevenLabs 的原生接口）
    relay = cfg.type == "openai_compatible" and bool(cfg.sound_models)
    if cfg.type == "elevenlabs_sfx" or relay:
        resolved = cfg.model_copy(update={"base_url": settings.base_url(name)})
        return ElevenLabsSFXProvider(name, resolved, settings.api_key(name), bearer=relay)
    raise InputError("unknown_provider_type", (
        f"provider {name} 不能出音效：type 是 {cfg.type}，也没有在 sound_models 里声明音效模型"
        "（type 用 elevenlabs_sfx，或给 openai_compatible 的这一家加 sound_models）"))


def get_video_provider(settings: Settings, name: str) -> VideoProvider:
    cfg = settings.providers.get(name)
    if cfg is None:
        raise InputError("unknown_provider", f"未配置的 provider: {name}")
    if cfg.type == "openai_compatible" and cfg.video_models:
        resolved = cfg.model_copy(update={"base_url": settings.base_url(name)})
        return UnifiedVideoProvider(name, resolved, settings.api_key(name))
    raise InputError("unknown_provider_type", (
        f"provider {name} 不能出视频：没有在 video_models 里声明图生视频模型"
        "（到中转站官网的模型页查到模型名后写进这一家的 video_models）"))
