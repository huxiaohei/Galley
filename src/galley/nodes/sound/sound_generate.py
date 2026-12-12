"""出音效：把扩写好的提示词和时长发给云端的音效模型，拿回一段原始声音。"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from galley.core.config import model_choices
from galley.nodes import common
from galley.nodes.common import (
    CATEGORY,
    META_IN,
    META_OUT,
    TAG_IN,
    changed_unless_seeded,
    galley_errors,
    resolve_tag,
    settings_or_none,
)
from galley.nodes.tensors import np_to_audio
from galley.prompting.briefs import MAX_DURATION, MIN_DURATION
from galley.providers.base import SoundRequest
from galley.sound import dsp
from galley.sound.candidates import requested_seconds


def sound_model_input() -> tuple[list[str], dict[str, Any]]:
    s = settings_or_none()
    choices = model_choices(s, kind="sound") if s else []
    if "sound" not in choices:
        choices.insert(0, "sound")
    return (choices, {"default": "sound", "tooltip": (
        "出音效用哪个模型。sound 是配置文件里排好的一组（按顺序尝试，出错自动换下一个），平时用它就行；"
        "带冒号的是直接指定某一个。想换厂商或模型，编辑 ~/.galley/config.yaml 的 profiles.sound。")})


class GalleySoundGenerate:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO", "GALLEY_META")
    RETURN_NAMES = ("audio", "meta")
    DESCRIPTION = ("出音效：把提示词发给云端的音效模型，拿回一段原始声音。这是出音效时花钱的一步，"
                   "按向模型要的秒数计费。模型最短只能出 0.5 秒，比这短的音效会多要一点，"
                   "再由下游的「本机处理」截到想要的长度。")
    OUTPUT_TOOLTIPS = ("模型给的原始声音，没有截短也没有调音量。接「本机处理」。", META_OUT)

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kw: Any) -> float:
        return changed_unless_seeded(cls, seed, **kw)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True, "tooltip": (
                    "音效的提示词：描述要什么声音。一般接「提示词扩写」的 prompt 输出（素材种类选 sound_effect）。")}),
                "duration": ("FLOAT", {"default": 0.3, "min": MIN_DURATION, "max": MAX_DURATION, "step": 0.01,
                                       "tooltip": (
                    "想要的长度（秒）。在「提示词扩写」里点 item 选清单里的一条时会自动填好。\n"
                    "模型最短只能出 0.5 秒：实际向模型要的是 max(0.5, 这个数 + 0.3) 秒，按这个计费，"
                    "多出来的部分由「本机处理」在安静的地方截掉。")}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2**53 - 1, "tooltip": (
                    "-1（默认）：每点一次运行都重新出一条，每次都计费。\n"
                    "固定数字：只要提示词和时长没变，再点运行直接用上次的声音，不重新出、不计费。"
                    "这个数不会发给模型，只是让 ComfyUI 决定要不要重新出。")}),
                "profile": sound_model_input(),
            },
            "optional": {"meta": META_IN, "tag": TAG_IN},
        }

    @galley_errors
    def run(self, prompt: str, duration: float, seed: int = -1, profile: str = "sound",
            meta: dict[str, Any] | None = None, tag: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
        tag = resolve_tag(tag, meta)
        router = common.get_router()
        seconds = requested_seconds(duration)
        result, target = router.sound(profile, SoundRequest(prompt=prompt, duration=seconds), tag=tag)
        x = dsp.decode(result.data, result.format, ffmpeg=router.settings.ffmpeg)
        pricing = router.settings.pricing.get(f"{target.provider}:{target.model}")
        provider_cfg = router.settings.providers.get(target.provider)
        # via：请求实际发到了哪个域名。经中转站出的和直连出的授权不一样，记录里要分得清
        via = urlsplit(router.settings.base_url(target.provider)).hostname if provider_cfg else None
        out = dict(meta or {})
        out.update(kind="sound", prompt=prompt, tag=tag, provider=target.provider, model=target.model, via=via,
                   params={**target.params, "duration_seconds": seconds}, duration=round(float(duration), 3),
                   requested_s=seconds, billed_s=pricing.billed_seconds(seconds) if pricing else None,
                   cost=round(pricing.seconds_cost(seconds), 6) if pricing else None,
                   generated_at=datetime.now(UTC).isoformat(),
                   license=provider_cfg.license if provider_cfg else None)
        out.pop("negative", None)
        return (np_to_audio(x, dsp.SR), out)
