"""ElevenLabs 文字生成音效接口：POST <base_url>/sound-generation，返回音频的原始字节。

直连 ElevenLabs 时密钥放在 xi-api-key 头里。经中转站时（bearer=True）同一把密钥再放一份到
Authorization: Bearer：中转站的其它接口都认这个头，它的音效接口认哪一个没有文档，两个都带上。
"""
from __future__ import annotations

from typing import Any

import requests

from galley.core.config import ProviderConfig
from galley.core.errors import UpstreamError
from galley.providers.base import SoundRequest, SoundResult

_BODY_LIMIT = 2000
DEFAULT_FORMAT = "mp3_44100_128"
_AUDIO_TYPES = ("audio/", "application/octet-stream")


class ElevenLabsSFXProvider:
    def __init__(self, name: str, config: ProviderConfig, api_key: str, *, bearer: bool = False) -> None:
        self.name = name
        self._bearer = bearer
        self.config = config
        self._api_key = api_key
        self._base = config.base_url.rstrip("/")

    def sound(self, req: SoundRequest, *, model: str) -> SoundResult:
        params = dict(req.params)
        fmt = str(params.pop("output_format", "") or DEFAULT_FORMAT)
        body: dict[str, Any] = {"text": req.prompt, "duration_seconds": req.duration, "model_id": model,
                                "loop": False, **params}
        headers = {"xi-api-key": self._api_key, "Content-Type": "application/json"}
        if self._bearer:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = requests.post(f"{self._base}/sound-generation", params={"output_format": fmt},
                                 headers=headers, json=body, timeout=self.config.timeout)
        except requests.RequestException as e:
            raise UpstreamError("network_error", f"网络错误 ({self.name}): {e}", {"retryable": True}) from e
        if not resp.ok:
            retryable = resp.status_code == 429 or resp.status_code >= 500
            details: dict[str, Any] = {"status": resp.status_code, "body": resp.text[:_BODY_LIMIT]}
            if retryable:
                details["retryable"] = True
            raise UpstreamError(f"http_{resp.status_code}",
                                f"上游返回 HTTP {resp.status_code} ({self.name})：{resp.text[:300]}", details)
        ctype = resp.headers.get("Content-Type", "").lower()
        if not resp.content or not ctype.startswith(_AUDIO_TYPES):
            raise UpstreamError("not_audio", f"上游返回的不是音频（{ctype or '没有类型'}）",
                                {"body": resp.text[:_BODY_LIMIT]})
        raw = {"content_type": ctype, "bytes": len(resp.content),
               "request_id": resp.headers.get("request-id") or resp.headers.get("x-request-id")}
        return SoundResult(data=resp.content, format=fmt, seconds=req.duration, raw=raw)
