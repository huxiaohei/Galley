"""中转站的统一视频接口（aihubmix 的 /ai/v1/videos）：提交任务 → 轮询 → 下载。

一个接口转发多家图生视频模型（Wan、Veo、Seedance 等），请求体是同一种：
    POST <base>/videos  {"model", "prompt", "duration", "resolution", "frame_images": [...]}
    GET  <base>/videos/<id>            status: pending / in_progress / completed / failed / cancelled
    GET  <base>/videos/<id>/content    视频文件
首帧、尾帧用 data: URL 直接放进请求（2026-12-12 用 wan2.7-i2v 实测可用）。各模型允许的时长、分辨率不同
（veo 只认 4/6/8 秒、用 aspect_ratio 不用 resolution），在配置的 params 里写；params 里值为 null 的键从请求里去掉。
params 里 last_frame: false 表示这个模型不支持尾帧，请求里不带。完成后响应的 usage.cost 是实际费用。
请求一律带 generate_audio: false（doubao-seedance、happywan 默认出声音、要多花钱，游戏动画用不上）；
不认这个字段的模型（minimax-h3-max，接口按 additionalProperties: false 校验）在 params 里写 generate_audio: null 去掉。
提示词有长度上限的模型（kling 2500 个字符，超了中转站返回 400）：上限在 PROMPT_LIMITS 里，params 的 max_prompt
可以改（0 = 不限）；prompt 超了改发请求里的 short_prompt，还超就在发请求之前报错，不等上游拒收。
params 的 min_seconds 是这个模型最短能拍几秒：要的秒数（分段拍默认每段 4 秒）比它短时按它发。
"""
from __future__ import annotations

import fnmatch
import re
import time
from collections.abc import Callable
from typing import Any

import requests

from galley.core.config import ProviderConfig
from galley.core.errors import InputError, UpstreamError
from galley.core.pictures import to_data_url
from galley.providers.base import VideoRequest, VideoResult

POLL_SECONDS = 10.0
MAX_WAIT_SECONDS = 1200.0  # 实测 5 秒 720p 一段 1–5 分钟
_DONE = "completed"
_FAILED = ("failed", "cancelled")
_BODY_LIMIT = 2000
_VIDEO_TYPES = ("video/", "application/octet-stream")
# 模型的提示词上限（字符数）。kling-video-o1：2026-12-13 中转站报 "prompt: size must be between 0 and 2500"
PROMPT_LIMITS: tuple[tuple[str, int], ...] = (("kling-*", 2500),)


def prompt_limit(model: str, params: dict[str, Any]) -> int:
    """这个模型的提示词最多几个字符（0 = 不限）：params 的 max_prompt 优先，其次 PROMPT_LIMITS。"""
    if params.get("max_prompt") is not None:
        return int(params["max_prompt"])
    return next((limit for pattern, limit in PROMPT_LIMITS if fnmatch.fnmatch(model, pattern)), 0)


def fit_prompt(req: VideoRequest, *, model: str) -> str:
    """要发的提示词：不超上限就发原样，超了发 short_prompt，还超就报错（这时还没发请求，不花钱）。"""
    limit = prompt_limit(model, req.params)
    if not limit or len(req.prompt) <= limit:
        return req.prompt
    short = req.short_prompt
    if short and len(short) <= limit:
        return short
    raise InputError("prompt_too_long", (
        f"提示词 {len(req.prompt)} 个字符，{model} 最多 {limit} 个"
        + (f"；压缩后还有 {len(short)} 个" if short else "")
        + "。把这个动作的描述写短一点、少加几条修正语句，或者换一个视频模型"),
        {"chars": len(req.prompt), "short_chars": len(short) if short else None, "limit": limit})


def video_base_url(config: ProviderConfig, base_url: str) -> str:
    """统一视频接口的地址：配置里写了 video_base_url 就用它，否则把 base_url 结尾的 /v1 换成 /ai/v1。"""
    if config.video_base_url:
        return config.video_base_url.rstrip("/")
    return re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/ai/v1"


class UnifiedVideoProvider:
    def __init__(self, name: str, config: ProviderConfig, api_key: str, *,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.config = config
        self._api_key = api_key
        self._base = video_base_url(config, config.base_url)
        self._sleep = sleep
        self._clock = clock

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> requests.Response:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            resp = requests.request(method, f"{self._base}{path}", headers=headers, json=body,
                                    timeout=self.config.timeout)
        except requests.RequestException as e:
            raise UpstreamError("network_error", f"网络错误 ({self.name}): {e}", {"retryable": True}) from e
        if not resp.ok:
            retryable = resp.status_code == 429 or resp.status_code >= 500
            details: dict[str, Any] = {"status": resp.status_code, "body": resp.text[:_BODY_LIMIT]}
            if retryable:
                details["retryable"] = True
            raise UpstreamError(f"http_{resp.status_code}",
                                f"上游返回 HTTP {resp.status_code} ({self.name})：{resp.text[:300]}", details)
        return resp

    def _json(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._request(method, path, body)
        try:
            data = resp.json()
        except ValueError as e:
            raise UpstreamError("bad_response", f"上游返回的不是 JSON ({self.name})",
                                {"body": resp.text[:_BODY_LIMIT]}) from e
        if not isinstance(data, dict):
            raise UpstreamError("bad_response", f"上游返回的不是对象 ({self.name})", {"body": resp.text[:_BODY_LIMIT]})
        return data

    def body(self, req: VideoRequest, *, model: str) -> tuple[dict[str, Any], bool]:
        """请求体和"带没带尾帧"。"""
        params = dict(req.params)
        params.pop("poll_seconds", None)
        params.pop("max_wait", None)
        params.pop("max_prompt", None)
        shortest = int(params.pop("min_seconds", 0) or 0)   # 模型最短能拍几秒：分段拍要 4 秒时按它抬上去
        send_last = bool(params.pop("last_frame", True)) and req.last_frame is not None
        frames: list[dict[str, Any]] = [
            {"frame_type": "first_frame", "image_url": {"url": to_data_url(req.first_frame)}}]
        if send_last and req.last_frame is not None:
            frames.append({"frame_type": "last_frame", "image_url": {"url": to_data_url(req.last_frame)}})
        body: dict[str, Any] = {"model": model, "prompt": fit_prompt(req, model=model),
                                "duration": max(round(req.duration), shortest),
                                "resolution": req.resolution, "frame_images": frames, "generate_audio": False}
        if req.seed is not None:
            body["seed"] = req.seed
        body.update(params)
        return {k: v for k, v in body.items() if v is not None}, send_last

    def image_to_video(self, req: VideoRequest, *, model: str) -> VideoResult:
        poll = float(req.params.get("poll_seconds", POLL_SECONDS))
        max_wait = float(req.params.get("max_wait", MAX_WAIT_SECONDS))
        body, sent_last = self.body(req, model=model)
        task = self._json("POST", "/videos", body)
        task_id = str(task.get("id") or "")
        if not task_id:
            raise UpstreamError("bad_response", f"提交视频任务后没拿到任务号 ({self.name})", {"body": str(task)[:300]})
        deadline = self._clock() + max_wait
        while str(task.get("status")) != _DONE:
            status = str(task.get("status"))
            if status in _FAILED:
                raise UpstreamError("video_failed", f"视频任务 {task_id} {status}：{task.get('error')}",
                                    {"task_id": task_id, "error": task.get("error")})
            if self._clock() >= deadline:
                raise UpstreamError(
                    "video_timeout",
                    f"视频任务 {task_id} 等了 {max_wait:.0f} 秒还没完成（任务没有取消，费用可能已经产生）",
                    {"task_id": task_id, "status": status})
            self._sleep(poll)
            task = self._json("GET", f"/videos/{task_id}")
        content = self._request("GET", f"/videos/{task_id}/content")
        ctype = content.headers.get("Content-Type", "").lower()
        if not content.content or not ctype.startswith(_VIDEO_TYPES):
            raise UpstreamError("not_video", f"上游返回的不是视频（{ctype or '没有类型'}）",
                                {"task_id": task_id, "body": content.text[:_BODY_LIMIT]})
        usage = task.get("usage")
        cost = usage.get("cost") if isinstance(usage, dict) else None
        return VideoResult(
            data=content.content, format="mp4", seconds=float(body["duration"]), last_frame_used=sent_last,
            cost=float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None,
            prompt_shortened=body["prompt"] != req.prompt,
            raw={"task_id": task_id, "status": task.get("status"), "usage": usage, "content_type": ctype,
                 "bytes": len(content.content)})
