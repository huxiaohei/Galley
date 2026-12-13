"""Provider 协议与请求/结果数据类。"""
from __future__ import annotations

from typing import Any, Literal, Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    role: Literal["system", "user", "assistant"]
    text: str
    images: list[Image.Image] = Field(default_factory=list)


class ChatResult(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    raw: dict[str, Any]


class ImageRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: str
    negative: str = ""
    size: str = "1024x1024"
    n: int = 1
    transparent: bool = False
    seed: int | None = None
    refs: list[Image.Image] = Field(default_factory=list)
    mask: Image.Image | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ImageResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    images: list[Image.Image]
    partial: bool
    seed: int | None
    raw: dict[str, Any]


class Provider(Protocol):
    name: str

    def chat(self, messages: list[Message], *, model: str, json_mode: bool = False,
             params: dict[str, Any]) -> ChatResult: ...

    def generate(self, req: ImageRequest, *, model: str) -> ImageResult: ...

    def edit(self, req: ImageRequest, *, model: str) -> ImageResult: ...


class SoundRequest(BaseModel):
    prompt: str
    duration: float  # 向接口要多长（秒），按它计价
    params: dict[str, Any] = Field(default_factory=dict)


class SoundResult(BaseModel):
    data: bytes
    format: str  # 接口返回的格式，如 mp3_44100_128、pcm_44100
    seconds: float
    raw: dict[str, Any] = Field(default_factory=dict)


class SoundProvider(Protocol):
    """出音效的厂商。和出图的 Provider 分开，免得出图的厂商都要加一个用不上的方法。"""
    name: str

    def sound(self, req: SoundRequest, *, model: str) -> SoundResult: ...


class VideoRequest(BaseModel):
    """图生视频：首帧（必有）、尾帧（可选，要求视频结尾回到这张图）、提示词、时长。"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: str
    first_frame: Image.Image
    last_frame: Image.Image | None = None
    duration: float  # 秒，按它计价
    resolution: str = "720p"
    seed: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    short_prompt: str | None = None   # 压缩过的提示词：模型的提示词有长度上限、prompt 超了时改发它


class VideoResult(BaseModel):
    data: bytes
    format: str = "mp4"
    seconds: float
    last_frame_used: bool  # 请求里带了尾帧；模型不支持尾帧时为 False，交给初检的"结束姿势"兜底
    cost: float | None = None  # 上游报的实际费用（有就记账用它，没有按单价估）
    prompt_shortened: bool = False  # 发的是 short_prompt
    raw: dict[str, Any] = Field(default_factory=dict)


class VideoProvider(Protocol):
    """图生视频的厂商。视频接口多是"提交任务 → 轮询 → 下载"，和出图的同步接口分开。"""
    name: str

    def image_to_video(self, req: VideoRequest, *, model: str) -> VideoResult: ...
