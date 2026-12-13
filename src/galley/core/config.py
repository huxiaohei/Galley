"""配置模型、加载与 .env 解析。"""
from __future__ import annotations

import math
import os
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from galley.core.errors import InputError
from galley.core.paths import REPO_ROOT

EXAMPLE_CONFIG = REPO_ROOT / "config" / "config.example.yaml"


class ProviderConfig(BaseModel):
    type: str
    # 接口地址：写死在 base_url，或用 base_url_env 指向环境变量 / .env 里的键（优先，缺失时回退 base_url）
    base_url: str = ""
    base_url_env: str | None = None
    # 密钥所在的环境变量名；本机模型服务（如 Ollama）不需要密钥时可以不写
    api_key_env: str | None = None
    # 额外出现在节点"模型"下拉里的模型名（profiles 里用到的模型会自动出现，不必重复写）
    models: list[str] = Field(default_factory=list)
    # /models 不列出、但接口实际可用的模型（如部分厂商的出图模型）；galley config check 对它们放行
    unlisted_models: list[str] = Field(default_factory=list)
    # 走 Gemini 原生出图接口的模型名（支持通配符，如 "gemini-*"）。这些模型不认 OpenAI 的图片接口
    gemini_image_models: list[str] = Field(default_factory=list)
    # Gemini 原生接口的地址；不写时由 base_url 推出（把结尾的 /v1 换成 /gemini）
    gemini_base_url: str = ""
    # 走 ElevenLabs 原生音效接口（POST <base_url>/sound-generation）的模型名（支持通配符）。
    # 中转站用同一个地址、同一把密钥转发音效模型时写在这里，就不用另配一家；这些模型不在 /models 列表里
    sound_models: list[str] = Field(default_factory=list)
    # 走中转站统一视频接口（POST <video_base_url>/videos，提交任务 → 轮询 → 下载）的图生视频模型名（支持通配符）。
    # 中转站的 /models 列表不全，视频模型要到官网的模型页查到后写在这里，galley config check 按声明放行
    video_models: list[str] = Field(default_factory=list)
    # 统一视频接口的地址；不写时由 base_url 推出（把结尾的 /v1 换成 /ai/v1）
    video_base_url: str = ""
    timeout: float = 120
    extra: dict[str, Any] = Field(default_factory=dict)
    # 生成内容的授权条款（name、url），写进音效的 .json 和定稿给出的 CREDITS 那一行
    license: dict[str, str] | None = None

    @model_validator(mode="after")
    def _need_base_url(self) -> Self:
        if not self.base_url and not self.base_url_env:
            raise ValueError("provider 需要 base_url 或 base_url_env 之一")
        return self


class Target(BaseModel):
    provider: str
    model: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _from_str(cls, v: Any) -> Any:
        if isinstance(v, str):
            provider, sep, model = v.partition(":")
            if not sep or not provider or not model:
                raise ValueError(f"目标应为 'provider:model' 格式: {v!r}")
            return {"provider": provider, "model": model}
        return v


class Pricing(BaseModel):
    per_image: float = 0
    per_1k_input_tokens: float = 0
    per_1k_output_tokens: float = 0
    per_second: float = 0  # 音效、视频按请求的秒数计价
    # 按多少秒一档向上取整计费：1 表示不足 1 秒按 1 秒算（aihubmix），0 表示不取整（ElevenLabs 直连）
    second_step: float = 0

    def billed_seconds(self, seconds: float) -> float:
        if self.second_step <= 0:
            return seconds
        return math.ceil(round(seconds / self.second_step, 6)) * self.second_step

    def seconds_cost(self, seconds: float) -> float:
        return self.per_second * self.billed_seconds(seconds)


class Settings(BaseModel):
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    profiles: dict[str, list[Target]] = Field(default_factory=dict)
    pricing: dict[str, Pricing] = Field(default_factory=dict)
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_root: Path
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".galley")
    max_retries: int = 2
    # 节点"尺寸"下拉里的选项（宽x高）。能用哪些尺寸由出图模型决定，换模型时改这里
    image_sizes: list[str] = Field(default_factory=lambda: ["1024x1024", "1536x1024", "1024x1536"])
    # 解码 mp3 用的 ffmpeg；留空时按 PATH、/opt/homebrew/bin、/usr/local/bin 的顺序找
    ffmpeg: str = ""
    config_dir: Path

    @field_validator("comfy_root", "data_dir", "config_dir", mode="before")
    @classmethod
    def _expand(cls, v: Any) -> Any:
        return Path(os.path.expanduser(str(v))) if v is not None else v

    def _provider(self, provider: str) -> ProviderConfig:
        cfg = self.providers.get(provider)
        if cfg is None:
            raise InputError("unknown_provider", f"未配置的 provider: {provider}")
        return cfg

    def base_url(self, provider: str) -> str:
        cfg = self._provider(provider)
        url = os.environ.get(cfg.base_url_env) if cfg.base_url_env else None
        url = url or cfg.base_url
        if not url:
            raise InputError(
                "missing_base_url",
                f"缺少环境变量 {cfg.base_url_env}（接口地址），可写入 {self.config_dir / '.env'}",
                {"env": cfg.base_url_env, "dotenv": str(self.config_dir / ".env")},
            )
        return url

    def api_key(self, provider: str) -> str:
        cfg = self._provider(provider)
        if cfg.api_key_env is None:
            return "not-needed"
        key = os.environ.get(cfg.api_key_env)
        if not key:
            raise InputError(
                "missing_api_key",
                f"缺少环境变量 {cfg.api_key_env}，可写入 {self.config_dir / '.env'}",
                {"env": cfg.api_key_env, "dotenv": str(self.config_dir / ".env")},
            )
        return key


SOUND_PROVIDER_TYPES = ("elevenlabs_sfx",)  # 只能出音效的厂商类型


def is_sound_provider(settings: Settings, name: str) -> bool:
    """这一家是不是只能出音效（没有模型列表接口，也不能用来扩写、出图）。"""
    cfg = settings.providers.get(name)
    return cfg is not None and cfg.type in SOUND_PROVIDER_TYPES


def is_sound_model(settings: Settings, provider: str, model: str) -> bool:
    """这个模型是不是出音效的：只出音效的厂商的全部模型，或别的厂商在 sound_models 里声明的。"""
    cfg = settings.providers.get(provider)
    if cfg is None:
        return False
    return cfg.type in SOUND_PROVIDER_TYPES or any(fnmatchcase(model, pat) for pat in cfg.sound_models)


def is_video_model(settings: Settings, provider: str, model: str) -> bool:
    """这个模型是不是图生视频的：在这一家的 video_models 里声明了。"""
    cfg = settings.providers.get(provider)
    return cfg is not None and any(fnmatchcase(model, pat) for pat in cfg.video_models)


def video_profile(settings: Settings, name: str) -> str:
    """动作清单的 model、命令行的 --model 写的名字 → Router 认的模型组名。

    模型组名、provider:model 原样返回；只写了模型名（如 kling-video-o1）时找 video_models 里声明了它的那一家，
    恰好一家时补成 <那一家>:<模型>，没有或不止一家时报错。"""
    name = name.strip()
    if not name or name in settings.profiles or ":" in name:
        return name
    owners = sorted(p for p in settings.providers if is_video_model(settings, p, name))
    if len(owners) == 1:
        return f"{owners[0]}:{name}"
    if not owners:
        raise InputError("unknown_video_model", (
            f"{name} 既不是模型组，也没有哪一家在 video_models 里声明它：写成 <厂商>:<模型>，"
            "或请维护配置的人把它加进那一家的 video_models"), {"profiles": sorted(settings.profiles)})
    raise InputError("ambiguous_video_model",
                     f"{name} 在好几家的 video_models 里：写成 <厂商>:<模型>（{'、'.join(owners)}）")


ModelKind = Literal["general", "sound", "video"]


def model_kind(settings: Settings, provider: str, model: str) -> ModelKind:
    """模型属于哪一类：出音效的、图生视频的，还是其余的（文字、看图、出图）。"""
    if is_sound_model(settings, provider, model):
        return "sound"
    if is_video_model(settings, provider, model):
        return "video"
    return "general"


def model_choices(settings: Settings, *, kind: ModelKind = "general") -> list[str]:
    """节点"模型"下拉的选项：先是各 profile 名，再是配置里出现过的 provider:model。
    只列出 kind 这一类的模型组和模型（出音效、出视频的模型放进文字、出图的下拉里只会选错，反之亦然）。"""
    profiles = {k: v for k, v in settings.profiles.items()
                if bool(v) and all(model_kind(settings, t.provider, t.model) == kind for t in v)}
    out = list(profiles)
    for targets in profiles.values():
        out += [f"{t.provider}:{t.model}" for t in targets]
    for name, cfg in settings.providers.items():
        out += [f"{name}:{m}" for m in cfg.models if model_kind(settings, name, m) == kind]
    return list(dict.fromkeys(out))


def _parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def find_config_path() -> Path:
    env = os.environ.get("GALLEY_CONFIG")
    if env:
        return Path(os.path.expanduser(env))
    user = Path.home() / ".galley" / "config.yaml"
    if user.is_file():
        return user
    return EXAMPLE_CONFIG


def load_settings(path: Path | None = None) -> Settings:
    path = Path(os.path.expanduser(str(path))) if path else find_config_path()
    if not path.is_file():
        raise InputError("config_not_found", f"找不到配置文件: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise InputError("config_invalid", f"配置文件不是合法 YAML: {path}: {e}") from e
    if not isinstance(raw, dict):
        raise InputError("config_invalid", f"配置文件顶层必须是映射: {path}")
    config_dir = path.resolve().parent
    raw["config_dir"] = config_dir
    raw.setdefault("comfy_root", "~/Documents/ComfyUI")
    try:
        settings = Settings(**raw)
    except Exception as e:
        raise InputError("config_invalid", f"配置不合法 ({path}): {e}") from e
    _apply_dotenv(config_dir / ".env")
    return settings


# 本进程从 .env 写入 os.environ 的键 → 写入的值。ComfyUI 常驻进程重载配置时，
# 这些键按新的 .env 覆盖（或在 .env 删掉后撤销）；真实 shell 环境变量（未由我们写入，
# 或已被改成别的值）始终优先。
_FROM_DOTENV: dict[str, str] = {}


def _apply_dotenv(dotenv: Path) -> None:
    values = _parse_dotenv(dotenv) if dotenv.is_file() else {}
    ours = {k for k, v in _FROM_DOTENV.items() if os.environ.get(k) == v}
    for k in list(_FROM_DOTENV):
        if k not in ours:  # 已被别处改掉/删掉：不再归 .env 管
            del _FROM_DOTENV[k]
        elif k not in values:  # .env 里删掉了
            del os.environ[k]
            del _FROM_DOTENV[k]
    for k, v in values.items():
        if k not in os.environ or k in ours:
            os.environ[k] = v
            _FROM_DOTENV[k] = v
