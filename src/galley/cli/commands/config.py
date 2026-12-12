"""galley config：检查配置、密钥、ComfyUI 和各家模型。"""
from __future__ import annotations

from typing import Any

import typer

from galley.cli import common
from galley.cli._apps import config_app
from galley.core.catalog import probe_models
from galley.core.config import is_sound_model, is_sound_provider, is_video_model, load_settings
from galley.core.errors import GalleyError, InputError
from galley.sound import dsp


# ---------------------------------------------------------------- config check
@config_app.command("check")
def config_check(as_json: bool = typer.Option(False, "--json", help="stdout 输出单个 JSON 对象")) -> None:
    """校验配置并探活。退出码：0 全部通过；3 存在本地问题（缺密钥/密钥被拒/节点未安装）；
    4 仅存在上游不可达（provider 或 ComfyUI 连不上）。"""
    def body() -> None:
        settings = load_settings()
        checks: list[dict[str, Any]] = []

        def add(name: str, ok: bool, msg: str, fix: str = "", kind: str = "local", warn: bool = False) -> None:
            checks.append({"name": name, "ok": ok, "message": msg, "fix": fix, "kind": kind, "warn": warn})

        add("配置文件", True, f"已加载，配置目录 {settings.config_dir}")
        for name, cfg in settings.providers.items():
            label = f"provider {name}"
            try:
                base_url = settings.base_url(name)
                key = settings.api_key(name)
            except InputError as e:
                var = cfg.base_url_env if e.code == "missing_base_url" else cfg.api_key_env
                add(label, False, e.message, f"设置环境变量 {var}，或写入 {settings.config_dir / '.env'}")
                continue
            if is_sound_provider(settings, name):
                # 音效厂商没有模型列表接口；不为了检查去出一条（要花钱），只确认密钥已经设了
                add(label, True, f"已设置密钥 {cfg.api_key_env}；音效接口没有不花钱的探测办法，"
                                 "通不通、密钥对不对都没查，要出一条才知道")
                continue
            kind, msg, upstream_models = probe_models(base_url, key)
            if kind == "ok":
                used = sorted({t.model for ts in settings.profiles.values() for t in ts if t.provider == name})
                sounds = [m for m in used if is_sound_model(settings, name, m)]
                videos = [m for m in used if is_video_model(settings, name, m)]
                wanted = [m for m in used if m not in sounds and m not in videos]
                declared = [m for m in wanted if m not in upstream_models and m in cfg.unlisted_models]
                missing = [m for m in wanted if m not in upstream_models and m not in cfg.unlisted_models]
                if missing:
                    add(label, False, f"上游模型列表里没有：{', '.join(missing)}",
                        f"用 GET {base_url}/models 核对模型名，修改 config.yaml 的 profiles 与 pricing；"
                        "若确认接口可用只是未列出，加入该 provider 的 unlisted_models")
                else:
                    note = f"（其中 {', '.join(declared)} 按 unlisted_models 声明放行）" if declared else ""
                    if sounds:
                        # 音效模型不在 /models 里，接口也没有不花钱的探测办法：照实说是按声明放行的
                        note += (f"；音效模型 {', '.join(sounds)} 按 sound_models 声明放行，"
                                 "音效接口通不通没查，要出一条才知道")
                    if videos:
                        # 中转站的模型列表不全，视频接口也没有不花钱的探测办法
                        note += (f"；视频模型 {', '.join(videos)} 按 video_models 声明放行，"
                                 "视频接口通不通没查，要生成一段才知道")
                    add(label, True, f"{base_url}/models 可访问（{msg}），配置的 {len(wanted)} 个模型都可用{note}")
            elif kind == "bad_response":
                add(label, False, f"{base_url}/models {msg}",
                    "检查 base_url：OpenAI 兼容接口一般以 /v1 结尾（如 https://aihubmix.com/v1）")
            elif kind == "auth":
                add(label, False, msg, f"检查 {cfg.api_key_env} 的值是否正确")
            else:
                add(label, False, f"{base_url}/models {msg}", "检查网络与 base_url", kind="upstream")
        priced = set(settings.pricing)
        no_price = sorted({f"{t.provider}:{t.model}" for ts in settings.profiles.values() for t in ts} - priced)
        if no_price:
            add("单价", True, f"{', '.join(no_price)} 没有配单价（pricing），用到它们时费用估不出来或偏低",
                warn=True)
        if any(is_sound_model(settings, t.provider, t.model)
               and str(t.params.get("output_format", "mp3")).startswith("mp3")
               for ts in settings.profiles.values() for t in ts):
            try:
                add("ffmpeg", True, f"找到 {dsp.find_ffmpeg(settings.ffmpeg)}（解码 mp3 音效用）")
            except InputError as e:
                add("ffmpeg", False, e.message, "brew install ffmpeg，或在 config.yaml 里写 ffmpeg: <完整路径>")
        if "video" in settings.profiles:
            from galley.anim import video

            video.set_ffmpeg_path(settings.ffmpeg)
            problems = video.encoder_problems()
            if problems:
                add("动画的 ffmpeg", False, "；".join(f"{k}：{v}" for k, v in problems.items()),
                    "brew install ffmpeg（要带 libvpx-vp9 和 libx264），或在 config.yaml 里写 ffmpeg: <完整路径>")
            else:
                add("动画的 ffmpeg", True, "ffmpeg、ffprobe、VP9 透明度、libx264 都能用")
        client = common.ComfyClient(settings.comfy_url, timeout=10)
        if not client.ping():
            add("ComfyUI", False, f"无法连接 {settings.comfy_url}", "启动 ComfyUI，或修改配置中的 comfy_url",
                kind="upstream")
        else:
            add("ComfyUI", True, f"{settings.comfy_url} 可访问")
            try:
                loaded = common.GALLEY_NODE_MARKER in client.object_info()
            except GalleyError as e:
                add("Galley 节点", False, e.message, "确认 ComfyUI 运行正常", kind="upstream")
            else:
                if loaded:
                    add("Galley 节点", True, f"ComfyUI 已加载 {common.GALLEY_NODE_MARKER}")
                else:
                    add("Galley 节点", False, f"ComfyUI 未加载 {common.GALLEY_NODE_MARKER}",
                        "运行 galley comfy install 后重启 ComfyUI")
        ok = all(c["ok"] for c in checks)
        code = 0 if ok else (3 if any(not c["ok"] and c["kind"] == "local" for c in checks) else 4)
        if as_json:
            common.emit_json({"ok": ok, "checks": checks})
        else:
            for c in checks:
                mark = "✗" if not c["ok"] else ("!" if c["warn"] else "✓")
                typer.echo(f"{mark} {c['name']}：{c['message']}")
                if not c["ok"] and c["fix"]:
                    typer.echo(f"    修复：{c['fix']}")
        if code:
            raise typer.Exit(code)

    common.guarded(as_json, body)


