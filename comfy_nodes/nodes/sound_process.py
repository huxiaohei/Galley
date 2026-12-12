"""本机处理：去头尾静音、截到想要的长度、淡入淡出、响度对齐，再量一遍指标、画波形频谱图。不花钱。"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from galley import audio as audio_lib  # run() 的参数叫 audio（ComfyUI 按输入名传参），模块换个名字
from galley import sound
from galley.audio import ProcessParams, QCLimits
from galley.core import records
from galley.core.errors import InputError

from ..common import CATEGORY, META_OUT, ga_errors
from ..tensors import audio_to_np, np_to_audio

PREVIEW_SUBFOLDER = "game_art_sound"
LAZY_INPUTS = ("audio", "meta")
# 重做时不从旧记录里带过来的字段：这些是那一条自己的文件、处理和质检结果
_PER_FILE = ("file", "source", "preview", "saved_at", "credits", "copied_from", "process", "qc", "qc_limits",
             "fix", "from")


def _redo_source(path: str) -> tuple[audio_lib.Audio, dict[str, Any]]:
    """「按处理参数重做这条」：从那条候选的原始声音和记录出发。"""
    wav = records.checked_asset(Path(path.strip()), (".wav",))
    src = sound.source_of(wav)
    if not src.is_file():
        raise InputError("no_source", f"找不到这条音效的原始声音 {src.name}，没法重做")
    record = records.read_record(wav)
    meta = {k: v for k, v in record.items() if k not in _PER_FILE}
    meta.update({"from": wav.name, "cost": 0.0})  # 重做只在本机算，这一条没有花钱
    return audio_lib.read_wav(src), meta


class GASoundProcess:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO", "AUDIO", "GA_META")
    RETURN_NAMES = ("audio", "source", "meta")
    DESCRIPTION = ("本机处理（不花钱）：把模型给的原始声音去掉头尾的静音、截到清单写的长度、加很短的淡入淡出、"
                   "把响度调到统一的大小，再量一遍时长、峰值、开头空当，画一张波形加频谱的图。\n"
                   "想修一条声音：改下面的参数，再点「保存音效」上的「按处理参数重做这条」，只在本机重算，不会重新出音效。")
    OUTPUT_TOOLTIPS = ("处理好的声音，接「保存音效」的 audio，也可以接「预览音频」试听。",
                       "原始声音（没处理过的），接「保存音效」的 source，存下来以后修整都从它重新算。", META_OUT)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        def num(default: float, lo: float, hi: float, step: float, tip: str) -> tuple[str, dict[str, Any]]:
            return ("FLOAT", {"default": default, "min": lo, "max": hi, "step": step, "tooltip": tip})

        return {
            "required": {
                "audio": ("AUDIO", {"lazy": True, "tooltip": "模型给的原始声音，接「出音效」的 audio。"}),
                "meta": ("GA_META", {"lazy": True, "tooltip": "接「出音效」的 meta，里面有清单写的时长。"}),
                "trim_start_ms": num(0, 0, 1000, 1, (
                    "去掉开头的静音以后，再多截掉开头多少毫秒。开头有一段不想要的前奏时用。0 = 不截。")),
                "length": num(0, 0, 4, 0.01, (
                    "截到多长（秒）。0 = 按清单写的时长截。程序会在这个长度前后 0.05 秒里找最安静的地方截，"
                    "免得把一声响截成两半。")),
                "gain_db": num(0, -24, 24, 0.5, (
                    "在统一的响度上再加大（正数）或减小（负数）多少 dB。6 dB 大约是听起来响一倍。"
                    "峰值顶到上限时加不上去。")),
                "pitch": num(0, -12, 12, 0.5, (
                    "变调，单位是半音：正数变高变尖，负数变低变闷。是靠加快或放慢实现的，所以长度也会跟着变短或变长。")),
                "fade_in_ms": num(2, 0, 100, 1, "开头的淡入有多少毫秒，防止开头爆一下。打击声保持 1～3。"),
                "fade_out_ms": num(8, 0, 500, 1, "结尾的淡出有多少毫秒，防止截断处爆一下。"),
                "loudness": num(-16, -40, -6, 0.5, (
                    "统一的响度（短片段近似 LUFS，数越大越响）。所有音效用同一个数，听起来才在一个量级。"
                    "这个数只用来让几条音效彼此对齐，不能和别的软件测出的 LUFS 直接比。")),
                "normalize": ("BOOLEAN", {"default": True, "tooltip": "关掉就不调响度，只保证峰值不超过上限。"}),
                "peak_db": num(-1, -12, 0, 0.5, "峰值上限（dB）。默认 -1，留一点余量，免得游戏里叠在一起时破音。"),
                "silence_db": num(-50, -90, -20, 1, "头尾低于这个电平的部分算静音，去掉。"),
                "max_diff": num(0.1, 0.01, 2, 0.01, "质检：长度和清单写的差多少秒以内算合格。"),
                "max_lead_ms": num(5, 0, 200, 1, "质检：开头最多允许多少毫秒的空当。出手、命中的声音要一触发就响。"),
            },
            "optional": {
                "source": ("STRING", {"default": "", "tooltip": (
                    "一般留空，由「保存音效」上的「按处理参数重做这条」自动填入那条候选的路径，跑完马上清空。"
                    "填了路径时，不再向上游要声音（扩写和出音效都不运行，不花钱），改用那条候选的原始声音重新处理。")}),
            },
        }

    def check_lazy_status(self, source: str = "", **kw: Any) -> list[str]:
        """平时向上游要声音；重做时不要，上游的扩写和出音效就不会执行。"""
        if (source or "").strip():
            return []
        return [name for name in LAZY_INPUTS if name in kw and kw[name] is None]

    @ga_errors
    def run(self, audio: dict[str, Any] | None = None, meta: dict[str, Any] | None = None, source: str = "",
            silence_db: float = -50, fade_in_ms: float = 2, fade_out_ms: float = 8, loudness: float = -16,
            normalize: bool = True, peak_db: float = -1, trim_start_ms: float = 0, length: float = 0,
            pitch: float = 0, gain_db: float = 0, max_diff: float = 0.1, max_lead_ms: float = 5) -> dict[str, Any]:
        params = ProcessParams(silence_db=silence_db, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms,
                               loudness=loudness, normalize=normalize, peak_db=peak_db, trim_start_ms=trim_start_ms,
                               length=length, pitch=pitch, gain_db=gain_db)
        limits = QCLimits(max_diff=max_diff, max_lead_ms=max_lead_ms)
        if (source or "").strip():
            src, base = _redo_source(source)
        else:
            if audio is None:
                raise InputError("no_audio", "没有接声音：请把「出音效」的 audio 接到这里")
            raw, sr = audio_to_np(audio)
            src, base = audio_lib.resample(raw, sr, audio_lib.SR), dict(meta or {})
        target = sound.target_of(base)
        y, info, qc = sound.render(src, target, params, limits)
        out = {**base, "process": info, "qc": qc, "qc_limits": limits.model_dump()}
        if base.get("from"):
            out["fix"] = params.model_dump()  # 编辑器里重做的：记下这次用的整组参数
        return {"ui": {"images": [_show(audio_lib.preview(y, qc, str(base.get("item") or "")))],
                       "ga_sound": [{"ok": qc["ok"], "fails": qc["fails"], "metrics": qc["metrics"]}]},
                "result": (np_to_audio(y, audio_lib.SR), np_to_audio(src, audio_lib.SR), out)}



def _show(image: Any) -> dict[str, str]:
    """把预览图存进 ComfyUI 的临时目录，节点上就能显示。"""
    import folder_paths  # ComfyUI 之外不存在，惰性导入

    folder = Path(folder_paths.get_temp_directory()) / PREVIEW_SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex[:12]}.png"
    image.save(folder / name, format="PNG")
    return {"filename": name, "subfolder": PREVIEW_SUBFOLDER, "type": "temp"}
