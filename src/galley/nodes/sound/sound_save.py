"""保存音效：存成带编号的候选 wav，旁边是原始声音、记录和波形频谱图。"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from galley.core.errors import InputError
from galley.nodes.common import CATEGORY, META_IN, galley_errors
from galley.nodes.image.save_asset import PREVIEW_SUBFOLDER, _safe_name, check_location, save_dir
from galley.nodes.tensors import audio_to_np
from galley.sound import candidates, dsp


def _mono(a: dict[str, Any]) -> dsp.Audio:
    x, sr = audio_to_np(a)
    return dsp.resample(x, sr, dsp.SR)


class GalleySaveSound:
    CATEGORY = CATEGORY
    FUNCTION = "save"
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    OUTPUT_NODE = True
    DESCRIPTION = ("保存音效：存成带编号的 wav（单声道、44.1 kHz、16 位），旁边放三样东西：原始声音（.src.wav，"
                   "修整都从它重新算）、记录（.json，描述、提示词、模型、质检结果、估算费用、授权）、波形频谱图（.preview.png，"
                   "给听不了声音的人看）。节点上的按钮：「保存为定稿」「按处理参数重做这条」。")

    @classmethod
    def VALIDATE_INPUTS(cls, subfolder: str = "", name: str = "sfx") -> bool | str:
        try:
            check_location(subfolder if isinstance(subfolder, str) else "", name if isinstance(name, str) else "")
        except InputError as e:
            return f"「保存音效」节点：{e.message}"
        return True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "处理好的声音，接「本机处理」的 audio。"}),
                "source": ("AUDIO", {"tooltip": "原始声音，接「本机处理」的 source。"}),
                "meta": META_IN,
                "subfolder": ("STRING", {"default": "galley/sfx", "tooltip": (
                    "保存位置，文件夹不存在会自动创建。点一下这一栏会弹出文件夹选择窗口；"
                    "按住 Shift 再点可以手动输入。\n"
                    "· 相对路径：ComfyUI 输出目录下的子文件夹。\n"
                    "· 完整路径：直接存到电脑上的这个文件夹，比如游戏项目的音效目录。")}),
                "name": ("STRING", {"default": "sfx", "tooltip": (
                    "文件名前缀，在「提示词扩写」里点 item 选一条时会自动改成那一条的 id。"
                    "实际文件名会加编号，如 hit_1_00001.wav，不会覆盖已有的。")}),
            },
        }

    @galley_errors
    def save(self, audio: dict[str, Any], source: dict[str, Any], meta: dict[str, Any] | None = None,
             subfolder: str = "", name: str = "sfx") -> dict[str, Any]:
        import folder_paths  # ComfyUI 之外不存在，惰性导入

        name = _safe_name(name).removesuffix(".wav")
        root = Path(folder_paths.get_output_directory()).resolve()
        target = save_dir(subfolder, root)
        wav = candidates.save_candidate(target, name, _mono(source), _mono(audio), dict(meta or {}))
        preview = candidates.preview_of(wav)
        if target == root or root in target.parents:
            shown = {"filename": preview.name, "subfolder": target.relative_to(root).as_posix(), "type": "output"}
        else:  # 存在输出目录以外：编辑器只能显示它自己目录下的图，复制一份到临时目录
            temp = Path(folder_paths.get_temp_directory()) / PREVIEW_SUBFOLDER
            temp.mkdir(parents=True, exist_ok=True)
            copy = f"{uuid.uuid4().hex[:8]}_{preview.name}"
            shutil.copyfile(preview, temp / copy)
            shown = {"filename": copy, "subfolder": PREVIEW_SUBFOLDER, "type": "temp"}
        qc = (meta or {}).get("qc") or {}
        return {"ui": {"images": [shown], "galley_files": [str(wav)],
                       "galley_sound": [{"file": str(wav), "ok": qc.get("ok"), "fails": qc.get("fails", [])}]}}
