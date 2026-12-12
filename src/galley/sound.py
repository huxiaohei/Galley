"""音效候选的文件：保存、编号、本机修整、重新质检、定稿和 CREDITS 那一行。

一个候选在硬盘上是四个文件：
    hit_1_00001.wav           处理后的声音（单声道、44.1 kHz、16 位），游戏里用的就是它
    hit_1_00001.src.wav       接口给的原始声音，没经过任何处理；修整都从它重新算，所以改几次都不会越改越差
    hit_1_00001.json          记录：描述、提示词、模型、参数、处理了什么、质检结果、估算费用、授权
    hit_1_00001.preview.png   波形加频谱的图，给听不了声音的人看

「保存音效」节点和命令行（galley fix / qc / final）用的都是这里的函数。
"""
from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from galley import audio
from galley.audio import Audio, ProcessParams, QCLimits
from galley.core import records
from galley.core.errors import InputError

SOURCE_SUFFIX = ".src.wav"
PREVIEW_SUFFIX = ".preview.png"
MIN_REQUEST_S = 0.5   # 接口最短能出的长度
REQUEST_MARGIN_S = 0.3  # 比清单时长多要这么多，给"找安静的地方截断"留余地
FIX_KEYS = ("trim_start_ms", "length", "pitch", "gain_db", "fade_in_ms", "fade_out_ms")


def requested_seconds(target: float) -> float:
    """向接口要多长：max(0.5, 目标 + 0.3)，按 0.1 秒向上取整。"""
    want = max(MIN_REQUEST_S, float(target) + REQUEST_MARGIN_S)
    return math.ceil(round(want * 10, 6)) / 10


def is_sound(path: Path) -> bool:
    return Path(path).suffix.lower() == ".wav"


def source_of(wav: Path) -> Path:
    return wav.with_name(wav.stem + SOURCE_SUFFIX)


def preview_of(wav: Path) -> Path:
    return wav.with_name(wav.stem + PREVIEW_SUFFIX)


def next_number(folder: Path, name: str) -> int:
    """folder 里 <name>_NNNNN.* 已经用到的最大编号加一（图片、记录、音效都算，免得撞名）。"""
    pat = re.compile(re.escape(name) + r"_(\d{5})\..+")
    used = [int(m.group(1)) for f in Path(folder).iterdir() if (m := pat.fullmatch(f.name))] \
        if Path(folder).is_dir() else []
    return max(used, default=0) + 1


def params_of(record: dict[str, Any]) -> ProcessParams:
    proc = record.get("process")
    raw = proc.get("params") if isinstance(proc, dict) else None
    return ProcessParams.model_validate(raw if isinstance(raw, dict) else {})


def limits_of(record: dict[str, Any]) -> QCLimits:
    raw = record.get("qc_limits")
    return QCLimits.model_validate(raw if isinstance(raw, dict) else {})


def target_of(record: dict[str, Any]) -> float | None:
    v = record.get("duration")
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and v > 0 else None


def render(src: Audio, target: float | None, params: ProcessParams,
           limits: QCLimits) -> tuple[Audio, dict[str, Any], dict[str, Any]]:
    """原始声音 → （处理后的声音，处理记录，质检结果）。"""
    y, info = audio.process(src, target, params)
    return y, info, audio.measure(y, target, params, limits)


def save_candidate(folder: Path, name: str, src: Audio, y: Audio, record: dict[str, Any]) -> Path:
    """存成 folder 里下一个编号的候选：wav、原始声音、记录、预览图。返回 wav 的路径。"""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise InputError("bad_subfolder", f"无法使用这个文件夹 {folder}：{e}") from e
    wav = folder / f"{name}_{next_number(folder, name):05d}.wav"
    audio.write_wav(source_of(wav), src)
    audio.write_wav(wav, y)
    audio.preview(y, record.get("qc"), wav.name).save(preview_of(wav), format="PNG")
    out = {**record, "kind": "sound", "file": wav.name, "source": source_of(wav).name,
           "preview": preview_of(wav).name, "saved_at": datetime.now(UTC).isoformat()}
    records.write_record(wav, out)
    return wav


def _checked(wav: Path) -> tuple[Path, dict[str, Any]]:
    wav = records.checked_asset(wav, (".wav",))
    return wav, records.read_record(wav)


def fix_file(wav: Path, ops: dict[str, float]) -> Path:
    """本机修整（不花钱）：从这条候选的原始声音出发，用它原来的处理参数叠加这次的修整重新处理，
    存成下一个编号。原候选不动。ops 的键见 FIX_KEYS。"""
    wav, record = _checked(wav)
    ops = {k: float(v) for k, v in ops.items() if k in FIX_KEYS}
    if not ops:
        raise InputError("nothing_to_fix", (
            "没有说要怎么修：可以用 --start（截掉开头多少毫秒）、--length（截到多少秒）、--pitch（变调，半音）、"
            "--gain（音量加减多少 dB）、--fade-in / --fade-out（毫秒）"))
    src_path = source_of(wav)
    if not src_path.is_file():
        raise InputError("no_source", f"找不到这条音效的原始声音 {src_path.name}，没法重新处理")
    params = params_of(record).model_copy(update=ops)
    src = audio.read_wav(src_path)
    y, info, qc = render(src, target_of(record), params, limits_of(record))
    new = {k: v for k, v in record.items() if k not in ("file", "source", "preview", "saved_at", "credits",
                                                      "copied_from")}
    new.update(process=info, qc=qc, fix=ops, cost=0.0)  # 本机修整，这一条没有花钱
    new["from"] = wav.name
    return save_candidate(wav.parent, records.base_name(wav), src, y, new)


def requalify(wav: Path) -> dict[str, Any]:
    """按现在的 wav 重新量指标、重新画预览图，结果写回记录（手动改过 wav 以后用）。返回质检结果。"""
    wav, record = _checked(wav)
    y = audio.read_wav(wav)
    qc = audio.measure(y, target_of(record), params_of(record), limits_of(record))
    audio.preview(y, qc, wav.name).save(preview_of(wav), format="PNG")
    record["qc"] = qc
    records.write_record(wav, record)
    return qc


def credits_line(final: Path, record: dict[str, Any]) -> str:
    """可以直接贴进游戏 audio/CREDITS.md 的一行：| 文件 | 来源 | 授权 |。"""
    when = str(record.get("generated_at") or record.get("saved_at") or "")[:10] or "日期不详"
    model = f"{record.get('provider') or '?'}:{record.get('model') or '?'}"
    via = f"，经 {record['via']}" if record.get("via") else ""
    lic = record.get("license")
    if isinstance(lic, dict) and lic.get("name"):
        terms = f"{lic['name']} {lic.get('url', '')}".strip()
    else:
        terms = "授权没有核实（配置里没写这家的授权条款 providers.<名>.license）"
    return (f"| {final.name} | AI 生成（{model}{via}，{when}），描述和提示词见 {final.with_suffix('.json').name} "
            f"| {terms} |")


def add_credits(final: Path) -> str:
    """给定稿的记录写上 credits 那一行，返回它。"""
    record = records.read_record(final)
    line = credits_line(final, record)
    record["credits"] = line
    records.write_record(final, record)
    return line


def finalize(wav: Path, name: str, *, force: bool) -> tuple[Path, Path | None, str]:
    """定稿成 <name>.wav 和 <name>.json（原始声音和预览图不跟着拷），候选不删。
    返回（定稿路径，旧定稿的备份或 None，CREDITS 那一行）。"""
    dest, backup = records.finalize(wav, name, force=force)
    return dest, backup, add_credits(dest)


def compare_image(wavs: list[Path]) -> Image.Image:
    """几条候选的预览图拼成一张对照图（重新按 wav 画，不依赖旁边的 .preview.png）。"""
    images, names = [], []
    for given in wavs:
        p, record = _checked(given)
        y = audio.read_wav(p)
        qc = record.get("qc") if isinstance(record.get("qc"), dict) else \
            audio.measure(y, target_of(record), params_of(record), limits_of(record))
        images.append(audio.preview(y, qc, p.name))
        fails = (qc or {}).get("fails") or []
        names.append(f"{p.name}   {'合格' if not fails else '不合格 ' + str(len(fails)) + ' 项'}")
    return audio.compare(images, names)
