"""galley fix / regen / qc / final / slice / fit：逐张修图、补质检、定稿、重新切帧、调主体大小。

音效的 fix / qc / final 也从这里进，看到 .wav 就交给 sound 的本机处理。"""
from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from PIL import Image

from galley.cli import common, preset
from galley.cli._apps import app
from galley.core import records
from galley.core.errors import InputError
from galley.image import sprite_sheet as sprite
from galley.image import subject
from galley.prompting._common import feedback_lines
from galley.sound import candidates


@app.command("fix")
def fix(
    image: Path = typer.Argument(..., help="要修的候选图（.png，旁边要有同名 .json）"),
    issues: list[int] = common.ISSUE_OPT,
    notes: list[str] = common.NOTE_OPT,
    preset_path: Path | None = common.PRESET_OPT,
    refs: bool | None = typer.Option(None, "--refs/--no-refs", help=(
        "带不带预设里的风格参考图作画风对照，默认按预设（一般是带）")),
    edit_profile: str | None = typer.Option(None, "--edit-profile", help="改图用的模型组，默认按预设"),
    edit_model: str | None = typer.Option(None, "--edit-model", help="直接指定改图模型（服务商:模型名），默认按预设"),
    quality: str | None = typer.Option(None, "--quality", help="画质档 high / medium / low / 跟随配置，默认按预设"),
    fidelity: str | None = typer.Option(None, "--fidelity", help="保真度 high / low / 跟随配置，默认按预设"),
    timeout: float = common.TIMEOUT_OPT,
    max_cost: float | None = common.MAX_COST_OPT,
    dry_run: bool = common.DRY_RUN_OPT,
    start: float | None = typer.Option(None, "--start", help="只对音效：去掉开头静音以后再截掉开头多少毫秒"),
    length: float | None = typer.Option(None, "--length", help="只对音效：截到多少秒（在附近找安静的地方截）"),
    gain: float | None = typer.Option(None, "--gain", help="只对音效：音量加减多少 dB（6 dB 约响一倍）"),
    pitch: float | None = typer.Option(None, "--pitch", help="只对音效：变调多少半音（长度会跟着变）"),
    fade_in: float | None = typer.Option(None, "--fade-in", help="只对音效：淡入多少毫秒"),
    fade_out: float | None = typer.Option(None, "--fade-out", help="只对音效：淡出多少毫秒"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """在原图上修（对应编辑器的「修这张」）：只修选中的细节类问题（最多 3 条）和补充，其余基本保留。
    结果存为下一个编号的新候选，原图不动；修完自动质检一次。
    音效（.wav）在本机修，不花钱、不用开 ComfyUI：用 --start / --length / --gain / --pitch / --fade-in / --fade-out，
    从这条的原始声音按原来的处理参数加上这些改动重新算，存成下一个编号。"""
    def body() -> None:
        ops = {k: v for k, v in (("trim_start_ms", start), ("length", length), ("gain_db", gain), ("pitch", pitch),
                                 ("fade_in_ms", fade_in), ("fade_out_ms", fade_out)) if v is not None}
        if candidates.is_sound(image):
            image_only = [flag for flag, v in (("--issue", issues), ("--note", notes), ("--refs", refs),
                                                ("--edit-profile", edit_profile), ("--edit-model", edit_model),
                                                ("--quality", quality), ("--fidelity", fidelity)) if v]
            if image_only:
                raise InputError("bad_option", f"{'、'.join(image_only)} 只对图片有用；音效用 --start / --length / "
                                               "--gain / --pitch / --fade-in / --fade-out")
            if dry_run:
                common.err("音效在本机修，不花钱")
                return
            new = candidates.fix_file(image, ops)
            origin = {"from": str(Path(image).expanduser().resolve())}
            common.report_sounds([common.sound_row(new)], 0.0, as_json, origin)
            return
        if ops:
            raise InputError("bad_option",
                             "--start / --length / --gain / --pitch / --fade-in / --fade-out 只对音效（.wav）有用")
        png, record, preset_path_, client, wf = common.load_for(image, preset_path)
        wf = preset.prepare_fix(wf, png, record, issues, notes, with_refs=refs, edit_profile=edit_profile,
                                edit_model=edit_model, quality=quality, fidelity=fidelity)
        common.run_preset(client, wf, preset_path_, tag=common.new_tag("fix"), timeout=timeout, max_cost=max_cost,
                    dry_run=dry_run, as_json=as_json, extra={"from": str(png)})

    common.guarded(as_json, body)


@app.command("regen")
def regen(
    image: Path = typer.Argument(..., help="参照的候选图（.png，旁边要有同名 .json）"),
    issues: list[int] = common.ISSUE_OPT,
    notes: list[str] = common.NOTE_OPT,
    reset: bool = typer.Option(False, "--reset", help="清空之前累积的修订意见，只用这次选的"),
    preset_path: Path | None = common.PRESET_OPT,
    timeout: float = common.TIMEOUT_OPT,
    max_cost: float | None = common.MAX_COST_OPT,
    dry_run: bool = common.DRY_RUN_OPT,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """整张重出（对应编辑器的「采纳并重新生成」）：用这张图的描述，带上选中的问题（细节类、构图类都行）重新出图并质检。
    修订意见逐轮累积，新图 .json 的 feedback 里能看到累积了哪些。"""
    def body() -> None:
        png, record, preset_path_, client, wf = common.load_for(image, preset_path)
        wf = preset.prepare_regen(wf, png, record, issues, notes, reset=reset)
        feedback = feedback_lines(wf[preset.EXPAND]["inputs"]["feedback"])
        common.run_preset(client, wf, preset_path_, tag=common.new_tag("regen"), timeout=timeout, max_cost=max_cost,
                    dry_run=dry_run, as_json=as_json, extra={"from": str(png), "feedback": feedback})

    common.guarded(as_json, body)


@app.command("qc")
def qc(
    image: Path = typer.Argument(..., help="要质检的图（.png，旁边要有同名 .json；手动修过的也可以）"),
    preset_path: Path | None = common.PRESET_OPT,
    timeout: float = common.TIMEOUT_OPT,
    max_cost: float | None = common.MAX_COST_OPT,
    dry_run: bool = common.DRY_RUN_OPT,
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """按这张图 .json 里的描述和预设的风格卡重新质检，结果写回 .json 的 qc。不出图、不改图。
    音效（.wav）在本机量指标（时长、开头空当、峰值、削波、响度），重画波形频谱图，不花钱、不用开 ComfyUI。"""
    def body() -> None:
        if candidates.is_sound(image):
            wav = records.checked_asset(image, (".wav",))
            candidates.requalify(wav)
            common.report_sounds([common.sound_row(wav)], 0.0, as_json)
            return
        png, record, preset_path_, client, wf = common.load_for(image, preset_path)
        wf = preset.prepare_qc(wf, png)
        tag = common.new_tag("qc")
        common.fill_tags(wf, tag)
        common.check_cost(wf, max_cost)
        if dry_run:
            common.emit_json(wf)
            return
        prompt_id, entry = common.submit(client, wf, timeout)
        record = records.read_record(png)  # 等待期间可能被别处改过，写回前重新读
        record["qc"] = preset.qc_result(entry)
        record.setdefault("preset", str(preset_path_))
        records.write_record(png, record)
        common.report_images(prompt_id, tag, [png], wf, as_json)

    common.guarded(as_json, body)


@app.command("final")
def final(
    image: Path = typer.Argument(..., help="选定的候选图（.png，旁边要有同名 .json）"),
    name: str | None = typer.Option(None, "--name", help=(
        "定稿名，默认是候选图去掉编号的部分（archer_lv1_00002 → archer_lv1）")),
    force: bool = typer.Option(False, "--force", help="定稿已存在时替换它（旧定稿先备份到 _final_backup/）"),
    layout: str = typer.Option("grid", "--layout", help=(
        "只对序列图有用：对齐后的整图怎么排。grid = 原来的几列几行，row = 排成一行")),
    split: bool = typer.Option(False, "--split", help="只对序列图有用：另外在 <name>.frames/ 里一帧存一张 PNG"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """定稿（对应编辑器的「保存为定稿」）：把图和 .json 拷成同目录下的 <name>.png / <name>.json。候选图不删。不花钱。
    音效（.wav）定稿成 <name>.wav / <name>.json，并给出能贴进游戏 audio/CREDITS.md 的一行（也写进 .json 的 credits）。
    序列图另存对齐后的整图 <name>.frames.png 和帧信息 <name>.frames.json（帧数、每帧宽高、对齐点、帧率、是否循环）。"""
    def body() -> None:
        if candidates.is_sound(image):
            if split or layout != "grid":
                raise InputError("bad_option", "--layout 和 --split 只对序列图有用")
            wav = records.checked_asset(image, (".wav",))
            dest, backup, credits = candidates.finalize(wav, name or records.base_name(wav), force=force)
            if as_json:
                common.emit_json({"ok": True, "path": str(dest), "record": str(records.record_path(dest)),
                                  "from": str(wav), "backup": str(backup) if backup else None, "cost": 0.0,
                                  "credits": credits})
            else:
                typer.echo(str(dest))
                typer.echo(f"贴进 CREDITS.md 的一行：\n{credits}")
                if backup:
                    common.err(f"旧定稿已备份到 {backup}")
            return
        png = records.checked_asset(image)
        spec = sprite.spec_from_record(records.read_record(png))
        if spec is None and (split or layout != "grid"):
            raise InputError("not_a_sheet", f"--layout 和 --split 只对序列图有用，这张图的记录里没有 sheet：{png}")
        if layout not in ("grid", "row"):
            raise InputError("bad_option", f"--layout 只能是 grid 或 row：{layout!r}")
        dest, backup = records.finalize(png, name or records.base_name(png), force=force)
        exported = sprite.export_final(dest, spec, layout=layout, split=split) if spec is not None else {}
        if as_json:
            common.emit_json({"ok": True, "path": str(dest), "record": str(records.record_path(dest)), "from": str(png),
                        "backup": str(backup) if backup else None, "cost": 0.0, **exported})
        else:
            typer.echo(str(dest))
            for path in exported.values():
                typer.echo(str(path))
            if backup:
                common.err(f"旧定稿已备份到 {backup}")

    common.guarded(as_json, body)


# ---------------------------------------------------------------- slice
@app.command("slice")
def slice_(
    image: Path = typer.Argument(..., help="序列图（.png）。旁边有 .json 记录时沿用里面记的切法，结果也写回去"),
    cols: int | None = typer.Option(None, "--cols", help="横着排了几列；不写就用记录里的"),
    rows: int | None = typer.Option(None, "--rows", help="竖着排了几行；不写就用记录里的"),
    anchor: str | None = typer.Option(None, "--anchor", help="center 按主体中心对齐 / bottom 按脚底对齐"),
    fps: int | None = typer.Option(None, "--fps", help="预览和导出用的帧率"),
    loop: bool | None = typer.Option(None, "--loop/--once", help="是不是循环动作"),
    background: str | None = typer.Option(None, "--bg", help="预览动图的底色，如 #6a994e"),
    durations: str | None = typer.Option(None, "--durations",
                                         help="每帧的时长（毫秒），逗号隔开，个数等于格数；写空字符串改回按帧率"),
    peak: int | None = typer.Option(None, "--peak", help="最强的是第几帧（从 1 数），0 表示不标"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """重新切帧：把一张序列图按格子切开、对齐、检查，在旁边写对齐后的整图和预览动图。本机处理，不调模型、不花钱。"""
    def body() -> None:
        png = image.expanduser().resolve()
        if png.suffix.lower() != ".png" or not png.is_file() or sprite.is_sidecar(png):
            raise InputError("bad_asset", f"找不到这张序列图（要写原图 .png 的路径，不是 .aligned.png）：{png}")
        has_record = records.record_path(png).is_file()
        record = records.read_record(png) if has_record else {}
        kept = record.get("sheet")
        old: dict[str, Any] = kept if isinstance(kept, dict) else {}
        given: dict[str, Any] = {
            "cols": cols, "rows": rows, "anchor": anchor, "fps": fps, "loop": loop, "background": background,
            "durations": None if durations is None else sprite.parse_durations(durations), "peak": peak}
        values = {**{k: old[k] for k in given if k in old}, **{k: v for k, v in given.items() if v is not None}}
        if "cols" not in values or "rows" not in values:
            raise InputError("no_sheet_layout", (
                "不知道这张图排了几列几行：记录里没有，请用 --cols 和 --rows 写上"))
        sheet = sprite.process(png, sprite.make_spec(**values))
        if has_record:
            record["sheet"] = sheet
            records.write_record(png, record)
        row = common.sheet_row(png, {"sheet": sheet}) or {}
        if as_json:
            common.emit_json({"ok": True, "path": str(png), "sheet": row, "cost": 0.0})
        else:
            typer.echo(str(png))
            common.print_sheet(row)

    common.guarded(as_json, body)


# ---------------------------------------------------------------- fit
FIT_BACKUP = "_fit_backup"


def _fit_targets(paths: list[Path]) -> list[Path]:
    """文件照原样收下；文件夹取里面的 PNG（不往子文件夹里找）。"""
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            # 序列图切帧时生成的附带文件（.aligned.png / .frames.png）不是独立的资产，不碰
            out += sorted(f for f in p.iterdir()
                          if f.suffix.lower() == ".png" and f.is_file() and not sprite.is_sidecar(f))
        elif p.is_file():
            out.append(p)
        else:
            raise InputError("not_found", f"找不到：{p}")
    return out


def fit_file(path: Path, ratio: float, tolerance: float, backup: bool, dry_run: bool) -> dict[str, Any]:
    """量一张图的主体占比，超出允许范围就在原位置改掉它。返回这张图的处理结果。"""
    with Image.open(path) as opened:
        img = opened.copy()
    before = subject.subject_ratio(img)
    row: dict[str, Any] = {"file": str(path), "before": before, "after": before, "action": "skip"}
    if before is None:
        row["reason"] = "没有透明底，量不出主体"
        return row
    side = path.with_suffix(".json")
    if side.is_file() and sprite.spec_from_record(records.read_record(path)) is not None:
        row["reason"] = "这是序列图，各帧由切帧时对齐，不调整整张图的主体大小"
        return row
    goal = subject.subject_target(img, ratio) or ratio
    if abs(before - goal) <= tolerance:
        row["reason"] = "已经合适" if goal >= ratio - 0.005 else "主体较宽，左右已经快到画面边缘"
        return row
    fitted = subject.fit_subject(img, ratio)
    row.update(after=subject.subject_ratio(fitted), action="would_fit" if dry_run else "fit")
    if dry_run:
        return row
    record = path.with_suffix(".json")
    if backup:
        keep = path.parent / FIT_BACKUP
        keep.mkdir(exist_ok=True)
        for f in (path, record):
            if f.is_file() and not (keep / f.name).exists():  # 已经有备份（之前调过一次）：留着最早的那份
                shutil.copy2(f, keep / f.name)
    fitted.save(path, format="PNG")
    if record.is_file():
        try:
            meta = json.loads(record.read_text(encoding="utf-8"))
        except ValueError:
            meta = None
        if isinstance(meta, dict):
            meta["resize"] = {"from": round(before, 3), "to": round(row["after"] or 0, 3)}
            record.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return row


@app.command("fit")
def fit(
    paths: list[Path] = typer.Argument(..., help="PNG 文件或文件夹，可以写多个；文件夹只处理里面的 PNG"),
    ratio: float = typer.Option(subject.DEFAULT_SUBJECT_RATIO, "--ratio", min=0.3, max=0.95,
                                help="主体应该占画面高度的几成"),
    tolerance: float = typer.Option(subject.SUBJECT_TOLERANCE, "--tolerance", min=0.0, max=0.3,
                                    help="离目标差多少以内不动（缩放会损失一点清晰度，差得不多就不值得改）"),
    backup: bool = typer.Option(True, "--backup/--no-backup",
                                help=f"改之前把原图和记录复制到同目录的 {FIT_BACKUP}/"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只量、只列出会改哪些，不动文件"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """统一主体大小：把透明底图片的主体等比例缩放到占画面高度的 ratio 并居中。本机处理，不调模型、不花钱。"""
    def body() -> None:
        rows = [fit_file(p, ratio, tolerance, backup, dry_run) for p in _fit_targets(paths)]
        if as_json:
            common.emit_json({"ratio": ratio, "tolerance": tolerance, "dry_run": dry_run, "files": rows})
            return
        pct: Callable[[Any], str] = lambda v: "  —" if v is None else f"{v:4.0%}"  # noqa: E731
        for r in rows:
            done = {"fit": "已调整", "would_fit": "会调整", "skip": "不动"}[r["action"]]
            typer.echo(f"{pct(r['before'])} → {pct(r['after'])}  {done}  {r['file']}"
                       + (f"（{r['reason']}）" if r.get("reason") else ""))
        changed = sum(r["action"] != "skip" for r in rows)
        verb = "会调整" if dry_run else "调整了"
        common.err(f"共 {len(rows)} 张，{verb} {changed} 张，目标 {ratio:.0%} ± {tolerance:.0%}")

    common.guarded(as_json, body)


