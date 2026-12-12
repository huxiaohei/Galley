"""各个命令共用的部分：统一的错误出口、提交和等待、汇报结果、预设和记账标签。

测试替换 ComfyClient 时改的是本模块的属性，所以命令里一律写 common.ComfyClient。
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from galley.cli import preset
from galley.comfyapi import client as comfy_client
from galley.comfyapi.workflow import apply_sets, find_uploads
from galley.core import records
from galley.core.config import load_settings
from galley.core.errors import BudgetExceeded, GalleyError, InputError
from galley.core.estimate import estimate_cost, unpriced
from galley.core.ledger import Ledger
from galley.core.paths import REPO_ROOT
from galley.image import sprite_sheet as sprite
from galley.sound import candidates

if TYPE_CHECKING:
    pass


ComfyClient = comfy_client.ComfyClient  # 命令里写 common.ComfyClient，测试替换这个属性

# 由 API 格式生成的编辑器（图）格式，ComfyUI 侧边栏的 Galley/ 链到这里
EDITOR_OUT = REPO_ROOT / "build" / "editor-workflows"
EDITOR_DIR = "editor"  # 用 --src 指定别处的工作流时，编辑器格式写到 <src>/editor/
NODES_LINK = "galley_nodes"  # 不能叫 galley：ComfyUI 按目录名导入，会遮蔽核心包
WORKFLOWS_LINK = "Galley"  # 编辑器侧边栏"工作流"里看到的文件夹名
# 改名前的链接名：指向本仓库时安装命令会把它们去掉（节点包、侧边栏的工作流文件夹）
OLD_NODES_LINKS = ("game_art_nodes",)
OLD_WORKFLOWS_LINKS = ("game_art", "GameArt")
GALLEY_NODE_MARKER = "GalleyCloudGenerate"

# ---------------------------------------------------------------- 公共
def err(msg: str) -> None:
    typer.echo(msg, err=True)


def emit_json(obj: Any) -> None:
    typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def guarded(as_json: bool, fn: Callable[[], None]) -> None:
    """统一错误出口：GalleyError 按 exit_code 退出，--json 时 stdout 为错误对象。"""
    try:
        try:
            fn()
        except OSError as e:
            path = getattr(e, "filename", None)
            where = f"（路径：{path}）" if path else ""
            raise InputError("io_error", f"文件系统操作失败：{e.strerror or e}{where}",
                             {"path": str(path) if path else None, "cause": type(e).__name__}) from e
    except GalleyError as e:
        err(f"错误 [{e.code}] {e.message}")
        resume = e.details.get("resume") if isinstance(e.details, dict) else None
        if resume:
            err(f"可继续等待：{resume}")
        if as_json:
            emit_json({"ok": False, "error": {"code": e.code, "message": e.message, "details": e.details}})
        raise typer.Exit(e.exit_code) from e
    except KeyboardInterrupt as e:
        err("已中断（ComfyUI 中已提交的任务不会被取消）")
        if as_json:
            emit_json({"ok": False, "error": {"code": "interrupted", "message": "已中断", "details": {}}})
        raise typer.Exit(130) from e


def default_out(tag: str) -> Path:
    return Path("outputs") / datetime.now().strftime("%Y-%m-%d") / tag


def collect(written: list[Path]) -> tuple[list[str], list[dict[str, Any]]]:
    files = [str(p) for p in written if p.suffix.lower() != ".json"]
    meta: list[dict[str, Any]] = []
    for p in written:
        if p.suffix.lower() == ".json":
            try:
                meta.append(json.loads(p.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                meta.append({"file": p.name, "error": "sidecar 不是合法 JSON"})
    return files, meta


def report_outputs(prompt_id: str, written: list[Path], as_json: bool) -> None:
    files, meta = collect(written)
    if as_json:
        emit_json({"ok": True, "prompt_id": prompt_id, "files": files, "meta": meta})
    else:
        for f in files:
            typer.echo(f)


# ---------------------------------------------------------------- run
def fill_tags(wf: dict[str, Any], tag: str) -> None:
    for node in wf.values():
        inputs = node.get("inputs", {})
        if "tag" in inputs and inputs["tag"] == "":
            inputs["tag"] = tag


def check_cost(wf: dict[str, Any], max_cost: float | None) -> float:
    """按配置估算这次的费用并告诉使用者；超过 --max-cost 就不提交（退出码 9）。
    出图、出音效的模型没配单价时估算没有意义：照实说"估不出来"，带了 --max-cost 就不提交（退出码 3）。"""
    settings = load_settings()
    est = estimate_cost(wf, settings)
    missing = unpriced(wf, settings)
    if missing["generate"]:
        names = "、".join(missing["generate"])
        if max_cost is not None:
            raise InputError("no_pricing", (
                f"{names} 没有配单价，估不出这次要花多少钱，带着 --max-cost 不能提交："
                "在 config.yaml 的 pricing 里补上它的单价"), {"unpriced": missing["generate"]})
        err(f"估算费用：估不出来。{names} 没有配单价（config.yaml 的 pricing），这次不是不花钱；"
             f"其余部分约 {est:.4f} 美元")
        return est
    if max_cost is not None and est > max_cost:
        raise BudgetExceeded("over_max_cost", f"估算这次要花 {est:.4f} 美元，超过了 --max-cost {max_cost:g}，没有提交",
                             {"estimate": est, "max_cost": max_cost})
    note = f"（不含 {'、'.join(missing['chat'])} 的文字、看图费用：没有配单价）" if missing["chat"] else ""
    err(f"估算费用 {est:.4f} 美元{note}")
    return est


def submit(client: comfy_client.ComfyClient, wf: dict[str, Any], timeout: float) -> tuple[str, dict[str, Any]]:
    for node_id, name, path in find_uploads(wf):
        err(f"上传 {path} …")
        wf[node_id]["inputs"][name] = client.upload(path)
    prompt_id = client.submit(wf)
    err(f"已提交 {prompt_id}，等待中（超时 {timeout:g}s）…")
    try:
        return prompt_id, client.wait(prompt_id, timeout)
    except KeyboardInterrupt:
        err(f"中断；任务仍在 ComfyUI 中运行，可用 galley comfy wait {prompt_id} 继续")
        raise


def image_row(png: Path, threshold: float | None = None) -> dict[str, Any]:
    """一张图的结果：路径、质检分数、是否及格、问题列表（带序号、必须改/建议改、细节/构图）。"""
    try:
        record = records.read_record(png)
    except InputError:
        record = {}
    qc = records.qc_of(record)
    row = {"path": str(png), "record": str(records.record_path(png)),
           "score": qc.get("score") if qc else None, "passed": qc.get("passed") if qc else None,
           "threshold": threshold, "issues": records.issues_of(record), "image_cost": record.get("cost")}
    sheet = sheet_row(png, record)
    if sheet is not None:
        row["sheet"] = sheet
    return row


def sound_row(wav: Path) -> dict[str, Any]:
    """一条音效的结果：路径、预览图、质检（合格与否、不合格的几条、各项数字）、估算费用。"""
    try:
        record = records.read_record(wav)
    except InputError:
        record = {}
    raw = record.get("qc")
    qc: dict[str, Any] = raw if isinstance(raw, dict) else {}
    return {"kind": "sound", "path": str(wav), "record": str(records.record_path(wav)),
            "preview": str(candidates.preview_of(wav)), "source": str(candidates.source_of(wav)), "ok": qc.get("ok"),
            "fails": qc.get("fails") or [], "metrics": qc.get("metrics") or {}, "prompt": record.get("prompt"),
            "cost": record.get("cost")}


def print_sound(r: dict[str, Any]) -> None:
    m = r["metrics"]
    verdict = "未质检" if r["ok"] is None else ("合格" if r["ok"] else "不合格")
    typer.echo(f"{r['path']}（{verdict}）")
    if m:
        typer.echo(f"  时长 {m.get('duration_s')} 秒（清单 {m.get('target_s')}），"
                   f"开头空当 {m.get('lead_silence_ms')} 毫秒，峰值 {m.get('peak_db')} dB，"
                   f"响度 {m.get('loudness')}，削波 {m.get('clipped_samples')}，"
                   f"前 0.1 秒能量 {m.get('early_energy_pct')}%")
    for i, f in enumerate(r["fails"], 1):
        typer.echo(f"  {i}. {f}")
    typer.echo(f"  波形频谱图：{r['preview']}")


def report_sounds(rows: list[dict[str, Any]], cost: float, as_json: bool, extra: dict[str, Any] | None = None) -> None:
    if as_json:
        emit_json({"ok": True, "cost": cost, "sounds": rows, **(extra or {})})
        return
    for r in rows:
        print_sound(r)
    typer.echo(f"本次估算花费 {cost:.4f} 美元")


def sheet_row(png: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """序列图多报几样：对齐后的整图和预览动图在哪、每帧多大、帧检查的结果。"""
    sheet = record.get("sheet")
    if not isinstance(sheet, dict) or "checks" not in sheet:
        return None
    out = dict(sheet)
    for key in ("aligned", "preview"):
        if isinstance(sheet.get(key), str):
            out[key] = str(png.with_name(sheet[key]))
    return out


def print_sheet(sheet: dict[str, Any]) -> None:
    size = sheet.get("frame_size") or ["?", "?"]
    typer.echo(f"  序列帧：{sheet.get('cols')}×{sheet.get('rows')} 共 {sheet.get('frames')} 帧，"
               f"每帧 {size[0]}×{size[1]}，{sheet.get('anchor')} 对齐，{sheet.get('fps')} 帧/秒，"
               f"{'循环' if sheet.get('loop') else '只播一遍'}")
    typer.echo(f"  对齐后的整图：{sheet.get('aligned')}")
    typer.echo(f"  预览动图：{sheet.get('preview')}")
    for line in sprite.report(sheet.get("checks") or []).splitlines():
        typer.echo(f"  {line}")


def spent(tag: str) -> float:
    return round(Ledger.from_settings(load_settings()).spent(tag), 4)


def threshold(wf: dict[str, Any]) -> float | None:
    value = wf.get(preset.QC, {}).get("inputs", {}).get("threshold")
    return float(value) if isinstance(value, (int, float)) else None


def print_rows(rows: list[dict[str, Any]], cost: float) -> None:
    for r in rows:
        passed = "及格" if r["passed"] else "不及格"
        verdict = "未质检" if r["score"] is None else f"{r['score']:.1f} 分，{passed}"
        typer.echo(f"{r['path']}（{verdict}）")
        for i in r["issues"]:
            level = "必须改" if i["level"] == "must" else "建议改"
            kind = "构图" if i["kind"] == "layout" else "细节"
            typer.echo(f"  {i['n']}. [{level}·{kind}] {i['text']}")
        if r.get("sheet"):
            print_sheet(r["sheet"])
    typer.echo(f"本次估算花费 {cost:.4f} 美元")


def report_images(prompt_id: str, tag: str, pngs: list[Path], wf: dict[str, Any], as_json: bool,
                   extra: dict[str, Any] | None = None) -> None:
    cost = spent(tag)
    if pngs and all(candidates.is_sound(p) for p in pngs):
        report_sounds([sound_row(p) for p in pngs], cost, as_json,
                       {"prompt_id": prompt_id, "tag": tag, **(extra or {})})
        return
    rows = [image_row(p, threshold(wf)) for p in pngs]
    if as_json:
        emit_json({"ok": True, "prompt_id": prompt_id, "tag": tag, "cost": cost, "images": rows, **(extra or {})})
    else:
        print_rows(rows, cost)


def mark_preset(pngs: list[Path], preset_path: Path) -> None:
    """在新图的记录里记下用的是哪个预设，之后 fix / regen / qc 不用再写 --preset。"""
    for png in pngs:
        try:
            record = records.read_record(png)
        except InputError:
            continue
        record["preset"] = str(preset_path)
        records.write_record(png, record)


def resolve_preset(given: Path | None, record: dict[str, Any], png: Path) -> Path:
    if given is not None:
        return given.expanduser().resolve()
    if isinstance(record.get("preset"), str) and record["preset"]:
        return Path(record["preset"])
    raise InputError("no_preset", (
        f"不知道 {png.name} 是用哪个预设出的（记录里没有 preset，可能是在编辑器里出的）："
        "请加 --preset <预设.json>"))


def run_preset(client: comfy_client.ComfyClient, wf: dict[str, Any], preset_path: Path, *, tag: str, timeout: float,
                max_cost: float | None, dry_run: bool, as_json: bool, extra: dict[str, Any] | None = None) -> None:
    """预设类命令的公共部分：补 tag → 估算费用 → 提交 → 等待 → 记下预设 → 报告新图。"""
    fill_tags(wf, tag)
    check_cost(wf, max_cost)
    if dry_run:
        emit_json(wf)
        return
    prompt_id, entry = submit(client, wf, timeout)
    pngs = preset.saved_files(entry)
    if not pngs:
        raise InputError("nothing_saved", (
            "这次运行没有保存任何结果：确认预设里有「保存资产」或「保存音效」节点、ComfyUI 里的节点是最新的"))
    mark_preset(pngs, preset_path)
    report_images(prompt_id, tag, pngs, wf, as_json, extra)


def with_item(wf: dict[str, Any], item: str | None, sets: list[str]) -> dict[str, Any]:
    """先套 --set（可能设了 briefs_path），再按 --item 选一项，最后再套一遍 --set，让手写的值优先。"""
    wf = apply_sets(wf, sets)
    if not item:
        return wf
    preset.apply_item(wf, item)
    return apply_sets(wf, sets)


def new_tag(kind: str) -> str:
    return f"{kind}/{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------- fix / regen / qc / final（逐张出图和修图）
PRESET_OPT = typer.Option(None, "--preset", help=(
    "预设工作流；不写时用这张图记录里的 preset（galley run --preset 出的图都有）"))
ISSUE_OPT = typer.Option([], "--issue", help=(
    "选这张图质检结果里的第几条问题（就是 .json 里 qc.details 的顺序，从 1 数），可重复"))
NOTE_OPT = typer.Option([], "--note", help="我的补充：质检没看出来、但想改的地方，可重复")
TIMEOUT_OPT = typer.Option(600, "--timeout", help="最长等待秒数（超时不取消任务）")
MAX_COST_OPT = typer.Option(None, "--max-cost", help="估算费用超过这么多美元就不提交（退出码 9）")
DRY_RUN_OPT = typer.Option(False, "--dry-run", help="只打印要提交的工作流，不提交、不花钱")


def load_for(image: Path, preset_opt: Path | None) -> tuple[Path, dict[str, Any], Path, comfy_client.ComfyClient,
                                                             dict[str, Any]]:
    png = records.checked_asset(image, records.SUFFIXES)
    record = records.read_record(png)
    preset_path = resolve_preset(preset_opt, record, png)
    client = ComfyClient(load_settings().comfy_url)
    wf = preset.load_preset(preset_path, client.object_info())
    return png, record, preset_path, client, wf


