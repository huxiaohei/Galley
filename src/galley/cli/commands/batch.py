"""galley batch：清单 → 候选 → 质检 → 挑选 → 定稿。清单写 kind: anim 时是动画的批量（batch/anim_graph.py）。"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import typer

from galley.cli import common
from galley.cli._apps import batch_app
from galley.core.errors import InputError

if TYPE_CHECKING:
    from galley.batch.image_graph import BatchStatus


# ---------------------------------------------------------------- batch
def _batch_graph(*, manifest: Path | None = None, batch_dir: Path | None = None) -> ModuleType:
    """出图的批量还是动画的批量：清单或批次目录里写了 kind: anim 的是动画。"""
    from galley.batch import (
        anim_graph,  # 延迟导入：langgraph 只在批量命令里用到
        image_graph,
    )
    if (manifest is not None and anim_graph.is_anim_manifest(manifest)) or (
            batch_dir is not None and anim_graph.is_anim_batch(batch_dir)):
        return anim_graph
    return image_graph


_STAGE_TEXT = {"awaiting_selection": "等待挑选", "awaiting_budget": "预算超限，已暂停",
               "interrupted": "中断（可继续）", "finished": "已完成"}


def _batch_call(as_json: bool, batch_dir: Path | None, fn: Callable[[], BatchStatus]) -> None:
    """运行批量操作并输出状态；预算暂停时退出码 9。"""
    def body() -> None:
        try:
            st = fn()
        except KeyboardInterrupt:
            if batch_dir is not None:
                common.err(f"可用 galley batch resume {batch_dir} 从断点继续")
            raise
        if as_json:
            common.emit_json({"ok": True, **st.model_dump()})
        else:
            typer.echo(f"批次 {st.batch_id}：{_STAGE_TEXT[st.stage]}（stage={st.stage}）")
            typer.echo(f"目录：{st.batch_dir}")
            budget = f" / 预算 {st.budget:.4f}" if st.budget is not None else ""
            typer.echo(f"累计费用：{st.cost:.4f}{budget}")
            for it in st.items:
                err = f"  错误：{it.error}" if it.error else ""
                typer.echo(f"  {it.id}  {it.status}  尝试 {it.attempts} 次  候选 {it.candidates}{err}")
            if st.numbers:
                typer.echo(f"拼图：{st.sheet_path}")
                for n in st.numbers:
                    score = f"{n.score:.1f}" if n.score is not None else "-"
                    typer.echo(f"  #{n.number}  {n.item_id}  质检 {score}  {n.path}")
            if st.manifest_path:
                typer.echo(f"最终清单：{st.manifest_path}")
            if st.next_command:
                typer.echo(f"下一步：{st.next_command}")
        if st.stage == "awaiting_budget":
            raise typer.Exit(9)

    common.guarded(as_json, body)


@batch_app.command("start")
def batch_start(
    manifest: Path = typer.Argument(..., help="批次清单 YAML"),
    out: Path = typer.Option(Path("outputs") / "batches", "--out", help="批次根目录，批次目录为 <out>/<batch_id>"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """开始一个批次：逐项生成候选并自动质检/重跑，然后暂停等待挑选。"""
    _batch_call(as_json, None, lambda: _batch_graph(manifest=manifest).start_batch(manifest, out))


@batch_app.command("status")
def batch_status(batch_dir: Path = typer.Argument(..., help="批次目录"),
                 as_json: bool = typer.Option(False, "--json")) -> None:
    """查看批次阶段、各项状态、候选编号与费用。"""
    _batch_call(as_json, batch_dir, lambda: _batch_graph(batch_dir=batch_dir).get_status(batch_dir))


def _parse_item_picks(specs: list[str]) -> dict[str, list[int]]:
    pick: dict[str, list[int]] = {}
    for spec in specs:
        item_id, sep, nums = spec.partition("=")
        try:
            values = [int(x) for x in nums.split(",") if x.strip()]
        except ValueError:
            values = None
        if not sep or not item_id or not values:
            raise InputError("bad_item_pick", f"--item 格式应为 <项>=<编号,...>（如 coin=1,2）：{spec!r}")
        pick.setdefault(item_id, []).extend(values)
    return pick


@batch_app.command("select")
def batch_select(
    batch_dir: Path = typer.Argument(..., help="批次目录"),
    numbers: list[int] | None = typer.Argument(None, help="拼图上的全局编号，可多个"),
    items: list[str] = typer.Option([], "--item", help="按项挑选：<项>=<编号,...>，可重复"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """按编号挑选候选并定稿；编号无效或有项未选时拒绝且不改变状态。"""
    def run() -> BatchStatus:
        value: dict[str, Any] = {"pick_numbers": list(numbers or [])}
        pick = _parse_item_picks(items)
        if pick:
            value["pick"] = pick
        result: BatchStatus = _batch_graph(batch_dir=batch_dir).resume_batch(batch_dir, value)
        return result

    _batch_call(as_json, batch_dir, run)


@batch_app.command("rerun")
def batch_rerun(
    batch_dir: Path = typer.Argument(..., help="批次目录"),
    item_ids: list[str] = typer.Argument(..., help="要重跑的项 id"),
    brief: str | None = typer.Option(None, "--brief", help="新的描述（应用到所有指定项）"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """把指定项重置为待生成（尝试次数清零）后继续运行；旧图移到 archive/。"""
    _batch_call(as_json, batch_dir, lambda: _batch_graph(batch_dir=batch_dir).rerun_batch(batch_dir, item_ids, brief))


@batch_app.command("resume")
def batch_resume(
    batch_dir: Path = typer.Argument(..., help="批次目录"),
    budget: float | None = typer.Option(None, "--budget", help="预算暂停时设置新的预算上限"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """从断点继续（进程被杀后），或在预算暂停时用 --budget 提高预算后继续。"""
    value = {"budget": budget} if budget is not None else None
    _batch_call(as_json, batch_dir, lambda: _batch_graph(batch_dir=batch_dir).resume_batch(batch_dir, value))


