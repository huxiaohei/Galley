"""galley run：提交一个工作流（或按项目预设出一张），等待并下载结果。"""
from __future__ import annotations

from pathlib import Path

import typer

from galley.cli import common, preset
from galley.cli._apps import app
from galley.comfyapi.workflow import load_workflow
from galley.core.config import load_settings


@app.command("run")
def run(
    workflow: Path | None = typer.Argument(None, help="API 格式工作流 JSON；用 --preset 时不写"),
    preset_path: Path | None = typer.Option(None, "--preset", help=(
        "项目的预设工作流（编辑器里保存的 .json）。出来的图和在编辑器里点运行一样，存到预设里的保存位置")),
    item: str | None = typer.Option(None, "--item", help="描述清单里的哪一项，和编辑器里点 item 选一项一样"),
    sets: list[str] = typer.Option([], "--set", help="<节点>.<输入>=<值>，可重复"),
    out: Path | None = typer.Option(None, "--out", help="输出目录，默认 ./outputs/<日期>/<tag>（--preset 时不用）"),
    timeout: float = typer.Option(600, "--timeout", help="最长等待秒数（超时不取消任务）"),
    tag: str | None = typer.Option(None, "--tag", help="自动填入工作流中空的 tag 输入，默认 run/<8位随机>"),
    max_cost: float | None = typer.Option(None, "--max-cost", help="估算费用超过这么多美元就不提交（退出码 9）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只打印补丁后的工作流，不提交、不花钱"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """运行单个工作流：上传 @upload{} → 补 tag → 提交 → 等待 → 下载。用 --preset 时直接存到预设的保存位置。"""
    if (workflow is None) == (preset_path is None):
        raise typer.BadParameter("要么写 API 格式工作流的路径，要么用 --preset 指定预设，二选一")

    def body() -> None:
        run_tag = tag or common.new_tag("run")
        if preset_path is not None:
            client = common.ComfyClient(load_settings().comfy_url)
            wf = common.with_item(preset.load_preset(preset_path, client.object_info()), item, sets)
            common.run_preset(client, wf, preset_path.expanduser().resolve(), tag=run_tag, timeout=timeout,
                        max_cost=max_cost, dry_run=dry_run, as_json=as_json)
            return
        assert workflow is not None
        wf = common.with_item(load_workflow(workflow), item, sets)
        common.fill_tags(wf, run_tag)
        common.check_cost(wf, max_cost)
        if dry_run:
            common.emit_json(wf)
            return
        client = common.ComfyClient(load_settings().comfy_url)
        prompt_id, entry = common.submit(client, wf, timeout)
        written = client.download_outputs(entry, out or common.default_out(run_tag))
        files, meta = common.collect(written)
        rows = [common.image_row(Path(f), common.threshold(wf)) for f in files if f.lower().endswith(".png")]
        cost = common.spent(run_tag)
        if as_json:
            common.emit_json({"ok": True, "prompt_id": prompt_id, "tag": run_tag, "cost": cost, "files": files,
                        "meta": meta, "images": rows})
        else:
            for f in files:
                typer.echo(f)

    common.guarded(as_json, body)


