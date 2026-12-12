"""galley comfy：把节点和工作流装进 ComfyUI、生成编辑器格式、续等任务。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from galley.cli import common
from galley.cli._apps import comfy_app
from galley.comfyapi.editor import to_editor_graph
from galley.comfyapi.workflow import apply_sets, load_workflow
from galley.core.config import load_settings
from galley.core.errors import InputError
from galley.core.paths import REPO_ROOT


# ---------------------------------------------------------------- comfy install
def _link_state(link: Path, target: Path, legacy: tuple[Path, ...] = ()) -> str:
    """missing | ok | legacy（指向本仓库的旧目标，可安全改指）；指向别处或不是链接则抛 InputError。"""
    if not link.is_symlink():
        if link.exists():
            raise InputError("link_conflict", f"{link} 已存在且不是符号链接，不会覆盖；请手动处理后重试",
                             {"path": str(link)})
        return "missing"
    if link.resolve() == target.resolve():
        return "ok"
    if link.resolve(strict=False) in {p.resolve(strict=False) for p in legacy}:
        return "legacy"
    raise InputError("link_conflict", f"{link} 已是指向 {link.resolve()} 的符号链接，不会覆盖；请手动处理后重试",
                     {"path": str(link), "points_to": str(link.resolve())})


@comfy_app.command("install")
def comfy_install(
    comfy_root: Path | None = typer.Option(None, "--comfy-root", help="ComfyUI 根目录，默认取配置中的 comfy_root"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """把 Galley 节点包与工作流目录以符号链接装入 ComfyUI（幂等）。"""
    def body() -> None:
        root = (comfy_root.expanduser() if comfy_root else load_settings().comfy_root)
        if not root.is_dir():
            raise InputError("comfy_root_not_found", f"ComfyUI 根目录不存在：{root}（可用 --comfy-root 指定）")
        editor_dir = common.EDITOR_OUT
        editor_dir.mkdir(parents=True, exist_ok=True)
        # 编辑器只能打开图格式，所以链接到 build/editor-workflows/；早期版本链接的是 workflows/（API 格式）
        # 或 workflows/editor/，自动改指
        plan: list[tuple[Path, Path, tuple[Path, ...]]] = [
            (root / "custom_nodes" / common.NODES_LINK, REPO_ROOT / "comfyui", ()),
            (root / "user" / "default" / "workflows" / common.WORKFLOWS_LINK, editor_dir,
             (REPO_ROOT / "workflows", REPO_ROOT / "workflows" / common.EDITOR_DIR)),
        ]
        states = [_link_state(link, target, legacy) for link, target, legacy in plan]  # 先全部检查，再动手
        # 改名前的链接（节点包叫 game_art_nodes，侧边栏的文件夹叫 game_art / GameArt）：是指向本仓库的链接时去掉
        # （工作现场都在本仓库里，不会丢）；指向别处或者是真的文件夹就不碰。旧节点包指向的 comfy_nodes/ 已经不在了，
        # 所以按链接里写的路径判断，不要求目标还存在
        ours = {editor_dir.resolve(), (REPO_ROOT / "workflows").resolve(), (REPO_ROOT / "comfy_nodes").resolve(),
                (REPO_ROOT / "comfyui").resolve(), (REPO_ROOT / "workflows" / common.EDITOR_DIR).resolve()}
        olds = [root / "custom_nodes" / n for n in common.OLD_NODES_LINKS]
        olds += [root / "user" / "default" / "workflows" / n for n in common.OLD_WORKFLOWS_LINKS]
        drop = [o for o in olds if o.is_symlink() and o.resolve(strict=False) in ours]
        labels = {"ok": "exists", "missing": "created", "legacy": "updated"}
        results: list[dict[str, str]] = []
        for (link, target, _), st in zip(plan, states, strict=True):
            if st == "legacy":
                link.unlink()
            if st != "ok":
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(target, target_is_directory=True)
            results.append({"link": str(link), "target": str(target), "status": labels[st]})
        for old in drop:
            pointed = str(old.readlink())
            old.unlink()
            results.append({"link": str(old), "target": pointed, "status": "removed"})
        if as_json:
            common.emit_json({"ok": True, "links": results})
        else:
            for r in results:
                if r["status"] == "removed":
                    typer.echo(f"已去掉旧名字的链接：{r['link']}")
                    continue
                word = {"exists": "已存在", "created": "已创建", "updated": "已改指"}[r["status"]]
                typer.echo(f"{word}：{r['link']} -> {r['target']}")
        common.err("请重启 ComfyUI 使节点生效。")

    common.guarded(as_json, body)


# ---------------------------------------------------------------- comfy export-editor
@comfy_app.command("export-editor")
def comfy_export_editor(
    src: Path | None = typer.Option(None, "--src", help="API 格式工作流目录，默认仓库 workflows/"),
    only: str | None = typer.Option(None, "--only", help="只转这一个工作流（文件名不带 .json，如 sound_effect）"),
    sets: list[str] = typer.Option([], "--set", help=(
        "转之前先改几个输入：<节点>.<输入>=<值>，可重复。和 --only 一起用，给项目生成自己的预设")),
    out: Path | None = typer.Option(None, "--out", help=(
        "和 --only 一起用：写到这个文件，而不是 build/editor-workflows/（用 --src 时是 <src>/editor/）")),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """把 API 格式工作流转换成编辑器能打开的图格式（需要 ComfyUI 在运行）。

    默认把仓库 workflows/ 下各领域的工作流写到 build/editor-workflows/ 的同名子目录；
    用 --src 指定别处时写到 <src>/editor/。
    加 --only、--set、--out 可以直接生成一份项目的预设，例如把风格卡、清单和保存位置换成项目自己的。"""
    if (sets or out is not None) and only is None:
        raise typer.BadParameter("--set 和 --out 要和 --only 一起用：一次只给一个工作流改输入、指定位置")

    def body() -> None:
        src_dir = src.expanduser() if src else REPO_ROOT / "workflows"
        out_dir = src_dir / common.EDITOR_DIR if src else common.EDITOR_OUT
        files = sorted(f for f in src_dir.rglob("*.json") if not f.is_relative_to(out_dir))
        if only is not None:
            names = [f.stem for f in files]
            files = [f for f in files if f.stem == only]
            if not files:
                raise InputError("workflow_not_found",
                                 f"{src_dir} 下没有 {only}.json，可用：{', '.join(names) or '（无）'}",
                                 {"available": names})
        if not files:
            raise InputError("workflow_not_found", f"{src_dir} 下没有 .json 工作流")
        info = common.ComfyClient(load_settings().comfy_url).object_info()
        written: list[str] = []
        for f in files:
            load_workflow(f)  # 校验是 API 格式
            raw: dict[str, Any] = json.loads(f.read_text(encoding="utf-8"))  # 保留 @repo/ 前缀，节点会自行解析
            raw = apply_sets(raw, sets)
            graph = to_editor_graph(raw, info, f.stem)
            dest = out.expanduser() if out is not None else out_dir / f.relative_to(src_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            written.append(str(dest))
        if as_json:
            common.emit_json({"ok": True, "written": written})
        else:
            for w in written:
                typer.echo(f"已生成：{w}")
        common.err("在编辑器里刷新工作流列表即可打开；改了 API 格式工作流后请重新运行本命令。")

    common.guarded(as_json, body)


# ---------------------------------------------------------------- comfy wait
@comfy_app.command("wait")
def comfy_wait(
    prompt_id: str = typer.Argument(..., help="已提交任务的 prompt_id"),
    timeout: float = typer.Option(600, "--timeout", help="最长等待秒数"),
    out: Path | None = typer.Option(None, "--out", help="输出目录，默认 ./outputs/<日期>/<prompt_id>"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """等待 ComfyUI 中已有的任务并下载其输出。"""
    def body() -> None:
        client = common.ComfyClient(load_settings().comfy_url)
        common.err(f"等待任务 {prompt_id} …")
        entry = client.wait(prompt_id, timeout)
        written = client.download_outputs(entry, out or common.default_out(prompt_id))
        common.report_outputs(prompt_id, written, as_json)

    common.guarded(as_json, body)


