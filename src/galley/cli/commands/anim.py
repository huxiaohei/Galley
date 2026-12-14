"""galley anim：从定稿图做一个动作的动画。run / recut / retake / accept / final。

这几条命令不经过 ComfyUI，直接调 anim/pipeline.py（和节点用的是同一套函数）。`run` 把这次的选项存进
动作目录的 cli.json，之后的命令读它、按同样的顺序再走一遍：每一步参数没变就沿用上次的结果，所以只改剪辑
参数时几秒就完，也不会重新生成视频。要花钱的只有动作扩写、生成视频和看图质检。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from galley.anim import job as J
from galley.anim import pipeline, runner
from galley.anim.briefs import load_anim_briefs
from galley.anim.runner import RunOptions
from galley.cli import common
from galley.cli._apps import app
from galley.core.config import load_settings
from galley.core.errors import InputError
from galley.providers.router import Router

anim_app = typer.Typer(help="动画：定稿图 → 图生视频 → 抠图、对位、后期、剪辑 → 游戏动画包", no_args_is_help=True)
app.add_typer(anim_app, name="anim")
DEFAULT_ROOT = Path("outputs") / "anim"


def _segments(opts: RunOptions) -> int:
    """这个动作分几段拍（清单没写 keyframes 时 0）。"""
    return load_anim_briefs(Path(opts.briefs)).get(opts.item).segments


def _video_node(opts: RunOptions, seconds: float) -> dict[str, Any]:
    return {"class_type": "GalleyVideoGenerate",
            "inputs": {"profile": runner.video_model(opts), "n": opts.n, "seconds": seconds}}


def _segment_plan(opts: RunOptions, which: list[int]) -> list[dict[str, Any]]:
    """分段拍时这次要拍的每一段：模型、秒数、几段、估价（按配置单价，没配单价时是 0）。"""
    from galley.core.estimate import estimate_cost

    action = load_anim_briefs(Path(opts.briefs)).get(opts.item)
    settings = load_settings()
    return [{"segment": k + 1, "brief": (action.keyframes or [])[k].brief, "model": runner.video_model(opts),
             "seconds": opts.segment_seconds, "n": opts.n,
             "estimate": estimate_cost({"v": _video_node(opts, opts.segment_seconds)}, settings)} for k in which]


def _estimate(opts: RunOptions, *, generate: bool, expand: bool, qc: bool, max_cost: float | None,
              segments: list[int] | None = None) -> float:
    """按配置单价估这次最多花多少：沿用出图那套估价（拼一个只有花钱节点的小工作流）。
    分段拍时每段一次动作扩写、一次（n 段）视频，segments 是这次要拍哪几段（从 0 数，None 是全部）。"""
    wf: dict[str, Any] = {}
    count = _segments(opts)
    which = list(range(count)) if segments is None else segments
    if expand:
        wf["expand"] = {"class_type": "GalleyMotionExpand", "inputs": {"profile": opts.text_profile}}
        for k in which:
            wf[f"expand_seg{k + 1}"] = {"class_type": "GalleyMotionExpand", "inputs": {"profile": opts.text_profile}}
    if generate and count:
        for k in which:
            wf[f"video_seg{k + 1}"] = _video_node(opts, opts.segment_seconds)
    elif generate:
        wf["video"] = _video_node(opts, opts.seconds)
    if qc:
        wf["review"] = {"class_type": "GalleyAnimReview", "inputs": {"profile": opts.vision_profile, "qc": True}}
    return common.check_cost(wf, max_cost) if wf else 0.0


def _edge_touch(text: str | None) -> float | None:
    """--allow-edge-touch 的值：1% 或 0.01 都行，0 表示一碰边就报错。"""
    if text is None:
        return None
    raw = text.strip()
    try:
        value = float(raw[:-1]) / 100 if raw.endswith("%") else float(raw)
    except ValueError:
        raise InputError("anim_bad_edge_touch", f"--allow-edge-touch 写成 1% 或 0.01 这样；收到 {text!r}") from None
    if not 0 <= value <= 0.2:
        raise InputError("anim_bad_edge_touch", "--allow-edge-touch 只能在 0 到 20% 之间")
    return value


def _padding(text: str | None) -> list[int] | None:
    """--padding 的值：L,T,R,B 四个非负整数（原画像素）；auto 回到按动作定的。"""
    if text is None:
        return None
    if text.strip().lower() == "auto":
        return []
    try:
        values = [int(v) for v in text.replace("，", ",").split(",")]
    except ValueError:
        values = []
    if len(values) != 4 or min(values) < 0:
        raise InputError("anim_bad_padding",
                         f"--padding 写成 L,T,R,B 四个不小于 0 的整数（原画像素），或 auto；收到 {text!r}")
    return values


MODEL_HELP = ("用哪个视频模型：模型组名、provider:model，或配置的 video_models 里声明过的模型名（如 kling-video-o1）；"
              "默认用清单里这个动作的 model，没写时用模型组 video")
EDGE_TOUCH_HELP = ("人物碰到视频边时，贴边部分不超过人物的这么多就照常做（冒出去的刀尖之类被切掉），"
                   "如 1%；0 表示一碰就报错")


def _report(job: J.AnimJob, *, tag: str | None, as_json: bool, extra: dict[str, Any] | None = None) -> None:
    record = job.read()
    chosen, _take = job.accepted_take()
    steps = {k: v.result for k, v in record.steps.items()}
    review = steps.get(pipeline.REVIEW, {})
    takes: list[dict[str, Any]] = [{"take": i + 1, "file": str(job.path(t.file)), "score": t.score,
              "status": (t.gates or {}).get("status"), "failed": (t.gates or {}).get("failed") or [],
              "issues": (t.qc or {}).get("issues") or [], "cost": t.cost, "model": t.model,
              "keyframe": t.bounced or bool(t.keyframe), "prompt_shortened": t.prompt_shortened,
              "parts": t.parts}
             for i, t in enumerate(record.takes)]
    parts = [{"segment": p.segment + 1, "file": str(job.path(p.file)), "model": p.model, "seconds": p.seconds,
              "cost": p.cost, "prompt_shortened": p.prompt_shortened} for p in record.parts]
    cut = steps.get(pipeline.CUT, {})
    grown = steps.get(pipeline.REGISTER, {}).get("grown_padding")
    out: dict[str, Any] = {
        "ok": True, "job": str(job.dir), "character": record.character,
        "action": record.action.id if record.action else None, "accepted": chosen + 1,
        "pinned": record.accepted is not None, "takes": takes, "parts": parts, "cut": cut,
        "sheet": review.get("sheet"), "preview": review.get("preview"),
        "grown_padding": grown, "cost": common.spent(tag) if tag else 0.0, "total_cost": record.cost,
        **(extra or {})}
    if as_json:
        common.emit_json(out)
        return
    typer.echo(f"动作目录：{job.dir}")
    for p in record.parts:
        short = "，提示词超长发的是压缩版" if p.prompt_shortened else ""
        typer.echo(f"  第 {p.segment + 1} 段的片子 {Path(p.file).name}（{p.model}，{p.seconds:g} 秒，"
                   f"约 {p.cost:.4f} 美元{short}）")
    for t in takes:
        mark = "*" if t["take"] == chosen + 1 else " "
        score = "未检" if t["score"] is None else f"{t['score']:.2f}"
        failed = "、".join(t["failed"]) or "无"
        notes = (("，用了关键帧" if t["keyframe"] else "")
                 + ("，提示词超长发的是压缩版" if t["prompt_shortened"] else ""))
        model = f"（{t['model']}{notes}）" if t["model"] else ""
        joined = f"，由 {'、'.join(Path(f).stem for f in t['parts'])} 接成" if t["parts"] else ""
        typer.echo(f"{mark} 第 {t['take']} 段{model}{joined}：{t['status']}，得分 {score}，没过：{failed}")
        for issue in t["issues"]:
            where = (f"（第 {'、'.join(map(str, issue['segments']))} 段的问题，可以 retake --segment 单独重拍）"
                     if issue.get("segments") else "")
            clause = issue.get("clause") or "无"
            typer.echo(f"    {issue.get('level')}：{issue.get('text')}（修正语句 {clause}）{where}")
    typer.echo(f"剪辑：{cut.get('frames')} 帧" + (f"，{cut.get('duration_ms')} 毫秒" if cut.get("duration_ms") else "")
               + (f"，用的帧 {cut['source_indices']}" if cut.get("source_indices") else "")
               + ("（手动指定）" if cut.get("manual") else ""))
    if cut.get("skipped"):
        typer.echo(f"跳过的帧（拖影和手动排除的）：{cut['skipped']}"
                   "（不对时用 recut --frames 手动指定，或 --keep-smears）")
    if cut.get("filled"):
        typer.echo(f"相邻两帧跳得太大，补了：{cut['filled']}")
    if grown:
        typer.echo(f"人物伸出了对位画布，四周的留边自动扩到 {grown}（左、上、右、下，原画像素；只多留透明边，不缩人）")
    typer.echo(f"接触表：{out['sheet']}\n预览：{out['preview']}")
    for key, value in (extra or {}).items():
        typer.echo(f"{key}：{value}")
    typer.echo(f"这次花费约 {out['cost']:.4f} 美元，这个动作累计约 {record.cost:.4f} 美元")


@anim_app.command("run")
def run(
    briefs: Path = typer.Argument(..., help="动作清单（YAML，格式见 examples/anim/briefs.yaml）"),
    item: str = typer.Option(..., "--item", help="做清单里的哪个动作（id）"),
    clip: list[Path] = typer.Option([], "--clip", help="用现成的视频，不生成（可重复；首帧要用准备好的输入图）"),
    n: int = typer.Option(1, "--n", min=1, max=4, help="生成几段视频，挑分最高的"),
    model: str = typer.Option("", "--model", help=MODEL_HELP),
    style: Path | None = typer.Option(None, "--style", help="风格卡，交给动作扩写和看图质检"),
    finish: str = typer.Option("", "--finish", help="后期：hd / pixel / hibit，默认用清单里的"),
    height: int = typer.Option(0, "--height", help="成品高度（像素），默认用清单里的"),
    qc: bool = typer.Option(True, "--qc/--no-qc", help="让看图模型对照原画看接触表（约 1 美分）"),
    edge_touch: str | None = typer.Option(None, "--allow-edge-touch", help=EDGE_TOUCH_HELP),
    segment_seconds: float = typer.Option(pipeline.SEGMENT_SECONDS, "--segment-seconds", min=2, max=15, help=(
        "分段拍（清单写了 keyframes）时每段拍几秒；模型最短要几秒时按配置里的 min_seconds 抬上去")),
    out: Path = typer.Option(DEFAULT_ROOT, "--out", help="动画任务放在哪，按 <角色>/<动作> 分目录"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只估费用，不生成"),
    max_cost: float | None = typer.Option(None, "--max-cost", help="估算超过这个美元数就不做（退出码 9）"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """出一个动作：扩写提示词 → 准备输入 → 生成视频 → 初检 → 抠图、对位、后期、剪辑 → 审阅。
    做到审阅为止：看过接触表和预览后用 accept 接受、retake 重拍或 recut 重剪，满意了 final 导出。"""
    def body() -> None:
        listing = load_anim_briefs(briefs.expanduser().resolve())
        listing.get(item)
        opts = RunOptions(briefs=str(briefs.expanduser().resolve()), item=item, root=str(out.expanduser().resolve()),
                          style=str(style.expanduser().resolve()) if style else "",
                          clips=[str(c.expanduser().resolve()) for c in clip], n=n, finish=finish, height=height,
                          qc=qc, edge_touch=_edge_touch(edge_touch) or 0.0, model=model.strip(),
                          segment_seconds=segment_seconds)
        est = _estimate(opts, generate=not clip, expand=not clip, qc=qc, max_cost=max_cost)
        if dry_run:
            plan = _segment_plan(opts, list(range(_segments(opts)))) if not clip else []
            payload = {"ok": True, "dry_run": True, "estimate": est, "item": item, "n": n, "clips": opts.clips,
                       "model": runner.video_model(opts), "segments": plan}
            if as_json:
                common.emit_json(payload)
                return
            _echo_plan(plan)
            typer.echo(f"估算最多 {est:.4f} 美元（没有生成）")
            return
        tag = common.new_tag("anim")
        router = Router.from_settings(load_settings())
        # 先存选项：后面哪一步失败了（视频已经花钱生成了），也能接着 retake、recut
        runner.save_options(runner.step_errors(lambda: runner.action_job(opts)).dir, opts)
        job = runner.step_errors(lambda: runner.run_chain(opts, router, tag=tag, qc=qc))
        _report(job, tag=tag, as_json=as_json)

    common.guarded(as_json, body)


def _echo_plan(plan: list[dict[str, Any]]) -> None:
    for row in plan:
        typer.echo(f"第 {row['segment']} 段：{row['brief']}（{row['model']}，{row['seconds']:g} 秒 × {row['n']}，"
                   f"约 {row['estimate']:.4f} 美元）")


def _frame_list(text: str, flag: str) -> list[int]:
    from galley.anim.pick import parse_frames

    try:
        return parse_frames(text)
    except ValueError as e:
        raise InputError("anim_bad_frames", f"{flag}：{e}") from None


def _pick_frames(folder: Path, opts: RunOptions, *, frames: str | None, skip: str | None) -> RunOptions:
    """--frames / --skip 写进选项，记下是对着哪一段视频写的（帧号只对那一段有意义）。"""
    if frames is None and skip is None:
        return opts
    picked = [] if frames is None or frames.strip().lower() in ("auto", "") else _frame_list(frames, "--frames")
    dropped = [] if skip is None or skip.strip().lower() in ("none", "") else _frame_list(skip, "--skip")
    if picked and dropped:
        raise InputError("anim_frames_and_skip", "--frames 和 --skip 只能二选一")
    update: dict[str, Any] = {}
    if frames is not None:
        update["frames"] = picked
    if skip is not None:
        update["skip"] = dropped
    if picked:
        update["skip"] = []
    if dropped:
        update["frames"] = []
    take = J.AnimJob(folder).accepted_take()[0]
    update["frames_take"] = take if picked or dropped or opts.frames or opts.skip else None
    merged = opts.model_copy(update=update)
    return merged if merged.frames or merged.skip else merged.model_copy(update={"frames_take": None})


@anim_app.command("recut")
def recut(
    job_dir: Path = typer.Argument(..., help="动作目录（galley anim run 输出里的 job）"),
    seconds: float | None = typer.Option(None, "--seconds", help="单次动作剪成多长（秒）"),
    hit: float | None = typer.Option(None, "--hit", help="打击点放在第几成（0.4 = 40% 处）"),
    hold: int | None = typer.Option(None, "--hold", help="打击的那一下停多久（毫秒）"),
    finish: str | None = typer.Option(None, "--finish", help="换后期：hd / pixel / hibit"),
    height: int | None = typer.Option(None, "--height", help="换成品高度（像素）"),
    colour_lock: bool | None = typer.Option(None, "--colour-lock/--no-colour-lock", help="颜色锁定"),
    lock_feet: bool | None = typer.Option(None, "--lock-feet/--free-feet", help="对位时锁不锁脚底"),
    protect: list[str] = typer.Option([], "--protect", help="抠图时永远不抠的颜色，如 #c050c0（可重复，会替换原来的）"),
    edge_touch: str | None = typer.Option(None, "--allow-edge-touch", help=EDGE_TOUCH_HELP),
    padding: str | None = typer.Option(None, "--padding", help=(
        "成品画布在原画四周留的边 L,T,R,B（原画像素），如 219,183,240,55；auto 按动作定。"
        "人物伸出画布时本来就会自动扩，一般不用写")),
    frames: str | None = typer.Option(None, "--frames", help=(
        "手动指定播哪几帧，如 45,48,51,55-59,145（finish/frames 的编号，平分时长）；auto 回到自动挑。"
        "只对单次动作有效，和 --skip 二选一")),
    skip: str | None = typer.Option(None, "--skip", help=(
        "手动排除这些帧，如 61-63（倒放里的同一帧一起排除）；none 清掉。和 --frames 二选一")),
    skip_smears: bool | None = typer.Option(None, "--skip-smears/--keep-smears", help=(
        "自动跳过拖影帧（刀被拉成半透明的一片、大刀光；默认跳）")),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """只改剪辑、后期、对位、抠图的参数重新做，不重新生成视频，不花钱。"""
    def body() -> None:
        folder, opts = runner.load_options(job_dir)
        opts = _pick_frames(folder, opts, frames=frames, skip=skip)
        if skip_smears is not None:
            opts = opts.model_copy(update={"skip_smears": skip_smears})
        changes = {"cut_seconds": seconds, "hit": hit, "hold_ms": hold, "finish": finish, "height": height,
                   "colour_lock": colour_lock, "lock_feet": lock_feet, "protect": protect or None,
                   "edge_touch": _edge_touch(edge_touch)}
        opts = opts.model_copy(update={k: v for k, v in changes.items() if v is not None})
        chosen = _padding(padding)
        if chosen is not None:
            opts = opts.model_copy(update={"padding": chosen or None})
        job = runner.step_errors(lambda: runner.run_chain(opts, None, tag="anim/recut"))
        runner.save_options(folder, opts)
        _report(job, tag=None, as_json=as_json)

    common.guarded(as_json, body)


@anim_app.command("retake")
def retake(
    job_dir: Path = typer.Argument(..., help="动作目录"),
    fix: list[str] = typer.Option([], "--fix", help="加一条修正语句（id，如 never-turn；见审阅结果里的建议），可重复"),
    note: list[str] = typer.Option([], "--note", help="我的意见，交给动作扩写，可重复；和清单里的描述矛盾时以它为准"),
    brief: str | None = typer.Option(None, "--brief", help="换掉这个动作的描述（只对这个动作目录有效，清单不改）；"
                                                            "写空字符串回到清单里的"),
    n: int = typer.Option(1, "--n", min=1, max=4, help="这次生成几段"),
    model: str | None = typer.Option(None, "--model", help=(
        MODEL_HELP + "；换了以后之后的重拍都用它，写空字符串回到清单里的")),
    segment: int | None = typer.Option(None, "--segment", min=1, help=(
        "分段拍时只重拍第几段（从 1 数），别的段不动；--fix、--note 只加给这一段。什么都不改也会再拍一次")),
    max_cost: float | None = typer.Option(None, "--max-cost", help="估算超过这个美元数就不做（退出码 9）"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """带着修正语句和意见重新扩写、再生成新的视频（要花钱）。旧的几段还在，自动挑分最高的往下做。"""
    def body() -> None:
        folder, opts = runner.load_options(job_dir)
        if opts.clips:
            raise InputError("anim_clip_job", "这个动作用的是现成的视频，没法重拍：换一段视频用 galley anim run --clip")
        if segment is None and not fix and not note and brief is None and model is None:
            raise InputError("anim_retake_empty", "至少给一条 --fix、--note、--brief、--model 或 --segment")
        count = _segments(opts)
        if segment is not None and not 1 <= segment <= count:
            raise InputError("anim_bad_segment", (f"这个动作分 {count} 段拍，没有第 {segment} 段" if count else
                                                  "这个动作不是分段拍的（清单里没写 keyframes），不能用 --segment"))
        record = J.open_job(folder).read()
        old = record.prompt or {}
        own = segment is not None
        fixes = list(old.get("fixes") or []) if own else list(dict.fromkeys([*(old.get("fixes") or []), *fix]))
        lines = [str(old.get("feedback") or ""), *([] if own else note)]
        feedback = "\n".join(line for line in dict.fromkeys(s.strip() for s in lines) if line)
        seg_fixes: list[str] | None = None
        seg_note: str | None = None
        if segment is not None:
            before = (old.get("segments") or [{}] * count)[segment - 1] if old.get("segments") else {}
            seg_fixes = list(dict.fromkeys([*(before.get("fixes") or []), *fix]))
            seg_lines = [str(before.get("feedback") or ""), *note]
            seg_note = "\n".join(line for line in dict.fromkeys(s.strip() for s in seg_lines) if line)
        update: dict[str, Any] = {"n": n}         # 新提示词补齐到 n 段，旧提示词的几段不动
        if brief is not None:
            update["brief"] = brief.strip()
        if model is not None:
            update["model"] = model.strip()
        opts = opts.model_copy(update=update)
        which = None if segment is None else [segment - 1]
        _estimate(opts, generate=True, expand=True, qc=opts.qc, max_cost=max_cost, segments=which)
        if count and not as_json:
            _echo_plan(_segment_plan(opts, which if which is not None else list(range(count))))
        J.open_job(folder).update(lambda r: setattr(r, "accepted", None))
        tag = common.new_tag("anim")
        router = Router.from_settings(load_settings())
        job = runner.step_errors(lambda: runner.run_chain(
            opts, router, tag=tag, fixes=fixes, feedback=feedback, qc=opts.qc,
            segment=None if segment is None else segment - 1, segment_fixes=seg_fixes, segment_feedback=seg_note))
        runner.save_options(folder, opts)
        _report(job, tag=tag, as_json=as_json)

    common.guarded(as_json, body)


@anim_app.command("accept")
def accept(
    job_dir: Path = typer.Argument(..., help="动作目录"),
    take: int = typer.Option(..., "--take", min=1, help="接受第几段视频（从 1 数）"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """指定用第几段视频，按它重新抠图、对位、后期、剪辑（不花钱）。"""
    def body() -> None:
        folder, opts = runner.load_options(job_dir)
        pipeline.accept(J.open_job(folder), take - 1)
        job = runner.step_errors(lambda: runner.run_chain(opts, None, tag="anim/accept"))
        _report(job, tag=None, as_json=as_json)

    common.guarded(as_json, body)


@anim_app.command("final")
def final(
    job_dir: Path = typer.Argument(..., help="动作目录"),
    formats: str = typer.Option("png,webm", "--formats", help="png、webm，逗号隔开"),
    godot: bool = typer.Option(False, "--godot", help="另出 Godot 4 的 SpriteFrames 和场景"),
    name: str = typer.Option("", "--name", help="包的名字，默认 <角色>-<动作>"),
    allow_key_residue: bool = typer.Option(
        False, "--allow-key-residue",
        help="底色残留检查没过、但看过成品帧确认没有底色边时放行，放行记进包里"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """导出动画包：PNG 图集、带透明的 WebM、animation.json，解码核对一遍；--godot 另出 Godot 的资源。不花钱。"""
    def body() -> None:
        _folder, opts = runner.load_options(job_dir)
        chosen = tuple(f.strip() for f in formats.split(",") if f.strip())
        if not chosen or set(chosen) - {"png", "webm"}:
            raise InputError("anim_bad_formats", "--formats 只能是 png、webm，逗号隔开")
        job = runner.step_errors(lambda: runner.run_chain(opts, None, tag="anim/final"))
        job = runner.step_errors(lambda: pipeline.export(job, formats=chosen, godot=godot, name=name.strip(),
                                                             allow_key_residue=allow_key_residue))
        done = job.read().steps[pipeline.PACKAGE].result
        _report(job, tag=None, as_json=as_json, extra={"package": done["package"], "godot": done.get("godot")})

    common.guarded(as_json, body)
