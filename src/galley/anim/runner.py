"""一个动作从原画走到审阅的整条链：命令行（galley anim）和批量（batch/anim_graph.py）共用。

每一步参数没变就沿用上次的结果（见 anim/job.py 的 cached），所以同样的选项再走一遍几乎不花时间，
也不会重复生成视频。要花钱的只有动作扩写、生成视频和看图质检；router 为 None 时这三样一律不许做。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from galley.anim import job as J
from galley.anim import pipeline
from galley.anim.briefs import load_anim_briefs
from galley.core import files
from galley.core.config import load_settings
from galley.core.errors import InputError
from galley.prompting.style import StyleCard, load_style_card
from galley.providers.router import Router

OPTIONS = "cli.json"


class RunOptions(BaseModel):
    """一个动作的选项，存在动作目录的 cli.json，之后的命令按它再走一遍。"""

    briefs: str
    item: str
    root: str
    brief: str = ""            # 不用清单里的描述时写这里
    style: str = ""
    clips: list[str] = []
    n: int = 1
    video_profile: str = "video"
    model: str = ""            # --model：视频模型，优先于清单里这个动作的 model
    seconds: int = pipeline.TAKE_SECONDS
    segment_seconds: float = pipeline.SEGMENT_SECONDS   # 分段拍时每段几秒
    resolution: str = "720p"
    text_profile: str = "text"
    vision_profile: str = "vision"
    finish: str = ""
    height: int = 0
    colour_lock: bool = True
    lock_feet: bool | None = None
    edge_touch: float = 0.0    # 碰到视频边时贴边部分最多占人物的几成还照常做（0 = 一碰就报错）
    padding: list[int] | None = None   # 成品画布四周留的边（L,T,R,B 原画像素）；None 按动作定，放不下时自动扩
    protect: list[str] = []
    cut_seconds: float | None = None
    hit: float | None = None
    hold_ms: int = 80
    frames: list[int] = []     # recut --frames：手动指定播哪几帧（finish/frames 的编号）
    skip: list[int] = []       # recut --skip：手动排除的帧（和 frames 二选一）
    frames_take: int | None = None   # 上面两项是对着第几段视频（从 0 数）写的；接受了别的一段就不再用
    skip_smears: bool = True   # 剪辑时跳过拖影帧
    qc: bool = True


def save_options(job_dir: Path, opts: RunOptions) -> None:
    files.write_json(job_dir / OPTIONS, opts.model_dump(mode="json"), no_clobber=False)


def load_options(job_dir: Path) -> tuple[Path, RunOptions]:
    folder = Path(job_dir).expanduser().resolve()
    path = folder / OPTIONS
    if not path.is_file():
        raise InputError("anim_no_options", f"{folder} 不是 galley anim run 建的动作目录（没有 {OPTIONS}）")
    return folder, RunOptions.model_validate(files.read_json(path))


def _style(opts: RunOptions) -> StyleCard | None:
    return load_style_card(Path(opts.style)) if opts.style else None


class _NoRouter:
    """不许花钱的时候：万一某一步要调模型，直接报错而不是悄悄花钱。"""

    def __getattr__(self, name: str) -> Any:
        raise InputError("anim_would_pay", "这一步要调用模型（会花钱），这条命令不做；用 galley anim retake")


def need(router: Router | None) -> Any:
    return router if router is not None else _NoRouter()


def action_job(opts: RunOptions) -> J.AnimJob:
    """这次要做的动作的任务（动作目录在这时就定下来了，原画换了时旧的挪走）。"""
    briefs = load_anim_briefs(Path(opts.briefs))
    base = J.create(briefs.master_path(), Path(opts.root), character=briefs.character, key=briefs.key,
                    target_height=briefs.target_height)
    return J.for_action(base, briefs.get(opts.item))


def video_model(opts: RunOptions) -> str:
    """这次用哪个视频模型：--model，其次清单里这个动作的 model，都没写时用 video_profile（默认模型组 video）。"""
    if opts.model:
        return opts.model
    return load_anim_briefs(Path(opts.briefs)).get(opts.item).model or opts.video_profile


def run_chain(opts: RunOptions, router: Router | None, *, tag: str, fixes: list[str] | None = None,
              feedback: str = "", qc: bool = False, segment: int | None = None,
              segment_fixes: list[str] | None = None, segment_feedback: str | None = None) -> J.AnimJob:
    """从原画一路走到审阅。fixes 为 None 时沿用上次的修正语句和意见；给了就换成这些。
    segment（分段拍的第几段，从 0 数）给了时只重拍这一段：segment_fixes、segment_feedback 只加给这一段，
    这一段不管有没有都再拍 n 段，别的段不动。"""
    from galley.anim import video

    video.set_ffmpeg_path(load_settings().ffmpeg)
    briefs = load_anim_briefs(Path(opts.briefs))
    job = action_job(opts)
    record = job.read()
    if not opts.clips:
        if router is None and not (record.prompt and record.prompt.get("key")):
            raise InputError("anim_no_prompt", "这个动作还没有扩写过提示词，先用 galley anim run")
        old = record.prompt or {}
        chosen = fixes if fixes is not None else list(old.get("fixes") or [])
        note = feedback if fixes is not None else str(old.get("feedback") or "")
        own_fixes = {segment: segment_fixes} if segment is not None and segment_fixes is not None else None
        own_note = {segment: segment_feedback} if segment is not None and segment_feedback is not None else None
        job = pipeline.expand(job, need(router), brief=opts.brief, style=_style(opts), fixes=chosen, feedback=note,
                              profile=opts.text_profile, tag=tag, segment_fixes=own_fixes,
                              segment_feedback=own_note)
    job = pipeline.prepare(job, segment_seconds=opts.segment_seconds)
    for clip in opts.clips:
        job = pipeline.load_clip(job, Path(clip))
    if not opts.clips and router is None and record.takes:
        # 不花钱的命令只用已有的视频：模板改过、提示词跟着变了时也不会去要新的一段
        job = pipeline.use_takes(job)
    elif not opts.clips:
        job = pipeline.generate(job, need(router), n=opts.n, profile=video_model(opts), seconds=opts.seconds,
                                resolution=opts.resolution, tag=tag,
                                reroll=() if segment is None else (segment,))
    job = pipeline.gates(job)
    job = pipeline.matte(job, protect=tuple(opts.protect))
    padding = (opts.padding[0], opts.padding[1], opts.padding[2], opts.padding[3]) if opts.padding else None
    job = pipeline.register(job, lock_feet=opts.lock_feet, edge_touch=opts.edge_touch, padding=padding)
    job = pipeline.finish(job, mode=opts.finish or briefs.finish, target_height=opts.height or None,
                          colour_lock=opts.colour_lock)
    manual = opts.frames_take is None or opts.frames_take == job.accepted_take()[0]
    job = pipeline.cut(job, seconds=opts.cut_seconds, hit=opts.hit, hold_ms=opts.hold_ms,
                       frames=opts.frames if manual else None, skip=opts.skip if manual else (),
                       smears=opts.skip_smears)
    return pipeline.review(job, router=router if qc else None, style=_style(opts), profile=opts.vision_profile,
                           tag=tag)


def step_errors(fn: Any) -> Any:
    """算法里的 ValueError（找不到循环、抠图质检不过……）转成本地输入错误。"""
    try:
        return fn()
    except (ValueError, FileExistsError) as e:
        if isinstance(e, InputError):
            raise
        raise InputError("anim_step_failed", f"动画处理失败：{e}") from e
