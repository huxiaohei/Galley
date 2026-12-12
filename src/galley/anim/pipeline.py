"""动画流程的每一步：节点、命令行和批量都调这里，自己不再拼流程。

每一步读任务目录里上一步的结果、写自己的子目录，参数没变就沿用上次的（见 job.cached）。
要花钱的只有两步：动作扩写（文字模型，便宜）和图生视频（贵）；视频按"这个提示词要几段"补齐，
已经有的不再生成，所以重新运行同一个工作流不会重复花钱。
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Protocol

from PIL import Image

from galley.anim import job as J
from galley.core import files
from galley.core.config import Target
from galley.core.errors import InputError
from galley.prompting._common import ChatRouter
from galley.prompting.motion import expand_motion, fix_sentences, motion_key
from galley.prompting.style import StyleCard
from galley.providers.base import VideoRequest, VideoResult

TAKE_SECONDS = 6          # 动作模板的时间线是按 6 秒一段写的
INPUT = "input.png"
PROMPT = "prompt.txt"


class VideoRouter(Protocol):
    def video(self, profile: str, req: VideoRequest, *, tag: str) -> tuple[VideoResult, Target]: ...


def action_note(action: str) -> str:
    """动作类型的英文说明（上游动作模板的 motion 一段），交给动作扩写当约束。"""
    from galley.anim.prepare import ACTIONS  # prepare 很重，只在用到时加载

    note: str = ACTIONS[action].motion
    return note


def expand(job: J.AnimJob, router: ChatRouter, *, brief: str = "", style: StyleCard | None = None,
           feedback: str = "", fixes: list[str] | None = None, profile: str = "text", tag: str) -> J.AnimJob:
    """一句中文动作描述 → 视频提示词的三段（主体、朝向、动作），记进 anim.json 的 prompt。
    brief 为空时用动作清单里的描述；fixes 是要加的修正语句 id，拼在动作后面。输入没变就不再问模型。"""
    record = job.read()
    if record.action is None:
        raise InputError("anim_no_action", "还没选动作：先接「动作设定」节点")
    text = brief.strip() or record.action.brief
    key = motion_key(text, action=record.action.action, master_brief=record.master_brief, style=style,
                     feedback=feedback, profile=profile)
    old = record.prompt or {}
    fix_ids = list(fixes or [])
    if old.get("key") == key and old.get("fixes", []) == fix_ids:
        return job.at("expand", J.fingerprint(job.token, key, fix_ids))
    if old.get("key") == key:
        subject, facing, motion = old["subject"], old["facing"], old["motion"]
    else:
        result = expand_motion(router, text, action=record.action.action,
                               action_note=action_note(record.action.action), master_brief=record.master_brief,
                               style=style, feedback=feedback, tag=tag, profile=profile)
        subject, facing, motion = result.subject, result.facing, result.motion
    extra = " ".join(p for p in (motion, fix_sentences(fix_ids, facing=facing, action=record.action.action,
                                                       key=record.key if record.key != "auto" else "magenta"))
                     if p)
    prompt = {"key": key, "brief": text, "subject": subject, "facing": facing, "motion": motion,
              "fixes": fix_ids, "feedback": feedback, "extra": extra}

    def change(r: J.AnimRecord) -> None:
        r.prompt = prompt
    job.update(change)
    return job.at("expand", J.fingerprint(job.token, key, fix_ids))


def set_prompt(job: J.AnimJob, *, subject: str, facing: str, motion: str) -> J.AnimJob:
    """不经过扩写、自己写提示词时用。"""
    prompt = {"key": "", "brief": "", "subject": subject.strip(), "facing": facing, "motion": motion.strip(),
              "fixes": [], "feedback": "", "extra": motion.strip()}

    def change(r: J.AnimRecord) -> None:
        r.prompt = prompt
    job.update(change)
    return job.at("expand", J.fingerprint(job.token, prompt))


def take_key(prompt: str, input_sha: str, *, profile: str, seconds: int, resolution: str, last_frame: bool) -> str:
    return J.fingerprint("take", prompt, input_sha, profile, seconds, resolution, last_frame)


def missing_takes(job: J.AnimJob, n: int, key: str) -> int:
    return max(0, n - sum(1 for t in job.read().takes if t.prompt_key == key))


def generate(job: J.AnimJob, router: VideoRouter, *, n: int = 1, profile: str = "video",
             seconds: int = TAKE_SECONDS, resolution: str = "720p", tag: str) -> J.AnimJob:
    """按准备好的输入图和提示词生成视频，补齐到这个提示词有 n 段。要求先跑过「准备视频输入」。
    回到原画姿势的动作（idle、walk、attack……）把输入图同时当尾帧发；倒地、胜利这类停在新姿势的不发尾帧。"""
    record = job.read()
    if record.action is None:
        raise InputError("anim_no_action", "还没选动作：先接「动作设定」节点")
    image_path, prompt_path = job.path(INPUT), job.path(PROMPT)
    if not image_path.is_file() or not prompt_path.is_file():
        raise InputError("anim_not_prepared", "还没有准备好视频输入：先接「准备视频输入」节点")
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    last_frame = record.action.kind != "hold"
    key = take_key(prompt, files.sha256_file(image_path), profile=profile, seconds=seconds,
                   resolution=resolution, last_frame=last_frame)
    with Image.open(image_path) as im:
        first = im.convert("RGB")
    for _ in range(missing_takes(job, n, key)):
        req = VideoRequest(prompt=prompt, first_frame=first, last_frame=first if last_frame else None,
                           duration=seconds, resolution=resolution)
        result, target = router.video(profile, req, tag=tag)
        with tempfile.TemporaryDirectory(prefix="galley_take_") as tmp:
            clip = Path(tmp) / f"take.{result.format or 'mp4'}"
            clip.write_bytes(result.data)
            J.add_take(job, clip, J.Take(
                file="", source="generated", prompt_key=key, model=f"{target.provider}:{target.model}",
                seconds=result.seconds or seconds, cost=result.cost or 0.0, last_frame_used=result.last_frame_used))
    files_now = [t.file for t in job.read().takes if t.prompt_key == key]
    return job.at("takes", J.fingerprint(job.token, key, files_now))


def load_clip(job: J.AnimJob, clip: Path) -> J.AnimJob:
    """收下一段在别处生成的视频（任何 ComfyUI 视频节点的输出，或手上现成的片子）。同一个文件只收一次。"""
    clip = Path(clip).expanduser().resolve()
    if not clip.is_file():
        raise InputError("anim_clip_missing", f"找不到视频文件：{clip}")
    digest = files.sha256_file(clip)
    record = job.read()
    if not any(t.prompt_key == digest for t in record.takes):
        J.add_take(job, clip, J.Take(file="", source="loaded", prompt_key=digest))
    return job.at("takes", J.fingerprint(job.token, digest))


def accept(job: J.AnimJob, take: int) -> J.AnimJob:
    """指定用第几段视频（从 0 数）往下做；None 时由初检的得分自动挑。"""
    record = job.read()
    if not 0 <= take < len(record.takes):
        raise InputError("anim_bad_take", f"没有第 {take + 1} 段视频（共 {len(record.takes)} 段）")

    def change(r: J.AnimRecord) -> None:
        r.accepted = take
    job.update(change)
    return job.at("accept", J.fingerprint(job.token, take))
