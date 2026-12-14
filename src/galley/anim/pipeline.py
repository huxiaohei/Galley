"""动画流程的每一步：节点、命令行和批量都调这里，自己不再拼流程。

每一步读任务目录里上一步的结果、写自己的子目录，参数没变就沿用上次的（见 job.cached）。
要花钱的只有两步：动作扩写（文字模型，便宜）和图生视频（贵）；视频按"这个提示词要几段"补齐，
已经有的不再生成，所以重新运行同一个工作流不会重复花钱。
"""
from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from galley.anim import job as J
from galley.anim.briefs import AnimAction
from galley.core import files
from galley.core.config import Target
from galley.core.errors import InputError
from galley.prompting._common import ChatRouter
from galley.prompting.motion import expand_motion, fix_sentences, motion_key
from galley.prompting.style import StyleCard
from galley.providers.base import VideoRequest, VideoResult

TAKE_SECONDS = 6          # 动作模板的时间线是按 6 秒一段写的
SEGMENT_SECONDS = 4.0     # 分段拍时每段几秒：动作占满整段，不用 6 秒（模型要求更长时由配置的 min_seconds 抬上去）
PREPARE, GATES, MATTE, REGISTER, FINISH, CUT, REVIEW, PACKAGE = (
    "prepare", "gates", "matte", "register", "finish", "cut", "review", "package")
INPUT = f"{PREPARE}/input.png"
PROMPT = f"{PREPARE}/prompt.txt"
KEYFRAME = f"{PREPARE}/keyframe.png"
JOB_NAME = "registration_job.json"
JOB_FILE = f"{PREPARE}/{JOB_NAME}"
OUTPUT_FPS = 12           # 单次动作调好节奏后的帧率
KEYFRAME_HIT = 0.4        # 有关键帧、清单没写 hit 时打击点放在第几成
LOOP_KINDS = {"idle": ("idle", "run"), "walk": ("gait", "walk"), "run": ("gait", "run")}
FINISH_MODES = ("hd", "pixel", "hibit")
GROW_TRIES = 3            # 对位时画布不够大，最多自动扩几次（锁脚底会让每次需要的边略有不同）


class VideoRouter(Protocol):
    def video(self, profile: str, req: VideoRequest, *, tag: str) -> tuple[VideoResult, Target]: ...


def action_note(action: str) -> str:
    """动作类型的英文说明（上游动作模板的 motion 一段），交给动作扩写当约束。"""
    from galley.anim.actions import ACTIONS  # 只在用到时加载

    note: str = ACTIONS[action].motion
    return note


def segment_text(action: AnimAction, index: int) -> str:
    """分段拍时交给动作扩写的第 index 段描述：整个动作是什么、这一段只拍哪一步。"""
    poses = action.keyframes or []
    return (f"{action.brief}\n这个动作分 {len(poses)} 段拍、再接起来。这一段是第 {index + 1} 段，只拍这一步："
            f"{poses[index].brief}。首帧是上一个关键姿势（第一段是原画），尾帧是这一步结束的关键姿势；"
            "motion 只写这一步，不写别的段。")


def expand(job: J.AnimJob, router: ChatRouter, *, brief: str = "", style: StyleCard | None = None,
           feedback: str = "", fixes: list[str] | None = None, profile: str = "text", tag: str,
           segment_fixes: dict[int, list[str]] | None = None,
           segment_feedback: dict[int, str] | None = None) -> J.AnimJob:
    """一句中文动作描述 → 视频提示词的三段（主体、朝向、动作），记进 anim.json 的 prompt。
    brief 为空时用动作清单里的描述；fixes 是要加的修正语句 id，拼在动作后面。输入没变就不再问模型。

    清单写了 keyframes（分段拍）时每段再各扩写一次动作（segment_text），记进 prompt 的 segments。
    segment_fixes、segment_feedback 是只给某一段（从 0 数）的修正语句和意见，和上面整个动作的那份合在一起用；
    没给的段沿用上次记下的。"""
    record = job.read()
    if record.action is None:
        raise InputError("anim_no_action", "还没选动作：先接「动作设定」节点")
    text = brief.strip() or record.action.brief
    key = motion_key(text, action=record.action.action, master_brief=record.master_brief, style=style,
                     feedback=feedback, profile=profile)
    old = record.prompt or {}
    fix_ids = list(fixes or [])
    if record.action.keyframes:
        return _expand_segments(job, router, text=text, key=key, style=style, feedback=feedback, fixes=fix_ids,
                                profile=profile, tag=tag, segment_fixes=segment_fixes or {},
                                segment_feedback=segment_feedback or {})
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


def _merge_feedback(*parts: str) -> str:
    from galley.prompting._common import feedback_lines

    return "\n".join(dict.fromkeys(line for part in parts for line in feedback_lines(part)))


def _expand_segments(job: J.AnimJob, router: ChatRouter, *, text: str, key: str, style: StyleCard | None,
                     feedback: str, fixes: list[str], profile: str, tag: str,
                     segment_fixes: dict[int, list[str]], segment_feedback: dict[int, str]) -> J.AnimJob:
    """分段拍的扩写：先按整个动作扩写一次（主体、朝向），再每段扩写这一段的动作。没变的段不再问模型。"""
    record = job.read()
    action = record.action
    assert action is not None and action.keyframes
    old = record.prompt or {}
    colour = record.key if record.key != "auto" else "magenta"
    if old.get("key") == key:
        subject, facing, motion = old["subject"], old["facing"], old["motion"]
    else:
        result = expand_motion(router, text, action=action.action, action_note=action_note(action.action),
                               master_brief=record.master_brief, style=style, feedback=feedback, tag=tag,
                               profile=profile)
        subject, facing, motion = result.subject, result.facing, result.motion
    old_segments = [s for s in old.get("segments") or [] if isinstance(s, dict)]
    segments: list[dict[str, Any]] = []
    for index in range(action.segments):
        before = old_segments[index] if index < len(old_segments) else {}
        own_fixes = list(segment_fixes[index] if index in segment_fixes else before.get("fixes") or [])
        own_note = segment_feedback.get(index, str(before.get("feedback") or ""))
        seg_text = segment_text(action, index)
        note = _merge_feedback(feedback, own_note)
        seg_key = motion_key(seg_text, action=action.action, master_brief=record.master_brief, style=style,
                             feedback=note, profile=profile)
        if before.get("key") == seg_key:
            seg_motion = str(before["motion"])
        else:
            seg_motion = expand_motion(router, seg_text, action=action.action,
                                       action_note=action_note(action.action), master_brief=record.master_brief,
                                       style=style, feedback=note, tag=tag, profile=profile).motion
        chosen = list(dict.fromkeys([*fixes, *own_fixes]))
        extra = " ".join(p for p in (seg_motion, fix_sentences(chosen, facing=facing, action=action.action,
                                                               key=colour)) if p)
        segments.append({"key": seg_key, "brief": action.keyframes[index].brief, "motion": seg_motion,
                         "fixes": own_fixes, "feedback": own_note, "extra": extra})
    whole_extra = " ".join(p for p in (motion, fix_sentences(fixes, facing=facing, action=action.action,
                                                             key=colour)) if p)
    prompt = {"key": key, "brief": text, "subject": subject, "facing": facing, "motion": motion, "fixes": fixes,
              "feedback": feedback, "extra": whole_extra, "segments": segments}

    def change(r: J.AnimRecord) -> None:
        r.prompt = prompt
    if prompt != old:
        job.update(change)
    return job.at("expand", J.fingerprint(job.token, key, fixes, segments))


def set_prompt(job: J.AnimJob, *, subject: str, facing: str, motion: str) -> J.AnimJob:
    """不经过扩写、自己写提示词时用。"""
    prompt = {"key": "", "brief": "", "subject": subject.strip(), "facing": facing, "motion": motion.strip(),
              "fixes": [], "feedback": "", "extra": motion.strip()}

    def change(r: J.AnimRecord) -> None:
        r.prompt = prompt
    job.update(change)
    return job.at("expand", J.fingerprint(job.token, prompt))


def take_key(prompt: str, input_sha: str, *, profile: str, seconds: int, resolution: str, last_frame: bool,
             keyframe: str = "") -> str:
    parts: list[Any] = ["take", prompt, input_sha, profile, seconds, resolution, last_frame]
    if keyframe:   # 没有关键帧时指纹和以前一样，已有的片子照常认
        parts.append(keyframe)
    return J.fingerprint(*parts)


def missing_takes(job: J.AnimJob, n: int, key: str) -> int:
    return max(0, n - sum(1 for t in job.read().takes if t.prompt_key == key))


def placement_dir(take: J.Take) -> str:
    """这段视频生成（或载入）时用的那份视频输入（摆放、提示词、registration_job.json）的副本，相对任务目录。"""
    return f"{Path(take.file).with_suffix('').as_posix()}.{PREPARE}"


def _keep_placement(job: J.AnimJob, index: int) -> None:
    """收下一段视频时把当时的 prepare/ 复制一份放在它旁边：之后换了头顶留空等摆放参数，这段视频仍按
    它自己的摆放初检和对位，不会对错位置。"""
    if not job.path(JOB_FILE).is_file():   # 先载入视频、后准备输入时没有可存的，之后按当前的对位
        return
    target = job.path(placement_dir(job.read().takes[index]))
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(job.path(PREPARE), target)


def take_job_file(job: J.AnimJob, take: J.Take) -> Path:
    """这段视频该用的 registration_job.json：有它自己的副本时用副本。

    早先（2026-12-13 加头顶留空之前）收下的视频没有副本，拍它们时一律不留空。当前的摆放也不留空时
    两者一样，用当前的；当前的留了空，就按老办法（headroom 0，其余照当前的）补一份副本再用，
    否则旧片子会按新摆放的逆变换对错位置（实测差 78 像素、大小差 15%）。"""
    own = job.path(placement_dir(take), JOB_NAME)
    if own.is_file():
        return own
    current = job.path(JOB_FILE)
    if not current.is_file() or not float(files.read_json(current).get("headroom") or 0.0):
        return current
    _legacy_placement(job, job.path(placement_dir(take)))
    return own


def _legacy_placement(job: J.AnimJob, target: Path) -> None:
    """按加头顶留空之前的摆放（headroom 0）重做一份视频输入，放在 target。底色、像素画沿用当前的。"""
    from galley.anim import prepare as prep

    record = _need_action(job)
    assert record.action is not None
    current = files.read_json(job.path(JOB_FILE))
    prompt = record.prompt or {}
    prep.prepare_input(job.path(J.MASTER), _clear(target), action=record.action.action,
                       key=str(current.get("keyColor") or record.key), pixel_art=bool(current.get("pixelArt")),
                       headroom=0.0, subject=str(prompt.get("subject", "")), facing=prompt.get("facing"),
                       extra=prompt.get("extra") or None)


def use_takes(job: J.AnimJob) -> J.AnimJob:
    """不生成、只用已有的几段视频往下做（recut、accept、final 这类不花钱的命令）。"""
    return job.at("takes", J.fingerprint(job.token, [t.file for t in job.read().takes]))


def generate(job: J.AnimJob, router: VideoRouter, *, n: int = 1, profile: str = "video",
             seconds: int = TAKE_SECONDS, resolution: str = "720p", tag: str,
             reroll: Sequence[int] = ()) -> J.AnimJob:
    """按准备好的输入图和提示词生成视频，补齐到这个提示词有 n 段。要求先跑过「准备视频输入」。
    回到原画姿势的动作（idle、walk、attack……）把输入图同时当尾帧发；倒地、胜利这类停在新姿势的不发尾帧。
    清单给了关键帧时尾帧换成摆好的关键帧（prepare/keyframe.png）；单次动作的片子再接上自己的倒放
    （video.bounce），原片留在旁边的 take_NN.raw.mp4。profile 可以是模型组、provider:model 或只写模型名。

    分段拍（清单写了 keyframes）时每段单独生成、再接成一段（见 _generate_segments），seconds 不用，
    每段的秒数是准备输入时定的；reroll 里的段（从 0 数）不管有没有都再拍 n 段。"""
    record = job.read()
    if record.action is None:
        raise InputError("anim_no_action", "还没选动作：先接「动作设定」节点")
    image_path, prompt_path = job.path(INPUT), job.path(PROMPT)
    if not image_path.is_file() or not prompt_path.is_file():
        raise InputError("anim_not_prepared", "还没有准备好视频输入：先接「准备视频输入」节点")
    spec = files.read_json(job.path(JOB_FILE)) if job.path(JOB_FILE).is_file() else {}
    if spec.get("segments"):
        return _generate_segments(job, router, spec["segments"], n=n, profile=profile, resolution=resolution,
                                  tag=tag, reroll=set(reroll))
    if reroll:
        raise InputError("anim_no_segments", "这个动作不是分段拍的，没有第几段可以单独重拍")
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    keyframe_path = job.path(KEYFRAME)
    keyframe = files.sha256_file(keyframe_path) if keyframe_path.is_file() else ""
    last_frame = bool(keyframe) or record.action.kind != "hold"
    bounce = bool(keyframe) and record.action.kind == "oneshot"
    key = take_key(prompt, files.sha256_file(image_path), profile=profile, seconds=seconds,
                   resolution=resolution, last_frame=last_frame, keyframe=keyframe)
    with Image.open(image_path) as im:
        first = im.convert("RGB")
    last: Image.Image | None = first if last_frame else None
    if keyframe:
        with Image.open(keyframe_path) as im:
            last = im.convert("RGB")
    from galley.anim.prepare import shorten_prompt

    short = shorten_prompt(prompt, str((record.prompt or {}).get("subject") or ""))
    for _ in range(missing_takes(job, n, key)):
        req = VideoRequest(prompt=prompt, first_frame=first, last_frame=last, duration=seconds,
                           resolution=resolution, short_prompt=short if short != prompt else None)
        result, target = router.video(profile, req, tag=tag)
        with tempfile.TemporaryDirectory(prefix="galley_take_") as tmp:
            raw = Path(tmp) / f"take.{result.format or 'mp4'}"
            raw.write_bytes(result.data)
            clip, problem = raw, ""
            if bounce:
                try:
                    clip = _bounce(raw, Path(tmp) / "bounced.mp4")
                except (RuntimeError, OSError) as e:   # 视频已经花钱了：先收下原片再报错
                    problem = str(e)
            index = J.add_take(job, clip, J.Take(
                file="", source="generated", prompt_key=key, model=f"{target.provider}:{target.model}",
                seconds=result.seconds or seconds, cost=result.cost or 0.0, last_frame_used=result.last_frame_used,
                keyframe=keyframe, bounced=clip is not raw, prompt_shortened=result.prompt_shortened))
            if bounce:
                shutil.copyfile(raw, job.path(raw_file(job.read().takes[index])))
        _keep_placement(job, index)
        if problem:
            raise InputError("anim_bounce_failed", f"视频收下了，但接倒放失败（原片在 takes/ 里）：{problem}")
    files_now = [t.file for t in job.read().takes if t.prompt_key == key]
    return job.at("takes", J.fingerprint(job.token, key, files_now))


def _video_bytes(router: VideoRouter, profile: str, req: VideoRequest, tag: str,
                 tmp: Path) -> tuple[Path, VideoResult, Target]:
    result, target = router.video(profile, req, tag=tag)
    raw = tmp / f"part.{result.format or 'mp4'}"
    raw.write_bytes(result.data)
    return raw, result, target


def _generate_segments(job: J.AnimJob, router: VideoRouter, segments: list[dict[str, Any]], *, n: int,
                       profile: str, resolution: str, tag: str, reroll: set[int]) -> J.AnimJob:
    """分段拍：第 k 段拿上一张关键帧（第一段是输入图）当首帧、这一张当尾帧，各自生成，收进 parts/；
    然后每段挑一个接成一段（单次动作再接上整段的倒放），收进 takes/ 当一段普通的视频往下做。

    每段按自己的指纹补齐到 n 段，没变的段不再花钱。接哪几个：这次新拍的段用新的（拍了几个就接几种，
    几段都新拍时按序号配对），没新拍的段用现在接受（或分最高）的那一段里用的，它的指纹不对了才用最新的。"""
    from galley.anim.prepare import shorten_prompt

    record = job.read()
    assert record.action is not None
    oneshot = record.action.kind == "oneshot"
    subject = str((record.prompt or {}).get("subject") or "")
    keys: list[str] = []
    fresh: list[list[str]] = [[] for _ in segments]
    for index, segment in enumerate(segments):
        prompt = job.path(PREPARE, segment["prompt"]["path"]).read_text(encoding="utf-8").strip()
        first_path, last_path = job.path(PREPARE, segment["first"]), job.path(PREPARE, segment["last"])
        seconds = round(float(segment.get("durationS") or SEGMENT_SECONDS))
        key = J.fingerprint("segment", index, take_key(prompt, files.sha256_file(first_path), profile=profile,
                                                       seconds=seconds, resolution=resolution, last_frame=True,
                                                       keyframe=files.sha256_file(last_path)))
        keys.append(key)
        have = sum(1 for p in job.read().parts if p.prompt_key == key)
        count = n if index in reroll else max(0, n - have)
        if not count:
            continue
        with Image.open(first_path) as im:
            first = im.convert("RGB")
        with Image.open(last_path) as im:
            last = im.convert("RGB")
        short = shorten_prompt(prompt, subject)
        for _ in range(count):
            req = VideoRequest(prompt=prompt, first_frame=first, last_frame=last, duration=seconds,
                               resolution=resolution, short_prompt=short if short != prompt else None)
            with tempfile.TemporaryDirectory(prefix="galley_part_") as tmp:
                raw, result, target = _video_bytes(router, profile, req, tag, Path(tmp))
                at = J.add_part(job, raw, J.Part(
                    segment=index, file="", prompt_key=key, model=f"{target.provider}:{target.model}",
                    seconds=result.seconds or seconds, cost=result.cost or 0.0,
                    last_frame_used=result.last_frame_used, prompt_shortened=result.prompt_shortened))
            fresh[index].append(job.read().parts[at].file)
    record = job.read()
    by_file = {p.file: p for p in record.parts}
    latest = [next((p.file for p in reversed(record.parts) if p.prompt_key == key), "") for key in keys]
    missing = [i + 1 for i, f in enumerate(latest) if not f]
    if missing:
        raise InputError("anim_segment_missing", f"第 {'、'.join(map(str, missing))} 段还没有片子")
    base = list(latest)
    if record.takes:
        chosen = job.accepted_take()[1]
        for index, file in enumerate(chosen.parts[:len(segments)]):
            if file in by_file and by_file[file].prompt_key == keys[index]:
                base[index] = file
    rounds = max((len(f) for f in fresh), default=0)
    combos = [tuple(f[min(i, len(f) - 1)] if f else base[k] for k, f in enumerate(fresh)) for i in range(rounds)]
    combos = list(dict.fromkeys(combos or [tuple(base)]))
    known = {tuple(t.parts) for t in record.takes if t.parts}
    for combo in combos:
        if combo not in known:
            _join_take(job, [by_file[f] for f in combo], bounce=oneshot)
    current = [t.file for t in job.read().takes if tuple(t.parts) in set(combos)]
    return job.at("takes", J.fingerprint(job.token, keys, current))


def _join_take(job: J.AnimJob, parts: list[J.Part], *, bounce: bool) -> int:
    """几段片子接成一段视频收进 takes/（单次动作接上倒放）。钱已经记在各段上，这里不再记。"""
    from galley.anim import video

    spec = files.read_json(job.path(JOB_FILE))
    last = (spec.get("keyframes") or [{}])[-1].get("sha256", "")
    with tempfile.TemporaryDirectory(prefix="galley_join_") as tmp:
        try:
            joined = video.join([job.path(p.file) for p in parts], Path(tmp) / "joined.mp4", bounce=bounce)
        except (RuntimeError, OSError, ValueError) as e:   # 各段已经花钱收下了：报错，下次运行再接
            raise InputError("anim_join_failed", f"各段视频收下了（在 parts/ 里），但接起来失败：{e}") from e
        models = list(dict.fromkeys(p.model for p in parts))
        index = J.add_take(job, Path(joined["path"]), J.Take(
            file="", source="joined", prompt_key=J.fingerprint("joined", [p.file for p in parts]),
            model=" + ".join(models), seconds=sum(p.seconds for p in parts), keyframe=last, bounced=bounce,
            last_frame_used=all(bool(p.last_frame_used) for p in parts),
            prompt_shortened=any(p.prompt_shortened for p in parts),
            parts=[p.file for p in parts], marks=[float(m) for m in joined["marks"]]))
    _keep_placement(job, index)
    return index


def _bounce(raw: Path, out: Path) -> Path:
    from galley.anim import video

    return video.bounce(raw, out)


def raw_file(take: J.Take) -> str:
    """关键帧片子的原片（没接倒放的那段），相对任务目录。"""
    return Path(take.file).with_suffix(".raw.mp4").as_posix()


def load_clip(job: J.AnimJob, clip: Path) -> J.AnimJob:
    """收下一段在别处生成的视频（任何 ComfyUI 视频节点的输出，或手上现成的片子）。同一个文件只收一次。"""
    clip = Path(clip).expanduser().resolve()
    if not clip.is_file():
        raise InputError("anim_clip_missing", f"找不到视频文件：{clip}")
    digest = files.sha256_file(clip)
    record = job.read()
    if not any(t.prompt_key == digest for t in record.takes):
        _keep_placement(job, J.add_take(job, clip, J.Take(file="", source="loaded", prompt_key=digest)))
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


# ---------------------------------------------------------------- 本机处理的几步（不花钱）
def _clear(path: Path) -> Path:
    """算法函数要求输出目录不存在（先写在旁边、核对通过才发布），重算前先删掉旧的。"""
    if path.exists():
        shutil.rmtree(path)
    return path


def _need_action(job: J.AnimJob) -> J.AnimRecord:
    record = job.read()
    if record.action is None:
        raise InputError("anim_no_action", "还没选动作：先接「动作设定」节点")
    return record


def _key_hex(value: Any) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in value))
    return str(value)


def _step_result(job: J.AnimJob, step: str) -> dict[str, Any]:
    done = job.read().steps.get(step)
    if done is None:
        raise InputError("anim_step_missing", f"还没有做「{step}」这一步")
    return done.result


def prepare(job: J.AnimJob, *, pixel_art: bool = False, segment_seconds: float = SEGMENT_SECONDS) -> J.AnimJob:
    """把原画摆上视频画布、铺抠图底色，写 prepare/input.png、prompt.txt 和对位用的 registration_job.json。
    提示词取动作扩写（或自己写）的主体、朝向和动作；载入现成视频时可以没有提示词，只用来对位。
    分段拍时另写每张关键帧（keyframe_01.png……）和每段的提示词（segment_01.txt……），每段 segment_seconds 秒。"""
    from galley.anim import prepare as prep
    from galley.anim.actions import template_for

    record = _need_action(job)
    prompt = record.prompt or {}
    assert record.action is not None
    headroom = record.action.headroom
    if headroom is None:
        headroom = template_for(record.action.action, pixel_art=pixel_art).headroom
    params: dict[str, Any] = {"action": record.action.action, "key": record.key, "pixel_art": pixel_art,
                              "subject": prompt.get("subject", ""), "facing": prompt.get("facing"),
                              "extra": prompt.get("extra"), "headroom": headroom}
    keyframe = Path(record.action.keyframe) if record.action.keyframe else None
    if keyframe is not None:
        if not keyframe.is_file():
            raise InputError("anim_keyframe_missing", f"找不到关键帧：{keyframe}")
        params["keyframe"] = files.sha256_file(keyframe)   # 没有关键帧时参数和以前一样，缓存照常认
    poses = [Path(k.image) for k in record.action.keyframes or []]
    extras = [str(s.get("extra") or "") or None for s in prompt.get("segments") or []]
    if poses:
        missing = [str(p) for p in poses if not p.is_file()]
        if missing:
            raise InputError("anim_keyframe_missing", f"找不到关键帧：{'、'.join(missing)}")
        params.update({"keyframes": [files.sha256_file(p) for p in poses], "segment_extras": extras,
                       "segment_seconds": segment_seconds})
    out, key, done = J.cached(job, PREPARE, params)
    if done is None:
        summary = prep.prepare_input(job.path(J.MASTER), _clear(out), action=record.action.action, key=record.key,
                                     pixel_art=pixel_art, subject=str(params["subject"]), headroom=headroom,
                                     facing=prompt.get("facing"), extra=prompt.get("extra") or None,
                                     keyframe=keyframe, keyframes=poses, segment_extras=extras,
                                     segment_duration=segment_seconds)
        done = {"key_color": _key_hex(summary.get("keyColor")), "warnings": summary.get("warnings", 0)}
    return J.finish(job, PREPARE, key, done)


def gates(job: J.AnimJob) -> J.AnimJob:
    """给还没初检过的每段视频做数值初检（面积、脚底、身份、缩放、出画、背景、结束姿势……），打分记进 anim.json。
    没指定接受哪段时，下游用分最高的。"""
    from galley.anim import gates as G

    if not job.path(JOB_FILE).is_file():
        raise InputError("anim_not_prepared", "还没有准备视频输入：先接「准备视频输入」节点")
    record = job.read()
    if not record.takes:
        raise InputError("anim_no_take", "这个动作还没有视频：先生成或载入一段")
    ledger = job.path(GATES, "takes.jsonl")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    for index, take in enumerate(record.takes):
        if take.gates is not None:
            continue
        report = G.judge_take(take_job_file(job, take), video=job.path(take.file), take=Path(take.file).stem,
                              takes=ledger)
        verdict = {k: report.get(k) for k in ("status", "reasons", "warnings", "failed", "warned", "score", "gates")}
        verdict["checks"] = report.get("checks", [])

        def change(r: J.AnimRecord, i: int = index, v: dict[str, Any] = verdict) -> None:
            r.takes[i].gates = v
            score = v.get("score")
            r.takes[i].score = float(score) if isinstance(score, (int, float)) else None
        job.update(change)
    record = job.read()
    return job.at(GATES, J.fingerprint(job.token, [t.gates for t in record.takes], record.accepted))


def failed_gates(job: J.AnimJob, take: int | None = None) -> list[str]:
    """这段视频初检没过（或要留意）的项换算成的修正语句库分类（area、edge、identity……），用来挑修正语句。"""
    chosen = job.accepted_take()[1] if take is None else job.read().takes[take]
    return [str(g) for g in (chosen.gates or {}).get("gates") or []]


def matte(job: J.AnimJob, *, protect: tuple[str, ...] = (), local_background: int = 0) -> J.AnimJob:
    """把接受的那段视频解成帧并软边抠图（底色用准备输入时定的那个），写 matte/。"""
    from galley.anim import clip

    index, take = job.accepted_take()
    key_color = _step_result(job, PREPARE).get("key_color", "auto")
    params = {"take": take.file, "key": key_color, "protect": list(protect), "local": local_background}
    out, key, done = J.cached(job, MATTE, params)
    if done is None:
        summary = clip.process(job.path(take.file), _clear(out), name=f"take{index + 1:02d}",
                               matte=clip.MatteOptions(key=key_color, protect_colors=protect,
                                                       local_background=local_background,
                                                       reference=job.path(J.MASTER)))
        done = {"frames": str(out / "frames-clean"), "matte": summary.get("matte"),
                "warnings": summary.get("warnings", [])}
    return J.finish(job, MATTE, key, done)


def register(job: J.AnimJob, *, lock_feet: bool | None = None, edge_touch: float = 0.0,
             padding: tuple[int, int, int, int] | None = None) -> J.AnimJob:
    """把抠好的帧对位到原画（同一个缩放、同一个锚点）；走、跑默认锁脚底。写 register/。
    edge_touch > 0 时人物碰到视频边、但贴边的部分不超过这一帧人物的这么多成时照常往下做（冒出去的被切掉）。
    padding 是成品画布在原画四周留的边（L,T,R,B 原画像素），None 用准备输入时按动作定的。人物伸出画布时
    （比如刀平伸出去）自动把那几边扩到放得下，扩了多少记在结果的 grown_padding 里：只多留透明边，不缩人。"""
    from galley.anim import register as reg

    record = _need_action(job)
    assert record.action is not None
    lock = lock_feet if lock_feet is not None else record.action.action in ("walk", "run")
    frames = Path(_step_result(job, MATTE)["frames"])
    placement = take_job_file(job, job.accepted_take()[1])
    params: dict[str, Any] = {"lock": lock, "placement": files.sha256_file(placement), "grow": True}
    if edge_touch:
        params["edge_touch"] = edge_touch
    if padding is not None:
        params["padding"] = list(padding)
    out, key, done = J.cached(job, REGISTER, params)
    if done is None:
        used = padding   # None：对位按 job 里的（特效另有默认）
        grown = False
        for _ in range(GROW_TRIES):
            options = reg.ApplyOptions(lock=("feet",) if lock else (), max_edge_share=edge_touch,
                                       action_padding=used)
            try:
                summary = reg.register_frames(placement, frames, _clear(out), options)
                break
            except reg.RegistrationQAError as e:
                if e.grown_padding is None:
                    raise
                used, grown = e.grown_padding, True
        else:
            raise InputError("anim_step_failed", f"动画处理失败：扩了 {GROW_TRIES} 次画布还是放不下（最后是 {used}）")
        final = [int(v) for v in files.read_json(out / "registration.json").get("padding") or []]
        done = {"frames": str(out / "frames"), "qa": summary.get("qa"), "warnings": summary.get("warnings", 0),
                "padding": final, "grown_padding": final if grown else None}
    return J.finish(job, REGISTER, key, done)


def finish(job: J.AnimJob, *, mode: str = "hd", target_height: int | None = None,
           colour_lock: bool = True) -> J.AnimJob:
    """后期：缩到目标高度，hd 干净的半透明边、pixel 共用调色板的像素风、hibit 每个角色一套调色板。
    颜色锁定把颜色拉回原画、压闪烁（hibit 不锁）。写 finish/。"""
    from galley.anim.finish.run import finish_clip

    if mode not in FINISH_MODES:
        raise InputError("anim_bad_finish", f"后期只能是 {' / '.join(FINISH_MODES)}")
    record = _need_action(job)
    assert record.action is not None
    height = target_height or record.target_height
    lock = colour_lock and mode != "hibit"
    frames = Path(_step_result(job, REGISTER)["frames"])
    out, key, done = J.cached(job, FINISH, {"mode": mode, "height": height, "lock": lock})
    if done is None:
        summary = finish_clip(frames, _clear(out), mode=mode, target_height=height,
                              colour_lock="rest" if lock else None, clip=record.action.id,
                              character=record.character)
        info = files.read_json(out / "finish.json")
        done = {"frames": str(out / "frames"), "size": info.get("size"), "anchor": info.get("anchor"),
                "mode": mode, "qa": summary.get("qa")}
    return J.finish(job, FINISH, key, done)


def _source_fps(job: J.AnimJob) -> str:
    from galley.anim import video

    _index, take = job.accepted_take()
    rate = video.probe(job.path(take.file)).get("fps_rational")
    return str(rate) if rate else "30/1"


def cut(job: J.AnimJob, *, seconds: float | None = None, hit: float | None = None,
        hold_ms: int = 80, frames: Sequence[int] | None = None, skip: Sequence[int] = (),
        smears: bool = True) -> J.AnimJob:
    """剪辑：循环动作挑一段首尾相接的循环；单次动作按运动量压到目标时长，打击点放在 hit 那一成（不给时自动找）。
    在后期之后的帧上做（打包时按哈希核对帧）。写 cut/selection.json。

    单次动作另外：拖影帧不播（``smears`` 时本地量出来的、看图质检报过 no-extras 的，加上 ``skip`` 手写的；
    "原片 + 倒放"的片子里倒放的同一帧一起跳），相邻两帧跳得太大时在中间补一帧（pick.fill_jumps）。
    ``frames`` 给了就只按它播（finish/frames 的帧号，平分时长），不再自动挑；和 ``skip`` 二选一。"""
    from galley.anim import loop, pick, retime

    record = _need_action(job)
    action = record.action
    assert action is not None
    if frames and skip:
        raise InputError("anim_frames_and_skip", "手动指定帧和排除帧只能二选一")
    if action.kind == "loop" and (frames or skip):
        raise InputError("anim_frames_loop", "手动指定帧、排除帧只对攻击这类只播一遍的动作有效，循环动作是自动挑的")
    frame_dir = Path(_step_result(job, FINISH)["frames"])
    fps = _source_fps(job)
    duration = seconds if seconds is not None else action.seconds
    point = hit if hit is not None else action.hit
    _index, take = job.accepted_take()
    bounced = take.bounced
    if bounced and point is None:
        point = KEYFRAME_HIT
    params: dict[str, Any] = {"fps": fps, "seconds": duration, "hit": point, "hold": hold_ms}
    if bounced:
        params["bounced"] = True
    shares = action.shares() if take.marks else None
    if shares:   # 分段拍、写了 share：中间几张关键帧钉在出手时长的对应位置
        params["shares"] = {"marks": take.marks, "shares": shares}
    if action.kind != "loop":   # 改了取帧的办法：旧的剪法一律重算一次
        params["pick"] = {"v": 1, "frames": list(frames or []), "skip": sorted(set(skip)), "smears": smears,
                          "qc": sorted(take.smears) if smears else []}
    out, key, done = J.cached(job, CUT, params)
    if done is None:
        _clear(out)
        if action.kind == "loop":
            kind, state = LOOP_KINDS[action.action]
            summary = loop.select(frame_dir, out, fps=fps, kind=kind, state=state)
            done = {"kind": "loop", "confidence": summary.get("confidence"), "frames": summary.get("frames")}
        else:
            paths = sorted(frame_dir.glob("*.png"))
            count = len(paths)
            ms = round(duration * 1000)
            if frames:
                done = _cut_frames(frame_dir, out, list(frames), fps=fps, ms=ms, count=count, bounced=bounced)
            else:
                found = pick.smear_frames(paths) if smears else []
                chosen = set(skip) | {f["frame"] for f in found} | (set(take.smears) if smears else set())
                if bounced:
                    chosen = pick.mirrored(chosen, count)
                drop = tuple(sorted(i for i in chosen if 0 <= i < count))
                summary = retime.retime_oneshot(frame_dir, out, fps=fps, frame_range=(0, count), duration=ms,
                                                output_fps=OUTPUT_FPS, skip=drop, fill_jumps=True)
                contact = (summary.get("suggestedContact") or files.read_json(out / "selection.json").get(
                    "suggestedContact") or {})
                if bounced:   # 关键帧片子是"原片 + 倒放"，打击的那一下就在正中，不用猜
                    contact = {"sourceIndex": count // 2}
                if point is not None and contact.get("sourceIndex") is not None:
                    shutil.rmtree(out)
                    hit_at = int(contact["sourceIndex"])
                    keys = [f"hit={hit_at}@{point}+{hold_ms}",
                            *share_keys(take.marks, shares or [], count=count, point=point, hit=hit_at)]
                    drop = tuple(i for i in drop if i not in {int(k.split("=")[1].split("@")[0]) for k in keys})
                    summary = retime.retime_oneshot(
                        frame_dir, out, fps=fps, frame_range=(0, count), duration=ms, output_fps=OUTPUT_FPS,
                        keys=keys, skip=drop, fill_jumps=True)
                auto = summary.get("auto") or {}
                done = {"kind": "oneshot", "frames": summary.get("frames"), "duration_ms": summary.get("durationMs"),
                        "impact_ms": summary.get("impactMs"), "skipped": auto.get("skipped", []),
                        "smears": found, "filled": auto.get("filled", [])}
            done["source_indices"] = files.read_json(out / "selection.json").get("sourceIndices")
        done["selection"] = str(out / "selection.json")
    return J.finish(job, CUT, key, done)


def share_keys(marks: Sequence[float], shares: Sequence[float], *, count: int, point: float,
               hit: int) -> list[str]:
    """分段拍、清单写了 share 时，中间几张关键帧（最后一张是打击点，另算）钉在出手时长的哪里：
    第 k 张落在 打击点的位置 × 前 k 段的 share 之和。marks 是每张关键帧在整段视频里的第几成。"""
    keys: list[str] = []
    total = 0.0
    last_source = 0
    for index, (mark, share) in enumerate(zip(marks[:-1], shares[:-1], strict=False)):
        total += share
        source = min(count - 1, round(mark * count))
        at = round(point * total, 4)
        if not 0 < at < point or not last_source < source < hit:
            continue
        keys.append(f"key{index + 1}={source}@{at}")
        last_source = source
    return keys


def segment_of(source: int, marks: Sequence[float], count: int) -> int:
    """接好的视频里第 source 帧属于第几段（从 0 数）；倒放的那一半按镜像算。"""
    if not marks:
        return 0
    forward = round(marks[-1] * count)
    if source > forward:   # 倒放回去的那一半：和正放里对称的那一帧同一段
        source = max(0, 2 * forward - source)
    for index, mark in enumerate(marks):
        if source <= round(mark * count):
            return index
    return len(marks) - 1


def _cut_frames(frame_dir: Path, out: Path, frames: list[int], *, fps: str, ms: int, count: int,
                bounced: bool) -> dict[str, Any]:
    """按手写的帧号剪：每帧一样长，总长 ms；"原片 + 倒放"的片子里正中那帧在里面时记成打击点。"""
    from galley.anim import retime

    bad = [i for i in frames if not 0 <= i < count]
    if bad:
        raise InputError("anim_bad_frames", f"帧号 {bad[:5]} 不在 0–{count - 1} 里（finish/frames 的编号）")
    if len(frames) < 2:
        raise InputError("anim_bad_frames", "手动指定帧至少要两帧")
    middle = count // 2 if bounced and count // 2 in frames else None
    summary = retime.retime(frame_dir, out, fps=fps, options=retime.RetimeOptions(
        kind="other", spans=",".join(str(i) for i in frames), duration=ms, impact_source=middle, policy="oneshot"))
    return {"kind": "oneshot", "frames": summary.get("frames"), "duration_ms": summary.get("durationMs"),
            "impact_ms": summary.get("impactMs"), "manual": True}


_FRAME_NO = re.compile(r"第\s*(\d+)\s*(?:[–—\-~至到]\s*(\d+)\s*)?帧")
SMEAR_CLAUSES = ("no-extras",)


def qc_smears(qc: dict[str, Any] | None, sources: Sequence[int]) -> set[int]:
    """看图质检报了多余东西（no-extras：刀光、拖影）的那几帧，换成源帧号。质检说的"第 N 帧"是接触表上的
    第 N 格（从 1 数），也就是这次剪法的第 N 帧。"""
    found: set[int] = set()
    for issue in (qc or {}).get("issues") or []:
        if issue.get("clause") not in SMEAR_CLAUSES:
            continue
        for a, b in _FRAME_NO.findall(str(issue.get("text") or "")):
            for n in range(int(a), int(b or a) + 1):
                if 1 <= n <= len(sources):
                    found.add(int(sources[n - 1]))
    return found


def _selected_sources(job: J.AnimJob) -> list[int]:
    selection = files.read_json(Path(_step_result(job, CUT)["selection"]))
    return [int(i) for i in selection.get("sourceIndices") or []]


def _selected_frames(job: J.AnimJob) -> list[Path]:
    frames = Path(_step_result(job, FINISH)["frames"])
    selection = files.read_json(Path(_step_result(job, CUT)["selection"]))
    # sourceFiles 只列 [start, endExclusive) 里的帧（挑循环时不从 0 开始），sourceIndices 是全片的帧号
    names = [str(n) for n in selection.get("sourceFiles") or []]
    start = int(selection.get("start") or 0)
    return [frames / names[int(i) - start] for i in selection.get("sourceIndices") or []]


def _cell_segments(job: J.AnimJob, take: J.Take) -> list[tuple[int, bool]]:
    """分段拍接成的视频：接触表上每一格（按顺序）属于第几段、是不是倒放回去的那一半。不是分段拍的给空列表。"""
    if not take.marks:
        return []
    count = len(list(Path(_step_result(job, FINISH)["frames"]).glob("*.png")))
    forward = round(take.marks[-1] * count)
    return [(segment_of(i, take.marks, count), take.bounced and i > forward) for i in _selected_sources(job)]


def segment_qc_brief(action: AnimAction, brief: str, cells: list[tuple[int, bool]], *, bounced: bool) -> str:
    """分段拍时交给看图质检的描述：每段在接触表的第几格、这一段只该做什么，接缝在哪几格之间。"""
    poses = action.keyframes or []
    lines = [brief, f"这段动画是分 {len(poses)} 段拍、再接起来的。接触表里："]
    seams: list[str] = []
    for index, pose in enumerate(poses):
        own = [n for n, (seg, back) in enumerate(cells, 1) if seg == index and not back]
        where = f"第 {own[0]}–{own[-1]} 格" if own else "（这一段没有选到帧）"
        lines.append(f"- 第 {index + 1} 段（{where}）只做这一步：{pose.brief}。只按这一步检查这几格。")
        if own and index + 1 < len(poses):
            seams.append(f"第 {own[-1]} 格和第 {own[-1] + 1} 格之间")
    back = [n for n, (_seg, flag) in enumerate(cells, 1) if flag]
    if bounced and back:
        lines.append(f"- 第 {back[0]} 格以后是整段倒放、回到原画姿势，这是回收，不算连做两遍。")
    if seams:
        lines.append(f"- 接缝在{'、'.join(seams)}：单独看一眼有没有跳（人物位置、大小、颜色突然变，姿势一下跳一大步），"
                     "有就报出来、写清楚是哪两格。")
    return "\n".join(lines)


def issue_segments(text: str, cells: list[tuple[int, bool]]) -> list[int]:
    """看图质检的一条问题说的是第几段（从 1 数）：按它写的"第 N 帧 / 第 N 格"换算。"""
    found: set[int] = set()
    for a, b in _CELL_NO.findall(text):
        for n in range(int(a), int(b or a) + 1):
            if 1 <= n <= len(cells):
                found.add(cells[n - 1][0] + 1)
    return sorted(found)


_CELL_NO = re.compile(r"第\s*(\d+)\s*(?:[–—\-~至到和]\s*(?:第\s*)?(\d+)\s*)?[帧格]")


def contact_sheet(paths: list[Path], out: Path, *, columns: int = 8, cell: int = 160,
                  background: tuple[int, int, int] = (128, 128, 128)) -> Path:
    """把选中的帧按顺序排成一张接触表（灰底，等大的格子），给人看、也给看图质检看。"""
    rows = max(1, -(-len(paths) // columns))
    sheet = Image.new("RGB", (cell * min(columns, max(1, len(paths))), cell * rows), background)
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            frame = im.convert("RGBA")
        frame.thumbnail((cell - 8, cell - 8))
        x = (i % columns) * cell + (cell - frame.width) // 2
        y = (i // columns) * cell + (cell - frame.height) // 2
        sheet.paste(frame, (x, y), frame)
    sheet.save(out)
    return out


def review(job: J.AnimJob, *, router: ChatRouter | None = None, style: StyleCard | None = None,
           profile: str = "vision", tag: str = "") -> J.AnimJob:
    """审阅用的东西：接触表、按剪好的节奏播三遍的预览动图；给了 router 时再让看图模型对照原画列问题
    （人物走样、转身、兵器变形……，每条带修正语句 id）。写 review/。"""
    from galley.anim import loop
    from galley.prompting.motion import qc_anim

    record = _need_action(job)
    action = record.action
    assert action is not None
    out, key, done = J.cached(job, REVIEW, {"qc": router is not None, "profile": profile})
    if done is None:
        J.fresh_dir(out)
        sheet = contact_sheet(_selected_frames(job), out / "sheet.png")
        loop.loop_preview_gif(Path(_step_result(job, FINISH)["frames"]), Path(_step_result(job, CUT)["selection"]),
                              out / "preview.gif", passes=3 if action.kind == "loop" else 1)
        done = {"sheet": str(sheet), "preview": str(out / "preview.gif"), "qc": None}
        if router is not None:
            brief = str((record.prompt or {}).get("brief") or action.brief)
            _index, take = job.accepted_take()
            cells = _cell_segments(job, take)
            if cells:
                brief = segment_qc_brief(action, brief, cells, bounced=take.bounced)
            with Image.open(job.path(J.MASTER)) as m, Image.open(sheet) as s:
                result = qc_anim(router, m.convert("RGBA"), s.convert("RGB"), action=action.action,
                                 action_note=action_note(action.action), brief=brief, style=style,
                                 tag=tag or "anim/review", profile=profile)
            done["qc"] = result.model_dump()
            if cells:
                for issue in done["qc"]["issues"]:
                    issue["segments"] = issue_segments(str(issue.get("text") or ""), cells)
    index, _take = job.accepted_take()
    if router is not None:   # 不看图时保留这段视频上次的质检结果
        found = qc_smears(done.get("qc") if done else None, _selected_sources(job))

        def change(r: J.AnimRecord) -> None:
            r.takes[index].qc = done.get("qc") if done else None
            r.takes[index].smears = sorted(set(r.takes[index].smears) | found)
        job.update(change)
    return J.finish(job, REVIEW, key, done)


# 底色残留检查改了量法（2026-12-14 起对照原画的颜色）时加一，已有的包下次 final 重新打。
RESIDUE_VERSION = 2


def export(job: J.AnimJob, *, formats: tuple[str, ...] = ("png", "webm"), godot: bool = False,
           name: str = "", allow_key_residue: bool = False) -> J.AnimJob:
    """打包：PNG 图集、WebM、animation.json（3.0），解码校验通过才算数；godot 时另出 Godot 的 SpriteFrames。
    写 package/（和 godot/）。

    底色残留检查拿原画的颜色对照（外圈里原画本来就有的颜色不算溢色）；``allow_key_residue`` 是看过成品后
    放行，记进包的 QA 和 provenance。"""
    from galley.anim import export as ex
    from galley.anim.export_godot import export_godot

    record = _need_action(job)
    action = record.action
    assert action is not None
    fin = _step_result(job, FINISH)
    label = name or f"{record.character}-{action.id}"
    master = job.path(J.MASTER)
    design = master if master.is_file() else None
    params = {"formats": list(formats), "godot": godot, "name": label, "residue": RESIDUE_VERSION,
              "allow_key_residue": allow_key_residue}
    out, key, done = J.cached(job, PACKAGE, params)
    if done is None:
        options = ex.PackageOptions.create(
            Path(fin["frames"]), _clear(out), name=label, formats=",".join(formats),
            loop=action.kind == "loop", terminal=action.kind == "hold",
            selection=Path(_step_result(job, CUT)["selection"]), source_size=fin.get("size"),
            source_anchor=fin.get("anchor"), key=_step_result(job, PREPARE).get("key_color", "auto"),
            allow_key_residue=allow_key_residue, design=design, pixel_art=fin.get("mode") in ("pixel", "hibit"))
        summary = ex.package(options)
        checked = ex.verify(out) if "webm" in formats else None
        done = {"package": str(out), "manifest": str(out / "animation.json"), "frames": summary.get("frameCount"),
                "duration_ms": summary.get("durationMs"), "verified": checked is not None, "godot": None,
                "allow_key_residue": allow_key_residue}
        if godot:
            target = _clear(job.path("godot"))
            export_godot([out], target, name=label, default=label)
            done["godot"] = str(target)
    return J.finish(job, PACKAGE, key, done)


# ---------------------------------------------------------------- 同一个角色的几个动作放在一起看
CAST = "_cast"


def _rest_frame(job: J.AnimJob) -> Path | None:
    done = job.read().steps.get(FINISH)
    if done is None:
        return None
    frames = sorted(Path(done.result["frames"]).glob("*.png"))
    return frames[0] if frames else None


def cast_strip(frames: list[tuple[str, Path]], out: Path, *, gap: int = 16,
               background: tuple[int, int, int] = (128, 128, 128)) -> Path:
    """几个动作的第一帧按原大小并排、脚底对齐：一眼看出各动作的人物是不是一样大、颜色是不是一样。"""
    images = []
    for _name, path in frames:
        with Image.open(path) as im:
            images.append(im.convert("RGBA"))
    width = sum(frame.width for frame in images) + gap * (len(images) + 1)
    height = max(frame.height for frame in images) + gap * 2
    strip = Image.new("RGB", (width, height), background)
    x = gap
    for frame in images:
        strip.paste(frame, (x, height - gap - frame.height), frame)
        x += frame.width + gap
    strip.save(out)
    return out


def cast_check(jobs: list[J.AnimJob]) -> dict[str, Any]:
    """同一个角色的几个动作：用它们的对位结果写一份角色档案（共用的原画、缩放、抠图参数），再拿档案逐个核对
    （缩放差太多、静止时脚底不在同一条线上会报出来），并把各动作的第一帧并排成一张图。
    还没做到对位的动作列在 skipped 里。结果写在 <角色>/_cast/。"""
    from galley.anim import register as reg

    if not jobs:
        raise InputError("anim_no_jobs", "至少接一个动作")
    records = [job.read() for job in jobs]
    names = {r.character for r in records}
    if len(names) != 1:
        raise InputError("anim_mixed_cast", f"只能放同一个角色的动作，现在有：{'、'.join(sorted(names))}")
    character = names.pop()
    ready: list[tuple[str, J.AnimJob]] = []
    skipped: list[str] = []
    seen: set[Path] = set()
    for job, record in zip(jobs, records, strict=True):
        label = record.action.id if record.action else job.dir.name
        if job.dir in seen:
            continue
        seen.add(job.dir)
        if REGISTER in record.steps and job.path(REGISTER, "registration.json").is_file():
            ready.append((label, job))
        else:
            skipped.append(label)
    if not ready:
        raise InputError("anim_cast_empty", "这些动作都还没做到对位，没法放在一起比")
    out = _clear(jobs[0].dir.parent / CAST)
    out.mkdir(parents=True)
    registrations = [job.path(REGISTER, "registration.json") for _label, job in ready]
    # 头顶留空不同的动作（攻击留、走路不留）摆上视频画布时缩放本来就不同；对位后都回到原画的像素，成品一样大，
    # 所以这时不按缩放核对，只核对原画、对位点和脚底线。
    rooms = {float(files.read_json(job.path(JOB_FILE)).get("headroom") or 0.0) for _label, job in ready}
    tolerance = 1.0 if len(rooms) > 1 else reg.DEFAULT_SCALE_TOLERANCE
    profile = out / "profile.json"
    written = reg.write_profile(registrations, character, profile, scale_tolerance=tolerance)
    try:
        checked = reg.validate_profile(profile, registrations, scale_tolerance=tolerance)
    except reg.ProfileValidationError as e:
        checked = e.summary
    rest = [(label, frame) for label, job in ready if (frame := _rest_frame(job)) is not None]
    strip = cast_strip(rest, out / "lineup.png") if rest else None
    report = {"character": character, "status": checked.get("status"), "actions": [label for label, _j in ready],
              "skipped": skipped, "profile": str(profile), "lineup": str(strip) if strip else None,
              "foot_range": written.get("nativeFootBottomRange"), "results": checked.get("results", [])}
    files.write_json(out / "cast.json", report, no_clobber=False)
    return report
