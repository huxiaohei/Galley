"""动画任务：一个角色的一个动作是一个任务目录，节点之间传的是它的句柄（GALLEY_ANIM），不传图像。

    <输出目录>/<角色>/<动作 id>/
      anim.json            任务记录：原画、动作、提示词、每段视频、每一步的参数和结果、费用
      master.png           原画（定稿图的副本）
      input.png prompt.txt 准备好的视频输入
      takes/take_01.mp4 …  每段视频；重拍是往这里加，不另开目录
      parts/seg1_01.mp4 …  分段拍时每一段单独生成的片子；接好（再接上倒放）的那段才进 takes/
      matte/ register/ finish/ cut/ review/ package/   各步骤的输出，一步一个子目录

每一步把"参数 + 上游那一步的结果"算成指纹记在 anim.json 的 steps 里，指纹没变、输出还在就不重算，
所以反复调抠图、剪辑、后期都不用重新生成视频。为什么不传图像：一段视频上百帧，
ComfyUI 的 IMAGE 也装不下预乘透明度、锚点和抠图档案这些东西。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from galley.anim.briefs import AnimAction
from galley.core import files
from galley.core.errors import InputError
from galley.core.records import read_record, record_path

RECORD = "anim.json"
MASTER = "master.png"
TAKES = "takes"
PARTS = "parts"
MASTER_DIR = "_master"
VERSION = 1


class Take(BaseModel):
    """一段视频：自己生成的，或从外面载入的。"""

    model_config = ConfigDict(extra="allow")
    file: str                         # 相对任务目录，如 takes/take_01.mp4
    source: str = "generated"         # generated / loaded
    prompt_key: str = ""              # 生成这段时提示词和参数的指纹，同样的请求不重复花钱
    model: str = ""
    seconds: float = 0.0
    cost: float = 0.0
    last_frame_used: bool | None = None
    keyframe: str = ""                # 拿关键帧当尾帧拍的：关键帧（摆上视频画布后）的 sha256
    prompt_shortened: bool = False    # 模型的提示词有长度上限，发的是压缩过的那版（prepare.shorten_prompt）
    bounced: bool = False             # 单次动作的关键帧片子：文件是"原片 + 倒放"，打击点在正中；原片在 *.raw.mp4
    gates: dict[str, Any] | None = None   # 初检报告
    score: float | None = None
    qc: dict[str, Any] | None = None       # 看图质检
    smears: list[int] = Field(default_factory=list)   # 看图质检报过 no-extras 的源帧（剪辑时跳过，累计不清）
    parts: list[str] = Field(default_factory=list)    # 分段拍接成的：用了哪几段片子（parts/ 下，按段的顺序）
    marks: list[float] = Field(default_factory=list)  # 分段拍接成的：每张关键帧落在整段视频的第几成（按帧数算）


class Part(BaseModel):
    """分段拍时单独生成的一段片子（从上一张关键帧动到这一张）。钱记在这里，接成的 Take 不再记。"""

    model_config = ConfigDict(extra="allow")
    segment: int                      # 第几段，从 0 数
    file: str                         # 相对任务目录，如 parts/seg1_01.mp4
    prompt_key: str = ""
    model: str = ""
    seconds: float = 0.0
    cost: float = 0.0
    last_frame_used: bool | None = None
    prompt_shortened: bool = False


class Step(BaseModel):
    key: str
    at: str
    result: dict[str, Any] = Field(default_factory=dict)


class AnimRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    version: int = VERSION
    character: str
    master_source: str = ""           # 定稿图原来的位置
    master_sha256: str = ""
    master_brief: str = ""            # 定稿图 .json 里的出图描述，交给动作扩写
    key: str = "auto"
    target_height: int = 256
    action: AnimAction | None = None
    prompt: dict[str, Any] | None = None   # 动作扩写的结果：subject、facing、motion、extra、text
    takes: list[Take] = Field(default_factory=list)
    parts: list[Part] = Field(default_factory=list)   # 分段拍的每段片子
    accepted: int | None = None       # 接受的是第几段（从 0 数）
    steps: dict[str, Step] = Field(default_factory=dict)
    cost: float = 0.0


@dataclass(frozen=True)
class AnimJob:
    """任务句柄：目录加上"现在走到哪一步"。节点之间传它，ComfyUI 按它判断要不要重跑下游。"""

    dir: Path
    stage: str = "master"
    token: str = ""   # 上一步结果的指纹：上游重算了，它就变，下游据此失效

    @property
    def record_file(self) -> Path:
        return self.dir / RECORD

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def read(self) -> AnimRecord:
        try:
            return AnimRecord.model_validate(files.read_json(self.record_file))
        except FileNotFoundError as e:
            raise InputError("anim_missing", f"找不到动画任务记录：{self.record_file}") from e

    def write(self, record: AnimRecord) -> None:
        files.write_json(self.record_file, record.model_dump(mode="json"), no_clobber=False)

    def update(self, change: Callable[[AnimRecord], None]) -> AnimRecord:
        with files.file_lock(self.dir / ".anim.lock"):
            record = self.read()
            change(record)
            self.write(record)
        return record

    def at(self, stage: str, token: str) -> AnimJob:
        return AnimJob(self.dir, stage, token)

    def take_path(self, index: int) -> Path:
        return self.path(self.read().takes[index].file)

    def accepted_take(self) -> tuple[int, Take]:
        record = self.read()
        if not record.takes:
            raise InputError("anim_no_take", "这个动作还没有视频：先生成或载入一段")
        index = record.accepted if record.accepted is not None else best_take(record.takes)
        return index, record.takes[index]


def fingerprint(*parts: Any) -> str:
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def best_take(takes: list[Take]) -> int:
    """没指定接受哪段时用哪段：初检通过的里分最高的，都没分就用最后一段。"""
    scored = [(t.score if t.score is not None else -1.0, i) for i, t in enumerate(takes)]
    return max(scored)[1] if scored else 0


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_job(folder: Path) -> AnimJob:
    folder = Path(folder).expanduser().resolve()
    job = AnimJob(folder)
    record = job.read()
    return job.at("master", record.master_sha256)


def create(master: Path, out_root: Path, *, character: str = "", key: str = "auto",
           target_height: int = 256) -> AnimJob:
    """按定稿图建（或打开）这个角色的原画目录 <输出目录>/<角色>/_master，动作的目录由 for_action 在旁边建。"""
    master = Path(master).expanduser().resolve()
    if not master.is_file():
        raise InputError("anim_master_missing", f"找不到原画：{master}")
    side = record_path(master)
    meta = read_record(master) if side.is_file() else {}
    name = character or str(meta.get("item") or "") or master.stem
    record = AnimRecord(character=name, master_source=str(master), master_sha256=files.sha256_file(master),
                        master_brief=str(meta.get("brief") or ""), key=key, target_height=target_height)
    folder = Path(out_root).expanduser().resolve() / name / MASTER_DIR
    return _adopt(folder, master, record)


def for_action(job: AnimJob, action: AnimAction) -> AnimJob:
    """在原画目录旁边建（或打开）这个动作的任务目录 <角色>/<动作 id>。同一个动作总是同一个目录，
    已有的视频和结果都保留；原画换了（内容不同）时，旧的挪进 _old/ 不再沿用。"""
    base = job.read()
    target = job.dir.parent / action.id
    folder = job.dir if job.dir.name == action.id else target
    adopted = _adopt(folder, job.path(MASTER), base.model_copy(update={
        "action": None, "prompt": None, "takes": [], "parts": [], "accepted": None, "steps": {}, "cost": 0.0}))

    def change(record: AnimRecord) -> None:
        if record.action != action:
            record.action, record.prompt, record.accepted = action, None, None
    adopted.update(change)
    return adopted.at("action", fingerprint(adopted.token, action.model_dump()))


def _adopt(folder: Path, master: Path, fresh: AnimRecord) -> AnimJob:
    folder.mkdir(parents=True, exist_ok=True)
    job = AnimJob(folder)
    old = job.read() if job.record_file.is_file() else None
    if old is not None and old.master_sha256 == fresh.master_sha256:
        old.key, old.target_height = fresh.key, fresh.target_height
        record = old
    else:
        if old is not None:   # 换了原画：旧视频和结果挪开，免得和新原画混在一起
            _retire(folder, old)
        if master.resolve() != (folder / MASTER).resolve():
            shutil.copyfile(master, folder / MASTER)
        record = fresh
    job.write(record)
    return job.at("master", fingerprint(record.master_sha256, record.key, record.target_height))


def _retire(folder: Path, old: AnimRecord) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    attic = folder / "_old" / stamp
    for child in folder.iterdir():
        if child.name in {"_old", RECORD, ".anim.lock"}:
            continue
        attic.mkdir(parents=True, exist_ok=True)
        shutil.move(str(child), attic / child.name)
    attic.mkdir(parents=True, exist_ok=True)
    files.write_json(attic / RECORD, old.model_dump(mode="json"), no_clobber=False)


def cached(job: AnimJob, step: str, params: dict[str, Any]) -> tuple[Path, str, dict[str, Any] | None]:
    """这一步的输出目录、指纹、上次的结果（指纹对得上且输出还在时，否则 None）。"""
    key = fingerprint(job.token, step, params)
    out = job.path(step)
    done = job.read().steps.get(step)
    if done is not None and done.key == key and out.exists():
        return out, key, done.result
    return out, key, None


def finish(job: AnimJob, step: str, key: str, result: dict[str, Any]) -> AnimJob:
    def change(record: AnimRecord) -> None:
        record.steps[step] = Step(key=key, at=_now(), result=result)
    job.update(change)
    return job.at(step, key)


def fresh_dir(path: Path) -> Path:
    """清空并重建一个步骤的输出目录。"""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def add_take(job: AnimJob, video: Path, take: Take) -> int:
    """把一段视频收进 takes/，返回它是第几段（从 0 数）。"""
    def change(record: AnimRecord) -> None:
        number = len(record.takes) + 1
        target = job.path(TAKES, f"take_{number:02d}{video.suffix.lower() or '.mp4'}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if video.resolve() != target.resolve():
            shutil.copyfile(video, target)
        take.file = target.relative_to(job.dir).as_posix()
        record.takes.append(take)
        record.cost = round(record.cost + take.cost, 6)
    record = job.update(change)
    return len(record.takes) - 1


def add_part(job: AnimJob, video: Path, part: Part) -> int:
    """把分段拍的一段片子收进 parts/（seg<段>_<第几次>），费用记进这个动作，返回它在 parts 里的序号。"""
    def change(record: AnimRecord) -> None:
        number = sum(1 for p in record.parts if p.segment == part.segment) + 1
        target = job.path(PARTS, f"seg{part.segment + 1}_{number:02d}{video.suffix.lower() or '.mp4'}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if video.resolve() != target.resolve():
            shutil.copyfile(video, target)
        part.file = target.relative_to(job.dir).as_posix()
        record.parts.append(part)
        record.cost = round(record.cost + part.cost, 6)
    record = job.update(change)
    return len(record.parts) - 1
