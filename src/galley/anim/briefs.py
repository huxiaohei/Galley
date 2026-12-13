"""动作清单：一个角色一份，列出要做的动作，和出图的描述清单是一个意思。

    character: hj_boss_guanhai
    master: masters/hj_boss_guanhai.png   # 定稿图，相对清单所在的文件夹；旁边的 .json 一起读
    key: auto                             # 抠图底色：auto，或写成 #ff00ff 这样的颜色
    target_height: 256                    # 后期高度（像素）
    finish: hd                            # 可选：hd / pixel / hibit
    actions:
      - id: attack
        action: attack                    # 动作类型，见 ACTION_KINDS
        brief: 双手举刀从右上方劈向左下方
        duration: 0.7                     # 可选：成品时长（秒），默认取动作类型的值
        hit: 0.4                          # 可选：打击点在第几成的位置（只对单次动作有意义）
        headroom: 0.5                     # 可选：给视频的输入图里头顶上方空出人物身高的几成
                                          #（默认 attack、cast、victory 0.4，其余 0）
        model: kling-video-o1             # 可选：这个动作用哪个视频模型（模型组名、provider:model，
                                          # 或 video_models 里声明过的模型名），默认用模型组 video
        keyframe: keys/guanyu-strike.png  # 可选：关键帧（"砍到位"那一下的图，和原画同样大小、透明底），
                                          # 拿它当视频的最后一帧；单次动作再把视频倒放接在后面当回收
        keyframes:                        # 可选，和 keyframe 二选一：几张关键帧按顺序分段拍，再接起来
          - image: keys/guanyu-windup.png #   第一段：原画 → 这一张；第二段：这一张 → 下一张……
            brief: 双手把刀向后上方抡起   #   这一段做什么
            share: 0.6                    #   可选：这一段占出手（原画到最后一张）时长的几成
          - image: keys/guanyu-strike.png
            brief: 弓步劈到右前方
            hit: true                     #   可选：打击点；现在只能是最后一张（不写也是它）

清单在提交之前就校验：id 不重复、动作类型认得、时长和打击点在范围内。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from galley.core.errors import InputError

# 动作类型 → 剪辑方式。loop 挑一段首尾相接的循环；oneshot 调节奏、只播一遍；
# hold 播一遍后停在最后的姿势（胜利、倒地）。名字和上游 prepare 的动作模板一一对应。
ACTION_KINDS: dict[str, Literal["loop", "oneshot", "hold"]] = {
    "idle": "loop", "walk": "loop", "run": "loop",
    "attack": "oneshot", "cast": "oneshot", "guard": "oneshot", "hurt": "oneshot",
    "victory": "hold", "defeat": "hold",
}
# 没写 duration 时成品的时长（秒）：上游各动作的经验值，循环动作取一个周期附近
DEFAULT_SECONDS = {"idle": 2.6, "walk": 0.8, "run": 0.5, "attack": 0.7, "cast": 1.2, "guard": 1.0,
                   "hurt": 0.5, "victory": 1.2, "defeat": 1.2}
FINISHES = ("hd", "pixel", "hibit")
MIN_SECONDS, MAX_SECONDS = 0.2, 6.0
MAX_HEADROOM = 1.5
MAX_KEYFRAMES = 4
_ID = re.compile(r"^[\w\-.]+$")
_COLOUR = re.compile(r"^#[0-9a-fA-F]{6}$")


class KeyPose(BaseModel):
    """分段拍时的一张关键帧：这一段从上一张（第一段是原画）动到这一张。"""

    model_config = ConfigDict(extra="forbid")
    image: str = Field(min_length=1)  # 读清单时换成绝对路径
    brief: str = Field(min_length=1)  # 这一段做什么
    share: float | None = Field(default=None, gt=0, lt=1)   # 这一段占出手时长的几成
    hit: bool = False


class AnimAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    action: str
    brief: str = Field(min_length=1)
    duration: float | None = Field(default=None, ge=MIN_SECONDS, le=MAX_SECONDS)
    hit: float | None = Field(default=None, gt=0, lt=1)
    headroom: float | None = Field(default=None, ge=0, le=MAX_HEADROOM)
    model: str | None = None
    keyframe: str | None = None       # 读清单时换成绝对路径
    keyframes: list[KeyPose] | None = None   # 分段拍，和 keyframe 二选一

    @model_validator(mode="after")
    def _keyframe_kind(self) -> AnimAction:
        if (self.keyframe is not None or self.keyframes) and ACTION_KINDS[self.action] == "loop":
            raise ValueError("循环动作（idle、walk、run）不能写 keyframe / keyframes："
                             "关键帧只用于单次动作和停在新姿势的动作")
        if self.keyframes is not None:
            if self.keyframe is not None:
                raise ValueError("keyframe 和 keyframes 只能写一个（只有一张时两种写法一样）")
            if not 1 <= len(self.keyframes) <= MAX_KEYFRAMES:
                raise ValueError(f"keyframes 写 1 到 {MAX_KEYFRAMES} 张")
            if any(k.hit for k in self.keyframes[:-1]):
                raise ValueError("hit 现在只能标在最后一张关键帧上（倒放回收时打击点在正中）")
            given = sum(k.share or 0.0 for k in self.keyframes)
            if given > 1 + 1e-9:
                raise ValueError("keyframes 的 share 加起来不能超过 1")
            if given >= 1 - 1e-9 and any(k.share is None for k in self.keyframes):
                raise ValueError("keyframes 写了的 share 已经加到 1，没写 share 的段分不到时长")
        if self.model is not None and not self.model.strip():
            self.model = None
        return self

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not _ID.match(value):
            raise ValueError("id 只能用字母、数字、汉字和 _ - .")
        return value

    @field_validator("action")
    @classmethod
    def _action(cls, value: str) -> str:
        if value not in ACTION_KINDS:
            raise ValueError(f"动作类型只能是 {' / '.join(ACTION_KINDS)}")
        return value

    @property
    def kind(self) -> Literal["loop", "oneshot", "hold"]:
        return ACTION_KINDS[self.action]

    @property
    def seconds(self) -> float:
        return self.duration if self.duration is not None else DEFAULT_SECONDS[self.action]

    @property
    def segments(self) -> int:
        """分段拍几段（没写 keyframes 时 0）。"""
        return len(self.keyframes or [])

    def shares(self) -> list[float] | None:
        """每段占出手时长的几成；一张都没写 share 时 None（按运动量自动分），写了一部分时剩下的平分。"""
        poses = self.keyframes or []
        if not any(k.share for k in poses):
            return None
        given = sum(k.share or 0.0 for k in poses)
        rest = [k for k in poses if not k.share]
        each = (1.0 - given) / len(rest) if rest else 0.0
        return [k.share or each for k in poses]


class AnimBriefs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    character: str = Field(min_length=1)
    master: str = Field(min_length=1)
    key: str = "auto"
    target_height: int = Field(default=256, ge=16, le=2048)
    finish: Literal["hd", "pixel", "hibit"] = "hd"
    actions: list[AnimAction] = Field(min_length=1)
    folder: Path = Field(default=Path("."), exclude=True)  # 清单所在的文件夹，相对路径从这里算

    @field_validator("key")
    @classmethod
    def _key(cls, value: str) -> str:
        if value != "auto" and not _COLOUR.match(value):
            raise ValueError("key 写 auto，或者 #ff00ff 这样的颜色")
        return value.lower()

    @model_validator(mode="after")
    def _unique(self) -> AnimBriefs:
        seen: set[str] = set()
        for a in self.actions:
            if a.id in seen:
                raise ValueError(f"动作 id 重复：{a.id}")
            seen.add(a.id)
            if a.keyframe:   # 关键帧和原画一样，相对清单所在的文件夹
                a.keyframe = self._resolve(a.keyframe)
            for pose in a.keyframes or []:
                pose.image = self._resolve(pose.image)
        return self

    def _resolve(self, text: str) -> str:
        path = Path(text).expanduser()
        return str(path if path.is_absolute() else (self.folder / path).resolve())

    def master_path(self) -> Path:
        path = Path(self.master).expanduser()
        return path if path.is_absolute() else (self.folder / path).resolve()

    def get(self, item: str) -> AnimAction:
        for a in self.actions:
            if a.id == item:
                return a
        raise InputError("unknown_item", f"动作清单里没有 {item}", {"available": [a.id for a in self.actions]})


def parse_anim_briefs(text: str, *, folder: Path, where: str = "拖入的内容") -> AnimBriefs:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise InputError("bad_briefs", f"动作清单不是合法的 YAML: {where}（{e}）") from e
    if not isinstance(data, dict) or "actions" not in data:
        raise InputError("bad_briefs", f"这不是一份动作清单: {where}（需要 character、master 和 actions）")
    try:
        return AnimBriefs.model_validate({**data, "folder": folder})
    except ValidationError as e:
        first = e.errors()[0]
        place = ".".join(str(p) for p in first["loc"])
        raise InputError("bad_briefs", f"动作清单格式不对: {where}（{place}：{first['msg']}）") from e


def load_anim_briefs(path: Path) -> AnimBriefs:
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise InputError("bad_briefs", f"动作清单必须是 .yaml 文件：{path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise InputError("bad_briefs", f"读取动作清单失败: {path}（{e}）") from e
    return parse_anim_briefs(text, folder=path.parent, where=str(path))
