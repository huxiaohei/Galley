"""描述清单：一份 yaml 里列出一批要出的素材，每项一个 id 和一段描述。

「提示词扩写」节点读它，运行时从里面选一项。格式：

    asset_type: character        # 可选：整份清单默认的素材种类
    prefix: 只参考画风……          # 可选：每条描述前面都加的公共文字
    items:
      - id: guanyu
        brief: 关羽，绿袍金甲……
        asset_type: character    # 可选：这一项单独指定

只认 items / prefix / asset_type，其余字段忽略，所以批量清单（galley batch 用的 manifest）也能直接读。

序列帧（一张图里排多帧）的项多写几个字段，固定的那段"画面平均分成几格……"由程序拼：

      - id: hit_arrow
        cols: 3                  # 排几列几行，frames 的条数必须等于 cols × rows
        rows: 2
        anchor: center           # center 按主体中心对齐（特效）；bottom 按脚底对齐（站在地上的单位）
        loop: false              # 是不是循环动作
        fps: 20                  # 预览和导出用的帧率
        same_as_ref: false       # 可选：画的必须是参考图里的同一个人物
        brief: 箭射中目标时的一下打击火花，亮黄白色。
        frames:                  # 每一帧画什么，一帧一句
          - 一个小小的白色亮点
          - ……

音效的清单整份写 asset_type: sound_effect，每项多写 duration（秒，0.1–4）：

    asset_type: sound_effect
    items:
      - id: hit_1
        duration: 0.15
        brief: 箭钉进木头的一声"笃"，闷、实，没有余音。
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from galley.core.errors import InputError
from galley.image import sprite_sheet as sprite

SHEET_ASSET_TYPE = "sprite_sheet"  # 序列帧的项没写 asset_type 时用这个
SOUND_ASSET_TYPE = "sound_effect"  # 短音效：每项要写 duration（秒）
MIN_DURATION, MAX_DURATION = 0.1, 4.0


class BriefItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1)
    brief: str = Field(min_length=1)
    asset_type: str | None = None
    # 以下只有序列帧的项才写
    cols: int | None = None
    rows: int | None = None
    anchor: str = "center"
    loop: bool = False
    fps: int = sprite.DEFAULT_FPS
    same_as_ref: bool = False
    frames: list[str] | None = None
    durations: list[int] | None = None  # 每帧的时长（毫秒），条数等于格数；不写按 fps
    peak: int | None = None  # 最强的是第几帧（从 1 数）
    # 只有音效的项才写：要多长（秒）
    duration: float | None = None

    @property
    def is_sheet(self) -> bool:
        return self.cols is not None or self.rows is not None or self.frames is not None

    def sheet(self) -> sprite.SheetSpec | None:
        """这一项是序列帧时，它怎么切、怎么播；不是就返回 None。"""
        if not self.is_sheet:
            return None
        return sprite.make_spec(cols=self.cols, rows=self.rows, anchor=self.anchor, loop=self.loop, fps=self.fps,
                                durations=self.durations or [], peak=self.peak or 0)

    def canvas(self) -> str | None:
        """序列帧出图用的画布（宽x高），按排法自动定。"""
        if self.cols is None or self.rows is None:
            return None
        w, h = sprite.canvas_for(self.cols, self.rows)
        return f"{w}x{h}"


class BriefList(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prefix: str = ""
    asset_type: str | None = None
    items: list[BriefItem] = Field(min_length=1)

    def full_brief(self, item: BriefItem) -> str:
        """这一项最终交给扩写的描述：公共文字在前，自己的描述在后。
        序列帧的项还会拼上"分成几格、每格画什么"那一大段固定的话。"""
        prefix = self.prefix.strip()
        text = f"{prefix}{item.brief.strip()}" if prefix else item.brief.strip()
        if item.is_sheet and item.cols and item.rows:
            return sprite.sheet_brief(text, item.frames or [], cols=item.cols, rows=item.rows, anchor=item.anchor,
                                      loop=item.loop, same_as_ref=item.same_as_ref)
        return text

    def asset_type_of(self, item: BriefItem) -> str | None:
        """这一项的素材种类：自己写的 > 序列帧默认的 > 整份清单的。"""
        return item.asset_type or (SHEET_ASSET_TYPE if item.is_sheet else self.asset_type)

    def find(self, item_id: str) -> BriefItem:
        for item in self.items:
            if item.id == item_id:
                return item
        known = "、".join(i.id for i in self.items)
        raise InputError("unknown_brief_item", f"描述清单里没有 {item_id!r} 这一项（现有：{known}）")


def _check_sheet(item: BriefItem, where: str) -> None:
    """序列帧的项：cols、rows、frames 要写全，frames 的条数等于 cols × rows，排法是支持的。"""
    if not item.is_sheet:
        return
    missing = [k for k in ("cols", "rows", "frames") if getattr(item, k) is None]
    if missing:
        raise InputError("bad_briefs", (
            f"描述清单 {where} 的 {item.id} 是序列帧，还缺 {'、'.join(missing)}（cols、rows、frames 要一起写）"))
    assert item.cols is not None and item.rows is not None and item.frames is not None
    try:
        item.sheet()
        item.canvas()
    except InputError as e:
        raise InputError("bad_briefs", f"描述清单 {where} 的 {item.id}：{e.message}", e.details) from e
    want, got = item.cols * item.rows, len(item.frames)
    if got != want:
        gap = f"少了 {want - got} 条" if got < want else f"多了 {got - want} 条"
        raise InputError("bad_briefs", (
            f"描述清单 {where} 的 {item.id}：frames 写了 {got} 条，"
            f"{item.cols} 列 × {item.rows} 行应该是 {want} 条，{gap}"), {"item": item.id, "want": want, "got": got})
    blank = [n for n, f in enumerate(item.frames, 1) if not f.strip()]
    if blank:
        raise InputError("bad_briefs", (
            f"描述清单 {where} 的 {item.id}：frames 的第 {'、'.join(map(str, blank))} 条是空的"))


def _check_sound(item: BriefItem, asset_type: str | None, where: str) -> None:
    """音效的项要写 duration，在 0.1–4 秒之间。"""
    if asset_type != SOUND_ASSET_TYPE:
        return
    if item.duration is None:
        raise InputError("bad_briefs", f"描述清单 {where} 的 {item.id} 是音效，要写 duration（多少秒，如 0.2）")
    if not MIN_DURATION <= item.duration <= MAX_DURATION:
        raise InputError("bad_briefs", (
            f"描述清单 {where} 的 {item.id}：duration 是 {item.duration:g} 秒，"
            f"音效只支持 {MIN_DURATION:g}–{MAX_DURATION:g} 秒"))


def parse_briefs(text: str, where: str = "拖入的内容") -> BriefList:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise InputError("bad_briefs", f"描述清单不是合法的 YAML: {where}（{e}）") from e
    if not isinstance(data, dict) or "items" not in data:
        raise InputError("bad_briefs", (
            f"这不是一份描述清单: {where}（需要有 items，每项写 id 和 brief；"
            "风格卡请拖到「风格卡」节点上）"))
    try:
        briefs = BriefList.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise InputError("bad_briefs", f"描述清单格式不对: {where}（{loc}: {first['msg']}）") from e
    ids = [i.id for i in briefs.items]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise InputError("bad_briefs", f"描述清单里有重复的 id: {where}（{'、'.join(dup)}）")
    for item in briefs.items:
        _check_sheet(item, where)
        _check_sound(item, briefs.asset_type_of(item), where)
    return briefs


def load_briefs(path: Path) -> BriefList:
    path = Path(path).expanduser()
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise InputError("bad_briefs", f"描述清单必须是 .yaml 文件：{path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise InputError("bad_briefs", f"读取描述清单失败: {path}（{e}）") from e
    return parse_briefs(text, str(path))
