"""序列帧（sprite sheet）：一张图里排好几帧，切开逐帧播。全部在本机处理，不调模型。

出图模型画的每一格并不正好居中，直接等分切开来播会抖，所以切开后要按主体重新对齐：
- anchor = center：把主体外框的中心放到帧的正中（炸开又消失的特效）；
- anchor = bottom：把主体外框的底边中点放到帧底部的固定位置（站在地上的单位）。
所有帧输出成同样大小，取能装下最大那一帧的尺寸，四周留一点边。对齐只平移、不缩放，不会带出亮边。

这个模块被「序列帧」「保存资产」节点和命令行的 galley slice / galley final 共用。
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageColor
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from galley.core.errors import InputError

# 排几列几行 → 出图的画布（宽, 高），让每格尽量是正方形。只列出图模型画得稳的排法
LAYOUTS: dict[tuple[int, int], tuple[int, int]] = {
    (2, 2): (1024, 1024), (3, 2): (1536, 1024), (4, 2): (1536, 1024), (2, 3): (1024, 1536)}
ANCHORS = ("center", "bottom")
SOLID_ALPHA = 100  # 透明度高于这个数才算"有东西"：模型出的图边缘有半透明
SIZE_JUMP = 0.15  # 某一帧的主体高度和中位数差超过这么多，算大小跳变
MIN_TOUCH = 3  # 相邻两格在分界线上连着的像素不少于这么多，才算"连在一起"
DEFAULT_FPS = 12
DEFAULT_BACKGROUND = "#808080"
HOLD_MS = 500  # 不循环的动作，预览时在最后一帧多停这么久再重放
MIN_FRAME_MS, MAX_FRAME_MS = 10, 5000
ALIGNED_SUFFIX = ".aligned.png"  # 候选图旁边：对齐后的整张图
PREVIEW_SUFFIX = ".preview.gif"  # 候选图旁边：预览动图
FRAMES_SUFFIX = ".frames.png"  # 定稿旁边：对齐后的整张图
INFO_SUFFIX = ".frames.json"  # 定稿旁边：帧信息
SPLIT_SUFFIX = ".frames"  # 定稿旁边：一帧一张时放小图的文件夹
SIDECAR_SUFFIXES = (ALIGNED_SUFFIX, PREVIEW_SUFFIX, FRAMES_SUFFIX, INFO_SUFFIX)

Box = tuple[int, int, int, int]


def layouts_text() -> str:
    return "、".join(f"{c}×{r}" for c, r in LAYOUTS)


def canvas_for(cols: int, rows: int) -> tuple[int, int]:
    """这种排法出图时用多大的画布。出图模型画不稳的排法（比如 5×1）报错。"""
    size = LAYOUTS.get((cols, rows))
    if size is None:
        raise InputError("bad_sheet_layout", (
            f"不支持 {cols} 列 {rows} 行的排法（出图模型只有方、横、竖三种画布，这样排每格会很扁）。"
            f"支持的排法（列×行）：{layouts_text()}"), {"supported": [list(k) for k in LAYOUTS]})
    return size


class SheetSpec(BaseModel):
    """一张序列图怎么切、怎么播。"""
    model_config = ConfigDict(extra="ignore")
    cols: int = Field(ge=1, le=16)
    rows: int = Field(ge=1, le=16)
    anchor: Literal["center", "bottom"] = "center"
    loop: bool = False
    fps: int = Field(default=DEFAULT_FPS, ge=1, le=60)
    background: str = DEFAULT_BACKGROUND
    # 每帧单独的时长（毫秒），条数等于格数；空 = 每帧一样长（按 fps）。特效的最亮那帧停久一点、尾巴快一点更有力
    durations: list[int] = Field(default_factory=list)
    # 最强的是第几帧（从 1 数，0 = 不标）。写进定稿的帧信息，游戏据此对齐命中、震屏的时机
    peak: int = Field(default=0, ge=0)

    @property
    def count(self) -> int:
        return self.cols * self.rows

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        if self.durations and len(self.durations) != self.count:
            raise ValueError(f"durations 写了 {len(self.durations)} 个，应该和格数 {self.count} 一样多")
        if any(not MIN_FRAME_MS <= d <= MAX_FRAME_MS for d in self.durations):
            raise ValueError(f"durations 每帧要在 {MIN_FRAME_MS} 到 {MAX_FRAME_MS} 毫秒之间")
        if self.peak > self.count:
            raise ValueError(f"peak 是第几帧，不能超过格数 {self.count}")
        return self


def frame_step(fps: int) -> int:
    """按 fps 每帧多少毫秒（取到十毫秒，GIF 的时间只能精确到百分之一秒）。"""
    return max(20, round(1000 / fps / 10) * 10)


def frame_durations(spec: SheetSpec) -> list[int]:
    """每帧播多久（毫秒）：写了 durations 就用它，没写按 fps 每帧一样长。"""
    return list(spec.durations) if spec.durations else [frame_step(spec.fps)] * spec.count


def parse_durations(text: str) -> list[int]:
    """节点和命令行里写的"40,110,60"→ [40, 110, 60]；空白 = 不单独设。"""
    parts = [p for p in text.replace("，", ",").replace(" ", ",").split(",") if p.strip()]
    try:
        return [int(p) for p in parts]
    except ValueError as e:
        raise InputError("bad_sheet", f"每帧时长要写成用逗号隔开的毫秒数，例如 40,110,60：{text!r}") from e


def durations_text(spec: SheetSpec) -> str:
    return ",".join(map(str, spec.durations))


def sheet_inputs(spec: SheetSpec) -> dict[str, Any]:
    """「序列帧」节点上对应的控件值（durations 在节点上是一行文字）。"""
    return {"cols": spec.cols, "rows": spec.rows, "anchor": spec.anchor, "fps": spec.fps, "loop": spec.loop,
            "durations": durations_text(spec), "peak": spec.peak}


def make_spec(**values: Any) -> SheetSpec:
    """由零散的参数拼出 SheetSpec；写错时报成看得懂的输入错误。"""
    try:
        spec = SheetSpec.model_validate(values)
    except ValidationError as e:
        first = e.errors()[0]
        raise InputError("bad_sheet", (
            f"序列帧的参数不对（{'.'.join(str(p) for p in first['loc'])}: {first['msg']}）。"
            f"cols、rows 是 1 到 16 的整数，anchor 只能是 {' / '.join(ANCHORS)}，fps 是 1 到 60，"
            "durations 的条数等于格数，peak 不超过格数")) from e
    parse_color(spec.background)
    return spec


def spec_from_record(record: dict[str, Any]) -> SheetSpec | None:
    """图的 .json 记录里记着的切法；不是序列图返回 None。"""
    sheet = record.get("sheet")
    if not isinstance(sheet, dict) or "cols" not in sheet or "rows" not in sheet:
        return None
    return make_spec(**sheet)


def parse_color(text: str) -> tuple[int, int, int]:
    try:
        rgb = ImageColor.getrgb((text or "").strip())
    except ValueError as e:
        raise InputError("bad_color", f"底色写法不对：{text!r}（写成 #808080 这样的六位颜色值）") from e
    return (rgb[0], rgb[1], rgb[2])


# ---------------------------------------------------------------- 提示词
def sheet_brief(brief: str, frames: list[str], *, cols: int, rows: int, anchor: str = "center",
                loop: bool = False, same_as_ref: bool = False) -> str:
    """把"这个动作是什么 + 每一帧画什么"拼成交给扩写的完整描述，固定的那一大段话不用使用者自己写。"""
    n = cols * rows
    parts = [brief.strip().rstrip("。") + "。"]
    if same_as_ref:
        parts.append("画的必须是参考图里的同一个人物，服装、兵器、颜色和参考图完全一样。")
    parts.append(
        f"这是一张序列图：画面平均分成 {cols} 列 {rows} 行共 {n} 个同样大的格子，每格画这个动作的一帧，"
        "顺序从左到右、从上到下。格子之间没有分隔线和边框，格子里没有编号和文字，背景是一整片干净的纯色。"
        "每一格的内容都画在那一格的正中，四周留出空隙，不碰到格子的边，更不画到相邻的格子里。")
    if anchor == "bottom":
        parts.append("每格里的主体大小完全一样，脚底在同一个高度。")
    parts.append("；".join(f"第 {i} 格：{text.strip().rstrip('。；')}" for i, text in enumerate(frames, 1)) + "。")
    parts.append(f"最后一格能自然地接回第一格，{n} 格连起来是一个能循环播放的动作。" if loop
                 else f"{n} 格连起来是一个只播一遍的动作。")
    return "".join(parts)


# ---------------------------------------------------------------- 切帧和对齐
def _alpha(img: Image.Image) -> npt.NDArray[np.uint8]:
    return np.asarray(img.convert("RGBA").getchannel("A"), dtype=np.uint8)


def clear_hidden(img: Image.Image) -> Image.Image:
    """全透明的像素把颜色也清掉：模型出的透明底图，透明处的颜色通道里可能藏着一圈看不见的光雾，
    之后缩放或者换底色时会被带出来变成亮边。"""
    arr = np.array(img.convert("RGBA"))
    arr[arr[..., 3] == 0] = 0
    return Image.fromarray(arr, "RGBA")


def cell_boxes(size: tuple[int, int], cols: int, rows: int) -> list[Box]:
    """等分的格子在整张图里的位置，顺序从左到右、从上到下。除不尽时余下的几个像素归最后一列/行。"""
    w, h = size
    xs = [round(i * w / cols) for i in range(cols + 1)]
    ys = [round(j * h / rows) for j in range(rows + 1)]
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(rows) for i in range(cols)]


def solid_box(img: Image.Image, threshold: int = SOLID_ALPHA) -> Box | None:
    """图里"有东西"的部分（透明度高于 threshold）的外框；整张都是空的返回 None。"""
    solid = img.convert("RGBA").getchannel("A").point(lambda a: 255 if a > threshold else 0)
    return solid.getbbox()


@dataclass
class Sliced:
    frames: list[Image.Image]  # 对齐后的帧，大小都一样
    size: tuple[int, int]  # 每帧的宽高
    anchor_point: tuple[int, int]  # 对齐点在帧里的位置：center 是帧的正中，bottom 是脚底中点
    boxes: list[Box | None]  # 每帧的主体在它原来那一格里的外框；空格子是 None


def slice_sheet(img: Image.Image, spec: SheetSpec, *, threshold: int = SOLID_ALPHA,
                margin: int | None = None) -> Sliced:
    """按 cols × rows 等分切开，每帧按 anchor 重新对齐，输出成同样大小的帧。
    margin：主体四周留的边（像素），默认是格子短边的 4%（不少于 8）。"""
    rgba = clear_hidden(img)
    cells = [rgba.crop(box) for box in cell_boxes(rgba.size, spec.cols, spec.rows)]
    boxes = [solid_box(c, threshold) for c in cells]
    found = [b for b in boxes if b is not None]
    cw, ch = cells[0].size
    if margin is None:
        margin = max(8, round(min(cw, ch) * 0.04))
    if not found:
        return Sliced([Image.new("RGBA", (cw, ch), (0, 0, 0, 0)) for _ in cells], (cw, ch), (cw // 2, ch // 2), boxes)
    half_w = max((b[2] - b[0] + 1) // 2 for b in found)
    width = 2 * (half_w + margin)
    if spec.anchor == "bottom":
        height = max(b[3] - b[1] for b in found) + 2 * margin
        point = (width // 2, height - margin)
    else:
        half_h = max((b[3] - b[1] + 1) // 2 for b in found)
        height = 2 * (half_h + margin)
        point = (width // 2, height // 2)
    frames: list[Image.Image] = []
    for cell, box in zip(cells, boxes, strict=True):
        frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        if box is not None:
            ax = (box[0] + box[2]) // 2
            ay = box[3] if spec.anchor == "bottom" else (box[1] + box[3]) // 2
            # 整格平移过去（不是只搬外框里的部分）：主体周围淡淡的光晕落在帧里的那部分也带上
            frame.paste(cell, (point[0] - ax, point[1] - ay))
        frames.append(frame)
    return Sliced(frames, (width, height), point, boxes)


# ---------------------------------------------------------------- 帧一致性检查
def _touching(alpha: npt.NDArray[np.uint8], spec: SheetSpec, threshold: int) -> list[tuple[int, int]]:
    """哪些相邻的格子连在了一起：分界线两侧紧挨着的像素都"有东西"。返回（格子序号, 格子序号），从 1 数。"""
    solid = alpha > threshold
    h, w = solid.shape
    xs = [round(i * w / spec.cols) for i in range(spec.cols + 1)]
    ys = [round(j * h / spec.rows) for j in range(spec.rows + 1)]
    pairs: list[tuple[int, int]] = []
    for j in range(spec.rows):
        for i in range(spec.cols):
            n = j * spec.cols + i + 1
            if i + 1 < spec.cols:  # 和右边那格
                x = xs[i + 1]
                both = solid[ys[j]:ys[j + 1], x - 1] & solid[ys[j]:ys[j + 1], x]
                if int(both.sum()) >= MIN_TOUCH:
                    pairs.append((n, n + 1))
            if j + 1 < spec.rows:  # 和下边那格
                y = ys[j + 1]
                both = solid[y - 1, xs[i]:xs[i + 1]] & solid[y, xs[i]:xs[i + 1]]
                if int(both.sum()) >= MIN_TOUCH:
                    pairs.append((n, n + spec.cols))
    return pairs


def check_frames(img: Image.Image, spec: SheetSpec, *, threshold: int = SOLID_ALPHA) -> list[dict[str, Any]]:
    """按帧检查一张序列图，每个问题一条：{"check", "level", "text", "frames"}。
    level：must = 这张图不能直接用；warn = 值得看一眼；info = 只是告诉你，对齐后不影响。"""
    rgba = img.convert("RGBA")
    boxes = [solid_box(rgba.crop(b), threshold) for b in cell_boxes(rgba.size, spec.cols, spec.rows)]
    issues: list[dict[str, Any]] = []
    empty = [n for n, b in enumerate(boxes, 1) if b is None]
    if empty:
        issues.append({"check": "count", "level": "must", "frames": empty, "text": (
            f"应该有 {spec.count} 帧，少了第 {'、'.join(map(str, empty))} 格（格子是空的）")})
    for a, b in _touching(_alpha(rgba), spec, threshold):
        issues.append({"check": "bleed", "level": "must", "frames": [a, b],
                       "text": f"第 {a} 格和第 {b} 格连在一起：有东西画过了格子的边界，切开后会被切断"})
    filled = [(n, b) for n, b in enumerate(boxes, 1) if b is not None]
    if spec.anchor == "bottom" and len(filled) > 1:
        heights = {n: b[3] - b[1] for n, b in filled}
        middle = statistics.median(heights.values())
        for n, height in heights.items():
            off = height / middle - 1
            if abs(off) > SIZE_JUMP:
                issues.append({"check": "size", "level": "warn", "frames": [n], "text": (
                    f"第 {n} 帧比别的帧{'高' if off > 0 else '矮'} {abs(off):.0%}"
                    f"（{height} 像素，各帧的中位数是 {middle:.0f}）")})
        bottoms = [b[3] for _n, b in filled]
        spread = max(bottoms) - min(bottoms)
        if spread > 0:
            issues.append({"check": "baseline", "level": "info", "frames": [], "text": (
                f"各帧脚底在格子里的高度最多差 {spread} 像素（已按脚底对齐，不影响播放）")})
    return issues


def passed(issues: list[dict[str, Any]]) -> bool:
    return not any(i.get("level") == "must" for i in issues)


def report(issues: list[dict[str, Any]]) -> str:
    """检查结果的文字版，一行一条。"""
    if not issues:
        return "帧检查：没有发现问题"
    mark = {"must": "✗", "warn": "!", "info": "·"}
    return "\n".join(f"{mark.get(str(i.get('level')), '·')} {i.get('text')}" for i in issues)


# ---------------------------------------------------------------- 预览动图和整张图
def pack(frames: list[Image.Image], cols: int) -> Image.Image:
    """把等大的帧拼回一张图，每行 cols 帧。"""
    w, h = frames[0].size
    cols = max(1, min(cols, len(frames)))
    rows = -(-len(frames) // cols)
    sheet = Image.new("RGBA", (w * cols, h * rows), (0, 0, 0, 0))
    for i, frame in enumerate(frames):
        sheet.paste(frame, ((i % cols) * w, (i // cols) * h))
    return sheet


def save_preview(frames: list[Image.Image], path: Path, *, durations: list[int], loop: bool,
                 background: str = DEFAULT_BACKGROUND) -> None:
    """把帧拼成一张动图（GIF），铺在纯色底上按每帧的时长（毫秒）播；不循环的动作在最后一帧多停半秒再重放。"""
    color = parse_color(background)
    flat: list[Image.Image] = []
    for frame in frames:
        base = Image.new("RGBA", frame.size, (*color, 255))
        base.alpha_composite(frame.convert("RGBA"))
        flat.append(base.convert("RGB"))
    # GIF 的时间只能精确到百分之一秒
    shown = [max(20, round(d / 10) * 10) for d in durations]
    if not loop:
        shown[-1] += HOLD_MS
    # 相邻两帧一模一样时 Pillow 会把它们合并成一帧，时间加在一起，播出来的效果不变
    flat[0].save(path, format="GIF", save_all=True, append_images=flat[1:], duration=shown, loop=0,
                 disposal=1, optimize=False)


def sidecar(png: Path, suffix: str) -> Path:
    """图旁边的附带文件：archer_00001.png → archer_00001.aligned.png。"""
    return png.with_name(png.stem + suffix)


def is_sidecar(path: Path) -> bool:
    """是不是切帧时生成的附带文件（不是一张独立的资产）。"""
    return path.name.lower().endswith(SIDECAR_SUFFIXES)


def frame_info(spec: SheetSpec, sliced: Sliced, *, cols: int, image: str) -> dict[str, Any]:
    """引擎读了就能播的帧信息。cols / rows 是对齐后那张整图的排法。"""
    n = len(sliced.frames)
    return {"image": image, "frames": n, "frame_width": sliced.size[0], "frame_height": sliced.size[1],
            "cols": cols, "rows": -(-n // cols), "anchor": spec.anchor,
            "anchor_point": list(sliced.anchor_point), "fps": spec.fps, "loop": spec.loop,
            "durations_ms": frame_durations(spec), "peak": spec.peak or None}


def process(png: Path, spec: SheetSpec) -> dict[str, Any]:
    """对一张已经存好的序列图切帧、对齐、检查，在它旁边写对齐后的整张图和预览动图。
    返回要记进这张图 .json 的 sheet：切法、帧的大小、检查结果、附带文件的名字。"""
    try:
        with Image.open(png) as opened:
            img = opened.convert("RGBA")
    except OSError as e:
        raise InputError("bad_asset", f"打不开这张图：{png}（{e}）") from e
    sliced = slice_sheet(img, spec)
    issues = check_frames(img, spec)
    aligned, preview = sidecar(png, ALIGNED_SUFFIX), sidecar(png, PREVIEW_SUFFIX)
    pack(sliced.frames, spec.cols).save(aligned, format="PNG")
    save_preview(sliced.frames, preview, durations=frame_durations(spec), loop=spec.loop, background=spec.background)
    return {**spec.model_dump(), "frames": spec.count, "frame_size": list(sliced.size),
            "anchor_point": list(sliced.anchor_point), "ok": passed(issues), "checks": issues,
            "aligned": aligned.name, "preview": preview.name}


def export_final(final_png: Path, spec: SheetSpec, *, layout: str = "grid", split: bool = False) -> dict[str, Any]:
    """定稿时的导出：在定稿图旁边写对齐后的整张图（<名>.frames.png）和帧信息（<名>.frames.json）。
    layout：grid 按原来的排法，row 排成一行。split：另外在 <名>.frames/ 里一帧存一张。
    返回写了哪些文件。"""
    if layout not in ("grid", "row"):
        raise InputError("bad_option", f"--layout 只能是 grid（原来的排法）或 row（排成一行）：{layout!r}")
    with Image.open(final_png) as opened:
        img = opened.convert("RGBA")
    sliced = slice_sheet(img, spec)
    cols = spec.count if layout == "row" else spec.cols
    sheet_path, info_path = sidecar(final_png, FRAMES_SUFFIX), sidecar(final_png, INFO_SUFFIX)
    pack(sliced.frames, cols).save(sheet_path, format="PNG")
    info = frame_info(spec, sliced, cols=cols, image=sheet_path.name)
    written: dict[str, Any] = {"frames_image": str(sheet_path), "frames_info": str(info_path)}
    if split:
        folder = sidecar(final_png, SPLIT_SUFFIX)
        folder.mkdir(exist_ok=True)
        names = [f"{final_png.stem}_{i}.png" for i in range(1, len(sliced.frames) + 1)]
        for name, frame in zip(names, sliced.frames, strict=True):
            frame.save(folder / name, format="PNG")
        info["files"] = [f"{folder.name}/{name}" for name in names]
        written["frames_dir"] = str(folder)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return written
