"""pixel looks 后期：把图生视频的每一帧放回 1x 像素 sprite 自己的网格和调色板上，做成游戏用的动作。

五个库函数，对应上游的五个子命令（帧号一律是从 0 数的视频帧，时长是整毫秒；输出目录必须不存在，
暂存后一次发布，失败时什么也不留下，已有的东西从不替换）：

- ``prepare_sprite``：把 sprite 摆上视频画布（``prepare.prepare_input`` 的 ``pixel_art``：整数倍放大、平涂底色，
  sprite 的每个像素是视频里一个已知的方块），提示词里多一段要模型保住像素的话。不给 ``scale`` 时取动作的
  空间还在画布里的最大整数倍。对位点是脚底中间（拿在一侧的武器不挪动它），``anchor`` 可以另给。本函数不调
  任何模型：拿 prompt.txt 和 input.png 去出视频。
- ``read_clip``：视频 → 每帧一张 1x 图。格子用任务的（第一帧的偏移量算一次、整段沿用，不动的东西留在自己的
  格子上；模型给回的画面常在任务的位置旁偏几个像素，第一帧画的是 sprite，所以取 sprite 落在任务放的位置上
  的那套格子）；每格取内部的中位数，大半是底色的格子算空，压缩混进人物边缘的底色拆掉，每种颜色归到 sprite
  最近的颜色。写 frames/frame_000.png …、frames.json（每帧的格数、不平的格数、人物碰不碰边，以及在视频里
  找到的循环）和 frames-sheet.png（每帧带号，裁到人物用到的范围，挑帧前先看它）。
- ``finish_motion``：挑画面（视频里找到的一个循环、按动作量等距挑的一个动作，或指定的帧），清理（把 sprite 自己的
  头放回合适的位置，头放不回去的那张换成邻近的帧；去小岛、补单格的洞、有闭合描边的风格补描边），裁到用到的
  范围，写 clean/frame_000.png …、strip.png、selection.json（forge-frame-selection/v2）、motion.json、
  review.png 和 package/（``export.package``：animation.json 3.0，最近邻采样）。
- ``measure_walk_frames``：挑帧之前先量走路或跑步：落脚（脚前沿最靠前的帧；拄在地上的杆子不算脚，刀尖拖在前面
  时取后沿的离地），一步多长（和视频自相似的滞后互相印证，袍子挡住脚时只看滞后），只是重复上一帧的帧（"一拍
  二"），地面速度（站着的脚往后走多快，游戏像素每秒），闭合最好的一对步子，以及交给 ``finish_motion`` 的帧和
  时长。写 measure.json 和 legs.png（这些帧的腿，放大，带地面线）。看 legs.png：一次落脚时在前的腿，下一次
  落脚时在后。腿只是开合的是正面朝向，横向移动要用侧面画。
- ``breath_idle``：不用视频的待机：sprite 和上半身下沉一格的 sprite（小腿去掉一行，手里垂下的东西整个下来），
  四周留一格空。视频模型的呼吸幅度不到一个 sprite 像素，真动起来又会重画姿势和脸；这个待机保留 sprite 的每一格。
  写的东西和 ``finish_motion`` 一样。

上游：video2dsprite/scripts/pixel_motion.py（agent-sprite-forge 0.7.0）。行内英文注释里的数值来历是上游实测的
结论，方便以后对照上游同步。
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from galley.anim import export, prepare
from galley.anim import video as forge_av
from galley.core import files as core_files
from galley.core.files import StrPath
from galley.image import raster
from galley.image.pixel import grid as pg

type U8 = NDArray[np.uint8]
type Mask = NDArray[np.bool_]

TOOL_NAME = "pixel_motion"
TOOL_VERSION = raster.UPSTREAM_VERSION
JOB_SCHEMA = "video2dsprite.registration_job.v1"
FRAMES_SCHEMA = "video2dsprite.pixel_frames.v1"
MOTION_SCHEMA = "video2dsprite.pixel_motion.v1"
WALK_SCHEMA = "video2dsprite.pixel_walk.v1"
SELECTION_SCHEMA = "forge-frame-selection/v2"
JOB_FILE, FRAMES_FILE = "registration_job.json", "frames.json"
GREY = (90, 90, 102)
SMALL_CELL = 5            # px: cells under this are small for a video model
ONESHOT_MS = 80           # a drawing of an action when no duration is given
SHEET_COLUMNS = 12        # frames a row of frames-sheet.png
REVIEW_COLUMNS = 6        # pictures a row of review.png (the sprite first)
LOOPS = ("cycle", "oneshot", "pingpong")
MODES = ("auto", "cycle", "action")
IDLE_LOOP_S = 1.0         # s: an idle's loop lasts at least this long (a clip offered one of 0.42 s: it looks like a
                          # shiver)
SHORTEST, LONGEST = 10, 46  # video frames: the loops tried for any other action (two steps of a walk take about 0.5 s)
ROOM_ABOVE = 0.5          # of the sprite's height: room above the head for an action (a raised blade left the picture
                          # with 0.19 of it at a scale of 9; with 0.52, at 7, two cells touched the edge)
ROOM_ABOVE_LEAST = 0.2    # ... and the least kept when half the height would bring the scale under SMALL_CELL (a
                          # figure 108 cells tall gets 22 cells at a scale of 5 with its feet low, twice what it had)
ROOM_SIDE = 0.5           # of the sprite's width: room on each side for a thrust or a swing
PICK_NEAR = 2             # video frames either side of an action's picked frame among which a better one is looked for
SHARPER = 0.02            # a frame is taken instead when this share fewer of its cells are blurred (not flat)
LOCK_REACH = 2            # cells: an idle's body lock keeps this far off where an outline moves (hair, a tail, a cape)
VISIBLE_COLOUR = 0.1      # OKLab distance: a cell whose colour differs from the sprite's by more shows (palette
                          # neighbours that compression swaps are nearer)
IDLE_DRIFT = 0.15         # an idle drawing that differs from the sprite on more than this share of its cells (lost,
                          # added or visibly recoloured) was redrawn by the model (idle clips measured 35-57 percent)

PIXEL_PARAGRAPH = ("This is low-resolution pixel art shown enlarged: in every frame keep the big square pixels, "
                   "the flat colours, the dark outline and the hard edges exactly as in the first frame; no smoothing, "
                   "no blur, no anti-aliasing, no new detail, no change of light.")
PIXEL_PARAGRAPH_DRAWN = ("This is low-resolution pixel art shown enlarged: in every frame keep the big square pixels, "
                         "the flat colours and the hard edges exactly as in the first frame, with no outline added "
                         "around the figure; no smoothing, no blur, no anti-aliasing, no new detail, no change of "
                         "light.")
OUTLINES = ("rule", "drawn")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


class MotionError(ValueError):
    """pixel looks 拒绝执行（参数不对、输入不能用、打包不过）；这时什么也不发布。"""


def _hex(colour: Sequence[int]) -> str:
    return f"#{int(colour[0]):02x}{int(colour[1]):02x}{int(colour[2]):02x}"


def _rgb(text: str) -> tuple[int, int, int]:
    return int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")


def _box(box: Sequence[int], name: str, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """sprite 像素里的半开框 X0,Y0,X1,Y1，要在 ``size``（宽、高）以内。"""
    if len(box) != 4:
        raise MotionError(f"{name} is X0,Y0,X1,Y1 in sprite pixels")
    x0, y0, x1, y1 = (int(v) for v in box)
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise MotionError(f"{name} lies outside the {size[0]}x{size[1]} sprite")
    return x0, y0, x1, y1


def _staged(output_dir: StrPath, work: Callable[[Path], dict[str, Any]]) -> dict[str, Any]:
    """在 ``output_dir`` 旁边的暂存目录里做 ``work``，正常结束才发布成 ``output_dir``（core.files.staged_output）：
    失败的一次什么也不留下。返回的报告里暂存目录的路径换成发布后的路径。"""
    final = Path(output_dir)
    if os.path.lexists(final):
        raise MotionError(f"{final} exists already; name a new folder (nothing is ever replaced)")
    try:
        with core_files.staged_output(final) as stage:
            result = work(stage)
    except FileExistsError:
        raise MotionError(f"{final} exists already; name a new folder (nothing is ever replaced)") from None
    published = str(final.parent.resolve() / final.name)
    replaced = json.dumps(result).replace(json.dumps(str(stage))[1:-1], json.dumps(published)[1:-1])
    loaded: dict[str, Any] = json.loads(replaced)
    return loaded


# --------------------------------------------------------------------------- prepare

KEYS = (("magenta", (255, 0, 255)), ("green", (0, 255, 0)), ("blue", (0, 0, 255)))
LEANS = 40.0              # a cell whose key channels lead the others by this much is a colour of that key's family ...
OWN_MOST = 0.005          # ... and a sprite with more than this share of such cells fights that key (prepare_i2v_input)
RING_MOST = 0.01          # the share of edge cells that may lean to the key before the package counts key residue


def key_leanings(sprite: U8) -> dict[str, tuple[float, float]]:
    """每种底色：sprite 轮廓边上的格子按成品包残留检查的量法偏向它的比例，以及所有格子里属于这种底色色系的比例。"""
    opaque = sprite[..., 3] > 0
    ring = opaque & pg.edge_mask(opaque)
    if not ring.any():
        return {name: (0.0, 0.0) for name, _ in KEYS}
    edge, cells = sprite[ring][:, :3], sprite[opaque][:, :3]
    return {name: (round(float((pg.key_lead(edge, rgb) > pg.SPILL).mean()), 4),
                   round(float((pg.key_lead(cells, rgb) >= LEANS).mean()), 4)) for name, rgb in KEYS}


def quiet_key(sprite: U8) -> str | None:
    """这个 sprite 出视频用的底色：在 sprite 自己的颜色不冲突的底色里，取轮廓边上的格子最不偏向的那个（品红底上
    偏紫的边每一帧都会被算成残留），一样时按品红、绿、蓝的顺序。三种都冲突时是 None，准备时会提醒。"""
    leans = key_leanings(sprite)
    free = [name for name, _ in KEYS if leans[name][1] <= OWN_MOST]
    return min(free, key=lambda name: leans[name][0]) if free else None


def fitting_scale(job: Mapping[str, Any]) -> int:
    """不超过任务倍数的最大整数倍，在这个倍数下动作加上边距的空间还在画布的留边以内。"""
    width, height = job["referenceCanvas"]
    margin = float(job["margin"])
    w, h = job["sourceSize"]
    ax, ay = job["sourceAnchor"]
    rx, ry = job["referenceRoot"]
    left, top, right, bottom = job["padding"]
    for scale in range(int(job["referenceScale"]), 1, -1):
        ox, oy = core_files.round_half_up(rx - scale * ax), core_files.round_half_up(ry - scale * ay)
        if (ox - scale * left >= margin and oy - scale * top >= margin and ox + scale * (w + right) <= width - margin
                and oy + scale * (h + bottom) <= height - margin):
            return scale
    return 1


def action_room(job: Mapping[str, Any]) -> dict[str, Any] | None:
    """伸出去的动作（模板给人物留了边距的：攻击、施法、格挡、受击……）要的空间：不超过任务倍数的最大整数倍，
    在这个倍数下人物上方留 ROOM_ABOVE 倍身高、两侧各留 ROOM_SIDE 倍身宽还在画布留边以内，脚在模板下方空间允许的
    范围里尽量低。这个倍数小于 SMALL_CELL、而 SMALL_CELL 留 ROOM_ABOVE_LEAST 放得下时取 SMALL_CELL（视频模型会把
    更小的格子画糊）。空间就是这个倍数下画布能装的全部：提示词里的工作区。

    返回 ``{"scale", "root": [x, y], "padding": [l, t, r, b]（格）, "above": t}``，什么都放不下时是 None。"""
    width, height = (float(v) for v in job["referenceCanvas"])
    margin = float(job["margin"])
    w, h = (int(v) for v in job["sourceSize"])
    ax, ay = (float(v) for v in job["sourceAnchor"])
    rx, ry = (float(v) for v in job["referenceRoot"])
    left, top, right, bottom = (int(v) for v in job["padding"])
    side = max(left, right, math.ceil(ROOM_SIDE * w))

    def fit(scale: int, above: int) -> dict[str, Any] | None:
        root_y = max(ry, float(math.floor(height - margin - scale * (h - ay + bottom))))
        if (rx - scale * (ax + side) < margin or rx + scale * (w - ax + side) > width - margin
                or root_y - scale * (ay + above) < margin or root_y + scale * (h - ay + bottom) > height - margin):
            return None
        pad = [math.floor((rx - margin - 1) / scale - ax), math.floor((root_y - margin - 1) / scale - ay),
               math.floor((width - margin - 1 - rx) / scale - (w - ax)), bottom]
        return {"scale": scale, "root": [rx, root_y], "padding": pad, "above": pad[1]}

    most = int(job["referenceScale"])
    found = next((r for r in (fit(s, max(top, math.ceil(ROOM_ABOVE * h))) for s in range(most, 1, -1)) if r), None)
    if (found is None or found["scale"] < SMALL_CELL) and most >= SMALL_CELL:
        found = fit(SMALL_CELL, max(top, math.ceil(ROOM_ABOVE_LEAST * h))) or found
    return found


def _point(anchor: Sequence[float]) -> tuple[float, float]:
    if len(anchor) != 2 or not all(isinstance(v, int | float) and math.isfinite(v) for v in anchor):
        raise MotionError("anchor is X,Y in sprite pixels")
    return float(anchor[0]), float(anchor[1])


def prepare_sprite(sprite: StrPath, output_dir: StrPath, *, action: str, subject: str = "", facing: str | None = None,
                   extra: str | None = None, scale: int | None = None, anchor: Sequence[float] | None = None,
                   outline: str = "rule", subject_height: float | None = None, canvas: Sequence[int] | None = None,
                   key: str = "auto", duration: float | None = None) -> dict[str, Any]:
    """把 1x sprite 摆上视频画布，为 ``action`` 准备一个新的任务目录 ``output_dir``（见模块说明）。

    - ``action``：动作模板（idle、walk、attack……）；``subject``、``facing``、``extra``：拼进提示词的主体描述、
      朝向和动作说明（``extra`` 跟在保住像素的那段话后面）。
    - ``scale``：sprite 一个像素占几个视频像素（None：动作的空间放得下的最大倍数）。
    - ``anchor``：对位点 (x, y)，sprite 像素（None：脚底中间，在地面线上）。
    - ``outline``：``"drawn"`` 表示这个风格没有描边，提示词里不提描边（默认 ``"rule"``）。
    - ``subject_height``、``canvas``（宽、高）、``duration``（秒）：None 时用 ``prepare.prepare_input`` 的默认值。
    - ``key``：底色 auto / magenta / green / blue（auto：sprite 的边和颜色最不偏向的那个）。

    返回报告（output、metadata、input、prompt、scale、scaleLowered、room、anchor、workRegion、keyColor、warnings……）。
    输入不对时抛 MotionError。"""
    source = Path(sprite)
    if not source.is_file():
        raise MotionError(f"{source} does not exist")
    if os.path.lexists(output_dir):
        raise MotionError(f"{output_dir} exists already; name a new folder (nothing is ever replaced)")
    if outline not in OUTLINES:
        raise MotionError(f"outline is one of {', '.join(OUTLINES)}")
    words = (PIXEL_PARAGRAPH_DRAWN if outline == "drawn" else PIXEL_PARAGRAPH) + (" " + extra.strip() if extra else "")
    try:
        cells = np.asarray(Image.open(source).convert("RGBA"))
    except (OSError, ValueError) as error:
        raise MotionError(f"cannot read {source.name}: {error}") from None
    if anchor is None:       # the middle of the feet, not of the picture: a sword held to one side is not the root
        middle, row = pg.boots(cells)
        root_at = (middle + 0.5, float(row + 1))
    else:
        root_at = _point(anchor)
    chosen = key if key not in ("", "auto") else quiet_key(cells)
    leaning = key_leanings(cells).get(chosen or "", (0.0, 0.0))[0]
    base: dict[str, Any] = {"action": action, "pixel_art": True, "anchor": root_at, "extra": words, "subject": subject,
                            "facing": facing, "key": chosen or "auto"}
    if duration is not None:
        base["duration"] = duration
    if subject_height is not None:
        base["subject_height"] = subject_height
    if canvas is not None:
        base["canvas"] = tuple(canvas)

    def run(out: Path, **more: Any) -> dict[str, Any]:
        try:
            return prepare.prepare_input(source, out, **base, **more)
        except FileExistsError:
            raise MotionError(f"{out} exists already; name a new folder (nothing is ever replaced)") from None
        except (OSError, ValueError) as error:
            raise MotionError(f"prepare failed: {error}") from None

    used = scale
    lowered: list[int] | None = None
    room: dict[str, Any] | None = None
    notes: list[str] = []
    if used is None:
        with tempfile.TemporaryDirectory() as scratch:
            run(Path(scratch) / "job")
            job = core_files.read_json(Path(scratch) / "job" / JOB_FILE)
        reaches = any(int(v) for v in job["padding"])      # the template pads the figure: an action that reaches out
        room = action_room(job) if reaches else None
        used = int(room["scale"]) if room else fitting_scale(job)
        if used != job["referenceScale"]:
            lowered = [int(job["referenceScale"]), used]
        if room:
            h = int(job["sourceSize"][1])
            if room["above"] < math.ceil(ROOM_ABOVE * h):
                notes.append(f"only {room['above']} cells ({round(100 * room['above'] / h)} percent of the "
                             f"sprite's height) are free above the head at a scale of {used}: a raised weapon may "
                             "leave the picture "
                             f"(scale={used - 1} gives more room, with smaller cells)")
        elif reaches:
            notes.append("no scale leaves half the sprite's height free above it: a raised weapon may leave the "
                         "picture")
    placed: dict[str, Any] = ({"root": tuple(room["root"]), "action_padding": tuple(room["padding"])} if room else {})
    result = run(Path(output_dir), scale=used, **placed)
    job = core_files.read_json(Path(result["metadata"]))
    warnings = [str(w) for w in job.get("warnings") or []] + notes
    if used < SMALL_CELL:
        warnings.append(f"a sprite pixel is only {used} px of the video: video models blur cells this small; use a "
                        "smaller sprite or a larger canvas if the frames do not come back on the grid")
    if leaning > RING_MOST:
        warnings.append(f"{round(100 * leaning, 1)} percent of the sprite's edge cells lean to the {chosen} key: the "
                        "package counts them as key residue in every drawing; another key, if the sprite's colours "
                        "allow one")
    if any(v > 0 for v in job["workRegionClipped"]):
        warnings.append("the action's room does not fit the canvas even at this scale; a wide motion may leave the "
                        "picture")
    return {"status": "ok", "output": result["output"], "metadata": result["metadata"], "input": result["input"],
            "prompt": result["prompt"], "action": action, "scale": int(used), "scaleLowered": lowered,
            "room": ({"left": room["padding"][0], "above": room["padding"][1], "right": room["padding"][2],
                      "below": room["padding"][3], "root": room["root"]} if room else None),
            "anchor": job["sourceAnchor"], "workRegion": job["workRegion"], "keyColor": job["keyColor"],
            "warnings": warnings,
            "next": "make a 6 s clip from <prompt> with <input> as the first frame; then "
                    "read_clip(<clip>, <output>, ...)"}


# --------------------------------------------------------------------------- the job and the lattice

def read_job(path: StrPath) -> tuple[dict[str, Any], U8, Path]:
    """像素 sprite 的对位任务、它的 1x sprite（RGBA）和任务目录。"""
    job_path = Path(path)
    if job_path.is_dir():
        job_path = job_path / JOB_FILE
    if not job_path.is_file():
        raise MotionError(f"{job_path} does not exist (the job folder of prepare_sprite)")
    job = core_files.read_json(job_path)
    if not isinstance(job, dict) or job.get("schema") != JOB_SCHEMA:
        raise MotionError(f"{job_path.name} is not a {JOB_SCHEMA}")
    if not job.get("pixelArt"):
        raise MotionError("the job was not prepared with pixel_art: its sprite is not on a whole-number grid")
    if "viewBox" in job.get("master", {}):
        raise MotionError("the job is one view of a sheet; prepare the single sprite instead")
    scale = job.get("referenceScale")
    if not isinstance(scale, int) or scale < 2:
        raise MotionError(f"the job's scale is {scale!r}; a sprite pixel must be a whole number of at least 2 video px")
    sprite_path = job_path.parent / job["master"]["path"]
    if not sprite_path.is_file():
        raise MotionError(f"the job's sprite {sprite_path.name} is missing")
    sprite = np.asarray(Image.open(sprite_path).convert("RGBA"))
    if [sprite.shape[1], sprite.shape[0]] != list(job["sourceSize"]):
        raise MotionError("the job's sprite does not have the job's size")
    return job, sprite, job_path.parent


def room_limits(job: Mapping[str, Any], frame_size: Sequence[int]) -> tuple[int, int, int, int]:
    """视频画布在 sprite 四周（左、上、右、下）最多能装几格；右边和下边留一格给格子的偏移。"""
    scale = int(job["referenceScale"])
    ox, oy = (int(v) for v in job["referenceOffset"])
    w, h = (int(v) for v in job["sourceSize"])
    return (ox // scale, oy // scale, (int(frame_size[0]) - ox) // scale - w - 1,
            (int(frame_size[1]) - oy) // scale - h - 1)


def default_room(job: Mapping[str, Any], frame_size: Sequence[int]) -> tuple[int, int, int, int]:
    """动作的空间：任务的工作区，或左右各留 sprite 较长的那条边（窄的侧面挥长兵器和宽的正面挥得一样远）、上方半个身高、
    下方一点，取大的，到视频画布为止。空间留宽了没有代价：finish_motion 会裁掉。"""
    scale = int(job["referenceScale"])
    ox, oy = (int(v) for v in job["referenceOffset"])
    w, h = (int(v) for v in job["sourceSize"])
    x0, y0, x1, y1 = job["workRegion"]
    region = (math.ceil((ox - x0) / scale), math.ceil((oy - y0) / scale), math.ceil((x1 - ox - w * scale) / scale),
              math.ceil((y1 - oy - h * scale) / scale))
    share = (max(w, h), math.ceil(0.5 * h), max(w, h), core_files.round_half_up(0.15 * h))
    left, top, right, bottom = (max(0, min(limit, max(a, b)))
                                for a, b, limit in zip(region, share, room_limits(job, frame_size), strict=True))
    return left, top, right, bottom


def contact_sheet(frames: Sequence[U8], numbers: Sequence[object], zoom: int, columns: int) -> Image.Image:
    """灰底上一行行排开的帧，每帧上面写着它的号。"""
    height, width = frames[0].shape[:2]
    cell_w, cell_h, label = width * zoom + 6, height * zoom + 16, 12
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new("RGB", (columns * cell_w + 6, rows * cell_h + 6), GREY)
    draw = ImageDraw.Draw(sheet)
    for n, (frame, number) in enumerate(zip(frames, numbers, strict=False)):
        x, y = 6 + (n % columns) * cell_w, 6 + (n // columns) * cell_h
        draw.text((x, y), str(number), fill=(235, 235, 240))
        big = Image.fromarray(frame, "RGBA").resize((width * zoom, height * zoom), Image.Resampling.NEAREST)
        sheet.paste(big, (x, y + label), big)
    return sheet


# --------------------------------------------------------------------------- frames

def read_clip(clip: StrPath, job: StrPath, output_dir: StrPath, *, room: Sequence[int] | None = None,
              refit: bool = False, raw_edges: bool = False) -> dict[str, Any]:
    """把视频 ``clip`` 的每一帧读回 ``job``（``prepare_sprite`` 的任务目录或它的 registration_job.json）的 sprite
    网格和调色板，写进新目录 ``output_dir``（见模块说明）。

    - ``room``：sprite 四周留几格 (左, 上, 右, 下)（None：动作的空间，见 ``default_room``）。
    - ``refit``：每帧重新找格子的偏移（默认整段沿用第一帧的）。
    - ``raw_edges``：边上的格子按原样读（默认把压缩混进去的底色拆掉）。

    返回报告（frames、fps、canvas、spriteAt、scale、cycle、drift、sheet、warnings……）。输入不对时抛 MotionError。"""
    source = Path(clip)
    if not source.is_file():
        raise MotionError(f"{source} does not exist")
    job_doc, sprite, job_dir = read_job(job)
    try:
        info = forge_av.probe(source)
    except (forge_av.ForgeAVError, OSError, ValueError) as error:
        raise MotionError(f"cannot read {source.name}: {error}") from None
    size = (int(info["width"]), int(info["height"]))
    if list(size) != list(job_doc["referenceCanvas"]):
        raise MotionError(f"the clip is {size[0]}x{size[1]}, the job's canvas is {job_doc['referenceCanvas'][0]}x"
                          f"{job_doc['referenceCanvas'][1]}: the sprite's pixels are not where the job says")
    limits = room_limits(job_doc, size)
    if min(limits) < 0:
        raise MotionError("the sprite fills the video canvas: there is no room for the lattice; prepare at a smaller "
                          "scale")
    if room is not None:
        given = [int(v) for v in room]
        if len(given) != 4 or min(given) < 0:
            raise MotionError("room is L,T,R,B in sprite pixels")
        if any(r > limit for r, limit in zip(given, limits, strict=True)):
            raise MotionError(f"room {given} does not fit the video canvas; the most is {list(limits)}")
        left, top, right, bottom = given
    else:
        left, top, right, bottom = default_room(job_doc, size)
    return _staged(output_dir, lambda out: _read_clip(out, source, job_doc, sprite, job_dir, size, info,
                                                      (left, top, right, bottom), refit=refit, raw_edges=raw_edges))


def _read_clip(out: Path, clip: Path, job: Mapping[str, Any], sprite: U8, job_dir: Path, size: tuple[int, int],
               info: Mapping[str, Any], room: tuple[int, int, int, int], *, refit: bool,
               raw_edges: bool) -> dict[str, Any]:
    scale = int(job["referenceScale"])
    ox, oy = (int(v) for v in job["referenceOffset"])
    w, h = (int(v) for v in job["sourceSize"])
    left, top, right, bottom = room
    cols, rows = w + left + right, h + top + bottom
    x0, y0 = ox - left * scale, oy - top * scale
    (out / "frames").mkdir()
    frames: list[U8] = []
    records: list[dict[str, Any]] = []
    key: Any = None
    shift = (0, 0)
    palette: U8 | None = None
    tinted = 0

    def read(padded: NDArray[Any], pad: int, at: Sequence[int]) -> tuple[U8, dict[str, int]]:
        if palette is None:
            raise MotionError("the sprite's palette is read from the first frame")
        return pg.snap_frame(padded, x0 + pad + int(at[0]), y0 + pad + int(at[1]), cols, rows, scale, key, palette,
                             key_mixed=not raw_edges)

    try:
        stream = forge_av.iter_rgba(clip, alpha="off")
        for index, picture in enumerate(stream):
            rgb = picture[..., :3]
            if index == 0:
                key = pg.measure_key(rgb)
                if not raw_edges:       # a rare edge colour that is another colour of the sprite plus key is no colour
                    sprite = sprite.copy()
                    tinted = pg.drop_key_tinted(sprite, key)
                palette = pg.palette_of(sprite)
                Image.fromarray(sprite, "RGBA").save(out / "sprite.png")
            # two cells of key around: room for a lattice that lies before the job's
            pad = 2 * scale
            padded = np.empty((rgb.shape[0] + 2 * pad, rgb.shape[1] + 2 * pad, 3), dtype=rgb.dtype)
            padded[...] = np.round(key).astype(rgb.dtype)
            padded[pad:-pad, pad:-pad] = rgb
            if index == 0:
                # The lattice is known to a cell's phase only, and the first frame shows the sprite: of the lattices
                # one cell either way, the one on which the sprite lies where the job put it.
                phase = pg.lattice_shift(rgb, x0, y0, cols, rows, scale, key)
                tries: list[tuple[int, int, tuple[int, int]]] = []
                for dy in (0, -1, 1):
                    for dx in (0, -1, 1):
                        at = (phase[0] + dx * scale, phase[1] + dy * scale)
                        there = read(padded, pad, at)[0][top:top + h, left:left + w]
                        tries.append((int((there != sprite).any(axis=2).sum()), abs(dx) + abs(dy), at))
                shift = min(tries)[2]
            elif refit:   # the cells stay the first frame's: of this frame's phases, the one nearest the last
                phase = pg.lattice_shift(rgb, x0, y0, cols, rows, scale, key)
                shift = (phase[0] + scale * core_files.round_half_up((shift[0] - phase[0]) / float(scale)),
                         phase[1] + scale * core_files.round_half_up((shift[1] - phase[1]) / float(scale)))
            frame, cells = read(padded, pad, shift)
            opaque = frame[..., 3] > 0
            touches = bool(opaque[0].any() or opaque[-1].any() or opaque[:, 0].any() or opaque[:, -1].any())
            Image.fromarray(frame, "RGBA").save(out / "frames" / f"frame_{index:03d}.png")
            frames.append(frame)
            records.append({"index": index, "shift": [int(shift[0]), int(shift[1])], "cells": cells["cells"],
                            "notFlat": cells["notFlat"], "keyMixed": cells["keyMixed"], "touchesEdge": touches,
                            "drift": drift_of(frame, sprite, (left, top))})
    except (forge_av.ForgeAVError, OSError, ValueError) as error:
        raise MotionError(f"cannot decode {clip.name}: {error}") from None
    if len(frames) < 2 or palette is None:
        raise MotionError(f"{clip.name} has {len(frames)} frame(s)")
    first = frames[0][top:top + h, left:left + w]
    differs = int((first != sprite).any(axis=2).sum())
    fps = info.get("fps_rational") or "24/1"
    cycle = pg.find_cycle(frames, *loop_lengths(job.get("action"), _fps(fps)))
    span = pg.moving_span(frames)
    not_flat = [r["notFlat"] / max(1, r["cells"]) for r in records]
    touching = [r["index"] for r in records if r["touchesEdge"]]
    ax, ay = job["sourceAnchor"]
    warnings: list[str] = []
    if differs > 0.1 * w * h:
        warnings.append(f"the clip's first frame is not the sprite ({differs} of {w * h} cells differ): the model "
                        "did not start on the reference, or the clip was resized")
    if touching:
        warnings.append(f"the figure touches the edge of the room in {len(touching)} frame(s) (first: {touching[0]}); "
                        "give more room if those frames are wanted, or prepare at a smaller scale")
    drifts = [r["drift"] for r in records]
    drift = {"start": drifts[0], "mean": round(float(np.mean(drifts)), 4), "worst": max(drifts),
             "worstFrame": int(np.argmax(drifts))}
    if is_idle(job.get("action")) and drift["mean"] > IDLE_DRIFT:
        warnings.append(f"the clip redraws the figure: its frames differ from the sprite on "
                        f"{round(100 * drift['mean'])} percent of its cells on average (lost, added or visibly "
                        "recoloured; worst frame "
                        f"{drift['worstFrame']}); breath keeps every cell, or make a new take")
    record: dict[str, Any] = {"schema": FRAMES_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
              "clip": {"path": str(clip), "sha256": core_files.sha256_file(clip), "size": list(size), "fps": fps,
                       "frames": len(frames)},
              "job": {"path": str(job_dir / JOB_FILE), "sha256": core_files.sha256_file(job_dir / JOB_FILE),
                      "action": job.get("action"), "actionKind": job.get("actionKind")},
              "sprite": {"path": "sprite.png", "size": [w, h], "colours": len(palette), "keyTintedCells": int(tinted),
                         "sha256": core_files.sha256_file(out / "sprite.png")},
              "scale": scale, "canvas": [cols, rows], "spriteAt": [left, top], "anchor": [ax + left, ay + top],
              "key": [round(float(v)) for v in key], "keyColor": job.get("keyColor"),
              "lattice": "fitted per frame" if refit else "the first frame's for every frame",
              "keyMixedEdgeCells": "kept" if raw_edges else "dropped",
              "firstFrameDiffers": differs, "movingSpan": [int(span[0]), int(span[1])], "cycle": cycle, "drift": drift,
              "notFlatShare": {"mean": round(float(np.mean(not_flat)), 4), "worst": round(float(max(not_flat)), 4),
                               "worstFrame": int(np.argmax(not_flat))},
              "framesTouchingEdge": touching, "warnings": warnings, "frames": records}
    _write_json(out / FRAMES_FILE, record)
    # the sheet shows what the figure uses
    ys, xs = np.where(np.any([frame[..., 3] > 0 for frame in frames], axis=0))
    used = [frame[max(0, ys.min() - 1):ys.max() + 2, max(0, xs.min() - 1):xs.max() + 2] for frame in frames]
    zoom = max(1, min(6, 2000 // (SHEET_COLUMNS * used[0].shape[1])))
    contact_sheet(used, range(len(frames)), zoom, SHEET_COLUMNS).save(out / "frames-sheet.png")
    return {"status": "ok", "output": str(out), "metadata": str(out / FRAMES_FILE), "frames": len(frames), "fps": fps,
            "canvas": [cols, rows], "spriteAt": [left, top], "scale": scale, "firstFrameDiffers": differs,
            "cycle": {name: cycle[name] for name in ("period", "start", "closure")}, "movingSpan": record["movingSpan"],
            "drift": drift, "sheet": str(out / "frames-sheet.png"), "warnings": warnings}


# --------------------------------------------------------------------------- finish

def load_frames(folder: Path) -> tuple[dict[str, Any], list[U8], U8]:
    """``read_clip`` 的输出目录：frames.json、每帧和 sprite。"""
    record_path = folder / FRAMES_FILE
    if not record_path.is_file():
        raise MotionError(f"{folder} holds no {FRAMES_FILE} (the output folder of read_clip)")
    record = core_files.read_json(record_path)
    if not isinstance(record, dict) or record.get("schema") != FRAMES_SCHEMA:
        raise MotionError(f"{record_path.name} is not a {FRAMES_SCHEMA}")
    paths = sorted((folder / "frames").glob("frame_*.png"))
    if len(paths) != record["clip"]["frames"]:
        raise MotionError(f"{folder / 'frames'} holds {len(paths)} frames, the record says {record['clip']['frames']}")
    frames = [np.array(Image.open(f).convert("RGBA")) for f in paths]
    sprite = np.array(Image.open(folder / record["sprite"]["path"]).convert("RGBA"))
    return record, frames, sprite


def _fps(text: Any) -> float:
    num, _, den = str(text).partition("/")
    return float(num) / float(den or 1)


def is_idle(action: Any) -> bool:
    """待机（idle、idle_breathe……）：循环至少 IDLE_LOOP_S 秒，身体锁住。"""
    return str(action or "").strip().lower().startswith("idle")


def loop_lengths(action: Any, fps: float, shortest: int | None = None, longest: int | None = None) -> tuple[int, int]:
    """试的最短和最长循环（视频帧）：SHORTEST 和 LONGEST，待机至少 IDLE_LOOP_S 秒（最长至少是最短的两倍）。"""
    lo = shortest if shortest is not None else (max(SHORTEST, math.ceil(IDLE_LOOP_S * fps - 1e-9)) if is_idle(action)
                                                 else SHORTEST)
    return lo, (longest if longest is not None else max(LONGEST, 2 * lo))


def frame_faults(record: Mapping[str, Any]) -> list[float]:
    """每个视频帧做画面有多差：人物碰到空间的边算 1（武器被切掉），再加不平的格子的比例（糊）。"""
    return [(1.0 if r.get("touchesEdge") else 0.0) + float(r.get("notFlat", 0)) / max(1, int(r.get("cells", 1)))
            for r in record.get("frames") or []]


def _nearest_fault(faults: Sequence[float], here: int) -> Callable[[int], tuple[float, int]]:
    """挑帧时的排序：毛病少的优先，一样时离 ``here`` 近的优先。"""
    return lambda i: (faults[i], abs(i - here))


def steer_picks(indices: Sequence[int], record: Mapping[str, Any], frames: Sequence[U8], *,
                keep_last: bool) -> tuple[list[int], list[dict[str, Any]]]:
    """动作挑的帧换成附近更好的：中间每帧换成 PICK_NEAR 以内（在两个邻居之间）不碰边、最清楚的那帧，明显更好时才换
    （节奏不变：快速的一击每帧都糊，就保留原来的帧）；没有指定结束帧时，最后一帧换成动作之后最像第一帧（站姿）的
    那帧，这样动作结束在待机开始的地方。返回帧和换了哪些。"""
    out = [int(i) for i in indices]
    moved: list[dict[str, Any]] = []
    faults = frame_faults(record)
    if len(faults) != len(frames):           # a record without its frames' faults: only the end is steered
        faults = [0.0] * len(frames)
    if len(out) < 2:
        return out, moved
    for k in range(1, len(out) - 1):
        here = out[k]
        span = range(max(out[k - 1] + 1, here - PICK_NEAR), min(out[k + 1] - 1, here + PICK_NEAR) + 1)
        best = min(span, key=_nearest_fault(faults, here), default=here)
        if faults[best] < faults[here] - SHARPER:
            why = "cut off" if faults[here] >= 1.0 > faults[best] else "sharper"
            moved.append({"from": here, "to": best, "why": why})
            out[k] = best
    if not keep_last:
        stance, end = frames[out[0]], out[-1]
        after = [i for i in range(end, len(frames)) if faults[i] < 1.0] or [end]
        best = min(after, key=lambda i: (pg.frame_distance(frames[i], stance), i))
        if pg.frame_distance(frames[best], stance) < pg.frame_distance(frames[end], stance):
            moved.append({"from": end, "to": best, "why": "nearer the stance"})
            out[-1] = best
    return out, moved


def _grow(mask: Mask, reach: int) -> Mask:
    """``mask`` 向外长 ``reach`` 格（8 邻）。"""
    out = mask.copy()
    for _ in range(max(0, reach)):
        padded = np.pad(out, 1)
        out = np.any([padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]] for dy in range(3) for dx in range(3)],
                     axis=0)
    return out


def figure_offset(frame: U8, sprite: U8, at: Sequence[int]) -> tuple[int, int]:
    """sprite 的轮廓在 sprite 位置附近和画面轮廓最贴合的整格偏移 (dx, dy)，各是 -1、0 或 1：除非人物整个动了（一次
    上下起伏），否则是 (0, 0)。一样好时保持 (0, 0)。"""
    h, w = sprite.shape[:2]
    x, y = (int(v) for v in at)
    opaque = sprite[..., 3] > 0
    alpha = np.pad(frame[..., 3] > 0, 1)          # one transparent cell around: the region never leaves it
    region = alpha[y:y + h + 2, x:x + w + 2]
    if region.shape != (h + 2, w + 2):
        return 0, 0
    best: int | None = None
    offset = (0, 0)
    for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        placed = np.zeros_like(region)
        placed[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] = opaque
        miss = int((placed != region).sum())
        if best is None or miss < best:
            best, offset = miss, (dx, dy)
    return offset


def _view(frame: U8, sprite: U8, at: Sequence[int], offset: Sequence[int]) -> U8 | None:
    """sprite 放在 ``at`` + ``offset`` 时它底下的那片画面（视图：写它就是写画面），超出画面时是 None。"""
    h, w = sprite.shape[:2]
    x, y = int(at[0]) + int(offset[0]), int(at[1]) + int(offset[1])
    if x < 0 or y < 0:
        return None
    view = frame[y:y + h, x:x + w]
    return view if view.shape[:2] == (h, w) else None


def still_body(drawings: Sequence[U8], sprite: U8, at: Sequence[int], head: Mask | None) -> Mask:
    """从画面里找出待机的身体：sprite 的格子里离任何一张画面轮廓和 sprite 不同的地方都超过 LOCK_REACH 的（头发、尾巴、
    披风、晃动的武器一直在动），不含头（头有自己的锁）。每张画面在人物所站的位置比较（figure_offset），起伏不算动。"""
    opaque = sprite[..., 3] > 0
    moved = np.zeros(opaque.shape, dtype=bool)
    for drawing in drawings:
        view = _view(drawing, sprite, at, figure_offset(drawing, sprite, at))
        if view is not None:
            moved |= (view[..., 3] > 0) != opaque
    body = opaque & ~_grow(moved, LOCK_REACH)
    return body & ~head if head is not None else body


def lock_body(frame: U8, sprite: U8, at: Sequence[int], body: Mask) -> dict[str, Any]:
    """身体锁（原地修改）：在 ``body``（sprite 的格子）以内、画面和 sprite 都不透明的地方，画面取 sprite 的颜色，
    站着不动的身体就不会闪。sprite 放在画面里人物所站的位置（figure_offset）：一格的起伏保留。"""
    offset = figure_offset(frame, sprite, at)
    view = _view(frame, sprite, at, offset)
    if view is None:
        return {"locked": False, "cellsChanged": 0, "offset": [int(offset[0]), int(offset[1])]}
    opaque = sprite[..., 3] > 0
    both = body & opaque & (view[..., 3] > 0)
    changed = both & (view != sprite).any(axis=2)
    view[both] = sprite[both]
    return {"locked": True, "cellsChanged": int(changed.sum()), "offset": [int(offset[0]), int(offset[1])]}


def drift_of(frame: U8, sprite: U8, at: Sequence[int]) -> float:
    """画面离 sprite 有多远：在人物所站的位置（figure_offset），丢掉的 sprite 格子、画面里在 sprite 轮廓以外的每一格
    （画面任何地方：甩出 sprite 外框的下摆也算），以及两者都有、颜色明显不同（VISIBLE_COLOUR）的格子，占 sprite
    格数的比例。sprite 本身是 0；模型重画了人物时比例很大。"""
    opaque = sprite[..., 3] > 0
    offset = figure_offset(frame, sprite, at)
    view = _view(frame, sprite, at, offset)
    if view is None or not opaque.any():
        return 1.0
    x, y = int(at[0]) + int(offset[0]), int(at[1]) + int(offset[1])
    placed = np.zeros(frame.shape[:2], dtype=bool)
    placed[y:y + opaque.shape[0], x:x + opaque.shape[1]] = opaque
    drawn = view[..., 3] > 0
    both = opaque & drawn
    near = np.sqrt(((pg.to_oklab(sprite[..., :3][both]) - pg.to_oklab(view[..., :3][both])) ** 2).sum(axis=1))
    differ = (int((opaque & ~drawn).sum()) + int(((frame[..., 3] > 0) & ~placed).sum())
              + int((near > VISIBLE_COLOUR).sum()))
    return round(differ / float(opaque.sum()), 4)


def own_colours_only(drawings: Sequence[U8], sprite: U8, line: Sequence[int] | None, key: str) -> dict[str, Any]:
    """画面里是不是只有 sprite 自己的颜色（和描边色）、没有一种接近底色，以及其中偏向底色的有几种：这样包的残留检查
    数到的边上的格子是 sprite 自己的颜色，不是留在边上的底色，被拒的包会带着记录在案的放行重打一次
    （``gateOverridden`` 说有没有这样做；由 write_set 设置）。"""
    own = {tuple(int(v) for v in c) for c in pg.palette_of(sprite)}
    if line is not None:
        own.add(tuple(int(v) for v in line))
    used: set[tuple[int, ...]] = set()
    for drawing in drawings:
        used |= {tuple(c) for c in drawing[drawing[..., 3] > 0][:, :3].tolist()}
    rgb = np.asarray(dict(KEYS).get(key, (255, 0, 255)), np.float64)
    colours = np.asarray(sorted(used), np.float64).reshape(-1, 3)
    far = bool(len(colours) == 0 or np.sqrt(((colours - rgb) ** 2).sum(axis=1)).min() > pg.KEY_DISTANCE)
    leaning = int((pg.key_lead(colours, rgb) > pg.SPILL).sum()) if len(colours) else 0
    only = bool(used <= own and far)
    return {"ownColoursOnly": only, "leaningColours": leaning, "gateOverridden": False}


@dataclass(frozen=True)
class FinishOptions:
    """``finish_motion`` 的选项。

    挑帧：``pick`` 指定视频帧（优先于 ``mode``）；``mode`` 是 auto（循环动作取 cycle，否则 action）/ cycle（视频里
    找到的一个循环）/ action（两帧之间按动作量等距挑）；``count`` 几张（cycle 默认 8，action 默认 6）；cycle 的
    ``period``、``start``、``shortest``、``longest``（视频帧）；action 的 ``first``、``last``。
    时长：``ms``（每张一样）、``ms_list``（逐张）、``total_ms``（均分）三选一。``loop`` 是循环方式（默认循环动作
    cycle，否则 oneshot）；``events`` 是 (名字, 毫秒) 的游戏事件。
    清理：``head_rows``（sprite 头几行是头）或 ``head_box``（X0,Y0,X1,Y1，头旁边同几行有武器或翅膀时）二选一，
    把 sprite 自己的头放回已有至少 45% 的地方；``breathe`` 是 auto（待机循环）/ on（任何循环）/ off，循环的后半
    上半身下沉一格；``body_box`` 指定身体的框，或 ``body_lock`` auto（待机循环里不动的部分，不含头）/ off；
    ``closed_outline`` 碰到外面的格子都改成描边色，``line`` 是描边色 #rrggbb（默认 sprite 自己的，给了就是
    closed_outline）。
    输出：``flip`` 左右翻转，``trim`` 裁到画面用到的范围，``package`` 打包（``export.package``）。"""
    mode: str = "auto"
    pick: Sequence[int] | None = None
    count: int | None = None
    period: int | None = None
    start: int | None = None
    shortest: int | None = None
    longest: int | None = None
    first: int | None = None
    last: int | None = None
    ms: int | None = None
    ms_list: Sequence[int] | None = None
    total_ms: int | None = None
    loop: str | None = None
    events: Sequence[tuple[str, int]] = ()
    head_rows: int | None = None
    head_box: Sequence[int] | None = None
    breathe: str = "auto"
    body_box: Sequence[int] | None = None
    body_lock: str = "auto"
    closed_outline: bool = False
    line: str | None = None
    flip: bool = False
    trim: bool = True
    package: bool = True

    def check(self) -> None:
        """不依赖输入帧的检查；不对时抛 MotionError。"""
        if self.mode not in MODES:
            raise MotionError(f"mode is one of {', '.join(MODES)}")
        if self.loop is not None and self.loop not in LOOPS:
            raise MotionError(f"loop is one of {', '.join(LOOPS)}")
        if self.breathe not in ("auto", "on", "off"):
            raise MotionError("breathe is auto, on or off")
        if self.body_lock not in ("auto", "off"):
            raise MotionError("body_lock is auto or off")
        if self.line is not None and not _HEX.fullmatch(self.line):
            raise MotionError("line must be #rrggbb")
        if sum(v is not None for v in (self.ms, self.ms_list, self.total_ms)) > 1:
            raise MotionError("give one of ms, ms_list and total_ms")
        if self.head_rows and self.head_box:
            raise MotionError("give one of head_rows and head_box")


def choose_frames(options: FinishOptions, record: Mapping[str, Any],
                  frames: Sequence[U8]) -> tuple[list[int], dict[str, Any]]:
    """画面用哪些视频帧，以及是怎么挑的。"""
    count = len(frames)
    if options.pick:
        indices = [int(v) for v in options.pick]
        if any(not 0 <= i < count for i in indices):
            raise MotionError(f"pick names a frame outside 0..{count - 1}")
        return indices, {"mode": "named"}
    kind = record["job"].get("actionKind")
    mode = options.mode if options.mode != "auto" else (
        "action" if (options.first is not None or options.last is not None or kind != "loop") else "cycle")
    if mode == "cycle":
        fps = _fps(record["clip"]["fps"])
        shortest, longest = loop_lengths(record["job"].get("action"), fps, options.shortest, options.longest)
        cycle: dict[str, Any] = ({} if (options.period is not None and options.start is not None)
                                 else pg.find_cycle(frames, shortest, longest))
        period = options.period if options.period is not None else cycle["period"]
        if not period:
            raise MotionError("no loop was found in the clip; name the frames with pick, or use mode='action'")
        if options.start is not None:
            start = options.start
        elif options.period is not None:       # the given period's best closure
            first, last = pg.moving_span(frames)
            starts = [(pg.frame_distance(frames[i], frames[i + period]), i)
                      for i in range(first, max(first + 1, last - period)) if i + period < count]
            if not starts:
                raise MotionError(f"a period of {period} frames does not fit the clip's moving part")
            start = min(starts)[1]
        else:
            start = cycle["start"]
        n = options.count or 8
        if n > period:
            raise MotionError(f"count {n} is more than the cycle's {period} video frames")
        indices = pg.pick_cycle(start, period, n)
        if indices[-1] >= count:
            raise MotionError(f"a cycle of {period} frames from frame {start} runs past the clip's end")
        how: dict[str, Any] = {"mode": "cycle", "period": int(period), "start": int(start),
               "closure": int(pg.frame_distance(frames[start], frames[min(count - 1, start + period)])),
               "cycleSeconds": round(period / fps, 3), "shortest": int(shortest)}
        return indices, how
    if ((options.first is not None and not 0 <= options.first < count)
            or (options.last is not None and not 0 <= options.last < count)):
        raise MotionError(f"first and last are frames 0..{count - 1}")
    # a victory ends on its pose
    indices, moved = steer_picks(pg.pick_motion(frames, options.count or 6, options.first, options.last), record,
                                 frames, keep_last=options.last is not None or kind == "hold")
    how = {"mode": "action", "from": indices[0], "to": indices[-1]}
    if moved:
        how["moved"] = moved
    return indices, how


def durations_of(options: FinishOptions, n: int, how: Mapping[str, Any], fps: float) -> list[int]:
    """每张画面的时长（毫秒）。"""
    if options.ms_list:
        values = [int(v) for v in options.ms_list]
        if len(values) != n or min(values) < 1:
            raise MotionError(f"ms_list needs {n} whole durations of at least 1 ms")
        return values
    if options.total_ms is not None:
        try:
            return raster.frame_durations(options.total_ms, n)
        except ValueError as error:
            raise MotionError(str(error)) from None
    if options.ms is not None:
        if options.ms < 1:
            raise MotionError("ms is at least 1")
        return [options.ms] * n
    if how["mode"] == "cycle":
        return raster.frame_durations(max(n, core_files.round_half_up(1000.0 * how["period"] / fps)), n)
    return [ONESHOT_MS] * n


def events_of(options: FinishOptions, total_ms: int) -> list[dict[str, Any]]:
    """游戏事件（名字、在第几毫秒），检查名字不空、时间在这段之内。"""
    events: list[dict[str, Any]] = []
    for item in options.events:
        if (len(item) != 2 or not isinstance(item[0], str) or not item[0] or isinstance(item[1], bool)
                or not isinstance(item[1], int) or item[1] < 0):
            raise MotionError(f"an event is (NAME, MS) with a name and whole ms, not {item!r}")
        name, at = item
        if at > total_ms:
            raise MotionError(f"the event {name} at {at} ms lies after the clip's {total_ms} ms")
        events.append({"name": name, "atMs": at})
    return events


def clean_frame(frame: U8, sprite: U8, at: Sequence[int], *, head: Mask | None, line: Sequence[int] | None,
                closed: bool, body: Mask | None = None) -> dict[str, Any]:
    """把挑中的一帧收拾好（原地修改）：身体锁、头锁、去小岛、补单格的洞、闭合描边。"""
    report: dict[str, Any] = {}
    if body is not None and body.any():
        report["body"] = lock_body(frame, sprite, at, body)
    if head is not None and head.any():
        report["head"] = pg.head_lock(frame, sprite, head, at, line=line)
    report["islandCellsRemoved"] = pg.remove_islands(frame, 8)
    report["holesFilled"] = pg.fill_single_holes(frame)
    report["edgeCellsMadeLine"] = pg.close_outline(frame, line) if closed and line is not None else 0
    report["cells"] = int((frame[..., 3] > 0).sum())
    return report


def finish_motion(frames_dir: StrPath, output_dir: StrPath, *, name: str,
                  options: FinishOptions | None = None) -> dict[str, Any]:
    """从 ``read_clip`` 的输出目录 ``frames_dir`` 挑画面、清理、裁剪，在新目录 ``output_dir`` 里写出一套动作，
    ``name`` 是动作名（字母、数字、- 和 _；打包时检查）。选项见 ``FinishOptions``。

    返回报告（frames、videoFrames、durationsMs、loopPolicy、frameSize、anchor、picked、headLocked、bodyLocked、
    keyResidue、drift、breathed、warnings、review、package）。不对时抛 MotionError，什么也不写。"""
    opts = options or FinishOptions()
    opts.check()
    folder = Path(frames_dir)
    record, frames, sprite = load_frames(folder)
    if os.path.lexists(output_dir):
        raise MotionError(f"{output_dir} exists already; name a new folder (nothing is ever replaced)")
    fps = _fps(record["clip"]["fps"])
    indices, how = choose_frames(opts, record, frames)
    durations = durations_of(opts, len(indices), how, fps)
    events = events_of(opts, sum(durations))
    kind = record["job"].get("actionKind")
    loop = opts.loop or ("cycle" if (how["mode"] == "cycle" or kind == "loop") else "oneshot")
    line = _rgb(opts.line) if opts.line else None
    if opts.closed_outline and line is None:
        line = pg.outline_colour(sprite)
    size = (int(sprite.shape[1]), int(sprite.shape[0]))
    head: Mask | None = None
    if opts.head_rows:
        if not 0 < opts.head_rows < sprite.shape[0]:
            raise MotionError(f"head_rows is 1..{sprite.shape[0] - 1} rows of the sprite")
        head = np.zeros(sprite.shape[:2], dtype=bool)
        head[:opts.head_rows] = sprite[:opts.head_rows, :, 3] > 0
    elif opts.head_box:
        bx0, by0, bx1, by1 = _box(opts.head_box, "head_box", size)
        head = np.zeros(sprite.shape[:2], dtype=bool)
        head[by0:by1, bx0:bx1] = sprite[by0:by1, bx0:bx1, 3] > 0
    at = record["spriteAt"]
    body: Mask | None = None
    body_from = None
    if opts.body_box:
        bx0, by0, bx1, by1 = _box(opts.body_box, "body_box", size)
        body = np.zeros(sprite.shape[:2], dtype=bool)
        body[by0:by1, bx0:bx1] = sprite[by0:by1, bx0:bx1, 3] > 0
        body_from = "box"
    elif opts.body_lock == "auto" and how["mode"] == "cycle" and is_idle(record["job"].get("action")):
        body, body_from = still_body([frames[i] for i in indices], sprite, at, head), "auto"
    picked: list[U8] = []
    reports: list[dict[str, Any]] = []
    closed = bool(opts.closed_outline or opts.line)
    for n, index in enumerate(indices):
        # a drawing whose head cannot be locked is a boiled face: the nearest video frame whose head can be takes
        # its place (not among named frames: those are the caller's choice)
        near = [index + step for step in (1, -1, 2, -2)] if head is not None and not opts.pick else []
        for candidate in [index] + [i for i in near if 0 <= i < len(frames) and i not in indices]:
            frame = frames[candidate].copy()
            report = clean_frame(frame, sprite, at, head=head, line=line, closed=closed, body=body)
            if "head" not in report or report["head"]["locked"]:
                break
        else:
            candidate, frame = index, frames[index].copy()
            report = clean_frame(frame, sprite, at, head=head, line=line, closed=closed, body=body)
        report["videoFrame"] = int(candidate)
        if candidate != index:
            report["insteadOf"] = int(index)
            indices[n] = candidate
        picked.append(frame)
        reports.append(report)
    raw = [drift_of(frames[i], sprite, at) for i in indices]              # as the clip drew them
    drifts = [drift_of(frame, sprite, at) for frame in picked]            # as they ship: after the locks, before
    breathed: list[bool] | None = None                                    # the breath, the flip and the trim
    if opts.breathe == "on" and how["mode"] != "cycle":
        raise MotionError("breathe='on' is for a loop (an idle): it lowers the upper part in the loop's second half")
    idle_cycle = how["mode"] == "cycle" and is_idle(record["job"].get("action"))
    if opts.breathe == "on" or (opts.breathe == "auto" and idle_cycle):
        row = breath_drawing(sprite)[1]["rowTakenOut"]
        breathed = [n >= (len(picked) + 1) // 2 for n in range(len(picked))]
        for frame, lower in zip(picked, breathed, strict=True):
            if lower:
                breathe_drawing(frame, sprite, at, row)
        how["breath"] = {"rowTakenOut": int(row), "lowered": [n for n, lower in enumerate(breathed) if lower]}
    ax, ay = (float(v) for v in record["anchor"])
    cols, rows = (int(v) for v in record["canvas"])
    if opts.flip:
        picked = [np.ascontiguousarray(frame[:, ::-1]) for frame in picked]
        ax = cols - ax
    rest = np.zeros((rows, cols, 4), dtype=np.uint8)            # the sprite where it stands, for the review picture
    rest[at[1]:at[1] + sprite.shape[0], at[0]:at[0] + sprite.shape[1]] = sprite
    if opts.flip:
        rest = np.ascontiguousarray(rest[:, ::-1])
    trimmed = None
    if opts.trim:
        opaque = np.any([frame[..., 3] > 0 for frame in picked], axis=0)
        ys, xs = np.where(opaque)
        if len(xs) == 0:
            raise MotionError("the picked frames are empty")
        x0 = max(0, min(int(xs.min()) - 1, math.floor(ax)))
        y0 = max(0, min(int(ys.min()) - 1, math.floor(ay)))
        x1 = min(cols, max(int(xs.max()) + 2, math.ceil(ax)))
        y1 = min(rows, max(int(ys.max()) + 2, math.ceil(ay)))
        picked = [np.ascontiguousarray(frame[y0:y1, x0:x1]) for frame in picked]
        rest = np.ascontiguousarray(rest[y0:y1, x0:x1])
        ax, ay, cols, rows = ax - x0, ay - y0, x1 - x0, y1 - y0
        trimmed = [x0, y0, x1, y1]
    warnings: list[str] = []
    if is_idle(record["job"].get("action")) and float(np.mean(drifts)) > IDLE_DRIFT:
        warnings.append(f"the drawings differ from the sprite on {round(100 * float(np.mean(drifts)))} percent of its "
                        f"cells on average, after the locks (lost, added or visibly recoloured; up to "
                        f"{round(100 * max(drifts))}): the clip redrew the figure; breath keeps every cell, or make a "
                        "new take")
    locks = [r["head"] for r in reports if "head" in r]
    bodies = [r["body"] for r in reports if "body" in r]
    residue = own_colours_only(picked, sprite, line, record.get("keyColor") or "magenta")
    fields: dict[str, Any] = {"frames": {"path": str(folder), "sha256": core_files.sha256_file(folder / FRAMES_FILE)},
              "picked": how, "videoFrames": [int(i) for i in indices], "flipped": bool(opts.flip), "trimmedTo": trimmed,
              "headRows": opts.head_rows or None,
              "headBox": ",".join(str(v) for v in opts.head_box) if opts.head_box else None,
              "line": _hex(line) if line is not None else None, "closedOutline": closed,
              "bodyLock": {"from": body_from, "cells": int(body.sum())} if body is not None else None,
              "keyResidue": residue, "drift": drifts, "clipDrift": raw, "warnings": warnings, "clean": reports}

    def work(out: Path) -> dict[str, Any]:
        package = write_set(out, name, picked, durations, loop, events, (ax, ay), rest=rest,
                            labels=[f"{i}: {d} ms" for i, d in zip(indices, durations, strict=True)],
                            method=f"pixel_motion {how['mode']}: video frames {','.join(str(i) for i in indices)}",
                            key=record.get("keyColor") or "magenta", art_source="video", package=opts.package,
                            fields=fields, allow_residue=residue["ownColoursOnly"] and residue["leaningColours"] > 0)
        return {"status": "ok", "output": str(out), "metadata": str(out / "motion.json"), "name": name,
                "frames": len(picked), "videoFrames": [int(i) for i in indices], "durationsMs": durations,
                "loopPolicy": loop, "frameSize": [int(cols), int(rows)], "anchor": [ax, ay], "picked": how,
                "headLocked": [bool(lock["locked"]) for lock in locks] if locks else None,
                "bodyLocked": [bool(lock["locked"]) for lock in bodies] if bodies else None, "keyResidue": residue,
                "drift": {"mean": round(float(np.mean(drifts)), 4), "worst": max(drifts),
                          "clipMean": round(float(np.mean(raw)), 4)}, "breathed": breathed, "warnings": warnings,
                "review": str(out / "review.png"), "package": str(out / "package") if package else None}

    return _staged(output_dir, work)


def write_set(out: Path, name: str, drawings: Sequence[U8], durations: Sequence[int], loop: str,
              events: Sequence[Mapping[str, Any]], anchor: Sequence[float], *, rest: U8, labels: Sequence[str],
              method: str, key: str, art_source: str, package: bool, fields: dict[str, Any],
              allow_residue: bool = False) -> dict[str, Any] | None:
    """在新目录 ``out`` 里写一套动作：clean/frame_000.png …、strip.png、selection.json（forge-frame-selection/v2）、
    review.png（先是 ``rest``——sprite 站在原位，再是每张画面和它的标签）、package/（``export.package``，``package``
    为假时不打）和 motion.json（``fields`` 加上每套都有的：时长、循环方式、事件、画面大小和锚点——每张画面里脚的
    那一点）。返回打包的摘要或 None。

    包的背景色残留检查不过、而 ``allow_residue``（数到的是 sprite 自己的颜色，见 own_colours_only）时，带着记录
    在案的放行重打一次；别的拒绝照样抛 MotionError。"""
    rows, cols = drawings[0].shape[:2]
    ax, ay = (float(v) for v in anchor)
    durations = [int(d) for d in durations]
    (out / "clean").mkdir()
    for n, frame in enumerate(drawings):
        Image.fromarray(frame, "RGBA").save(out / "clean" / f"frame_{n:03d}.png")
    strip = Image.new("RGBA", (cols * len(drawings), rows), (0, 0, 0, 0))
    for n, frame in enumerate(drawings):
        strip.paste(Image.fromarray(frame, "RGBA"), (n * cols, 0))
    strip.save(out / "strip.png")
    hashes = [core_files.sha256_file(out / "clean" / f"frame_{n:03d}.png") for n in range(len(drawings))]
    selection = {"schema": SELECTION_SCHEMA, "sourceDirectory": "clean", "sourceHashes": hashes, "start": 0,
                 "endExclusive": len(drawings), "sourceIndices": list(range(len(drawings))), "durations_ms": durations,
                 "loopPolicy": loop, "events": list(events), "status": "selected", "method": method}
    _write_json(out / "selection.json", selection)
    per_row = min(len(drawings) + 1, REVIEW_COLUMNS)
    zoom = max(1, min(8, 1800 // (cols * per_row), 480 // rows))
    contact_sheet([rest, *drawings], ["sprite", *labels], zoom, per_row).save(out / "review.png")
    motion: dict[str, Any] = {"schema": MOTION_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
                              "name": name}
    motion.update(fields)
    motion.update({"durationsMs": durations, "totalMs": int(sum(durations)), "loopPolicy": loop, "events": list(events),
                   "frameSize": [int(cols), int(rows)], "anchor": [ax, ay], "strip": "strip.png",
                   "differenceToNext": [pg.frame_distance(drawings[i], drawings[(i + 1) % len(drawings)])
                                        for i in range(len(drawings))]})
    result: dict[str, Any] | None = None
    if package:

        def build(allow: bool) -> dict[str, Any]:
            return export.package(export.PackageOptions.create(
                out / "clean", out / "package", name=name, selection=out / "selection.json", source_size=(cols, rows),
                source_anchor=(ax, ay), pixel_art=True, sampling="nearest", resampler="nearest", formats="png",
                art_source=art_source, key=str(key), allow_key_residue=allow))

        overridden = False
        try:
            try:
                built = build(False)
            except export.QualityGateError as error:
                # the edge colours the residue gate counts are the sprite's own (own_colours_only): the package is
                # made again with the gate's recorded override; any other refusal stands
                if not (allow_residue and str(error).startswith("key residue:")):
                    raise
                built, overridden = build(True), True
        except (export.PackageError, forge_av.ForgeAVError, OSError, ValueError) as error:
            raise MotionError(f"package failed: {error} (nothing was written; pass package=False to get the cleaned "
                              "drawings without a package and look at them)") from None
        if isinstance(fields.get("keyResidue"), dict):
            fields["keyResidue"]["gateOverridden"] = overridden
            motion["keyResidue"] = fields["keyResidue"]
        motion["package"] = {"path": "package", "manifest": "package/animation.json", "qa": built.get("status"),
                             "residueOverridden": overridden}
        result = built
    _write_json(out / "motion.json", motion)
    return result


# --------------------------------------------------------------------------- measure (a walk, before it is picked)

NEARLY_SAME = 0.3         # a frame that changes less than this share of a typical step only repeats the frame before
ON_TWOS = 0.35            # this share of repeating frames says the clip is drawn on twos
BODY_REACH = 0.12         # of the sprite's width: the columns over the feet that are the body (a staff beside it
                          # is not)
FEET_REACH = 0.6          # of the sprite's width: how far from the feet's middle a foot is looked for
PINNED = 0.4              # an edge of the feet that stands at one place for this share of the drawings is no foot


def _feet_of(record: Mapping[str, Any], sprite: U8) -> tuple[float, int]:
    """脚的中间（列）和脚所在的行，在帧的画布上，按 sprite 自己的脚量。"""
    middle, row = pg.boots(sprite)
    return record["spriteAt"][0] + middle, int(record["spriteAt"][1] + row)


def _ground_runs(opaque: Mask, y: int, x0: int, x1: int) -> list[tuple[int, int]]:
    """x0 到 x1 之间、地面几行（脚所在行的上两行、这一行和下一行）里有格子的连续列段（首列，末列）。"""
    band = opaque[max(0, y - 2):y + 2, x0:x1 + 1].any(axis=0)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, on in enumerate([*band.tolist(), False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((x0 + start, x0 + i - 1))
            start = None
    return runs


def _is_pole(opaque: Mask, run: Sequence[int], y: int, need: int) -> bool:
    """地面上的这一段是不是杆子的脚（拄在地上的法杖、长矛）：最多四格宽，在地面几行之上细细地延续 ``need`` 行；
    腿会更早连到身体或袍子上。"""
    a, b = run
    if b - a + 1 > 4:
        return False
    rows, width = 0, opaque.shape[1]
    for r in range(max(0, y - 2) - 1, -1, -1):
        if not opaque[r, a:b + 1].any():
            break
        lo, hi = a, b
        while lo > 0 and opaque[r, lo - 1]:
            lo -= 1
        while hi < width - 1 and opaque[r, hi + 1]:
            hi += 1
        if hi - lo + 1 > 5:
            break
        rows += 1
    return rows >= need


def feet_series(frames: Sequence[U8], feet: Sequence[float], width: int,
                height: int | None = None) -> NDArray[np.int32]:
    """每帧：身体在脚所在行之上的高度，以及站在地上的东西的左、右边（离脚中间几格），在脚所在行的上两行、这一行和
    下一行里量。拄在地上的杆子（法杖）不算脚，除非地上没有别的东西。"""
    x, y = round(feet[0]), int(feet[1])
    body, reach = max(2, round(BODY_REACH * width)), max(8, round(FEET_REACH * width))
    need = max(6, round(0.12 * (height or 50)))
    out = np.zeros((len(frames), 3), dtype=np.int32)
    for n, frame in enumerate(frames):
        opaque = frame[..., 3] > 0
        rows = np.where(opaque[:, max(0, x - body):x + body + 1].any(axis=1))[0]
        out[n, 0] = int(y - rows.min() + 1) if len(rows) else 0
        runs = _ground_runs(opaque, y, max(0, x - reach), min(opaque.shape[1] - 1, x + reach))
        stands = [run for run in runs if not _is_pole(opaque, run, y, need)] or runs
        if stands:
            out[n, 1], out[n, 2] = stands[0][0] - x, stands[-1][1] - x
    return out


def facing_of(series: NDArray[np.int32]) -> str:
    """原地走的朝向：站着的脚慢慢往后，落脚时前沿往前跳，所以脚边缘的许多小步指向朝向的反面。"""
    small = np.concatenate([np.diff(series[:, 1]), np.diff(series[:, 2])])
    small = small[(small != 0) & (np.abs(small) <= 3)]
    return "right" if (small < 0).sum() >= (small > 0).sum() else "left"


def _pinned(edge: NDArray[np.float64]) -> bool:
    """脚的这条边是不是大多数时候站着不动（拖在地上的刀尖）？"""
    if not len(edge):
        return True
    values, counts = np.unique(np.round(edge), return_counts=True)
    most = values[counts.argmax()]
    return float((np.abs(edge - most) <= 1).mean()) > PINNED


def steps_by_lags(frames: Sequence[U8], first: int, last: int, shortest: int = 6, longest: int = 16) -> tuple[int, int]:
    """（一步几个视频帧，一对步子几个视频帧）：视频动的部分在哪个滞后最像它自己；视频太短时是 (0, 0)。"""
    lo, hi = first + 4, last - 4

    def cost(lag: int) -> float:
        pairs = [pg.frame_distance(frames[k], frames[k + lag]) for k in range(lo, hi - lag)]
        return float(np.mean(pairs)) if pairs else float("inf")

    costs = {lag: cost(lag) for lag in range(shortest, longest + 1)}
    if not costs or min(costs.values()) == float("inf"):
        return 0, 0
    step = min(costs, key=lambda lag: (costs[lag], lag))
    wide = {lag: cost(lag) for lag in range(round(1.6 * step), round(2.4 * step) + 1)}
    pair = min(wide, key=lambda lag: (wide[lag], abs(lag - 2 * step)))
    if wide[pair] == float("inf"):
        return step, 0
    return step, pair


def measure_walk(frames: Sequence[U8], feet: Sequence[float], width: int, fps: float, *, facing: str | None = None,
                 per_step: int = 4, height: int | None = None) -> dict[str, Any]:
    """挑帧之前从走路视频的帧里量出来的东西（见模块说明的 ``measure_walk_frames``）。"""
    count = len(frames)
    series = feet_series(frames, feet, width, height)
    facing = facing or facing_of(series)
    front = (series[:, 2] if facing == "right" else -series[:, 1]).astype(np.float64)
    back = (series[:, 1] if facing == "right" else -series[:, 2]).astype(np.float64)
    steps = [pg.frame_distance(frames[i], frames[i + 1]) for i in range(count - 1)]
    first, last = pg.moving_span(frames)
    typical = float(np.percentile(steps[first:last], 75)) if last > first else 0.0
    repeats = {i + 1 for i in range(first, last) if steps[i] < NEARLY_SAME * typical}
    kept = [k for k in range(first, last + 1) if k not in repeats]   # the drawings: a clip on twos shows each twice
    # a clip that stands still has no step
    lag_step, lag_pair = steps_by_lags(frames, first, last) if typical > 0 else (0, 0)
    # the footfalls: where the front edge of the feet is farthest forward. When something pins that edge (a blade's
    # tip that drags in front), the toe-offs: where the back edge is farthest back
    if not _pinned(front[kept]):
        marks, edge, sign = "footfalls (the front edge of the feet)", front[kept], 1.0
    elif not _pinned(back[kept]):
        marks, edge, sign = "toe-offs (the back edge of the feet)", back[kept], -1.0
    else:
        marks, edge, sign = "none (both edges of the feet stand still)", front[kept], 1.0
    peak = sign * edge
    high = float(np.percentile(peak, 75)) if len(kept) > 1 else 0.0
    falls = [k for j, k in enumerate(kept[:-1])
             if peak[j] >= peak[max(0, j - 1)] and peak[j] > peak[j + 1] and peak[j] >= high
             and peak[j] >= peak[max(0, j - 4):j + 5].max()] if typical > 0 and not marks.startswith("none") else []
    gaps = [b - a for a, b in itertools.pairwise(falls)]
    stride = float(np.median([front[k] - back[k] for k in falls])) if falls else 0.0
    # how fast the standing foot travels back: that edge over two drawings, where it falls steadily (a footfall
    # throws it forward and a foot that rolls makes it stand still for a drawing; the median leaves both out)
    moving = front if sign > 0 else back
    travel = [(moving[a] - moving[b]) / float(b - a) for a, b in zip(kept, kept[2:], strict=False)
              if 0 < moving[a] - moving[b] <= max(8.0, 0.5 * stride)]
    per_frame = float(np.median(travel)) if travel else 0.0
    even = bool(len(gaps) >= 2 and float(np.std(gaps)) <= 0.2 * float(np.mean(gaps))
                and (not lag_step or abs(float(np.median(gaps)) - lag_step) <= 0.25 * lag_step))
    step = float(np.median(gaps)) if even else (float(lag_step) if lag_step else None)
    warnings: list[str] = []
    result: dict[str, Any] = {
        "facing": facing, "frames": count, "fps": round(fps, 3), "movingSpan": [int(first), int(last)],
        "marks": marks, "footfalls": [int(k) for k in falls], "framesBetweenFootfalls": [int(g) for g in gaps],
        "evenSteps": even, "stepByLags": [int(lag_step), int(lag_pair)],
        "stepFrames": step, "stepSeconds": round(step / fps, 3) if step else None,
        "strideCells": round(stride, 1), "repeatingFrames": len(repeats),
        "onTwos": bool(len(repeats) > ON_TWOS * max(1, last - first)),
        "cellsBackPerFrame": round(per_frame, 2), "speedPxPerSecond": round(per_frame * fps, 1),
        "series": {"bodyHeight": [int(v) for v in series[:, 0]], "back": [int(v) for v in back],
                   "front": [int(v) for v in front]},
        "stepPair": None, "pick": None, "msList": None, "warnings": warnings}
    pairs = ([(pg.frame_distance(frames[a], frames[b]), a, b) for a, b in zip(falls, falls[2:], strict=False)]
             if even else [])
    closure: float
    start: int
    end: int
    if pairs:
        # of the pairs that close about as well as the best one: the pair whose two steps are most alike in length
        # (an even rhythm), and of those the latest (a walk has settled by then)
        least = min(pair[0] for pair in pairs)
        middle = dict(itertools.pairwise(falls))
        closure, start, end = min(
            (pair for pair in pairs if pair[0] <= 1.15 * least),
            key=lambda pair: (abs((middle[pair[1]] - pair[1]) - (pair[2] - middle[pair[1]])), -pair[1]))
        how = "from a footfall to the footfall after the next"
    elif lag_pair:
        # no steady marks: the stretch of a pair of steps' length (as the lags say) that closes best, at its start and
        # one frame on; the latest of those that are as good
        tried = [((pg.frame_distance(frames[s], frames[s + p])
                   + pg.frame_distance(frames[s + 1], frames[s + p + 1])) / 2.0, -s, s, s + p)
                 for p in (lag_pair - 1, lag_pair, lag_pair + 1) for s in range(first + 2, last - p - 2)]
        if not tried:
            tried = [(float(pg.frame_distance(frames[first], frames[min(count - 1, first + lag_pair)])), -first, first,
                      min(count - 1, first + lag_pair))]
        closure, _, start, end = min(tried)
        how = "the stretch of two steps' length that closes best (the feet's edges give no steady marks)"
        warnings.append("the feet's edges give no steady footfalls (a robe, a pole or a blade on the ground hides "
                        "them): the step is read from the lags at which the clip is like itself; look at legs.png")
    else:
        warnings.append("no step was found: this is no steady walk in place; look at the frames sheet and name the "
                        "frames yourself")
        return result
    distinct = [k for k in kept if start <= k < end]
    want = 2 * per_step
    if len(distinct) < want:
        warnings.append(f"the pair of steps holds only {len(distinct)} different drawings, fewer than {want}: "
                        "all of them are taken")
        picks = distinct
    else:
        picks = [distinct[int(k * len(distinct) / want)] for k in range(want)]
    holds = [b - a for a, b in zip(picks, [*picks[1:], end], strict=True)]
    result.update({"stepPair": {"from": int(start), "to": int(end), "cellsThatDiffer": round(closure), "how": how},
                   "pick": [int(k) for k in picks],
                   "msList": [max(1, core_files.round_half_up(1000.0 * hold / fps)) for hold in holds]})
    heights = series[picks, 0]
    if int(heights.max() - heights.min()) > 3:
        warnings.append(f"the body's height changes by {int(heights.max() - heights.min())} cells within the "
                        "pair of steps: a hop, not a walk; look at legs.png")
    return result


def legs_picture(frames: Sequence[U8], numbers: Sequence[int], feet: Sequence[float], width: int, height: int,
                 per_row: int = 4) -> Image.Image:
    """指定那几帧的下半身，放大，每张带号和地面线。"""
    x, y = round(feet[0]), int(feet[1])
    reach = max(8, round(FEET_REACH * width)) + 2
    above = max(8, round(0.55 * height))
    cw, ch = 2 * reach + 1, above + 3
    per_row = max(1, min(per_row, len(numbers)))
    zoom = max(2, min(12, 2000 // (per_row * cw)))
    rows = math.ceil(len(numbers) / per_row)
    page = Image.new("RGB", (per_row * cw * zoom, rows * (ch * zoom + 16)), (128, 128, 136))
    draw = ImageDraw.Draw(page)
    for n, number in enumerate(numbers):
        frame = frames[number]
        part = np.zeros((ch, cw, 4), dtype=np.uint8)
        x0, y0 = x - reach, y - above
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(frame.shape[1], x0 + cw), min(frame.shape[0], y0 + ch)
        if sx1 > sx0 and sy1 > sy0:
            part[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
        big = Image.fromarray(part, "RGBA").resize((cw * zoom, ch * zoom), Image.Resampling.NEAREST)
        px, py = (n % per_row) * cw * zoom, (n // per_row) * (ch * zoom + 16)
        page.paste(big, (px, py + 16), big)
        draw.text((px + 4, py + 2), f"frame {number}", fill=(255, 255, 255))
        ground = py + 16 + (above + 1) * zoom
        draw.line([(px, ground), (px + cw * zoom - 1, ground)], fill=(255, 255, 255))
    return page


def measure_walk_frames(frames_dir: StrPath, output_dir: StrPath, *, facing: str | None = None, per_step: int = 4,
                        show: Sequence[int] | None = None) -> dict[str, Any]:
    """挑帧之前量 ``read_clip`` 输出目录 ``frames_dir`` 里的走路或跑步，在新目录 ``output_dir`` 里写 measure.json
    和 legs.png（见模块说明）。

    - ``facing``：left / right（None：从脚读）；``per_step``：一步几张（默认 4，一对步子 8 张）。
    - ``show``：legs.png 里画哪几个视频帧（None：它会挑的那几帧）。

    报告里的 ``finish`` 是交给 ``FinishOptions`` 的 ``pick``、``ms_list``、``loop``（找不到步子时是 None）。
    不对时抛 MotionError。"""
    folder = Path(frames_dir)
    record, frames, sprite = load_frames(folder)
    fps = _fps(record["clip"]["fps"])
    feet = _feet_of(record, sprite)
    height, width = sprite.shape[:2]
    if facing is not None and facing not in ("left", "right"):
        raise MotionError("facing is left or right")
    if per_step < 2:
        raise MotionError("per_step is at least 2 drawings a step")
    found = measure_walk(frames, feet, width, fps, facing=facing, per_step=per_step, height=height)
    if show is not None:
        shown = [int(k) for k in show]
        if any(not 0 <= k < len(frames) for k in shown):
            raise MotionError(f"show names a frame outside 0..{len(frames) - 1}")
    else:
        shown = found["pick"] or found["footfalls"] or list(range(0, len(frames), max(1, len(frames) // 8)))[:8]
    finish = ({"pick": list(found["pick"]), "ms_list": list(found["msList"]), "loop": "cycle"} if found["pick"]
              else None)

    def work(out: Path) -> dict[str, Any]:
        legs_picture(frames, shown, feet, width, height).save(out / "legs.png")
        report: dict[str, Any] = {
            "schema": WALK_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
            "frames": {"path": str(folder), "sha256": core_files.sha256_file(folder / FRAMES_FILE)},
            "feet": {"middle": feet[0], "row": feet[1]}, "drawingsAStep": per_step, "legs": "legs.png",
            "legsShow": [int(k) for k in shown], "finish": finish,
            "look": "legs.png: the leg in front at one footfall must be the leg behind at the next. Legs that only "
                    "open and close, or a hop, cannot be mended by picking: make the walk from a side view."}
        report.update(found)
        _write_json(out / "measure.json", report)
        return {"status": "ok", "output": str(out), "metadata": str(out / "measure.json"),
                "legs": str(out / "legs.png"),
                "facing": found["facing"], "marks": found["marks"], "footfalls": found["footfalls"],
                "stepFrames": found["stepFrames"], "stepByLags": found["stepByLags"],
                "onTwos": found["onTwos"], "repeatingFrames": found["repeatingFrames"],
                "speedPxPerSecond": found["speedPxPerSecond"], "stepPair": found["stepPair"], "pick": found["pick"],
                "msList": found["msList"], "finish": finish, "warnings": found["warnings"]}

    return _staged(output_dir, work)


# --------------------------------------------------------------------------- breath (an idle made from the sprite)

LOWER_LEGS = (0.72, 0.88)     # of the height over the feet: the rows among which one is taken out
BREATH_MS = (620, 520)        # how long the sprite stands, and how long it is one cell lower


def breath_drawing(sprite: U8, rows: Sequence[int] | None = None) -> tuple[U8, dict[str, int]]:
    """上半身下沉一格的 sprite。从站在脚上的部分里去掉小腿的一行（和下一行最像的那行，去掉最不显眼）；它上面的
    全部下来一格；伸到这行以下却不站在脚上的部分（手里垂下的刀）整个下来，超出 sprite 最后一行的切掉。返回画面
    （sprite 的大小）和 ``{"rowTakenOut", "cost", "cellsThatChange"}``。"""
    sprite = np.asarray(sprite, np.uint8)
    opaque = sprite[..., 3] > 0
    runs, base = pg.feet_runs(sprite)
    if rows:
        lo, hi = (int(v) for v in rows)
    else:
        lo, hi = round(LOWER_LEGS[0] * (base + 1)), round(LOWER_LEGS[1] * (base + 1))
    lo, hi = max(1, lo), min(base, hi)
    if lo >= hi:
        raise MotionError(f"there is no row to take out between rows {lo} and {hi}: the sprite is too small for a "
                          "breath of one cell, or rows names no row above the feet")
    best: tuple[int, int, Mask] | None = None
    for row in range(lo, hi):
        stands = _standing(opaque, row, base, runs)
        if not stands[row].any():
            continue
        cost = int((stands[row] & (sprite[row] != sprite[row + 1]).any(axis=1)).sum())
        if best is None or cost < best[0]:
            best = (cost, row, stands)
    if best is None:
        raise MotionError("no row of the lower legs stands on the feet: name the rows with rows=(A, B)")
    cost, row, stands = best
    down = _lower(sprite, row, stands)
    return down, {"rowTakenOut": int(row), "cost": cost, "cellsThatChange": int((down != sprite).any(axis=2).sum())}


def _standing(opaque: Mask, row: int, base: int, runs: Sequence[Sequence[int]]) -> Mask:
    """从 ``row`` 往下站在脚上的格子：这行以下、碰到地面几行（``base`` 和它上一行）里脚的格段的那些连通块。"""
    feet = np.zeros_like(opaque)
    for x0, x1 in runs:
        feet[max(0, base - 1):base + 1, x0:x1 + 1] = opaque[max(0, base - 1):base + 1, x0:x1 + 1]
    below = opaque.copy()
    below[:row] = False
    stands = np.zeros_like(opaque)
    for group in pg.components(below):
        cells = np.asarray(group)
        if feet[cells[:, 0], cells[:, 1]].any():
            stands[cells[:, 0], cells[:, 1]] = True
    return stands


def _lower(image: U8, row: int, stands: Mask) -> U8:
    """``image`` 从站在脚上的部分里去掉第 ``row`` 行：它上面的一切、以及它下面不站在脚上的部分下来一格；
    最后一行以下什么也不放。"""
    opaque = image[..., 3] > 0
    down = np.zeros_like(image)
    stays = stands.copy()
    stays[:row + 1] = False
    down[stays] = image[stays]
    moves = opaque & ~stands
    moves[:row] = opaque[:row]
    moves[image.shape[0] - 1] = False
    ys, xs = np.where(moves)
    down[ys + 1, xs] = image[ys, xs]
    return down


def breathe_drawing(frame: U8, sprite: U8, at: Sequence[int], row: int) -> U8:
    """给视频的一张画面加上 sprite 的呼吸（原地修改）：在 sprite 站在画面 ``at`` 处的地方去掉 sprite 小腿的第
    ``row`` 行（sprite 的行号，breath_drawing 选的那行），上半身连同视频里晃动的头发、尾巴、衣服下沉一格，脚不动。"""
    runs, base = pg.feet_runs(sprite)
    x, y = (int(v) for v in at)
    canvas_runs = [(x0 + x, x1 + x) for x0, x1 in runs]
    stands = _standing(frame[..., 3] > 0, row + y, base + y, canvas_runs)
    frame[...] = _lower(frame, row + y, stands)
    return frame


def breath_idle(sprite: StrPath, output_dir: StrPath, *, name: str, rows: Sequence[int] | None = None,
                durations: Sequence[int] | None = None, key: str | None = None, package: bool = True) -> dict[str, Any]:
    """不用视频，用 sprite 本身做一个待机（sprite 和上半身下沉一格的 sprite），在新目录 ``output_dir`` 里写出和
    ``finish_motion`` 一样的一套。

    - ``rows``：(A, B)，从 sprite 的第 A 行到第 B 行（不含）里挑一行去掉（None：小腿）。
    - ``durations``：两个时长（毫秒），先 sprite 后下沉（None：BREATH_MS）。
    - ``key``：sprite 当初的底色，给包的残留检查：magenta、green、blue、#rrggbb 或 none（None：sprite 旁边同名
      .json 记录里的 ``key``，没有就是 auto）。
    - ``package``：打包（``export.package``）。

    返回报告（frames、durationsMs、loopPolicy、frameSize、anchor、rowTakenOut、cellsThatChange、review、package）。
    不对时抛 MotionError。"""
    path = Path(sprite)
    if not path.is_file():
        raise MotionError(f"{path} does not exist")
    try:
        cells = np.asarray(Image.open(path).convert("RGBA")).copy()
    except OSError as error:
        raise MotionError(f"cannot read {path.name}: {error}") from None
    cells[..., 3] = np.where(cells[..., 3] > 127, 255, 0)
    if not (cells[..., 3] > 0).any():
        raise MotionError(f"{path.name} is empty")
    cells = np.ascontiguousarray(pg.crop_to_figure(cells))
    if rows is not None and len(rows) != 2:
        raise MotionError("rows is A,B: the sprite's rows among which one is taken out (A up to, not including, B)")
    if durations is not None:
        times = [int(v) for v in durations]
        if len(times) != 2 or min(times) < 1:
            raise MotionError("durations are two whole durations in ms: the sprite, then the breath")
    else:
        times = list(BREATH_MS)
    if os.path.lexists(output_dir):
        raise MotionError(f"{output_dir} exists already; name a new folder (nothing is ever replaced)")
    down, report = breath_drawing(cells, rows)
    middle, base = pg.boots(cells)
    # one empty cell around, as finish leaves
    drawings = [np.pad(drawing, ((1, 1), (1, 1), (0, 0))) for drawing in (cells, down)]
    anchor = (middle + 0.5 + 1, base + 1 + 1)
    chosen = key
    if chosen is None:          # the record pixel_look.py wrote beside the sprite names its key colour
        beside = path.with_suffix(".json")
        try:
            chosen = (str(json.loads(beside.read_text(encoding="utf-8")).get("key") or "auto") if beside.is_file()
                      else "auto")
        except (ValueError, OSError, AttributeError):
            chosen = "auto"
    fields: dict[str, Any] = {"frames": None, "picked": {"mode": "breath", **report}, "videoFrames": [],
                              "flipped": False, "trimmedTo": None,
                              "madeFrom": {"sprite": str(path), "sha256": core_files.sha256_file(path)}}

    def work(out: Path) -> dict[str, Any]:
        built = write_set(out, name, drawings, times, "cycle", [], anchor, rest=drawings[0],
                          labels=[f"sprite: {times[0]} ms", f"breath: {times[1]} ms"],
                          method=f"pixel_motion breath: row {report['rowTakenOut']} taken out", key=chosen,
                          art_source="mixed", package=package, fields=fields)
        return {"status": "ok", "output": str(out), "metadata": str(out / "motion.json"), "name": name, "frames": 2,
                "durationsMs": times, "loopPolicy": "cycle",
                "frameSize": [int(cells.shape[1]) + 2, int(cells.shape[0]) + 2], "anchor": [anchor[0], anchor[1]],
                "rowTakenOut": report["rowTakenOut"], "cellsThatChange": report["cellsThatChange"],
                "review": str(out / "review.png"), "package": str(out / "package") if built else None}

    return _staged(output_dir, work)
