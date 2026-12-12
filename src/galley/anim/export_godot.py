"""把打好的动画包（animation.json 3.0 + PNG 图集）导出成 Godot 4 的 SpriteFrames。

一个包是一个动作（idle、walk、attack……），几个包合成一份 ``<name>.tres``（SpriteFrames，每个动作一个
animation，帧是图集页上的 AtlasTexture 区域）和一个 ``<name>.tscn``（一个 AnimatedSprite2D 节点用它，
``offset`` 让锚点落在节点原点）。图集页原样复制过去，不重新编码像素。

时间：动画的 ``speed`` 是包的精确帧率，每帧的 ``duration`` 是 ``durationsMs x speed / 1000``，所以 Godot
播放的毫秒数就是 durationsMs。带 tickExpansion 的包（不均匀的整 tick 时长为视频展开成了重复帧）改回按原来的
帧导出：``speed`` 是 tick 帧率，``duration`` 是每帧的 tick 数。写完后把 .tres 和 .tscn 读回来核对名字、循环、
每帧的像素和时长，对不上就什么也不发布。

只保证生成的文本资源结构正确、能被本模块读回；没有在 Godot 编辑器里实际打开验证过。

上游：generate2dsprite/scripts/export_engine.py 的 Godot SpriteFrames 部分（agent-sprite-forge 0.7.0）；
上游读的是 sprite 构建结果，这里改成读本仓库的动画包。
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from galley.anim import export
from galley.core import files as core_files
from galley.image import raster

Frame = npt.NDArray[np.uint8]

GODOT_SCHEMA = "galley.godot_spriteframes.v1"
# Godot enums: CanvasItem.TextureFilter (2D).
GODOT_FILTER_2D = {"nearest": 1, "linear": 2}
ROUND_TRIP_MS_TOLERANCE = 1e-6
TICK_MS_TOLERANCE = 1.0
ANCHOR_TOLERANCE_PX = 1e-6
_NAME = re.compile(r"[A-Za-z0-9_-]+")


class GodotExportError(ValueError):
    """输入不能导出（包过期、动作重名、锚点不一致），或读回核对失败。"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GodotExportError(message)


@dataclass(frozen=True)
class _Clip:
    """一个包读出来的动作：名字、循环、帧（图集里的格子号）和 Godot 时间。"""
    name: str
    folder: Path
    manifest: dict[str, Any]
    loop: bool
    cells: list[int]                 # 每个播放帧用图集里的第几格
    durations_ms: list[int]          # 每个播放帧的毫秒
    speed: float
    relative: list[float]            # 每个播放帧的 Godot duration
    basis: str
    tolerance_ms: float


def _load_clip(path: Path) -> _Clip:
    folder = path.parent if path.name == export.MANIFEST_FILE else path
    manifest_path = folder / export.MANIFEST_FILE
    try:
        manifest = core_files.read_json(manifest_path, strict=True)
    except FileNotFoundError:
        raise GodotExportError(f"no {export.MANIFEST_FILE} in {folder.name}") from None
    _require(isinstance(manifest, dict) and manifest.get("schemaVersion") == export.SCHEMA_VERSION,
             f"{folder.name}: Godot export reads animation.json {export.SCHEMA_VERSION} packages")
    name = manifest.get("name")
    _require(isinstance(name, str) and _NAME.fullmatch(name) is not None, f"{folder.name}: package name is invalid")
    stale = [record.get("file") for role, record in export.package_media(manifest) if role in ("poster", "atlas")
             and not ((folder / str(record.get("file", ""))).is_file()
                      and core_files.sha256_file(folder / str(record["file"])) == record.get("sha256"))]
    _require(not stale, f"{name}: {', '.join(map(str, stale))} changed since the package was made; repackage it")
    durations = [int(d) for d in manifest["durationsMs"]]
    count = len(durations)
    _require(count == manifest.get("frameCount"), f"{name}: durationsMs does not match frameCount")
    expansion = manifest.get("tickExpansion")
    if isinstance(expansion, dict):
        ticks = [int(t) for t in expansion["ticks"]]
        rate = export.parse_rate(expansion["rate"], f"{name} tickExpansion rate", export.MAX_FPS)
        starts = [0, *np.cumsum(ticks)[:-1].tolist()]
        _require(sum(ticks) == count, f"{name}: tickExpansion ticks do not add up to frameCount")
        return _Clip(name, folder, manifest, bool(manifest["loop"]), [int(s) for s in starts],
                     [int(d) for d in expansion["authoredDurationsMs"]], float(rate), [float(t) for t in ticks],
                     f"ticks at {export.rational(rate)} fps", TICK_MS_TOLERANCE)
    fps = export.manifest_fps(manifest)
    relative = [float(Fraction(d) * fps / 1000) for d in durations]
    return _Clip(name, folder, manifest, bool(manifest["loop"]), list(range(count)), durations, float(fps), relative,
                 f"package rate {export.rational(fps)} fps", ROUND_TRIP_MS_TOLERANCE)


def _check_shared_anchor(clips: Sequence[_Clip]) -> tuple[float, float]:
    """一个节点只有一个 offset：所有动作的锚点（编码像素）和原画缩放必须一样。"""
    first = clips[0].manifest
    anchor = [float(v) for v in first["encodedAnchor"]]
    scale = float(first["sourceRect"][2]) / float(first["contentSize"][0])
    for clip in clips[1:]:
        other = [float(v) for v in clip.manifest["encodedAnchor"]]
        _require(all(abs(a - b) <= ANCHOR_TOLERANCE_PX for a, b in zip(anchor, other, strict=True)),
                 f"{clip.name}: encodedAnchor {other} differs from {clips[0].name} {anchor}; one AnimatedSprite2D "
                 "needs every action packaged on the same registration")
        ratio = float(clip.manifest["sourceRect"][2]) / float(clip.manifest["contentSize"][0])
        _require(abs(ratio - scale) <= 1e-9 * max(1.0, scale),
                 f"{clip.name}: source units per pixel {ratio:g} differ from {clips[0].name} {scale:g}")
    return anchor[0], anchor[1]


# --------------------------------------------------------------------------- Godot text resources

def _gd_number(value: float) -> str:
    value = float(value)
    _require(math.isfinite(value), "Godot resources cannot store NaN or infinity")
    if value.is_integer() and abs(value) < 1e15:
        return f"{value:.1f}"
    text = repr(value)
    return text if "e" not in text else f"{value:.12f}".rstrip("0")


def _gd_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _gd_node_name(text: str) -> str:
    return re.sub(r'[.:@/"%\s]+', "_", text).strip("_") or "Sprite"


def spriteframes_text(textures: Sequence[tuple[str, str]],
                      regions: Sequence[tuple[str, str, tuple[int, int, int, int]]],
                      animations: Sequence[dict[str, Any]]) -> str:
    """Godot 4 SpriteFrames 的 .tres 文本。

    textures：(id, 相对 .tres 的路径)；regions：AtlasTexture 子资源 (id, 贴图 id, (x, y, w, h))；
    animations：{name, loop, speed, frames: [(贴图引用, 相对时长)]}。
    """
    lines = [f'[gd_resource type="SpriteFrames" load_steps={len(textures) + len(regions) + 1} format=3]', ""]
    lines += [f'[ext_resource type="Texture2D" path={_gd_string(path)} id={_gd_string(ident)}]'
              for ident, path in textures]
    lines.append("")
    for ident, texture, (x, y, w, h) in regions:
        lines += [f"[sub_resource type=\"AtlasTexture\" id={_gd_string(ident)}]", f'atlas = ExtResource("{texture}")',
                  f"region = Rect2({x}, {y}, {w}, {h})", "filter_clip = true", ""]
    blocks = []
    for animation in animations:
        frames = ", ".join(f'{{\n"duration": {_gd_number(duration)},\n"texture": {reference}\n}}'
                           for reference, duration in animation["frames"])
        blocks.append(f'{{\n"frames": [{frames}],\n"loop": {"true" if animation["loop"] else "false"},\n'
                      f'"name": &{_gd_string(animation["name"])},\n"speed": {_gd_number(animation["speed"])}\n}}')
    lines += ["[resource]", "animations = [" + ", ".join(blocks) + "]"]
    return "\n".join(lines) + "\n"


def scene_text(node_type: str, node_name: str, frames_path: str, properties: dict[str, str]) -> str:
    """一个节点的 Godot 4 场景，节点用 ``frames_path``（相对场景）处的 SpriteFrames。"""
    lines = ["[gd_scene load_steps=2 format=3]", "",
             f'[ext_resource type="SpriteFrames" path={_gd_string(frames_path)} id="1_frames"]', "",
             f'[node name={_gd_string(node_name)} type="{node_type}"]']
    lines += [f"{key} = {value}" for key, value in properties.items()]
    return "\n".join(lines) + "\n"


_GD_TOKEN = re.compile(r'\s*(?:(?P<string>&?"(?:[^"\\]|\\.)*")|(?P<number>-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
                       r'|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<punct>[\[\]{}(),:=]))', re.S)
_GD_TRAILING_SPACE = re.compile(r"\s*\Z")
_GD_HEADER = re.compile(r"^\[(?P<tag>\w+)(?P<attributes>[^\]\n]*)\]\s*$", re.M)
_GD_ATTRIBUTE = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*"|-?\d+)')


class _GodotParser:
    """Recursive-descent reader for the Godot 4 text-resource syntax this module writes (the round trip)."""

    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        position = 0
        while (match := _GD_TOKEN.match(text, position)) is not None:
            kind = match.lastgroup or ""
            self.tokens.append((kind, match.group(kind)))
            position = match.end()
        _require(_GD_TRAILING_SPACE.match(text, position) is not None,
                 f"unexpected text in a Godot resource: {text[position:position + 20].strip()!r}")
        self.index = 0

    def peek(self) -> str | None:
        return self.tokens[self.index][1] if self.index < len(self.tokens) else None

    def take(self, expected: str | None = None) -> tuple[str, str]:
        _require(self.index < len(self.tokens) and expected in (None, self.tokens[self.index][1]),
                 f"malformed Godot resource: expected {expected!r} at token {self.index}")
        self.index += 1
        return self.tokens[self.index - 1]

    def items(self, closer: str, read: Callable[[], None]) -> None:
        while self.peek() not in (closer, None):
            read()
            if self.peek() == ",":
                self.take(",")
        self.take(closer)

    def value(self) -> Any:
        kind, text = self.take()
        if kind == "string":
            body = json.loads(text.lstrip("&"))
            return ("StringName", body) if text.startswith("&") else body
        if kind == "number":
            return float(text) if any(c in text for c in ".eE") else int(text)
        if kind == "name":
            if text in ("true", "false", "null"):
                return {"true": True, "false": False, "null": None}[text]
            arguments: list[Any] = []
            self.take("(")
            self.items(")", lambda: arguments.append(self.value()))
            return (text, arguments)
        if text == "[":
            array: list[Any] = []
            self.items("]", lambda: array.append(self.value()))
            return array
        _require(text == "{", f"malformed Godot resource: unexpected {text!r}")
        mapping: dict[Any, Any] = {}

        def entry() -> None:
            key = self.value()
            self.take(":")
            mapping[key] = self.value()
        self.items("}", entry)
        return mapping


def parse_godot_resource(text: str) -> list[dict[str, Any]]:
    """把 .tres/.tscn 读成 [{tag, attributes, properties}]，值都解析好。"""
    matches = list(_GD_HEADER.finditer(text))
    _require(len(matches) > 0 and text[:matches[0].start()].strip() == "",
             "a Godot resource must start with a [header]")
    sections = []
    for number, match in enumerate(matches):
        attributes = {key: json.loads(value) if value.startswith('"') else int(value)
                      for key, value in _GD_ATTRIBUTE.findall(match.group("attributes"))}
        end = matches[number + 1].start() if number + 1 < len(matches) else len(text)
        parser = _GodotParser(text[match.end():end])
        properties = {}
        while parser.peek() is not None:
            key = parser.take()[1]
            parser.take("=")
            properties[key] = parser.value()
        sections.append({"tag": match.group("tag"), "attributes": attributes, "properties": properties})
    return sections


# --------------------------------------------------------------------------- export

def _atlas_cells(clip: _Clip) -> list[tuple[str, tuple[int, int, int, int]]]:
    """包里每个格子在哪页图集（文件名）的哪个矩形，按格子号排。"""
    fallback = clip.manifest["fallback"]
    width, height = (int(v) for v in fallback["cellSize"])
    cells: list[tuple[str, tuple[int, int, int, int]]] = []
    for page in sorted(fallback["pages"], key=lambda p: int(p["firstFrame"])):
        _require(int(page["firstFrame"]) == len(cells), f"{clip.name}: atlas pages do not cover the frames in order")
        columns = int(page["columns"])
        for k in range(int(page["frameCount"])):
            row, col = divmod(k, columns)
            cells.append((str(page["file"]), (col * width, row * height, width, height)))
    _require(len(cells) == len(clip.manifest["durationsMs"]), f"{clip.name}: the atlas holds the wrong frame count")
    return cells


def export_godot(packages: Sequence[str | os.PathLike[str]], out_dir: str | os.PathLike[str], *,
                 name: str = "sprite", default: str | None = None) -> dict[str, Any]:
    """把几个动画包合成一份 Godot 4 SpriteFrames（``<name>.tres``）和一个 AnimatedSprite2D 场景
    （``<name>.tscn``），图集页复制到同一目录。``out_dir`` 必须还不存在（先写在旁边，核对通过才发布）。

    ``packages`` 是包目录或 animation.json；每个包是一个动作，动作名取包的 ``name``，不能重复；所有包的锚点
    （encodedAnchor）和原画缩放必须一样。``default`` 是自动播放的动作，默认 idle（有的话）否则第一个。
    返回报告：``output``、``spriteFrames``、``scene``、``textures``（复制的图集）、``default``、
    ``offset``、``sourceUnitsPerPixel``、``textureFilter``，以及每个动作的 ``frames``、``speed``、``loop``、
    ``basis``、``relativeDurations``。
    """
    _require(_NAME.fullmatch(name) is not None, "name must contain only letters, digits, hyphens and underscores")
    _require(len(packages) > 0, "export needs at least one package")
    _require(not os.path.lexists(out_dir), f"out_dir already exists: {Path(out_dir).name}")
    clips = [_load_clip(Path(p)) for p in packages]
    names = [clip.name for clip in clips]
    _require(len(set(names)) == len(names), f"two packages share an action name: {names}")
    chosen = default or ("idle" if "idle" in names else names[0])
    _require(chosen in names, f"default animation {chosen!r} is not among {names}")
    ax, ay = _check_shared_anchor(clips)
    samplings = {str(clip.manifest.get("sampling", "linear")) for clip in clips}
    sampling = "nearest" if samplings == {"nearest"} else "linear"
    first = clips[0].manifest
    units = float(first["sourceRect"][2]) / float(first["contentSize"][0])

    textures: list[tuple[str, str]] = []
    texture_ids: dict[tuple[str, str], str] = {}
    regions: list[tuple[str, str, tuple[int, int, int, int]]] = []
    animations: list[dict[str, Any]] = []
    for number, clip in enumerate(clips):
        cells = _atlas_cells(clip)
        region_ids: dict[int, str] = {}
        for cell in sorted(set(clip.cells)):
            page, rect = cells[cell]
            key = (clip.name, page)
            if key not in texture_ids:
                texture_ids[key] = f"{len(textures) + 1}_atlas"
                textures.append((texture_ids[key], page))
            region_ids[cell] = f"AtlasTexture_c{number}f{cell}"
            regions.append((region_ids[cell], texture_ids[key], rect))
        animations.append({"name": clip.name, "loop": clip.loop, "speed": clip.speed,
                           "frames": [(f'SubResource("{region_ids[cell]}")', duration)
                                      for cell, duration in zip(clip.cells, clip.relative, strict=True)]})
    frames_name, scene_name = f"{name}.tres", f"{name}.tscn"
    properties = {
        "texture_filter": str(GODOT_FILTER_2D[sampling]),
        "sprite_frames": 'ExtResource("1_frames")',
        "animation": "&" + _gd_string(chosen),
        "autoplay": _gd_string(chosen),
        "centered": "false",
        "offset": f"Vector2({_gd_number(-ax)}, {_gd_number(-ay)})",
    }
    with core_files.staged_output(Path(out_dir)) as stage:
        for clip in clips:
            for page in sorted({page for (owner, page) in texture_ids if owner == clip.name}):
                shutil.copyfile(clip.folder / page, stage / page)
        (stage / frames_name).write_text(spriteframes_text(textures, regions, animations), encoding="utf-8")
        (stage / scene_name).write_text(scene_text("AnimatedSprite2D", _gd_node_name(name), frames_name, properties),
                                        encoding="utf-8")
        worst = _verify_spriteframes(stage / frames_name, clips)
        _verify_scene(stage / scene_name, chosen, (-ax, -ay), GODOT_FILTER_2D[sampling])
    output = Path(out_dir).resolve()
    return {
        "schema": GODOT_SCHEMA, "output": str(output), "spriteFrames": str(output / frames_name),
        "scene": str(output / scene_name), "textures": [page for _, page in textures], "default": chosen,
        "offset": [-ax, -ay], "sourceUnitsPerPixel": units, "textureFilter": sampling,
        "durationErrorMs": worst,
        "animations": [{"name": clip.name, "frames": len(clip.cells), "speed": clip.speed, "loop": clip.loop,
                        "basis": clip.basis, "relativeDurations": clip.relative} for clip in clips],
    }


def _texture_pixels(sections: Sequence[dict[str, Any]], folder: Path) -> dict[str, Frame]:
    images: dict[str, Frame] = {}
    for section in sections:
        if section["tag"] == "ext_resource":
            path = folder / section["attributes"]["path"]
            _require(path.is_file(), f"{section['attributes']['path']} referenced by the SpriteFrames does not exist")
            images[section["attributes"]["id"]] = np.asarray(raster.load_rgba(path)[0])
    pixels: dict[str, Frame] = {}
    for section in sections:
        if section["tag"] == "sub_resource":
            (_, (atlas_id,)), (_, rect) = section["properties"]["atlas"], section["properties"]["region"]
            x, y, w, h = (int(v) for v in rect)
            pixels[section["attributes"]["id"]] = images[atlas_id][y:y + h, x:x + w]
    return pixels


def _verify_spriteframes(tres: Path, clips: Sequence[_Clip]) -> float:
    """把 .tres 读回来：名字、循环、每帧的像素，以及 毫秒 = duration / speed。返回最大的时长误差（毫秒）。"""
    sections = parse_godot_resource(tres.read_text(encoding="utf-8"))
    header = sections[0]
    _require(header["tag"] == "gd_resource" and header["attributes"].get("type") == "SpriteFrames"
             and header["attributes"].get("load_steps") == len(sections) - 1,
             f"{tres.name}: header or load_steps is wrong")
    pixels = _texture_pixels(sections, tres.parent)
    animations = next(s for s in sections if s["tag"] == "resource")["properties"]["animations"]
    _require([a["name"] for a in animations] == [("StringName", c.name) for c in clips],
             f"{tres.name}: animation names differ from the packages")
    worst = 0.0
    for animation, clip in zip(animations, clips, strict=True):
        _require(animation["loop"] is clip.loop and len(animation["frames"]) == len(clip.cells),
                 f"{tres.name}: animation {clip.name} loop or frame count differs")
        reference = export.atlas_frames(clip.folder, clip.manifest)
        for frame, cell, duration in zip(animation["frames"], clip.cells, clip.durations_ms, strict=True):
            kind, (ident,) = frame["texture"]
            _require(kind == "SubResource" and np.array_equal(pixels[ident], reference[cell]),
                     f"{tres.name}: animation {clip.name} shows the wrong pixels for frame {cell}")
            error = abs(frame["duration"] / animation["speed"] * 1000 - duration)
            _require(error <= clip.tolerance_ms, f"{tres.name}: animation {clip.name} drifts {error:.6f} ms")
            worst = max(worst, error)
    return worst


def _verify_scene(scene: Path, animation: str, offset: tuple[float, float], texture_filter: int) -> None:
    """把 .tscn 读回来，核对节点和它的属性。"""
    sections = parse_godot_resource(scene.read_text(encoding="utf-8"))
    node = next((s for s in sections if s["tag"] == "node"), None)
    _require(node is not None and node["attributes"].get("type") == "AnimatedSprite2D",
             f"{scene.name}: no AnimatedSprite2D node")
    assert node is not None
    resource = next(s for s in sections if s["tag"] == "ext_resource")
    _require((scene.parent / resource["attributes"]["path"]).is_file(),
             f"{scene.name}: the SpriteFrames path is broken")
    found = node["properties"]
    _require(found.get("animation") == ("StringName", animation) and found.get("autoplay") == animation
             and found.get("centered") is False and found.get("texture_filter") == texture_filter,
             f"{scene.name}: node properties differ from the export")
    kind, values = found.get("offset", (None, []))
    _require(kind == "Vector2" and all(abs(a - b) < 1e-9 for a, b in zip(values, offset, strict=True)),
             f"{scene.name}: offset is {found.get('offset')}")
