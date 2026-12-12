"""OKLab 调色板工具：给模型、视频和代码做出来的像素画管住颜色。

上游：shared/forge_palette.py（agent-sprite-forge 0.7.0，API 版本 1）。

* ``to_oklab`` / ``from_oklab``：sRGB 0..255 和 OKLab（Ottosson 2020）互转。``to_oklab`` 和
  ``galley.anim.matte`` 私有的 ``_to_oklab`` 逐步运算完全相同（float32、同样的矩阵），两者可以合并而不改结果。
* ``build_palette``：在样本的不重复颜色上做确定的加权 k-means++（OKLab 空间），支持保留色（固定不学）、
  覆盖跳过（保留色已经照顾到的样本不再拉学习色）、颜色不多于要求时原样给出。
* ``nearest_index``、``quantize_image``、``render_indices``：像素和调色板序号互转。``quantize_sequence``
  加上 game-opus55 ``pixelate.py`` 的时间迟滞：上一帧的颜色和最佳匹配相差不到 ``margin`` 时沿用上一帧的序号，
  透明度含糊时沿用上一帧的不透明度。``cleanup_orphans``、``cleanup_alpha`` 去掉容易闪的碎点；
  ``flip_stats`` 量闪烁。
* ``save_indexed_png`` 写索引色 PNG（tRNS 标一个透明序号）；``read_palette`` / ``write_palette`` 读写
  palette.v1 JSON、GIMP ``.gpl``、Lospec ``.hex``、JASC ``.pal``（还能从色板 PNG 读）。
* ``fit_report``、``lock_palette``、``lock_view``：给一组源图锁定调色板，之后调色板扩充了，这些源图的输出
  也逐字节不变。
* ``variant_colors``、``luts``、``lut_image``、``palettize_lut``：换色查找表的各行（受击闪白、冰冻、剪影、
  换皮）和 RGB 到调色板的查找条。
* ``detect_grid``：找放大图里逻辑像素的格子，结果和 codeart_core.detect_grid 一样。

约定：图是 8 位直通透明度的 RGBA（``H x W x 4`` 的 uint8 数组、Pillow 图或 PNG 路径）。序号图是
``H x W`` 的 uint8 数组，调色板的 ``transparent_index``（默认 255）表示透明。距离是 OKLab 欧氏距离（dE），
0.02 大约是一个看得出的台阶。距离相同时取序号小的。这里没有逐像素的 Python 循环。
"""

from __future__ import annotations

import dataclasses
import functools
import io
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from galley.core import files
from galley.core.files import StrPath
from galley.image import raster

FORGE_PALETTE_API_VERSION = "1"

PALETTE_SCHEMA = "generate2dsprite.palette.v1"
PALETTE_LOCK_SCHEMA = "generate2dsprite.palette_lock.v1"
PALETTE_LUTS_SCHEMA = "generate2dsprite.palette_luts.v1"

DEFAULT_TRANSPARENT_INDEX = 255
HYSTERESIS_MARGIN = 4e-4        # squared OKLab distance: dE 0.02, below a visible step (game-opus55)
ALPHA_BAND = (0.4, 0.6)         # ambiguous coverage: a pixel keeps last frame's opacity in here
COVER_DELTA_E = 0.03            # a sample this close to a reserved colour is already served
STILL_DELTA_E = 0.02            # flip_stats: a source pixel that moved less than this is still

PALETTE_FORMATS = ("json", "gpl", "hex", "pal")
VARIANT_KINDS = ("hitflash", "frozen", "silhouette", "skin")
LUT_WIDTH = 256

_FROZEN_LIGHTNESS = (0.3, 0.7)          # L' = 0.3 + 0.7 L: frozen art is pale but keeps its contrast
_FROZEN_KEEP_CHROMA = 0.3               # share of the original (a, b) kept
_FROZEN_ICE_AB = (-0.03, -0.065)        # cool cyan-blue (OKLab hue about 245 degrees)
_CHUNK_PAIRS = 1 << 21                  # colour x palette distances per block
_KMEANS_BIN_SHIFT = 3                   # 5 bits per channel when the unique colours exceed max_samples

type RGB = tuple[int, int, int]
type IndexMap = NDArray[np.uint8]


class PaletteError(ValueError):
    """调色板、调色板文件、锁或序号图不对。消息是给使用者看的 ASCII 文字。"""


# --------------------------------------------------------------------------- OKLab

def to_oklab(rgb: Any) -> NDArray[np.float32]:
    """sRGB 0..255（任意形状 ``... x 3``）转 OKLab（Ottosson 2020），float32。

    和 ``galley.anim.matte`` 私有的 ``_to_oklab`` 逐步运算相同。
    """
    c = np.asarray(rgb, np.float32) / np.float32(255.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lms = linear @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                             [0.2119034982, 0.6806995451, 0.1073969566],
                             [0.0883024619, 0.2817188376, 0.6299787005]], np.float32).T
    lab: NDArray[np.float32] = np.cbrt(lms) @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                                        [1.9779984951, -2.4285922050, 0.4505937099],
                                                        [0.0259040371, 0.7827717662, -0.8086757660]], np.float32).T
    return lab


def from_oklab(lab: Any) -> NDArray[np.uint8]:
    """OKLab（任意形状 ``... x 3``）转 8 位 sRGB，uint8。

    色域外的颜色在线性 RGB 里截断；各通道四舍五入（0.5 进位），所以对任何 8 位颜色
    ``from_oklab(to_oklab(c)) == c``。
    """
    lab = np.asarray(lab, np.float64)
    big_l, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = (big_l + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (big_l - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (big_l - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = np.stack([4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                       -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                       -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_], axis=-1)
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    out: NDArray[np.uint8] = np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- colours and the Palette type

_HEX_COLOUR = re.compile(r"#?([0-9A-Fa-f]{3}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})")


def parse_color(value: Any) -> RGB:
    """读 ``#rrggbb``、``rrggbb``、``#rgb``、不透明的 ``#rrggbbff`` 或 ``[r, g, b]``。

    调色板颜色都是不透明的：带其他透明度时抛 PaletteError。
    """
    if isinstance(value, str):
        match = _HEX_COLOUR.fullmatch(value.strip())
        if not match:
            raise PaletteError(f"bad colour {value!r}; use #rrggbb")
        digits = match.group(1)
        if len(digits) == 3:
            digits = "".join(ch * 2 for ch in digits)
        if len(digits) == 8:
            if digits[6:].lower() != "ff":
                raise PaletteError(f"palette colour {value!r} is translucent; palette colours are opaque #rrggbb")
            digits = digits[:6]
        return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)
    if isinstance(value, (tuple, list, np.ndarray)) and len(value) == 3:
        items = list(value)
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= v <= 255 for v in items):
            return int(items[0]), int(items[1]), int(items[2])
    raise PaletteError(f"bad colour {value!r}; use #rrggbb or [r, g, b] with 0..255 integers")


def hex_color(rgb: Sequence[int] | NDArray[Any]) -> str:
    """``(r, g, b)`` 转 ``#rrggbb``（小写）。"""
    r, g, b = (int(v) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _triples(colours: NDArray[np.uint8]) -> tuple[RGB, ...]:
    """``(n, 3)`` uint8 数组转成颜色元组。"""
    return tuple((int(r), int(g), int(b)) for r, g, b in colours.reshape(-1, 3).tolist())


@dataclasses.dataclass(frozen=True)
class Palette:
    """有序调色板：第 ``i`` 个颜色就是索引色导出里的序号 ``i``（palette.v1）。

    ``transparent_index`` 是序号图和索引色 PNG 里透明像素用的序号：颜色之后的一个空位（默认 255），或
    某个颜色位（那个颜色只是占位，不透明像素不会用到它，即"序号 0 是透明"的老习惯）。None 表示这套调色板
    在索引色形式里表达不了透明。``reserved`` 的颜色是建调色板时固定下来的，不是学出来的；``locked`` 的
    调色板不会重新学。
    """

    colors: tuple[RGB, ...]
    names: tuple[str | None, ...] = ()
    reserved: tuple[bool, ...] = ()
    transparent_index: int | None = DEFAULT_TRANSPARENT_INDEX
    locked: bool = False
    source: str = "forge_palette"
    name: str | None = None

    def __post_init__(self) -> None:
        colors = tuple(parse_color(colour) for colour in self.colors)
        count = len(colors)
        if not 1 <= count <= 256:
            raise PaletteError(f"a palette has 1 to 256 colours, got {count}")
        names = tuple(self.names) or (None,) * count
        reserved = tuple(self.reserved) or (False,) * count
        if len(names) != count or len(reserved) != count:
            raise PaletteError("names and reserved need one entry per palette colour")
        slot = self.transparent_index
        if slot is not None:
            if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)) or not 0 <= slot <= 255:
                raise PaletteError(f"transparent_index must be null or an integer 0..255, got {slot!r}")
            slot = int(slot)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "names", tuple(None if n in (None, "") else str(n) for n in names))
        object.__setattr__(self, "reserved", tuple(bool(flag) for flag in reserved))
        object.__setattr__(self, "transparent_index", slot)
        object.__setattr__(self, "locked", bool(self.locked))
        object.__setattr__(self, "source", str(self.source or "forge_palette"))
        object.__setattr__(self, "name", None if self.name in (None, "") else str(self.name))

    def __len__(self) -> int:
        return len(self.colors)

    @functools.cached_property
    def rgb(self) -> NDArray[np.uint8]:
        """``(n, 3)`` uint8 的颜色（只读）。"""
        array = np.array(self.colors, np.uint8).reshape(-1, 3)
        array.flags.writeable = False
        return array

    @functools.cached_property
    def lab(self) -> NDArray[np.float32]:
        """``(n, 3)`` float32 的 OKLab 颜色（只读）。"""
        array = to_oklab(self.rgb)
        array.flags.writeable = False
        return array

    @property
    def hex_colors(self) -> tuple[str, ...]:
        """每个颜色的 ``#rrggbb``。"""
        return tuple(hex_color(colour) for colour in self.colors)

    @functools.cached_property
    def usable(self) -> NDArray[np.int64]:
        """不透明像素可以用的序号：除了透明位以外的所有颜色位。"""
        indices = np.arange(len(self.colors), dtype=np.int64)
        if self.transparent_index is not None and self.transparent_index < len(self.colors):
            indices = indices[indices != self.transparent_index]
        if indices.size == 0:
            raise PaletteError("the palette's only colour slot is its transparent slot")
        indices.flags.writeable = False
        return indices

    def replace(self, **changes: Any) -> Palette:
        """改几个字段后的副本（``dataclasses.replace``）。"""
        return dataclasses.replace(self, **changes)

    def to_json(self) -> dict[str, Any]:
        """palette.v1 文档（``generate2dsprite.palette.v1``）。"""
        colours = []
        for colour, name, reserved in zip(self.colors, self.names, self.reserved, strict=True):
            entry: dict[str, Any] = {"hex": hex_color(colour)}
            if name:
                entry["name"] = name
            if reserved:
                entry["reserved"] = True
            colours.append(entry)
        document: dict[str, Any] = {"schema": PALETTE_SCHEMA}
        if self.name:
            document["name"] = self.name
        document.update({"colors": colours, "transparent_index": self.transparent_index,
                         "locked": self.locked, "source": self.source})
        return document


def _default_slot(count: int) -> int | None:
    return DEFAULT_TRANSPARENT_INDEX if count <= DEFAULT_TRANSPARENT_INDEX else None


def _palette_from_entries(entries: Any, **fields: Any) -> Palette:
    colours: list[RGB] = []
    names: list[str | None] = []
    reserved: list[bool] = []
    items: list[tuple[str | None, Any, bool]]
    if isinstance(entries, Mapping):
        items = [(str(key), value, False) for key, value in entries.items()]
    elif isinstance(entries, (list, tuple)):
        items = []
        for position, entry in enumerate(entries):
            if isinstance(entry, Mapping):
                if "hex" not in entry:
                    raise PaletteError(f"palette entry {position} needs a 'hex' colour")
                items.append((entry.get("name"), entry["hex"], bool(entry.get("reserved", False))))
            else:
                items.append((None, entry, False))
    else:
        raise PaletteError("palette colours must be a list or a {name: colour} mapping")
    for name, value, flag in items:
        colours.append(parse_color(value))
        names.append(name)
        reserved.append(flag)
    if not colours:
        raise PaletteError("the palette has no colours")
    fields.setdefault("transparent_index", _default_slot(len(colours)))
    return Palette(tuple(colours), names=tuple(names), reserved=tuple(reserved), **fields)


def _palette_from_mapping(document: Mapping[str, Any]) -> Palette:
    """palette.v1、``{"colors": [...] | {...}}``、``{"palette": {...}}``（PixelSpec）或 ``{名字: 颜色}``。"""
    if "colors" in document or "palette" in document:
        entries = document["colors"] if "colors" in document else document["palette"]
        fields: dict[str, Any] = {"locked": bool(document.get("locked", False)),
                                  "source": document.get("source") or "imported palette",
                                  "name": document.get("name")}
        if "transparent_index" in document:
            fields["transparent_index"] = document["transparent_index"]
        return _palette_from_entries(entries, **fields)
    return _palette_from_entries(document, source="imported palette")


def as_palette(value: Any) -> Palette:
    """把 Palette、调色板文件路径、palette.v1（或类似的）字典、颜色列表或 ``(n, 3)`` 数组统一成 Palette。"""
    if isinstance(value, Palette):
        return value
    if isinstance(value, (str, os.PathLike)):
        return read_palette(value)
    if isinstance(value, Mapping):
        return _palette_from_mapping(value)
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or value.shape[1] not in (3, 4):
            raise PaletteError(f"a palette array is (n, 3), got {value.shape}")
        return _palette_from_entries([tuple(int(v) for v in row[:3]) for row in value], source="array")
    if isinstance(value, (list, tuple)):
        return _palette_from_entries(list(value), source="colour list")
    raise PaletteError(f"cannot read a palette from {type(value).__name__}")


# --------------------------------------------------------------------------- palette files

def _text_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        raise PaletteError(f"{path.name} is not UTF-8 text") from None


def _read_gpl(path: Path) -> Palette:
    lines = _text_lines(path)
    if not lines or not lines[0].strip().startswith("GIMP Palette"):
        raise PaletteError(f"{path.name} is not a GIMP palette (first line must be 'GIMP Palette')")
    colours: list[RGB] = []
    names: list[str | None] = []
    title = None
    for number, line in enumerate(lines[1:], start=2):
        text = line.strip()
        if text.startswith("Name:"):
            title = text[5:].strip() or None
            continue
        if not text or text.startswith("#") or not text[0].isdigit():
            continue
        parts = text.split(None, 3)
        values = parts[:3]
        if len(values) < 3 or not all(part.isdigit() and int(part) <= 255 for part in values):
            raise PaletteError(f"{path.name} line {number}: expected 'R G B [name]' with 0..255 values")
        colour = (int(values[0]), int(values[1]), int(values[2]))
        label = parts[3].strip() if len(parts) == 4 else None
        colours.append(colour)
        names.append(None if label and label.lower() == hex_color(colour) else label)
    if not colours:
        raise PaletteError(f"{path.name} has no colours")
    return Palette(tuple(colours), names=tuple(names), transparent_index=_default_slot(len(colours)),
                   source=f"imported from {path.name}", name=title)


def _read_hex(path: Path) -> Palette:
    colours = []
    for number, line in enumerate(_text_lines(path), start=1):
        text = line.strip()
        if not text or text.startswith(";"):
            continue
        if not re.fullmatch(r"#?[0-9A-Fa-f]{6}", text):
            raise PaletteError(f"{path.name} line {number}: expected one rrggbb colour per line")
        colours.append(parse_color(text))
    if not colours:
        raise PaletteError(f"{path.name} has no colours")
    return Palette(tuple(colours), transparent_index=_default_slot(len(colours)), source=f"imported from {path.name}")


def _read_jasc(path: Path) -> Palette:
    lines = [line.strip() for line in _text_lines(path)]
    if len(lines) < 3 or lines[0] != "JASC-PAL" or not lines[2].isdigit():
        raise PaletteError(f"{path.name} is not a JASC-PAL palette")
    count = int(lines[2])
    rows = [line for line in lines[3:] if line][:count]
    colours: list[RGB] = []
    for row in rows:
        parts = row.split()
        if len(parts) < 3 or not all(part.isdigit() and int(part) <= 255 for part in parts[:3]):
            raise PaletteError(f"{path.name}: bad colour row {row!r}")
        colours.append((int(parts[0]), int(parts[1]), int(parts[2])))
    if len(colours) != count or not colours:
        raise PaletteError(f"{path.name} declares {count} colours but lists {len(colours)}")
    return Palette(tuple(colours), transparent_index=_default_slot(len(colours)), source=f"imported from {path.name}")


def _read_swatch_png(path: Path) -> Palette:
    pixels = raster.load_rgba(path)[0]
    rgba = np.asarray(pixels)
    opaque = rgba[..., :3][rgba[..., 3] == 255]
    if opaque.size == 0:
        raise PaletteError(f"{path.name} has no opaque pixels to read colours from")
    keys = _pack(opaque)
    _, first = np.unique(keys, return_index=True)
    colours = opaque[np.sort(first)]
    if len(colours) > 256:
        raise PaletteError(f"{path.name} has {len(colours)} colours; a palette has at most 256")
    return Palette(_triples(colours), transparent_index=_default_slot(len(colours)),
                   source=f"imported from {path.name}")


def read_palette(path: StrPath) -> Palette:
    """读调色板文件。

    支持 palette.v1 ``.json``（或其他颜色 JSON）、GIMP ``.gpl``、Lospec ``.hex``、JASC ``.pal``，以及色板
    ``.png``（按光栅顺序取它的不透明颜色，所以索引色精灵只给出它用到的颜色）。文件不存在或格式不对时抛
    PaletteError。
    """
    path = Path(path)
    if not path.is_file():
        raise PaletteError(f"palette file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            document = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PaletteError(f"{path.name} is not valid JSON: {error}") from None
        schema = document.get("schema") if isinstance(document, Mapping) else None
        if schema in (PALETTE_LOCK_SCHEMA, PALETTE_LUTS_SCHEMA) or (
                schema not in (None, PALETTE_SCHEMA) and "colors" not in document and "palette" not in document):
            raise PaletteError(f"{path.name} is a {schema} document, not a palette")
        return as_palette(document)
    if suffix == ".gpl":
        return _read_gpl(path)
    if suffix == ".hex":
        return _read_hex(path)
    if suffix == ".pal":
        return _read_jasc(path)
    if suffix == ".png":
        return _read_swatch_png(path)
    raise PaletteError(f"unsupported palette file {path.name}; use .json, .gpl, .hex, .pal or a swatch .png")


def palette_text(palette: Any, fmt: str) -> str:
    """调色板按 ``fmt``（json、gpl、hex 或 pal）写成的文件内容。"""
    pal = as_palette(palette)
    if fmt == "json":
        return json.dumps(pal.to_json(), indent=2, ensure_ascii=False) + "\n"
    if fmt == "gpl":
        lines = ["GIMP Palette", f"Name: {pal.name or 'Agent Sprite Forge palette'}",
                 f"Columns: {min(16, len(pal))}", "#"]
        for colour, name in zip(pal.colors, pal.names, strict=True):
            label = re.sub(r"\s+", " ", name).strip() if name else hex_color(colour)
            lines.append(f"{colour[0]:3d} {colour[1]:3d} {colour[2]:3d}\t{label or hex_color(colour)}")
        return "\n".join(lines) + "\n"
    if fmt == "hex":
        return "".join(hex_color(colour)[1:] + "\n" for colour in pal.colors)
    if fmt == "pal":
        rows = ["JASC-PAL", "0100", str(len(pal))] + [f"{r} {g} {b}" for r, g, b in pal.colors]
        return "\r\n".join(rows) + "\r\n"
    raise PaletteError(f"unknown palette format {fmt!r}; use one of {', '.join(PALETTE_FORMATS)}")


def write_palette(palette: Any, path: StrPath, fmt: str | None = None) -> None:
    """写调色板文件，从不覆盖已有的文件（已存在时抛 FileExistsError）。

    ``fmt`` 是 json（palette.v1，唯一保留 transparent_index、reserved、locked、source 的格式）、gpl、hex
    或 pal；不给时按扩展名定。
    """
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt == "json":
        files.write_json(path, as_palette(palette).to_json(), no_clobber=True)
        return
    payload = palette_text(palette, fmt).encode("utf-8")
    with open(path, "xb") as stream:
        try:
            stream.write(payload)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise


# --------------------------------------------------------------------------- pixels, samples and lookup

def _pack(rgb: NDArray[Any]) -> NDArray[np.uint32]:
    channels = np.asarray(rgb).astype(np.uint32)
    return ((channels[..., 0] << 16) | (channels[..., 1] << 8) | channels[..., 2]).astype(np.uint32, copy=False)


def _unpack(keys: NDArray[Any]) -> NDArray[np.uint8]:
    keys = np.asarray(keys, np.uint32)
    return np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], axis=-1).astype(np.uint8)


def _rgba(image: Any) -> NDArray[np.uint8]:
    """数组、Pillow 图或图片路径的一份新的 ``(H, W, 4)`` uint8 RGBA 副本。"""
    if isinstance(image, (str, os.PathLike)):
        image = raster.load_rgba(image)[0]
    if isinstance(image, Image.Image):
        return np.array(image if image.mode == "RGBA" else image.convert("RGBA"), dtype=np.uint8)
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise PaletteError(f"expected an (H, W, 3|4) uint8 image, got {array.dtype} {array.shape}")
    if array.shape[2] == 3:
        return np.concatenate([array, np.full((*array.shape[:2], 1), 255, np.uint8)], axis=2)
    return np.array(array, dtype=np.uint8, copy=True)


def _colours(rgb: Any) -> NDArray[np.uint8]:
    """图、图片路径或颜色数组的 ``(..., 3)`` uint8 颜色（去掉透明度）。"""
    if isinstance(rgb, (str, os.PathLike, Image.Image)):
        return _rgba(rgb)[..., :3]
    array = np.asarray(rgb)
    if array.dtype != np.uint8:
        if not np.issubdtype(array.dtype, np.integer) or (array.size and (array.min() < 0 or array.max() > 255)):
            raise PaletteError(f"expected uint8 colours, got {array.dtype}")
        array = array.astype(np.uint8)
    if array.ndim < 1 or array.shape[-1] not in (3, 4):
        raise PaletteError(f"expected colours shaped (..., 3) or (..., 4), got {array.shape}")
    colours: NDArray[np.uint8] = array[..., :3]
    return colours


def _nearest_colours(colours: NDArray[np.uint8], pal: Palette, lab: NDArray[np.float64] | None = None
                     ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
    """``(m, 3)`` 颜色各自最近的可用序号、OKLab 距离平方和"是否正好是调色板颜色"。

    正好是调色板颜色的映射到它（最小的）序号、距离 0，不经浮点运算；其他颜色取 OKLab 最近的，
    距离相同时取序号小的。
    """
    count = len(colours)
    index = np.zeros(count, np.int64)
    distance = np.zeros(count, np.float64)
    if count == 0:
        return index, distance, np.zeros(0, bool)
    usable = pal.usable
    keys = _pack(colours)
    palette_keys, first = np.unique(_pack(pal.rgb[usable]), return_index=True)
    position = np.minimum(np.searchsorted(palette_keys, keys), len(palette_keys) - 1)
    exact = palette_keys[position] == keys
    index[exact] = usable[first[position[exact]]]
    rest = np.flatnonzero(~exact)
    if rest.size:
        points = (to_oklab(colours[rest]) if lab is None else lab[rest]).astype(np.float64)
        centres = pal.lab[usable].astype(np.float64)
        step = max(1, _CHUNK_PAIRS // len(centres))
        for start in range(0, rest.size, step):
            block = points[start:start + step]
            squared = ((block[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
            best = squared.argmin(1)
            index[rest[start:start + step]] = usable[best]
            distance[rest[start:start + step]] = squared[np.arange(len(block)), best]
    return index, distance, exact


def _lookup(rgb: NDArray[np.uint8], pal: Palette, *, with_lab: bool = False
            ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64] | None]:
    """``(..., 3)`` uint8 的每个像素：最近序号、距离平方、是否精确命中，以及（需要时）OKLab。"""
    shape = rgb.shape[:-1]
    keys, inverse = np.unique(_pack(rgb.reshape(-1, 3)), return_inverse=True)
    inverse = inverse.reshape(-1)
    unique = _unpack(keys)
    lab = to_oklab(unique).astype(np.float64) if with_lab else None
    index, distance, exact = _nearest_colours(unique, pal, lab)
    pixel_lab = None if lab is None else lab[inverse].reshape((*shape, 3))
    return index[inverse].reshape(shape), distance[inverse].reshape(shape), exact[inverse].reshape(shape), pixel_lab


def nearest_index(rgb: Any, palette: Any) -> NDArray[np.uint8]:
    """``rgb`` 每个颜色在 OKLab 里最近的调色板颜色的序号，uint8。

    ``rgb`` 是 ``(..., 3)`` 或 ``(..., 4)`` 的 uint8 数组（忽略透明度）、Pillow 图或图片路径。
    调色板的透明位永远不会被选中。
    """
    pal = as_palette(palette)
    return _lookup(_colours(rgb), pal)[0].astype(np.uint8)


def _sample_items(samples: Any) -> list[Any] | None:
    """一组图（数组、Pillow 图或路径）时返回列表，单个颜色数组时返回 None。"""
    if isinstance(samples, (list, tuple)) and samples and all(
            isinstance(item, (Image.Image, str, os.PathLike)) or (isinstance(item, np.ndarray) and item.ndim >= 2)
            for item in samples):
        return list(samples)
    return None


def _item_samples(item: Any, alpha_threshold: int) -> tuple[NDArray[np.uint8], NDArray[np.bool_] | None]:
    """``(颜色, 掩码)``：这一项的 ``(..., 3)`` 颜色，RGBA 输入时还有参与采样的像素。"""
    if isinstance(item, (str, os.PathLike, Image.Image)):
        item = _rgba(item)
    array = np.asarray(item)
    colours = _colours(array)
    if array.shape[-1] == 4:
        return colours, np.asarray(array[..., 3]) >= alpha_threshold
    return colours, None


def _gather_samples(samples: Any, weights: Any, alpha_threshold: int
                    ) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """全部采样到的 ``(N, 3)`` uint8 颜色和它们的 float64 权重。"""
    if isinstance(samples, (Image.Image, str, os.PathLike)):
        samples = [samples]
    items = _sample_items(samples)
    colour_parts, weight_parts = [], []
    if items is not None:
        item_weights = [1.0] * len(items) if weights is None else [float(w) for w in np.asarray(weights).reshape(-1)]
        if len(item_weights) != len(items):
            raise PaletteError(f"weights: one per sample image ({len(items)}), got {len(item_weights)}")
        for item, weight in zip(items, item_weights, strict=True):
            colours, mask = _item_samples(item, alpha_threshold)
            chosen = colours.reshape(-1, 3) if mask is None else colours[mask]
            colour_parts.append(chosen.reshape(-1, 3))
            weight_parts.append(np.full(len(chosen), weight, np.float64))
    else:
        array = np.asarray(samples)
        colours, mask = _item_samples(array, alpha_threshold)
        per_sample = (np.ones(colours.shape[:-1], np.float64) if weights is None
                      else np.broadcast_to(np.asarray(weights, np.float64), colours.shape[:-1]))
        if mask is None:
            colour_parts.append(colours.reshape(-1, 3))
            weight_parts.append(per_sample.reshape(-1))
        else:
            colour_parts.append(colours[mask].reshape(-1, 3))
            weight_parts.append(per_sample[mask].reshape(-1))
    gathered = np.concatenate(colour_parts) if colour_parts else np.zeros((0, 3), np.uint8)
    sample_weights = np.concatenate(weight_parts) if weight_parts else np.zeros(0, np.float64)
    if (sample_weights < 0).any() or not np.isfinite(sample_weights).all():
        raise PaletteError("sample weights must be finite and >= 0")
    keep = sample_weights > 0
    return gathered[keep], sample_weights[keep]


# --------------------------------------------------------------------------- building palettes

def _squared_distances(points: NDArray[np.float64], centres: NDArray[np.float64]
                       ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """每个点最近的中心和距离平方（float64，分块计算）。"""
    nearest = np.zeros(len(points), np.int64)
    distance = np.zeros(len(points), np.float64)
    centre_norms = (centres ** 2).sum(1)
    step = max(1, _CHUNK_PAIRS // max(1, len(centres)))
    for start in range(0, len(points), step):
        block = points[start:start + step]
        squared = (block ** 2).sum(1)[:, None] - 2.0 * (block @ centres.T) + centre_norms[None, :]
        np.maximum(squared, 0.0, out=squared)
        best = squared.argmin(1)
        nearest[start:start + step] = best
        distance[start:start + step] = squared[np.arange(len(block)), best]
    return nearest, distance


def _kmeans(points: NDArray[np.float64], weights: NDArray[np.float64], count: int, fixed: NDArray[np.float64],
            rng: np.random.Generator, max_iter: int) -> NDArray[np.float64]:
    """OKLab 里的加权 k-means++：在 ``fixed`` 这些中心之外再学 ``count`` 个。"""
    distance = _squared_distances(points, fixed)[1] if len(fixed) else np.full(len(points), np.inf)
    centres: list[NDArray[np.float64]] = []
    for _ in range(count):
        score = weights if not len(fixed) and not centres else weights * distance
        total = float(score.sum())
        if not total > 0.0:
            break
        chosen = int(rng.choice(len(points), p=score / total))
        centres.append(points[chosen].copy())
        distance = np.minimum(distance, ((points - points[chosen]) ** 2).sum(1))
    learned = np.array(centres, np.float64).reshape(-1, 3)
    if not len(learned):
        return learned
    offset = len(fixed)
    previous = None
    for _ in range(max_iter):
        assignment, distance = _squared_distances(points, np.concatenate([fixed, learned]))
        if previous is not None and np.array_equal(assignment, previous):
            break
        previous = assignment
        member = assignment >= offset
        cluster = assignment[member] - offset
        mass = np.bincount(cluster, weights=weights[member], minlength=len(learned))
        sums = np.stack([np.bincount(cluster, weights=weights[member] * points[member, axis],
                                     minlength=len(learned)) for axis in range(3)], axis=1)
        filled = mass > 0
        learned[filled] = sums[filled] / mass[filled, None]
        spread = weights * distance
        for empty in np.flatnonzero(~filled):  # re-seed a dead centre on the worst-served sample
            far = int(spread.argmax())
            if not spread[far] > 0.0:
                break
            learned[empty] = points[far]
            spread[far] = 0.0
    return learned


def _bin_colours(lab: NDArray[np.float64], weights: NDArray[np.float64], colours: NDArray[np.uint8]
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """把颜色并进 5 位 RGB 的格子：每格的加权平均 OKLab 和总权重。"""
    bins = _pack(colours >> _KMEANS_BIN_SHIFT)
    _, member = np.unique(bins, return_inverse=True)
    member = member.reshape(-1)
    mass = np.bincount(member, weights=weights)
    means = np.stack([np.bincount(member, weights=weights * lab[:, axis]) for axis in range(3)], axis=1)
    return means / mass[:, None], mass


def _sort_by_lightness(colours: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if len(colours) < 2:
        return colours
    lab = to_oklab(colours).astype(np.float64)
    hue = np.arctan2(lab[:, 2], lab[:, 1])
    return colours[np.lexsort((hue, lab[:, 0]))]


def build_palette(samples: Any, k: int, *, reserved: Any = None, weights: Any = None, seed: int = 0,
                  cover: float = COVER_DELTA_E, alpha_threshold: int = 128, max_iter: int = 30,
                  max_samples: int = 32768) -> Palette:
    """用 OKLab 里的加权 k-means++ 学一套 ``k`` 色调色板（含保留色）。

    ``samples``：RGB(A) uint8 数组、Pillow 图、图片路径，或它们的列表；RGBA 里透明度低于 ``alpha_threshold``
    的像素不采样。``weights``：每张样本图一个（列表输入）或每个像素一个（数组输入）。``reserved``：原样保留在
    序号 ``0..r-1`` 的颜色（或一套调色板，比如要扩充的锁定调色板，它的 transparent_index 和名字会沿用）。
    离保留色不到 ``cover``（dE）的样本跳过，学习色就去保留色照顾不到的地方。去掉保留色后剩下的颜色不超过
    ``k - r`` 种时，原样给出这些颜色。聚类在不重复的颜色上做（按出现次数加权），超过 ``max_samples`` 种时先并成
    5 位格子；结果只取决于样本的多重集合和 ``seed``。学到的颜色排在保留色后面，从暗到亮，完全相同的去掉。
    参数不对或没有样本时抛 PaletteError。
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= 256:
        raise PaletteError(f"k must be an integer 1..256, got {k!r}")
    base = as_palette(reserved) if isinstance(reserved, (Palette, str, os.PathLike, Mapping)) else None
    title = None
    names: list[str | None]
    slot: int | None
    if base is not None:
        reserved_rgb = base.rgb.copy()
        names, slot, title = list(base.names), base.transparent_index, base.name
    else:
        reserved_rgb = (np.array([parse_color(colour) for colour in reserved], np.uint8).reshape(-1, 3)
                        if reserved is not None and len(reserved) else np.zeros((0, 3), np.uint8))
        _, first = np.unique(_pack(reserved_rgb), return_index=True)
        reserved_rgb = reserved_rgb[np.sort(first)]
        names, slot = [None] * len(reserved_rgb), None
    if len(reserved_rgb) > k:
        raise PaletteError(f"{len(reserved_rgb)} reserved colours do not fit in k={k}")
    if not cover >= 0.0:
        raise PaletteError("cover must be >= 0")
    colours, sample_weights = _gather_samples(samples, weights, alpha_threshold)
    keys, inverse = np.unique(_pack(colours), return_inverse=True)
    unique = _unpack(keys)
    unique_weights = np.bincount(inverse.reshape(-1), weights=sample_weights, minlength=len(keys))
    room = k - len(reserved_rgb)
    learned = np.zeros((0, 3), np.uint8)
    if room > 0 and len(unique):
        lab = to_oklab(unique).astype(np.float64)
        anchors = reserved_rgb
        if base is not None and slot is not None and slot < len(base):
            anchors = np.delete(reserved_rgb, slot, axis=0)  # a transparent slot's placeholder serves nothing
        if len(anchors):
            served = _squared_distances(lab, to_oklab(anchors).astype(np.float64))[1] <= cover * cover
            served |= np.isin(keys, _pack(anchors))
            unique, lab, unique_weights = unique[~served], lab[~served], unique_weights[~served]
        if len(unique) <= room:
            learned = unique
        else:
            points, point_weights = lab, unique_weights
            if len(points) > max_samples:
                points, point_weights = _bin_colours(lab, unique_weights, unique)
            fixed = to_oklab(anchors).astype(np.float64) if len(anchors) else np.zeros((0, 3))
            centres = _kmeans(points, point_weights, room, fixed, np.random.default_rng(seed), max_iter)
            learned = from_oklab(centres).reshape(-1, 3)
        kept = np.unique(_pack(learned), return_index=True)[1]
        learned = learned[np.sort(kept)]
        learned = learned[~np.isin(_pack(learned), _pack(reserved_rgb))]
        learned = _sort_by_lightness(learned)
    colours_out = np.concatenate([reserved_rgb, learned]).astype(np.uint8)
    if not len(colours_out):
        raise PaletteError("no samples: every pixel is transparent or below the alpha threshold")
    if base is None:
        slot = _default_slot(len(colours_out))
    elif slot is not None and len(base) <= slot < len(colours_out):
        raise PaletteError(f"the palette would grow over its transparent index {slot}; "
                           f"use at most {slot} colours or move transparent_index")
    flags = [True] * len(reserved_rgb) + [False] * len(learned)
    return Palette(_triples(colours_out), names=tuple(names) + (None,) * len(learned),
                   reserved=tuple(flags), transparent_index=slot, name=title,
                   source=f"forge_palette.build_palette: OKLab k-means++, k={k}, seed {seed}")


# --------------------------------------------------------------------------- index maps

def _transparent_slot(pal: Palette) -> int:
    if pal.transparent_index is None:
        raise PaletteError("the palette has no transparent_index, so transparent pixels cannot be indexed; "
                           "set transparent_index in the palette (255, or a free slot)")
    return pal.transparent_index


def quantize_image(rgba: Any, palette: Any, *, alpha_threshold: int = 128, orphans: int = 0) -> IndexMap:
    """一张图的序号图：透明度 >= ``alpha_threshold`` 的像素取 OKLab 最近的颜色，其余取调色板的透明序号。

    ``orphans`` 是之后做几遍 cleanup_orphans。
    """
    pal = as_palette(palette)
    pixels = _rgba(rgba)
    index = _lookup(pixels[..., :3], pal)[0].astype(np.uint8)
    transparent = pixels[..., 3] < alpha_threshold
    if transparent.any():
        index[transparent] = _transparent_slot(pal)
    if orphans:
        index = cleanup_orphans(index, orphans, transparent_index=pal.transparent_index)
    return index


def render_indices(idx: Any, palette: Any) -> NDArray[np.uint8]:
    """序号图的 RGBA：调色板颜色，透明序号处是 ``(0, 0, 0, 0)``。序号不合法时抛 PaletteError。"""
    pal = as_palette(palette)
    data = np.asarray(idx)
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.integer):
        raise PaletteError(f"an index map is a 2-D integer array, got {data.dtype} {data.shape}")
    slot = pal.transparent_index
    valid = (data >= 0) & (data < len(pal))
    if slot is not None:
        valid |= data == slot
    if not valid.all():
        raise PaletteError(f"index {int(data[~valid].flat[0])} is not a palette colour (0..{len(pal) - 1})"
                           f" or the transparent index {slot}")
    table = np.zeros((256, 4), np.uint8)
    table[:len(pal), :3] = pal.rgb
    table[:len(pal), 3] = 255
    if slot is not None:
        table[slot] = 0
    return table[data.astype(np.uint8)]


def cleanup_orphans(idx: Any, passes: int = 1, *, transparent_index: int | None = DEFAULT_TRANSPARENT_INDEX
                    ) -> NDArray[Any]:
    """孤立像素（四邻没有同序号）改成邻居的多数序号。

    即 game-opus55 pixelate.py 的 ``cleanup``：透明像素从不改动、也不扩散；没有多数（至少两个邻居相同）
    的像素保持不变。
    """
    data = np.array(idx, copy=True)
    height, width = data.shape
    slot = -1 if transparent_index is None else transparent_index
    for _ in range(int(passes)):
        padded = np.pad(data, 1, mode="edge")
        up, down = padded[0:height, 1:width + 1], padded[2:height + 2, 1:width + 1]
        left, right = padded[1:height + 1, 0:width], padded[1:height + 1, 2:width + 2]
        lonely = (up != data) & (down != data) & (left != data) & (right != data)
        majority = np.where((up == down) | (up == left) | (up == right), up,
                            np.where((down == left) | (down == right), down,
                                     np.where(left == right, left, data)))
        fix = lonely & (majority != data) & (majority != slot) & (data != slot)
        data = np.where(fix, majority, data)
    return data


def _cleanup_alpha_one(idx: NDArray[Any], slot: int) -> NDArray[Any]:
    opaque = idx != slot
    padded = np.pad(opaque, 1)
    neighbours = (padded[:-2, 1:-1].astype(np.int8) + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
    cleaned = np.where(opaque & (neighbours <= 1), slot, idx).astype(idx.dtype)
    hole = ~opaque & (neighbours == 4)
    if hole.any():
        above = np.pad(cleaned, 1, constant_values=slot)[:-2, 1:-1]
        cleaned = np.where(hole, above, cleaned).astype(idx.dtype)
    return cleaned


@overload
def cleanup_alpha(idx_frames: NDArray[Any], *, transparent_index: int = DEFAULT_TRANSPARENT_INDEX
                  ) -> NDArray[Any]: ...


@overload
def cleanup_alpha(idx_frames: Sequence[Any], *, transparent_index: int = DEFAULT_TRANSPARENT_INDEX
                  ) -> list[NDArray[Any]]: ...


def cleanup_alpha(idx_frames: NDArray[Any] | Sequence[Any], *, transparent_index: int = DEFAULT_TRANSPARENT_INDEX
                  ) -> NDArray[Any] | list[NDArray[Any]]:
    """序号图的抠图噪点：去掉孤立的不透明碎点（最多一个不透明四邻），用上方像素补上 1 像素的针孔（四邻都不透明）。

    即 game-opus55 的 ``cleanup_alpha``。给一张二维序号图就返回一张，给一组就返回列表。
    """
    if isinstance(idx_frames, np.ndarray) and idx_frames.ndim == 2:
        return _cleanup_alpha_one(idx_frames, transparent_index)
    return [_cleanup_alpha_one(np.asarray(frame), transparent_index) for frame in idx_frames]


# --------------------------------------------------------------------------- sequences with hysteresis

def _quantize_frame(pixels: NDArray[np.uint8], pal: Palette, previous: IndexMap | None, margin: float,
                    band: tuple[float, float], threshold: float, orphans: int, despeckle: bool,
                    slot: int) -> tuple[IndexMap, dict[str, int]]:
    alpha = pixels[..., 3].astype(np.float32) / np.float32(255.0)
    index, distance, _, lab = _lookup(pixels[..., :3], pal, with_lab=previous is not None)
    opaque = alpha >= threshold
    held_index = held_alpha = 0
    if previous is not None:
        assert lab is not None                     # _lookup gives OKLab when asked (with_lab)
        was_opaque = previous != slot
        candidate = np.where(was_opaque, previous, index).astype(np.int64)
        palette_lab = pal.lab.astype(np.float64)
        keep_distance = ((lab - palette_lab[candidate]) ** 2).sum(-1)
        keep = was_opaque & (candidate != index) & (keep_distance <= distance + margin)
        held_index = int((keep & opaque).sum())
        index = np.where(keep, candidate, index)
        ambiguous = (alpha > band[0]) & (alpha < band[1])
        held_alpha = int((ambiguous & (was_opaque != opaque)).sum())
        opaque = np.where(ambiguous, was_opaque, opaque)
    result = index.astype(np.uint8)
    result[~opaque] = slot
    before = result
    if orphans:
        result = cleanup_orphans(result, orphans, transparent_index=slot)
    orphans_fixed = int((result != before).sum())
    before = result
    if despeckle:
        result = _cleanup_alpha_one(result, slot)
    stats = {"held_index_px": held_index, "held_alpha_px": held_alpha, "orphans_fixed_px": orphans_fixed,
             "despeckled_px": int((result != before).sum())}
    return result, stats


@overload
def quantize_sequence(frames: Sequence[Any], palette: Any, *, margin: float = ...,
                      alpha_band: tuple[float, float] = ..., loop: bool = ..., pingpong: bool = ...,
                      alpha_threshold: float = ..., orphans: int = ..., despeckle: bool = ...,
                      return_stats: Literal[False] = False) -> list[IndexMap]: ...


@overload
def quantize_sequence(frames: Sequence[Any], palette: Any, *, margin: float = ...,
                      alpha_band: tuple[float, float] = ..., loop: bool = ..., pingpong: bool = ...,
                      alpha_threshold: float = ..., orphans: int = ..., despeckle: bool = ...,
                      return_stats: Literal[True]) -> tuple[list[IndexMap], list[dict[str, int]]]: ...


def quantize_sequence(frames: Sequence[Any], palette: Any, *, margin: float = HYSTERESIS_MARGIN,
                      alpha_band: tuple[float, float] = ALPHA_BAND, loop: bool = True, pingpong: bool = False,
                      alpha_threshold: float = 0.5, orphans: int = 1, despeckle: bool = True,
                      return_stats: bool = False
                      ) -> list[IndexMap] | tuple[list[IndexMap], list[dict[str, int]]]:
    """带时间迟滞地量化一段动画（game-opus55 pixelate.py 的 ``quantize_seq``）。

    每帧先量化到 OKLab 最近的调色板颜色；然后上一帧输出里不透明的像素，只要颜色离最佳匹配不超过 ``margin``
    （OKLab 距离平方，4e-4 即 dE 0.02）就沿用上一帧的序号；透明度（0..1）落在 ``alpha_band`` 里的像素沿用上一帧
    的不透明度。真正的变化立刻切换，压缩噪声不再让序号和描边像素来回翻。每帧之后做 ``orphans`` 遍
    cleanup_orphans，``despeckle`` 时再做 cleanup_alpha，然后作为下一帧的起点。

    ``loop``：第 0 帧接在最后一帧后面（先预跑一遍取起点）。``pingpong``：动画按 0..n-1..1 播放，第 0 帧从第 1 帧
    取起点，返回的是整个循环 ``q + q[-2:0:-1]``：回程直接复用去程的帧，完全镜像。两者都不是：一次性动画，
    没有起点。这里的 ``alpha_threshold`` 和 ``alpha_band`` 一样是满透明度的比例（0..1）；quantize_image 和
    fit_report 用的是 0..255，所以大于 1 的值会被拒绝，而不是悄悄把所有像素变透明。
    返回 uint8 序号图（透明像素是调色板的 transparent_index），``return_stats`` 时再加每帧的迟滞统计。
    """
    pal = as_palette(palette)
    low, high = float(alpha_band[0]), float(alpha_band[1])
    if not 0.0 <= low <= high <= 1.0:
        raise PaletteError("alpha_band needs 0 <= low <= high <= 1")
    if not 0.0 <= float(alpha_threshold) <= 1.0:
        raise PaletteError(f"quantize_sequence alpha_threshold is a fraction 0..1 (got {alpha_threshold!r}); "
                           "quantize_image and fit_report take 0..255")
    if not margin >= 0.0:
        raise PaletteError("margin must be >= 0")
    pixels = [_rgba(frame) for frame in frames]
    if not pixels:
        return ([], []) if return_stats else []
    if any(frame.shape != pixels[0].shape for frame in pixels):
        raise PaletteError("all frames of a sequence must have the same size")
    slot = _transparent_slot(pal)

    def run(seed: IndexMap | None) -> tuple[list[IndexMap], list[dict[str, int]]]:
        outputs: list[IndexMap] = []
        stats: list[dict[str, int]] = []
        previous = seed
        for frame in pixels:
            current, frame_stats = _quantize_frame(frame, pal, previous, margin, (low, high),
                                                   float(alpha_threshold), int(orphans), bool(despeckle), slot)
            previous = current
            outputs.append(current)
            stats.append(frame_stats)
        return outputs, stats

    seed = None
    if len(pixels) > 1 and (loop or pingpong):
        warm = run(None)[0]
        seed = warm[1] if pingpong else warm[-1]
    outputs, stats = run(seed)
    if pingpong:
        outputs = outputs + outputs[-2:0:-1]
    return (outputs, stats) if return_stats else outputs


def flip_stats(idx_frames: Sequence[Any], sources: Sequence[Any] | None = None, *,
               transparent_index: int = DEFAULT_TRANSPARENT_INDEX, still_delta_e: float = STILL_DELTA_E,
               loop: bool = False) -> dict[str, Any]:
    """序号图相邻帧之间的闪烁（game-opus55 exp_hysteresis 的指标）。

    对每一对相邻帧（``loop`` 时再加最后一帧到第一帧）：``idx_flip`` 是两帧都不透明的像素里序号变了的比例；
    ``noise_flip`` 同样的比例，但只算源颜色变化不到 ``still_delta_e`` 的像素（需要 ``sources``，即被量化的
    RGB(A) 帧），也就是纯噪声闪烁；``alpha_flip`` 是两帧轮廓并集里不透明度翻转的比例。返回各项的平均值
    （保留 6 位小数）和帧对数。
    """
    maps = [np.asarray(frame) for frame in idx_frames]
    if len(maps) < 2:
        raise PaletteError("flip_stats needs at least two frames")
    pairs = [(i - 1, i) for i in range(1, len(maps))]
    if loop and len(maps) > 2:
        pairs.append((len(maps) - 1, 0))
    labs = None
    if sources is not None:
        if len(sources) != len(maps):
            raise PaletteError("flip_stats needs one source frame per index map")
        labs = [to_oklab(_rgba(frame)[..., :3]) for frame in sources]
    index_flips, noise_flips, alpha_flips = [], [], []
    for first, second in pairs:
        a, b = maps[first], maps[second]
        opaque_a, opaque_b = a != transparent_index, b != transparent_index
        both = opaque_a & opaque_b
        changed = both & (a != b)
        index_flips.append(changed.sum() / max(1, int(both.sum())))
        if labs is not None:
            moved = np.sqrt(((labs[second].astype(np.float64) - labs[first]) ** 2).sum(-1))
            still = both & (moved < still_delta_e)
            noise_flips.append((changed & still).sum() / max(1, int(still.sum())))
        union = opaque_a | opaque_b
        alpha_flips.append((opaque_a ^ opaque_b).sum() / max(1, int(union.sum())))
    return {"pairs": len(pairs), "idx_flip": round(float(np.mean(index_flips)), 6),
            "noise_flip": None if labs is None else round(float(np.mean(noise_flips)), 6),
            "alpha_flip": round(float(np.mean(alpha_flips)), 6)}


# --------------------------------------------------------------------------- indexed PNG

def save_indexed_png(idx: Any, palette: Any, path: StrPath,
                     transparent_index: int | None = DEFAULT_TRANSPARENT_INDEX) -> None:
    """把序号图写成索引色 PNG：PLTE 放调色板，tRNS 标一个透明序号。

    ``transparent_index`` 是 ``idx`` 里表示透明的序号；调色板自己有透明序号时必须和它一致（None 表示不写
    tRNS，这时每个序号都必须是颜色）。透明序号在颜色之后时，PLTE 用黑色补到它。位深随 PLTE 长度
    （1、2、4 或 8 位），文件里没有元数据块，解码后正好是 ``idx``。索引色 PNG 是给引擎的导出物，
    从不作为生成的输入。参数不对时抛 PaletteError。
    """
    pal = as_palette(palette)
    slot = transparent_index
    if slot is not None and (isinstance(slot, bool) or not isinstance(slot, (int, np.integer)) or not 0 <= slot <= 255):
        raise PaletteError(f"transparent_index must be None or 0..255, got {slot!r}")
    if pal.transparent_index is not None and slot != pal.transparent_index:
        raise PaletteError(f"the palette's transparent index is {pal.transparent_index}; "
                           f"pass transparent_index={pal.transparent_index}")
    if pal.transparent_index is None and slot is not None and slot < len(pal):
        raise PaletteError(f"transparent_index {slot} would hide palette colour {slot}")
    data = np.asarray(idx)
    if data.ndim != 2 or not np.issubdtype(data.dtype, np.integer):
        raise PaletteError(f"an index map is a 2-D integer array, got {data.dtype} {data.shape}")
    valid = (data >= 0) & (data < len(pal))
    if slot is not None:
        valid |= data == slot
    if not valid.all():
        raise PaletteError(f"index {int(data[~valid].flat[0])} is neither a palette colour (0..{len(pal) - 1})"
                           f" nor the transparent index {slot}")
    entries = len(pal) if slot is None else max(len(pal), slot + 1)
    table = np.zeros((entries, 3), np.uint8)
    table[:len(pal)] = pal.rgb
    if slot is not None and slot >= len(pal):
        table[slot] = 0
    image = Image.fromarray(data.astype(np.uint8))
    image.putpalette(table.tobytes())
    options: dict[str, Any] = {"optimize": False, "compress_level": 9}
    if slot is not None:
        options["transparency"] = bytes([255] * slot + [0])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **options)
    Path(path).write_bytes(buffer.getvalue())


# --------------------------------------------------------------------------- fit reports and locks

def _round(value: float) -> float:
    return round(float(value), 6)


def fit_report(asset: Any, palette: Any, *, alpha_threshold: int = 1) -> dict[str, Any]:
    """一张图和调色板有多贴合，只看透明度 >= ``alpha_threshold`` 的像素。

    ``mean_delta_e``、``p95_delta_e``、``max_delta_e`` 是按像素加权的、到最近调色板颜色的 OKLab 距离；
    ``off_palette_px`` 是 RGB 不正好是调色板颜色的像素数；``partial_alpha_px`` 是整张图里 0 < 透明度 < 255
    的像素数；``colors`` 是量到的不同颜色数，``palette_colors_used`` 是它们映射到的调色板颜色数。
    """
    pixels = _rgba(asset)
    pal = as_palette(palette)
    alpha = pixels[..., 3]
    measured = pixels[..., :3][alpha >= alpha_threshold]
    report: dict[str, Any] = {"measured_px": len(measured), "alpha_threshold": alpha_threshold,
                              "off_palette_px": 0,
                              "partial_alpha_px": int(((alpha > 0) & (alpha < 255)).sum()),
                              "colors": 0, "palette_colors_used": 0,
                              "mean_delta_e": 0.0, "p95_delta_e": 0.0, "max_delta_e": 0.0}
    if not len(measured):
        return report
    keys, counts = np.unique(_pack(measured), return_counts=True)
    index, distance, exact = _nearest_colours(_unpack(keys), pal)
    delta = np.sqrt(distance)
    order = np.argsort(delta, kind="stable")
    cumulative = np.cumsum(counts[order])
    p95 = delta[order][min(len(order) - 1, int(np.searchsorted(cumulative, 0.95 * cumulative[-1])))]
    report.update({"off_palette_px": int(counts[~exact].sum()), "colors": len(keys),
                   "palette_colors_used": len(np.unique(index)),
                   "mean_delta_e": _round((delta * counts).sum() / counts.sum()),
                   "p95_delta_e": _round(p95), "max_delta_e": _round(delta.max())})
    return report


# Promoted to forge_core 1.1 (D30); these public names stay as aliases. manifest_path gives ``path``
# relative to the directory ``base``, or its file name where no relative path exists (another drive), so
# absolute paths never enter a manifest; file_ref gives the common fileRef ``{path, sha256, bytes}``.
manifest_path = files.manifest_path
file_ref = files.file_ref


def lock_palette(palette: StrPath, sources: Iterable[StrPath], *,
                 base: StrPath | None = None, alpha_threshold: int = 1) -> dict[str, Any]:
    """生成把调色板文件和用它做出来的源图绑在一起的 palette_lock.v1 记录。

    ``palette`` 是调色板文件（锁里记它的 sha256），``sources`` 是那些图，每张记 sha256 和 fit_report。路径相对
    ``base``，也就是将来放锁文件的目录（默认是调色板所在目录）。锁里还列出被锁定的 ``colors`` 和
    ``transparent_index``：之后调色板扩充了，lock_view() 也会给这些源图套用完全相同的颜色，输出永远不变。
    """
    if not isinstance(palette, (str, os.PathLike)):
        raise PaletteError("lock_palette needs the palette file path (the lock binds its sha256)")
    palette_path = Path(palette)
    pal = read_palette(palette_path)
    base_dir = Path(base) if base is not None else palette_path.parent
    entries, seen = [], set()
    for source in sources:
        source_path = Path(source)
        key = source_path.resolve()
        if key in seen:
            continue
        seen.add(key)
        image, info = raster.load_rgba(source_path)
        entries.append({"path": manifest_path(source_path, base_dir), "sha256": info["sha256"],
                        "fit": fit_report(image, pal, alpha_threshold=alpha_threshold)})
    if not entries:
        raise PaletteError("a palette lock needs at least one source image")
    return {"schema": PALETTE_LOCK_SCHEMA, "palette": file_ref(palette_path, base_dir),
            "colors": list(pal.hex_colors), "transparent_index": pal.transparent_index, "sources": entries}


def _lock_document(lock: Any) -> Mapping[str, Any]:
    if isinstance(lock, (str, os.PathLike)):
        try:
            lock = json.loads(Path(lock).read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PaletteError(f"cannot read palette lock {Path(lock).name}: {error}") from None
    if not isinstance(lock, Mapping) or lock.get("schema") != PALETTE_LOCK_SCHEMA:
        raise PaletteError(f"not a palette lock (schema {PALETTE_LOCK_SCHEMA})")
    if not isinstance(lock.get("colors"), list) or not lock["colors"]:
        raise PaletteError("the palette lock lists no colors; re-create it with palette_tool.py lock")
    return lock


def locked_sources(lock: Any) -> set[str]:
    """调色板锁覆盖的源图的 sha256 集合。"""
    return {str(entry["sha256"]) for entry in _lock_document(lock).get("sources", [])}


def lock_view(palette: Any, lock: Any) -> Palette:
    """锁里锁定的颜色构成的调色板，并检查它是 ``palette`` 的前缀。

    用它量化被锁定的源图，得到的序号和像素和锁定时一样，即使 ``palette`` 后来扩充了：扩充的调色板保留
    每个锁定颜色的序号，只在后面追加。不是前缀或透明序号不一致时抛 PaletteError。
    """
    pal = as_palette(palette)
    document = _lock_document(lock)
    locked = [hex_color(parse_color(colour)) for colour in document["colors"]]
    current = pal.hex_colors
    if len(locked) > len(current):
        raise PaletteError(f"the palette has {len(current)} colours but the lock has {len(locked)}")
    for position, (want, have) in enumerate(zip(locked, current, strict=False)):
        if want != have:
            raise PaletteError(f"the palette does not extend the locked one: index {position} is {have}, "
                               f"locked {want}")
    slot = document.get("transparent_index", pal.transparent_index)
    if slot != pal.transparent_index:
        raise PaletteError(f"the lock's transparent index {slot} differs from the palette's "
                           f"{pal.transparent_index}")
    count = len(locked)
    return Palette(pal.colors[:count], names=pal.names[:count], reserved=pal.reserved[:count],
                   transparent_index=pal.transparent_index, locked=True, source=pal.source, name=pal.name)


# --------------------------------------------------------------------------- variants and LUTs

def _skin_targets(pal: Palette, mapping: Any) -> list[tuple[int, RGB]]:
    """换皮的 ``(序号, 颜色)`` 对：``{序号 | "#原色": "#新色"}``、n 个颜色或一套调色板。"""
    if isinstance(mapping, (Palette, str, os.PathLike)) or (
            isinstance(mapping, (list, tuple)) and not isinstance(mapping, Mapping)):
        swap = as_palette(mapping)
        if len(swap) != len(pal):
            raise PaletteError(f"a skin palette needs {len(pal)} colours (one per index), got {len(swap)}")
        return list(enumerate(swap.colors))
    if not isinstance(mapping, Mapping) or not mapping:
        raise PaletteError("a skin needs a non-empty {index or '#from': '#to'} mapping or a palette")
    targets = []
    for key, value in mapping.items():
        colour = parse_color(value)
        numbered = isinstance(key, (int, np.integer)) and not isinstance(key, bool)
        if numbered or (isinstance(key, str) and key.isdigit()):
            index = int(key)
            if not 0 <= index < len(pal):
                raise PaletteError(f"skin index {index} is outside the palette (0..{len(pal) - 1})")
            targets.append((index, colour))
            continue
        matches = np.flatnonzero((pal.rgb == np.array(parse_color(key), np.uint8)).all(1))
        if not matches.size:
            raise PaletteError(f"skin colour {key} is not in the palette")
        targets.extend((int(index), colour) for index in matches)
    return targets


def variant_colors(palette: Any, kind: str, *, color: Any = None, mapping: Any = None) -> NDArray[np.uint8]:
    """换色变体里每个调色板序号显示的颜色，``(n, 3)`` uint8。

    ``hitflash``：所有颜色变成 ``color``（默认白色）。``silhouette``：所有颜色变成 ``color``（默认黑色）。
    ``frozen``：在 OKLab 里做冰冻色调，提亮（L' = 0.3 + 0.7 L）并把彩度拉向青蓝。``skin``：``mapping`` 指定的
    颜色换掉，其余不变。透明的颜色位保留它的占位颜色。
    """
    pal = as_palette(palette)
    base = pal.rgb.copy()
    if kind == "hitflash":
        colours = np.tile(np.array(parse_color("#ffffff" if color is None else color), np.uint8), (len(pal), 1))
    elif kind == "silhouette":
        colours = np.tile(np.array(parse_color("#000000" if color is None else color), np.uint8), (len(pal), 1))
    elif kind == "frozen":
        lab = pal.lab.astype(np.float64)
        tinted = np.empty_like(lab)
        tinted[:, 0] = _FROZEN_LIGHTNESS[0] + _FROZEN_LIGHTNESS[1] * lab[:, 0]
        for axis, ice in ((1, _FROZEN_ICE_AB[0]), (2, _FROZEN_ICE_AB[1])):
            tinted[:, axis] = _FROZEN_KEEP_CHROMA * lab[:, axis] + (1.0 - _FROZEN_KEEP_CHROMA) * ice
        colours = from_oklab(tinted)
    elif kind == "skin":
        colours = base.copy()
        for index, colour in _skin_targets(pal, mapping):
            colours[index] = colour
    else:
        raise PaletteError(f"unknown variant {kind!r}; use one of {', '.join(VARIANT_KINDS)}")
    slot = pal.transparent_index
    if slot is not None and slot < len(pal):
        colours[slot] = base[slot]
    return colours.astype(np.uint8)


def luts(palette: Any, *, variants: Sequence[str] = ("hitflash", "frozen", "silhouette"),
         skins: Mapping[str, Any] | None = None, flash_color: Any = None, silhouette_color: Any = None,
         snap: bool = False) -> dict[str, Any]:
    """换色查找表：每一行（原色、各个变体、再是每个换皮）每个序号一个颜色。

    以序号存储的精灵要显示变体 ``v``，就从 ``v`` 那一行读第 ``index`` 个颜色（lut_image() 把各行画成 256 宽的
    贴图）。``skins`` 把行名映射到一个换皮（见 variant_colors）。``snap`` 时每个变体颜色挪到 OKLab 最近的调色板
    颜色，这一行同时也是序号重映射表（``index``），烘焙出来的帧仍在调色板上。透明序号在每一行都是
    ``#00000000``。返回 palette_luts.v1 的主体（不含文件引用）。
    """
    pal = as_palette(palette)
    rows: dict[str, tuple[str, NDArray[np.uint8]]] = {"identity": ("identity", pal.rgb.copy())}
    for kind in variants:
        if kind not in ("hitflash", "frozen", "silhouette"):
            raise PaletteError(f"unknown LUT variant {kind!r}; use hitflash, frozen, silhouette or skins")
        color = flash_color if kind == "hitflash" else silhouette_color if kind == "silhouette" else None
        rows[kind] = (kind, variant_colors(pal, kind, color=color))
    for name, mapping in (skins or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(name)) or str(name) in rows:
            raise PaletteError(f"bad or duplicate LUT row name {name!r}")
        rows[str(name)] = ("skin", variant_colors(pal, "skin", mapping=mapping))
    slot = pal.transparent_index
    table: dict[str, Any] = {}
    for name, (kind, row_colours) in rows.items():
        entry: dict[str, Any] = {"kind": kind}
        colours = row_colours
        if snap and kind != "identity":
            remap = nearest_index(colours, pal)
            colours = pal.rgb[remap]
            entry["index"] = [int(value) for value in remap]
        hexes = [hex_color(colour) for colour in colours]
        if slot is not None and slot < len(pal):
            hexes[slot] = "#00000000"
            if "index" in entry:
                entry["index"][slot] = slot
        entry["colors"] = hexes
        table[name] = entry
    return {"schema": PALETTE_LUTS_SCHEMA, "size": len(pal), "transparent_index": slot,
            "rows": list(rows), "luts": table}


def lut_image(lut_document: Mapping[str, Any]) -> NDArray[np.uint8]:
    """luts() 文档的查找表贴图：``(行数, 256, 4)`` uint8 RGBA。

    第 ``r`` 行是 ``rows[r]`` 那一行在序号 ``0..size-1`` 上的颜色；透明序号和没用到的列是 ``(0, 0, 0, 0)``。
    在 ``(序号, 行)`` 处用最近邻采样读取。
    """
    names = list(lut_document["rows"])
    texture = np.zeros((len(names), LUT_WIDTH, 4), np.uint8)
    for row, name in enumerate(names):
        for index, value in enumerate(lut_document["luts"][name]["colors"]):
            if value.lower() == "#00000000":
                continue
            texture[row, index, :3] = parse_color(value)
            texture[row, index, 3] = 255
    return texture


def palettize_lut(palette: Any, *, size: int = 32) -> NDArray[np.uint8]:
    """RGB 到调色板的查找条，``(size, size * size, 4)`` uint8 RGBA。

    纹素 ``(x = r + size * b, y = g)`` 存 RGB 档位 ``(r, g, b)`` 在 OKLab 里最近的调色板颜色，档位 ``v`` 对应 8 位的
    ``round(v * 255 / (size - 1))``。后处理着色器把颜色量化成每通道 ``size`` 档，再用最近邻读这张条，
    就能把整个画面调色板化。
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 2 <= size <= 64:
        raise PaletteError("palettize LUT size must be an integer 2..64")
    pal = as_palette(palette)
    levels = np.floor(np.arange(size) * 255.0 / (size - 1) + 0.5).astype(np.uint8)
    green, blue, red = np.meshgrid(levels, levels, levels, indexing="ij")
    grid = np.stack([red, green, blue], axis=-1)            # (g, b, r, 3)
    colours = pal.rgb[nearest_index(grid, pal)]
    strip = np.empty((size, size * size, 4), np.uint8)
    strip[..., :3] = colours.reshape(size, size * size, 3)  # x = r + size * b
    strip[..., 3] = 255
    return strip


# --------------------------------------------------------------------------- logical pixel grid

def _grid_pixels(rgba: Any) -> NDArray[np.int16]:
    pixels = _rgba(rgba)
    pixels[pixels[..., 3] == 0, :3] = 0
    return pixels.astype(np.int16)


def _boundary_counts(pixels: NDArray[np.int16], tol: int
                     ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """每个列间隙、每个行间隙上的边界数（任一通道和邻居相差超过 ``tol``）。"""
    change_x = np.abs(np.diff(pixels, axis=1)).max(axis=-1) > tol
    change_y = np.abs(np.diff(pixels, axis=0)).max(axis=-1) > tol
    counts_x, counts_y = change_x.sum(axis=0).astype(float), change_y.sum(axis=1).astype(float)
    return counts_x, counts_y, float(counts_x.sum() + counts_y.sum())


def _lattice(counts_x: NDArray[np.float64], counts_y: NDArray[np.float64], total: float, period: int,
             phase: Sequence[int] | None = None) -> tuple[float, float, int, int]:
    """一个周期的 ``(score, rate, phase_x, phase_y)``：没给 ``phase`` 时取最好的相位。"""
    hits_x = np.bincount(np.arange(1, len(counts_x) + 1) % period, weights=counts_x, minlength=period)
    hits_y = np.bincount(np.arange(1, len(counts_y) + 1) % period, weights=counts_y, minlength=period)
    if phase is None:
        phase_x, phase_y = int(np.argmax(hits_x)), int(np.argmax(hits_y))
    else:
        phase_x, phase_y = int(phase[0]) % period, int(phase[1]) % period
    rate = float((hits_x[phase_x] + hits_y[phase_y]) / total)
    return (rate - 1.0 / period) / (1.0 - 1.0 / period), rate, phase_x, phase_y


def _uniformity(pixels: NDArray[np.int16], period: int, phase_x: int, phase_y: int, tol: int) -> float:
    height, width = pixels.shape[:2]
    rows, cols = (height - phase_y) // period, (width - phase_x) // period
    if not rows or not cols:
        return 1.0
    blocks = pixels[phase_y:phase_y + rows * period, phase_x:phase_x + cols * period]
    blocks = blocks.reshape(rows, period, cols, period, 4).transpose(0, 2, 1, 3, 4).reshape(rows, cols, -1, 4)
    uniform = np.abs(blocks - np.median(blocks, axis=2, keepdims=True)).max(axis=(2, 3)) <= tol
    occupied = (blocks[..., 3] > 0).any(axis=2)
    return float(uniform[occupied].mean()) if occupied.any() else float(uniform.mean())


def _grid_result(period: int, phase_x: int, phase_y: int, score: float, rate: float, uniformity: float,
                 min_score: float) -> dict[str, Any]:
    return {"period": int(period), "phase": [phase_x, phase_y], "score": round(float(score), 3),
            "uniformity": round(uniformity, 3), "boundary_hit_rate": round(float(rate), 3),
            "chance_rate": round(1.0 / period, 3), "has_grid": bool(score >= min_score)}


_NO_BOUNDARIES: dict[str, Any] = {"period": 1, "phase": [0, 0], "score": 0.0, "uniformity": 1.0,
                                  "boundary_hit_rate": 0.0, "chance_rate": 1.0, "has_grid": False}


def detect_grid(rgba: Any, max_period: int = 24, tol: int = 24, min_score: float = 0.5) -> dict[str, Any]:
    """估计放大图或像素风格图的逻辑像素格子。

    算法和结果的键同 codeart_core.detect_grid：邻居之间颜色或透明度变化超过 ``tol`` 的是边界；对每个整数周期
    2..max_period 找最好的 x、y 相位；``score`` 是落在这个格子上的边界比例，换算成 0 表示碰运气（1/period）、
    1 表示全部落在格子上。真周期的约数得分相同，所以取与最高分相差 0.02 以内的最大周期。``uniformity`` 是
    非空的 period x period 块里，所有像素都在块中位数 ``tol`` 以内的比例；``has_grid`` 是
    ``score >= min_score``。
    """
    pixels = _grid_pixels(rgba)
    height, width = pixels.shape[:2]
    max_period = max(2, min(int(max_period), max(height, width) // 2))
    counts_x, counts_y, total = _boundary_counts(pixels, tol)
    if total == 0:
        return dict(_NO_BOUNDARIES, phase=[0, 0])
    candidates = [(*_lattice(counts_x, counts_y, total, period), period) for period in range(2, max_period + 1)]
    top = max(candidate[0] for candidate in candidates)
    score, rate, phase_x, phase_y, period = max((c for c in candidates if c[0] >= top - 0.02),
                                                key=lambda c: (c[4], c[0]))
    uniformity = _uniformity(pixels, period, phase_x, phase_y, tol)
    return _grid_result(period, phase_x, phase_y, score, rate, uniformity, min_score)


def grid_score(rgba: Any, period: int, *, phase: Sequence[int] | None = None, tol: int = 24,
               min_score: float = 0.5) -> dict[str, Any]:
    """detect_grid 对一个给定 ``period``（和 ``phase``，不给时取最好的）的测量。周期小于 2 时抛 PaletteError。"""
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or period < 2:
        raise PaletteError(f"a grid period is an integer >= 2, got {period!r}")
    pixels = _grid_pixels(rgba)
    counts_x, counts_y, total = _boundary_counts(pixels, tol)
    if total == 0:
        return dict(_NO_BOUNDARIES, period=int(period), phase=[0, 0] if phase is None else
                    [int(phase[0]) % period, int(phase[1]) % period], chance_rate=round(1.0 / period, 3))
    score, rate, phase_x, phase_y = _lattice(counts_x, counts_y, total, int(period), phase)
    uniformity = _uniformity(pixels, int(period), phase_x, phase_y, tol)
    return _grid_result(int(period), phase_x, phase_y, score, rate, uniformity, min_score)
