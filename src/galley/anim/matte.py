"""色键抠图：把纯色背景（品红、绿、蓝）上的画面抠成带软边的透明图，并修补颜色和闪烁。

- 抠图：`soft_matte` 是主力，按"已知背景色"的混合模型算软边透明度（加权 YCbCr 空间、候选透明度、
  向内单调、反混色、去色带、可选的内部去溢色和去噪点），被主体围住的背景色空洞也按颜色判成背景；
  `soft_matte_regions` 在整张序列图上只抠有内容的区域，结果和 `soft_matte` 逐字节相同；
  `dominance_matte` 是按"偏向背景色的程度"直接算透明度的快速抠图；`legacy_hard_key` /
  `legacy_border_flood_key` 逐字节复刻上游旧版（cfed170）的两种二值抠图，留作对照。
- 背景色：`estimate_key` 从边框估计实际的背景色（生成的图会偏色）；`choose_key_color` 按定稿图的
  颜色挑一个不和设计撞色的背景色；`key_material_share` / `auto_interior_despill` 判断要不要做内部去溢色。
- 修颜色：`despill`、`unmix`、`protect_mask`、`protect_design_colours`、`complement_cleanup`；
  `remove_enclosed_pockets` 清掉抠图后残留的背景色空洞。
- 视频：`temporal_alpha_hysteresis` 压住帧间透明度闪烁，`flip_count` 量闪烁。
- `matte_qa` 量抠图残留；`key_still` 是给静态图的一步到位入口。

约定：图片是 8 位直通透明度 RGBA（`H x W x 4` 的 uint8 数组或 Pillow 图）；输出在透明度为 0 处
RGB 清零。背景色写成名字（`magenta`、`green`、`blue`）、`#rrggbb` 或 RGB 三元组。某颜色对背景色的
"偏向度"（dominance）是它偏向背景色那几个通道的程度：品红是 `min(R, B) - G`，绿是 `G - max(R, B)`，
蓝是 `B - max(R, G)`。没有逐像素的 Python 循环。

阈值都是上游拿实测视频（Ryo 片段等）调出来的，不要改；行内注释里的 S03、D15、report v2 之类是上游的
决策和报告编号，方便以后对照上游同步。

上游：agent-sprite-forge 0.7.0 的 shared/forge_matte.py（API 1.1）。
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, NamedTuple, overload

import numpy as np
import numpy.typing as npt
from PIL import Image

from galley.image import raster

Array = npt.NDArray[Any]
U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]
Mask = npt.NDArray[np.bool_]

FORGE_MATTE_API_VERSION = "1.1"  # 上游 forge_matte 的 API 版本，导出包的 libraries 里记它

DECLARED_KEYS = {"magenta": (255, 0, 255), "green": (0, 255, 0), "blue": (0, 0, 255)}
KEY_QUALITIES = ("hard", "soft", "dominance", "auto")
DESPILL_MODES = ("off", "edge", "all", "auto")

KEY_MATERIAL_SHARE_MAX = 0.005   # subject owns no key-coloured material at or below this share (auto despill)
KEY_TOLERANCE = 48.0             # RGB distance of key noise (codec ring noise p99.9 7, max 35)
OVERLAP_DOMINANCE = 40.0         # a design colour this key-dominant fights the key (choose_key_color)
SPILL_HUE_BALANCE = 0.5          # matte_qa: two-channel key spill keeps min/max of its channels at or above this
DESIGN_TOLERANCE = 12.0          # matte_qa: a ring pixel this close (RGB) to a master colour is design, not spill
DESIGN_ALPHA = 128               # design_palette: master pixels at least this opaque give the design colours
LOCAL_BACKGROUND_RADIUS = 12     # px window of the local background estimate B(x)

_LUMA = (0.299, 0.587, 0.114)
_YCC = np.array([[0.299, 0.587, 0.114],
                 [-0.168736, -0.331264, 0.5],
                 [0.5, -0.418688, -0.081312]], np.float32)
_KEY_SEARCH = 160.0       # ring pixels this close to the declared key are key candidates
_MIN_KEY_SHARE = 0.12     # ... and they must be at least this share of the ring
_MIN_KEY_DOMINANCE = 60.0  # an estimated key must still lean this far to its channels
_MIN_COVERAGE = 0.01      # below this share of key pixels, an image with alpha keeps its own alpha
_OPAQUE = 250             # ring pixels at or above this alpha count as opaque backdrop


# --------------------------------------------------------------------------- parameters and keys

@dataclass(frozen=True)
class KeyParams:
    """`soft_matte` 的参数；字段和默认值照搬上游定稿的 keyer_proto_v13_frozen.py。

    在 Ryo 片段的第 10、30、100-107、135 帧上调好后冻结（report v2 5.1），不要改。
    静态图（色度没有二次采样）用 `STILL_KEY_PARAMS`。
    """

    w_chroma: float = 0.2     # chroma weight in the matting space (luma weight 1)
    t_bg: float = 18.0        # weighted |C-K| at/below: background
    t_fg: float = 40.0        # weighted |C-K| at/above: subject-like (outline core etc.)
    keylike: float = 0.5      # key dominance >= keylike * the key's (and |S-SK| < t_fg): background
    r_a: int = 3              # alpha zone: px from background where partial alpha is allowed
    r_c: int = 6              # colour-clean zone: px from background (chroma smear reach 3-5 px)
    radius: int = 4           # candidate search radius (px)
    tau: float = 6.0          # residual allowance (weighted units)
    kappa: float = 0.6        # residual allowance proportional to |p-K|
    temp: float = 0.4         # soft-min temperature over candidate alphas
    a_lo: float = 0.04        # alpha below -> 0
    a_hi: float = 0.96        # alpha above -> 1
    unmix_from: float = 0.0   # luma blend toward the exact un-mix: from 0 here to 1 at alpha 1
    excess_slack: float = 3.0  # allowed key excess above the local deep-interior excess
    ref_r: int = 10           # neighbourhood (px) for the local excess reference (box mean)
    speck_steps: int = 3      # hysteresis steps from alpha >= 0.5
    monotone: bool = True     # alpha non-decreasing inward along distance-to-background levels
    interior_despill: bool = False  # clamp key excess on ALL visible pixels (see the auto rule)
    snap: str = "ramp"        # "ramp": (a-a_lo)/(a_hi-a_lo) clipped; "hard": cut at a_lo/a_hi
    refine: str = "none"      # "guided": luma-guided filter on alpha in the zone (worse on video)
    gf_r: int = 2             # guided filter radius
    gf_eps: float = 0.004     # guided filter regulariser (alpha and luma/255 units)

    def __post_init__(self) -> None:
        if self.snap not in ("ramp", "hard") or self.refine not in ("none", "guided"):
            raise ValueError("KeyParams.snap must be 'ramp' or 'hard'; refine 'none' or 'guided'.")
        if not (self.w_chroma > 0 and 0 <= self.t_bg < self.t_fg and 0 <= self.a_lo < self.a_hi <= 1
                and self.temp > 0 and min(self.r_a, self.radius) >= 1
                and min(self.r_c, self.ref_r, self.speck_steps, self.gf_r) >= 0):
            raise ValueError(f"Invalid KeyParams: {self}")

    def to_dict(self) -> dict[str, Any]:
        """全部字段的字典（写进报告用）。"""
        return asdict(self)


DEFAULT_KEY_PARAMS = KeyParams()  # 视频帧用的默认参数
STILL_KEY_PARAMS = KeyParams(w_chroma=1.0, r_c=3)  # stills have full-resolution chroma (report v2 P2-2)


class _KeyModel(NamedTuple):
    rgb: F32                # float32 (3,)
    high: tuple[int, ...]   # the key's channels (above mid-grey)
    low: tuple[int, ...]    # the other channels
    luma_gain: float        # BT.601 luma of the key channels, restored by despill


def _key_rgb(key: Any) -> F32:
    """A key name, ``#rrggbb`` or an RGB triple as a float32 ``(3,)`` array."""
    if isinstance(key, str):
        text = key.strip().lower()
        if text in DECLARED_KEYS:
            return np.array(DECLARED_KEYS[text], np.float32)
        digits = text[1:] if text.startswith("#") else text
        if len(digits) == 6:
            try:
                return np.array([int(digits[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
            except ValueError:
                pass
        raise ValueError(f"Unknown key {key!r}; use magenta, green, blue, #rrggbb or an RGB triple.")
    value = np.asarray(key, dtype=np.float32).reshape(-1)
    if value.shape != (3,) or not np.all(np.isfinite(value)) or value.min() < 0 or value.max() > 255:
        raise ValueError(f"A key colour needs three channel values in 0..255; got {key!r}.")
    return value


def _key_model(key: Any) -> _KeyModel:
    rgb = _key_rgb(key)
    high = tuple(int(c) for c in np.flatnonzero(rgb > 127.5))
    low = tuple(int(c) for c in np.flatnonzero(rgb <= 127.5))
    if not high or not low:
        raise ValueError(f"Key {rgb.tolist()} is not a chroma colour; it needs both strong and weak channels.")
    return _KeyModel(rgb, high, low, round(sum(_LUMA[c] for c in high), 6))


def _dominance(rgb: Array, model: _KeyModel) -> Array:
    """``min(key channels) - max(other channels)``: for magenta exactly ``min(R, B) - G``."""
    high = [rgb[..., c] for c in model.high]
    low = [rgb[..., c] for c in model.low]
    lead = high[0] if len(high) == 1 else np.minimum(high[0], high[1])
    rest = low[0] if len(low) == 1 else np.maximum(low[0], low[1])
    return np.asarray(lead - rest)


def _hex(rgb: Any) -> str:
    return "#" + "".join(f"{round(float(v)):02x}" for v in rgb)


# --------------------------------------------------------------------------- array helpers

def _pixels(image: Any) -> U8:
    """uint8 ``H x W x 3`` or ``H x W x 4`` array of an Image or array (premultiplied modes refused)."""
    if isinstance(image, Image.Image):
        if image.mode in ("RGBa", "La"):
            raise ValueError(f"Expected straight alpha; got premultiplied mode {image.mode}.")
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        return np.asarray(image)
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"Expected an 8-bit RGB or RGBA image; got {array.dtype} {array.shape}.")
    return array


def _rgba(image: Any) -> U8:
    """A new uint8 RGBA array (RGB input becomes opaque)."""
    array = _pixels(image)
    if array.shape[2] == 4:
        return array.copy()
    return np.dstack([array, np.full(array.shape[:2], 255, np.uint8)])


def _split(image: Any) -> tuple[Array, Array | None]:
    """``(rgb, alpha)`` uint8 arrays; alpha is None for RGB input."""
    array = _pixels(image)
    if array.shape[2] == 3:
        return array, None
    return array[..., :3], array[..., 3]


def _alpha01(plane: Any) -> F32:
    """Alpha in 0..1 (float32) from a uint8 plane, a 0..1 float plane, a bool mask or an RGBA frame."""
    if isinstance(plane, Image.Image):
        array = np.asarray(plane) if plane.mode == "L" else np.asarray(plane.convert("RGBA"))[..., 3]
    else:
        array = np.asarray(plane)
        if array.ndim == 3 and array.shape[2] in (2, 4):
            array = array[..., -1]
    if array.ndim != 2:
        raise ValueError(f"Expected an alpha plane or an RGBA frame; got shape {array.shape}.")
    if array.dtype == bool:
        return array.astype(np.float32)
    if array.dtype == np.uint8:
        return array.astype(np.float32) / np.float32(255.0)
    return np.clip(array.astype(np.float32), 0.0, 1.0)


def _mask(mask: Any, shape: tuple[int, int], name: str) -> Mask | None:
    if mask is None:
        return None
    array = np.asarray(mask, dtype=bool)
    if array.shape != shape:
        raise ValueError(f"{name} mask shape {array.shape} does not match the image {shape}.")
    return array


def _grow(mask: Array) -> Array:
    """One 8-neighbour (3 x 3) dilation step; the canvas exterior never counts."""
    grown = mask.copy()
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    result = grown.copy()
    result[1:] |= grown[:-1]
    result[:-1] |= grown[1:]
    return result


# Distances and dilations: raster.distance_to(mask, cap) (Chebyshev, capped at cap + 1, uint8 here) and
# raster.dilate_square(mask, radius) (clipped windows, Pillow MaxFilter(2r+1) on a mask), promoted from
# this module's former _distance_to and _dilate with identical results (D30).


def _box_max(image: Array, radius: int) -> Array:
    result = image.copy()
    for _ in range(radius):
        grown = result.copy()
        np.maximum(grown[:, 1:], result[:, :-1], out=grown[:, 1:])
        np.maximum(grown[:, :-1], result[:, 1:], out=grown[:, :-1])
        step = grown.copy()
        np.maximum(step[1:], grown[:-1], out=step[1:])
        np.maximum(step[:-1], grown[1:], out=step[:-1])
        result = step
    return result


def _box_sum(image: Array, radius: int) -> Array:
    """Sum over a ``(2r+1)^2`` window via an integral image (edges clipped), as float32.

    The integral image accumulates in the input's dtype (float32 in v13);
    pass float64 when whole-image sums can exceed 2**24.
    """
    height, width = image.shape
    integral = np.zeros((height + 1, width + 1), np.float64)
    integral[1:, 1:] = image.cumsum(0).cumsum(1)
    y0 = np.clip(np.arange(height) - radius, 0, height)
    y1 = np.clip(np.arange(height) + radius + 1, 0, height)
    x0 = np.clip(np.arange(width) - radius, 0, width)
    x1 = np.clip(np.arange(width) + radius + 1, 0, width)
    return (integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0]).astype(np.float32)


def _guided_filter(guide: Array, source: Array, radius: int, eps: float) -> Array:
    """He et al. guided filter with a grey guide; box sums via integral images."""
    count = _box_sum(np.ones_like(guide), radius)
    mean_i = _box_sum(guide, radius) / count
    mean_p = _box_sum(source, radius) / count
    cov_ip = _box_sum(guide * source, radius) / count - mean_i * mean_p
    var_i = _box_sum(guide * guide, radius) / count - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return (_box_sum(a, radius) / count) * guide + _box_sum(b, radius) / count


def _disk(radius: int) -> Array:
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
               if (dy or dx) and dy * dy + dx * dx <= radius * radius + radius]
    return np.array(offsets, np.int32).reshape(-1, 2)


def _border_connected(mask: Array, connectivity: int) -> Array:
    """True pixels whose ``connectivity``-connected component touches the canvas edge."""
    labels, count = raster.label_components(mask, connectivity)
    touching = np.zeros(count + 1, bool)
    if count:
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            touching[edge] = True
        touching[0] = False
    return touching[labels]


def _to_oklab(rgb: Array) -> Array:
    """sRGB 0..255 (any shape ``... x 3``) to OKLab (Ottosson 2020), float32."""
    c = np.asarray(rgb, np.float32) / np.float32(255.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lms = linear @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                             [0.2119034982, 0.6806995451, 0.1073969566],
                             [0.0883024619, 0.2817188376, 0.6299787005]], np.float32).T
    return np.cbrt(lms) @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                    [1.9779984951, -2.4285922050, 0.4505937099],
                                    [0.0259040371, 0.7827717662, -0.8086757660]], np.float32).T


def _matting_space(w_chroma: float) -> tuple[Array, Array]:
    """``(M, M^-1)``: RGB to the weighted space ``(Y, sqrt(w)Cb, sqrt(w)Cr)`` and back."""
    weight = np.float32(np.sqrt(w_chroma))
    matrix = (_YCC * np.array([[1.0], [weight], [weight]], np.float32)).astype(np.float32)
    return matrix, np.linalg.inv(matrix).astype(np.float32)


# --------------------------------------------------------------------------- key estimation and choice

def _ring_mask(height: int, width: int, ring: int) -> Array:
    mask = np.zeros((height, width), bool)
    mask[:ring] = mask[-ring:] = True
    mask[:, :ring] = mask[:, -ring:] = True
    return mask


def estimate_key(rgb: Any, declared: Any = "magenta", ring: int = 8) -> tuple[F32, dict[str, Any]]:
    """从边框一圈估计实际的背景色（report v2 5.1；jev process-sprite.py:57-82）。

    边框里离声明的背景色 160 以内的像素算候选；候选占边框 12% 以上时，取它们的中位数，再用离这个
    中位数 48 以内的边框像素重取一次中位数。生成的图会偏色：Grok 的 JPEG 是 (235, 21, 175)、Codex 的
    PNG 是 (249, 5, 249)、图生视频的帧是 (202, 80, 177)。估出来的颜色仍偏向声明色的通道（偏向度
    >= 60）才算有效，否则退回声明的颜色。

    `rgb` 可以带透明度（RGBA 数组或图）。边框上透明的像素不算；图本身有真透明、背景色覆盖不到 1%
    （或边框大半透明）时报 `use_native_alpha`：保留它自己的透明度，不要抠。

    返回 `(key, info)`：`key` 是 float32 的 `(3,)`；`info` 有 `key`、`declared`、`declared_rgb`、
    `source`（border_median、declared 或 native_alpha）、`valid`、`reason`、`ring_px`、`near_share`、
    `ring_share`、`coverage`、`distance_from_declared`、`native_alpha`、`use_native_alpha`。
    """
    ring = operator.index(ring)
    if ring < 1:
        raise ValueError("ring must be at least 1 px.")
    colour, alpha = _split(rgb)
    model = _key_model(declared)
    pixels = colour.astype(np.float32)
    height, width = pixels.shape[:2]
    opaque = None if alpha is None else alpha >= _OPAQUE
    native = alpha is not None and bool((alpha < 255).any())
    ring_mask = _ring_mask(height, width, min(ring, max(1, height // 2), max(1, width // 2)))
    ring_all = int(ring_mask.sum())
    if opaque is not None:
        ring_mask &= opaque
    samples = pixels[ring_mask].reshape(-1, 3)
    info: dict[str, Any] = {
        "declared": declared if isinstance(declared, str) else _hex(model.rgb),
        "declared_rgb": [int(v) for v in model.rgb],
        "ring_px": int(samples.shape[0]),
        "native_alpha": native,
        "use_native_alpha": False,
    }
    key = model.rgb.copy()
    reason = None
    near = np.sqrt(((samples - model.rgb) ** 2).sum(-1)) <= _KEY_SEARCH if samples.size else np.zeros(0, bool)
    info["near_share"] = float(near.sum() / max(1, ring_all))
    if near.sum() < _MIN_KEY_SHARE * ring_all or not near.any():
        reason = f"fewer than {_MIN_KEY_SHARE:.0%} of the border ring is near the declared key"
    else:
        first = np.median(samples[near], axis=0).astype(np.float32)
        close = np.sqrt(((samples - first) ** 2).sum(-1)) <= KEY_TOLERANCE
        key = np.median(samples[close], axis=0).astype(np.float32)
        if float(_dominance(key, model)) < _MIN_KEY_DOMINANCE:
            reason = f"the border median {_hex(key)} is not key-coloured (dominance below {_MIN_KEY_DOMINANCE:g})"
            key = model.rgb.copy()
    valid = reason is None
    offset = pixels - key
    covered = (offset * offset).sum(-1) <= KEY_TOLERANCE * KEY_TOLERANCE
    considered = opaque if opaque is not None else np.ones((height, width), bool)
    coverage = float((covered & considered).sum() / max(1, int(considered.sum())))
    ring_share = float(np.mean(np.sqrt(((samples - key) ** 2).sum(-1)) <= KEY_TOLERANCE)) if samples.size else 0.0
    if native and (coverage < _MIN_COVERAGE or samples.shape[0] < 0.5 * ring_all):
        info["use_native_alpha"] = True
        reason = "the image has real transparency and almost no key-coloured backdrop"
    info.update({
        "key": [round(float(v), 2) for v in key],
        "source": "native_alpha" if info["use_native_alpha"] else ("border_median" if valid else "declared"),
        "valid": valid,
        "reason": reason,
        "ring_share": ring_share,
        "coverage": coverage,
        "distance_from_declared": round(float(np.sqrt(((key - model.rgb) ** 2).sum())), 2),
    })
    return key, info


def _material_share(rgb: Array, subject: Array, model: _KeyModel, min_excess: float) -> float:
    """Share of deep-interior subject pixels (more than 6 px from non-subject) with dominance >= min_excess."""
    deep = subject & (raster.distance_to(~subject, 6) > 6)
    if not deep.any():
        return 0.0
    return float((_dominance(rgb, model)[deep] >= min_excess).mean())


def key_material_share(rgb: Any, key: Any = None, *, min_excess: float = 8.0,
                       subject_distance: float = 64.0) -> float:
    """主体深处（离非主体 6 像素以上）偏向度不低于 `min_excess` 的像素占比。

    主体是离背景色至少 `subject_distance`（RGB 距离）的像素，`rgb` 带透明度时只算不透明的。占比不超过
    `KEY_MATERIAL_SHARE_MAX`（0.5%）时，说明主体本身没有背景色系的材质，里面的背景色调都是生成器
    画上去的，可以做内部去溢色（report v2 5.1）。上游原型用 120，会漏掉离品红 100-120 的紫色设计
    （如 (180, 60, 200)）把它洗灰；64 对 Ryo 定稿图仍给出 0.000116。`key` 为 None 或名字时从边框估计。
    """
    colour, alpha = _split(rgb)
    pixels = colour.astype(np.float32)
    if key is None or (isinstance(key, str) and key.strip().lower() in DECLARED_KEYS):
        key_rgb, _ = estimate_key(rgb, "magenta" if key is None else key)
    else:
        key_rgb = _key_rgb(key)
    model = _key_model(key_rgb)
    subject = np.sqrt(((pixels - key_rgb) ** 2).sum(-1)) >= subject_distance
    if alpha is not None:
        subject &= alpha >= _OPAQUE
    return _material_share(pixels, subject, model, min_excess)


def auto_interior_despill(reference: Any = None, frames: Sequence[Any] = (), *, key: Any = None,
                          sample: int = 16) -> dict[str, Any]:
    """给一段视频决定 `KeyParams.interior_despill`：report v2 5.1 的自动规则。

    只有主体没有背景色系材质时才开：参考图（有定稿图时传它）和最多 `sample` 张均匀抽取的帧的中位数，
    两者的 `key_material_share` 都不超过 `KEY_MATERIAL_SHARE_MAX`（0.5%）。Ryo 片段上参考图是
    0.000116、片段中位数 0.0024，所以开；紫色或粉色的衣服会让它关。返回写进流程元数据的决定：
    `interior_despill`、`reference_share`、`clip_sample_frames`、`clip_median_share`、`clip_max_share`、`rule`。
    """
    if reference is None and len(frames) == 0:
        raise ValueError("auto_interior_despill needs a reference still or clip frames.")
    decision: dict[str, Any] = {"rule": f"reference still and clip median key-material share <= "
                                        f"{KEY_MATERIAL_SHARE_MAX:.1%}"}
    enabled = True
    if reference is not None:
        decision["reference_share"] = key_material_share(reference, key)
        enabled &= decision["reference_share"] <= KEY_MATERIAL_SHARE_MAX
    if len(frames):
        count = min(operator.index(sample), len(frames))
        last = len(frames) - 1
        picks = sorted({math.floor(k * last / max(1, count - 1) + 0.5) for k in range(count)})
        shares = [key_material_share(frames[index], key) for index in picks]
        decision.update({"clip_sample_frames": picks, "clip_median_share": float(np.median(shares)),
                         "clip_max_share": float(max(shares))})
        enabled &= decision["clip_median_share"] <= KEY_MATERIAL_SHARE_MAX
    decision["interior_despill"] = bool(enabled)
    return decision


def _subject_pixels(master: Array, alpha: Array | None) -> Array:
    """The master's subject colours: its visible pixels, or, on an opaque master with a uniform
    border colour, the pixels more than 2 px inside that backdrop (the anti-aliased rim is a mix).
    A master that is all backdrop counts as all subject."""
    if alpha is not None and (alpha < 255).any():
        return master[alpha >= 128]
    height, width = master.shape[:2]
    ring = _ring_mask(height, width, min(8, max(1, height // 2), max(1, width // 2)))
    samples = master[ring].astype(np.float32)
    backdrop = np.median(samples, axis=0)
    if np.mean(np.sqrt(((samples - backdrop) ** 2).sum(-1)) <= KEY_TOLERANCE) >= 0.5:
        near = np.sqrt(((master.astype(np.float32) - backdrop) ** 2).sum(-1)) <= KEY_TOLERANCE
        inside = raster.distance_to(near, 2) > 2
        if inside.any():
            return master[inside]
    return master.reshape(-1, 3)


def choose_key_color(master_rgba: Any, candidates: Sequence[Any] = ("magenta", "green", "blue")) -> dict[str, Any]:
    """按定稿图自己的颜色挑一个不撞色的背景色（Dusk prepare-actors.py L18）。

    某候选色在主体像素里有超过 `KEY_MATERIAL_SHARE_MAX` 的像素偏向度达到 `OVERLAP_DOMINANCE`（40）时
    淘汰，比如紫衣服 (180, 60, 200)、粉围巾配品红。按顺序取第一个没淘汰的；全被淘汰时取撞得最少的，
    `status` 为 `conflict`。主体是 RGBA 定稿图的可见像素，或不透明定稿图里离均匀边框色较远的像素。
    返回的 `prompt_background` 可以直接写进出图提示词。
    """
    colour, alpha = _split(master_rgba)
    subject = _subject_pixels(colour, alpha).astype(np.float32)
    if subject.shape[0] == 0:
        raise ValueError("The master has no visible subject pixels.")
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        model = _key_model(candidate)
        dominance = _dominance(subject, model)
        share = float(np.mean(dominance >= OVERLAP_DOMINANCE))
        rows.append({
            "key": candidate if isinstance(candidate, str) else _hex(model.rgb),
            "rgb": [int(v) for v in model.rgb],
            "overlap_share": share,
            "material_share": float(np.mean(dominance >= 8.0)),
            "max_dominance": float(dominance.max()),
            "rejected": share > KEY_MATERIAL_SHARE_MAX,
        })
    accepted = [row for row in rows if not row["rejected"]]
    best = accepted[0] if accepted else min(rows, key=lambda row: row["overlap_share"])
    name = best["key"]
    return {
        "key": name,
        "rgb": best["rgb"],
        "hex": _hex(best["rgb"]),
        "status": "ok" if accepted else "conflict",
        "candidates": rows,
        "subject_px": int(subject.shape[0]),
        "rule": (f"reject a key when more than {KEY_MATERIAL_SHARE_MAX:.1%} of subject pixels have key "
                 f"dominance >= {OVERLAP_DOMINANCE:g}; first acceptable candidate wins"),
        "prompt_background": f"perfectly uniform solid {name} ({_hex(best['rgb'])}) background"
                             if name in DECLARED_KEYS else
                             f"perfectly uniform solid {_hex(best['rgb'])} background",
    }


# --------------------------------------------------------------------------- legacy keyers (bit-exact)

def legacy_hard_key(rgba: Any, threshold: float = 100, edge_threshold: float = 150) -> Image.Image:
    """逐位复刻上游旧版 `generate2dsprite.remove_bg_magenta`（cfed170 L426-471）的向量化版本。

    离 #FF00FF 小于 `threshold` 的可见像素一律清掉；再把离它小于 `edge_threshold`、经透明或已清掉的
    像素（8 连通）连到画布边的像素清掉。清掉的像素变成 (0, 0, 0, 0)；原本透明度 0 下藏着的 RGB 保留。
    和原版不同，不改传入的图。
    """
    pixels = _rgba(rgba)
    channels = pixels[..., :3].astype(np.int32)
    squared = (channels[..., 0] - 255) ** 2 + channels[..., 1] ** 2 + (channels[..., 2] - 255) ** 2
    distance = np.sqrt(squared.astype(np.float64))  # correctly rounded, like math.sqrt
    pixels[(pixels[..., 3] != 0) & (distance < threshold)] = 0
    edge = (pixels[..., 3] != 0) & (distance < edge_threshold)
    reached = _border_connected((pixels[..., 3] == 0) | edge, 8)
    pixels[reached & edge] = 0
    return Image.fromarray(pixels)


_LEGACY_MAGENTA = np.array([255, 0, 255], dtype=np.float32)


def legacy_border_flood_key(rgba: Any, dist: float = 55.0, despill: float = 0.0) -> Image.Image:
    """逐位复刻上游旧版 `video2dsprite.chroma_key_rgba`（cfed170 L103-173）的向量化版本。

    偏品红的像素（RGB 距离 <= `dist` 或亮粉）4 连通到画布边的变透明；被围住的背景色空洞仍不透明
    （用 `remove_enclosed_pockets` 去掉）。`despill`（0..1）从第一圈可见像素里减去偏向度超过 20 的
    那部分的这个比例。
    """
    if not math.isfinite(despill) or not 0 <= despill <= 1:
        raise ValueError("despill must be between 0 and 1")
    arr = _rgba(rgba)
    channels = arr[:, :, :3].astype(np.float32)
    distance = np.linalg.norm(channels - _LEGACY_MAGENTA, axis=2)
    red, green, blue = channels[:, :, 0], channels[:, :, 1], channels[:, :, 2]
    pinkish = (red > 160) & (blue > 160) & (green < 140) & ((red + blue) / 2 - green > 40)
    visited = _border_connected((distance <= dist) | pinkish, 4)

    out = arr.copy()
    out[visited, 3] = 0
    adjacent = np.zeros_like(visited)
    adjacent[1:] |= visited[:-1]
    adjacent[:-1] |= visited[1:]
    adjacent[:, 1:] |= visited[:, :-1]
    adjacent[:, :-1] |= visited[:, 1:]
    if despill:
        # The first visible ring only; RGB is still the input's, so its float channels are reused.
        ys, xs = np.nonzero(~visited & adjacent & (out[:, :, 3] > 0))
        near = channels[ys, xs]
        spill = np.maximum(0, np.minimum(near[:, 0], near[:, 2]) - near[:, 1])
        fringe = spill > 20
        if fringe.any():
            ys, xs = ys[fringe], xs[fringe]
            ring = out[ys, xs].astype(np.float32)
            amount = spill[fringe] * despill
            ring[:, 0] = np.clip(ring[:, 0] - amount, 0, 255)
            ring[:, 2] = np.clip(ring[:, 2] - amount, 0, 255)
            out[ys, xs] = ring.astype(np.uint8)
    out[out[:, :, 3] == 0, :3] = 0
    return Image.fromarray(out, "RGBA")


# --------------------------------------------------------------------------- mattes

def _local_key(pixels: Array, background: Array, key: Array, radius: int) -> Array:
    """B(x): mean colour of the background pixels within ``radius`` (Chebyshev); ``key`` where there are none."""
    count = _box_sum(background.astype(np.float64), radius)  # float64 input: exact whole-frame sums
    local = np.empty(pixels.shape, np.float32)
    for channel in range(3):
        total = _box_sum(np.where(background, pixels[..., channel], 0.0).astype(np.float64), radius)
        local[..., channel] = np.where(count > 0, total / np.maximum(count, 1.0), key[channel])
    return local


def _clamp_excess(rgb: Array, limit: Array, where: Array, model: _KeyModel) -> Array:
    """Clamp key dominance to ``limit`` on ``where``, preserving BT.601 luma (v13 ``_despill``)."""
    excess = _dominance(rgb, model)
    cut = np.where(where, np.maximum(0.0, excess - limit), 0.0).astype(np.float32)
    out = rgb.copy()
    for channel in model.high:
        out[..., channel] -= cut
    out += (model.luma_gain * cut)[..., None]
    return np.clip(out, 0.0, 255.0)


def _finish(alpha: Array, colour: Array, native: Array | None) -> U8:
    alpha8 = np.round(alpha * 255.0).astype(np.uint8)
    if native is not None:
        np.minimum(alpha8, native, out=alpha8)
    rgba = np.dstack([np.round(colour).astype(np.uint8), alpha8])
    rgba[alpha8 == 0, :3] = 0
    return rgba


@overload
def soft_matte(rgb: Any, params: KeyParams = ..., key: Any = ..., *, local_background: bool | int = ...,
               protect: Any = ..., return_debug: Literal[False] = ...) -> U8: ...


@overload
def soft_matte(rgb: Any, params: KeyParams = ..., key: Any = ..., *, local_background: bool | int = ...,
               protect: Any = ..., return_debug: Literal[True]) -> tuple[U8, dict[str, Any]]: ...


@overload
def soft_matte(rgb: Any, params: KeyParams = ..., key: Any = ..., *, local_background: bool | int = ...,
               protect: Any = ..., return_debug: bool) -> U8 | tuple[U8, dict[str, Any]]: ...


def soft_matte(rgb: Any, params: KeyParams = DEFAULT_KEY_PARAMS, key: Any = None, *,
               local_background: bool | int = False, protect: Any = None,
               return_debug: bool = False) -> U8 | tuple[U8, dict[str, Any]]:
    """已知背景色的软边抠图，用于纯色背景（上游定稿的 v13；report v2 P0-1、P0-2）。

    模型：每个像素是主体色 F 和背景色 K 的混合 `C = a*F + (1-a)*K`。H.264/VP9 解码出的帧是 4:2:0，
    编码器会把背景的色度抹进主体 3-4 像素，所以抠图在加权空间 `S = (Y, sqrt(w)Cb, sqrt(w)Cr)`
    （w = `w_chroma`）里算，去色的范围（`r_c`）比软化透明度的范围（`r_a`）宽：

    1. 背景：`|S(C)-S(K)| <= t_bg`，或明显偏向背景色且仍在 `t_fg` 以内的像素（画进背景的雾、光晕、
       模糊）。被围住的背景色空洞也是背景（report v2 P0-1）。
    2. 透明度区：离背景 `r_a` 像素以内的非背景像素，加上离 K 不到 `t_fg` 的。透明度是投影到
       `radius` 像素内、比它离背景更远、和它共线的候选上（软最小）；没有候选时，主体自己的极端色
       取 1，否则取 0。
    3. 往里走透明度不降（`monotone`）。
    4. 颜色：用候选的色度，亮度取反混色 `Y_K + (Y_C - Y_K)/a`。
    5. 去色带（`r_c` 像素）：偏向度压到附近主体深处的偏向度 + `excess_slack`，亮度不变，所以紫色
       主体仍是紫色。`interior_despill` 改成压所有可见像素；每段视频用 `auto_interior_despill` 决定。
    6. 噪点：透明度 > 0 的像素只有在透明度 >= 0.5 的像素 `speck_steps` 步（8 邻域）以内才保留。

    `key`：None 或名字时用 `estimate_key` 从边框估计；`#rrggbb` 或 RGB 三元组原样用。品红背景且
    不开 `local_background` 时，输出和上游冻结的原型逐位相同。`local_background`（True = 12 像素，
    或给半径）改为对 B(x)（该半径内背景像素的均值）抠（report v2 P2-1）：背景有渐变或暗角时边缘的
    反混色准 2-4 倍；窄缝里填满亮光晕的帮不上，因为 B(x) 取自周围的纯背景。`protect`（布尔掩码，
    见 `protect_mask`）标出的设计色像素永远不算背景、透明度区或去色区，保持不透明并可作候选。
    视频权重下离品红 `t_fg` 以内的浅紫（如 (180, 60, 200)）不保护就会被抠掉。RGBA 输入的透明度
    作为上限保留。返回 uint8 RGBA；`return_debug` 时再带一个调试字典。
    """
    colour, native = _split(rgb)
    p = params
    C = colour.astype(np.float32)
    h, w = C.shape[:2]
    if key is None or (isinstance(key, str) and key.strip().lower() in DECLARED_KEYS):
        K, _ = estimate_key(colour, "magenta" if key is None else key)
    else:
        K = _key_rgb(key)
    model = _key_model(K)
    guard = _mask(protect, (h, w), "protect")
    M, Minv = _matting_space(p.w_chroma)
    S = C @ M.T
    SK = K @ M.T
    D = S - SK
    dW = np.sqrt((D * D).sum(-1))
    m_C = _dominance(C, model)
    m_K = float(_dominance(K, model))
    bg = (dW <= p.t_bg) | ((m_C >= p.keylike * m_K) & (dW < p.t_fg))
    radius_lb = LOCAL_BACKGROUND_RADIUS if local_background is True else operator.index(local_background)
    if radius_lb < 0:
        raise ValueError("local_background must be False, True or a radius >= 1.")
    SKmap = None
    if radius_lb:
        if guard is not None:
            bg &= ~guard
        local = _local_key(C, bg, K, radius_lb)
        SKmap = local @ M.T
        D = S - SKmap
        dW = np.sqrt((D * D).sum(-1))
        bg = (dW <= p.t_bg) | ((m_C >= p.keylike * _dominance(local, model)) & (dW < p.t_fg))
    if guard is not None:
        bg &= ~guard
    dist = raster.distance_to(bg, max(p.r_c, p.r_a + p.radius))
    zone_a = (~bg) & ((dist <= p.r_a) | (dW < p.t_fg))
    if guard is not None:
        zone_a &= ~guard
    subject_like = dW >= p.t_fg if guard is None else (dW >= p.t_fg) | guard

    alpha = (~bg).astype(np.float32)
    out = C.copy()

    # ---- alpha zone: most-extreme line-consistent candidate farther from the background ----
    ys, xs = np.nonzero(zone_a)
    n = len(ys)
    SKu = SK if SKmap is None else SKmap[ys, xs]
    Du = D[ys, xs]
    du = dW[ys, xs]
    dp = dist[ys, xs]
    wsum = np.zeros(n, np.float32)
    asum = np.zeros(n, np.float32)
    csum = np.zeros((n, 3), np.float32)
    allow = p.tau + p.kappa * du
    for dy, dx in _disk(p.radius):
        yy = np.clip(ys + dy, 0, h - 1)
        xx = np.clip(xs + dx, 0, w - 1)
        ok = (dist[yy, xx] > dp) & subject_like[yy, xx]
        if not ok.any():
            continue
        V = D[yy, xx] if SKmap is None else S[yy, xx] - SKu
        a = (Du * V).sum(-1) / np.maximum((V * V).sum(-1), 1e-3)
        R = Du - a[:, None] * V
        res = np.sqrt((R * R).sum(-1))
        ok &= (a > 0.0) & (a <= 1.0) & (res <= allow)
        wgt = np.where(ok, np.exp(-np.clip(a, 0.0, 1.0) / p.temp), 0.0).astype(np.float32)
        wsum += wgt
        asum += wgt * a
        csum += wgt[:, None] * C[yy, xx]
    have = wsum > 0
    a_nc = np.where(du >= p.t_fg, 1.0, 0.0)  # no candidate: the subject's own extreme, or smear/haze
    a = np.where(have, asum / np.maximum(wsum, 1e-30), a_nc).astype(np.float32)
    if p.snap == "ramp":
        a = np.clip((a - p.a_lo) / (p.a_hi - p.a_lo), 0.0, 1.0).astype(np.float32)
    else:
        a = np.where(a < p.a_lo, 0.0, np.where(a > p.a_hi, 1.0, a)).astype(np.float32)
    Fh = np.where(have[:, None], csum / np.maximum(wsum, 1e-30)[:, None], C[ys, xs])
    alpha[ys, xs] = a

    if p.monotone:
        for k in range(2, p.r_a + 1):
            prev = np.where(dist == k - 1, alpha, 0.0).astype(np.float32)
            lvl = zone_a & (dist == k)
            alpha[lvl] = np.maximum(alpha[lvl], _box_max(prev, 1)[lvl])
        a = alpha[ys, xs]

    if p.refine == "guided" and n:
        y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
        x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
        guide = (S[y0:y1, x0:x1, 0] / 255.0).astype(np.float32)
        filtered = _guided_filter(guide, alpha[y0:y1, x0:x1].astype(np.float32), p.gf_r, p.gf_eps)
        za = zone_a[y0:y1, x0:x1]
        sub = alpha[y0:y1, x0:x1]
        sub[za] = np.clip(filtered[za], 0.0, 1.0)
        alpha[y0:y1, x0:x1] = np.where(sub < p.a_lo, 0.0, np.where(sub > p.a_hi, 1.0, sub))
        a = alpha[ys, xs]

    # colour: candidate chroma, luma from the exact un-mix as alpha rises
    SF = Fh @ M.T
    Yu = (SK[0] if SKmap is None else SKu[:, 0]) + Du[:, 0] / np.maximum(a, 1e-3)
    s = np.clip((a - p.unmix_from) / max(1e-6, 1.0 - p.unmix_from), 0.0, 1.0)
    Yo = np.clip(SF[:, 0] + s * (Yu - SF[:, 0]), 0.0, 255.0)
    out[ys, xs] = np.clip(np.stack([Yo, SF[:, 1], SF[:, 2]], -1) @ Minv.T, 0.0, 255.0)

    # ---- colour-clean band: key excess <= local deep-interior excess + slack ----
    deep = (~bg) & (dist > p.r_c)
    num = _box_sum(np.where(deep, np.maximum(m_C, 0.0), 0.0).astype(np.float32), p.ref_r)
    den = _box_sum(deep.astype(np.float32), p.ref_r)
    lim = num / np.maximum(den, 1.0) + p.excess_slack
    zone_c = (alpha > 0) & (dist <= p.r_c)
    if p.interior_despill:
        zone_c = alpha > 0
        lim = np.full_like(lim, p.excess_slack)
    if guard is not None:
        zone_c &= ~guard
    out = _clamp_excess(out, lim, zone_c, model)

    # ---- hysteresis speck removal ----
    if p.speck_steps > 0:
        keep = alpha >= 0.5
        pos = alpha > 0
        for _ in range(p.speck_steps):
            keep = _grow(keep) & pos
        alpha[pos & ~keep] = 0.0

    rgba = _finish(alpha, out, native)
    if return_debug:
        return rgba, {"K": [round(float(v), 2) for v in K], "zone_a_px": int(n),
                      "no_candidate_px": int((~have).sum()), "bg_px": int(bg.sum()),
                      "local_background": int(radius_lb),
                      "protected_px": 0 if guard is None else int(guard.sum())}
    return rgba


# Region matting (D15; B01's _local_soft_matte_regions, promoted with an exactness guard).
_REGION_TILE = 16              # px: content is found on this tile grid
_REGION_MARGIN = 32            # px of context around each group of content tiles
_REGION_MAX_GROUPS = 64        # more groups (a noisy backdrop) cost more in per-call overhead than they save
_REGION_MAX_SHARE = 0.75       # crops covering this share of the sheet: one whole-sheet call is cheaper
_FLOAT32_EXACT_SUM = 2.0 ** 24  # float32 sums of whole numbers are exact up to this total


def _soft_matte_reach(params: KeyParams) -> int:
    """Farthest pixel (Chebyshev px) whose input can change a pixel's soft_matte output.

    The capped distance to background reaches ``cap``; candidates look
    ``radius`` px further; the inward monotone pass adds ``r_a - 1``; speck
    removal adds ``speck_steps``; the colour-clean reference adds ``ref_r``
    to the distance. 17 px for both KeyParams() and STILL_KEY_PARAMS.
    """
    cap = max(params.r_c, params.r_a + params.radius)
    return cap + max(params.ref_r, params.radius + params.r_a - 1 + params.speck_steps)


def _float32_sums_exact(colour: Array, content: Array, model: _KeyModel, params: KeyParams,
                        crops: Sequence[tuple[int, int, int, int]]) -> bool:
    """True when every float32 integral image of soft_matte's colour-clean band is exact.

    The band's limit comes from box sums of float32 integral images of the
    deep subject's positive key dominance (whole numbers) and of the deep
    pixel count. While their totals stay at or below 2**24 those sums are
    exact and independent of where the image starts; above it the whole sheet
    and a crop round differently (seen: 5 px on a 1536 px sheet of pink
    subjects). Deep pixels are ``content`` (``content`` holds every
    non-background pixel), so all content bounds the sheet and every crop;
    when that bound is too loose, the deep pixels are bounded by content
    more than ``r_c`` px from non-content (sure background) on the sheet, and
    each crop by its own content.
    """
    dominance = np.maximum(_dominance(colour[content].astype(np.int16), model), 0)  # whole numbers, content only
    if int(dominance.sum(dtype=np.int64)) <= _FLOAT32_EXACT_SUM and dominance.size <= _FLOAT32_EXACT_SUM:
        return True  # a crop never holds more content than the sheet
    positive = np.zeros(content.shape, np.int16)
    positive[content] = dominance
    deep_bound = content & ~raster.dilate_square(~content, params.r_c)
    if (int(positive[deep_bound].sum(dtype=np.int64)) > _FLOAT32_EXACT_SUM
            or np.count_nonzero(deep_bound) > _FLOAT32_EXACT_SUM):
        return False
    return all(int(positive[y0:y1, x0:x1].sum(dtype=np.int64)) <= _FLOAT32_EXACT_SUM
               and np.count_nonzero(content[y0:y1, x0:x1]) <= _FLOAT32_EXACT_SUM for x0, y0, x1, y1 in crops)


def soft_matte_regions(rgb: Any, params: KeyParams = DEFAULT_KEY_PARAMS, key: Any = None) -> U8:
    """和 `soft_matte(rgb, params, key)` 逐字节相同，但只抠序列图里有内容的部分（D15）。

    离背景色 `t_bg / ||M||_F`（RGB 距离）以内或透明度 0 的像素一定输出 (0, 0, 0, 0)，而软抠图每一步
    都是局部的（最远 17 像素，见 `_soft_matte_reach`）。所以按 16 像素的格子找内容，每组 8 连通的
    内容格子在外框加 32 像素边距里单独抠，只把本组的格子拷回去。以下情况改为整张一次抠完（更快或
    才精确）：超过 64 组（背景有噪点）、裁出的范围占整张 75% 以上、`refine="guided"`、影响范围超过
    边距、去色带的 float32 求和可能有舍入（见 `_float32_sums_exact`）。2048 像素 4x4 的序列图大约只
    抠一半面积。`key` 为 None 或名字时和 `soft_matte` 一样从整张图估计。不提供 `local_background`
    和 `protect`，要用就调 `soft_matte`。
    """
    pixels = _pixels(rgb)
    colour = pixels[..., :3]
    if key is None or (isinstance(key, str) and key.strip().lower() in DECLARED_KEYS):
        K, _ = estimate_key(colour, "magenta" if key is None else key)
    else:
        K = _key_rgb(key)
    p = params
    height, width = colour.shape[:2]
    if p.refine != "none" or _soft_matte_reach(p) > _REGION_MARGIN or not height or not width:
        return soft_matte(pixels, p, K)
    M, _ = _matting_space(p.w_chroma)
    safe = 0.999 * p.t_bg / float(np.sqrt(np.square(M.astype(np.float64)).sum()))  # |M v| <= ||M||_F |v|
    squares = np.square(np.arange(256, dtype=np.float32)[:, None] - K)  # (c - K)^2 per channel value
    distance2 = squares[colour[..., 0], 0] + squares[colour[..., 1], 1] + squares[colour[..., 2], 2]
    content_rgb = distance2 > np.float32(safe * safe)  # False: within safe of the key, so surely background
    content = content_rgb if pixels.shape[2] == 3 else content_rgb & (pixels[..., 3] > 0)
    tile = _REGION_TILE
    tiles_y, tiles_x = -(-height // tile), -(-width // tile)
    padded = np.zeros((tiles_y * tile, tiles_x * tile), bool)
    padded[:height, :width] = content
    tile_mask = padded.reshape(tiles_y, tile, tiles_x, tile).any(axis=(1, 3))
    if not tile_mask.any():
        return np.zeros((height, width, 4), np.uint8)
    labels, count = raster.label_components(tile_mask, 8)
    if count > _REGION_MAX_GROUPS:
        return soft_matte(pixels, p, K)
    groups: list[tuple[int, tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for label in range(1, count + 1):
        rows, cols = np.nonzero(labels == label)
        tiles = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
        box = (max(0, tiles[0] * tile - _REGION_MARGIN), max(0, tiles[1] * tile - _REGION_MARGIN),
               min(width, tiles[2] * tile + _REGION_MARGIN), min(height, tiles[3] * tile + _REGION_MARGIN))
        groups.append((label, tiles, box))
    if sum((x1 - x0) * (y1 - y0) for _label, _tiles, (x0, y0, x1, y1) in groups) >= _REGION_MAX_SHARE * height * width:
        return soft_matte(pixels, p, K)
    if not p.interior_despill and not _float32_sums_exact(colour, content_rgb, _key_model(K), p,
                                                          [box for _label, _tiles, box in groups]):
        return soft_matte(pixels, p, K)  # interior despill replaces the band's limit by a constant: always exact
    out = np.zeros((height, width, 4), np.uint8)
    for label, (tx0, ty0, tx1, ty1), (x0, y0, x1, y1) in groups:
        keyed = soft_matte(pixels[y0:y1, x0:x1], p, K)
        own = np.repeat(np.repeat(labels[ty0:ty1, tx0:tx1] == label, tile, axis=0), tile, axis=1)
        top, left = ty0 * tile, tx0 * tile
        own = own[:height - top, :width - left]
        region = out[top:top + own.shape[0], left:left + own.shape[1]]
        source = keyed[top - y0:top - y0 + own.shape[0], left - x0:left - x0 + own.shape[1]]
        np.copyto(region, source, where=own[..., None])
    return out


def dominance_matte(rgb: Any, key: Any = "magenta", lo: float = 20.0, hi: float = 140.0, *,
                    protect: Any = None) -> U8:
    """按偏向度直接算透明度的快速抠图，Dusk Crossing 量产片段用的（process-clips.py L15-29）。

    `dom` 是偏向度（品红 `min(R, B) - G`，绿 `G - max(R, B)`，蓝 `B - max(R, G)`）；
    `alpha = clip((hi - dom) / (hi - lo))`。纯背景色（背景通道 > 145、其余 < 30）直接为 0，透明度
    < 0.995 的像素都减掉偏向度 `max(0, dom)`。偏向度超过 `lo` 的主体色都会变得半透明，所以主体有
    背景色系材质时用 `soft_matte`。不是名字的 `key` 只取它的通道模式。`protect` 的像素保持不透明、
    不改。透明度用 NumPy 的 rint 取整，和原版一致。
    """
    if not hi > lo:
        raise ValueError("dominance_matte needs hi > lo.")
    colour, native = _split(rgb)
    model = _key_model(key)
    a = colour.astype(np.float32)
    dom = _dominance(a, model)
    alpha = np.clip((hi - dom) / (hi - lo), 0, 1)
    pure = np.ones(dom.shape, bool)
    for channel in model.high:
        pure &= a[..., channel] > 145
    for channel in model.low:
        pure &= a[..., channel] < 30
    alpha[pure] = 0
    guard = _mask(protect, dom.shape, "protect")
    if guard is not None:
        alpha[guard] = 1
    excess = np.maximum(0, dom)
    for channel in model.high:
        a[..., channel] = np.where(alpha < .995, a[..., channel] - excess, a[..., channel])
    rgba = np.dstack((np.clip(a, 0, 255), np.rint(alpha * 255))).astype(np.uint8)
    if native is not None:
        np.minimum(rgba[..., 3], native, out=rgba[..., 3])
    rgba[rgba[..., 3] == 0, :3] = 0
    return rgba


def _key_pockets(rgba: Array, key_rgb: Array, min_area: int, max_dist: float) -> tuple[Array, int]:
    """Visible key-coloured regions: 8-connected pixels within ``2 * max_dist`` of the key that hold
    at least ``min_area`` pixels within ``max_dist`` (so codec noise inside a hole goes with it)."""
    visible = rgba[..., 3] > 0
    distance = np.sqrt(((rgba[..., :3].astype(np.float32) - key_rgb) ** 2).sum(-1))
    loose = visible & (distance <= 2 * max_dist)
    labels, count = raster.label_components(loose, 8)
    if count == 0:
        return np.zeros(visible.shape, bool), 0
    seeds = np.bincount(labels[visible & (distance <= max_dist)], minlength=count + 1)
    pocket = seeds >= max(1, min_area)
    pocket[0] = False
    return pocket[labels], int(pocket.sum())


def remove_enclosed_pockets(rgba: Any, key: Any, min_area: int = 16,
                            max_dist: float = 24.0) -> tuple[U8, int]:
    """清掉抠图后仍可见的背景色区域，比如边框泛洪够不着的空洞。

    空洞是离 `key` 在 `2 * max_dist`（RGB）以内、8 连通的可见像素区域，且其中至少有 `min_area` 个
    像素离 `key` 在 `max_dist` 以内；它会变成 (0, 0, 0, 0)。传抠图用的那个背景色（`estimate_key`
    的结果）；传名字时用声明的颜色。Ryo 的 145 帧里有 16 帧带着这种空洞（report v2 P0-1）。
    返回 `(rgba, 去掉的空洞数)`。
    """
    pixels = _rgba(rgba)
    pockets, count = _key_pockets(pixels, _key_rgb(key), operator.index(min_area), float(max_dist))
    pixels[pockets] = 0
    return pixels, count


# --------------------------------------------------------------------------- despill and colour repair

def despill(rgba: Any, mode: str = "edge", radius: int = 1, margin: int = 12, protect: Any = None, *,
            key: Any = "magenta") -> tuple[U8, dict[str, Any]]:
    """去掉可见像素上的背景色溢色；透明度不变（S24、MAP-03）。

    像素的偏向度超过 `margin` 时，从背景色的通道（品红是 R 和 B）里减去偏向度，变成中性色。`edge`
    只处理离透明度 0 不超过 `radius` 像素（切比雪夫距离；画布外不算透明）的像素，margin 12、radius
    0-3 时和上游旧版 sprite 的 `despill_chroma_edges` 逐位相同。`all` 处理所有可见像素；`auto` 在
    主体没有背景色系材质（深处占比 <= 0.5%）时选 `all`，否则 `edge`；`off` 只复制。`protect` 的
    像素不改。边缘上真正的紫色设计，不给 `protect` 就分不出是不是溢色。

    返回 `(rgba, report)`；report 有 `mode`、`applied`、`radius`、`margin`、`changed_px`，auto 时
    还有 `key_material_share`。
    """
    if mode not in DESPILL_MODES:
        raise ValueError(f"Unknown despill mode {mode!r}; use one of {', '.join(DESPILL_MODES)}.")
    if isinstance(radius, bool) or operator.index(radius) < 0:
        raise ValueError("Despill radius must be an integer >= 0.")
    pixels = _rgba(rgba)
    model = _key_model(key)
    alpha = pixels[..., 3]
    report: dict[str, Any] = {"mode": mode, "applied": mode, "radius": int(radius), "margin": margin,
                              "changed_px": 0}
    guard = _mask(protect, alpha.shape, "protect")
    if mode == "auto":
        subject = alpha == 255 if guard is None else (alpha == 255) & ~guard
        share = _material_share(pixels[..., :3].astype(np.float32), subject, model, 8.0)
        report["key_material_share"] = share
        report["applied"] = "all" if share <= KEY_MATERIAL_SHARE_MAX else "edge"
    applied = report["applied"]
    if applied == "off":
        return pixels, report
    if applied == "edge":
        transparent = alpha == 0
        if radius == 0 or not transparent.any():
            return pixels, report
        region = raster.dilate_square(transparent, int(radius)) & (alpha > 0)
    else:
        region = alpha > 0
    channels = pixels[..., :3].astype(np.int16)
    excess = _dominance(channels, model)
    affected = region & (excess > margin)
    if guard is not None:
        affected &= ~guard
    for channel in model.high:
        pixels[..., channel][affected] = (channels[..., channel][affected] - excess[affected]).astype(np.uint8)
    report["changed_px"] = int(affected.sum())
    return pixels, report


def unmix(rgb: Any, alpha: Any, key: Any) -> U8:
    """反混色，求出和背景色混合前的主体色 `F = (C - (1 - a) K) / a`（report v2 5.2）。

    `alpha` 是 uint8 的平面或 0..1 的浮点；透明度低于 1/255 的像素给 0。返回 uint8 RGB（一半往上进，
    截到 0..255）。
    """
    colour, _ = _split(rgb)
    a = _alpha01(alpha)
    if a.shape != colour.shape[:2]:
        raise ValueError(f"Alpha shape {a.shape} does not match the image {colour.shape[:2]}.")
    key_rgb = _key_rgb(key)
    a3 = a[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        subject = (colour.astype(np.float32) - (1.0 - a3) * key_rgb) / a3
    subject = np.where(a3 >= 1.0 / 255.0, subject, 0.0)
    return np.clip(np.floor(subject + 0.5), 0, 255).astype(np.uint8)


def _parse_colours(colors: Any) -> Array:
    if isinstance(colors, str) or (len(colors) == 3 and all(
            isinstance(v, (int, float, np.integer, np.floating)) for v in colors)):
        colors = [colors]
    return np.stack([_key_rgb(colour) for colour in colors]).astype(np.float32)


def protect_mask(rgb: Any, colors: Any, tol: float = 0.03) -> Mask:
    """离任一列出的设计色（`#rrggbb` 或 RGB）OKLab 距离不超过 `tol` 的像素。

    把它作为 `protect=` 传给 `soft_matte`、`dominance_matte` 或 `despill`，接近背景色的设计色（如品红
    背景下的 #972fbf）就不会被抠掉或去色（game-opus55 masa_dragon_rekey.py L196-221）。
    """
    colour, _ = _split(rgb)
    palette = _to_oklab(_parse_colours(colors))
    lab = _to_oklab(colour)
    mask = np.zeros(colour.shape[:2], bool)
    for entry in palette:
        mask |= ((lab - entry) ** 2).sum(-1) <= tol * tol
    return mask


def _sphere(count: int) -> Array:
    """``count`` unit vectors spread evenly over the sphere (Fibonacci lattice), float32."""
    index = np.arange(count) + 0.5
    z = 1.0 - 2.0 * index / count
    radius = np.sqrt(1.0 - z * z)
    angle = np.pi * (3.0 - np.sqrt(5.0)) * index
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), z], axis=-1).astype(np.float32)


def protect_design_colours(rgb: Any, key: Any, *, params: KeyParams = DEFAULT_KEY_PARAMS,
                           margin: float = 8.0) -> tuple[U8, dict[str, Any]]:
    """把软抠图会吃掉的设计色挪到它够不着的地方，改动尽量看不出来。

    某颜色到背景色的加权抠图距离（`params` 的 `soft_matte` 空间）小于 `t_fg + margin` 时有风险：
    `soft_matte` 会把它当成半透明或背景，视频权重下品红背景的 #972fbf、(180, 60, 200) 就是这样。
    每个有风险的颜色挪到恰好在那个距离上、OKLab 距离最近的 8 位颜色；每个颜色搜 257 个方向
    （masa_dragon_rekey 的 protect 推广而来）。在定稿图的主体像素和背景色合成之前用：有透明度时只改
    可见像素，没有时所有像素都算主体。透明度不变。

    返回 `(pixels, report)`；report 有 `changed_px`，每个颜色一行 `from`、`to`、`px` 和 OKLab 的 `delta_e`。
    """
    pixels = _pixels(rgb).copy()
    colour = pixels[..., :3]
    visible = pixels[..., 3] > 0 if pixels.shape[2] == 4 else np.ones(colour.shape[:2], bool)
    key_rgb = _key_rgb(key)
    M, Minv = _matting_space(params.w_chroma)
    target = float(params.t_fg + margin)
    report: dict[str, Any] = {"key": _hex(key_rgb), "target_distance": target, "changed_px": 0,
                              "colors": [], "unprotectable": []}
    if not visible.any():
        return pixels, report
    unique, inverse = np.unique(colour[visible], axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    SK = key_rgb @ M.T
    D = unique.astype(np.float32) @ M.T - SK
    risky = np.flatnonzero(np.sqrt((D * D).sum(-1)) < target)
    if risky.size == 0:
        return pixels, report
    directions = _sphere(256)
    lab = _to_oklab(unique[risky].astype(np.float32))
    lifted = unique.astype(np.float32).copy()
    blocked = []
    for row, index in enumerate(risky):
        d = D[index]
        units = np.vstack([directions, d / max(float(np.sqrt(d @ d)), 1e-6)])
        along = units @ d
        reach = target + 0.75  # rounding to 8 bits moves at most ~0.75 in the matting space
        step = -along + np.sqrt(np.maximum(along * along - d @ d + reach * reach, 0.0))
        trial = np.floor((SK + d + step[:, None] * units) @ Minv.T + 0.5)
        inside = (trial >= 0).all(-1) & (trial <= 255).all(-1)
        offset = trial @ M.T - SK
        inside &= np.sqrt((offset * offset).sum(-1)) >= target
        if not inside.any():
            blocked.append(index)
            continue
        cost = ((_to_oklab(np.clip(trial, 0, 255)) - lab[row]) ** 2).sum(-1)
        lifted[index] = trial[np.flatnonzero(inside)[np.argmin(cost[inside])]]
    changed = np.zeros(len(unique), bool)
    changed[risky] = True
    changed[blocked] = False
    flat = colour[visible]
    moved = changed[inverse]
    flat[moved] = lifted.astype(np.uint8)[inverse][moved]
    colour[visible] = flat
    counts = np.bincount(inverse, minlength=len(unique))
    delta = np.sqrt(((_to_oklab(lifted) - _to_oklab(unique.astype(np.float32))) ** 2).sum(-1))
    for index in np.flatnonzero(changed):
        report["colors"].append({"from": _hex(unique[index]), "to": _hex(lifted[index]),
                                 "px": int(counts[index]), "delta_e": round(float(delta[index]), 4)})
    report["unprotectable"] = [_hex(unique[index]) for index in blocked]
    report["changed_px"] = int(counts[changed].sum())
    return pixels, report


def complement_cleanup(rgba: Any, hue_band: tuple[int, int] = (32, 120), *, min_saturation: int = 54,
                       min_alpha: int = 8, strength: float = 0.94,
                       tint: tuple[float, float, float] = (1.035, 0.998, 0.93)) -> tuple[U8, int]:
    """可选：把编码器带出的补色（品红背景旁的绿色）中和掉；透明度不变。

    可见（透明度 > `min_alpha`）、Pillow HSV 饱和度高于 `min_saturation`、色相在 `hue_band` 内
    （0-255 刻度，含两端；lo > hi 时绕回）的像素，向同 BT.601 亮度的暖灰（每通道乘 `tint`）混合
    `strength` 的比例。默认色相带是黄绿到青，品红的补色（hd2d warehouse CHARACTER-QA.md:31，
    warehouse-chroma-v3）。只在主体本身没有这个色相带的颜色时用。返回 `(rgba, 改了的像素数)`。
    """
    pixels = _rgba(rgba)
    lo, hi = (int(v) for v in hue_band)
    hsv = np.asarray(Image.fromarray(np.ascontiguousarray(pixels[..., :3]), "RGB").convert("HSV"))
    hue, saturation = hsv[..., 0], hsv[..., 1]
    in_band = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
    spill = (pixels[..., 3] > min_alpha) & (saturation > min_saturation) & in_band
    if spill.any():
        colour = pixels[..., :3].astype(np.float32)
        luma = colour[..., 0] * _LUMA[0] + colour[..., 1] * _LUMA[1] + colour[..., 2] * _LUMA[2]
        warm = np.stack([luma * tint[0], luma * tint[1], luma * tint[2]], axis=-1)
        colour[spill] = colour[spill] * (1.0 - strength) + warm[spill] * strength
        pixels[..., :3] = np.clip(colour, 0, 255).astype(np.uint8)
    return pixels, int(spill.sum())


# --------------------------------------------------------------------------- temporal stability

def _hysteresis_pass(alphas: list[Array], lo: float, hi: float, max_step: float, levels: int,
                     previous: Array, state: Array) -> tuple[list[Array], Array]:
    """One causal pass; with ``levels`` (255 for 8-bit output) results stay on that grid."""
    out = []
    for alpha in alphas:
        decided = np.where(alpha >= hi, True, np.where(alpha <= lo, False, state))
        held = np.clip(alpha, previous - max_step, previous + max_step)
        result = np.where(decided == state, held, alpha)
        result = np.where(alpha == 0, 0.0, result).astype(np.float32)  # never invent coverage without colour
        if levels:
            result = (np.floor(result * levels + 0.5) / levels).astype(np.float32)
        out.append(result)
        previous, state = result, decided
    return out, state


def temporal_alpha_hysteresis(alphas: Sequence[Any], band: tuple[float, float] = (0.4, 0.6),
                              loop: bool = False, *, max_step: float = 0.25) -> list[Array]:
    """用覆盖状态的迟滞压住视频里抠图的闪烁（report v2 P2-1）。

    每个像素有一个覆盖状态（不透明或透明）；只有透明度越过模糊带 `band` 到另一侧时状态才变（施密特
    触发器，同 game-opus55 quantize_seq）。状态不变时透明度每帧最多变 `max_step`；决定性的变化立即
    通过，透明度 0 总是通过（没有颜色可显示）。Ryo 片段（第 57-87 帧，软抠图加自动去溢色）上每对帧
    的翻转从 9.6 降到 3.5，溢色和漏背景仍为 0；带内变化最多滞后一帧。静止的片段原样返回。`loop` 时
    跑两遍，让第 0 帧接着最后一帧。

    `alphas` 是 uint8 平面、0..1 浮点平面或 RGBA 帧；结果形式相同（uint8 一半往上进；RGBA 帧保留 RGB）。
    """
    lo, hi = float(band[0]), float(band[1])
    if not 0.0 <= lo < hi <= 1.0 or not max_step > 0:
        raise ValueError("band needs 0 <= lo < hi <= 1 and max_step > 0.")
    if len(alphas) == 0:
        return []
    planes = [_alpha01(frame) for frame in alphas]
    if any(plane.shape != planes[0].shape for plane in planes):
        raise ValueError("All frames must have the same size.")
    first_source = np.asarray(alphas[0])
    eight_bit = isinstance(alphas[0], Image.Image) or first_source.dtype == np.uint8
    levels = 255 if eight_bit else 0
    if levels:  # a held step must stay within max_step after rounding to the 8-bit grid
        max_step = math.floor(max_step * levels + 1e-6) / levels
    first = planes[0]
    state = first >= 0.5
    if loop and len(planes) > 1:
        warm, state = _hysteresis_pass(planes, lo, hi, max_step, levels, first, state)
        filtered, _ = _hysteresis_pass(planes, lo, hi, max_step, levels, warm[-1], state)
    else:
        filtered, _ = _hysteresis_pass(planes[1:], lo, hi, max_step, levels, first, state)
        filtered.insert(0, first.copy())
    results: list[Array] = []
    for source, plane in zip(alphas, filtered, strict=True):
        array = np.asarray(source)
        if isinstance(source, Image.Image) or (array.ndim == 3 and array.shape[2] in (2, 4)):
            frame = _rgba(source)
            frame[..., 3] = np.floor(plane * 255.0 + 0.5).astype(np.uint8)
            frame[frame[..., 3] == 0, :3] = 0
            results.append(frame)
        elif array.dtype == np.uint8:
            results.append(np.floor(plane * 255.0 + 0.5).astype(np.uint8))
        elif array.dtype == bool:
            results.append(plane >= 0.5)
        else:
            results.append(plane)
    return results


def flip_count(frames: Sequence[Any], *, delta: float = 0.25, raw: Sequence[Any] | None = None,
               raw_tolerance: int = 20) -> float:
    """每对相邻帧之间透明度变化超过 `delta` 的像素数（抠图翻转），取平均。

    `frames` 是 RGBA 帧或透明度平面（uint8 或 0..1 浮点）。给了 `raw`（同样张数的原始帧）时，只算
    原始颜色变化不超过 `raw_tolerance`（最大通道差）的像素，排除真实的运动：这就是 report v2 的翻转
    指标（那边还限定在由原始帧算出的边缘带里；Ryo 第 57-87 帧上 cfed170 视频 20.4、冻结的 v13 9.6、
    sprite-gen 最好 1.1）。
    """
    planes = [_alpha01(frame) for frame in frames]
    if len(planes) < 2:
        raise ValueError("flip_count needs at least two frames.")
    if any(plane.shape != planes[0].shape for plane in planes):
        raise ValueError("All frames must have the same size.")
    sources = None
    if raw is not None:
        sources = [_split(frame)[0].astype(np.int16) for frame in raw]
        if len(sources) != len(planes) or any(source.shape[:2] != planes[0].shape for source in sources):
            raise ValueError("raw needs one source frame of the same size per keyed frame.")
    counts = []
    for index in range(1, len(planes)):
        changed = np.abs(planes[index] - planes[index - 1]) > delta
        if sources is not None:
            changed &= np.abs(sources[index] - sources[index - 1]).max(-1) <= raw_tolerance
        counts.append(int(changed.sum()))
    return float(np.mean(counts))


# --------------------------------------------------------------------------- QA and convenience

def design_palette(master: Any, alpha: int = DESIGN_ALPHA) -> F32:
    """原画里实际用到的颜色（透明度 >= ``alpha`` 的像素，去重），给 `matte_qa` 的 ``design`` 用。"""
    pixels = _rgba(master)
    colours = pixels[pixels[..., 3] >= alpha][:, :3]
    return np.unique(colours, axis=0).astype(np.float32) if len(colours) else np.zeros((0, 3), np.float32)


def _near_design(colours: Array, palette: F32, tolerance: float, model: _KeyModel) -> Mask:
    """Which ``colours`` lie within ``tolerance`` (RGB) of a palette colour. Key dominance changes by at most
    2x the RGB distance, so only palette colours that dominant can be near a key-hued pixel."""
    near = np.zeros(len(colours), bool)
    if not len(colours) or not len(palette):
        return near
    floor = float(_dominance(colours, model).min()) - 2.0 * tolerance
    candidates = palette[_dominance(palette, model) >= floor]
    limit = tolerance * tolerance
    for start in range(0, len(colours), 256):
        chunk = colours[start:start + 256, None, :]
        for begin in range(0, len(candidates), 4096):
            part = candidates[None, begin:begin + 4096, :]
            near[start:start + 256] |= (((chunk - part) ** 2).sum(-1) <= limit).any(-1)
    return near


def matte_qa(rgba: Any, key: Any, *, key_tolerance: float = KEY_TOLERANCE, spill_threshold: float = 20.0,
             min_pocket_area: int = 16, design: Any = None,
             design_tolerance: float = DESIGN_TOLERANCE) -> dict[str, Any]:
    """量抠好的 RGBA 图上的背景色残留（report v2 P0-3），给质检门槛和 matte_report.v1 用。

    `opaque_key_px`：透明度 >= 128 且离背景色在 `key_tolerance`（RGB）以内的像素数。
    `outer_ring_spill_fraction`：最外一圈可见像素（4 邻域有透明或在画布外的）里，直通颜色偏向度超过
    `spill_threshold` 的占比（cfed170 视频约 0.70；目标 <= 0.01）。`semitransparent_fraction`：可见
    像素里 0 < alpha < 255 的占比。`enclosed_key_pockets`：至少 `min_pocket_area` 像素的可见背景色
    区域（`remove_enclosed_pockets` 的规则，`max_dist` = key_tolerance / 2）。另有 `key_hued_px`
    （透明度 >= 128 且偏向度 >= 100：光晕或设计色，仅供参考）、`visible_px`、`outer_ring_px` 和各阈值。
    传抠图用的那个背景色。

    ``design``（`design_palette` 给的原画颜色）不为空时，外圈里离某个原画颜色不超过 ``design_tolerance``
    （RGB 距离）的像素是角色本来的颜色，不算溢色（粉色、红色角色的衣边本来就偏品红）；这样排除的个数在
    `outer_ring_design_px`。
    """
    pixels = _rgba(rgba)
    key_rgb = _key_rgb(key)
    model = _key_model(key_rgb)
    alpha = pixels[..., 3]
    colour = pixels[..., :3].astype(np.float32)
    visible = alpha > 0
    opaque = alpha >= 128
    distance = np.sqrt(((colour - key_rgb) ** 2).sum(-1))
    dominance = _dominance(colour, model)
    key_hue = dominance > spill_threshold
    if len(model.high) == 2:
        # Spill of a two-channel key keeps its channels balanced (magenta: R close to B). A deep
        # crimson such as (186, 12, 33) also beats G by more than the threshold, but it is a
        # design colour, not key spill.
        first, second = colour[..., model.high[0]], colour[..., model.high[1]]
        balance = np.minimum(first, second) / np.maximum(np.maximum(first, second), 1.0)
        key_hue &= balance >= SPILL_HUE_BALANCE
    padded = np.pad(visible, 1)
    inner = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    ring = visible & ~inner
    design_px = 0
    if design is not None:
        suspects = key_hue & ring
        own = _near_design(colour[suspects], np.asarray(design, np.float32).reshape(-1, 3), design_tolerance, model)
        design_px = int(own.sum())
        ys, xs = np.nonzero(suspects)
        key_hue[ys[own], xs[own]] = False
    _, pockets = _key_pockets(pixels, key_rgb, min_pocket_area, key_tolerance / 2.0)
    visible_px = int(visible.sum())
    return {
        "key": [round(float(v), 2) for v in key_rgb],
        "opaque_key_px": int((opaque & (distance <= key_tolerance)).sum()),
        "outer_ring_spill_fraction": float(key_hue[ring].mean()) if ring.any() else 0.0,
        "semitransparent_fraction": float(((alpha > 0) & (alpha < 255)).sum() / visible_px) if visible_px else 0.0,
        "enclosed_key_pockets": pockets,
        "key_hued_px": int((opaque & key_hue & (dominance >= 100)).sum()),
        "visible_px": visible_px,
        "outer_ring_px": int(ring.sum()),
        "outer_ring_design_px": design_px,
        "thresholds": {"key_tolerance": key_tolerance, "spill_threshold": spill_threshold,
                       "min_pocket_area": min_pocket_area, "opaque_alpha": 128,
                       "spill_hue_balance": SPILL_HUE_BALANCE,
                       "design_tolerance": design_tolerance if design is not None else None},
        "method": ("forge_matte.matte_qa v1: straight-colour key distance and dominance on the keyed image; "
                   "two-channel keys count spill only where the key channels are balanced"),
    }


def key_still(rgba: Any, quality: str = "auto", key: Any = "auto", resampler_hint: str = "lanczos", *,
              threshold: float = 100, edge_threshold: float = 150) -> tuple[Image.Image, dict[str, Any]]:
    """一步抠好一张生成的静态图（序列图、道具包、定稿图）（report v2 P2-2、S24）。

    `quality`：`hard` 是 `legacy_hard_key`（二值透明度，上游旧版 sprite 的抠法；只限品红系背景），
    用它的 #FF00FF 距离 `threshold` 和 `edge_threshold`（仅限关键字，默认 100 和 150，记在
    `info["thresholds"]`）；`soft` 是用 `STILL_KEY_PARAMS`（w_chroma 1.0、r_c 3：静态图色度是全分辨率）
    的 `soft_matte`，图里没有背景色系材质时开内部去溢色，由 `soft_matte_regions` 计算（D15：字节相同，
    只抠有内容的部分）；`dominance` 是 `dominance_matte`；`auto` 在 `resampler_hint` 为 `nearest`
    时取 hard（像素画保持二值透明度），否则取 soft。`key`：`auto` 估计品红背景，名字估计那种背景色，
    `#rrggbb` 或 RGB 原样用。有真透明而没有背景色的图原样返回（quality 为 `native_alpha`）。RGBA
    输入的透明度作为上限保留。

    返回 `(image, info)`：`info` 有 `quality`、`requested_quality`、`key`、`key_estimate`、软抠图的
    `params`、`interior_despill`、`key_material_share`、`thresholds`（仅 hard）和 `qa`（结果的 `matte_qa`）。
    """
    if quality not in KEY_QUALITIES:
        raise ValueError(f"Unknown key quality {quality!r}; use one of {', '.join(KEY_QUALITIES)}.")
    if resampler_hint not in raster.RESAMPLERS:
        raise ValueError(f"Unknown resampler {resampler_hint!r}; use one of {', '.join(raster.RESAMPLERS)}.")
    pixels = _rgba(rgba)
    resolved = quality if quality != "auto" else ("hard" if resampler_hint == "nearest" else "soft")
    named = isinstance(key, str) and key.strip().lower() in (*DECLARED_KEYS, "auto")
    estimate = None
    if named:
        declared = "magenta" if key.strip().lower() == "auto" else key.strip().lower()
        key_rgb, estimate = estimate_key(pixels, declared)
    else:
        key_rgb = _key_rgb(key)
    info: dict[str, Any] = {"quality": resolved, "requested_quality": quality, "resampler_hint": resampler_hint,
                            "key": [round(float(v), 2) for v in key_rgb], "key_estimate": estimate}
    if estimate is not None and estimate["use_native_alpha"]:
        info["quality"] = "native_alpha"
        info["qa"] = matte_qa(pixels, key_rgb)
        return Image.fromarray(pixels), info
    if resolved == "hard":
        if _key_model(key_rgb).high != (0, 2):
            raise ValueError("hard keying is the legacy magenta keyer; use soft or dominance for other keys.")
        # #FF00FF distances whatever the key; QA below uses the backdrop key
        keyed = np.asarray(legacy_hard_key(pixels, threshold, edge_threshold))
        info["thresholds"] = {"threshold": threshold, "edge_threshold": edge_threshold}
    elif resolved == "dominance":
        keyed = dominance_matte(pixels, key_rgb)
    else:
        share = key_material_share(pixels, key_rgb)
        params = KeyParams(**{**STILL_KEY_PARAMS.to_dict(), "interior_despill": share <= KEY_MATERIAL_SHARE_MAX})
        keyed = soft_matte_regions(pixels, params, key_rgb)
        info.update({"params": params.to_dict(), "interior_despill": params.interior_despill,
                     "key_material_share": share})
    info["qa"] = matte_qa(keyed, key_rgb)
    return Image.fromarray(keyed), info
