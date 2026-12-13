"""准备图生视频的输入：把原画摆到视频画布上，写好提示词，记下这一次摆放用的变换。

- `prepare_input`：把定稿的原画（或多视图拼图里的一格）放到视频模型的画布上（默认 1280x720），
  对位点（脚底）落在固定像素，只用一个记录下来的缩放（像素画用整数倍最近邻），底色是原画里没有的纯色
  （原画不透明、底是纯品红 / 绿 / 蓝时先抠一次，记进 masterKeying）。写出 input.png、prompt.txt
  （带数字工作区域的动作时间轴）、原画的副本、review-guide.png 和 registration_job.json
  （video2dsprite.registration_job.v1）到一个新目录。
- `lint`：检查一段动作提示词里会削弱或毁掉视频的写法。

之后对位（register.py）对视频的每一帧套这个变换的逆，所以对位不依赖逐帧量外框。这里不调用任何模型。

上游：agent-sprite-forge 0.7.0 的 video2dsprite/scripts/prepare_i2v_input.py（动作模板在 actions.py）。
"""
from __future__ import annotations

import math
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from galley.anim import matte
from galley.anim.actions import (
    CALM_SPAN_S,
    FACING_WORDS,
    PIXEL_ACTIONS,
    TEMPLATE_DURATION_S,
    ActionTemplate,
    default_padding,
    segment_template,
    template_for,
    with_keyframe,
)
from galley.core import files
from galley.core.files import StrPath, round_half_up
from galley.image import raster

U8 = npt.NDArray[np.uint8]

TOOL_NAME = "prepare_i2v_input"
TOOL_VERSION = raster.UPSTREAM_VERSION  # QA envelopes and jobs record the package version (D29)
JOB_SCHEMA = "video2dsprite.registration_job.v1"
JOB_FILE = "registration_job.json"
INPUT_FILE = "input.png"
PROMPT_FILE = "prompt.txt"
KEYFRAME_FILE = "keyframe.png"
SEGMENT_DURATION_S = 4.0           # 分段拍时每段的秒数：动作占满整段，不用 6 秒

DEFAULT_CANVAS = (1280, 720)
ROOT_Y_FRACTION = 620 / 720        # Dusk Crossing production root (640, 620) on 1280x720
LOW_ROOT_Y_FRACTION = 670 / 720    # actions that keep headroom stand lower, so the subject shrinks less
MAX_HEADROOM = 1.5
SUBJECT_HEIGHT_FRACTION = 530 / 720  # Dusk Crossing subject height on the provider canvas
DEFAULT_MARGIN = 20                # px of the provider canvas kept free on every side
BLUR_ALLOWANCE = 2                 # px the resampled edge may spread past the subject box
MIN_DURATION_S, MAX_DURATION_S = 2.0, 30.0
KEY_NAMES = ("auto", *matte.DECLARED_KEYS)


# --------------------------------------------------------------------------- input checks

def _finite(values: Sequence[float], count: int, name: str) -> tuple[float, ...]:
    if len(values) != count or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        raise ValueError(f"{name} needs {count} numbers; got {list(values)!r}")
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError(f"{name} needs finite numbers; got {list(values)!r}")
    return tuple(values)


def _integers(values: Sequence[int], count: int, name: str) -> tuple[int, ...]:
    if len(values) != count or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        raise ValueError(f"{name} needs {count} integers; got {list(values)!r}")
    return tuple(values)


def check_point(point: Sequence[float], name: str = "a point X,Y") -> tuple[float, float]:
    x, y = _finite(point, 2, name)
    return x, y


def check_box(box: Sequence[int], name: str = "a box X0,Y0,X1,Y1") -> tuple[int, int, int, int]:
    """半开的整数框 (x0, y0, x1, y1)，要求 0 <= x0 < x1、0 <= y0 < y1。"""
    x0, y0, x1, y1 = _integers(box, 4, name)
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        raise ValueError(f"{name} needs 0 <= X0 < X1 and 0 <= Y0 < Y1; got {list(box)!r}")
    return x0, y0, x1, y1


def check_padding(padding: Sequence[int], name: str = "padding L,T,R,B") -> tuple[int, int, int, int]:
    left, top, right, bottom = _integers(padding, 4, name)
    if min(left, top, right, bottom) < 0:
        raise ValueError(f"{name} cannot be negative; got {list(padding)!r}")
    return left, top, right, bottom


def _check_canvas(canvas: Sequence[int]) -> tuple[int, int]:
    width, height = _integers(canvas, 2, "a canvas W,H")
    if min(width, height) < 16:
        raise ValueError(f"a canvas needs at least 16x16 px; got {list(canvas)!r}")
    return width, height


def normalise_key(text: str) -> str:
    """底色写法统一成 auto、magenta、green、blue 或 #rrggbb；别的写法抛 ValueError。"""
    value = str(text).strip().lower()
    if value in matte.DECLARED_KEYS or value == "auto":
        return value
    digits = value[1:] if value.startswith("#") else value
    if re.fullmatch(r"[0-9a-f]{6}", digits):
        return "#" + digits
    raise ValueError(f"a key needs auto, magenta, green, blue or #rrggbb; got {text!r}")


# --------------------------------------------------------------------------- geometry

def default_root(canvas: Sequence[int], template: ActionTemplate, margin: float,
                 headroom: float = 0.0) -> tuple[float, float]:
    """(W/2, 0.861 H): Dusk's (640, 620) on 1280x720, kept inside the margin; effects: the centre.
    With headroom the feet stand lower (0.931 H), so the room above the head costs less subject size."""
    width, height = canvas
    if template.role == "effect":
        return width / 2, height / 2
    fraction = LOW_ROOT_Y_FRACTION if headroom > 0 else ROOT_Y_FRACTION
    return width / 2, float(min(round_half_up(height * fraction), math.floor(height - margin) - BLUR_ALLOWANCE))


def measure_anchor(alpha: U8, mode: str) -> tuple[float, float]:
    """Root of the master's subject (alpha > 16) with a support band scaled to its height."""
    box = raster.subject_bbox(alpha)
    if box is None:
        raise ValueError("The master has no visible pixels (alpha > 16).")
    band = max(2, round_half_up(0.04 * (box[3] - box[1])))
    return raster.anchor_from_mask(raster.subject_mask(alpha), mode, band_rows=band)


def fit_scale(subject_box: Sequence[float], anchor: Sequence[float], root: Sequence[float],
              canvas: Sequence[int], margin: float, height_fraction: float, headroom: float = 0.0) -> float:
    """Largest scale that keeps the subject box inside the canvas margins, capped at the target height.
    ``headroom`` keeps that share of the subject height free above the head as well."""
    x0, y0, x1, y1 = subject_box
    ax, ay = anchor
    rx, ry = root
    width, height = canvas
    limits = [height_fraction * height / (y1 - y0)]
    for extent, room in ((ax - x0, rx - margin), (x1 - ax, width - margin - rx),
                         (ay - y0 + headroom * (y1 - y0), ry - margin), (y1 - ay, height - margin - ry)):
        if extent > 0:
            limits.append(room / extent)
    scale = min(limits)
    if scale <= 0:
        raise ValueError(f"The root ({rx:g}, {ry:g}) leaves no room for the subject inside the {margin:g} px margin.")
    return scale


def place_master(view: U8, scale: float, offset: Sequence[float], canvas: Sequence[int], pixel_art: bool) -> U8:
    """The master on a transparent provider canvas: source pixel (0, 0) lands on ``offset``."""
    resampler = "nearest" if pixel_art else "lanczos"
    placed = raster.resample_rgba(view, scale, resampler, anchor_src=(0.0, 0.0),
                                  anchor_dst=(float(offset[0]), float(offset[1])), out_size=tuple(canvas))
    return np.asarray(placed, dtype=np.uint8)


def composite_on_key(placed: U8, key_rgb: Sequence[int]) -> U8:
    """Straight-alpha 'over' onto the flat key: the opaque RGB the provider receives."""
    alpha = placed[..., 3:].astype(np.float64) / 255.0
    key = np.asarray(key_rgb, np.float64)
    mixed = placed[..., :3].astype(np.float64) * alpha + key * (1.0 - alpha)
    return np.floor(mixed + 0.5).astype(np.uint8)


def work_region(offset: Sequence[float], scale: float, size: Sequence[int], padding: Sequence[int],
                canvas: Sequence[int], margin: float) -> tuple[list[int], list[float]]:
    """Footprint of the padded source canvas on the provider canvas, clipped to the margin.

    Returns the half-open integer box and how far (provider px) the padded canvas
    reaches past the margin on each side.
    """
    left, top, right, bottom = padding
    fx0, fy0 = offset[0] - scale * left, offset[1] - scale * top
    fx1, fy1 = offset[0] + scale * (size[0] + right), offset[1] + scale * (size[1] + bottom)
    width, height = canvas
    box = [max(math.ceil(margin), math.floor(fx0)), max(math.ceil(margin), math.floor(fy0)),
           min(math.floor(width - margin), math.ceil(fx1)),
           min(math.floor(height - margin), math.ceil(fy1))]
    clipped = [max(0.0, margin - fx0), max(0.0, margin - fy0), max(0.0, fx1 - (width - margin)),
               max(0.0, fy1 - (height - margin))]
    return box, [round(value, 3) for value in clipped]


# --------------------------------------------------------------------------- key colour

def key_rgb(key: str) -> tuple[int, int, int]:
    """底色名或 #rrggbb 的 RGB。"""
    rgb = matte.DECLARED_KEYS.get(key)
    if rgb is not None:
        return int(rgb[0]), int(rgb[1]), int(rgb[2])
    return int(key[1:3], 16), int(key[3:5], 16), int(key[5:7], 16)


def choose_key(view: U8, requested: str) -> tuple[str, dict[str, Any]]:
    """Pick the key (auto) or check the requested one against the master's own colours."""
    candidates = ("magenta", "green", "blue") if requested == "auto" else (requested,)
    report = matte.choose_key_color(view, candidates)
    rows = [{"key": row["key"], "overlapShare": round(row["overlap_share"], 6), "rejected": row["rejected"]}
            for row in report["candidates"]]
    key = str(report["key"]) if requested == "auto" else requested
    return key, {"requested": requested, "status": report["status"], "candidates": rows, "rule": report["rule"]}


def describe_key(key: str) -> tuple[str, str]:
    """(prompt description, colour word for the key-coloured-light negative)."""
    r, g, b = key_rgb(key)
    if key in matte.DECLARED_KEYS:
        return f"flat pure {key.upper()} RGB({r}, {g}, {b})", key
    return f"flat RGB({r}, {g}, {b}) ({key})", "key"


# --------------------------------------------------------------------------- opaque master

def key_opaque_master(sheet: U8, requested: str, pixel_art: bool) -> tuple[U8, dict[str, Any]]:
    """Key an opaque master on a flat magenta, green or blue backdrop (or the master_key colour)
    with matte.key_still's soft matte; pixel art keeps binary alpha (threshold 128).

    ``requested`` auto takes the declared key whose border-ring estimate is valid and covers at
    least half of the ring. Raises ValueError when no key backdrop is found or nothing is keyed."""
    if requested == "auto":
        best: tuple[str, dict[str, Any]] | None = None
        for name in matte.DECLARED_KEYS:
            _, estimate = matte.estimate_key(sheet, name)
            if estimate["valid"] and estimate["ring_share"] >= 0.5 and (
                    best is None or estimate["ring_share"] > best[1]["ring_share"]):
                best = (name, estimate)
        if best is None:
            raise ValueError("The master has no transparent pixels and no flat magenta, green or blue backdrop. "
                             "Pass the approved RGBA cut-out (for example generate2dsprite process output), or "
                             "name its backdrop with master_key.")
        backdrop = best[0]
    else:
        backdrop = requested
    keyed_image, info = matte.key_still(sheet, quality="soft", key=backdrop)
    keyed = np.array(keyed_image.convert("RGBA"), dtype=np.uint8)
    if pixel_art:
        keyed[..., 3] = np.where(keyed[..., 3] >= 128, 255, 0).astype(np.uint8)
    if int(keyed[..., 3].min()) == 255:
        raise ValueError(f"Keying the opaque master on {backdrop} removed nothing; pass the RGBA cut-out "
                         "or the right master_key.")
    qa = info.get("qa", {})
    record = {"method": "forge_matte.key_still (soft matte)" + (", binary alpha at 128" if pixel_art else ""),
              "backdrop": backdrop, "requested": requested,
              "keyRgb": info.get("key"), "quality": info.get("quality"),
              "transparentShare": round(float((keyed[..., 3] == 0).mean()), 6),
              "qa": {name: qa[name] for name in ("opaque_key_px", "outer_ring_spill_fraction", "enclosed_key_pockets",
                                                 "key_hued_px") if name in qa}}
    return keyed, record


# --------------------------------------------------------------------------- prompt

def _round1(value: float) -> float:
    return math.floor(value * 10 + 0.5) / 10


def retime(seconds: float, duration: float) -> float:
    """Template time for a take of ``duration`` s; the early calm span keeps its length."""
    if seconds <= CALM_SPAN_S:
        return _round1(seconds)
    span = (duration - CALM_SPAN_S) / (TEMPLATE_DURATION_S - CALM_SPAN_S)
    return _round1(CALM_SPAN_S + (seconds - CALM_SPAN_S) * span)


def timeline(template: ActionTemplate, duration: float) -> list[dict[str, Any]]:
    """模板的时间轴换算成 ``duration`` 秒一段（开头的 0.4 秒不变）。"""
    rows: list[dict[str, Any]] = []
    for start, end, text in template.timeline:
        first, last = retime(start, duration), retime(end, duration)
        if last <= first:
            raise ValueError(f"A {duration:g} s take is too short for the {template.name} timeline.")
        rows.append({"startS": first, "endS": last, "text": text})
    return rows


def _seconds(value: float) -> str:
    return f"{value:.1f}"


_HEAD_BREAK = re.compile(r"\s*(?:[,;(]|\b(?:with|in|of|wearing|holding|carrying|on|who|that)\b)", re.I)
_ARTICLE = re.compile(r"^(?:a|an|the|this|one)\s+", re.I)


def subject_head(subject: str) -> str:
    """The subject phrase before its first 'with/in/of/...' clause, without a leading article
    ('side-view adventurer with a scarf' -> 'side-view adventurer'); the whole phrase when nothing is left."""
    text = " ".join(str(subject).split())
    head = _HEAD_BREAK.split(text, maxsplit=1)[0].strip()
    head = _ARTICLE.sub("", head).strip() or _ARTICLE.sub("", text).strip()
    return head or text


def build_prompt(template: ActionTemplate, *, subject: str, facing: str | None, key: str,
                 region: Sequence[int], canvas: Sequence[int], root: Sequence[float], duration: float,
                 rows: Sequence[dict[str, Any]], pixel_art: bool, extra: str | None) -> str:
    """The motion prompt: identity, locked camera, key, numeric work region, root, motion,
    timeline, body-only rule and negatives, one block per line."""
    key_text, key_word = describe_key(key)
    noun = {"actor": subject or "character", "object": subject or "object", "effect": subject or "game effect"}[
        template.role]
    facing_text = ""
    if facing:
        facing_text = f" (facing {FACING_WORDS.get(facing.strip().lower(), facing.strip())})"
    style = ("its hand-drawn pixel clusters and flat colours, with no smoothing, realistic shading or 3D redesign"
             if pixel_art else "its drawing style and texture, with no realistic 3D redesign")
    x0, y0, x1, y1 = region
    rx, ry = (round_half_up(value) for value in root)
    width, height = canvas
    lines = [
        f"Animate this EXACT isolated {noun}. Preserve its identity, silhouette, proportions, colours, number of "
        f"limbs and existing facing direction{facing_text}; keep {style}.",
        "LOCKED camera: fixed framing and fixed scale for the whole clip; no zoom, push-in, pull-out, pan, tilt, "
        "shake, rotation toward the camera or cut.",
        f"Everything behind the {subject_head(noun)} stays a perfectly uniform {key_text} for the whole clip: no "
        f"floor, contact shadow, horizon, reflection, gradient, vignette, scenery, text or {key_word}-coloured "
        "light.",
        f"The ENTIRE motion, including hair, cloth, weapons and every appendage, stays inside the work region "
        f"x={x0}..{x1 - 1}, y={y0}..{y1 - 1} of this {width}x{height} image, with clear margins; no visible guide "
        "borders.",
    ]
    if template.role == "actor":
        lines.append(f"Keep the root fixed at pixel ({rx}, {ry}): the feet stay on the same invisible ground line "
                     f"at y={ry}.")
    elif template.role == "object":
        lines.append(f"Keep the base fixed at pixel ({rx}, {ry}).")
    else:
        lines.append(f"Keep the effect centred on pixel ({rx}, {ry}).")
    lines.append(template.motion)
    steps = "; ".join(f"{_seconds(row['startS'])}-{_seconds(row['endS'])} s {row['text']}" for row in rows)
    lines.append(f"Timeline for this {duration:g}-second take: {steps}.")
    if template.role == "actor":
        lines.append("Body only: animate only the body, clothing and attached equipment; the game adds effects "
                     "separately, so no particles, sparks, energy, rings, starbursts, pulsing glow, speed lines or "
                     "dust.")
    lines.append(f"Avoid: {template.avoid}; no extra limbs, new objects, text or camera motion.")
    if extra:
        lines.append(extra.strip())
    return "\n".join(lines) + "\n"


def shorten_prompt(text: str, subject: str = "") -> str:
    """给提示词有长度上限的视频模型（kling 2500 个字符）压缩一版，不调模型：人物的长描述换成一个短名
    （subject_head；模型手里有首帧图，长相、衣服不靠文字），去掉和 Avoid 重复的 Body only 那一行。"""
    out = text
    if subject and subject in out:
        out = out.replace(subject, subject_head(subject), 1)
    return "\n".join(line for line in out.splitlines() if not line.startswith("Body only:")).strip()


def fill_placeholders(text: str, values: dict[str, str]) -> str:
    """Replace {work_region}, {root}, {canvas}, {key}, {timeline} and {duration} in a custom prompt."""
    for name, value in values.items():
        text = text.replace("{" + name + "}", value)
    return text


# --------------------------------------------------------------------------- lint

_NEGATORS = {"no", "not", "never", "without", "avoid", "avoids", "nor", "zero", "don't", "dont", "cannot", "neither"}
WEAK_AMPLITUDE = ("tiny", "extremely slow", "very slow", "very fine", "very subtle", "barely", "imperceptible",
                  "nearly static", "almost static", "almost still", "slow motion", "slow-motion",
                  "micro-movement", "micro movement")
CAMERA_MOVES = ("zoom in", "zooms in", "zoom out", "push in", "push-in", "pushes in", "pull out", "pull-out",
                "dolly", "pan across", "panning", "tracking shot", "camera follows", "camera moves", "orbit",
                "crane shot", "handheld")
ALPHA_REQUESTS = ("transparent background", "transparent backdrop", "alpha channel", "alpha background")
_KEY_HUES = {"magenta": ("magenta", "pink", "purple", "violet", "fuchsia"), "green": ("green", "lime"),
             "blue": ("blue", "cyan")}
_LIGHT_WORDS = r"(?:light|lights|glow|glows|glowing|aura|flash|flashes|sparks?|sparkles?|haze|mist|smoke|reflections?)"


def _negated(text: str, start: int) -> bool:
    """True when a negator word precedes ``start`` within the same clause."""
    clause_start = max(text.rfind(mark, 0, start) for mark in (".", ";", ":", "!", "?", "\n")) + 1
    words = re.findall(r"[a-z']+", text[clause_start:start].lower())
    return any(word in _NEGATORS for word in words)


def _find(text: str, phrases: Sequence[str]) -> list[tuple[str, int]]:
    lowered = text.lower()
    hits = []
    for phrase in phrases:
        for match in re.finditer(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", lowered):
            hits.append((phrase, match.start()))
    return sorted(hits, key=lambda hit: hit[1])


def lint_prompt(text: str, key: str | None = None, quiet: bool = False) -> list[dict[str, str]]:
    """提示词里会出问题的写法，一条一个 {rule, message, match}。

    hd2d MOTION-v2: 'very fine', 'tiny' and 'extremely slow' made the generated motion invisible at game size.
    ``quiet``: a take that is meant to stay nearly still (the pixel idle: its body motion is the sprite's own
    breath, added later) is not warned for weak amplitude."""
    findings: list[dict[str, str]] = []

    def add(rule: str, message: str, match: str | None = None) -> None:
        finding = {"rule": rule, "message": message}
        if match:
            finding["match"] = match
        findings.append(finding)

    for phrase, start in ([] if quiet else _find(text, WEAK_AMPLITUDE)):
        if not _negated(text, start):
            add("weak-amplitude", f"'{phrase}' shrinks the generated motion until it is invisible at game size; "
                "ask for clearly visible motion with a cycle length instead", phrase)
    for phrase, start in _find(text, CAMERA_MOVES):
        if not _negated(text, start):
            add("camera-move", f"'{phrase}' asks for camera motion; registration by construction needs a locked "
                "camera", phrase)
    for phrase, start in _find(text, ALPHA_REQUESTS):
        if not _negated(text, start):
            add("alpha-request", f"'{phrase}': providers return opaque video; ask for the flat key colour", phrase)
    lowered = text.lower()
    if not re.search(r"\b(locked|fixed|static)[- ]?(off )?camera\b|\bcamera[^.;\n]{0,20}\b(locked|fixed|static)\b"
                     r"|\blocked[- ]off\b", lowered):
        add("missing-locked-camera", "say 'locked camera, fixed framing and fixed scale'")
    if not (re.search(r"\bx\s*=\s*\d+\s*\.\.\s*\d+", lowered) and re.search(r"\by\s*=\s*\d+\s*\.\.\s*\d+", lowered)):
        add("missing-work-region", "give the numeric work region, e.g. 'inside the work region x=316..965, "
            "y=20..646 of this 1280x720 image'")
    if not re.search(r"\b\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*s\b", lowered):
        add("missing-timeline", "give a timeline in seconds, e.g. '0.0-0.4 s hold the reference pose; ...'")
    if key in _KEY_HUES:
        pattern = r"(?<![a-z])(" + "|".join(_KEY_HUES[key]) + r")[- ]" + _LIGHT_WORDS + r"(?![a-z])"
        for match in re.finditer(pattern, lowered):
            if not _negated(text, match.start()):
                add("key-coloured-light", f"'{match.group(0)}' is close to the {key} key and will be keyed out "
                    "with the background", match.group(0))
    return findings


def lint(text: str | None = None, *, prompt_file: StrPath | None = None, key: str | None = None,
         strict: bool = False) -> dict[str, Any]:
    """检查一段提示词（直接给文字，或给文件路径），返回 {status: pass|warn, findings}。

    ``key`` 是底色，用来抓"和底色同色的光"；``strict`` 时有任何问题就抛 ValueError。"""
    if (text is None) == (prompt_file is None):
        raise ValueError("lint needs exactly one of text and prompt_file")
    body = Path(prompt_file).read_text(encoding="utf-8-sig") if prompt_file is not None else str(text)
    findings = lint_prompt(body, None if key is None else normalise_key(key))
    if findings and strict:
        raise ValueError("Prompt lint failed: " + "; ".join(f"{item['rule']}: {item['message']}" for item in findings))
    return {"status": "warn" if findings else "pass", "findings": findings}


# --------------------------------------------------------------------------- review guide

def review_guide(rgb: U8, region: Sequence[int], root: Sequence[float], margin: float) -> Image.Image:
    """input.png with the margin, the work region and the root drawn on it (never send it to the provider)."""
    image = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    inset = math.ceil(margin)
    draw.rectangle([inset, inset, width - 1 - inset, height - 1 - inset], outline=(128, 128, 128))
    x0, y0, x1, y1 = region
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 220, 0), width=2)
    rx, ry = (round_half_up(value) for value in root)
    draw.line([rx - 12, ry, rx + 12, ry], fill=(0, 230, 255), width=2)
    draw.line([rx, ry - 12, rx, ry + 12], fill=(0, 230, 255), width=2)
    return image


# --------------------------------------------------------------------------- keyframe

def keyframe_name(index: int) -> str:
    """分段拍时第 index 张关键帧（从 0 数）摆好后的文件名。"""
    return f"keyframe_{index + 1:02d}.png"


def segment_prompt_name(index: int) -> str:
    return f"segment_{index + 1:02d}.txt"


def place_keyframe(path: Path, master_size: Sequence[int], origin: Sequence[int], view_size: Sequence[int],
                   scale: float, offset: Sequence[float], canvas: Sequence[int], pixel_art: bool,
                   master_key: str) -> tuple[U8, dict[str, Any]]:
    """关键帧按原画的缩放和位置摆上视频画布（透明底）。关键帧是在原画上改出来的，画布要和原画一样大；
    比例一样、大小不同时先缩放到原画的大小，不透明的先按原画的办法抠一次底色。"""
    image, info = raster.load_rgba(path)
    width, height = int(master_size[0]), int(master_size[1])
    if image.size != (width, height):
        if abs(image.width * height - image.height * width) > 0.01 * width * height:
            raise ValueError(f"The keyframe is {image.width}x{image.height} but the master is {width}x{height}; "
                             "make the keyframe by editing the master so both share one canvas.")
        image = image.resize((width, height), Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS)
    sheet = np.asarray(image, dtype=np.uint8)
    if int(sheet[..., 3].min()) == 255:
        sheet, _keyed = key_opaque_master(sheet, master_key, pixel_art)
    view = sheet[origin[1]:origin[1] + view_size[1], origin[0]:origin[0] + view_size[0]]
    if int(view[..., 3].min()) == 255 or raster.subject_bbox(view[..., 3]) is None:
        raise ValueError("The keyframe needs a transparent background around the character (remove the "
                         "background first).")
    return place_master(view, scale, offset, canvas, pixel_art), info


# --------------------------------------------------------------------------- prepare

def _load_view(master_path: Path, view_box: tuple[int, int, int, int] | None, master_key: str,
               pixel_art: bool) -> tuple[U8, U8, tuple[int, int], dict[str, Any], dict[str, Any] | None]:
    """(整张原画, 用到的那一格, 那一格的左上角, 原画信息, masterKeying)；不透明的原画先抠一次。"""
    master_image, info = raster.load_rgba(master_path)
    sheet = np.asarray(master_image, dtype=np.uint8)
    origin = (0, 0)
    view = sheet
    if view_box:
        x0, y0, x1, y1 = view_box
        if x1 > sheet.shape[1] or y1 > sheet.shape[0]:
            raise ValueError(f"view_box {list(view_box)} lies outside the {sheet.shape[1]}x{sheet.shape[0]} master.")
        view = sheet[y0:y1, x0:x1].copy()
        origin = (x0, y0)
    master_keying = None
    if int(view[..., 3].min()) == 255:
        # an opaque master on a key backdrop (a previous input.png, a generated still): key it once
        sheet, master_keying = key_opaque_master(sheet, master_key, pixel_art)
        master_keying.update({"sourceName": master_path.name, "sourceSha256": info["sha256"]})
        view = sheet[origin[1]:origin[1] + view.shape[0], origin[0]:origin[0] + view.shape[1]].copy()
        if int(view[..., 3].min()) == 255:
            raise ValueError("The view_box of the keyed master still has no transparent pixels; "
                             "pass the RGBA cut-out.")
    return sheet, view, origin, info, master_keying


def prepare_input(master: StrPath, output_dir: StrPath, *, action: str,
                  view_box: Sequence[int] | None = None, anchor: Sequence[float] | None = None,
                  anchor_mode: str = "stance", canvas: Sequence[int] = DEFAULT_CANVAS,
                  root: Sequence[float] | None = None, scale: float | None = None,
                  subject_height: float = SUBJECT_HEIGHT_FRACTION, headroom: float = 0.0,
                  pixel_art: bool = False,
                  margin: float = DEFAULT_MARGIN, key: str = "auto", master_key: str = "auto",
                  allow_key_conflict: bool = False, action_padding: Sequence[int] | None = None,
                  duration: float = TEMPLATE_DURATION_S, subject: str = "", facing: str | None = None,
                  extra: str | None = None, prompt_file: StrPath | None = None,
                  strict_lint: bool = False, keyframe: StrPath | None = None,
                  keyframes: Sequence[StrPath] = (), segment_extras: Sequence[str | None] = (),
                  segment_duration: float = SEGMENT_DURATION_S) -> dict[str, Any]:
    """把原画摆上视频画布，在新目录 ``output_dir``（必须不存在）里写出 input.png、prompt.txt、原画副本、
    review-guide.png 和 registration_job.json，返回摘要（output、metadata、input、prompt、action、
    referenceScale、referenceRoot、keyColor、workRegion、padding、warnings 条数）。

    - ``action``：动作模板名（见 actions.ACTIONS）；``pixel_art`` 时整数倍最近邻缩放、整数偏移。
    - ``view_box``：多视图拼图里用哪一格（原画像素的半开框）；``anchor``：对位点（原画像素），不给时按
      ``anchor_mode`` 从透明度量（特效取画布中心）。
    - ``canvas``、``root``、``scale``（None 是自动：主体高约 ``subject_height`` 倍画布高，不出 ``margin``）。
    - ``headroom``：头顶上方空出主体高的几成（默认 0 和上游一样；流程层按动作模板的 ``headroom`` 传，攻击、
      施法、胜利 0.4）。大于 0 时
      脚底放低一些、人缩小到头顶留得下这么多，动作上方的工作区域也至少留这么高。
    - ``key``：视频底色，auto 时挑原画里没有的；和原画撞色时报错，除非 ``allow_key_conflict``。
      ``master_key``：原画不透明时它的底色（auto 是自动认品红 / 绿 / 蓝）。
    - ``action_padding``：动作周围留的空间（原画像素 L,T,R,B，默认按动作）。
    - ``subject``、``facing``、``extra``：拼进提示词的主体描述、朝向和追加的动作说明；
      ``prompt_file`` 是自己写的提示词模板（{work_region} {root} {canvas} {key} {timeline} {duration} 会被填上）。
    - ``strict_lint``：提示词检查有问题时报错，什么也不写。
    - ``keyframe``：关键帧（和原画同样大小、透明底），按原画的缩放和位置摆好写成 keyframe.png，给视频当尾帧；
      时间轴换成"动到关键帧的姿势后停住"（actions.with_keyframe），工作区域扩到包住关键帧里的人物。
    - ``keyframes``：分段拍，和 ``keyframe`` 二选一。每张都按原画的缩放和位置摆好写成 keyframe_01.png……；
      第 k 段的首帧是上一张（第一段是 input.png）、尾帧是这一张，提示词写成 segment_01.txt……（时间轴见
      actions.segment_template，每段 ``segment_duration`` 秒，``segment_extras`` 是每段追加的动作说明）；
      prompt.txt 是各段提示词连在一起，只给人看。工作区域包住所有关键帧里的人物；registration_job.json 的
      ``keyframes``、``segments`` 记下这些。所有段共用原画的摆放，所以接起来以后对位只按原画一次。

    摆放质检没过、输入不对时抛 ValueError；输出目录已存在时抛 FileExistsError。"""
    template = template_for(action, pixel_art=pixel_art)
    box = None if view_box is None else check_box(view_box, "view_box")
    canvas_size = _check_canvas(canvas)
    margin = float(margin)
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        raise ValueError(f"duration must be {MIN_DURATION_S:g}-{MAX_DURATION_S:g} s; got {duration:g}")
    poses = [Path(str(path)) for path in keyframes]
    if poses and keyframe is not None:
        raise ValueError("Pass either keyframe or keyframes, not both.")
    if poses and prompt_file is not None:
        raise ValueError("A custom prompt_file cannot be split into segments; drop prompt_file or keyframes.")
    if poses and not MIN_DURATION_S <= segment_duration <= MAX_DURATION_S:
        raise ValueError(f"segment_duration must be {MIN_DURATION_S:g}-{MAX_DURATION_S:g} s; got {segment_duration:g}")
    extras = list(segment_extras) + [None] * max(0, len(poses) - len(segment_extras))
    if not 0.05 <= subject_height <= 0.95:
        raise ValueError(f"subject_height must be 0.05-0.95; got {subject_height:g}")
    room = float(headroom)
    if not (math.isfinite(room) and 0 <= room <= MAX_HEADROOM):
        raise ValueError(f"headroom must be 0-{MAX_HEADROOM:g}; got {room!r}")
    if not 0 <= margin < min(canvas_size) / 4:
        raise ValueError(f"margin must be 0 to a quarter of the canvas; got {margin:g}")
    if anchor_mode not in raster.ANCHOR_MODES:
        raise ValueError(f"anchor_mode must be one of {', '.join(raster.ANCHOR_MODES)}; got {anchor_mode!r}")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError(f"scale needs None (auto) or a positive number; got {scale!r}")
    key, master_key = normalise_key(key), normalise_key(master_key)
    padding_given = None if action_padding is None else check_padding(action_padding, "action_padding")

    master_path = Path(master)
    sheet, view, origin, info, master_keying = _load_view(master_path, box, master_key, pixel_art)
    size = (view.shape[1], view.shape[0])
    subject_box = raster.subject_bbox(view[..., 3])
    if subject_box is None:
        raise ValueError("The master has no visible pixels (alpha > 16).")
    if anchor is not None:
        given = check_point(anchor, "anchor")
        source_anchor = (given[0] - origin[0], given[1] - origin[1])
        used_mode = "explicit"
    elif template.role == "effect":
        source_anchor, used_mode = (size[0] / 2, size[1] / 2), "canvas-center"
    else:
        source_anchor, used_mode = measure_anchor(view[..., 3], anchor_mode), anchor_mode
    if not (0 <= source_anchor[0] <= size[0] and 0 <= source_anchor[1] <= size[1]):
        raise ValueError(f"The anchor {list(source_anchor)} lies outside the {size[0]}x{size[1]} source canvas.")

    fixed_root = (check_point(root, "root") if root is not None
                  else default_root(canvas_size, template, margin, room))
    if not (margin <= fixed_root[0] <= canvas_size[0] - margin and margin <= fixed_root[1] <= canvas_size[1] - margin):
        raise ValueError(f"The root ({fixed_root[0]:g}, {fixed_root[1]:g}) lies outside the "
                         f"{canvas_size[0]}x{canvas_size[1]} canvas margin.")
    used_scale: float
    if scale is None:
        fit_margin = margin + (1.0 if pixel_art else BLUR_ALLOWANCE)  # offset rounding / edge blur
        used_scale = fit_scale(subject_box, source_anchor, fixed_root, canvas_size, fit_margin, subject_height,
                               room)
        if pixel_art:
            used_scale = math.floor(used_scale + 1e-9)
            if used_scale < 1:
                raise ValueError("At integer scale 1 the pixel-art master does not fit the canvas; "
                                 "use a larger canvas or a smaller master.")
    else:
        used_scale = raster.integer_scale(scale) if pixel_art else scale
    offset: tuple[float, float]
    if pixel_art:
        offset = (round_half_up(fixed_root[0] - used_scale * source_anchor[0]),
                  round_half_up(fixed_root[1] - used_scale * source_anchor[1]))
    else:
        offset = (fixed_root[0] - used_scale * source_anchor[0], fixed_root[1] - used_scale * source_anchor[1])
    actual_root = (offset[0] + used_scale * source_anchor[0], offset[1] + used_scale * source_anchor[1])

    used_key, key_choice = choose_key(view, key)
    if key_choice["status"] == "conflict" and not allow_key_conflict:
        shares = ", ".join(f"{row['key']} {row['overlapShare']:.3f}" for row in key_choice["candidates"])
        raise ValueError(f"The master's own colours fight the key ({shares} of subject pixels lean to it). "
                         "Pick another key (green or blue for purple and pink designs), or pass "
                         "allow_key_conflict and protect those colours when keying.")

    placed = place_master(view, used_scale, offset, canvas_size, pixel_art)
    placed_box = raster.subject_bbox(placed[..., 3])
    if placed_box is None or not (placed_box[0] >= margin and placed_box[1] >= margin
                                  and placed_box[2] <= canvas_size[0] - margin
                                  and placed_box[3] <= canvas_size[1] - margin):
        raise ValueError(f"Placement QC failed: at scale {used_scale:g} with the root at ({actual_root[0]:g}, "
                         f"{actual_root[1]:g}) the subject box {placed_box} leaves the {margin:g} px margin of the "
                         f"{canvas_size[0]}x{canvas_size[1]} canvas. Lower the scale, move the root or use a larger "
                         "canvas.")
    input_rgb = composite_on_key(placed, key_rgb(used_key))
    keyframe_rgb: U8 | None = None
    keyframe_info: dict[str, Any] = {}
    pose_boxes: list[tuple[int, int, int, int] | None] = []   # every key pose the motion has to reach
    pose_rgbs: list[U8] = []
    pose_infos: list[dict[str, Any]] = []
    segment_base = template
    for path in ([Path(str(keyframe))] if keyframe is not None else poses):
        key_placed, pose_info = place_keyframe(path, (sheet.shape[1], sheet.shape[0]), origin,
                                               (view.shape[1], view.shape[0]), used_scale, offset,
                                               canvas_size, pixel_art, master_key)
        pose_rgbs.append(composite_on_key(key_placed, key_rgb(used_key)))
        pose_boxes.append(raster.subject_bbox(key_placed[..., 3]))
        pose_infos.append(pose_info)
    if keyframe is not None:
        keyframe_rgb, keyframe_info = pose_rgbs[0], pose_infos[0]
        template = with_keyframe(template)

    padding = padding_given if padding_given is not None else default_padding(template, size)
    if padding_given is None and room > 0:   # the room above the head is part of the work region
        above = math.ceil(room * (subject_box[3] - subject_box[1]) - subject_box[1])
        padding = (padding[0], max(padding[1], above), padding[2], padding[3])
    region, clipped = work_region(offset, used_scale, size, padding, canvas_size, margin)
    for pose_box in pose_boxes:   # the motion has to reach every key pose, so the region covers them
        if pose_box is None:
            continue
        low, high = math.ceil(margin), (math.floor(canvas_size[0] - margin), math.floor(canvas_size[1] - margin))
        region = [max(low, min(region[0], pose_box[0])), max(low, min(region[1], pose_box[1])),
                  min(high[0], max(region[2], pose_box[2])), min(high[1], max(region[3], pose_box[3]))]
    if region[2] <= region[0] or region[3] <= region[1]:
        raise ValueError("The work region is empty; check the root, the scale and the margin.")
    rows = timeline(template, duration)
    if prompt_file is not None:
        region_text = f"x={region[0]}..{region[2] - 1}, y={region[1]}..{region[3] - 1}"
        custom = Path(prompt_file).read_text(encoding="utf-8-sig")
        prompt = fill_placeholders(custom, {
            "work_region": region_text, "canvas": f"{canvas_size[0]}x{canvas_size[1]}",
            "root": f"({round_half_up(actual_root[0])}, {round_half_up(actual_root[1])})",
            "key": describe_key(used_key)[0], "duration": f"{duration:g}",
            "timeline": "; ".join(f"{_seconds(r['startS'])}-{_seconds(r['endS'])} s {r['text']}" for r in rows)})
        if not prompt.endswith("\n"):
            prompt += "\n"
    else:
        prompt = build_prompt(template, subject=subject, facing=facing, key=used_key, region=region,
                              canvas=canvas_size, root=actual_root, duration=duration, rows=rows,
                              pixel_art=pixel_art, extra=extra)
    segments: list[dict[str, Any]] = []
    segment_prompts: list[str] = []
    for index in range(len(poses)):
        part = segment_template(segment_base, index, len(poses))
        part_rows = timeline(part, segment_duration)
        segment_prompts.append(build_prompt(part, subject=subject, facing=facing, key=used_key, region=region,
                                            canvas=canvas_size, root=actual_root, duration=segment_duration,
                                            rows=part_rows, pixel_art=pixel_art, extra=extras[index]))
        segments.append({"first": INPUT_FILE if index == 0 else keyframe_name(index - 1),
                         "last": keyframe_name(index), "durationS": segment_duration, "timeline": part_rows})
    if segment_prompts:   # prompt.txt is for people; each segment is sent with its own file
        prompt = "".join(f"# segment {i + 1}\n{text}" for i, text in enumerate(segment_prompts))
    findings = lint_prompt(prompt, used_key, quiet=template is PIXEL_ACTIONS.get(action))
    if findings and strict_lint:
        raise ValueError("Prompt lint failed (strict_lint): " + "; ".join(
            f"{item['rule']}: {item['message']}" for item in findings))
    warnings = [f"lint {item['rule']}: {item['message']}" for item in findings]
    if master_keying is not None:
        warnings.append(f"the master was opaque: keyed its {master_keying['backdrop']} backdrop with "
                        "forge_matte.key_still (masterKeying in the job); check master.png over light and dark")
    if key_choice["status"] == "conflict":
        warnings.append(f"key {used_key} overlaps the master's colours (allow_key_conflict)")
    for pose_box in pose_boxes:
        if pose_box is not None and not (pose_box[0] >= margin and pose_box[1] >= margin
                                         and pose_box[2] <= canvas_size[0] - margin
                                         and pose_box[3] <= canvas_size[1] - margin):
            warnings.append(f"the keyframe subject {list(pose_box)} leaves the {margin:g} px canvas margin; "
                            "raise the headroom or redraw the key pose smaller")
    subject_share = (placed_box[3] - placed_box[1]) / canvas_size[1]
    if subject_share < 0.25:
        warnings.append(f"the subject fills only {subject_share:.0%} of the canvas height; generators "
                        "under-animate small subjects, so raise the scale")

    master_name = "master.png" if master_keying is not None else "master" + (master_path.suffix.lower() or ".png")
    prompt_bytes = prompt.encode("utf-8")
    master_doc: dict[str, Any] = {
        "path": master_name, "sha256": info["sha256"], "size": [sheet.shape[1], sheet.shape[0]],
        "anchor": [source_anchor[0] + origin[0], source_anchor[1] + origin[1]], "sourceName": master_path.name}
    job: dict[str, Any] = {
        "schema": JOB_SCHEMA,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "action": template.name,
        "actionKind": template.kind,
        "returnsToRest": template.returns_to_rest,
        "master": master_doc,
        "sourceSize": list(size),
        "sourceAnchor": [source_anchor[0], source_anchor[1]],
        "anchorMode": used_mode,
        "referenceCanvas": list(canvas_size),
        "referenceScale": used_scale,
        "referenceOffset": [offset[0], offset[1]],
        "referenceRoot": [actual_root[0], actual_root[1]],
        "pixelArt": bool(pixel_art),
        "placementResampler": "nearest" if pixel_art else "lanczos",
        "keyColor": used_key,
        "keyChoice": key_choice,
        "workRegion": region,
        "workRegionClipped": clipped,
        "headroom": room,
        "margin": margin,
        "padding": list(padding),
        "durationS": duration,
        "calmSpanS": CALM_SPAN_S,
        "timeline": rows,
        "prompt": {"path": PROMPT_FILE, "sha256": files.sha256_bytes(prompt_bytes)},
        "lint": findings,
        "warnings": warnings,
    }
    if box:
        master_doc["viewBox"] = list(box)
    if master_keying is not None:
        job["masterKeying"] = master_keying
    output = Path(output_dir)
    with files.staged_output(output) as stage:
        if master_keying is not None:  # the job's master is the keyed RGBA cut-out
            raster.save_png(sheet, stage / master_name)
            master_doc["sha256"] = files.sha256_file(stage / master_name)
        else:
            shutil.copyfile(master_path, stage / master_name)
        raster.save_png(input_rgb, stage / INPUT_FILE)
        (stage / PROMPT_FILE).write_bytes(prompt_bytes)
        guide = review_guide(input_rgb, region, actual_root, margin)
        raster.save_png(np.asarray(guide), stage / "review-guide.png")
        job["input"] = {"path": INPUT_FILE, "sha256": files.sha256_file(stage / INPUT_FILE),
                        "size": list(canvas_size)}
        job["reviewGuide"] = {"path": "review-guide.png", "sha256": files.sha256_file(stage / "review-guide.png"),
                              "note": "review aid only; never send it to the provider"}
        if keyframe_rgb is not None:
            raster.save_png(keyframe_rgb, stage / KEYFRAME_FILE)
            job["keyframe"] = {"path": KEYFRAME_FILE, "sha256": files.sha256_file(stage / KEYFRAME_FILE),
                               "sourceName": Path(str(keyframe)).name,
                               "sourceSha256": keyframe_info.get("sha256")}
        if poses:
            job["keyframes"] = []
            for index, (path, rgb, pose_info) in enumerate(zip(poses, pose_rgbs, pose_infos, strict=True)):
                raster.save_png(rgb, stage / keyframe_name(index))
                job["keyframes"].append({"path": keyframe_name(index),
                                         "sha256": files.sha256_file(stage / keyframe_name(index)),
                                         "sourceName": path.name, "sourceSha256": pose_info.get("sha256")})
            for index, (segment, text) in enumerate(zip(segments, segment_prompts, strict=True)):
                data = text.encode("utf-8")
                (stage / segment_prompt_name(index)).write_bytes(data)
                segment["prompt"] = {"path": segment_prompt_name(index), "sha256": files.sha256_bytes(data)}
            job["segments"] = segments
        files.write_json(stage / JOB_FILE, job)
    final = output.parent.resolve() / output.name
    return {"output": str(final), "metadata": str(final / JOB_FILE), "input": str(final / INPUT_FILE),
            "prompt": str(final / PROMPT_FILE), "action": template.name, "referenceScale": used_scale,
            "referenceRoot": [actual_root[0], actual_root[1]], "keyColor": used_key, "workRegion": region,
            "padding": list(padding), "warnings": len(warnings),
            "keyframe": str(final / KEYFRAME_FILE) if keyframe_rgb is not None else None,
            "keyframes": [str(final / keyframe_name(i)) for i in range(len(poses))],
            "segments": len(poses)}

