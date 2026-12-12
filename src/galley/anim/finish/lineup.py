"""阵容对比：把各角色的休息姿势站在同一条地面线上，按 1 倍和 3 倍画成一张图，检查体型规则（身高取休息姿势；
精灵这类按不透明面积比），旁边写一份 JSON 报告。

规则写成 ``hero:1.0,mob:<=1.0,boss:~2.0,spirit:~1.0``：相对参照角色（默认 hero）的比例；只写数值是"相等"
（相对 2% 以内，且总在 1 像素以内），``~`` 是"大约"（10% 以内），``<=`` ``>=`` 按半像素算。

上游：video2dsprite/scripts/finish_frames.py（agent-sprite-forge 0.7.0）的 ``lineup`` 子命令。
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from galley.anim.finish.common import (
    BACKGROUND,
    FINISH_FILE,
    OUTPUT_MIN_RUN,
    TOOL_NAME,
    TOOL_VERSION,
    U8,
    FinishError,
    composite,
    frame_files,
    load_finish,
    load_frame,
    measure_body,
    natural_key,
    publish_files,
    qa_check,
    qa_envelope,
    refuse_existing,
    remove_stage,
    rgb8,
    stage_dir,
    zoom,
)
from galley.core import files as core_files
from galley.core.files import StrPath
from galley.image import raster

LINEUP_SCHEMA = "video2dsprite.lineup.v1"
DEFAULT_RULES = "hero:1.0,mob:<=1.0,boss:~2.0,spirit:~1.0"
DEFAULT_AREA_ROLES = ("spirit",)
EXACT_TOLERANCE = 0.02
ABOUT_TOLERANCE = 0.10
SET_HEIGHT_TOLERANCE = 1.0  # output px spread of the rest heights of one character's clips before a warning
GROUND_COLOUR = (120, 120, 140)
REFERENCE_COLOUR = (200, 170, 60)
TEXT_COLOUR = (220, 220, 228)
METHOD = ("finish_frames lineup v1: rest-pose body heights from finish.json (rest height x scale; "
          "frame 0 measured at the 50% contour for plain folders), area roles by sqrt(opaque "
          "area); ratios against the first reference-role set; '=' within the exact tolerance "
          "or 1 px, '~' within the about tolerance, '<=' and '>=' to the half pixel; picture at "
          "x1 and x3 (nearest review zoom) on one ground line")
NOT_PROVEN = ("art and silhouette readability side by side (look at the picture)",
              "sizes in other poses than the rest pose")

type SetSpec = StrPath | tuple[str | None, StrPath]


def parse_rules(text: str) -> list[dict[str, Any]]:
    """``hero:1.0,mob:<=1.0,boss:~2.0`` 转成规则列表；只写数值表示相等（在精确容差以内）。"""
    rules, seen = [], set()
    for raw in str(text).split(","):
        item = raw.strip()
        if not item:
            continue
        match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)\s*:\s*(<=|>=|~|=)?\s*([0-9]*\.?[0-9]+)", item)
        if not match:
            raise FinishError(f"bad rule {item!r}; use ROLE:VALUE, ROLE:<=VALUE, ROLE:>=VALUE or ROLE:~VALUE")
        role, value = match.group(1).lower(), float(match.group(3))
        if value <= 0 or role in seen:
            raise FinishError(f"rule {item!r} needs a positive value and a role named once")
        seen.add(role)
        rules.append({"role": role, "op": match.group(2) or "=", "value": value})
    if not rules:
        raise FinishError("--rules lists no rule")
    return rules


def _rule_text(rule: Mapping[str, Any]) -> str:
    return f"{'' if rule['op'] == '=' else rule['op']}{rule['value']:g}"


def rule_holds(rule: Mapping[str, Any], ratio: float, reference_px: float, *, exact: float = EXACT_TOLERANCE,
               about: float = ABOUT_TOLERANCE) -> bool:
    """``=``：在 ``exact`` 以内（且总在 1 像素以内）；``~``：在 ``about`` 以内；``<=``/``>=``：按整像素。"""
    value, op = float(rule["value"]), rule["op"]
    pixel = 1.0 / max(reference_px, 1e-9)
    if op == "=":
        return abs(ratio - value) <= max(exact * value, pixel) + 1e-12
    if op == "~":
        return abs(ratio - value) <= about * value + 1e-12
    if op == "<=":
        return ratio <= value + 0.5 * pixel
    return ratio >= value - 0.5 * pixel


def _set_spec(text: str) -> tuple[str | None, Path]:
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_-]*)=(.+)", str(text))
    if match and not Path(text).exists():
        return match.group(1).lower(), Path(match.group(2))
    return None, Path(text)


def _finished_clip(folder: Path) -> dict[str, Any]:
    document, path = load_finish(folder)
    try:
        rest = int(document["rest"]["frame"])
        frame_file = folder / document["frames"][rest]["file"]
        nominal_h = float(document["restOutput"]["heightPx"])
        nominal_a = float(document["restOutput"]["areaPx"])
        anchor = [float(value) for value in document["anchor"]]
    except (KeyError, IndexError, TypeError, ValueError):
        raise FinishError(f"{path} lacks rest, frames, restOutput or anchor; re-finish the clip") from None
    pixels, info = load_frame(frame_file)
    measured = measure_body(pixels[..., 3], OUTPUT_MIN_RUN)
    if measured is None:
        raise FinishError(f"{frame_file} (the rest frame) is empty")
    return {"name": str(document.get("clip") or folder.name), "role": document.get("role"),
            "character": document.get("character"), "finish": path, "frame": frame_file, "frameSha256": info["sha256"],
            "pixels": pixels, "anchor": anchor, "body": measured, "heightPx": nominal_h, "areaPx": nominal_a,
            "mode": document.get("mode")}


def _plain_clip(folder: Path) -> dict[str, Any]:
    files = frame_files(folder / "frames" if (folder / "frames").is_dir() else folder)
    if not files:
        raise FinishError(f"{folder} has no finish.json, finished clips or PNG frames")
    pixels, info = load_frame(files[0])
    measured = measure_body(pixels[..., 3], OUTPUT_MIN_RUN)
    if measured is None:
        raise FinishError(f"{files[0]} (frame 0, the rest pose) is empty")
    return {"name": folder.name, "role": None, "character": None, "finish": None, "frame": files[0],
            "frameSha256": info["sha256"], "pixels": pixels, "anchor": [measured.stance_x, float(measured.ground)],
            "body": measured, "heightPx": float(measured.height), "areaPx": float(measured.area), "mode": None}


def load_set(role: str | None, folder: Path) -> dict[str, Any]:
    """阵容里的一员：一段后期成品、一个角色的成品目录（取名字带 idle 的那段代表它），或一个普通帧目录
    （第 0 帧当休息姿势）。"""
    if not folder.is_dir():
        raise FinishError(f"set folder not found: {folder}")
    if (folder / FINISH_FILE).is_file():
        clips = [_finished_clip(folder)]
    elif folder.name.startswith("frames") and (folder.parent / FINISH_FILE).is_file():
        clips = [_finished_clip(folder.parent)]
    else:
        children = sorted((child for child in folder.iterdir() if child.is_dir() and (child / FINISH_FILE).is_file()),
                          key=natural_key)
        clips = [_finished_clip(child) for child in children] or [_plain_clip(folder)]
    roles = {str(clip["role"]).lower() for clip in clips if clip["role"]}
    if role is None:
        if len(roles) > 1:
            raise FinishError(f"{folder}: its clips disagree on the role ({', '.join(sorted(roles))}); "
                              f"pass ROLE={folder}")
        role = roles.pop() if roles else None
    represent = next((clip for clip in clips if "idle" in clip["name"].lower()), clips[0])
    heights = [clip["heightPx"] for clip in clips]
    return {"name": folder.parent.name if folder.name == "frames" else folder.name,
            "role": role, "folder": folder, "clips": clips, "represent": represent,
            "heightPx": represent["heightPx"], "areaPx": represent["areaPx"],
            "heightSpread": round(max(heights) - min(heights), 4)}


def render_lineup(sets: Sequence[Mapping[str, Any]], reference_height: float) -> U8:
    """每一员的休息帧站在同一条地面线上，1 倍（带标签）和 3 倍（最近邻放大）各一条，地面线和参照身高（点线）
    横贯每一条。"""
    font = ImageFont.load_default()
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    gap, margin, line_h = 8, 8, 12
    items = []
    for entry in sets:
        clip = entry["represent"]
        pixels, anchor_x = clip["pixels"], clip["anchor"][0]
        size = f"h {entry['heightPx']:.1f}" if entry["metric"] == "height" else f"a {entry['areaPx']:.0f}"
        lines = [entry["name"], f"{entry['role'] or '-'} {entry['ratio']:.2f}x", size]
        text_w = max(math.ceil(probe.textlength(line, font=font)) for line in lines)
        reach = math.ceil(max(anchor_x, pixels.shape[1] - anchor_x))
        items.append({"pixels": pixels, "ground": clip["body"].ground, "anchor_x": anchor_x, "lines": lines,
                      "slot": max(2 * reach, text_w) + gap})
    slots = sum(item["slot"] for item in items)
    above = max(*(item["ground"] for item in items), math.ceil(reference_height) + 2)
    below = max(item["pixels"].shape[0] - item["ground"] for item in items)
    label_top = margin + above + below + 4
    strip1_h = label_top + 3 * line_h + margin
    strip3_h = margin + 3 * (above + below) + margin
    canvas = np.empty((strip1_h + strip3_h, 2 * margin + 3 * slots, 3), np.float32)
    canvas[...] = BACKGROUND
    for factor, top in ((1, 0), (3, strip1_h)):
        ground_y = top + margin + above * factor
        canvas[ground_y, margin:margin + slots * factor] = GROUND_COLOUR
        canvas[ground_y - round(reference_height * factor), margin:margin + slots * factor:4] = REFERENCE_COLOUR
        x = margin
        for item in items:
            centre = x + item["slot"] * factor / 2
            composite(canvas, zoom(item["pixels"], factor), round(centre - item["anchor_x"] * factor),
                      ground_y - item["ground"] * factor)
            x += item["slot"] * factor
    picture = Image.fromarray(rgb8(canvas))
    draw = ImageDraw.Draw(picture)
    x = margin
    for item in items:
        for row, line in enumerate(item["lines"]):
            width = probe.textlength(line, font=font)
            draw.text((x + (item["slot"] - width) / 2, label_top + row * line_h), line, fill=TEXT_COLOUR, font=font)
        x += item["slot"]
    return np.asarray(picture, np.uint8)


def lineup(set_specs: Sequence[SetSpec], out: StrPath, *, rules: str = DEFAULT_RULES, reference_role: str = "hero",
           area_roles: Sequence[str] = DEFAULT_AREA_ROLES, exact: float = EXACT_TOLERANCE,
           about: float = ABOUT_TOLERANCE, report: StrPath | None = None) -> dict[str, Any]:
    """检查阵容的体型规则，写出阵容图 PNG（1 倍和 3 倍）和它的 JSON 报告（都必须是新文件）。

    ``set_specs`` 每项是 ``[ROLE=]DIR`` 字符串（或路径）或 ``(role, dir)``。参照是第一个角色为
    ``reference_role`` 的成员。
    身高规则比较休息姿势身高；``area_roles``（精灵）比较 sqrt(不透明面积)。``report`` 默认是 ``out`` 换成 .json。
    规则不过时照样写出图和报告，返回的摘要里 ``status`` 是 ``fail``、``failed`` 列出哪几项。"""
    out_path = Path(out)
    if out_path.suffix.lower() != ".png":
        raise FinishError(f"--out must be a .png file, got {out_path.name}")
    final_png = refuse_existing(out_path)
    final_json = refuse_existing(report) if report else refuse_existing(final_png.with_suffix(".json"))
    parsed = parse_rules(rules)
    by_role = {rule["role"]: rule for rule in parsed}
    area_set = {str(role).lower() for role in area_roles}
    if not 0 <= exact < 1 or not 0 <= about < 1:
        raise FinishError("tolerances must be 0 <= t < 1")
    sets = []
    for spec in set_specs:
        role, folder = (spec[0], Path(spec[1])) if isinstance(spec, tuple) else _set_spec(os.fspath(spec))
        sets.append(load_set(None if role is None else str(role).lower(), folder))
    if not sets:
        raise FinishError("lineup needs at least one set")
    names: dict[str, int] = {}
    for entry in sets:
        base_name = entry["name"]
        names[base_name] = names.get(base_name, 0) + 1
        if names[base_name] > 1:
            entry["name"] = f"{base_name}-{names[base_name]}"
    reference = next((entry for entry in sets if entry["role"] == reference_role.lower()), None)
    if reference is None:
        raise FinishError(f"lineup needs a set with role {reference_role} (the reference for the size rules); "
                          f"tag one with {reference_role}=DIR or finish it with --role {reference_role}")
    ref_h, ref_a = reference["heightPx"], reference["areaPx"]
    base = final_json.parent
    checks: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for entry in sets:
        metric = "area" if entry["role"] in area_set else "height"
        ratio = entry["heightPx"] / ref_h if metric == "height" else math.sqrt(entry["areaPx"] / ref_a)
        entry["metric"], entry["ratio"] = metric, ratio
        rule = by_role.get(entry["role"]) if entry["role"] else None
        extra: dict[str, Any] = {"metric": metric} if rule is not None else {"metric": metric,
                                                                             "note": "no rule for this role"}
        rule_check = qa_check(f"rule:{entry['name']}", round(ratio, 4),
                              None if rule is None else f"{entry['role']}:{_rule_text(rule)}",
                              None if rule is None else rule_holds(rule, ratio, ref_h if metric == "height"
                                                                   else math.sqrt(ref_a), exact=exact, about=about),
                              **extra)
        checks.append(rule_check)
        if len(entry["clips"]) > 1:
            spread = entry["heightSpread"]
            checks.append(qa_check(f"one-height:{entry['name']}", spread, SET_HEIGHT_TOLERANCE,
                                   spread <= SET_HEIGHT_TOLERANCE, warn=True,
                                   note="rest-pose body heights of one character's clips, output px"))
        clip_rows = []
        for clip in entry["clips"]:
            if clip["finish"] is not None:
                inputs.append(core_files.file_ref(clip["finish"], base))
            inputs.append({"path": core_files.manifest_path(clip["frame"], base), "sha256": clip["frameSha256"]})
            clip_rows.append({"name": clip["name"], "mode": clip["mode"], "heightPx": clip["heightPx"],
                              "areaPx": clip["areaPx"], "measuredHeightPx": clip["body"].height,
                              "measuredAreaPx": clip["body"].area,
                              "restFrame": core_files.manifest_path(clip["frame"], base)})
        rows.append({"name": entry["name"], "role": entry["role"],
                     "folder": core_files.manifest_path(entry["folder"], base),
                     "metric": metric, "ratio": round(ratio, 6), "rule": None if rule is None else _rule_text(rule),
                     "status": rule_check["status"], "heightPx": entry["heightPx"], "areaPx": entry["areaPx"],
                     "heightSpread": entry["heightSpread"], "clips": clip_rows})
    picture = render_lineup(sets, ref_h)
    stage = stage_dir(final_png)
    try:
        raster.save_png(picture, stage / final_png.name)
        png_ref = {"path": core_files.manifest_path(final_png, base),
                   "sha256": core_files.sha256_file(stage / final_png.name),
                   "bytes": (stage / final_png.name).stat().st_size}
        qa = qa_envelope(checks, METHOD, NOT_PROVEN, inputs, [png_ref], passed="pass")
        document = {"schema": LINEUP_SCHEMA, "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
                    "image": png_ref["path"], "scales": [1, 3],
                    "reference": {"set": reference["name"], "role": reference["role"], "heightPx": ref_h,
                                  "areaPx": ref_a},
                    "rules": [dict(rule, metric="area" if rule["role"] in area_set else "height") for rule in parsed],
                    "tolerances": {"exact": exact, "about": about}, "sets": rows, "qa": qa}
        core_files.write_json(stage / final_json.name, document)
        publish_files([(stage / final_png.name, final_png), (stage / final_json.name, final_json)])
    finally:
        remove_stage(stage)
    return {"status": qa["status"], "output": str(final_png), "metadata": str(final_json), "sets": len(sets),
            "reference": reference["name"],
            "failed": [{"set": row["name"], "role": row["role"], "metric": row["metric"],
                        "ratio": round(row["ratio"], 4), "rule": row["rule"]}
                       for row in rows if row["status"] == "fail"],
            "warnings": [item["id"] for item in checks if item["status"] == "warn"],
            "ratios": {row["name"]: round(row["ratio"], 4) for row in rows}}
