"""审阅帧：离线、不改源文件的帧审阅页、候选区间分类和按区间导出。

- `review`：生成本地 HTML 审阅页（review.json + index.html + 缩略图），列出"重复出现"的候选区间。
- `select`：用 loop（挑循环）的周期分析给候选区间分类（valid-1-cycle、valid-2-cycle、valid-cycle，或
  rejected 并写明原因），推荐一段写成 v2 帧选择（selection.json + candidates.json）。
- `cut` / `cut_selection` / `cut_file`：按 v1 区间或 v2 选择逐字节导出帧（定格、重排的顺序照选择播放）。

候选区间只是"画面重复出现"的诊断，从不自动认定为合格的步态循环。不插值、不逐帧归一化、不生成、不联网。

上游：video2dsprite/scripts/animation_review.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from galley.anim import loop as gait_loop
from galley.core import files
from galley.image import raster

type Json = dict[str, Any]
type Array = npt.NDArray[Any]

SELECTION_V1 = gait_loop.SELECTION_V1


def sources(directory: Path) -> list[Path]:
    """目录里按文件名排序的 PNG 帧（1..600 张，静态 RGBA，同一画布，每张不超过 1600 万像素）。"""
    paths = sorted(directory.glob("*.png"))
    if not paths or len(paths) > 600:
        raise ValueError("expected 1..600 lexically ordered PNG frames")
    size = None
    for path in paths:
        with Image.open(path) as im:
            if im.format != "PNG" or im.mode != "RGBA" or getattr(im, "n_frames", 1) != 1:
                raise ValueError("frames must be still RGBA PNGs")
            size = size or im.size
            if im.size != size:
                raise ValueError("frames require a common source canvas")
            if im.width * im.height > 16_000_000:
                raise ValueError("frame exceeds 16 million pixels")
    return paths


def signature(path: Path) -> str:
    """文件字节的 SHA-256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(paths: list[Path]) -> tuple[Array, list[tuple[int, int, int, int] | None], list[str]]:
    """每帧缩到 64 px 的预乘 RGBA、透明度外框和"可见内容"的哈希（透明处的 RGB 不算）。"""
    arrays: list[Array] = []
    bounds: list[tuple[int, int, int, int] | None] = []
    hashes: list[str] = []
    for path in paths:
        with Image.open(path) as im:
            bounds.append(im.getchannel("A").getbbox())
            small = im.copy()
            small.thumbnail((64, 64), Image.Resampling.LANCZOS)
            a = np.asarray(small, dtype=np.float32) / 255
            a[..., :3] *= a[..., 3:4]
            arrays.append(a)
            # Invisible RGB cannot make an otherwise identical frame unique.
            full = np.array(im)
            full[full[..., 3] == 0, :3] = 0
            hashes.append(hashlib.sha256(full.tobytes()).hexdigest())
    return np.stack(arrays), bounds, hashes


def candidates(values: Array, minimum: int, maximum: int, limit: int = 8) -> list[Json]:
    """给"画面重复出现"的局部窗口排序，留下不同长度的几个给人看。

    要有第二个完整窗口作为重复的证据。半个步态或身份在变的画面也可能重复，所以这里故意不认定真正的周期。
    """
    if minimum < 2 or maximum < minimum:
        raise ValueError("cycle bounds require 2 <= minimum <= maximum")
    count = len(values)
    axes = tuple(range(1, values.ndim))
    adjacent = np.abs(np.diff(values, axis=0)).mean(axis=axes)
    ranked: list[Json] = []
    for length in range(minimum, min(maximum, count // 2) + 1):
        repeat = np.abs(values[length:] - values[:-length]).mean(axis=axes)
        for start in range(count - 2 * length + 1):
            typical = float(np.median(adjacent[start:start + length - 1]))
            if typical < 1e-6:
                continue  # a static hold is not evidence of a moving cycle
            end = start + length
            seam_step = values[start] - values[end - 1]
            seam = float(np.abs(seam_step).mean())
            repeat_error = float(repeat[start:end].mean())
            if repeat_error >= typical:
                continue  # recurrence must improve on ordinary adjacent change
            near_steps = ((values[start + 1] - values[start]) +
                          (values[end - 1] - values[end - 2])) / 2
            turn = float(np.abs(seam_step - near_steps).mean())
            score = repeat_error / typical + .25 * abs(seam / typical - 1) + .1 * turn / typical
            ranked.append({"start": start, "endExclusive": end, "frameCount": length,
                           "recurrenceMAE": round(repeat_error, 7),
                           "seamMAE": round(seam, 7), "adjacentMedianMAE": round(typical, 7),
                           "recurrenceToMedianRatio": round(repeat_error / typical, 3),
                           "seamToMedianRatio": round(seam / typical, 3),
                           "rankingScore": round(score, 5)})
    ranked.sort(key=lambda item: item["rankingScore"])
    selected: list[Json] = []
    for item in ranked:
        # Show alternative durations, not eight near-identical starts of one cut.
        if any(abs(item["frameCount"] - other["frameCount"]) <= 1 for other in selected):
            continue
        selected.append(item)
        if len(selected) == limit:
            break
    return selected


HTML = Path(__file__).with_name("review_page.html").read_text(encoding="utf-8")
"""审阅页的模板，``__DATA__`` 换成 review.json 的内容（上游内嵌在脚本里的那段 HTML，原样搬出）。"""


def review(directory: Path, out: Path, fps: float, minimum: int = 6, maximum: int = 48,
           preview_size: int = 192) -> Json:
    """生成审阅页：在新目录 ``out`` 写 review.json、index.html（本地打开即可播放、拖选区间、存 v1 选择）和
    frames/ 下的缩略图（长边 ``preview_size``）。候选区间长度在 [minimum, maximum] 帧之间。返回 review.json 的内容。
    源帧在过程中被改动、输出目录已存在时抛 ValueError，什么都不写。"""
    if not math.isfinite(fps) or fps <= 0 or fps > 240 or not 32 <= preview_size <= 512:
        raise ValueError("fps must be in (0,240], preview size in 32..512")
    if out.exists():
        raise ValueError("output directory already exists")
    paths = sources(directory)
    source_hashes = [signature(path) for path in paths]
    values, bounds, hashes = features(paths)
    proposed = candidates(values, minimum, maximum)
    adjacent = np.abs(np.diff(values, axis=0)).mean(axis=tuple(range(1, values.ndim)))
    with Image.open(paths[0]) as im:
        size = list(im.size)
    # Paths are relative to the review folder, or only the name across drives (files.manifest_path; the
    # sha256 values are the binding). The reviewer page saves selections with the bare folder name: a
    # downloaded file has no known location, and cut checks the hashes (r2-conventions finding 5).
    duplicates = [i + 1 for i in range(len(hashes) - 1) if hashes[i] == hashes[i + 1]]
    largest = [{"from": int(i), "to": int(i + 1), "MAE": round(float(adjacent[i]), 7)}
               for i in np.argsort(adjacent)[-8:][::-1]]
    report: Json = {"schema": "forge-animation-review/v1", "status": "needs-visual-review",
              "sourceDirectory": files.manifest_path(directory, out),
              "sourceDirectoryName": directory.resolve().name, "sourceSize": size,
              "fps": fps, "previewMaxSide": preview_size, "candidates": proposed,
              "diagnostics": {"frameCount": len(paths), "durationSeconds": len(paths) / fps,
                              "uniqueVisibleFrames": len(set(hashes)),
                              "blankFrames": [i for i, b in enumerate(bounds) if b is None],
                              "adjacentExactDuplicates": duplicates,
                              "largestSteps": largest,
                              "candidateGate": ("recurrenceMAE < adjacentMedianMAE; heuristic improvement over "
                                                "ordinary frame-to-frame change, not loop approval"),
                              "limits": ("Recurrence is not gait/contact/identity validation. Candidate lengths may "
                                         "be partial or multiple cycles. No interpolation or registration repair "
                                         "applied.")},
              "frames": [{"source": files.manifest_path(p, out), "sha256": source_hashes[i], "bounds": bounds[i],
                          "preview": f"frames/frame-{i:04d}.png"} for i, p in enumerate(paths)]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".review-", dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        (stage / "frames").mkdir(parents=True)
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                im.thumbnail((preview_size, preview_size), Image.Resampling.LANCZOS)
                # Straight alpha with RGB zeroed under alpha 0 (Appendix D): LANCZOS ringing leaves colour there.
                raster.save_png(im, stage / report["frames"][i]["preview"])
        if [signature(path) for path in paths] != source_hashes:
            raise ValueError("source frames changed during review; no review published")
        (stage / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        inline = json.dumps(report).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        (stage / "index.html").write_text(HTML.replace("__DATA__", inline), encoding="utf-8")
        stage.rename(out)
    return report


def cut(directory: Path, out: Path, start: int, end: int, fps: float, expected: list[str] | None = None) -> Json:
    """按 v1 区间 [start, end) 逐字节导出帧到新目录 ``out``（frame-0000.png……加 selection.json，
    forge-frame-cut/v1）。给了 ``expected`` 时逐帧核对 SHA-256。返回写下的 selection.json 内容。"""
    if out.exists():
        raise ValueError("output directory already exists")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 240:
        raise ValueError("positive finite fps <=240 required")
    if type(start) is not int or type(end) is not int:
        raise ValueError("start and end must be integers, not booleans or fractional values")
    if expected is not None and (
        not isinstance(expected, list) or len(expected) != end - start or
        any(not isinstance(digest, str) or len(digest) != 64 or
            any(c not in "0123456789abcdef" for c in digest) for digest in expected)
    ):
        raise ValueError("selection hashes must be one lowercase SHA-256 string per selected frame")
    paths = sources(directory)
    if not 0 <= start < end <= len(paths):
        raise ValueError("expected 0 <= start < end <= frame count")
    paths = paths[start:end]
    digests = [signature(p) for p in paths]
    if expected is not None and expected != digests:
        raise ValueError("selection hashes no longer match source frames")
    result = {"schema": "forge-frame-cut/v1", "sourceDirectory": files.manifest_path(directory, out),
              "start": start, "endExclusive": end, "fps": fps, "durationSeconds": len(paths)/fps,
              "status": "selected-needs-visual-review", "sourceHashes": digests,
              "transforms": "none; byte-preserved shared canvases"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cut-", dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for i, path in enumerate(paths):
            copied = stage / f"frame-{i:04d}.png"
            shutil.copyfile(path, copied)
            if signature(copied) != digests[i]:
                raise ValueError("source frames changed during copy; no cut published")
        (stage / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        stage.rename(out)
    return result


CLASS_ORDER = ("valid-1-cycle", "valid-2-cycle", "valid-cycle", "rejected")
ENTRY_METRICS = ("seconds", "files", "covers", "strides", "phase_error_frames_local", "context_repeat_ratio",
                 "wrap_ratio", "root_drift_pct_body", "step_asymmetry", "closure_steps", "amplitude_steps", "score")


def _entry(window: Json, source: str, recurrence: Json | None = None) -> Json:
    verdict = window["classification"]
    entry = {"start": window["start"], "endExclusive": window["endExclusive"], "frameCount": window["frames"],
             "class": verdict["class"], "reasons": verdict["reasons"], "notes": verdict["notes"], "source": source,
             "metrics": {key: window[key] for key in ENTRY_METRICS if key in window}}
    if recurrence is not None:
        entry["recurrence"] = {key: recurrence[key] for key in ("recurrenceToMedianRatio", "seamToMedianRatio",
                                                                "rankingScore")}
    return entry


def _rank(entry: Json) -> tuple[int, float, int]:
    """Valid classes first, then the lower (better) seam or closure score."""
    score = entry["metrics"].get("score")
    return CLASS_ORDER.index(entry["class"]), math.inf if score is None else score, entry["start"]


def select(directory: Path, out: Path, fps: Any, kind: str = "gait", state: str = "run", minimum: int = 6,
           maximum: int = 48, limit: int = 8) -> Json:
    """给重复候选区间和 loop 挑出的最佳窗口分类，推荐一段写成 v2 帧选择。

    每个候选变成 valid-1-cycle / valid-2-cycle（步态）、valid-cycle（待机、悬浮），或 rejected 并列出全部原因
    （含不可用帧、半步或不完整的步幅、接缝、回绕、超出不漂移的范围）。新目录 ``out`` 里 selection.json 是推荐的
    循环，candidates.json 是分好类的列表。``fps`` 是源帧率。没有任何有效窗口时抛 ValueError，什么都不写。

    返回 {"output", "selection", "metadata", "status", "recommended", "recommendation", "counts"}
    （recommended 和 recommendation 都是 [start, endExclusive]）。
    """
    if out.exists():
        raise ValueError("output directory already exists")
    if not 1 <= limit <= 32:
        raise ValueError("--limit must be in 1..32")
    paths = sources(directory)
    values, _, _ = features(paths)
    proposed = candidates(values, minimum, maximum, limit)
    analysis = gait_loop.analyse(directory, fps, kind, state)
    entries = [_entry(gait_loop.classify_window(analysis, c["start"], c["endExclusive"]), "recurrence", c)
               for c in proposed]
    seen = {(e["start"], e["endExclusive"]) for e in entries}
    rec: Json | None = None
    failure = ""
    try:
        rec = gait_loop.recommend(analysis)
    except ValueError as error:
        failure = str(error)
    if rec is not None:
        for windows in rec["candidates"].values():
            for window in windows:
                if (window["start"], window["endExclusive"]) not in seen:
                    seen.add((window["start"], window["endExclusive"]))
                    entries.append(_entry(window, "gait_loop"))
        window, policy = rec["window"], rec["policy"]
    else:
        valid = [e for e in entries if e["class"] != "rejected"]
        if not valid:
            reasons = "; ".join(f"{e['start']}:{e['endExclusive']} {e['reasons'][0]}" for e in entries[:4])
            raise ValueError(f"no valid loop ({failure})" + (f"; candidates rejected: {reasons}" if reasons else ""))
        best = min(valid, key=_rank)
        window, policy = gait_loop.classify_window(analysis, best["start"], best["endExclusive"]), "cycle"
    entries.sort(key=_rank)
    indices = gait_loop.kept_indices(analysis, window["start"], window["endExclusive"])
    durations = gait_loop.kept_durations(window["start"], window["endExclusive"], indices, analysis.clip.fps)
    seam = gait_loop.sequence_seam(analysis.clip, indices + indices[-2:0:-1] if policy == "pingpong" else indices)
    if [signature(path) for path in paths] != analysis.clip.hashes:
        raise ValueError("source frames changed during select; nothing published")
    counts = {name: sum(e["class"] == name for e in entries) for name in CLASS_ORDER}
    review_text = (gait_loop.REVIEW_FIRST + " Candidates are classified by pixel evidence; "
                   "rejected ones say why. Confirm the chosen loop visually.")
    with files.staged_output(out) as stage:
        selection = gait_loop.build_selection(
            analysis.clip, stage, indices, durations, policy=policy, kind=kind, review=review_text,
            window=(window["start"], window["endExclusive"]),
            method=f"animation_review select ({kind}): recurrence candidates classified by gait_loop",
            extra={"cycles": window.get("strides", 1), "seam": seam})
        report = {"schema": "forge-animation-select/v1", "status": "needs-visual-review",
                  "sourceDirectory": gait_loop.directory_ref(directory, stage),
                  "fps": gait_loop.fps_text(analysis.clip.fps), "kind": kind,
                  "period": ({key: analysis.period[key] for key in ("T_frames", "S_frames", "verdict", "why")}
                             if analysis.period else None),
                  "unusableFrames": analysis.unusable,
                  "usableRange": {key: analysis.usable[key] for key in ("start", "endExclusive", "reason")},
                  "recommendation": {"start": window["start"], "endExclusive": window["endExclusive"],
                                     "policy": policy, "sourceIndices": indices,
                                     "confidence": rec["confidence"] if rec else None},
                  "counts": counts, "candidates": entries,
                  "candidateSearch": {"minCycle": minimum, "maxCycle": maximum, "limit": limit,
                                      "gate": "recurrenceMAE < adjacentMedianMAE (review helper), then gait_loop "
                                              "classification"}}
        gait_loop.write_selection_files(stage, {"selection.json": selection})
        report["qa"] = gait_loop.qa_envelope(
            "needs-visual-review", selection["method"],
            [{"id": "valid-loop", "status": "pass", "value": [window["start"], window["endExclusive"]]},
             {"id": "rejected-candidates-explained", "status": "pass",
              "value": sum(bool(e["reasons"]) for e in entries if e["class"] == "rejected"),
              "threshold": counts["rejected"]},
             {"id": "visual-review", "status": "needs-visual-review", "value": None}],
            gait_loop.frame_refs(analysis.clip, stage, range(analysis.clip.count)),
            [gait_loop.file_ref(stage / "selection.json", stage)],
            tool={"name": "animation_review select", "version": gait_loop.GAIT_LOOP_VERSION})
        gait_loop.write_selection_files(stage, {"candidates.json": report})
    chosen = [window["start"], window["endExclusive"]]
    return {"output": str(Path(out).resolve()), "selection": str((Path(out) / "selection.json").resolve()),
            "metadata": str((Path(out) / "candidates.json").resolve()), "status": gait_loop.SELECTED_STATUS,
            "recommended": chosen, "recommendation": chosen, "counts": counts}


def cut_selection(directory: Path, out: Path, selection_path: Path) -> Json:
    """按 forge-frame-selection/v2 逐字节导出：帧按播放顺序排（定格和倒放重复同样的字节），再加一份改成以导出
    目录为源的 selection.json（可以再导出一次）。返回这份 selection.json 的内容。"""
    if out.exists():
        raise ValueError("output directory already exists")
    selection = gait_loop.read_selection(selection_path)
    if selection["schema"] != gait_loop.SELECTION_V2:
        raise ValueError("cut_selection reads forge-frame-selection/v2")
    paths = sources(directory)
    gait_loop.verify_selection(selection, selection_path, directory)
    indices, durations, raw = selection["indices"], selection["durations"], selection["raw"]
    digests = {index: selection["hashes"][index - selection["start"]] for index in set(indices)}
    with files.staged_output(out) as stage:
        names = []
        for position, index in enumerate(indices):
            copied = stage / f"frame-{position:04d}.png"
            shutil.copyfile(paths[index], copied)
            if signature(copied) != digests[index]:
                raise ValueError("source frames changed during copy; no cut published")
            names.append(copied.name)
        rebased = {**raw, "sourceDirectory": ".", "sourceHashes": [digests[i] for i in indices], "sourceFiles": names,
                   "start": 0, "endExclusive": len(indices), "sourceIndices": list(range(len(indices))),
                   "durations_ms": durations, "fps": raster.rational_fps(len(indices), sum(durations)),
                   "status": gait_loop.SELECTED_STATUS,
                   "method": f"animation_review cut (byte-preserved, played order) of: {raw['method']}",
                   "origin": {"sourceDirectory": gait_loop.directory_ref(directory, out),
                              "start": selection["start"], "endExclusive": selection["endExclusive"],
                              "sourceIndices": indices, "selection": gait_loop.file_ref(selection_path, out),
                              "transforms": "none; byte-preserved shared canvases"}}
        gait_loop.write_selection_files(stage, {"selection.json": rebased})
    return rebased


def cut_file(directory: Path, out: Path, selection_path: Path) -> Json:
    """按一份选择文件导出：v2 交给 `cut_selection`，v1（审阅页存下的或旧的绝对路径文件）核对目录和哈希后
    交给 `cut`。返回写进 ``out/selection.json`` 的文档。"""
    data = files.read_json(selection_path, strict=True)  # UTF-8 with or without a BOM (D28)
    if not isinstance(data, dict):
        raise ValueError("selection must be a JSON object")
    if data.get("schema") == gait_loop.SELECTION_V2:
        return cut_selection(directory, out, selection_path)
    if not isinstance(data.get("sourceDirectory"), str) or not data["sourceDirectory"].strip():
        raise ValueError("selection sourceDirectory must be a nonempty path string")
    # Old v1 files hold an absolute path; new ones a path relative to the selection file or only
    # the folder name (the reviewer page), bound by the source hashes (gait_loop.resolve_directory).
    if data.get("schema") != SELECTION_V1 or not gait_loop.resolve_directory(
            data["sourceDirectory"], selection_path, directory):
        raise ValueError("selection schema/source directory mismatch")
    expected = data.get("sourceHashes")
    if not isinstance(expected, list):
        raise ValueError("selection sourceHashes must be an array; hash validation cannot be omitted")
    try:
        start, end, fps = data["start"], data["endExclusive"], data["fps"]
    except KeyError as error:
        raise ValueError(f"selection is missing {error.args[0]}") from None
    return cut(directory, out, start, end, fps, expected)
