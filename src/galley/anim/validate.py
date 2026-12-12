"""校验打好的动画包是否符合运行时约定（animation.json 3.0；2.0 只读）。

给包目录、animation.json 文件，或子目录里放着包的上级目录。每个不通过的项都写明规则名：

  schema           animation_v3 JSON Schema（本仓库自带的 galley.anim.schema 校验器；从不跳过）
  paths            任何地方都没有绝对路径或 URL；打包的文件都在包目录里
  files            每个打包文件都在，sha256 和大小与记录一致
  timing           frameCount、sourceIndices、durationsMs、durationSeconds、fps、图集页和 tickExpansion
                   （把不均匀的整 tick 时长展开成重复帧）互相对得上
  anchor           sourceAnchor 在 sourceSize 里面
  impact-hold      impactMs 和 holdMs 在片内（0 <= ms < 时长）
  events           事件时间在片内，含末尾边界（0 <= atMs <= 时长），并且指向那一刻显示的帧（末尾边界指最后一帧）
  loop-flag        loop 是明确的布尔值，并和 loopPolicy 一致
  states           require_states 要求的名字在这批包里都有
  poster           封面是编码尺寸，并等于图集第一帧
  padding-embed    动作边距把没缩放的基础画布按整像素偏移嵌进去
  packed-geometry  打包透明度的两半是逻辑尺寸向右、向下补成偶数：逻辑宽高从不超过 halfWidth、halfHeight
  tiers            手机分档只缩小内容，不放大，最多 60 fps
  static-sprite    static_size/static_anchor 和 sourceSize/sourceAnchor 一致
  ffprobe-dimensions, ffprobe-timestamps, ffprobe-duration (2 ms), ffprobe-packets, vp9-alpha
                   每个视频的容器信息和清单一致（没有 ffprobe 时跳过）
  qa-incomplete, qa-inconsistent, qa-failed, qa-stale, qa-partial, qa-foreign
                   按哈希绑定的 QA：清单的 qa 和 verify-qa.json 写明 method 和 notProven，与各自的检查项一致，
                   并按 sha256 恰好绑定现在的文件
  verify           require_verify：有一份对应这个 animation.json 的 verify-qa.json
  review           require_review：reviewStatus 是 accepted 或 accept_with_mask

``check`` 给出全部结果（不抛异常）；``validate`` 有不通过的项时抛 ValidationFailed，全部通过才写报告（QA
信封），返回摘要。

上游：video2dsprite/scripts/validate_animation.py（agent-sprite-forge 0.7.0）。
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypeGuard

import numpy as np

from galley.anim import export, video
from galley.anim import schema as anim_schema
from galley.core import files
from galley.image import raster

VALIDATOR_VERSION = raster.UPSTREAM_VERSION  # QA envelopes record the package version (D29)
VALIDATION_SCHEMA = "video2dsprite.validation.v1"
SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
RULES = ("schema", "paths", "files", "timing", "anchor", "impact-hold", "events", "loop-flag", "states", "poster",
         "padding-embed", "packed-geometry", "tiers", "static-sprite", "ffprobe-dimensions", "ffprobe-timestamps",
         "ffprobe-duration", "ffprobe-packets", "vp9-alpha", "qa-incomplete", "qa-inconsistent", "qa-failed",
         "qa-stale", "qa-partial", "qa-foreign", "verify", "review")
FFPROBE_RULES = ("ffprobe-dimensions", "ffprobe-timestamps", "ffprobe-duration", "ffprobe-packets", "vp9-alpha")
DURATION_TOLERANCE_MS = 2.0
ANCHOR_TOLERANCE_PX = 0.01
QA_STATUSES = ("pass", "fail", "warn", "needs-visual-review")
QA_CHECK_STATUSES = (*QA_STATUSES, "skipped")
QA_KEYS = ("status", "method", "notProven", "checks", "inputs", "outputs", "tool")
_ABSOLUTE = re.compile(r"(?:[A-Za-z]:[\\/]|[\\/]|[A-Za-z][A-Za-z0-9+.-]*://)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class Finding(NamedTuple):
    """One rule outcome for one package (``status`` fail or skipped)."""
    rule: str
    package: str
    message: str
    status: str = "fail"


class Options(NamedTuple):
    """校验选项。用 ``Options.create`` 可以从文字或静态精灵图构造。"""
    require_states: tuple[str, ...] = ()
    static_size: tuple[int, int] | None = None
    static_anchor: tuple[float, float] | None = None
    require_verify: bool = False
    require_review: bool = False

    @classmethod
    def create(cls, *, require_states: str | Sequence[str] = (), static_sprite: str | os.PathLike[str] | None = None,
               static_size: str | Sequence[int] | None = None, static_anchor: str | Sequence[float] | None = None,
               require_verify: bool = False, require_review: bool = False) -> Options:
        """``require_states`` 可以写成逗号分隔的文字（``"idle,walk"``）；静态精灵的画布取 ``static_sprite``
        这张 PNG 的尺寸或 ``static_size``（二选一），必须和 ``static_anchor`` 一起给。"""
        if static_sprite and static_size:
            raise ValueError("use static_sprite or static_size, not both")
        size: tuple[int, int] | None = None
        if static_sprite:
            width, height = raster.load_rgba(static_sprite)[0].size
            size = (int(width), int(height))
        elif static_size:
            size = export.int_pair(static_size, "static_size")
        if (size is None) != (static_anchor is None):
            raise ValueError("static_anchor goes with static_sprite or static_size")
        names = require_states.split(",") if isinstance(require_states, str) else list(require_states)
        return cls(tuple(s.strip() for s in names if s.strip()), size,
                   None if static_anchor is None else export.float_pair(static_anchor, "static_anchor"),
                   require_verify, require_review)


DEFAULT_OPTIONS = Options()


def _have_ffprobe() -> bool:
    try:
        video.ffprobe_path()
    except video.ForgeAVError:
        return False
    return True


# --------------------------------------------------------------------------- discovery

def discover(paths: Sequence[Path]) -> list[Path]:
    """animation.json files named by ``paths``: files, package folders or folders of packages."""
    found: list[Path] = []
    for path in paths:
        if path.is_file():
            found.append(path)
        elif (path / export.MANIFEST_FILE).is_file():
            found.append(path / export.MANIFEST_FILE)
        elif path.is_dir():
            children = sorted(path.glob(f"*/{export.MANIFEST_FILE}"))
            if not children:
                raise ValueError(f"no animation.json in {path.name} or its subfolders")
            found += children
        else:
            raise ValueError(f"not found: {path.name}")
    return list(dict.fromkeys(p.resolve() for p in found))


# --------------------------------------------------------------------------- helpers

def _strings(value: Any, pointer: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield pointer or "/", value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(item, f"{pointer}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{pointer}/{index}")


def _package_path(text: Any) -> str | None:
    """What is wrong with a packaged file name, or None for a plain relative path inside the package."""
    if not isinstance(text, str) or not text:
        return "is not a file name"
    if _ABSOLUTE.match(text) or "\\" in text:
        return "is an absolute or non-POSIX path"
    if ".." in text.split("/"):
        return "leaves the package folder"
    return None


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _durations(manifest: Mapping[str, Any]) -> list[int] | None:
    durations = manifest.get("durationsMs")
    if isinstance(durations, list) and durations and all(_whole(d) and d >= 1 for d in durations):
        return durations
    return None


def _duration_ms(manifest: Mapping[str, Any]) -> float | None:
    durations = _durations(manifest)
    if durations is not None:
        return float(sum(durations))
    seconds = manifest.get("durationSeconds")
    return seconds * 1000 if _number(seconds) else None


def _ms(total: float | None) -> str:
    return "unknown-length" if total is None else f"{total:g} ms"


def _frame_at(durations: Sequence[int], at_ms: int) -> int:
    edges = np.cumsum([0, *durations[:-1]])
    return int(np.searchsorted(edges, at_ms, side="right") - 1)


def _label(path: Path) -> str:
    try:
        name = files.read_json(path).get("name")
    except (OSError, ValueError, AttributeError):
        name = None
    return str(name) if isinstance(name, str) and name else path.parent.name


class _SchemaCheck(NamedTuple):
    """animation_v3 errors from the vendored schemas through forge_schema (D31): no optional dependency,
    so the schema rule always runs."""
    schemas: Any

    def iter_errors(self, manifest: Any) -> list[str]:
        return list(self.schemas.contract_errors(manifest, "video", "animation_v3"))


def schema_validator() -> _SchemaCheck:
    """The animation_v3 check of the skill's vendored references/schemas (forge_schema evaluator)."""
    return _SchemaCheck(anim_schema.schema_set(SCHEMA_DIR))


def qa_errors(qa: Any, *, expected_outputs: Mapping[str, str], current: Mapping[str, str | None],
              expected_inputs: Mapping[str, str] | None = None,
              accept: Sequence[str] = ("pass", "warn", "needs-visual-review")) -> list[tuple[str, str]]:
    """Hash-bound QA rules for one QA envelope, as (rule, message) pairs.

    ``expected_outputs`` maps every file the QA must cover to its manifest sha256, ``current``
    to the sha256 of its bytes now (None when missing). The envelope must state method,
    notProven, checks, inputs, outputs and tool (qa-incomplete), keep a pass free of failed
    checks (qa-inconsistent), have a status in ``accept`` (qa-failed) and bind exactly the
    expected files with their current hashes (qa-partial, qa-foreign, qa-stale). Every
    ``expected_inputs`` entry must also be among its inputs with that sha256.
    """
    if not isinstance(qa, Mapping):
        return [("qa-incomplete", "QA is not an object")]
    errors: list[tuple[str, str]] = []
    missing = [key for key in QA_KEYS if key not in qa]
    if missing:
        errors.append(("qa-incomplete", f"QA lacks {', '.join(missing)}"))
    if "method" in qa and not (isinstance(qa["method"], str) and qa["method"].strip()):
        errors.append(("qa-incomplete", "QA method must say how the files were judged"))
    if "notProven" in qa and not (isinstance(qa["notProven"], list) and qa["notProven"]
                                  and all(isinstance(t, str) and t.strip() for t in qa["notProven"])):
        errors.append(("qa-incomplete", "QA notProven must list what the checks do not prove"))
    tool = qa.get("tool")
    if "tool" in qa and not (isinstance(tool, Mapping)
                             and all(isinstance(tool.get(k), str) and tool[k] for k in ("name", "version"))):
        errors.append(("qa-incomplete", "QA tool must give a name and a version"))
    for key in ("inputs", "outputs"):
        if key in qa and not (isinstance(qa[key], list) and all(
                isinstance(r, Mapping) and isinstance(r.get("path"), str)
                and isinstance(r.get("sha256"), str) and _SHA256.fullmatch(r["sha256"]) for r in qa[key])):
            errors.append(("qa-incomplete", f"QA {key} must be fileRefs {{path, sha256}}"))
    checks = qa.get("checks")
    if "checks" in qa and not (isinstance(checks, list) and all(
            isinstance(c, Mapping) and isinstance(c.get("id"), str) and c.get("status") in QA_CHECK_STATUSES
            for c in checks)):
        errors.append(("qa-inconsistent", "QA checks must be {id, status} records with a known status"))
        checks = []
    status = qa.get("status")
    if "status" in qa:
        if status not in QA_STATUSES:
            errors.append(("qa-inconsistent", f"QA status {status!r} is not a QA status"))
        elif status == "pass" and any(c.get("status") == "fail" for c in checks or []):
            errors.append(("qa-inconsistent", "QA status is pass but a check failed"))
        elif status not in accept:
            errors.append(("qa-failed", f"QA status is {status}"))
    outputs: dict[str, str] = {}
    raw_outputs = qa.get("outputs")
    for record in raw_outputs if isinstance(raw_outputs, list) else []:
        if isinstance(record, Mapping) and isinstance(record.get("path"), str):
            if record["path"] in outputs:
                errors.append(("qa-foreign", f"QA lists {record['path']} twice"))
            outputs[record["path"]] = str(record.get("sha256"))
    for name, sha in expected_outputs.items():
        if name not in outputs:
            errors.append(("qa-partial", f"QA does not cover {name}"))
        elif outputs[name] != sha or outputs[name] != current.get(name):
            errors.append(("qa-stale", f"QA judged other bytes of {name} (its sha256 differs from the file now)"))
    for name in outputs:
        if name not in expected_outputs:
            errors.append(("qa-foreign", f"QA covers {name}, which this package does not ship"))
    if expected_inputs:
        inputs = {r.get("path"): r.get("sha256") for r in qa.get("inputs") or [] if isinstance(r, Mapping)}
        for name, sha in expected_inputs.items():
            if name not in inputs:
                errors.append(("qa-partial", f"QA does not bind its input {name}"))
            elif inputs[name] != sha:
                errors.append(("qa-stale", f"QA was made for another {name} (its sha256 differs)"))
    return errors


# --------------------------------------------------------------------------- per-package rules

class _Context:
    """One package being validated: its folder, manifest and findings."""

    def __init__(self, manifest_path: Path, manifest: dict[str, Any]) -> None:
        self.path, self.folder, self.manifest = manifest_path, manifest_path.parent, manifest
        self.label = str(manifest.get("name") or manifest_path.parent.name)
        self.v3 = manifest.get("schemaVersion") == "3.0"
        self.findings: list[Finding] = []
        self.unsafe: set[str] = set()
        self._sha: dict[str, str | None] = {}

    def fail(self, rule: str, message: str, status: str = "fail") -> None:
        self.findings.append(Finding(rule, self.label, files.ascii_text(message), status))

    def sha(self, name: str) -> str | None:
        """sha256 of a packaged file now; None when it is missing or its name is unsafe."""
        if name not in self._sha:
            path = self.folder / name
            self._sha[name] = None if name in self.unsafe or not path.is_file() else files.sha256_file(path)
        return self._sha[name]


def _check_schema(ctx: _Context, validator: Any) -> None:
    for error in (validator or schema_validator()).iter_errors(ctx.manifest)[:12]:
        ctx.fail("schema", error)


def _check_paths(ctx: _Context) -> None:
    for pointer, text in _strings(ctx.manifest):
        if _ABSOLUTE.match(text):
            ctx.fail("paths", f"{pointer} holds an absolute path or URL: {text[:60]}")
    named = [(role, record.get("file")) for role, record in export.package_media(ctx.manifest)]
    if "provenanceFile" in ctx.manifest:
        named.append(("provenanceFile", ctx.manifest["provenanceFile"]))
    for role, name in named:
        problem = _package_path(name)
        if problem:
            ctx.unsafe.add(str(name))
            ctx.fail("paths", f"{role} file {str(name)[:60]} {problem}")


def _check_files(ctx: _Context) -> None:
    for role, record in export.package_media(ctx.manifest):
        name = str(record.get("file"))
        if name in ctx.unsafe:
            continue
        path = ctx.folder / name
        if not path.is_file():
            ctx.fail("files", f"{role} file {name} is missing")
        elif ctx.sha(name) != record.get("sha256"):
            ctx.fail("files", f"{role} file {name} changed: its sha256 differs from the manifest")
        elif "bytes" in record and path.stat().st_size != record["bytes"]:
            ctx.fail("files", f"{role} file {name} is {path.stat().st_size} bytes, the manifest says {record['bytes']}")
    provenance = ctx.manifest.get("provenanceFile")
    if isinstance(provenance, str) and provenance not in ctx.unsafe and not (ctx.folder / provenance).is_file():
        ctx.fail("files", f"provenanceFile {provenance} is missing")


def _check_timing(ctx: _Context) -> None:
    m = ctx.manifest
    count = m.get("frameCount")
    if not _whole(count) or count < 1:
        ctx.fail("timing", "frameCount must be a whole number >= 1")
        return
    if ctx.v3:
        indices, durations = m.get("sourceIndices"), _durations(m)
        if not isinstance(indices, list) or len(indices) != count:
            ctx.fail("timing", f"sourceIndices must hold one entry per frame ({count})")
        if durations is None or len(durations) != count:
            ctx.fail("timing", f"durationsMs must hold one whole-millisecond duration per frame ({count})")
        elif _number(m.get("durationSeconds")) and abs(sum(durations) - m["durationSeconds"] * 1000) > 1:
            ctx.fail("timing", f"durationsMs sum to {sum(durations)} ms but durationSeconds is {m['durationSeconds']}")
    try:
        fps = export.manifest_fps(m)
    except ValueError as exc:
        ctx.fail("timing", str(exc))
        fps = None
    if fps is not None and _number(m.get("durationSeconds")) and abs(float(count / fps) - m["durationSeconds"]) > 0.001:
        ctx.fail("timing", f"frameCount / fps is {float(count / fps):.6f} s but durationSeconds is "
                           f"{m['durationSeconds']}")
    pages = (m.get("fallback") or {}).get("pages") or []
    covered = 0
    for page in sorted(pages, key=lambda p: p.get("firstFrame", 0) if isinstance(p, dict) else 0):
        if not (isinstance(page, dict) and page.get("firstFrame") == covered and _whole(page.get("frameCount"))
                and page["frameCount"] >= 1 and _whole(page.get("columns")) and page["columns"] >= 1):
            ctx.fail("timing", "atlas pages must cover the frames contiguously from frame 0")
            return
        covered += page["frameCount"]
    if covered != count:
        ctx.fail("timing", f"atlas pages hold {covered} frames, frameCount is {count}")
    if "tickExpansion" in m:
        _check_tick_expansion(ctx, m["tickExpansion"])


def _check_tick_expansion(ctx: _Context, expansion: Any) -> None:
    """A tickExpansion (engine_export, D21) repeats each authored frame ``ticks`` times at ``rate``: the
    repeats must be exactly sourceIndices and the authored edges must stay within 1 ms of the timeline."""
    m = ctx.manifest
    try:
        ticks, authored = expansion["ticks"], expansion["authoredSourceIndices"]
        authored_ms = expansion["authoredDurationsMs"]
        export.parse_rate(expansion["rate"], "tickExpansion rate", export.MAX_FPS)
        if not (isinstance(ticks, list) and isinstance(authored, list) and isinstance(authored_ms, list)
                and len(ticks) == len(authored) == len(authored_ms) and ticks
                and all(_whole(t) and t >= 1 for t in ticks) and all(_whole(d) and d >= 1 for d in authored_ms)):
            raise ValueError("ticks, authoredSourceIndices and authoredDurationsMs need one whole entry per "
                             "authored frame")
    except (KeyError, TypeError, ValueError) as exc:
        ctx.fail("timing", f"tickExpansion is malformed: {exc}")
        return
    expanded = [index for index, count in zip(authored, ticks, strict=True) for _ in range(count)]
    if expanded != m.get("sourceIndices"):
        ctx.fail("timing", "tickExpansion repeats do not give sourceIndices")
        return
    durations = _durations(m)
    if durations is None or len(durations) != len(expanded):
        return  # the durationsMs check above reports it
    grid = np.cumsum([0, *durations]).tolist()
    authored_edges = np.cumsum([0, *authored_ms]).tolist()
    marks = np.cumsum([0, *ticks]).tolist()
    worst = max(abs(grid[mark] - edge) for mark, edge in zip(marks, authored_edges, strict=True))
    if worst > export.TICK_EDGE_TOLERANCE_MS:
        ctx.fail("timing", f"tickExpansion moves an authored frame edge by {worst} ms (limit "
                           f"{export.TICK_EDGE_TOLERANCE_MS} ms)")


def _check_anchor(ctx: _Context) -> None:
    size, anchor = ctx.manifest.get("sourceSize"), ctx.manifest.get("sourceAnchor")
    if not (isinstance(size, list) and len(size) == 2 and all(_number(v) and v > 0 for v in size)
            and isinstance(anchor, list) and len(anchor) == 2 and all(_number(v) for v in anchor)):
        ctx.fail("anchor", "sourceSize and sourceAnchor must be two finite numbers each")
    elif not (0 <= anchor[0] <= size[0] and 0 <= anchor[1] <= size[1]):
        ctx.fail("anchor", f"sourceAnchor {anchor} lies outside sourceSize {size}")


def _check_instants(ctx: _Context) -> None:
    total = _duration_ms(ctx.manifest)
    for key in ("impactMs", "holdMs"):
        if key in ctx.manifest:
            value = ctx.manifest[key]
            if not _whole(value) or total is None or not 0 <= value < total:
                ctx.fail("impact-hold", f"{key} {value} must be a whole millisecond inside the {_ms(total)} clip")


def _check_events(ctx: _Context) -> None:
    events = ctx.manifest.get("events")
    if events is None:
        return
    if not isinstance(events, list):
        ctx.fail("events", "events must be a list")
        return
    total, durations = _duration_ms(ctx.manifest), _durations(ctx.manifest)
    for index, event in enumerate(events):
        at = event.get("atMs") if isinstance(event, dict) else None
        if not _whole(at) or total is None or not 0 <= at <= total:  # the end edge is allowed (D19)
            ctx.fail("events", f"event {index} at {at} ms lies outside the {_ms(total)} clip")
        elif durations is not None and "frame" in event and event["frame"] != _frame_at(durations, at):
            ctx.fail("events", f"event {index} at {at} ms names frame {event['frame']}, but frame "
                               f"{_frame_at(durations, at)} is shown then")


def _check_loop(ctx: _Context) -> None:
    loop = ctx.manifest.get("loop")
    if not isinstance(loop, bool):
        ctx.fail("loop-flag", "loop must be an explicit true or false")
    elif ctx.v3:
        policy = ctx.manifest.get("loopPolicy")
        if policy not in export.LOOP_POLICIES:
            ctx.fail("loop-flag", f"loopPolicy must be one of {', '.join(export.LOOP_POLICIES)}")
        elif (policy != "oneshot") != loop:
            ctx.fail("loop-flag", f"loop {str(loop).lower()} contradicts loopPolicy {policy}")


def _check_poster(ctx: _Context) -> None:
    poster = ctx.manifest.get("poster")
    if not isinstance(poster, dict) or str(poster.get("file")) in ctx.unsafe:
        return
    path = ctx.folder / str(poster.get("file"))
    if not path.is_file():
        return  # the files rule reports it
    image = np.asarray(raster.load_rgba(path)[0])
    size = ctx.manifest.get("encodedSize")
    if [image.shape[1], image.shape[0]] != size:
        ctx.fail("poster", f"poster is {image.shape[1]}x{image.shape[0]}, the encoded canvas is {size}")
        return
    try:
        first = export.atlas_frames(ctx.folder, ctx.manifest)[0]
    except (ValueError, OSError, KeyError, IndexError, TypeError):
        return  # the timing or files rule reports an unreadable atlas
    if not np.array_equal(image, first):
        ctx.fail("poster", "poster differs from the first atlas frame")


def _check_padding(ctx: _Context) -> None:
    block = ctx.manifest.get("registration")
    if not isinstance(block, dict) or "baseSize" not in block or "baseAnchor" not in block:
        return
    size: Any = ctx.manifest.get("sourceSize")
    anchor: Any = ctx.manifest.get("sourceAnchor")
    base, base_anchor, padding = block["baseSize"], block["baseAnchor"], block.get("padding")
    try:
        offset = [anchor[i] - base_anchor[i] for i in range(2)]
        embedded = all(offset[i] >= 0 and abs(offset[i] - round(offset[i])) < 1e-7 and offset[i] + base[i] <= size[i]
                       for i in range(2))
    except (TypeError, IndexError, KeyError):
        ctx.fail("padding-embed", "registration baseSize/baseAnchor and sourceSize/sourceAnchor must be pairs")
        return
    if not embedded:
        ctx.fail("padding-embed", f"base canvas {base} with anchor {base_anchor} does not sit at a whole-pixel "
                                  f"offset inside {size} (anchor {anchor})")
    elif padding is not None and not (
            isinstance(padding, list) and len(padding) == 4 and padding[0] == round(offset[0])
            and padding[1] == round(offset[1]) and padding[0] + base[0] + padding[2] == size[0]
            and padding[1] + base[1] + padding[3] == size[1]):
        ctx.fail("padding-embed", f"padding {padding} does not turn base {base} at anchor {base_anchor} into "
                                  f"{size} at anchor {anchor}")


def _halves(record: Mapping[str, Any], label: str, ctx: _Context, rule: str) -> bool:
    width, height = record.get("width"), record.get("height")
    if not (_whole(width) and _whole(height) and width >= 1 and height >= 1):
        ctx.fail(rule, f"{label} width and height must be whole pixels")
        return False
    half_w, half_h = record.get("halfWidth", width), record.get("halfHeight", height)
    for name, half, logical, side in (("halfWidth", half_w, width, "width"), ("halfHeight", half_h, height, "height")):
        if not _whole(half):
            ctx.fail(rule, f"{label} {name} {half!r} must be whole pixels")
            return False
        if logical > half:  # D21: the logical frame never exceeds its encoded half
            ctx.fail(rule, f"{label} {side} {logical} exceeds {name} {half}: the logical frame must fit its half")
            return False
        if half % 2 or half > logical + 1:
            ctx.fail(rule, f"{label} {name} {half} must be {logical} padded right/bottom to an even size")
            return False
    if "encodedSize" in record and record["encodedSize"] != [2 * half_w, half_h]:
        ctx.fail(rule, f"{label} encodedSize {record['encodedSize']} must be [{2 * half_w}, {half_h}]")
    if record.get("layout", video.PACKED_LAYOUT) != video.PACKED_LAYOUT:
        ctx.fail(rule, f"{label} layout must be {video.PACKED_LAYOUT}")
    return True


def _check_packed(ctx: _Context) -> None:
    packed = ctx.manifest.get("packedAlpha")
    if isinstance(packed, dict) and _halves(packed, "packedAlpha", ctx, "packed-geometry") and ctx.v3 \
            and [packed["width"], packed["height"]] != ctx.manifest.get("contentSize"):
        ctx.fail("packed-geometry", f"packedAlpha {packed['width']}x{packed['height']} must be contentSize "
                                    f"{ctx.manifest.get('contentSize')}")


def _check_tiers(ctx: _Context) -> None:
    tiers = ctx.manifest.get("mobilePackedAlpha")
    if not isinstance(tiers, list):
        return
    content, names = ctx.manifest.get("contentSize"), set()
    for tier in (t for t in tiers if isinstance(t, dict)):
        label = f"tier {tier.get('tier')}"
        if tier.get("tier") in names:
            ctx.fail("tiers", f"{label} is listed twice")
        names.add(tier.get("tier"))
        if not _halves(tier, label, ctx, "tiers"):
            continue
        source: list[Any] = [tier.get("sourceWidth"), tier.get("sourceHeight")]
        if content is not None and source != content:
            ctx.fail("tiers", f"{label} sourceWidth/sourceHeight {source} must be contentSize {content}")
        elif not all(_whole(v) and v >= 1 for v in source) or tier["width"] > source[0] or tier["height"] > source[1]:
            ctx.fail("tiers", f"{label} {tier['width']}x{tier['height']} must not upscale {source}")
        elif abs(tier["width"] * source[1] - tier["height"] * source[0]) > max(source):
            ctx.fail("tiers", f"{label} {tier['width']}x{tier['height']} changes the aspect of {source}")
        try:
            fps = export.parse_rate(tier.get("fps"), f"{label} fps", export.MAX_FPS)
            if "maxFps" in tier and fps > export.parse_rate(tier["maxFps"], f"{label} maxFps"):
                ctx.fail("tiers", f"{label} fps {tier['fps']} exceeds its maxFps {tier['maxFps']}")
        except ValueError as exc:
            ctx.fail("tiers", str(exc))


def _check_static(ctx: _Context, options: Options) -> None:
    root = options.static_anchor
    if options.static_size is None or root is None:
        return
    size, anchor = ctx.manifest.get("sourceSize"), ctx.manifest.get("sourceAnchor")
    if list(options.static_size) != size:
        ctx.fail("static-sprite", f"sourceSize {size} differs from the static sprite canvas "
                                  f"{list(options.static_size)}")
    if not (isinstance(anchor, list) and len(anchor) == 2 and all(
            _number(a) and abs(a - b) <= ANCHOR_TOLERANCE_PX for a, b in zip(anchor, root, strict=True))):
        ctx.fail("static-sprite", f"sourceAnchor {anchor} differs from the static sprite root "
                                  f"{list(root)} by more than {ANCHOR_TOLERANCE_PX} px")


def _videos(ctx: _Context) -> list[tuple[str, dict[str, Any], list[int], int | None, float | None]]:
    """(role, record, container size, packets, duration ms) for every video the manifest names."""
    m = ctx.manifest
    main_ms = m["durationSeconds"] * 1000 if _number(m.get("durationSeconds")) else None
    count = m.get("frameCount") if _whole(m.get("frameCount")) else None
    videos = []
    if isinstance(m.get("webm"), dict) and isinstance(m.get("encodedSize"), list):
        videos.append(("webm", m["webm"], list(m["encodedSize"]), count, main_ms))
    packed = [("packedAlpha", m.get("packedAlpha"))]
    packed += [(f"tier:{t.get('tier')}", t) for t in m.get("mobilePackedAlpha") or [] if isinstance(t, dict)]
    for role, record in packed:
        if not isinstance(record, dict) or not _whole(record.get("width")) or not _whole(record.get("height")):
            continue
        half_w: Any = record.get("halfWidth", record["width"])
        size = [2 * half_w, record.get("halfHeight", record["height"])]
        if role == "packedAlpha":
            videos.append((role, record, size, count, main_ms))
            continue
        frames = record.get("frameCount") if _whole(record.get("frameCount")) else None
        duration = float(record["durationMs"]) if _number(record.get("durationMs")) else None
        videos.append((role, record, size, frames, duration))
    return videos


def _check_ffprobe(ctx: _Context, available: bool) -> None:
    videos = [v for v in _videos(ctx) if str(v[1].get("file")) not in ctx.unsafe
              and (ctx.folder / str(v[1].get("file"))).is_file()]
    if not videos:
        return
    if not available:
        for rule in FFPROBE_RULES:
            ctx.fail(rule, "ffprobe is not on PATH; container facts were not checked", "skipped")
        return
    for role, record, size, packets, duration in videos:
        path = ctx.folder / record["file"]
        try:
            info = video.probe(path)
        except (video.ForgeAVError, ValueError) as exc:
            ctx.fail("ffprobe-dimensions", f"{role} {record['file']} cannot be probed: {exc}")
            continue
        if [info["width"], info["height"]] != size:
            ctx.fail("ffprobe-dimensions", f"{role} {record['file']} is {info['width']}x{info['height']}, "
                                           f"the manifest implies {size[0]}x{size[1]}")
        if not video.timestamps_increasing(path):
            ctx.fail("ffprobe-timestamps", f"{role} {record['file']} decode timestamps do not strictly increase")
        if duration is not None:
            measured = video.duration_ms(path)
            if abs(measured - duration) > DURATION_TOLERANCE_MS:
                ctx.fail("ffprobe-duration", f"{role} {record['file']} lasts {measured:.3f} ms, the manifest says "
                                             f"{duration:.3f} ms (tolerance {DURATION_TOLERANCE_MS:g} ms)")
        if packets is not None and video.packet_count(path) != packets:
            ctx.fail("ffprobe-packets", f"{role} {record['file']} holds {video.packet_count(path)} packets "
                                        f"for {packets} frames")
        if role == "webm" and not info["vp9_alpha"]:
            ctx.fail("vp9-alpha", f"webm {record['file']} is {info['codec']} without the VP9 AlphaMode tag; "
                                  "it would play on black")


def _check_qa(ctx: _Context, options: Options) -> None:
    media = export.package_media(ctx.manifest)
    if ctx.v3:
        expected = {str(r.get("file")): str(r.get("sha256")) for _, r in media}
        for rule, message in qa_errors(ctx.manifest.get("qa"), expected_outputs=expected,
                                       current={name: ctx.sha(name) for name in expected}):
            ctx.fail(rule, f"animation.json qa: {message}")
    else:
        ctx.fail("qa-incomplete", "animation.json 2.0 QA is not hash-bound; repackage for 3.0", "skipped")
    report_path = ctx.folder / export.VERIFY_FILE
    if not report_path.is_file():
        if options.require_verify:
            ctx.fail("verify", f"no {export.VERIFY_FILE}; run engine_export.py verify --package <folder>")
        return
    try:
        report = files.read_json(report_path, strict=True)
    except ValueError as exc:
        ctx.fail("qa-incomplete", f"{export.VERIFY_FILE} is not valid JSON: {exc}")
        return
    if not isinstance(report, Mapping) or report.get("schema") != export.VERIFY_SCHEMA:
        ctx.fail("qa-incomplete", f"{export.VERIFY_FILE} must have schema {export.VERIFY_SCHEMA}")
        return
    encoded = {str(r.get("file")): str(r.get("sha256")) for role, r in media if role not in ("poster", "atlas")}
    for rule, message in qa_errors(report, expected_outputs=encoded, current={name: ctx.sha(name) for name in encoded},
                                   expected_inputs={export.MANIFEST_FILE: files.sha256_file(ctx.path)},
                                   accept=("pass", "warn")):
        ctx.fail(rule, f"{export.VERIFY_FILE}: {message}")


def validate_manifest(path: Path, options: Options = DEFAULT_OPTIONS, *, validator: Any = None,
                      ffprobe: bool | None = None) -> list[Finding]:
    """Every per-package rule for one animation.json (``states`` is checked across packages)."""
    try:
        manifest = files.read_json(path, strict=True)  # BOM-tolerant (D28)
    except (OSError, ValueError) as exc:
        return [Finding("schema", path.parent.name, files.ascii_text(f"unreadable animation.json: {exc}"))]
    if not isinstance(manifest, dict) or manifest.get("schemaVersion") not in ("2.0", "3.0"):
        return [Finding("schema", path.parent.name, "animation.json must be an object with schemaVersion 3.0 or 2.0")]
    ctx = _Context(path, manifest)
    _check_schema(ctx, validator)
    _check_paths(ctx)
    _check_files(ctx)
    _check_timing(ctx)
    _check_anchor(ctx)
    _check_instants(ctx)
    _check_events(ctx)
    _check_loop(ctx)
    _check_poster(ctx)
    _check_padding(ctx)
    _check_packed(ctx)
    _check_tiers(ctx)
    _check_static(ctx, options)
    _check_ffprobe(ctx, _have_ffprobe() if ffprobe is None else ffprobe)
    _check_qa(ctx, options)
    if options.require_review and manifest.get("reviewStatus") not in ("accepted", "accept_with_mask"):
        ctx.fail("review", f"reviewStatus is {manifest.get('reviewStatus')}; package with --review <verdict>")
    return ctx.findings


def check(paths: Sequence[Path], options: Options = DEFAULT_OPTIONS, *, ffprobe: bool | None = None) -> dict[str, Any]:
    """校验 ``paths`` 指到的每个包，规则不通过不抛异常：``{"manifests", "labels", "findings", "failed"}``。
    路径不存在、目录里没有包时抛 ValueError。"""
    manifests = discover(paths)
    validator = schema_validator()
    findings: list[Finding] = []
    for path in manifests:
        findings += validate_manifest(path, options, validator=validator, ffprobe=ffprobe)
    labels = [_label(path) for path in manifests]
    missing = [state for state in options.require_states if state not in labels]
    if missing:
        findings.append(Finding("states", "*", f"missing required states: {', '.join(missing)} "
                                               f"(have {', '.join(sorted(labels))})"))
    return {"manifests": manifests, "labels": labels, "findings": findings,
            "failed": [f for f in findings if f.status == "fail"]}


# --------------------------------------------------------------------------- report

class ValidationFailed(ValueError):
    """有规则不通过；``findings`` 是不通过的项，消息里每项一行 ``<规则>: <包>: <说明>``。"""

    def __init__(self, findings: Sequence[Finding]) -> None:
        self.findings = list(findings)
        super().__init__("\n".join(f"{f.rule}: {f.package}: {f.message}" for f in self.findings))


def validation_report(result: Mapping[str, Any], report_path: Path) -> dict[str, Any]:
    """全部通过时的 QA 信封：每个包、每条规则一项。"""
    base = report_path.resolve().parent
    checks = []
    for label in result["labels"]:
        for rule in RULES:
            hits = [f for f in result["findings"] if f.rule == rule and f.package in (label, "*")]
            checks.append({"id": f"{label}.{rule}", "status": "skipped" if hits else "pass", "value": None,
                           "threshold": None})
    inputs = [{"path": export.relative_dir(p, base) or p.name, "sha256": files.sha256_file(p),
               "bytes": p.stat().st_size} for p in result["manifests"]]
    return {
        "schema": VALIDATION_SCHEMA, "status": "pass",
        "method": "validate_animation.py: animation_v3 schema, cross-field timing, geometry and event rules, ffprobe "
                  "container facts and sha256-bound QA of every package",
        "notProven": ["Visual quality, identity and motion of the art.",
                      "Playback in a browser, Safari, WebGL or on a device."],
        "checks": checks, "inputs": inputs, "outputs": [],
        "tool": {"name": "validate_animation.py", "version": VALIDATOR_VERSION},
    }


def validate(paths: Sequence[str | os.PathLike[str]], options: Options = DEFAULT_OPTIONS, *,
             report: str | os.PathLike[str] | None = None, ffprobe: bool | None = None) -> dict[str, Any]:
    """校验 ``paths`` 指到的每个包；全部通过才写报告（``report``，不能已存在），返回摘要。

    有规则不通过时抛 ValidationFailed，不写报告；路径不存在时抛 ValueError。摘要：``status``（pass）、
    ``output``/``metadata``/``report``（报告路径或 None）、``packages``（包名）、``manifests``、``skipped``
    （跳过的规则，比如没有 ffprobe 时的容器检查）。
    """
    report_path = Path(report) if report else None
    if report_path is not None and os.path.lexists(report_path):
        raise ValueError(f"report already exists: {report_path.name}")
    result = check([Path(p) for p in paths], options, ffprobe=ffprobe)
    if result["failed"]:
        raise ValidationFailed(result["failed"])
    if report_path is not None:
        stage = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
        try:
            files.write_json(stage, validation_report(result, report_path))
            files.publish_file_no_replace(stage, report_path)
        finally:
            stage.unlink(missing_ok=True)
    written = str(report_path.resolve()) if report_path else None
    return {"status": "pass", "output": written, "metadata": written, "packages": result["labels"],
            "manifests": [str(p) for p in result["manifests"]],
            "skipped": sorted({f.rule for f in result["findings"] if f.status == "skipped"}),
            "report": written}
