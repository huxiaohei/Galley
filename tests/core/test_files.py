"""core/files.py：不覆盖的发布、JSON 读写、哈希、清单路径、取整、时间戳。

上游测试：agent-sprite-forge 0.7.0 的 tests/test_forge_core.py 和 tests/test_forge_core_promotions.py
（和图片无关的部分）。docstring 里的 F-03、MAP-24、D28 之类是上游的审计和决策编号。
"""
from __future__ import annotations

import errno
import hashlib
import inspect
import json
import math
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pytest

from galley.core import files
from tests.forge_testutils import assert_valid_contract

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- 发布（A1-T1）


def _make_tree(stage: Path) -> None:
    (stage / "frames").mkdir()
    (stage / "frames" / "f0.png").write_bytes(b"frame-0")
    (stage / "pipeline-meta.json").write_text('{"ok": true}\n', encoding="utf-8")


def _snapshot(directory: Path) -> list[tuple[str, bytes | None]]:
    return sorted((path.relative_to(directory).as_posix(), path.read_bytes() if path.is_file() else None)
                  for path in directory.rglob("*"))


def _unsupported(code: int) -> Callable[..., None]:
    def rename(source: object, target: object) -> None:
        raise OSError(code, os.strerror(code), str(target))
    return rename


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOTSUP, errno.ENOSYS])
def test_publish_falls_back_on_einval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """F-03: WSL drvfs rejects renameat2(RENAME_NOREPLACE) with EINVAL; publish must still succeed."""
    stage = tmp_path / ".out.stage-test"
    stage.mkdir()
    _make_tree(stage)
    expected = _snapshot(stage)
    monkeypatch.setattr(files, "_rename_noreplace", _unsupported(code))
    final = tmp_path / "out"
    files.publish_directory_no_replace(stage, final)
    assert _snapshot(final) == expected
    assert not stage.exists()


def test_publish_propagates_other_rename_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = tmp_path / ".out.stage-test"
    stage.mkdir()
    _make_tree(stage)
    expected = _snapshot(stage)
    monkeypatch.setattr(files, "_rename_noreplace", _unsupported(errno.EACCES))
    with pytest.raises(PermissionError):
        files.publish_directory_no_replace(stage, tmp_path / "out")
    assert _snapshot(stage) == expected and not (tmp_path / "out").exists()


def test_publish_refuses_existing_and_racing_empty_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F-03: an existing output, even an empty directory created by a racing process, is never replaced."""
    stage = tmp_path / ".out.stage-test"
    stage.mkdir()
    _make_tree(stage)
    expected = _snapshot(stage)
    final = tmp_path / "out"
    final.mkdir()
    occupied = tmp_path / "occupied"
    occupied.write_text("theirs", encoding="utf-8")
    for target in (final, occupied):
        with pytest.raises(FileExistsError):
            files.publish_directory_no_replace(stage, target)
    # The destination appears after the existence check: both publish paths must still refuse it.
    monkeypatch.setattr(os.path, "lexists", lambda path: False)
    with pytest.raises(FileExistsError):
        files.publish_directory_no_replace(stage, final)
    monkeypatch.setattr(files, "_rename_noreplace", _unsupported(errno.EINVAL))
    with pytest.raises(FileExistsError):
        files.publish_directory_no_replace(stage, final)
    monkeypatch.undo()
    assert _snapshot(stage) == expected
    assert list(final.iterdir()) == []
    assert occupied.read_text(encoding="utf-8") == "theirs"


def test_publish_fallback_restores_stage_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = tmp_path / ".out.stage-test"
    stage.mkdir()
    _make_tree(stage)
    expected = _snapshot(stage)
    monkeypatch.setattr(files, "_rename_noreplace", _unsupported(errno.EINVAL))
    real_rmdir = os.rmdir

    def failing_rmdir(path: str | os.PathLike[str]) -> None:
        if Path(path) == stage:
            raise OSError(errno.EBUSY, "busy", str(path))
        real_rmdir(path)

    monkeypatch.setattr(os, "rmdir", failing_rmdir)
    with pytest.raises(OSError, match="busy"):
        files.publish_directory_no_replace(stage, tmp_path / "out")
    monkeypatch.undo()
    assert _snapshot(stage) == expected
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("links", ["available", "oserror", "missing"])
def test_file_publish_without_hardlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: str) -> None:
    """F-03 sidecars: FAT/exFAT and some WSL or network mounts have no hard links; fall back to open('xb')."""
    source = tmp_path / "stage" / "scale-profile.json"
    source.parent.mkdir()
    source.write_bytes(b'{"version": 2}\n')
    if links == "oserror":
        monkeypatch.setattr(os, "link", _unsupported(errno.EPERM))
    elif links == "missing":
        monkeypatch.delattr(os, "link")
    target = tmp_path / "out" / "scale-profile.json"
    files.publish_file_no_replace(source, target)
    assert target.read_bytes() == b'{"version": 2}\n'
    assert [path.name for path in target.parent.iterdir()] == ["scale-profile.json"]
    source.write_bytes(b"newer")
    with pytest.raises(FileExistsError):
        files.publish_file_no_replace(source, target)
    assert target.read_bytes() == b'{"version": 2}\n'
    assert [path.name for path in target.parent.iterdir()] == ["scale-profile.json"]


def test_staged_output_cleans_on_exception(tmp_path: Path) -> None:
    """Appendix D / roadmap P0-2: a strict-QC failure (any exception) publishes nothing and leaves no stage."""
    final = tmp_path / "out"
    with pytest.raises(RuntimeError, match="strict QC failed"), files.staged_output(final) as stage:
        (stage / "idle-1.png").write_bytes(b"partial")
        raise RuntimeError("strict QC failed")
    assert list(tmp_path.iterdir()) == []
    # A destination that appears while the job runs is left alone and the stage is removed.
    with pytest.raises(FileExistsError), files.staged_output(final) as stage:
        (stage / "ours.txt").write_text("ours", encoding="utf-8")
        final.mkdir()
        (final / "theirs.txt").write_text("theirs", encoding="utf-8")
    assert [path.name for path in tmp_path.iterdir()] == ["out"]
    assert [path.name for path in final.iterdir()] == ["theirs.txt"]


def test_staged_output_publishes_with_stable_relative_paths(tmp_path: Path) -> None:
    source = tmp_path / "inputs" / "sheet.png"
    source.parent.mkdir()
    source.write_bytes(b"png")
    final = tmp_path / "runs" / "out"
    with files.staged_output(final, prefix="sprite-") as stage:
        assert stage.parent == final.parent.resolve()
        assert stage.name.startswith(".sprite-out.stage-")
        files.write_json(stage / "manifest.json", {"source": files.portable_path(source, stage)})
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "../../inputs/sheet.png"
    assert (final / manifest["source"]).resolve() == source.resolve()
    assert [path.name for path in final.parent.iterdir()] == ["out"]
    with pytest.raises(FileExistsError), files.staged_output(final):
        pass


# --------------------------------------------------------------------------- 小工具（A1-T8）

def test_ascii_text() -> None:
    assert files.ascii_text("4\u00d74 cells \u2192 frames \u2014 ok \u00b7 done") == "4x4 cells -> frames - ok . done"
    assert files.ascii_text("\u6e2c\u8a66") == "\\u6e2c\\u8a66"
    assert files.ascii_text("plain") == "plain"


def test_write_json_and_hashes(tmp_path: Path) -> None:
    """MAP-24: manifests hold UTF-8 JSON with manifest-relative POSIX paths and sha256 values."""
    target = tmp_path / "manifest.json"
    data = {"label": "\u72d0\u72f8", "area": np.int64(111), "scale": np.float32(0.5), "box": np.arange(4)}
    files.write_json(target, data)
    assert target.read_bytes() == (
        '{\n  "label": "\u72d0\u72f8",\n  "area": 111,\n  "scale": 0.5,\n  "box": [\n    0,\n    1,\n'
        '    2,\n    3\n  ]\n}\n').encode("utf-8")
    with pytest.raises(FileExistsError):
        files.write_json(target, {"replaced": True})
    files.write_json(target, {"replaced": True}, no_clobber=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"replaced": True}
    for bad in ({"value": float("nan")}, {"path": tmp_path}):
        with pytest.raises((ValueError, TypeError)):
            files.write_json(tmp_path / "bad.json", bad)
    assert not (tmp_path / "bad.json").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json"]
    assert files.sha256_file(target) == hashlib.sha256(target.read_bytes()).hexdigest()
    assert files.sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert files.portable_path(tmp_path / "frames" / "f0.png", tmp_path) == "frames/f0.png"
    assert files.portable_path(tmp_path / "f0.png", tmp_path / "bundle") == "../f0.png"


def test_signatures_keep_extras_keyword_only() -> None:
    expected = {
        "utc_timestamp": (["moment"], []),
        "manifest_path": (["path", "base"], []),
        "file_ref": (["path", "base"], ["sha256", "size"]),
        "parse_json": (["data"], ["strict"]),
        "read_json": (["path"], ["strict"]),
        "round_half_up": (["value"], []),
    }
    for name, (positional, keyword_only) in expected.items():
        parameters = inspect.signature(getattr(files, name)).parameters.values()
        assert [p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD] == positional, name
        assert [p.name for p in parameters if p.kind is p.KEYWORD_ONLY] == keyword_only, name


# --------------------------------------------------------------------------- utc_timestamp (A4 twin)

def _oracle_media_ledger_utc_timestamp(moment: datetime | None = None) -> str:
    """media_ledger.utc_timestamp (A4), verbatim."""
    moment = moment or datetime.now(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def test_utc_timestamp_matches_media_ledger_and_the_common_timestamp() -> None:
    moment = datetime(2026, 10, 5, 4, 16, 0, 987654, tzinfo=UTC)
    assert files.utc_timestamp(moment) == _oracle_media_ledger_utc_timestamp(moment) == "2026-10-05T04:16:00.987Z"
    taipei = moment.astimezone(timezone(timedelta(hours=8)))
    assert files.utc_timestamp(taipei) == "2026-10-05T04:16:00.987Z"  # converted, not mislabelled as Z
    assert files.utc_timestamp(moment.replace(tzinfo=None)) == "2026-10-05T04:16:00.987Z"  # naive means UTC
    now = files.utc_timestamp()
    assert_valid_contract(now, "common", "timestamp")
    parsed = datetime.fromisoformat(now.replace("Z", "+00:00"))
    assert abs((datetime.now(UTC) - parsed).total_seconds()) < 60


# --------------------------------------------------------------------------- manifest_path and file_ref

_REL_PATH_B13 = re.compile(r"^(?!/)(?![A-Za-z][A-Za-z0-9+.-]*:)[^\\]+$")


def _oracle_b11(relative: str, path: Path) -> str:  # extract_platform_strip / extract_terrain_tiles / forge_palette
    return Path(path).name if relative.startswith("/") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", relative) \
        else relative


def _oracle_b12(relative: str, path: Path) -> str:  # compose, conform, export_godot, validate_*, export_engine
    return Path(path).name if relative.startswith("/") or re.match(r"^[A-Za-z]:", relative) else relative


def _oracle_b13(relative: str, path: Path) -> str:  # map_bundle._local_file_ref
    return relative if _REL_PATH_B13.match(relative) else Path(path).name


def _oracle_b02(relative: str, path: Path) -> str:  # assemble_frames.manifest_path
    return Path(path).name if PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive else relative


def _oracle_b07(relative: str, path: Path) -> str:  # gait_loop._relative_or_name
    return Path(path).resolve().name if relative.startswith("/") or (len(relative) > 1 and relative[1] == ":") \
        else relative


ORACLES = (_oracle_b11, _oracle_b12, _oracle_b13, _oracle_b02, _oracle_b07)


@pytest.mark.parametrize("answer", [
    "frames/f0.png", "../input/sheet.png", "x.png", ".", "../../a b/c.png", "sub/name:with-colon.png",
    "C:/Users/me/sheet.png", "z:/x.png", "//server/share/x.png", "/home/me/x.png",
])
def test_manifest_path_unifies_the_four_regexes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    """map-core review: four regexes decided 'no relative route'; one relPath rule now does.

    For every answer portable_path really gives (a relative path, or an absolute POSIX path,
    drive or UNC, when there is no relative route) all private copies agree with manifest_path.
    """
    target = tmp_path / "x.png"
    target.write_bytes(b"png")
    monkeypatch.setattr(files, "portable_path", lambda path, base: answer)
    result = files.manifest_path(target, tmp_path)
    assert _REL_PATH_B13.match(result)
    for oracle in ORACLES:
        assert oracle(answer, target) == result, oracle.__name__


def test_manifest_path_documents_where_the_copies_differed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers no Windows or POSIX portable_path gives, where the copies split: the relPath rule wins."""
    target = tmp_path / "x.png"
    target.write_bytes(b"png")
    monkeypatch.setattr(files, "portable_path", lambda path, base: "http:/x.png")  # scheme-like: B12/B02 kept it
    assert files.manifest_path(target, tmp_path) == "x.png" == _oracle_b13("http:/x.png", target)
    assert _oracle_b12("http:/x.png", target) == "http:/x.png"  # an invalid relPath, now refused
    monkeypatch.setattr(files, "portable_path", lambda path, base: "a\\b.png")  # a backslash (POSIX file name)
    assert files.manifest_path(target, tmp_path) == "x.png" == _oracle_b13("a\\b.png", target)


def test_manifest_path_real_paths_and_unrepresentable_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "in").mkdir()
    source = tmp_path / "in" / "sheet.png"
    source.write_bytes(b"png")
    assert files.manifest_path(source, tmp_path / "out") == "../in/sheet.png"
    assert files.manifest_path(tmp_path / "out", tmp_path / "out") == "."
    monkeypatch.setattr(files, "portable_path", lambda path, base: "Z:/elsewhere/dir")
    monkeypatch.chdir(tmp_path / "in")
    assert files.manifest_path(".", tmp_path) == "in"  # no name of its own: the resolved folder's name
    assert files.manifest_path("..", tmp_path) == tmp_path.name
    with pytest.raises(ValueError, match="cannot be stored"):
        files.manifest_path(f"{tmp_path.as_posix()}/in/a:b", tmp_path)  # a POSIX-only name no relPath can hold


def test_manifest_path_across_real_drives(tmp_path: Path) -> None:
    """On Windows the temp folder and the repository usually sit on different drives."""
    if tmp_path.drive.lower() == REPO_ROOT.drive.lower() or not tmp_path.drive:
        pytest.skip("needs two drives (Windows): the temp folder is on the repository's drive")
    source = tmp_path / "sheet.png"
    source.write_bytes(b"png")
    assert files.portable_path(source, REPO_ROOT).startswith(tmp_path.drive[0])  # absolute: no relative route
    assert files.manifest_path(source, REPO_ROOT) == "sheet.png"
    ref = files.file_ref(source, REPO_ROOT)
    assert ref == {"path": "sheet.png", "sha256": hashlib.sha256(b"png").hexdigest(), "bytes": 3}


def test_file_ref_shape_passthrough_and_validation(tmp_path: Path) -> None:
    data = b"\x89PNG fake"
    source = tmp_path / "a.png"
    source.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    ref = files.file_ref(source, tmp_path)
    assert list(ref) == ["path", "sha256", "bytes"] and ref == {"path": "a.png", "sha256": digest, "bytes": 9}
    assert_valid_contract(ref, "common", "fileRef")
    assert files.file_ref(source, tmp_path, sha256=digest.upper(), size=9) == ref  # values the caller holds
    assert files.file_ref(source, tmp_path, sha256="", size=None) == ref  # an empty digest means "hash it"
    with pytest.raises(ValueError, match="64 hexadecimal"):
        files.file_ref(source, tmp_path, sha256="abc")
    with pytest.raises(ValueError, match="size"):
        files.file_ref(source, tmp_path, size=-1)
    not_an_int: Any = 9.0
    with pytest.raises(TypeError):
        files.file_ref(source, tmp_path, size=not_an_int)


# --------------------------------------------------------------------------- read_json / parse_json (D28)

class _BundleError(ValueError):
    pass


def _oracle_map_bundle_read_json(path: Path) -> Any:
    """map_bundle._local_read_json (B13), verbatim apart from the error class."""
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    def no_constants(name: str) -> Any:
        raise ValueError(f"{name} is not valid JSON")

    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        return json.loads(text, object_pairs_hook=unique_pairs, parse_constant=no_constants)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise _BundleError(f"cannot read JSON {Path(path).name}: {error}") from error


def _wrapped(path: Path) -> Any:
    """What map_bundle does after the swap: read_json(strict=True) plus its own wrapper."""
    try:
        return files.read_json(path, strict=True)
    except (OSError, ValueError) as error:
        raise _BundleError(f"cannot read JSON {Path(path).name}: {error}") from error


@pytest.mark.parametrize("text", [
    '{"a": 1, "b": [1.5, "x", null, true]}', '\ufeff{"bom": "PowerShell 5.1"}', '[]', '"\u00e9t\u00e9"',
    '{"a": 1, "a": 2}', '{"x": NaN}', '{"x": -Infinity}', '{"a": }', '', '{"a": 1} trailing',
])
def test_strict_read_json_matches_map_bundle(tmp_path: Path, text: str) -> None:
    """D28 and B13's request: strict reading gives map_bundle's values and messages."""
    path = tmp_path / "doc.json"
    path.write_bytes(text.encode("utf-8"))
    try:
        expected = _oracle_map_bundle_read_json(path)
    except _BundleError as error:
        with pytest.raises(_BundleError) as raised:
            _wrapped(path)
        assert str(raised.value) == str(error)
    else:
        assert _wrapped(path) == expected


def test_read_json_lenient_is_stdlib_plus_bom_and_strict_refuses_more(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_bytes(b'\xef\xbb\xbf{"scale": 2.5, "nan": NaN, "k": 1, "k": 2}')
    lenient = files.read_json(path)
    assert lenient["scale"] == 2.5 and math.isnan(lenient["nan"]) and lenient["k"] == 2  # json.loads semantics
    with pytest.raises(ValueError, match="NaN is not valid JSON"):
        files.read_json(path, strict=True)
    assert files.parse_json(b'{"big": 1e999}')["big"] == math.inf
    with pytest.raises(ValueError, match="1e999 is not a finite JSON number"):
        files.parse_json(b'{"big": 1e999}', strict=True)  # an overflowing literal is Infinity in disguise
    assert files.parse_json('\ufeff[1, 2]') == [1, 2] == files.parse_json(bytearray(b"[1, 2]"))
    assert files.parse_json(b'{"n": 12345678901234567890}', strict=True)["n"] == 12345678901234567890
    with pytest.raises(UnicodeDecodeError):  # UTF-16 is not D28's encoding; still a ValueError
        files.parse_json('{"a": 1}'.encode("utf-16"))
    not_text: Any = Path("x.json")
    with pytest.raises(TypeError):
        files.parse_json(not_text)
    with pytest.raises(FileNotFoundError):
        files.read_json(tmp_path / "missing.json")


# --------------------------------------------------------------------------- round_half_up

def _oracle_float(value: Any) -> int:  # forge_core 1.0, compose, export_engine, scale_frames, register_clip, ...
    result: int = math.floor(value + 0.5)
    return result


def _oracle_fraction(value: Any) -> int:  # gait_loop.round_half_up / engine_export._local_round_half_up
    if isinstance(value, Fraction):
        return math.floor(value + Fraction(1, 2))
    result: int = math.floor(value + 0.5)
    return result


def test_round_half_up_matches_every_private_copy() -> None:
    rng = np.random.default_rng(20261005)
    floats = np.concatenate([rng.uniform(-1e4, 1e4, 4000), np.arange(-50, 50) + 0.5, rng.integers(-99, 99, 200)
                             + rng.choice([0.4999999, 0.5, 0.5000001], 200)])
    values: list[Any] = [*floats.tolist(), np.float32(2.5), np.float64(-2.5), 0.49999999999999994]
    for value in values:
        assert files.round_half_up(value) == _oracle_float(value) == _oracle_fraction(value), value
    for numerator, denominator in rng.integers(-10_000, 10_000, (2000, 2)).tolist():
        if denominator:
            fraction = Fraction(numerator, denominator)
            assert files.round_half_up(fraction) == _oracle_fraction(fraction), fraction
    assert [files.round_half_up(v) for v in (2.5, -2.5, 3.5, -3.5, 0.5, -0.5)] == [3, -2, 4, -3, 1, 0]


def test_round_half_up_is_exact_for_integers_fractions_and_decimals() -> None:
    big = 2 ** 60 + 1
    assert files.round_half_up(big) == big and _oracle_float(big) != big  # the float path loses the last bit
    assert files.round_half_up(np.int64(-7)) == -7 and isinstance(files.round_half_up(np.int64(-7)), int)
    assert files.round_half_up(Fraction(1001, 2)) == 501 and files.round_half_up(Fraction(-1001, 2)) == -500
    assert files.round_half_up(Fraction(10 ** 30 + 1, 2)) == (10 ** 30 + 2) // 2
    assert files.round_half_up(Decimal("2.5")) == 3 and files.round_half_up(Decimal("-2.5")) == -2
    with pytest.raises(ValueError, match="NaN"):
        files.round_half_up(float("nan"))
    with pytest.raises(OverflowError):
        files.round_half_up(float("inf"))
