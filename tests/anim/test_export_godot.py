"""export_godot：动画包 → Godot 4 SpriteFrames（.tres）和 AnimatedSprite2D 场景（.tscn）。"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from galley.anim import export as E
from galley.anim import export_godot as G
from galley.anim import video as AV

Frame = np.ndarray[Any, np.dtype[np.uint8]]


def _frames(folder: Path, count: int, colour: tuple[int, int, int]) -> Path:
    folder.mkdir(parents=True)
    for index in range(count):
        frame = np.zeros((40, 32, 4), np.uint8)
        frame[8 + index:30 + index, 10:22] = (*colour, 255)
        frame[30 + index:32 + index, 4:28] = (20, 20, 20, 255)
        Image.fromarray(frame, "RGBA").save(folder / f"clean_{index:03d}.png")
    return folder


def _package(tmp_path: Path, name: str, count: int = 4, colour: tuple[int, int, int] = (40, 110, 200),
             **kw: Any) -> Path:
    clean = _frames(tmp_path / f"clean-{name}", count, colour)
    values: dict[str, Any] = dict(name=name, fps="12", formats="png", source_size="32,40", source_anchor="16,32")
    values.update(kw)
    E.build_package(E.PackageOptions.create(clean, tmp_path / name, **values))
    return tmp_path / name


def _fake_webm(monkeypatch: pytest.MonkeyPatch) -> None:
    """A webm encoder stand-in (no ffmpeg): the package only needs a file and its record."""
    counts: dict[str, int] = {}

    def webm(frames: Any, out: Path, fps: Any, crf: int = 28, *, keyint: int | None = None,
             max_fps: Any = 60, timeout: float | None = None) -> dict[str, Any]:
        items = list(frames)
        Path(out).write_bytes(b"webm")
        counts[Path(out).name] = len(items)
        return {"file": Path(out).name, "bytes": 4, "sha256": hashlib.sha256(b"webm").hexdigest(), "crf": crf,
                "keyint": keyint, "keyframes": [0], "frameCount": len(items), "fps": fps,
                "durationMs": float(len(items) / Fraction(fps) * 1000), "mimeType": "video/webm", "codec": "vp9",
                "alpha": "native-vp9", "pixFmt": "yuva420p", "width": items[0].shape[1], "height": items[0].shape[0]}

    monkeypatch.setattr(E, "doctor", lambda: {"webm": True, "packed": True})
    monkeypatch.setattr(E, "_decoded_frame_count", lambda path, alpha: counts[Path(path).name])
    monkeypatch.setattr(AV, "ffmpeg_info", lambda: {"version": "test"})
    monkeypatch.setattr(AV, "encode_vp9_alpha", webm)


def _read(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _resource(path: Path) -> list[dict[str, Any]]:
    return G.parse_godot_resource(path.read_text(encoding="utf-8"))


def test_two_actions_round_trip(tmp_path: Path) -> None:
    walk = _package(tmp_path, "walk", 6, loop=True)
    idle = _package(tmp_path, "idle", 4, colour=(200, 90, 40), loop=True)
    report = G.export_godot([walk, idle / "animation.json"], tmp_path / "godot", name="hero")
    out = tmp_path / "godot"
    assert report["default"] == "idle"   # idle autoplays even when it is not first
    assert [a["name"] for a in report["animations"]] == ["walk", "idle"]
    assert sorted(p.name for p in out.iterdir()) == sorted(["hero.tres", "hero.tscn", *report["textures"]])
    assert report["durationErrorMs"] <= G.ROUND_TRIP_MS_TOLERANCE

    sections = _resource(out / "hero.tres")
    assert sections[0]["attributes"] == {"type": "SpriteFrames", "load_steps": len(sections) - 1, "format": 3}
    animations = sections[-1]["properties"]["animations"]
    walk_manifest = _read(walk / "animation.json")
    first = animations[0]
    assert first["name"] == ("StringName", "walk") and first["loop"] is True
    assert first["speed"] == pytest.approx(float(E.manifest_fps(walk_manifest)))
    for frame, ms in zip(first["frames"], walk_manifest["durationsMs"], strict=True):
        assert frame["duration"] / first["speed"] * 1000 == pytest.approx(ms, abs=1e-6)
    regions = {s["attributes"]["id"]: s for s in sections if s["tag"] == "sub_resource"}
    _, (ident,) = first["frames"][2]["texture"]
    _, rect = regions[ident]["properties"]["region"]
    cell = walk_manifest["fallback"]["cellSize"]
    assert rect[2:] == cell

    scene = _resource(out / "hero.tscn")
    node = next(s for s in scene if s["tag"] == "node")
    anchor = walk_manifest["encodedAnchor"]
    assert node["attributes"] == {"name": "hero", "type": "AnimatedSprite2D"}
    assert node["properties"]["offset"] == ("Vector2", [-anchor[0], -anchor[1]])
    assert node["properties"]["animation"] == ("StringName", "idle") and node["properties"]["autoplay"] == "idle"
    assert node["properties"]["texture_filter"] == G.GODOT_FILTER_2D["linear"]
    assert report["offset"] == [-anchor[0], -anchor[1]]


def _uneven_selection(tmp_path: Path, clean: Path) -> Path:
    selection = tmp_path / "ticks.json"
    frames = sorted(clean.glob("*.png"))
    selection.write_text(json.dumps({
        "schema": "forge-frame-selection/v2", "sourceDirectory": "frames-clean",
        "sourceHashes": [E.digest(p)["sha256"] for p in frames], "start": 0, "endExclusive": 3,
        "sourceIndices": [0, 1, 2], "durations_ms": [17, 33, 50], "loopPolicy": "oneshot", "events": [],
        "status": "selected-needs-visual-review", "method": "test selection", "ticks": [1, 2, 3], "tickHz": 60}),
        encoding="utf-8")
    return selection


def test_uneven_durations_at_the_package_rate(tmp_path: Path) -> None:
    clean = _frames(tmp_path / "clean", 3, (40, 110, 200))
    E.build_package(E.PackageOptions.create(clean, tmp_path / "pkg", name="hit", formats="png",
                                            selection=_uneven_selection(tmp_path, clean),
                                            source_size="32,40", source_anchor="16,32"))
    manifest = _read(tmp_path / "pkg" / "animation.json")
    assert manifest["durationsMs"] == [17, 33, 50] and "tickExpansion" not in manifest
    report = G.export_godot([tmp_path / "pkg"], tmp_path / "godot", name="fx")
    (animation,) = report["animations"]
    fps = E.manifest_fps(manifest)
    assert animation["speed"] == float(fps) and animation["loop"] is False
    assert animation["relativeDurations"] == [float(Fraction(d) * fps / 1000) for d in (17, 33, 50)]
    assert report["durationErrorMs"] <= G.ROUND_TRIP_MS_TOLERANCE


def test_uneven_ticks_export_the_authored_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_webm(monkeypatch)
    clean = _frames(tmp_path / "clean", 3, (40, 110, 200))
    E.build_package(E.PackageOptions.create(clean, tmp_path / "pkg", name="hit", formats="png,webm",
                                            selection=_uneven_selection(tmp_path, clean),
                                            source_size="32,40", source_anchor="16,32", pixel_art=True))
    manifest = _read(tmp_path / "pkg" / "animation.json")
    assert manifest["frameCount"] == 6 and "tickExpansion" in manifest
    report = G.export_godot([tmp_path / "pkg"], tmp_path / "godot", name="fx")
    (animation,) = report["animations"]
    assert (animation["frames"], animation["speed"], animation["relativeDurations"]) == (3, 60.0, [1.0, 2.0, 3.0])
    assert report["textureFilter"] == "nearest" and animation["loop"] is False
    tres = _resource(tmp_path / "godot" / "fx.tres")
    assert len([s for s in tres if s["tag"] == "sub_resource"]) == 3   # only the authored frames
    node = next(s for s in _resource(tmp_path / "godot" / "fx.tscn") if s["tag"] == "node")
    assert node["properties"]["texture_filter"] == G.GODOT_FILTER_2D["nearest"]


def test_refusals_publish_nothing(tmp_path: Path) -> None:
    idle = _package(tmp_path, "idle")
    with pytest.raises(G.GodotExportError, match="share an action name"):
        G.export_godot([idle, idle], tmp_path / "a")
    with pytest.raises(G.GodotExportError, match="default animation"):
        G.export_godot([idle], tmp_path / "a", default="run")
    other = _package(tmp_path, "run", source_size="32,40", source_anchor="16,30")
    with pytest.raises(G.GodotExportError, match="encodedAnchor"):
        G.export_godot([idle, other], tmp_path / "a")
    page = idle / _read(idle / "animation.json")["fallback"]["pages"][0]["file"]
    page.write_bytes(page.read_bytes() + b"\0")
    with pytest.raises(G.GodotExportError, match="changed since the package was made"):
        G.export_godot([idle], tmp_path / "a")
    with pytest.raises(G.GodotExportError, match=r"no animation\.json"):
        G.export_godot([tmp_path], tmp_path / "a")
    assert not (tmp_path / "a").exists()
    (tmp_path / "taken").mkdir()
    with pytest.raises(G.GodotExportError, match="out_dir already exists"):
        G.export_godot([other], tmp_path / "taken")


def test_writer_and_parser_agree() -> None:
    text = G.spriteframes_text([("1_a", 'dir/a "b".png')], [("r", "1_a", (0, 4, 8, 12))], [
        {"name": "hit", "loop": False, "speed": float(Fraction(5000, 417)),
         "frames": [('SubResource("r")', 0.5), ('SubResource("r")', 1.25e-7)]}])
    sections = G.parse_godot_resource(text)
    assert sections[1]["attributes"]["path"] == 'dir/a "b".png'
    assert sections[2]["properties"] == {"atlas": ("ExtResource", ["1_a"]), "region": ("Rect2", [0, 4, 8, 12]),
                                         "filter_clip": True}
    (animation,) = sections[3]["properties"]["animations"]
    assert animation["speed"] == float(Fraction(5000, 417))
    assert [f["duration"] for f in animation["frames"]] == [0.5, pytest.approx(1.25e-7)]
    with pytest.raises(G.GodotExportError, match="start with a"):
        G.parse_godot_resource("junk\n[resource]\n")
    with pytest.raises(G.GodotExportError):
        G.parse_godot_resource("[resource]\nx = {\n")
