import os
from pathlib import Path

import pytest

from galley.core import media
from galley.core.errors import InputError


def tool(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    os.chmod(path, 0o755)
    return path


def test_configured_ffmpeg_and_its_ffprobe(tmp_path: Path) -> None:
    ffmpeg = tool(tmp_path / "bin" / "ffmpeg")
    assert media.find_ffmpeg(str(ffmpeg)) == str(ffmpeg)
    with pytest.raises(InputError) as e:
        media.find_ffprobe(str(ffmpeg))
    assert "ffprobe" in e.value.message
    probe = tool(tmp_path / "bin" / "ffprobe")
    assert media.find_ffprobe(str(ffmpeg)) == str(probe)


def test_falls_back_to_homebrew_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _n: None)
    brew = tool(tmp_path / "brew" / "ffprobe")
    monkeypatch.setattr(media, "FFMPEG_DIRS", (str(tmp_path / "none"), str(brew.parent)))
    assert media.find_ffprobe() == str(brew)
    with pytest.raises(InputError) as e:
        media.find_ffmpeg(purpose="解码不了视频", hint="或者换一台机器")
    assert e.value.code == "no_ffmpeg" and "解码不了视频" in e.value.message and "换一台机器" in e.value.message
