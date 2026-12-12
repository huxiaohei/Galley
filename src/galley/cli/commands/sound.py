"""galley compare：把几条音效的波形频谱图拼成一张对照图。"""
from __future__ import annotations

from pathlib import Path

import typer

from galley.cli import common
from galley.cli._apps import app
from galley.core import records
from galley.sound import candidates


# ---------------------------------------------------------------- compare（音效对照图）
@app.command("compare")
def compare(
    files: list[Path] = typer.Argument(..., help="几条音效候选（.wav，旁边要有同名 .json）"),
    out: Path | None = typer.Option(None, "--out", help="对照图存到哪里，默认是第一条旁边的 <名>_compare.png"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """把几条音效的波形频谱图竖着拼成一张对照图，给听不了声音的人比较。本机处理，不花钱。"""
    def body() -> None:
        wavs = [records.checked_asset(f, (".wav",)) for f in files]
        dest = (out or wavs[0].with_name(f"{records.base_name(wavs[0])}_compare.png")).expanduser()
        candidates.compare_image(wavs).save(dest, format="PNG")
        if as_json:
            common.emit_json({"ok": True, "path": str(dest), "files": [str(w) for w in wavs], "cost": 0.0})
        else:
            typer.echo(str(dest))

    common.guarded(as_json, body)


