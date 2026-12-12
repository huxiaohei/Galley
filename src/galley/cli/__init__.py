"""galley 命令行入口。

约定：stdout 只放结果（--json 时恰好一个 JSON 对象），进度与错误说明走 stderr；
退出码见 CLAUDE.md（0/2/3/4/5/6/9/130）。每组子命令一个文件，在 commands/ 下。
"""
from galley.cli import common, preset
from galley.cli._apps import app
from galley.cli.commands import anim, batch, comfy, config, image, run, sound

__all__ = ["anim", "app", "batch", "comfy", "common", "config", "image", "main", "preset", "run", "sound"]


def main() -> None:
    app()
