"""过渡用：还没改造的动画模块的命令行外壳（错误约定、退出码）。

上游每个工具都是一个命令行脚本，`main()` 外面包一层 run_cli。改造成库函数后这些都不再需要，
这个文件会随最后一个命令行入口一起删掉；新代码不要用它。

上游：agent-sprite-forge 0.7.0 的 shared/forge_core.py（命令行那一部分）。
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from PIL import Image

from galley.core.files import ascii_text

CLI_EXPECTED_ERRORS: tuple[type[BaseException], ...] = (OSError, ValueError, Image.DecompressionBombError)
EXIT_PUBLISHED_FAIL = 4  # the output WAS published (for diagnosis) and its status is fail; see run_cli


def utf8_stdio() -> None:
    """Make stdout and stderr UTF-8 with backslash escapes (F-14)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(ValueError, OSError):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def _debugging() -> bool:
    return os.environ.get("FORGE_DEBUG", "") not in ("", "0")


def run_cli(main: Callable[..., Any], argv: Sequence[str] | None = None, *,
            expected: tuple[type[BaseException], ...] = CLI_EXPECTED_ERRORS) -> int:
    """Run a CLI ``main`` with the forge error convention and return its exit status (D26, D27).

    SystemExit passes through; an ``expected`` error prints ``error: <message>`` and returns 1; any other
    exception prints ``error: internal error (<Type>: <message>)`` and returns 1; Ctrl+C returns 130.
    ``FORGE_DEBUG=1`` re-raises.
    """
    utf8_stdio()
    try:
        status = main() if argv is None else main(argv)
        return 0 if status is None else int(status)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        if _debugging():
            raise
        print("error: interrupted", file=sys.stderr)
        return 130
    except BaseException as error:
        if _debugging():
            raise
        if isinstance(error, expected):
            message = str(error) or type(error).__name__
        else:
            message = f"internal error ({type(error).__name__}: {error})"
        print(ascii_text(f"error: {message}"), file=sys.stderr)
        return 1
