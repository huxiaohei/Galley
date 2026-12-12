"""和图片无关的文件基础设施：不覆盖的发布、原子写入、文件锁、JSON 读写、哈希、清单里的相对路径、进度行。

动画算法（`galley.anim`）和像素工具（`galley.image.pixel`）写结果时都走这里：

- 发布：`staged_output` 在目标旁边建一个暂存目录，干完活再整体改名过去；中途出错就删掉暂存目录，
  目标从不出现半成品。`publish_file_no_replace` 发布单个文件，同样不覆盖已有的。
- JSON：`write_json` 写 UTF-8、缩进 2、末尾换行，拒绝 NaN；`read_json` / `parse_json` 认带 BOM 的
  UTF-8，`strict=True` 时还拒绝重复的键和 NaN、Infinity。
- 清单里的路径：`manifest_path` 给出相对清单目录的 POSIX 路径，跨盘时只留文件名；`file_ref`
  给出 `{"path", "sha256", "bytes"}`。清单里从不写绝对路径。
- `file_lock`：跨线程、跨进程的独占锁，读改写共享的 JSON 文件时用。
- `Progress`：每个阶段往进度文件追加一行 JSON，给外面的宿主程序看进度。

上游：agent-sprite-forge 0.7.0 的 shared/forge_core.py（和像素无关的那一半；像素的那一半在
`galley.image.raster`）。
"""

from __future__ import annotations

import contextlib
import ctypes
import decimal
import errno
import functools
import hashlib
import json
import math
import operator
import os
import re
import secrets
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import IO, Any

import numpy as np

PROGRESS_ENV = "FORGE_PROGRESS_FILE"
LOCK_TIMEOUT_S = 120.0
REPLACE_RETRY_S = 2.0  # write_json(no_clobber=False) waits this long for Windows readers holding the target open

type StrPath = str | os.PathLike[str]
type RoundValue = int | float | Fraction | decimal.Decimal | np.integer[Any] | np.floating[Any]

_CHUNK = 1 << 20


# --------------------------------------------------------------------------- 控制台文字和时间

_ASCII_MAP = str.maketrans({
    "\u2192": "->", "\u2190": "<-", "\u2194": "<->", "\u21d2": "=>",
    "\u2014": "-", "\u2013": "-", "\u2212": "-",
    "\u00d7": "x", "\u00b7": ".", "\u2026": "...",
    "\u2264": "<=", "\u2265": ">=", "\u2260": "!=", "\u2248": "~", "\u00b1": "+/-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ",
})


def ascii_text(text: str) -> str:
    """换成控制台安全的 ASCII。

    箭头、破折号、乘号、中点和常见排版符号写成 `->`、`-`、`x`、`.`，其余字符转义成 `\\uXXXX`。
    """
    return str(text).translate(_ASCII_MAP).encode("ascii", "backslashreplace").decode("ascii")


def utc_timestamp(moment: datetime | None = None) -> str:
    """带毫秒的 RFC 3339 UTC 时间，如 `2026-10-05T12:00:00.000Z`。

    `moment` 默认是现在；带时区的先换成 UTC，不带时区的当作已经是 UTC。
    """
    if moment is None:
        moment = datetime.now(UTC)
    elif moment.utcoffset() is not None:
        moment = moment.astimezone(UTC)
    return (f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}T{moment.hour:02d}:{moment.minute:02d}:"
            f"{moment.second:02d}.{moment.microsecond // 1000:03d}Z")


# --------------------------------------------------------------------------- 取整

_HALF = Fraction(1, 2)
_DECIMAL_HALF = decimal.Decimal("0.5")


def round_half_up(value: RoundValue) -> int:
    """四舍五入到整数，一半往上进：`floor(value + 1/2)`，2.5 -> 3，-2.5 -> -2（MAP-21, D30）。

    从不用银行家舍入。整数原样返回；Fraction 和 Decimal 精确计算；浮点数（含 numpy 浮点）按
    `floor(value + 0.5)` 在浮点里算，和上游各处的私有副本完全一样，所以 0.49999999999999994 会得 1，
    要精确的时间请传 Fraction。NaN 抛 ValueError，无穷大抛 OverflowError。
    """
    if isinstance(value, (int, np.integer)):  # numbers.Integral for every accepted type
        return int(value)
    if isinstance(value, Fraction):
        return math.floor(value + _HALF)
    if isinstance(value, decimal.Decimal):
        return math.floor(value + _DECIMAL_HALF)
    return math.floor(value + 0.5)


# --------------------------------------------------------------------------- 进度和锁

class Progress:
    """给宿主程序报阶段：每次一行 JSON，追加到进度文件。

    文件取 `path`，没给时取环境变量 `FORGE_PROGRESS_FILE`；两个都没有就什么也不做。每次追加
    `{"t", "tool", "stage", "done", "total", "message"}`（forge.progress.v1：`t` 是 RFC 3339 UTC 时间，
    `done`、`total` 是计数或 null，`message` 是不超过 300 字符的 ASCII 文字或 null）并立即刷盘，宿主可以
    边跑边读。和上一行完全相同的调用跳过。写不进去时往 stderr 打一行 `warning:` 并关掉自己，从不让
    任务失败。线程安全。
    """

    def __init__(self, tool: str, path: StrPath | None = None) -> None:
        raw = str(path).strip() if path is not None else os.environ.get(PROGRESS_ENV, "").strip()
        self.tool = str(tool)
        self.path: Path | None = Path(raw) if raw else None
        self._last: tuple[str, int | None, int | None, str | None] | None = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def __call__(self, stage: str, done: int | None = None, total: int | None = None,
                 message: str | None = None) -> None:
        if self.path is None:
            return
        key = (stage, done, total, message)
        with self._lock:
            if key == self._last or self.path is None:
                return
            self._last = key
            line = {"t": utc_timestamp(), "tool": self.tool, "stage": str(stage),
                    "done": None if done is None else int(done), "total": None if total is None else int(total),
                    "message": None if message is None else ascii_text(str(message))[:300]}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(line, ensure_ascii=True, allow_nan=False) + "\n")
                    stream.flush()
            except (OSError, ValueError) as error:
                print(ascii_text(f"warning: the progress file {self.path.name} cannot be written "
                                 f"({type(error).__name__}); progress is off for this run"), file=sys.stderr)
                self.path = None


_LOCK_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}
_HELD = threading.local()

if sys.platform == "win32":
    import msvcrt

    def _try_lock(handle: IO[bytes]) -> bool:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(handle: IO[bytes]) -> bool:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _unlock(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def file_lock(path: StrPath, *, timeout: float = LOCK_TIMEOUT_S) -> Iterator[None]:
    """对锁文件 `path` 加独占锁（不存在就建，从不删除）。

    本进程的线程按路径排队，别的进程靠操作系统对文件第一个字节的锁（Windows 用 msvcrt，其他用
    flock），轮询到 `timeout` 秒还拿不到就抛 TimeoutError。同一线程可以重入。读改写共享的 JSON 文件
    时，读、改、写都放在同一个 `with` 里。
    """
    key = os.path.normcase(os.path.abspath(os.fspath(path)))
    held: dict[str, int] | None = getattr(_HELD, "keys", None)
    if held is None:
        held = {}
        _HELD.keys = held
    if held.get(key):
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
        return
    with _LOCK_GUARD:
        thread_lock = _LOCKS.setdefault(key, threading.Lock())
    deadline = time.monotonic() + max(0.0, float(timeout))
    if not thread_lock.acquire(timeout=max(0.0, float(timeout))):
        raise TimeoutError(f"{Path(key).name} stayed locked for {timeout:g} s")
    try:
        Path(key).parent.mkdir(parents=True, exist_ok=True)
        with open(key, "a+b") as handle:
            while not _try_lock(handle):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{Path(key).name} is locked by another process (waited {timeout:g} s)")
                time.sleep(0.05)
            held[key] = 1
            try:
                yield
            finally:
                held.pop(key, None)
                _unlock(handle)
    finally:
        thread_lock.release()


# --------------------------------------------------------------------------- 哈希、路径和 JSON

def sha256_bytes(data: bytes) -> str:
    """一段字节的 sha256（十六进制小写）。"""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: StrPath) -> str:
    """一个文件的 sha256（十六进制小写），分块读，不一次读进内存。"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_path(path: StrPath, base: StrPath) -> str:
    """`path` 相对目录 `base` 的 POSIX 路径（MAP-24）。

    `base` 传放清单的目录，不是清单文件本身。在 staged_output() 里暂存目录和最终目录同在一个父目录下，
    传哪个结果都一样。没有相对路径可走（Windows 上的另一个盘）时返回绝对的 POSIX 路径。
    """
    target = Path(path).resolve()
    try:
        return Path(os.path.relpath(target, Path(base).resolve())).as_posix()
    except ValueError:
        return target.as_posix()


# common.schema.json relPath: no leading slash, no drive letter or URL scheme, no backslash.
_REL_PATH = re.compile(r"^(?!/)(?![A-Za-z][A-Za-z0-9+.-]*:)[^\\]+$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def manifest_path(path: StrPath, base: StrPath) -> str:
    """清单（放在目录 `base` 里）记录 `path` 时用的相对路径（MAP-24, D30）。

    portable_path() 的结果是合法的相对路径（common.schema.json 的 relPath）时就用它；否则（另一个盘或
    UNC 共享，portable_path 给的是绝对路径）只留文件名，由调用方在旁边记下的 sha256 绑定内容。清单里
    从不写绝对路径。名字是空、`.` 或 `..` 时取解析后路径的名字；仍然不是合法相对路径的名字（POSIX 上的
    `a:b`、`a\\b`）抛 ValueError。
    """
    relative = portable_path(path, base)
    if _REL_PATH.match(relative):
        return relative
    name = Path(path).name
    if name in ("", ".", ".."):
        name = Path(path).resolve().name
    if name in ("", ".", "..") or not _REL_PATH.match(name):
        raise ValueError(f"{Path(path).as_posix()} has no relative route from {Path(base).as_posix()} and its "
                         "name cannot be stored as a manifest-relative path; rename or move the file.")
    return name


def file_ref(path: StrPath, base: StrPath, *, sha256: str | None = None,
             size: int | None = None) -> dict[str, Any]:
    """清单（放在目录 `base` 里）引用 `path` 时写的 `{"path", "sha256", "bytes"}`。

    `path` 按 manifest_path() 处理。`sha256` 和 `size` 默认取文件本身的；手上已经有（比如刚读或刚写的
    字节）就传进来，引用就绑定到那份内容。传入的摘要转成小写，必须是 64 位十六进制。
    """
    path = Path(path)
    if sha256:
        digest = str(sha256).lower()
        if not _SHA256_HEX.match(digest):
            raise ValueError(f"sha256 must be 64 hexadecimal digits; got {sha256!r}.")
    else:
        digest = sha256_file(path)
    if size is None:
        length = path.stat().st_size
    else:
        length = operator.index(size)
        if length < 0:
            raise ValueError(f"size must be >= 0; got {size!r}.")
    return {"path": manifest_path(path, base), "sha256": digest, "bytes": length}


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not a finite JSON number")
    return value


def parse_json(data: bytes | bytearray | memoryview | str, *, strict: bool = False) -> Any:
    """解析一段 JSON；字节按 UTF-8 解码，有没有 BOM 都行（`utf-8-sig`，D28）。

    字符串开头也可以带 BOM（U+FEFF）。`strict` 另外拒绝 JSON 不允许、Python 的 json 模块却接受的
    东西：重复的键、`NaN`/`Infinity`/`-Infinity`，以及大到溢出成无穷的数字（`1e999`），所以严格读进来的
    文档一定能被 write_json 写回去。出错抛 ValueError（json.JSONDecodeError、UnicodeDecodeError 都是它的
    子类），不带文件名，由调用方补上。
    """
    if isinstance(data, (bytes, bytearray, memoryview)):
        text = bytes(data).decode("utf-8-sig")
    elif isinstance(data, str):
        text = data.removeprefix("\ufeff")
    else:
        raise TypeError(f"parse_json needs bytes or str; got {type(data).__name__}.")
    if not strict:
        return json.loads(text)
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_no_constant,
                      parse_float=_finite_float)


def read_json(path: StrPath, *, strict: bool = False) -> Any:
    """按 UTF-8 读 JSON 文件，允许 BOM（D28：PowerShell 5.1 会写 BOM）；见 parse_json。

    文件不存在或读不了时原样抛 OSError；解码和语法问题抛 ValueError，不带文件名。
    """
    return parse_json(Path(path).read_bytes(), strict=strict)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    hint = "; store paths with portable_path()" if isinstance(value, os.PathLike) else ""
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable{hint}")


def json_bytes(data: Any) -> bytes:
    """write_json 会写下的确切字节（调用方可以在落盘前先算哈希）。"""
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
            + "\n").encode("utf-8")


def replace_file(source: StrPath, target: StrPath, *, retry_s: float = REPLACE_RETRY_S) -> None:
    """用 os.replace 把 `source` 换到 `target`；Windows 上遇到共享冲突时最多重试 `retry_s` 秒。

    Windows 上只要有进程开着目标文件（普通的 `open()` 不共享删除权限），改名就会抛 PermissionError
    （WinError 5 或 32），比如宿主在给文件夹建索引时工具正在重写状态文件。这类读者只占用几毫秒，所以
    短暂退避后重试。其他系统、其他错误就是 os.replace。
    """
    deadline = time.monotonic() + max(0.0, float(retry_s))
    delay = 0.002
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 0.025)   # many short tries: a busy reader leaves short gaps


def write_json(path: StrPath, data: Any, *, no_clobber: bool = True) -> None:
    """写 UTF-8 JSON（缩进 2、`ensure_ascii=False`、末尾换行）。

    numpy 的标量和数组会转换；拒绝 NaN 和无穷，让浏览器这类严格的读者也能读。`no_clobber` 时文件已存在
    就抛 FileExistsError；否则原子替换（replace_file：Windows 上有读者开着文件时最多等 REPLACE_RETRY_S 秒）。
    """
    payload = json_bytes(data)
    path = Path(path)
    if no_clobber:
        with open(path, "xb") as stream:
            try:
                stream.write(payload)
            except BaseException:
                stream.close()
                path.unlink(missing_ok=True)
                raise
        return
    temporary = _create_unique(path.parent, f".{path.name}.", ".tmp")
    try:
        temporary.write_bytes(payload)
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------- 发布

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1  # linux/fs.h
_RENAME_EXCL = 4  # macOS stdio.h, for renamex_np
_NO_ATOMIC_RENAME = frozenset(
    code for code in (errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", None),
                      getattr(errno, "EOPNOTSUPP", None))
    if code is not None
)


def _create_unique(parent: Path, prefix: str, suffix: str = "", *, directory: bool = False) -> Path:
    """Create an empty file or directory with a random unused name, honouring the umask."""
    for _ in range(100):
        candidate = parent / f"{prefix}{secrets.token_hex(4)}{suffix}"
        try:
            if directory:
                os.mkdir(candidate)
            else:
                os.close(os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
                                 0o666))
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(errno.EEXIST, "Could not create a unique staging name", str(parent))


@functools.lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def _rename_noreplace(source: Path, target: Path) -> None:
    """Rename atomically, refusing any existing ``target``; failures raise OSError with errno set."""
    if os.name == "nt":
        os.rename(source, target)  # MoveFileEx without REPLACE_EXISTING refuses even an empty directory
        return
    try:
        libc = _libc()
    except OSError as error:
        raise OSError(errno.ENOSYS, f"libc unavailable: {error}", str(target)) from error
    argtypes: list[type[ctypes.c_int | ctypes.c_char_p | ctypes.c_uint]]
    arguments: tuple[int | bytes, ...]
    if sys.platform.startswith("linux"):
        rename = getattr(libc, "renameat2", None)
        argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        arguments = (_AT_FDCWD, os.fsencode(source), _AT_FDCWD, os.fsencode(target), _RENAME_NOREPLACE)
    elif sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments = (os.fsencode(source), os.fsencode(target), _RENAME_EXCL)
    else:
        rename = None
        argtypes, arguments = [], ()
    if rename is None:
        raise OSError(errno.ENOSYS, "No atomic no-replace rename on this platform", str(target))
    rename.argtypes = argtypes
    rename.restype = ctypes.c_int
    if rename(*arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def _publish_by_exclusive_mkdir(stage: Path, final: Path) -> None:
    """Fallback publish: exclusive mkdir, move the children, remove the stage.

    The mkdir refuses anything that already exists. Until the last child has
    moved, other processes can see ``final`` partially populated, and a process
    that writes into the brand-new ``final`` in that window can collide with a
    child. On failure the moved children are returned to ``stage``.
    """
    os.mkdir(final)
    moved: list[tuple[Path, Path]] = []
    try:
        for child in sorted(stage.iterdir()):
            target = final / child.name
            os.rename(child, target)
            moved.append((target, child))
        os.rmdir(stage)
    except BaseException:
        for target, child in reversed(moved):
            with contextlib.suppress(OSError):
                os.rename(target, child)
        with contextlib.suppress(OSError):
            os.rmdir(final)
        raise


def publish_directory_no_replace(stage: StrPath, final: StrPath) -> None:
    """把做好的目录 `stage` 发布成 `final`，从不替换已有的东西（F-03）。

    `stage` 必须和 `final` 在同一个文件系统上（staged_output() 就建在 `final` 旁边）。系统有"不替换的改名"
    时改名是原子的：Windows 的 os.rename、Linux 的 renameat2(RENAME_NOREPLACE)、macOS 的
    renamex_np(RENAME_EXCL)。这个原语报 EINVAL、ENOTSUP 或 ENOSYS 时（WSL 的 /mnt/c、部分网络文件系统、
    老内核）退回"独占建目录再逐个挪进去"，那不是原子的。`final` 已存在（哪怕是别的进程抢先建的空目录）
    一律抛 FileExistsError，`stage` 原样不动。
    """
    stage, final = Path(stage), Path(final)
    if os.path.lexists(final):
        raise FileExistsError(errno.EEXIST, "Refusing to replace existing output", str(final))
    try:
        _rename_noreplace(stage, final)
    except OSError as error:
        if error.errno not in _NO_ATOMIC_RENAME:
            raise
        _publish_by_exclusive_mkdir(stage, final)


def _copy_exclusive(source: Path, destination: Path) -> None:
    """Copy into a file that must not exist yet (open 'xb'), fsync, remove our partial copy on failure."""
    created = False  # only a file this call created is removed, never one that already existed
    with open(source, "rb") as input_file:
        try:
            with open(destination, "xb") as output_file:
                created = True
                shutil.copyfileobj(input_file, output_file, _CHUNK)
                output_file.flush()
                os.fsync(output_file.fileno())
        except BaseException:
            if created:
                destination.unlink(missing_ok=True)
            raise


def publish_file_no_replace(src: StrPath, dst: StrPath) -> None:
    """把 `src` 的完整副本发布成 `dst`，从不替换已有的 `dst`。

    副本先写在 `dst` 旁边并 fsync，再硬链接到位，读者要么看不到，要么看到整个文件。没有硬链接的地方
    （FAT/exFAT、部分网络或 WSL 挂载）退回独占的 `open('xb')` + fsync，仍然不会替换，但可能被看到写了
    一半。`src` 留在原处。一次发布多个附带文件的调用方，后面失败时要自己撤回已经发布的。
    """
    src, dst = Path(src), Path(dst)
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "Refusing to replace existing file", str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = _create_unique(dst.parent, f".{dst.name}.", ".staged")
    try:
        with open(src, "rb") as input_file, open(temporary, "wb") as output_file:
            shutil.copyfileobj(input_file, output_file, _CHUNK)
            output_file.flush()
            os.fsync(output_file.fileno())
        try:
            os.link(temporary, dst)
        except FileExistsError:
            raise
        except (OSError, AttributeError, NotImplementedError):
            _copy_exclusive(temporary, dst)
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def staged_output(final: StrPath, prefix: str = "") -> Iterator[Path]:
    """在 `final` 旁边新建一个暂存目录交给调用方；正常退出时把它发布成 `final`。

    `final` 必须不存在。活和质检都在暂存目录里做。出任何异常（包括发布失败）都删掉暂存目录，`final`
    不会出现，失败的任务什么也不留下。暂存目录和 `final` 同一个父目录，在里面算的相对路径到发布后仍然有效。
    """
    final = Path(final)
    if final.name in ("", ".", ".."):
        raise ValueError(f"Output directory needs a name: {final}")
    final = final.parent.resolve() / final.name
    if os.path.lexists(final):
        raise FileExistsError(errno.EEXIST, "Refusing to replace existing output", str(final))
    final.parent.mkdir(parents=True, exist_ok=True)
    stage = _create_unique(final.parent, f".{prefix}{final.name}.stage-", directory=True)
    try:
        yield stage
        publish_directory_no_replace(stage, final)
    finally:
        if os.path.lexists(stage):
            shutil.rmtree(stage, ignore_errors=True)
