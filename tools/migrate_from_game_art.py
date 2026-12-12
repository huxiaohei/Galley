"""把旧版（包名 game_art、命令 ga）留下的配置、预设和记录迁到 Galley 的新名字。

用法（只用标准库，系统自带的 python 就能跑）：

    python tools/migrate_from_game_art.py                       # 只看要改什么，不动任何文件
    python tools/migrate_from_game_art.py --apply               # 真的改
    python tools/migrate_from_game_art.py --project ../游戏项目  # 连同游戏项目里的预设、清单、记录一起看

做三件事：
1. 配置目录：~/.game_art/ 下的文件**复制**到 ~/.galley/（旧目录原样留着：还在用旧版的项目仍然读它）。
   config.yaml 里的环境变量名和 data_dir 跟着改；.env 只改变量名，不读出、不打印密钥的值。
   ~/.galley/ 里已有的同名文件不覆盖。
2. 游戏项目（--project，可写多个）：.json 和 .yaml 里的旧名字换成新的——节点类 GA* → Galley*、数据类型 GA_* → GALLEY_*、
   页面字段 ga_* → galley_*、临时目录 game_art_* → galley_*、后台接口 /game_art/ → /galley/，以及仓库里搬了家的
   示例和工作流路径（@repo/examples/style_cards/ → @repo/examples/image/style_cards/ 等）。改之前把原文件备份到
   <项目>/_migrate_backup_<时间>/ 下，目录结构不变。
3. ComfyUI 里的旧链接（custom_nodes/game_art_nodes、侧边栏的 game_art/、GameArt/）不在这里处理，
   运行 galley comfy install 时会去掉。
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

OLD_HOME = Path.home() / ".game_art"
NEW_HOME = Path.home() / ".galley"
ENV_NAMES = {"COMFYUI_LLM_BASE_KEY": "GALLEY_API_KEY", "COMFYUI_LLM_BASE_URL": "GALLEY_BASE_URL",
             "GAME_ART_CONFIG": "GALLEY_CONFIG", "GA_E2E": "GALLEY_E2E"}
NODE_CLASSES = ("QCReview", "SaveAsset", "CloudGenerate", "PromptExpand", "ReferenceImages", "StyleCard", "CloudEdit",
                "RemoveBackground", "SoundGenerate", "SaveSound", "SoundProcess", "ReferenceAnalyze",
                "ComposeTemplate", "SpriteSheet", "QCScore", "MakeSeamless")
WORKFLOWS = {"text_to_asset_qc": "image", "text_to_asset": "image", "ref_to_asset": "image", "style_samples": "image",
             "seamless_texture": "image", "compose_template": "image", "sprite_sheet": "image",
             "sound_effect": "sound"}
SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".godot", ".import"}
Rule = tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]


def _rules() -> list[Rule]:
    classes = "|".join(NODE_CLASSES)
    wf = "|".join(sorted(WORKFLOWS, key=len, reverse=True))
    return [
        (re.compile(rf"\bGA({classes})\b"), r"Galley\1"),
        (re.compile(rf"\bGA ({'|'.join(_spaced(c) for c in NODE_CLASSES)})\b"), r"Galley \1"),
        (re.compile(r"\bGA_(META|REFS|STYLE)\b"), r"GALLEY_\1"),
        (re.compile(r"\bga_(qc_panel|qc|files|id|sound|briefs|sheet|final_cleanup)\b"), r"galley_\1"),
        (re.compile(r"\bgame_art_(qc|sheet|preview|sound)\b"), r"galley_\1"),
        (re.compile(r"/game_art/(style_card|choose_folder|save_as|save_final|briefs)\b"), r"/galley/\1"),
        (re.compile(r"examples/(style_cards|briefs|refs|layouts|fonts)\b"), r"examples/image/\1"),
        (re.compile(r"examples/sfx/"), "examples/sound/"),
        (re.compile(r"examples/manifests/"), "examples/batch/"),
        (re.compile(rf"workflows/({wf})\.json"), lambda m: f"workflows/{WORKFLOWS[m.group(1)]}/{m.group(1)}.json"),
    ]


def _spaced(name: str) -> str:
    """CloudGenerate → "Cloud Generate"，QCReview → "QC Review"（显示名里的写法）。"""
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=QC)(?=[A-Z][a-z])", " ", name)


def rewrite_text(text: str, rules: list[Rule] | None = None) -> tuple[str, int]:
    """按规则替换，返回新文本和替换了几处。"""
    count = 0
    for pattern, repl in rules or _rules():
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def rewrite_config(text: str) -> tuple[str, int]:
    """config.yaml：环境变量名和 ~/.game_art 换成新的。"""
    count = 0
    for old, new in ENV_NAMES.items():
        text, n = re.subn(rf"\b{old}\b", new, text)
        count += n
    text, n = re.subn(r"~/\.game_art\b", "~/.galley", text)
    return text, count + n


def rewrite_env(text: str) -> tuple[str, int]:
    """.env：只改每行等号左边的变量名，值原样保留（这里不读值的内容，也不打印）。"""
    out: list[str] = []
    count = 0
    for line in text.splitlines(keepends=True):
        m = re.match(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*=)", line)
        if m and m.group(2) in ENV_NAMES:
            out.append(m.group(1) + ENV_NAMES[m.group(2)] + line[m.end(2):])
            count += 1
        else:
            out.append(line)
    return "".join(out), count


def plan_home(old: Path = OLD_HOME, new: Path = NEW_HOME) -> list[dict[str, object]]:
    """要从旧配置目录复制哪些文件、各改几处；目标已存在的标成 skip。"""
    if not old.is_dir():
        return []
    steps: list[dict[str, object]] = []
    for src in sorted(p for p in old.rglob("*") if p.is_file()):
        rel = src.relative_to(old)
        dest = new / rel
        changes = 0
        if rel.name == ".env":
            changes = rewrite_env(src.read_text(encoding="utf-8"))[1]
        elif rel.name.startswith("config.yaml"):
            changes = rewrite_config(src.read_text(encoding="utf-8"))[1]
        steps.append({"src": src, "dest": dest, "changes": changes, "skip": dest.exists()})
    return steps


def apply_home(steps: Iterable[dict[str, object]]) -> None:
    for st in steps:
        if st["skip"]:
            continue
        src, dest = Path(str(st["src"])), Path(str(st["dest"]))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.name == ".env":
            dest.write_text(rewrite_env(src.read_text(encoding="utf-8"))[0], encoding="utf-8")
            dest.chmod(src.stat().st_mode & 0o777)
        elif src.name.startswith("config.yaml"):
            dest.write_text(rewrite_config(src.read_text(encoding="utf-8"))[0], encoding="utf-8")
        else:
            shutil.copy2(src, dest)


def _project_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS or part.startswith("_migrate_backup_") for part in p.relative_to(root).parts):
            continue
        if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"}:
            yield p


def plan_project(root: Path) -> list[tuple[Path, int]]:
    """项目里哪些文件有旧名字、各几处。"""
    out: list[tuple[Path, int]] = []
    for p in _project_files(root):
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        n = rewrite_text(text)[1]
        if n:
            out.append((p, n))
    return out


def apply_project(root: Path, files: list[tuple[Path, int]], stamp: str) -> Path | None:
    if not files:
        return None
    backup = root / f"_migrate_backup_{stamp}"
    for p, _n in files:
        dest = backup / p.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        p.write_text(rewrite_text(p.read_text(encoding="utf-8"))[0], encoding="utf-8")
    return backup


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="把旧版 game_art 的配置、预设和记录迁到 Galley 的新名字（默认只预览）")
    ap.add_argument("--apply", action="store_true", help="真的改；不加时只打印要做的改动")
    ap.add_argument("--project", action="append", default=[], type=Path, help="游戏项目目录，可写多个")
    ap.add_argument("--old-home", type=Path, default=OLD_HOME, help=argparse.SUPPRESS)
    ap.add_argument("--new-home", type=Path, default=NEW_HOME, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    verb = "已" if args.apply else "将"

    steps = plan_home(args.old_home, args.new_home)
    if not steps:
        print(f"没有旧配置目录 {args.old_home}，跳过。")
    else:
        print(f"配置目录：{args.old_home} → {args.new_home}（复制，旧目录不动）")
        for st in steps:
            note = "已存在，不覆盖" if st["skip"] else (f"改 {st['changes']} 处名字" if st["changes"] else "原样复制")
            print(f"  {Path(str(st['src'])).name}：{note}")
        if args.apply:
            apply_home(steps)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for given in args.project:
        root = given.expanduser().resolve()
        if not root.is_dir():
            print(f"项目目录不存在：{root}", file=sys.stderr)
            return 3
        files = plan_project(root)
        print(f"项目 {root}：{len(files)} 个文件有旧名字")
        for p, n in files:
            print(f"  {p.relative_to(root)}：{n} 处")
        if args.apply:
            backup = apply_project(root, files, stamp)
            if backup:
                print(f"  原文件{verb}备份到 {backup}")
    if not args.apply:
        print("这是预览，没有改任何文件；确认后加 --apply 再运行一次。")
    print("ComfyUI 里的旧链接请运行 galley comfy install 处理，然后重启 ComfyUI。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
