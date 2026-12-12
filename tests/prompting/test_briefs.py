from pathlib import Path

import pytest

from galley.core.errors import InputError
from galley.core.paths import REPO_ROOT
from galley.prompting.briefs import load_briefs, parse_briefs

ROOT = REPO_ROOT


def test_example_briefs_load() -> None:
    b = load_briefs(ROOT / "examples/image/briefs/demo.yaml")
    assert [i.id for i in b.items] == ["warrior", "lady", "elder", "soldier", "granary"]
    assert b.asset_type == "character" and b.prefix == ""
    assert b.find("granary").asset_type == "prop" and b.find("warrior").asset_type is None
    assert b.full_brief(b.find("warrior")).startswith("无名的年轻男性武将")
    # 示例是配套的：清单里的每一项都有对应的标准风格图
    for item in b.items:
        assert (ROOT / "examples/image/refs" / f"{item.id}.png").is_file()


def test_batch_manifest_is_also_a_brief_list() -> None:
    """批量清单里也是 items: [{id, brief}]，多出来的字段忽略，可以直接当描述清单用。"""
    b = load_briefs(ROOT / "examples/batch/smoke.yaml")
    assert [i.id for i in b.items] == ["warrior", "lady", "granary"] and b.prefix == ""
    assert b.full_brief(b.items[0]).startswith("无名的年轻男性武将")


def test_find_unknown_item() -> None:
    b = parse_briefs("items:\n  - {id: a, brief: 甲}\n  - {id: b, brief: 乙}")
    with pytest.raises(InputError, match="没有 'c' 这一项（现有：a、b）"):
        b.find("c")


@pytest.mark.parametrize(("text", "hint"), [
    ("name: 国潮\ndescription: d", "不是一份描述清单"),  # 把风格卡拖错了地方
    ("- a\n- b", "不是一份描述清单"),
    ("items: []", "格式不对"),
    ("items:\n  - {id: a}", "items.0.brief"),
    ("items:\n  - {id: '', brief: x}", "items.0.id"),
    ("items:\n  - {id: a, brief: x}\n  - {id: a, brief: y}", "重复的 id"),
    ("items: [", "不是合法的 YAML"),
])
def test_parse_briefs_rejects(text: str, hint: str) -> None:
    with pytest.raises(InputError, match=hint) as e:
        parse_briefs(text)
    assert e.value.code == "bad_briefs"


def test_load_briefs_file_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="必须是 \\.yaml"):
        load_briefs(tmp_path / "a.txt")
    with pytest.raises(InputError, match="读取描述清单失败"):
        load_briefs(tmp_path / "missing.yaml")


SHEET = """items:
  - id: hit
    cols: 3
    rows: 2
    fps: 20
    brief: 打击火花
    frames: [一, 二, 三, 四, 五%s]
"""


def test_sheet_item() -> None:
    b = parse_briefs(SHEET % ", 六")
    item = b.find("hit")
    spec = item.sheet()
    assert spec is not None and (spec.cols, spec.rows, spec.anchor, spec.loop, spec.fps) == (3, 2, "center", False, 20)
    assert item.canvas() == "1536x1024" and b.asset_type_of(item) == "sprite_sheet"
    text = b.full_brief(item)
    assert text.startswith("打击火花。") and "3 列 2 行共 6 个" in text and "第 6 格：六" in text
    # 普通的项不受影响
    plain = parse_briefs("asset_type: prop\nitems:\n  - {id: a, brief: 甲}")
    assert plain.items[0].sheet() is None and plain.asset_type_of(plain.items[0]) == "prop"
    assert plain.full_brief(plain.items[0]) == "甲"


@pytest.mark.parametrize(("text", "hint"), [
    (SHEET % "", "frames 写了 5 条，3 列 × 2 行应该是 6 条，少了 1 条"),
    (SHEET % ", 六, 七", "多了 1 条"),
    ((SHEET % ", 六").replace("cols: 3", "cols: 5").replace("rows: 2", "rows: 1"), "不支持 5 列 1 行"),
    ((SHEET % ", 六").replace("    rows: 2\n", ""), "hit 是序列帧，还缺 rows"),
    ((SHEET % ", 六").replace("fps: 20", "anchor: top"), "anchor 只能是 center / bottom"),
    ((SHEET % ", ''"), "frames 的第 6 条是空的"),
])
def test_sheet_item_errors(text: str, hint: str) -> None:
    with pytest.raises(InputError, match=hint):
        parse_briefs(text)


def test_example_sprite_briefs_load() -> None:
    b = load_briefs(ROOT / "examples/image/briefs/sprite_demo.yaml")
    assert [i.id for i in b.items] == ["hit_arrow", "soldier_walk"]
    assert all(i.sheet() is not None for i in b.items) and b.find("soldier_walk").same_as_ref
