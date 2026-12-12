"""序列帧：切帧、对齐、帧检查、预览动图、导出。全部本机处理。"""
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

from galley.core.errors import InputError
from galley.image import sprite_sheet as sprite

RED = (200, 30, 30, 255)


def make_sheet(blobs: Sequence[tuple[int, int, int, int] | None], cols: int = 3, rows: int = 2,
               cell: int = 100) -> Image.Image:
    """造一张序列图：每格一个红色方块，blobs 是它在格子里的（左, 上, 右, 下）；None = 这格空着。"""
    img = Image.new("RGBA", (cols * cell, rows * cell), (255, 255, 255, 0))  # 透明处藏着白色
    for i, box in enumerate(blobs):
        if box is None:
            continue
        ox, oy = (i % cols) * cell, (i // cols) * cell
        img.paste(RED, (ox + box[0], oy + box[1], ox + box[2], oy + box[3]))
    return img


WALK = [(30, 40, 50, 90), (45, 38, 65, 88), (20, 42, 40, 92), (50, 40, 70, 90), (35, 41, 55, 91), (40, 39, 60, 89)]


def test_canvas_follows_layout() -> None:
    assert sprite.canvas_for(2, 2) == (1024, 1024)
    assert sprite.canvas_for(3, 2) == sprite.canvas_for(4, 2) == (1536, 1024)
    assert sprite.canvas_for(2, 3) == (1024, 1536)
    with pytest.raises(InputError, match=r"不支持 5 列 1 行.*2×2、3×2、4×2、2×3"):
        sprite.canvas_for(5, 1)


def test_sheet_brief_spells_out_the_grid() -> None:
    text = sprite.sheet_brief("打击火花", ["亮点", "炸开。"], cols=2, rows=1)
    assert text.startswith("打击火花。这是一张序列图：画面平均分成 2 列 1 行共 2 个同样大的格子")
    assert "第 1 格：亮点；第 2 格：炸开。" in text and "只播一遍" in text
    assert "参考图" not in text and "脚底" not in text
    unit = sprite.sheet_brief("士兵走路。", ["a", "b"], cols=2, rows=1, anchor="bottom", loop=True, same_as_ref=True)
    assert unit.startswith("士兵走路。画的必须是参考图里的同一个人物，服装、兵器、颜色和参考图完全一样。")
    assert "脚底在同一个高度" in unit and "能循环播放" in unit


def test_slice_aligns_by_bottom() -> None:
    spec = sprite.make_spec(cols=3, rows=2, anchor="bottom")
    out = sprite.slice_sheet(make_sheet(WALK), spec, margin=5)
    assert len(out.frames) == 6 and {f.size for f in out.frames} == {out.size}
    assert out.size == (20 + 10, 50 + 10) and out.anchor_point == (15, 55)
    # 每一帧的主体都落在同一个位置：脚底中点对到了对齐点上
    assert {sprite.solid_box(f) for f in out.frames} == {(5, 5, 25, 55)}
    assert out.boxes[1] == (45, 38, 65, 88)


def test_slice_aligns_by_center_and_keeps_biggest() -> None:
    grow = [(45, 45, 55, 55), (20, 30, 80, 70), (40, 10, 60, 30), None]
    out = sprite.slice_sheet(make_sheet(grow, 2, 2), sprite.make_spec(cols=2, rows=2), margin=4)
    assert out.size == (60 + 8, 40 + 8) and out.anchor_point == (34, 24)
    assert sprite.solid_box(out.frames[0]) == (29, 19, 39, 29)  # 小的那帧在正中
    assert sprite.solid_box(out.frames[1]) == (4, 4, 64, 44)  # 最大的那帧四周正好留出边
    assert sprite.solid_box(out.frames[3]) is None  # 空格子给一张空帧，帧数不变


def test_slice_ignores_faint_pixels_and_hidden_colour() -> None:
    img = make_sheet([(40, 40, 60, 60)], 1, 1)
    img.paste((255, 255, 0, 90), (0, 0, 10, 10))  # 透明度 90 的淡雾：不算主体
    out = sprite.slice_sheet(img, sprite.make_spec(cols=1, rows=1), margin=5)
    assert out.size == (30, 30)
    corner = out.frames[0].getpixel((0, 0))
    assert corner == (0, 0, 0, 0)  # 全透明处藏着的白色被清掉了


def test_checks_missing_frame_and_bleed() -> None:
    spec = sprite.make_spec(cols=3, rows=2)
    blobs: list[tuple[int, int, int, int] | None] = list(WALK)
    blobs[4] = None
    blobs[0] = (30, 40, 100, 60)  # 画到了右边那格的边上
    img = make_sheet(blobs)
    img.paste(RED, (100, 45, 110, 55))  # 第 2 格紧挨着分界线也有东西：连在一起了
    issues = sprite.check_frames(img, spec)
    assert [(i["check"], i["frames"]) for i in issues] == [("count", [5]), ("bleed", [1, 2])]
    assert "少了第 5 格" in issues[0]["text"] and "第 1 格和第 2 格连在一起" in issues[1]["text"]
    assert not sprite.passed(issues)
    assert sprite.check_frames(make_sheet(WALK), spec) == []  # center 对齐不查大小


def test_checks_size_jump_only_for_bottom() -> None:
    blobs: list[tuple[int, int, int, int] | None] = list(WALK)
    blobs[3] = (50, 60, 70, 90)  # 第 4 帧只有 30 高，别的都是 50
    img = make_sheet(blobs)
    issues = sprite.check_frames(img, sprite.make_spec(cols=3, rows=2, anchor="bottom"))
    assert [(i["check"], i["level"], i["frames"]) for i in issues] == [("size", "warn", [4]), ("baseline", "info", [])]
    assert "第 4 帧比别的帧矮 40%" in issues[0]["text"] and "最多差 4 像素" in issues[1]["text"]
    assert sprite.passed(issues)  # 大小跳变只是提醒
    assert "! 第 4 帧" in sprite.report(issues) and sprite.report([]) == "帧检查：没有发现问题"
    assert sprite.check_frames(img, sprite.make_spec(cols=3, rows=2, anchor="center")) == []


def test_process_writes_aligned_sheet_and_preview(tmp_path: Path) -> None:
    png = tmp_path / "walk_00001.png"
    make_sheet(WALK).save(png)
    sheet = sprite.process(png, sprite.make_spec(cols=3, rows=2, anchor="bottom", fps=10, loop=True,
                                                 background="#6a994e"))
    assert sheet["aligned"] == "walk_00001.aligned.png" and sheet["preview"] == "walk_00001.preview.gif"
    assert sheet["frames"] == 6 and sheet["ok"] is True and sheet["fps"] == 10 and sheet["loop"] is True
    w, h = sheet["frame_size"]
    with Image.open(tmp_path / sheet["aligned"]) as aligned:
        assert aligned.size == (3 * w, 2 * h)
    with Image.open(tmp_path / sheet["preview"]) as gif:
        # 这张假图对齐后六帧一模一样，动图里被合并成了一帧
        assert gif.format == "GIF" and gif.size == (w, h) and getattr(gif, "n_frames", 1) == 1
        assert gif.convert("RGB").getpixel((0, 0)) == (106, 153, 78)  # 铺在配的底色上
    assert sprite.is_sidecar(tmp_path / sheet["aligned"]) and not sprite.is_sidecar(png)
    assert sprite.spec_from_record({"sheet": sheet}) == sprite.make_spec(
        cols=3, rows=2, anchor="bottom", fps=10, loop=True, background="#6a994e")
    assert sprite.spec_from_record({"prompt": "p"}) is None


def test_preview_timing(tmp_path: Path) -> None:
    grow = [(45, 45, 55, 55), (20, 30, 80, 70), (40, 10, 60, 30), (10, 10, 20, 20)]
    frames = sprite.slice_sheet(make_sheet(grow, 2, 2), sprite.make_spec(cols=2, rows=2)).frames
    once, loop = tmp_path / "once.gif", tmp_path / "loop.gif"
    step = sprite.frame_durations(sprite.make_spec(cols=2, rows=2, fps=20))
    sprite.save_preview(frames, once, durations=step, loop=False)
    sprite.save_preview(frames, loop, durations=step, loop=True)
    custom = tmp_path / "custom.gif"
    sprite.save_preview(frames, custom, durations=[40, 113, 60, 30], loop=True)

    def durations(path: Path) -> list[int]:
        out: list[int] = []
        with Image.open(path) as gif:
            for i in range(getattr(gif, "n_frames", 1)):
                gif.seek(i)
                out.append(int(gif.info["duration"]))
        return out

    assert durations(loop) == [50, 50, 50, 50]
    assert durations(once) == [50, 50, 50, 550]  # 不循环：最后一帧多停半秒
    assert durations(custom) == [40, 110, 60, 30]  # 每帧单独的时长，取到十毫秒


def test_durations_and_peak_go_into_the_frame_info(tmp_path: Path) -> None:
    spec = sprite.make_spec(cols=2, rows=2, durations=sprite.parse_durations("40， 120,60 50"), peak=2)
    assert spec.durations == [40, 120, 60, 50] and sprite.durations_text(spec) == "40,120,60,50"
    assert sprite.sheet_inputs(spec)["durations"] == "40,120,60,50"
    assert sprite.frame_durations(sprite.make_spec(cols=2, rows=2, fps=12)) == [80] * 4
    for bad in ({"durations": [40, 40]}, {"durations": [5, 40, 40, 40]}, {"peak": 5}):
        with pytest.raises(InputError):
            sprite.make_spec(cols=2, rows=2, **bad)
    with pytest.raises(InputError):
        sprite.parse_durations("40,快")
    grow = [(45, 45, 55, 55), (20, 30, 80, 70), (40, 10, 60, 30), (10, 10, 20, 20)]
    png = tmp_path / "hit.png"
    make_sheet(grow, 2, 2).save(png)
    sprite.export_final(png, spec)
    info = json.loads((tmp_path / "hit.frames.json").read_text(encoding="utf-8"))
    assert info["durations_ms"] == [40, 120, 60, 50] and info["peak"] == 2


def test_export_final(tmp_path: Path) -> None:
    png = tmp_path / "walk.png"
    make_sheet(WALK).save(png)
    spec = sprite.make_spec(cols=3, rows=2, anchor="bottom", fps=10, loop=True)
    written = sprite.export_final(png, spec)
    assert written == {"frames_image": str(tmp_path / "walk.frames.png"),
                       "frames_info": str(tmp_path / "walk.frames.json")}
    info = json.loads((tmp_path / "walk.frames.json").read_text(encoding="utf-8"))
    assert info["image"] == "walk.frames.png" and info["frames"] == 6 and info["fps"] == 10 and info["loop"] is True
    assert (info["cols"], info["rows"], info["anchor"]) == (3, 2, "bottom")
    with Image.open(tmp_path / "walk.frames.png") as im:
        assert im.size == (3 * info["frame_width"], 2 * info["frame_height"])
    assert info["anchor_point"] == [info["frame_width"] // 2, info["frame_height"] - 8]
    # 排成一行，再一帧存一张
    written = sprite.export_final(png, spec, layout="row", split=True)
    info = json.loads((tmp_path / "walk.frames.json").read_text(encoding="utf-8"))
    assert (info["cols"], info["rows"]) == (6, 1) and info["files"][0] == "walk.frames/walk_1.png"
    assert sorted(p.name for p in (tmp_path / "walk.frames").iterdir()) == [f"walk_{i}.png" for i in range(1, 7)]
    with pytest.raises(InputError, match="grid（原来的排法）或 row"):
        sprite.export_final(png, spec, layout="column")


def test_bad_spec() -> None:
    with pytest.raises(InputError, match="anchor 只能是 center / bottom"):
        sprite.make_spec(cols=3, rows=2, anchor="top")
    with pytest.raises(InputError, match="底色写法不对"):
        sprite.make_spec(cols=3, rows=2, background="草绿")
