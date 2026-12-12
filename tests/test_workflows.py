import json
from pathlib import Path
from typing import Any

import pytest
import torch

from galley.comfyapi.workflow import apply_sets, load_workflow
from galley.core.paths import REPO_ROOT, resolve_repo_path
from galley.nodes import NODE_CLASS_MAPPINGS
from galley.nodes import registry as nodes

WF_DIR = REPO_ROOT / "workflows"
WORKFLOW_FILES = sorted(WF_DIR.rglob("*.json"))
NAMES = [f"{f.parent.name}/{f.stem}" for f in WORKFLOW_FILES]
BUILTINS: dict[str, Any] = {
    "LoadImage": {"required": {"image": ("STRING",)}, "returns": ("IMAGE", "MASK")},
    "PreviewAny": {"required": {"source": ("*",)}, "returns": ("STRING",)},  # ComfyUI 自带：把任意值显示成文字
    "PreviewImage": {"required": {"images": ("IMAGE",)}, "returns": ()},  # ComfyUI 自带：预览图像
    "PreviewAudio": {"required": {"audio": ("AUDIO",)}, "returns": ("AUDIO",)},  # ComfyUI 自带：试听
}


def _required(cls_type: str) -> set[str]:
    if cls_type in BUILTINS:
        return set(BUILTINS[cls_type]["required"])
    node_cls: Any = NODE_CLASS_MAPPINGS[cls_type]
    return set(node_cls.INPUT_TYPES()["required"])


def _returns(cls_type: str) -> tuple[str, ...]:
    if cls_type in BUILTINS:
        return tuple(BUILTINS[cls_type]["returns"])
    node_cls: Any = NODE_CLASS_MAPPINGS[cls_type]
    return tuple(node_cls.RETURN_TYPES)


def _is_link(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_api_format_and_known_classes(wf: Path) -> None:
    data = load_workflow(wf)
    assert data
    for node in data.values():
        assert node["class_type"] in NODE_CLASS_MAPPINGS or node["class_type"] in BUILTINS
        assert node["_meta"]["title"]


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_links_point_to_existing_nodes(wf: Path) -> None:
    data = load_workflow(wf)
    for nid, node in data.items():
        for name, v in node["inputs"].items():
            if _is_link(v):
                assert v[0] in data, f"{nid}.{name} -> 不存在的节点 {v[0]}"
                assert v[1] < len(_returns(data[v[0]]["class_type"])), f"{nid}.{name} 输出序号越界"


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_required_inputs_present(wf: Path) -> None:
    data = load_workflow(wf)
    for nid, node in data.items():
        missing = _required(node["class_type"]) - set(node["inputs"])
        assert not missing, f"{nid} 缺少必填输入 {missing}"


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_inputs_are_declared(wf: Path) -> None:
    data = load_workflow(wf)
    for nid, node in data.items():
        if node["class_type"] in BUILTINS:
            continue
        node_cls: Any = NODE_CLASS_MAPPINGS[node["class_type"]]
        spec = node_cls.INPUT_TYPES()
        declared = set(spec["required"]) | set(spec.get("optional", {})) | set(spec.get("hidden", {}))
        unknown = set(node["inputs"]) - declared
        assert not unknown, f"{nid} 有节点不认的输入 {unknown}"


def test_anim_workflows_cover_the_chain() -> None:
    chain = ["GalleyAnimMaster", "GalleyAnimAction", "GalleyAnimPrepare", "GalleyAnimGates", "GalleyAnimMatte",
             "GalleyAnimRegister", "GalleyAnimFinish", "GalleyAnimCut", "GalleyAnimReview", "GalleyAnimExport"]
    for name, source in (("clip_to_anim", "GalleyAnimLoadClip"), ("loop_action", "GalleyVideoGenerate"),
                         ("oneshot_action", "GalleyVideoGenerate")):
        classes = {n["class_type"] for n in load_workflow(WF_DIR / "anim" / f"{name}.json").values()}
        assert set(chain) | {source} <= classes, name


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_ids_are_readable_and_tags_empty(wf: Path) -> None:
    data = load_workflow(wf)
    assert all(not nid.isdigit() for nid in data)
    for node in data.values():
        if "tag" in node["inputs"]:
            assert node["inputs"]["tag"] == ""


def test_expected_structure() -> None:
    t = load_workflow(WF_DIR / "image" / "text_to_asset.json")
    assert [t[k]["class_type"] for k in ("style", "expand", "gen", "bg", "save")] == [
        "GalleyStyleCard", "GalleyPromptExpand", "GalleyCloudGenerate", "GalleyRemoveBackground", "GalleySaveAsset"]
    assert t["gen"]["inputs"]["transparent"] is True and t["bg"]["inputs"]["method"] == "none"
    assert t["save"]["inputs"]["subfolder"] == "galley/text_to_asset" and t["save"]["inputs"]["name"] == "asset"
    assert t["bg"]["inputs"]["image"] == ["gen", 0] and t["bg"]["inputs"]["mask"] == ["gen", 1]
    assert t["save"]["inputs"]["image"] == ["bg", 0] and t["save"]["inputs"]["mask"] == ["bg", 1]
    # 参考图由 ref 节点提供（默认留空 = 纯文字出图），不再经过风格卡
    assert t["ref"]["class_type"] == "GalleyReferenceImages" and t["ref"]["inputs"]["paths"] == ""
    assert t["gen"]["inputs"]["refs"] == ["ref", 0] and "style" not in t["gen"]["inputs"]
    assert t["save"]["inputs"]["clean_alpha"] == 0
    # 扩写出的提示词在画布上看得见
    assert t["show_prompt"]["inputs"]["source"] == ["expand", 0]
    assert t["show_negative"]["inputs"]["source"] == ["expand", 1]
    # 带质检的版本：质检结果放在生成和去背景之间，图片、蒙版、记录都经过它
    q = load_workflow(WF_DIR / "image" / "text_to_asset_qc.json")
    assert q["qc"]["class_type"] == "GalleyQCReview" and q["qc"]["inputs"]["image"] == ["gen", 0]
    assert q["qc"]["inputs"]["mask"] == ["gen", 1] and q["qc"]["inputs"]["meta"] == ["gen", 2]
    assert q["qc"]["inputs"]["style"] == ["style", 0] and q["qc"]["inputs"]["brief"] == ""
    assert q["bg"]["inputs"]["image"] == ["qc", 0] and q["bg"]["inputs"]["mask"] == ["qc", 1]
    assert q["save"]["inputs"]["meta"] == ["qc", 2] and q["expand"]["inputs"]["feedback"] == ""
    assert list(q).index("gen") < list(q).index("qc") < list(q).index("bg")
    r = load_workflow(WF_DIR / "image" / "ref_to_asset.json")
    assert r["ref"]["class_type"] == "GalleyReferenceImages" and r["ref"]["inputs"]["paths"] == ""
    assert r["expand"]["inputs"]["ref_description"] == ["analyze", 0]
    assert r["analyze"]["inputs"]["refs"] == ["ref", 0] and r["edit"]["inputs"]["refs"] == ["ref", 0]
    assert "images" not in r["edit"]["inputs"] and "images" not in r["analyze"]["inputs"]
    assert r["bg"]["inputs"]["image"] == ["edit", 0] and r["bg"]["inputs"]["mask"] == ["edit", 1]
    assert r["save"]["inputs"]["mask"] == ["bg", 1]
    s = load_workflow(WF_DIR / "image" / "style_samples.json")
    assert s["gen"]["inputs"]["n"] == 4 and s["save"]["inputs"]["subfolder"] == "style_samples"
    assert s["gen"]["inputs"]["refs"] == ["ref", 0] and "style" not in s["gen"]["inputs"]
    assert s["save"]["inputs"]["image"] == ["gen", 0] and s["save"]["inputs"]["mask"] == ["gen", 1]
    c = load_workflow(WF_DIR / "image" / "compose_template.json")
    assert c["compose"]["inputs"]["vars_json"] == '{"name": "萬"}'
    assert c["compose"]["inputs"]["art"] == ["art", 0]


def test_sound_effect_structure() -> None:
    t = load_workflow(WF_DIR / "sound" / "sound_effect.json")
    assert [t[k]["class_type"] for k in ("style", "expand", "gen", "proc", "save", "listen")] == [
        "GalleyStyleCard", "GalleyPromptExpand", "GalleySoundGenerate", "GalleySoundProcess", "GalleySaveSound",
        "PreviewAudio"]
    assert t["expand"]["inputs"]["asset_type"] == "sound_effect"
    assert t["save"]["inputs"]["source"] == ["proc", 1]


def test_sprite_sheet_structure() -> None:
    """序列帧：在带质检的流程上，保存之前多一个「序列帧」节点；参考图不缩小，质检换标准，不查主体大小。"""
    s = load_workflow(WF_DIR / "image" / "sprite_sheet.json")
    assert s["sheet"]["class_type"] == "GalleySpriteSheet" and s["sheet"]["inputs"]["image"] == ["bg", 0]
    assert s["sheet"]["inputs"]["mask"] == ["bg", 1] and s["sheet"]["inputs"]["meta"] == ["qc", 2]
    assert [s["save"]["inputs"][k] for k in ("image", "mask", "meta")] == [["sheet", 0], ["sheet", 1], ["sheet", 2]]
    assert s["ref"]["inputs"]["shrink"] is False and s["gen"]["inputs"]["transparent"] is True
    assert s["qc"]["inputs"]["standard"] == "序列帧" and s["qc"]["inputs"]["subject_tolerance"] < 0
    assert s["expand"]["inputs"]["asset_type"] == "sprite_sheet" and s["gen"]["inputs"]["size"] == "1536x1024"
    assert list(s).index("bg") < list(s).index("sheet") < list(s).index("save")


@pytest.mark.parametrize("wf", WORKFLOW_FILES, ids=NAMES)
def test_workflows_accept_sets(wf: Path) -> None:
    data = load_workflow(wf)
    target = {"anim": "master.folder=x"}.get(wf.parent.name, "save.name=x")
    assert target.split(".", maxsplit=1)[0] in apply_sets(data, [target])


def test_repo_prefix_resolved_by_load_workflow() -> None:
    c = load_workflow(WF_DIR / "image" / "compose_template.json")
    p = Path(c["compose"]["inputs"]["layout_path"])
    assert p == REPO_ROOT / "examples/image/layouts/demo_tile.yaml" and p.is_file()
    for wf in WORKFLOW_FILES:
        for node in load_workflow(wf).values():
            for v in node["inputs"].values():
                assert not (isinstance(v, str) and v.startswith("@repo/"))


def test_resolve_repo_path() -> None:
    assert resolve_repo_path("@repo/a/b.yaml") == str(REPO_ROOT / "a/b.yaml")
    assert resolve_repo_path("/abs/x") == "/abs/x"
    assert resolve_repo_path("x@repo/y") == "x@repo/y"


def test_load_workflow_resolves_nested_strings(tmp_path: Path) -> None:
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"a": {"class_type": "X", "inputs": {"p": "@repo/q", "n": 1, "l": ["b", 0]}}}))
    assert load_workflow(p)["a"]["inputs"]["p"] == str(REPO_ROOT / "q")


def test_nodes_resolve_repo_prefix() -> None:
    card = nodes.GalleyStyleCard().run("@repo/examples/image/style_cards/sanguo_chibi.yaml")[0]
    assert card.name == "三国守御录 · 日系Q版"


@pytest.mark.skipif(not (REPO_ROOT / "examples/image/fonts/SourceHanSerifHK-Bold.otf").is_file(),
                    reason="未下载示例字体")
def test_compose_node_resolves_repo_prefix() -> None:
    img, _ = nodes.GalleyComposeTemplate().run(
        "@repo/examples/image/layouts/demo_tile.yaml", '{"name": "萬"}', art=torch.ones((1, 16, 16, 3)))
    assert img.shape[1:3] == (560, 400)
