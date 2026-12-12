import json
from typing import Any

from galley.cli.preset import prune_to
from galley.core.config import Settings
from galley.core.estimate import estimate_cost, unpriced
from galley.core.paths import REPO_ROOT

SETTINGS = Settings.model_validate({
    "comfy_root": "/tmp/comfy", "config_dir": "/tmp/cfg",
    "profiles": {"image": ["p:img"], "image_edit": ["p:edit", "p:edit_cheap"], "text": ["p:txt"],
                 "vision": ["p:vis"]},
    "pricing": {"p:img": {"per_image": 0.04}, "p:edit": {"per_image": 0.05}, "p:edit_cheap": {"per_image": 0.01},
                "p:txt": {"per_1k_input_tokens": 0.001, "per_1k_output_tokens": 0.002},
                "p:vis": {"per_1k_input_tokens": 0.002, "per_1k_output_tokens": 0.004},
                "p:manual": {"per_image": 0.2}},
})
TXT, VIS = 0.003 + 0.002, 0.006 + 0.004  # 一次调用按 3000 输入 + 1000 输出 token 估


def _wf() -> dict[str, Any]:
    raw = (REPO_ROOT / "workflows" / "image" / "text_to_asset_qc.json").read_text(encoding="utf-8")
    wf: dict[str, Any] = json.loads(raw)
    return wf


def test_full_run() -> None:
    wf = _wf()
    # 扩写 + 出图（带参考图时走改图模型，取两者中贵的）+ 每张一次质检；PreviewAny 不花钱
    assert estimate_cost(wf, SETTINGS) == round(TXT + 0.05 + VIS, 4)
    wf["gen"]["inputs"]["n"] = 2  # 两张：出图翻倍，质检两次，再归并一次共性问题
    assert estimate_cost(wf, SETTINGS) == round(TXT + 0.10 + 2 * VIS + TXT, 4)
    wf["qc"]["inputs"]["auto_qc"] = False
    assert estimate_cost(wf, SETTINGS) == round(TXT + 0.10, 4)


def test_fix_and_qc_modes_skip_upstream() -> None:
    wf = _wf()
    wf["qc"]["inputs"]["fix"] = json.dumps({"file": "/x.png", "notes": ["a"]})
    # 「查看提示词」节点还在时扩写会跑一次；出图不跑
    assert estimate_cost(wf, SETTINGS) == round(TXT + VIS + 0.05 + VIS, 4)
    wf = prune_to(wf, "save")  # galley fix 提交前会去掉它们：写指令 + 改图 + 质检
    assert estimate_cost(wf, SETTINGS) == round(VIS + 0.05 + VIS, 4)
    wf["qc"]["inputs"]["edit_model"] = "p:manual"
    assert estimate_cost(wf, SETTINGS) == round(VIS + 0.2 + VIS, 4)
    wf["qc"]["inputs"]["fix"] = json.dumps({"file": "/x.png", "qc": True})
    assert estimate_cost(wf, SETTINGS) == round(VIS, 4)
    wf["qc"]["inputs"]["fix"] = json.dumps({"file": "/x.png", "resize": True})
    assert estimate_cost(wf, SETTINGS) == 0.0


def test_sound_effect_by_requested_seconds() -> None:
    raw = (REPO_ROOT / "workflows" / "sound" / "sound_effect.json").read_text(encoding="utf-8")
    wf: dict[str, Any] = json.loads(raw)
    s = Settings.model_validate({**SETTINGS.model_dump(), "profiles": {**SETTINGS.model_dump()["profiles"],
                                                                       "sound": ["e:sfx"]},
                                 "pricing": {**SETTINGS.model_dump()["pricing"], "e:sfx": {"per_second": 0.002}}})
    wf["gen"]["inputs"]["duration"] = 0.15  # 最短向模型要 0.5 秒
    assert estimate_cost(wf, s) == round(TXT + 0.001, 4)
    wf["gen"]["inputs"]["duration"] = 1.0  # 要 1.3 秒
    assert estimate_cost(wf, s) == round(TXT + 0.0026, 4)
    wf["proc"]["inputs"]["source"] = "/x/hit_1_00001.wav"  # 重做：扩写和出音效都不跑
    assert estimate_cost(wf, s) == 0.0


def _sfx(pricing: dict[str, Any]) -> tuple[dict[str, Any], Settings]:
    raw = (REPO_ROOT / "workflows" / "sound" / "sound_effect.json").read_text(encoding="utf-8")
    base = SETTINGS.model_dump()
    s = Settings.model_validate({**base, "profiles": {**base["profiles"], "sound": ["e:sfx"]},
                                 "pricing": {**base["pricing"], **pricing}})
    return json.loads(raw), s


def test_sound_billed_by_whole_seconds_when_configured() -> None:
    wf, s = _sfx({"e:sfx": {"per_second": 0.0022, "second_step": 1}})
    wf["gen"]["inputs"]["duration"] = 0.15  # 要 0.5 秒，按 1 秒计费
    assert estimate_cost(wf, s) == round(TXT + 0.0022, 4)
    wf["gen"]["inputs"]["duration"] = 1.0  # 要 1.3 秒，按 2 秒计费
    assert estimate_cost(wf, s) == round(TXT + 0.0044, 4)


def test_unpriced_lists_models_without_a_price() -> None:
    wf, s = _sfx({})
    assert unpriced(wf, s) == {"generate": ["e:sfx"], "chat": []}
    wf, s = _sfx({"e:sfx": {"per_second": 0.002}})
    assert unpriced(wf, s) == {"generate": [], "chat": []}
    wf["proc"]["inputs"]["source"] = "/x/hit_1_00001.wav"  # 重做不调模型，没有单价也无所谓
    assert unpriced(wf, _sfx({})[1]) == {"generate": [], "chat": []}



def test_video_and_motion_charges() -> None:
    base = SETTINGS.model_dump()
    s = Settings.model_validate({**base, "profiles": {**base["profiles"], "video": ["v:wan"]},
                                 "pricing": {**base["pricing"], "v:wan": {"per_second": 0.141}}})
    wf: dict[str, Any] = {
        "act": {"class_type": "GalleyAnimAction", "inputs": {}},
        "expand": {"class_type": "GalleyMotionExpand", "inputs": {"profile": "text", "anim": ["act", 0]}},
        "gen": {"class_type": "GalleyVideoGenerate",
                "inputs": {"anim": ["expand", 0], "profile": "video", "n": 2, "seconds": 6}},
    }
    assert estimate_cost(wf, s) == round(TXT + 2 * 6 * 0.141, 4)
    assert unpriced(wf, s) == {"generate": [], "chat": []}
    assert unpriced(wf, SETTINGS) == {"generate": [], "chat": []}  # 没有 video 组：没有目标可查
