import json
from typing import Any

import pytest
from PIL import Image

from galley.core.config import Target
from galley.core.errors import UpstreamError
from galley.prompting.motion import (
    clause_library,
    clause_text,
    clauses_for_gates,
    expand_motion,
    fix_sentences,
    motion_key,
    qc_anim,
)
from galley.providers.base import ChatResult, Message


class FakeRouter:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[dict[str, Any]] = []

    def chat(self, profile: str, messages: list[Message], *, tag: str,
             json_mode: bool = False) -> tuple[ChatResult, Target]:
        self.calls.append({"profile": profile, "messages": messages, "tag": tag})
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return ChatResult(text=text, input_tokens=1, output_tokens=1, raw={}), Target(provider="p", model="m")


def test_clause_library_loads_and_every_gatefix_clause_exists() -> None:
    lib = clause_library()
    assert "weapon-shape" in lib.clauses and lib.clauses["never-turn"].label == "不许转身"
    for ids in lib.gatefix.values():
        assert all(cid in lib.clauses for cid in ids)


def test_clause_text_fills_placeholders_and_keeps_handwritten() -> None:
    assert "facing LEFT the whole time" in clause_text("never-turn", facing="left")
    assert "pure green" in clause_text("flat-background", key="green")
    assert clause_text("  刀要直  ") == "刀要直"


def test_stepping_actions_never_get_feet_planted() -> None:
    assert clauses_for_gates(["feet", "area"], action="attack") == [
        "feet-planted", "in-place", "constant-size", "camera-locked"]
    assert clauses_for_gates(["feet"], action="walk") == ["feet-ground-line", "in-place"]
    text = fix_sentences(["feet-planted", "feet-planted", "no-text"], facing="right", action="run")
    assert "same ground line" in text and "planted" not in text and text.count("No text") == 1


def test_expand_motion_parses_and_retries() -> None:
    router = FakeRouter("not json", '{"subject":"chibi chief","facing":"sideways","motion":"one chop"}')
    m = expand_motion(router, "双手举刀劈下", action="attack", action_note="单次动作", master_brief="管亥",
                      feedback="刀不要弯\n刀不要弯", tag="t")
    assert m.subject == "chibi chief" and m.facing == "right" and m.motion == "one chop"
    system = router.calls[0]["messages"][0].text
    assert "双手举刀劈下" in system and "管亥" in system and "1. 刀不要弯" in system and "2. 刀不要弯" not in system
    with pytest.raises(UpstreamError):
        expand_motion(FakeRouter('{"subject":"","motion":"x"}'), "x", action="idle", action_note="", tag="t")


def test_motion_key_changes_with_inputs() -> None:
    a = motion_key("劈", action="attack", master_brief="m", style=None, feedback="", profile="text")
    assert a == motion_key(" 劈 ", action="attack", master_brief="m", style=None, feedback="", profile="text")
    assert a != motion_key("劈", action="hurt", master_brief="m", style=None, feedback="", profile="text")


def test_qc_anim_maps_clauses_and_ok() -> None:
    img = Image.new("RGBA", (8, 8))
    router = FakeRouter('{"ok": true, "issues": [{"text": "第 3 帧刀弯", "level": "must", "clause": "weapon-shape"},'
                        '{"text": "脸偏了", "level": "maybe", "clause": "nope"}]}')
    r = qc_anim(router, img, img, action="attack", action_note="单次", tag="t")
    assert not r.ok and r.issues[0].clause == "weapon-shape"
    assert r.issues[1].level == "must" and r.issues[1].clause == ""
    msg = router.calls[0]["messages"][1]
    assert router.calls[0]["profile"] == "vision" and len(msg.images) == 2
    assert "weapon-shape：兵器不许变形" in router.calls[0]["messages"][0].text
    assert qc_anim(FakeRouter('{"ok": true, "issues": []}'), img, img, action="idle", action_note="",
                   tag="t").ok


class CaptureChat:
    def __init__(self) -> None:
        self.messages: list[Message] = []

    def chat(self, profile: str, messages: list[Message], *, tag: str,
             json_mode: bool = False) -> tuple[ChatResult, Target]:
        self.messages = messages
        text = json.dumps({"subject": "a bandit", "facing": "right", "motion": "one waist-high sweep"})
        return ChatResult(text=text, input_tokens=1, output_tokens=1, raw={}), Target(provider="p", model="m")


def test_feedback_goes_out_with_priority() -> None:
    chat = CaptureChat()
    expand_motion(chat, "举到肩上斜劈", action="attack", action_note="ONE attack", feedback="改成腰间横扫", tag="t")
    system, user = chat.messages[0].text, chat.messages[1].text
    assert "改成腰间横扫" in user and "以意见为准" in user and "举到肩上斜劈" in user
    assert "修订意见优先于动作描述" in system
    expand_motion(chat, "举到肩上斜劈", action="attack", action_note="ONE attack", tag="t")
    assert chat.messages[1].text == "举到肩上斜劈"
