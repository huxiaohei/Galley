"""各个跟大模型说话的步骤共用的小工具：读模板、解析模型返回的 JSON、整理修订意见。"""
from __future__ import annotations

import json
import re
from importlib import resources
from string import Template
from typing import Any, Protocol

from pydantic import BaseModel

from galley.core.config import Target
from galley.prompting.style import StyleCard
from galley.providers.base import ChatResult, Message


class ChatRouter(Protocol):
    """steps 只依赖 router 的 chat 接口（便于测试替身）。"""

    def chat(self, profile: str, messages: list[Message], *, tag: str,
             json_mode: bool = False) -> tuple[ChatResult, Target]: ...


class ExpandedPrompt(BaseModel):
    prompt: str
    negative: str


def load_template(name: str) -> Template:
    """name 是 templates/ 下按领域分的相对路径，如 "image/qc.md"、"sound/expand_sfx.md"。"""
    text = resources.files("galley.prompting").joinpath("templates", *name.split("/")).read_text(encoding="utf-8")
    return Template(text)


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S | re.I)


def parse_json(text: str) -> dict[str, Any]:
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1)
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("JSON 顶层不是对象")
    return obj


def style_text(style: StyleCard | None) -> str:
    return style.to_prompt_text() if style else "（无风格卡）"


def feedback_lines(feedback: str) -> list[str]:
    """修订意见拆成一条条：去掉空行、行首的列表符号和重复项，保持先后顺序。"""
    out: list[str] = []
    for raw in (feedback or "").splitlines():
        line = raw.strip().lstrip("-•*·").strip()
        if line and line not in out:
            out.append(line)
    return out


def feedback_text(feedback: str) -> str:
    lines = feedback_lines(feedback)
    return "（无）" if not lines else "".join(f"\n  {i}. {line}" for i, line in enumerate(lines, 1))


def merge_prompt(base: str, extra: str) -> str:
    extra = extra.strip()
    if not extra or extra in base:
        return base
    return f"{base}, {extra}" if base else extra
