"""参考图分析：让看图模型描述参考图的画风或内容。"""
from __future__ import annotations

from PIL import Image

from galley.core.errors import InputError
from galley.prompting._common import ChatRouter, load_template
from galley.providers.base import Message


def analyze_reference(router: ChatRouter, images: list[Image.Image], *, focus: str = "风格",
                      tag: str, profile: str = "vision") -> str:
    if not images:
        raise InputError("no_reference_images", "参考图分析至少需要一张图片")
    system = load_template("image/analyze.md").safe_substitute(focus=focus, count=len(images))
    messages = [Message(role="system", text=system),
                Message(role="user", text=f"请分析这些参考图的「{focus}」。", images=list(images))]
    res, _target = router.chat(profile, messages, tag=tag)
    return res.text.strip()
