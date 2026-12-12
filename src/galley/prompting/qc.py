"""看图质检：打分、列问题，把多张图的问题归并成共性问题。"""
from __future__ import annotations

import math
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from galley.core.errors import UpstreamError
from galley.core.pictures import flatten_for_review
from galley.prompting._common import ChatRouter, load_template, parse_json, style_text
from galley.prompting.style import StyleCard
from galley.providers.base import Message


class QCIssue(BaseModel):
    """一条质检问题。level：must = 不改不能用；suggest = 改了更好的建议。"""
    text: str
    level: Literal["must", "suggest"] = "must"
    # layout = 构图类，要整张重画（留白、贴边、比例、姿势）；detail = 细节类，可以在原图上局部修改
    kind: Literal["layout", "detail"] = "detail"


class QCResult(BaseModel):
    score: float
    issues: list[str]  # 只有文字，和 details 一一对应（批量流程和旧记录用它）
    passed: bool
    details: list[QCIssue] = Field(default_factory=list)


class CommonIssue(BaseModel):
    """多张图共有的问题：count = 有几张图出现了它。"""
    text: str
    count: int


DEFAULT_QC_THRESHOLD = 7.0  # 和 qc.md 的评分标准一致：7 分起才算"可用"


# 质检按哪套标准：单张资产逐条对照风格卡；序列帧只问"每格一帧、是不是同一个东西、有没有变化、有没有多画"
QC_STANDARDS: dict[str, str] = {"单张资产": "image/qc.md", "序列帧": "image/qc_sheet.md"}


DEFAULT_QC_STANDARD = "单张资产"


def _parse_issues(raw: Any) -> list[QCIssue]:
    """issues 的每一项可以是 {"text", "level"}，也可以是一句话（旧格式，按 must 处理）。"""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("issues 不是列表")
    out: list[QCIssue] = []
    for item in raw:
        if isinstance(item, str):
            text, level, kind = item, "must", "detail"
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            text, level, kind = item["text"], item.get("level", "must"), item.get("kind", "detail")
        else:
            raise ValueError("issues 里有一项既不是字符串也不是带 text 的对象")
        text = text.strip()
        if text:
            out.append(QCIssue(text=text, level="suggest" if level == "suggest" else "must",
                               kind="layout" if kind == "layout" else "detail"))
    return out


def qc_score(router: ChatRouter, img: Image.Image, *, brief: str, style: StyleCard | None,
             threshold: float = DEFAULT_QC_THRESHOLD, tag: str, profile: str = "vision",
             standard: str = DEFAULT_QC_STANDARD) -> QCResult:
    """standard：按哪套标准查，见 QC_STANDARDS；不认识的写法按单张资产查。"""
    system = load_template(QC_STANDARDS.get(standard, "image/qc.md")).safe_substitute(
        brief=brief, style=style_text(style))
    messages = [Message(role="system", text=system),
                Message(role="user", text="请按要求给这张图打分。", images=[flatten_for_review(img)])]
    res, _target = router.chat(profile, messages, tag=tag, json_mode=True)
    try:
        obj = parse_json(res.text)
        raw_score = obj["score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError("score 不是数字")
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError("score 不是有限数")
        details = _parse_issues(obj.get("issues"))
    except (ValueError, KeyError, TypeError) as e:
        raise UpstreamError("bad_llm_json",
                            f"质检返回的不是合法 JSON: {e}; 原始输出: {res.text[:200]!r}") from e
    score = max(0.0, min(10.0, score))
    return QCResult(score=score, issues=[d.text for d in details], passed=score >= threshold, details=details)


def common_issues(router: ChatRouter, per_image: list[list[str]], *, tag: str,
                  profile: str = "text") -> list[CommonIssue]:
    """把多张图各自的问题归并成"共性问题"：意思相同的算同一条，统计有几张图出现；只返回至少两张图都有的。

    不足两张图有问题时不调用模型，直接返回空列表。
    """
    if sum(1 for issues in per_image if issues) < 2:
        return []
    listing = "\n".join(f"第 {i} 张：" + ("；".join(issues) if issues else "（无问题）")
                        for i, issues in enumerate(per_image, 1))
    system = load_template("image/common_issues.md").safe_substitute(count=len(per_image))
    messages = [Message(role="system", text=system), Message(role="user", text=listing)]
    res, _target = router.chat(profile, messages, tag=tag, json_mode=True)
    try:
        raw = parse_json(res.text).get("common")
        if not isinstance(raw, list):
            raise ValueError("common 不是列表")
        out: list[CommonIssue] = []
        for item in raw:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("common 里有一项不是带 text 的对象")
            images = item.get("images")
            if not isinstance(images, list):
                raise ValueError("common 里有一项缺少 images 列表")
            hit = {n for n in images if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(per_image)}
            if len(hit) >= 2 and item["text"].strip():
                out.append(CommonIssue(text=item["text"].strip(), count=len(hit)))
    except (ValueError, KeyError, TypeError) as e:
        raise UpstreamError("bad_llm_json",
                            f"归并共性问题时返回的不是合法 JSON: {e}; 原始输出: {res.text[:200]!r}") from e
    return sorted(out, key=lambda c: -c.count)
