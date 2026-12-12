"""提示词扩写：把一句描述扩写成出图（或出音效）用的完整提示词。"""
from __future__ import annotations

import hashlib
import json

from galley.core.errors import UpstreamError
from galley.prompting._common import (
    ChatRouter,
    ExpandedPrompt,
    feedback_lines,
    feedback_text,
    load_template,
    merge_prompt,
    parse_json,
    style_text,
)
from galley.prompting.briefs import SOUND_ASSET_TYPE
from galley.prompting.style import StyleCard
from galley.providers.base import Message

# 资产类型 → 给扩写模型看的画面要求。节点上是下拉选项；不在表里的文本原样交给模型。
ASSET_TYPES: dict[str, str] = {
    "icon": "图标：单个主体居中，轮廓清晰，背景干净",
    "prop": "道具：单个物件，完整无裁切，背景干净",
    "character": "角色：单个角色，全身完整无裁切，背景干净",
    "ui_element": "界面元素：按钮、边框、徽章等，形状规整，边缘干净",
    "background": "背景/场景：铺满整个画面，不留边，不需要透明底",
    "illustration": "插画：完整构图的宣传图或活动图，铺满画面",
    "texture": "无缝贴图：从正上方垂直俯视的一整片材质（草地、土地、石板、水面等），均匀地铺满画面，"
               "没有单独的物体、没有明显的焦点和明暗方向，四边不留边框，便于首尾相接地平铺",
    "sprite_sheet": "序列图：一张图平均分成几格，每格画同一个动作的一帧。需求里写的列数、行数、总格数和每一格画什么"
                    "必须原样保留（这里的格数是硬性要求，照写具体数字）；每格的内容在那一格里居中、不碰格子的边，"
                    "格子之间没有分隔线、边框、编号，各格的画风、大小、配色完全一致，背景干净",
    SOUND_ASSET_TYPE: "短音效：一声单独的、一次性的游戏音效，不是音乐，没有人声",
}


def describe_asset_type(asset_type: str) -> str:
    desc = ASSET_TYPES.get(asset_type)
    return f"{asset_type}（{desc}）" if desc else asset_type


def expand_prompt(router: ChatRouter, brief: str, *, asset_type: str, style: StyleCard | None,
                  ref_description: str = "", feedback: str = "", tag: str,
                  profile: str = "text") -> ExpandedPrompt:
    """feedback：上一版图片的修订意见（质检问题 + 使用者补充），一行一条；空 = 第一次出图。"""
    sound = asset_type == SOUND_ASSET_TYPE
    system = load_template("sound/expand_sfx.md" if sound else "image/expand.md").safe_substitute(
        brief=brief, asset_type=describe_asset_type(asset_type), style=style_text(style),
        ref_description=ref_description or "（无）", feedback=feedback_text(feedback))
    messages = [Message(role="system", text=system),
                Message(role="user", text=brief)]
    last_err = ""
    for _ in range(2):
        res, _target = router.chat(profile, messages, tag=tag, json_mode=True)
        try:
            obj = parse_json(res.text)
            raw_prompt, raw_neg = obj["prompt"], obj.get("negative")
            if not isinstance(raw_prompt, str):
                raise ValueError("prompt 不是字符串")
            if raw_neg is not None and not isinstance(raw_neg, str):
                raise ValueError("negative 不是字符串")
            prompt = raw_prompt.strip()
            negative = (raw_neg or "").strip()
            if not prompt:
                raise ValueError("prompt 为空")
            break
        except (ValueError, KeyError) as e:
            last_err = f"{e}; 原始输出: {res.text[:200]!r}"
    else:
        raise UpstreamError("bad_llm_json", f"模型两次都没有返回合法 JSON: {last_err}")
    if sound:
        # 音效接口没有反向提示词，模板要求把不要的东西写成正面说法并进 prompt；风格卡已经在模板里交给模型了
        return ExpandedPrompt(prompt=prompt, negative="")
    if style:
        prompt = merge_prompt(prompt, style.positive)
        negative = merge_prompt(negative, style.negative)
    return ExpandedPrompt(prompt=prompt, negative=negative)


def expand_key(brief: str, *, asset_type: str, style: StyleCard | None, ref_description: str = "",
               feedback: str = "", profile: str = "text") -> str:
    """扩写的"指纹"：这些输入都没变，扩写出来的提示词就可以沿用上次的。修订意见按整理后的条目算。"""
    payload = json.dumps({"brief": brief.strip(), "asset_type": asset_type, "profile": profile,
                          "style": style.model_dump() if style else None,
                          "ref_description": ref_description.strip(), "feedback": feedback_lines(feedback)},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
