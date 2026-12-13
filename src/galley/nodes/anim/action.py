"""动作设定：选这个角色要做哪个动作。从动作清单里选一项，或者直接在节点上填。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from galley.anim import job as J
from galley.anim.briefs import ACTION_KINDS, MAX_HEADROOM, MAX_SECONDS, AnimAction, load_anim_briefs
from galley.core.errors import InputError
from galley.core.paths import resolve_repo_path
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT
from galley.nodes.common import CATEGORY, galley_errors


class GalleyAnimAction:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM, "STRING")
    RETURN_NAMES = ("anim", "brief")
    DESCRIPTION = ("动作设定：这个角色要做哪个动作。填了动作清单和 item 时按清单里那一项来；"
                   "没填清单就用节点上的 action、brief、duration、hit。每个动作有自己的文件夹，"
                   "同一个动作重新运行时，已经生成的视频都还在，不会重复花钱。")
    OUTPUT_TOOLTIPS = (ANIM_OUT, "这个动作的中文描述，想看时接「预览任意」。")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "anim": ANIM_IN,
                "action": (list(ACTION_KINDS), {"default": "attack", "tooltip": (
                    "动作类型。idle 待机、walk 走、run 跑：做成循环；attack 攻击、cast 施法、guard 防御、"
                    "hurt 受击：播一遍回到原来的姿势；victory 胜利、defeat 倒地：播一遍停在最后的姿势。")}),
                "brief": ("STRING", {"default": "", "multiline": True, "tooltip": (
                    "一句中文说这个动作怎么做，比如「双手举刀从右上方劈向左下方」。从清单选了 item 时不用填。")}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": MAX_SECONDS, "step": 0.05, "tooltip": (
                    "成品多长（秒）。0 表示按动作类型的默认值。")}),
                "hit": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05, "tooltip": (
                    "打击点在第几成的位置（攻击类动作用），比如 0.4。0 表示自动找。")}),
            },
            "optional": {
                "briefs_path": ("STRING", {"default": "", "tooltip": "动作清单（.yaml）的完整路径，可以不填。"}),
                "item": ("STRING", {"default": "", "tooltip": "清单里动作的 id，比如 attack。"}),
                "headroom": ("FLOAT", {"default": -1.0, "min": -1.0, "max": MAX_HEADROOM, "step": 0.05, "tooltip": (
                    "给视频的图里，人物头顶上方空出身高的几成。举刀、举手的动作空得太少，刀尖会冒出画面、整段作废。"
                    "-1 表示按动作类型：攻击、施法、胜利留 0.4（Q 版大约一个头高），别的不留。"
                    "从清单选了 item 时用清单里写的。")}),
            },
        }

    @galley_errors
    def run(self, anim: J.AnimJob, action: str = "attack", brief: str = "", duration: float = 0.0,
            hit: float = 0.0, briefs_path: str = "", item: str = "",
            headroom: float = -1.0) -> tuple[J.AnimJob, str]:
        if briefs_path.strip() and item.strip():
            chosen = load_anim_briefs(Path(resolve_repo_path(briefs_path.strip()))).get(item.strip())
        else:
            if not brief.strip():
                raise InputError("anim_no_brief", "动作还没写描述：填 brief，或者填动作清单和 item")
            chosen = AnimAction(id=action, action=action, brief=brief.strip(),
                                duration=duration or None, hit=hit or None,
                                headroom=headroom if headroom >= 0 else None)
        job = J.for_action(anim, chosen)
        return job, chosen.brief
