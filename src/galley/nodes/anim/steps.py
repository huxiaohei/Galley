"""动画流程里在本机做的几步：准备视频输入、初检、抠图、对位、后期、剪辑。都不花钱。

每个节点读任务目录里上一步的结果、写自己的子目录；参数没变就直接用上次的结果，所以反复调后面几步很快。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from galley.anim import job as J
from galley.anim import pipeline
from galley.core.errors import InputError
from galley.nodes.anim.common import ANIM, ANIM_IN, ANIM_OUT, previews
from galley.nodes.common import CATEGORY, galley_errors


class GalleyAnimPrepare:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("准备视频输入：把原画摆到视频画布上（四周按动作留出活动的空间），铺上抠图底色，拼好提示词。"
                   "节点上显示的就是要发给视频模型的第一帧。在别处生成视频时，也要用这张图当首帧，"
                   "后面的对位才对得上。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "anim": ANIM_IN,
            "pixel_art": ("BOOLEAN", {"default": False, "tooltip": (
                "原画是像素画时打开：整数倍放大、不做平滑，提示词里也会要求视频保持像素风。")}),
        }}

    @galley_errors
    def run(self, anim: J.AnimJob, pixel_art: bool = False) -> dict[str, Any]:
        job = pipeline.prepare(anim, pixel_art=pixel_art)
        return {"ui": {"images": previews([job.path(pipeline.INPUT)])}, "result": (job,)}


def _gates_text(job: J.AnimJob) -> str:
    record = job.read()
    lines = []
    for i, take in enumerate(record.takes):
        g = take.gates or {}
        mark = "★" if record.accepted == i else " "
        score = "-" if take.score is None else f"{take.score:.2f}"
        failed = "、".join(g.get("failed") or []) or "无"
        status = g.get("status", "未检")
        lines.append(f"{mark}第 {i + 1} 段 {Path(take.file).name}：{status}，得分 {score}，没过：{failed}")
    return "\n".join(lines)


class GalleyAnimGates:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM, "STRING")
    RETURN_NAMES = ("anim", "report")
    DESCRIPTION = ("视频初检：对每段视频做数值检查（人物大小和位置有没有变、脚底稳不稳、长得还像不像原画、"
                   "镜头有没有推拉、有没有出画、背景干不干净、最后有没有回到原来的姿势），打分。"
                   "take 填 0 时自动用分最高的那段往下做；想用别的就填第几段。只看数字，不调用模型。")
    OUTPUT_TOOLTIPS = (ANIM_OUT, "每段视频的检查结果，想看时接「预览任意」。")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "anim": ANIM_IN,
            "take": ("INT", {"default": 0, "min": 0, "max": 99, "tooltip": (
                "用第几段视频往下做。0 是自动挑分最高的。「审阅」节点上点「接受这段」会自动填。")}),
        }}

    @galley_errors
    def run(self, anim: J.AnimJob, take: int = 0) -> tuple[J.AnimJob, str]:
        job = pipeline.gates(anim)
        if take > 0:
            job = pipeline.accept(job, take - 1)
        elif job.read().accepted is not None:
            job.update(lambda r: setattr(r, "accepted", None))
        return job.at("gates", J.fingerprint(job.token, take)), _gates_text(job)


class GalleyAnimMatte:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("抠图：把选中的那段视频解成一帧一帧，按准备时铺的底色软边抠掉背景（头发、衣角的半透明边会保留），"
                   "顺带去掉边上溅到的底色。原画里有和底色接近的颜色、被误抠了时，把那个颜色写进 protect。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"anim": ANIM_IN},
                "optional": {
                    "protect": ("STRING", {"default": "", "tooltip": (
                        "永远不抠的颜色，逗号隔开，比如 #c050c0,#a040a0。原画里有紫色、底色又是品红时用。")}),
                    "local_background": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": (
                        "背景不均匀（有阴影、渐变）时按周围一圈的背景来抠，填半径像素，常用 12。0 不用。")}),
                }}

    @galley_errors
    def run(self, anim: J.AnimJob, protect: str = "", local_background: int = 0) -> tuple[J.AnimJob]:
        colours = tuple(c.strip() for c in protect.replace("，", ",").split(",") if c.strip())
        return (pipeline.matte(anim, protect=colours, local_background=local_background),)


class GalleyAnimRegister:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("对位：把抠好的每一帧放回原画的大小和位置（视频模型常会把人物略微放大、挪动），"
                   "整段用同一个缩放和锚点，所以不会抖。走、跑默认锁脚底：每帧落地的那只脚钉在同一条线上。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "anim": ANIM_IN,
            "lock_feet": (["auto", "on", "off"], {"default": "auto", "tooltip": (
                "锁脚底。auto：走、跑锁，别的不锁；on / off：自己定。")}),
        }, "optional": {
            "edge_touch": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.005, "tooltip": (
                "人物碰到视频边时能容忍多少。0：一碰就报错（视频要重拍）。0.01：碰边的那几帧里，"
                "贴着边的部分不超过人物的 1% 就照常往下做，冒出去的那点（比如刀尖）被切掉。")}),
            "padding": ("STRING", {"default": "", "tooltip": (
                "成品画布在原画四周留多少边：左,上,右,下（原画像素），比如 219,183,240,55。空着按动作定。"
                "人物伸出画布时（刀平伸出去）本来就会自动扩，一般不用填。")}),
        }}

    @galley_errors
    def run(self, anim: J.AnimJob, lock_feet: str = "auto", edge_touch: float = 0.0,
            padding: str = "") -> dict[str, Any]:
        lock = None if lock_feet == "auto" else lock_feet == "on"
        values = [v.strip() for v in padding.replace("，", ",").split(",") if v.strip()]
        if values and (len(values) != 4 or not all(v.isdigit() for v in values)):
            raise InputError("anim_bad_padding", "padding 写成 左,上,右,下 四个不小于 0 的整数，或者空着")
        sides = (int(values[0]), int(values[1]), int(values[2]), int(values[3])) if values else None
        job = pipeline.register(anim, lock_feet=lock, edge_touch=edge_touch, padding=sides)
        return {"ui": {"images": previews([job.path(pipeline.REGISTER, "review-contact.png")])}, "result": (job,)}


class GalleyAnimFinish:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("后期：缩到成品高度。hd 是普通的高清游戏素材（干净的半透明边）；pixel 是像素风（全角色共用调色板，"
                   "压掉闪烁，边缘不透明就透明）；hibit 是高位像素风（每个角色一套调色板，自动描边）。"
                   "颜色锁定把每帧的颜色拉回原画，视频里颜色忽明忽暗的问题会小很多（hibit 不用）。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "anim": ANIM_IN,
            "mode": (list(pipeline.FINISH_MODES), {"default": "hd", "tooltip": "后期的风格，见节点说明。"}),
            "target_height": ("INT", {"default": 0, "min": 0, "max": 2048, "tooltip": (
                "成品高度（像素）。0 用「载入原画」里填的；像素风一般 64–96。")}),
            "colour_lock": ("BOOLEAN", {"default": True, "tooltip": "把颜色拉回原画、压闪烁。hibit 时不起作用。"}),
        }}

    @galley_errors
    def run(self, anim: J.AnimJob, mode: str = "hd", target_height: int = 0,
            colour_lock: bool = True) -> dict[str, Any]:
        job = pipeline.finish(anim, mode=mode, target_height=target_height or None, colour_lock=colour_lock)
        return {"ui": {"images": previews([job.path(pipeline.FINISH, "review-contact.png")])}, "result": (job,)}


class GalleyAnimCut:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (ANIM,)
    RETURN_NAMES = ("anim",)
    DESCRIPTION = ("剪辑：待机、走、跑从视频里挑一段首尾接得上的做成循环；攻击、受击、倒地这类只播一遍的，"
                   "按动作快慢压到想要的时长，打击的那一下放在 hit 那一成并停一下。只动帧的取舍和时长，不重画。")
    OUTPUT_TOOLTIPS = (ANIM_OUT,)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "anim": ANIM_IN,
            "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.05, "tooltip": (
                "单次动作剪成多长（秒）。0 用「动作设定」里的。循环动作不用填。")}),
            "hit": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05, "tooltip": (
                "打击的那一下放在第几成（0.4 = 40% 处）。0 用「动作设定」里的，再没有就按动作自动排。")}),
            "hold_ms": ("INT", {"default": 80, "min": 0, "max": 500, "tooltip": "打击的那一下停多久（毫秒）。"}),
        }, "optional": {
            "skip_smears": ("BOOLEAN", {"default": True, "tooltip": (
                "跳过拖影帧：模型自己画的刀被拉成半透明的一片、和身体断开，或者一道很大的刀光。跳过后前后两帧"
                "直接接上，倒放回收里的同一帧也一起跳。只对攻击这类只播一遍的动作有效。")}),
            "skip": ("STRING", {"default": "", "tooltip": (
                "再手动排除几帧，如 61-63 或 61,62,63（后期之后 finish/frames 里的编号）。和 frames 二选一。")}),
            "frames": ("STRING", {"default": "", "tooltip": (
                "自动挑得不对时，直接写播哪几帧，如 45,48,51,55-59,145（同上的编号，按顺序播、每帧一样长）。"
                "写了就不再自动挑。和 skip 二选一。")}),
        }}

    @galley_errors
    def run(self, anim: J.AnimJob, seconds: float = 0.0, hit: float = 0.0, hold_ms: int = 80,
            skip_smears: bool = True, skip: str = "", frames: str = "") -> tuple[J.AnimJob]:
        from galley.anim.pick import parse_frames

        try:
            chosen, dropped = parse_frames(frames), parse_frames(skip)
        except ValueError as e:
            raise InputError("anim_bad_frames", str(e)) from None
        return (pipeline.cut(anim, seconds=seconds or None, hit=hit or None, hold_ms=hold_ms,
                             frames=chosen or None, skip=dropped, smears=skip_smears),)
