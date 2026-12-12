"""序列帧：把一张排了好几帧的图切开、对齐，检查各帧，并在节点上播预览动图。本机处理，不调模型、不花钱。

放在「保存资产」之前。图片原样往下传，切法（几列几行、怎么对齐、帧率）记进 meta 的 sheet；
「保存资产」看到它，就在图旁边多存一张对齐后的整图和一张预览动图。
在「提示词扩写」里从描述清单选了序列帧的项时，本节点的 cols / rows / anchor / fps / loop 会自动填好。
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import torch

from galley.image import sprite_sheet as sprite
from galley.nodes.common import CATEGORY, META_IN, META_OUT, galley_errors
from galley.nodes.tensors import tensors_to_pils

PREVIEW_SUBFOLDER = "galley_sheet"


def _temp_dir() -> Path:
    import folder_paths  # ComfyUI 之外不存在，惰性导入

    return Path(folder_paths.get_temp_directory()) / PREVIEW_SUBFOLDER


class GalleySpriteSheet:
    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "GALLEY_META", "STRING")
    RETURN_NAMES = ("image", "mask", "meta", "report")
    DESCRIPTION = ("序列帧：一张图里排了好几帧（特效、走路、死亡这类短动作）时用。按几列几行把图切开，"
                   "每一帧按主体重新对齐（模型画的每一格并不正好居中，不对齐播起来会抖），检查有没有少帧、"
                   "有没有画过格子的边、各帧大小是不是一致，并在本节点上直接播预览动图。"
                   "全部在本机处理，不调用模型、不花钱。烧着的火这类一直晃动的东西，模型画出来的几帧几乎一样，"
                   "不适合用序列帧。")
    OUTPUT_TOOLTIPS = (
        "原样传下去的整张图，接「保存资产」的 image。",
        "原样传下去的透明度蒙版，接「保存资产」的 mask。",
        META_OUT + "多记了这张序列图的切法，「保存资产」据此在图旁边存对齐后的整图和预览动图。",
        "帧检查的文字结果，想看时接「预览任意」节点。",
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "整张序列图。"}),
                "cols": ("INT", {"default": 3, "min": 1, "max": 16, "tooltip": (
                    "这张图横着排了几列。从描述清单选了序列帧的项时会自动填。")}),
                "rows": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": (
                    "这张图竖着排了几行。帧的顺序是从左到右、从上到下。")}),
                "anchor": (list(sprite.ANCHORS), {"default": "center", "tooltip": (
                    "每一帧按什么对齐：\n"
                    "· center：按主体的中心对齐，适合炸开、闪一下这类特效。\n"
                    "· bottom：按主体的脚底对齐，适合站在地上的人和东西（走路、死亡）；"
                    "这时还会检查各帧的个头是不是差不多。")}),
                "fps": ("INT", {"default": sprite.DEFAULT_FPS, "min": 1, "max": 60, "tooltip": (
                    "每秒播几帧。预览动图按它播，定稿时也写进帧信息里给游戏用。")}),
                "loop": ("BOOLEAN", {"default": False, "tooltip": (
                    "是不是循环动作（走路是，炸开、死亡不是）。"
                    "不循环的动作，预览时会在最后一帧多停半秒再重放。")}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "透明度蒙版。序列图要带透明底才切得出每一帧，这根线一定要接。"}),
                "meta": META_IN,
                "background": ("STRING", {"default": sprite.DEFAULT_BACKGROUND, "tooltip": (
                    "预览动图的底色，写成 #808080 这样的颜色值，默认中性灰。"
                    "换成游戏里实际的底色（比如草地的绿色）更容易看出效果。只影响预览，不影响保存的图。")}),
                "durations": ("STRING", {"default": "", "tooltip": (
                    "每帧单独播多久（毫秒），用逗号隔开，个数和格数一样，例如 40,110,60,50,50,40,40,40。"
                    "空着就是每帧一样长（按 fps）。特效让最亮的那帧停久一点、尾巴快一点，会更有力。"
                    "从描述清单选了写了 durations 的项时会自动填。")}),
                "peak": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": (
                    "最强的是第几帧（从 1 数），0 表示不标。定稿时写进帧信息，游戏据此对齐命中、震屏的时机。")}),
            },
        }

    @galley_errors
    def run(self, image: torch.Tensor, cols: int = 3, rows: int = 2, anchor: str = "center",
            fps: int = sprite.DEFAULT_FPS, loop: bool = False, mask: torch.Tensor | None = None,
            meta: dict[str, Any] | None = None, background: str = sprite.DEFAULT_BACKGROUND,
            durations: str = "", peak: int = 0) -> dict[str, Any]:
        spec = sprite.make_spec(cols=cols, rows=rows, anchor=anchor, fps=fps, loop=loop, background=background,
                                durations=sprite.parse_durations(durations), peak=peak)
        folder = _temp_dir()
        folder.mkdir(parents=True, exist_ok=True)
        shown: list[dict[str, str]] = []
        checks: list[dict[str, Any]] = []
        lines: list[str] = []
        pils = tensors_to_pils(image, mask)
        for index, im in enumerate(pils, 1):
            rgba = im.convert("RGBA")
            sliced = sprite.slice_sheet(rgba, spec)
            issues = sprite.check_frames(rgba, spec)
            name = f"{uuid.uuid4().hex[:12]}.gif"
            sprite.save_preview(sliced.frames, folder / name, durations=sprite.frame_durations(spec),
                                loop=spec.loop, background=spec.background)
            shown.append({"filename": name, "subfolder": PREVIEW_SUBFOLDER, "type": "temp"})
            checks.append({"ok": sprite.passed(issues), "frame_size": list(sliced.size), "issues": issues})
            head = f"第 {index} 张：" if len(pils) > 1 else ""
            lines.append(f"{head}{spec.count} 帧，每帧 {sliced.size[0]}×{sliced.size[1]}\n{sprite.report(issues)}")
        out_meta = dict(meta or {})
        out_meta["sheet"] = spec.model_dump()
        out_mask = mask if mask is not None else image.new_zeros(image.shape[:3])
        return {"ui": {"images": shown, "animated": (True,), "galley_sheet": checks},
                "result": (image, out_mask, out_meta, "\n\n".join(lines))}
