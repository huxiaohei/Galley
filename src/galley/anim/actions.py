"""动作模板：每种动作（idle、walk、attack……）给视频模型的提示词约定。

每个模板有：动作的性质（循环 loop、一次 oneshot、停在新姿势 hold、特效 fx）、角色（人物 actor、物件 object、
特效 effect）、结束时是否回到原画姿势、给动作留的边距（按原画尺寸的比例），以及英文的动作说明、时间轴和禁止项。
时间轴按 6 秒一段写，准备视频输入时按实际时长换算，开头 0.4 秒停在原画姿势。

像素画的 idle 另有一份（`PIXEL_ACTIONS`）：视频模型会重画一切在动的东西，所以像素画的待机只让松散的部分晃一格。

这里很轻，流程层取动作说明（`ACTIONS[...].motion`）时只用加载它。

上游：agent-sprite-forge 0.7.0 的 video2dsprite/scripts/prepare_i2v_input.py（动作模板那部分）。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from galley.core.files import round_half_up

TEMPLATE_DURATION_S = 6.0          # templates are written for a 6 s take and retimed
CALM_SPAN_S = 0.4                  # early calm span: the take starts on the exact reference pose

ACTION_PADDING = (96 / 448, 80 / 448, 96 / 448, 24 / 448)  # Dusk one-shot padding [96,80,96,24] on 448 px
FX_PADDING = (160 / 448,) * 4                             # Dusk FX padding 160 px on 448 px
NO_PADDING = (0.0, 0.0, 0.0, 0.0)

FACING_WORDS = {"left": "screen left", "right": "screen right", "front": "the viewer", "back": "away from the viewer"}


@dataclass(frozen=True)
class ActionTemplate:
    """一种动作的提示词约定。时间轴的时间是 6 秒一段里的秒数。"""

    name: str
    kind: str                 # loop | oneshot | hold | fx
    role: str                 # actor | object | effect
    returns_to_rest: bool     # the take ends on the reference pose (end calm span for qc)
    padding: tuple[float, float, float, float]  # fractions of the source canvas (left, top, right, bottom)
    motion: str
    timeline: tuple[tuple[float, float, str], ...]
    avoid: str
    headroom: float = 0.0     # room kept above the head, as a share of the subject height (0 = as large as fits)


# 举手、举兵器的动作头顶留的空：Q 版人物头大，刀一举过肩刀尖就出画（2026-12-13《三国守御录》的攻击三段
# 都从上边出画，人物占画面高 73%、头顶只剩 70 来像素）。0.4 约是 Q 版一个头高。
RAISED_HEADROOM = 0.4

_REST = (0.0, CALM_SPAN_S, "hold exactly the supplied reference pose, nothing moves yet")

ACTIONS: dict[str, ActionTemplate] = {template.name: template for template in (
    ActionTemplate(
        "idle", "loop", "actor", True, NO_PADDING,
        "Standing idle in place with deep, heavy, exaggerated breathing that reads at small game size: on "
        "each breath the chest swells, the shoulders lift high and the head rises with them by about 5 percent "
        "of the character's height, then everything sinks back down; held items, hair and cloth ride up and "
        "down with the body and follow with a slight delay. The feet stay planted on the same ground line.",
        (_REST,
         (0.4, 5.6, "two complete big breathing cycles, about one every 2.6 seconds, each rise clearly visible"),
         (5.6, 6.0, "settle back into exactly the starting pose, position and scale")),
        "no steps, gestures, attacks, turning, whole-body sliding or large bobbing"),
    ActionTemplate(
        "walk", "loop", "actor", True, NO_PADDING,
        "Walk IN PLACE like a game walk-cycle asset (treadmill): the body stays centred above the same ground "
        "anchor and never travels across the image; the game adds world movement. Alternating left and right "
        "steps with heel contact, bent-knee passing and toe-off, one foot always supporting on the original "
        "ground line, arms swinging opposite to the legs, small natural vertical weight transfer.",
        (_REST,
         (0.4, 5.0, "a steady walk in place, one full left-right pair of steps about every 0.8 seconds"),
         (5.0, 5.6, "finish the current step and bring the feet back into the starting stance"),
         (5.6, 6.0, "hold exactly the starting pose, position and scale")),
        "no hopping, skating, running, turning or sliding the whole image; both feet stay distinct and intact"),
    ActionTemplate(
        "run", "loop", "actor", True, NO_PADDING,
        "Run IN PLACE like a game run-cycle asset (treadmill): the body stays centred above the same ground "
        "anchor and never travels across the image; the game adds world movement. Clearly alternating legs "
        "with compression, push-off and a brief flight phase, opposing arm swing and restrained follow-through.",
        (_REST,
         (0.4, 5.0, "a steady run in place, one full left-right pair of strides about every 0.5 seconds"),
         (5.0, 5.6, "slow to a stop and bring the feet back into the starting stance"),
         (5.6, 6.0, "hold exactly the starting pose, position and scale")),
        "no travel across the image, turning, jumping away or sliding the whole image"),
    ActionTemplate(
        "attack", "oneshot", "actor", True, ACTION_PADDING,
        "ONE compact, readable attack in the existing facing direction. A small body lean is fine; the feet "
        "and root stay at the original location. Never repeat the strike.",
        (_REST,
         (0.4, 1.2, "obvious anticipation: wind up away from the target"),
         (1.2, 1.7, "ONE sharp strike toward the facing direction"),
         (1.7, 3.2, "recoil and fully return to the neutral stance"),
         (3.2, 6.0, "hold the exact original neutral stance")),
        "no repeated strikes, travel away from the root, detached energy waves, dust or weapon trails",
        headroom=RAISED_HEADROOM),
    ActionTemplate(
        "cast", "oneshot", "actor", True, ACTION_PADDING,
        "ONE deliberate casting gesture with the existing hands or held item. The game renderer adds the "
        "magic separately.",
        (_REST,
         (0.4, 1.2, "raise a hand (or the existing held item) into a focused casting pose"),
         (1.2, 2.0, "sustain the clear casting pose"),
         (2.0, 3.5, "lower the hand and return to the neutral stance"),
         (3.5, 6.0, "hold the exact original neutral stance")),
        "no floating runes, energy effects, glowing hands or new props",
        headroom=RAISED_HEADROOM),
    ActionTemplate(
        "guard", "oneshot", "actor", True, ACTION_PADDING,
        "Brace into a compact defensive stance with bent knees and forearms or existing equipment protecting "
        "the torso, hold it with only breathing, then relax. Grounded support and original body scale.",
        (_REST,
         (0.4, 1.3, "brace into the guarded pose"),
         (1.3, 3.5, "HOLD the guarded pose with only breathing"),
         (3.5, 4.5, "relax back toward neutral"),
         (4.5, 6.0, "hold the exact original neutral stance")),
        "no new shield or weapon, no effects, no stepping away from the root"),
    ActionTemplate(
        "hurt", "oneshot", "actor", True, ACTION_PADDING,
        "ONE brief, non-graphic hit reaction: a wince and a small recoil of the torso, then recovery. The "
        "feet stay on the ground line.",
        (_REST,
         (0.4, 0.8, "wince and recoil slightly backward at the torso"),
         (0.8, 1.8, "recover balance and return to the exact original pose"),
         (1.8, 6.0, "hold the exact original neutral stance")),
        "no wounds, blood, missing limbs, flying backward or falling over"),
    ActionTemplate(
        "victory", "hold", "actor", False, ACTION_PADDING,
        "ONE confident celebration that ends in a held victory pose; hair and cloth settle naturally.",
        (_REST,
         (0.4, 1.8, "celebrate with one confident gesture, such as a raised fist"),
         (1.8, 6.0, "HOLD the victory pose with relaxed breathing and settling hair and cloth")),
        "no jumping, spinning, new objects or equipment swung out of the work region",
        headroom=RAISED_HEADROOM),
    ActionTemplate(
        "defeat", "hold", "actor", False, ACTION_PADDING,
        "A gentle, stylised, non-graphic defeat: lose balance and slump into a compact exhausted kneel or "
        "crouch inside the original sprite region.",
        (_REST,
         (0.4, 2.4, "lose balance and slump into a compact kneel or crouch"),
         (2.4, 6.0, "remain still in that defeated pose with faint breathing")),
        "no dissolving body, fragments, gore, ghosts or extra objects"),
    ActionTemplate(
        "ambient", "loop", "object", True, NO_PADDING,
        "Animate only the attached moving parts (leaves, cloth, flame, water) with a clearly visible cycle, "
        "about 2 to 4 percent of the moving part's size. Structural parts (trunk, base, walls, frame) stay "
        "exactly fixed.",
        (_REST,
         (0.4, 5.6, "a gentle, clearly visible cycle about every 2 seconds"),
         (5.6, 6.0, "return to exactly the reference state")),
        "no new branches, falling objects, rings, starbursts, pulsing glow or global brightness changes"),
    ActionTemplate(
        "fx", "fx", "effect", False, FX_PADDING,
        "Animate only the supplied game effect, centred on its origin: it plays once, grows, peaks, then "
        "dissipates smoothly until completely invisible.",
        (_REST,
         (0.4, 4.0, "the effect plays once: grows, peaks and dissipates until completely invisible"),
         (4.0, 6.0, "only the empty flat background remains")),
        "no starbursts or cross flares, text or rune letters, rectangular haze, global flash or pulsing"),
)}

# Pixel art (--pixel-art): a video model redraws whatever moves, so a pixel idle asks for the figure as it is and
# only loose ends swaying. With the idle's own words (breathing clearly visible, cloth and hair following) clips of
# pixel sprites differed from the sprite on 35-57 percent of its cells in their moving part; with "stays exactly as in
# the first frame, only loose ends sway by one big pixel" a creature's fell to 10-13 (seen on runs, 2026-12).
PIXEL_IDLE_MOTION = (
    "A very subtle standing idle in place. The figure stays exactly as in the first frame for the whole clip: the "
    "same design, clothes, patterns, colours, outline, size and position; nothing is redrawn, nothing grows or "
    "shrinks. Only what already hangs loose on the figure in the first frame (its own hair or tail, the ends of its "
    "own clothes) sways by one big pixel and comes back, slowly; nothing is added, and a figure with nothing loose "
    "stays still; the clothes keep their shape. The body, the face, the hands and anything held stay still. The feet "
    "stay planted on the same ground line.")
PIXEL_ACTIONS: dict[str, ActionTemplate] = {
    "idle": replace(ACTIONS["idle"], motion=PIXEL_IDLE_MOTION, timeline=(
        _REST,
        (0.4, 5.6, "two slow sways of the loose ends, about one every 2.6 seconds"),
        (5.6, 6.0, "settle back into exactly the starting pose, position and scale"))),
}


# 有关键帧时（2026-12-13《三国守御录》关羽出手：写"朝画面右侧"、换描述都改不掉方向和握法，改成把"砍到位"
# 那一下画出来当尾帧给模型）视频只拍"原画姿势 → 关键帧姿势"，后半段停在关键帧上；单次动作的回收由
# 流程层把这段倒放接在后面做（pipeline.generate），所以这里不让模型往回收。
KEYFRAME_MOVE_S = 2.4


def with_keyframe(template: ActionTemplate) -> ActionTemplate:
    """这种动作配上关键帧以后的时间轴：从原画姿势动到最后一帧给的姿势，然后停住。"""
    return replace(template, timeline=(
        _REST,
        (CALM_SPAN_S, KEYFRAME_MOVE_S, "perform the motion so that it arrives exactly at the key pose supplied as "
         "the final frame (the same hands on the same grip, the same direction, the same weapon angle); every frame "
         "stays crisp and solid, with no motion blur, smear frames, speed lines, weapon trails or glowing arcs"),
        (KEYFRAME_MOVE_S, TEMPLATE_DURATION_S, "HOLD exactly that final-frame key pose with only faint breathing; "
         "never move back toward the starting pose")))


# 分段拍（2026-12-13《三国守御录》第六份请求：首尾两帧差得太远时模型猜不对中间怎么走，把"蓄力到顶"也画出来）：
# 每段一段视频，首帧是上一张关键帧（第一段是原画），尾帧是这一张；动作几乎占满整段，最后只停一小会儿，
# 不像单张关键帧那样停一大半（那段 6 秒的片子里真正在动的不到 1 秒）。
SEGMENT_ARRIVE_S = 5.2


def segment_template(template: ActionTemplate, index: int, count: int) -> ActionTemplate:
    """分段拍的第 index 段（从 0 数，共 count 段）：只做"首帧的姿势 → 尾帧的关键姿势"这一步。
    动作说明换成"整个动作的第几段"，免得模型在这一段里把整个攻击做完。"""
    motion = (f"This clip is part {index + 1} of {count} of ONE {template.name}; the parts are joined into one "
              "move. Animate ONLY the step described below, from the pose in the first frame to the key pose "
              "supplied as the final frame; nothing before or after that step, and never repeat it.")
    return replace(template, motion=motion, timeline=(
        (0.0, CALM_SPAN_S, "hold exactly the first-frame pose, nothing moves yet"),
        (CALM_SPAN_S, SEGMENT_ARRIVE_S, "move steadily from the first-frame pose so that it arrives exactly at the "
         "key pose supplied as the final frame (the same hands on the same grip, the same direction, the same weapon "
         "angle); every frame stays crisp and solid, with no motion blur, smear frames, speed lines, weapon trails "
         "or glowing arcs"),
        (SEGMENT_ARRIVE_S, TEMPLATE_DURATION_S, "HOLD exactly that final-frame key pose")))


def template_for(action: str, *, pixel_art: bool = False) -> ActionTemplate:
    """动作名对应的模板；像素画有专门版本时用专门版本。动作名不认识时抛 ValueError。"""
    if action not in ACTIONS:
        raise ValueError(f"Unknown action {action!r}; choose one of {', '.join(sorted(ACTIONS))}")
    return (PIXEL_ACTIONS.get(action) if pixel_art else None) or ACTIONS[action]


def default_padding(template: ActionTemplate, size: Sequence[int]) -> tuple[int, int, int, int]:
    """模板的边距比例换算成原画像素（448 像素的原画得到 Dusk 的 [96, 80, 96, 24]）。"""
    width, height = size
    left, top, right, bottom = template.padding
    return (round_half_up(left * width), round_half_up(top * height),
            round_half_up(right * width), round_half_up(bottom * height))
