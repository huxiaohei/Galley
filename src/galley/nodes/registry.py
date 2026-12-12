"""Galley 节点注册表：每个节点一个文件，按领域放在 image/、sound/、anim/ 下，在这里汇总。

新增节点：在对应领域的目录新建文件写节点类，然后在下面 import 并加进 _NODES 和 NODE_DISPLAY_NAME_MAPPINGS。
"""
from galley.nodes.anim.action import GalleyAnimAction
from galley.nodes.anim.load_clip import GalleyAnimLoadClip
from galley.nodes.anim.master import GalleyAnimMaster
from galley.nodes.anim.motion_expand import GalleyMotionExpand
from galley.nodes.anim.review import GalleyAnimExport, GalleyAnimProfile, GalleyAnimReview
from galley.nodes.anim.steps import (
    GalleyAnimCut,
    GalleyAnimFinish,
    GalleyAnimGates,
    GalleyAnimMatte,
    GalleyAnimPrepare,
    GalleyAnimRegister,
)
from galley.nodes.anim.video_generate import GalleyVideoGenerate
from galley.nodes.image.cloud_edit import GalleyCloudEdit
from galley.nodes.image.cloud_generate import GalleyCloudGenerate
from galley.nodes.image.compose_template import GalleyComposeTemplate
from galley.nodes.image.make_seamless import GalleyMakeSeamless
from galley.nodes.image.prompt_expand import GalleyPromptExpand
from galley.nodes.image.qc_review import GalleyQCReview
from galley.nodes.image.qc_score import GalleyQCScore
from galley.nodes.image.reference_analyze import GalleyReferenceAnalyze
from galley.nodes.image.reference_images import GalleyReferenceImages
from galley.nodes.image.remove_background import GalleyRemoveBackground
from galley.nodes.image.save_asset import GalleySaveAsset
from galley.nodes.image.sprite_sheet import GalleySpriteSheet
from galley.nodes.image.style_card import GalleyStyleCard
from galley.nodes.sound.sound_generate import GalleySoundGenerate
from galley.nodes.sound.sound_process import GalleySoundProcess
from galley.nodes.sound.sound_save import GalleySaveSound

_NODES: tuple[type, ...] = (
    GalleyStyleCard, GalleyReferenceImages, GalleyPromptExpand, GalleyReferenceAnalyze,
    GalleyCloudGenerate, GalleyCloudEdit, GalleyRemoveBackground, GalleyMakeSeamless,
    GalleyQCScore, GalleyQCReview, GalleyComposeTemplate, GalleySpriteSheet, GalleySaveAsset,
    GalleySoundGenerate, GalleySoundProcess, GalleySaveSound,
    GalleyAnimMaster, GalleyAnimAction, GalleyMotionExpand, GalleyAnimPrepare, GalleyVideoGenerate,
    GalleyAnimLoadClip, GalleyAnimGates, GalleyAnimMatte, GalleyAnimRegister, GalleyAnimFinish, GalleyAnimCut,
    GalleyAnimReview, GalleyAnimExport, GalleyAnimProfile,
)

NODE_CLASS_MAPPINGS: dict[str, type] = {c.__name__: c for c in _NODES}



NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "GalleyStyleCard": "Galley Style Card", "GalleyReferenceImages": "Galley Reference Images",
    "GalleyPromptExpand": "Galley Prompt Expand", "GalleyReferenceAnalyze": "Galley Reference Analyze",
    "GalleyCloudGenerate": "Galley Cloud Generate", "GalleyCloudEdit": "Galley Cloud Edit",
    "GalleyRemoveBackground": "Galley Remove Background", "GalleyMakeSeamless": "Galley Make Seamless",
    "GalleyQCScore": "Galley QC Score", "GalleyQCReview": "Galley QC Review",
    "GalleyComposeTemplate": "Galley Compose Template", "GalleySpriteSheet": "Galley Sprite Sheet",
    "GalleySaveAsset": "Galley Save Asset", "GalleySoundGenerate": "Galley Sound Generate",
    "GalleySoundProcess": "Galley Sound Process", "GalleySaveSound": "Galley Save Sound",
    "GalleyAnimMaster": "Galley Anim Master", "GalleyAnimAction": "Galley Anim Action",
    "GalleyMotionExpand": "Galley Motion Expand", "GalleyAnimPrepare": "Galley Anim Prepare",
    "GalleyVideoGenerate": "Galley Video Generate", "GalleyAnimLoadClip": "Galley Anim Load Clip",
    "GalleyAnimGates": "Galley Anim Gates", "GalleyAnimMatte": "Galley Anim Matte",
    "GalleyAnimRegister": "Galley Anim Register", "GalleyAnimFinish": "Galley Anim Finish",
    "GalleyAnimCut": "Galley Anim Cut", "GalleyAnimReview": "Galley Anim Review",
    "GalleyAnimExport": "Galley Anim Export", "GalleyAnimProfile": "Galley Anim Profile",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GalleyAnimAction",
    "GalleyAnimCut",
    "GalleyAnimExport",
    "GalleyAnimFinish",
    "GalleyAnimGates",
    "GalleyAnimLoadClip",
    "GalleyAnimMaster",
    "GalleyAnimMatte",
    "GalleyAnimPrepare",
    "GalleyAnimProfile",
    "GalleyAnimRegister",
    "GalleyAnimReview",
    "GalleyCloudEdit",
    "GalleyCloudGenerate",
    "GalleyComposeTemplate",
    "GalleyMakeSeamless",
    "GalleyMotionExpand",
    "GalleyPromptExpand",
    "GalleyQCReview",
    "GalleyQCScore",
    "GalleyReferenceAnalyze",
    "GalleyReferenceImages",
    "GalleyRemoveBackground",
    "GalleySaveAsset",
    "GalleySaveSound",
    "GalleySoundGenerate",
    "GalleySoundProcess",
    "GalleySpriteSheet",
    "GalleyStyleCard",
    "GalleyVideoGenerate",
]
