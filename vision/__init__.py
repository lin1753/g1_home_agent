"""vision/ — V5 方案 C 具身视觉感知栈 (RGB-D + GroundingDINO + 3D反投影 + SoM + VisionMap)。"""
from vision.detector_client import OpenVocabDetectorClient
from vision.grounding_3d import backproject_detection_3d
from vision.lexicon import (
    ALL_PROMPT_STRINGS,
    DISTRACTOR_PROMPTS,
    OBJECT_PROMPTS,
    OBJECT_RADIUS_HINT,
    PHRASE_TO_CANON,
    build_gdino_prompt,
    map_label_to_canon,
)
from vision.som_annotator import annotate_som_image
from vision.vision_map import VisionMap, VisionPipeline

__all__ = [
    "OpenVocabDetectorClient",
    "backproject_detection_3d",
    "OBJECT_PROMPTS",
    "DISTRACTOR_PROMPTS",
    "PHRASE_TO_CANON",
    "ALL_PROMPT_STRINGS",
    "OBJECT_RADIUS_HINT",
    "build_gdino_prompt",
    "map_label_to_canon",
    "annotate_som_image",
    "VisionMap",
    "VisionPipeline",
]
