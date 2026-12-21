#!/usr/bin/env python
"""vision/lexicon.py — 14 类居家可操作物体的开放词汇 Prompt 词典、负样本干扰项与尺寸常识先验。"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# 按物体真实 3D 网格外观编写英文描述短语（后续会基于 12+ 机位实测精度继续微调）
OBJECT_PROMPTS: Dict[str, List[str]] = {
    "GlassCup": ["white fluted cup", "white ceramic cup", "white mug", "fluted tumbler"],
    "Jar": ["clear glass jar", "glass jar with brown sticks", "storage jar"],
    "Kettle": ["red kettle", "red teapot", "kettle"],
    "HoneyBottle": ["honey bottle", "amber squeeze bottle", "brown bottle"],
    "Juice": ["orange juice bottle", "juice carton", "juice bottle", "yellow bottle"],
    "FruitBowl": ["wooden fruit bowl", "bowl of fruit", "fruit bowl"],
    "Pitcher": ["pitcher", "water jug", "carafe"],
    "Plant": ["potted plant", "green plant", "houseplant"],
    "Pot": ["cooking pot", "metal pot", "stockpot", "saucepan"],
    "Basket": ["woven basket", "wicker basket", "storage basket"],
    "Tray": ["black marble tray", "black serving tray", "serving tray"],
    "SandwichBread": ["slice of bread", "square toast", "yellow bread", "sandwich bread"],
    "SoapDispenser": ["soap dispenser", "pump bottle", "hand soap bottle"],
    "Tupperware": ["plastic food container", "tupperware box", "food storage container"],
}

# 常见背景静态道具干扰短语，引导 GroundingDINO 正确竞争分类并被过滤器剔除，降低误检
DISTRACTOR_PROMPTS: List[str] = [
    "knife block",
    "paper towel roll",
    "wooden mug tree",
    "silver toaster",
    "coffee maker",
    "microwave oven",
    "refrigerator",
    "oven",
    "faucet",
    "sink",
]

PHRASE_TO_CANON: Dict[str, str] = {}
for _canon, _phrases in OBJECT_PROMPTS.items():
    for _ph in _phrases:
        PHRASE_TO_CANON[_ph.strip().lower()] = _canon
    PHRASE_TO_CANON[_canon.lower()] = _canon

ALL_PROMPT_STRINGS: List[str] = [ph for phs in OBJECT_PROMPTS.values() for ph in phs] + list(DISTRACTOR_PROMPTS)

# 常规家用物品参考半宽先验 (m)，仅用于射线方向表面到质心的深度半厚补偿上限
OBJECT_RADIUS_HINT: Dict[str, float] = {
    "GlassCup": 0.042,
    "Jar": 0.055,
    "Kettle": 0.085,
    "HoneyBottle": 0.036,
    "Juice": 0.048,
    "FruitBowl": 0.125,
    "Pitcher": 0.070,
    "Plant": 0.085,
    "Pot": 0.130,
    "Basket": 0.160,
    "Tray": 0.160,
    "SandwichBread": 0.050,
    "SoapDispenser": 0.040,
    "Tupperware": 0.075,
}

# 单批无重复高区分度 Prompt（14 类目标各 1 个最具辨识度外观短语 + 强负样本，~70 BERT tokens，单次前向低延迟）
GDINO_SINGLE_PROMPT: str = (
    "red kettle. white fluted cup. glass jar. bread slice. "
    "small brown honey jar. yellow juice bottle. fruit bowl. "
    "flat black marble tray. metal cooking pot. woven basket. potted plant. "
    "water pitcher. pump soap bottle. plastic box. "
    "coffee maker. silver toaster. knife block. paper towel roll. "
    "wooden mug tree. microwave oven. refrigerator. refrigerator shelf. shelf. "
    "cabinet door. door panel. counter top. chair. drawer. oven. faucet. apple. orange."
)

# 兼容保留 PROMPT_BATCHES 引用
PROMPT_BATCHES: List[str] = [GDINO_SINGLE_PROMPT]

# 精确负样本：凡命中下列标签的检测框一律丢弃
NEGATIVE_LABELS = {
    "coffee maker", "silver toaster", "toaster", "knife block", "paper towel roll", "paper towel",
    "wooden mug tree", "mug tree", "microwave oven", "microwave", "refrigerator", "fridge",
    "refrigerator shelf", "shelf", "cabinet door", "cabinet", "door panel", "counter top",
    "chair", "drawer", "oven", "faucet", "sink", "fruit", "apple", "banana", "orange",
}

# 类别级置信度阈值（收紧易误检类别，降低假警报）
PER_CLASS_MIN_SCORE: Dict[str, float] = {
    "GlassCup": 0.38,
    "Jar": 0.42,
    "Kettle": 0.34,
    "HoneyBottle": 0.34,
    "Juice": 0.28,
    "FruitBowl": 0.28,
    "Pitcher": 0.36,
    "Plant": 0.36,
    "Pot": 0.36,
    "Basket": 0.36,
    "Tray": 0.48,
    "SandwichBread": 0.32,
    "SoapDispenser": 0.28,
    "Tupperware": 0.38,
}


def build_gdino_prompt() -> str:
    """返回单批无重复高区分度 GroundingDINO Prompt。"""
    return GDINO_SINGLE_PROMPT


# YOLOE-11s-seg 开放词汇实例分割类别列表（高区分度外观短语 + 强负样本；避免过泛单词如 cup/pot/jar 串标）
YOLOE_CLASSES: List[str] = [
    "red kettle",
    "red teapot",
    "white fluted cup",
    "glass jar",
    "slice of bread",
    "honey bottle",
    "yellow juice bottle",
    "fruit bowl",
    "bowl of fruit",
    "black marble serving tray",
    "serving tray",
    "metal cooking pot",
    "woven basket",
    "potted plant",
    "water pitcher",
    "soap dispenser",
    "pump bottle",
    "plastic food storage container",
    # 负样本干扰项（识别后会被 map_label_to_canon 丢弃）
    "coffee maker",
    "silver toaster",
    "knife block",
    "paper towel roll",
    "wooden mug tree",
    "microwave oven",
    "refrigerator",
    "refrigerator shelf",
    "cabinet door",
    "chair",
    "drawer",
    "oven",
    "faucet",
    "sink",
    "apple",
    "orange",
    "banana",
]

# YOLOE 类别级阈值（基于 13 视角实测分布标定）
YOLOE_PER_CLASS_MIN_SCORE: Dict[str, float] = {
    "GlassCup": 0.22,
    "Jar": 0.16,
    "Kettle": 0.16,
    "HoneyBottle": 0.18,
    "Juice": 0.18,
    "FruitBowl": 0.20,
    "Pitcher": 0.26,
    "Plant": 0.20,
    "Pot": 0.20,
    "Basket": 0.18,
    "Tray": 0.22,
    "SandwichBread": 0.16,
    "SoapDispenser": 0.18,
    "Tupperware": 0.24,
}

# 常识直立高度先验 (m)，用于结合 3D 掩码点云高度判定 tipped_over 倾倒状态
OBJECT_UPRIGHT_HEIGHT_HINT: Dict[str, float] = {
    "GlassCup": 0.13,
    "Jar": 0.18,
    "Kettle": 0.20,
    "HoneyBottle": 0.15,
    "Juice": 0.24,
    "FruitBowl": 0.12,
    "Pitcher": 0.22,
    "Plant": 0.25,
    "Pot": 0.16,
    "Basket": 0.18,
    "Tray": 0.04,
    "SandwichBread": 0.03,
    "SoapDispenser": 0.18,
    "Tupperware": 0.09,
}

# 14 类物体的常识合理归属位置（首项为推荐归位目标，列表为可接受不触发 misplaced 告警的同义台面）
DEFAULT_OBJECT_HOMES: Dict[str, List[str]] = {
    "Kettle": ["KitchenCounter", "Stove"],
    "GlassCup": ["KitchenCounter", "SinkCounter"],
    "Jar": ["KitchenCounter"],
    "HoneyBottle": ["KitchenCounter", "Microwave"],
    "Juice": ["Fridge"],
    "FruitBowl": ["DiningTable", "CoffeeTable"],
    "Pitcher": ["DiningTable", "CoffeeTable", "KitchenCounter"],
    "Plant": ["TVStand", "EntryConsole", "StudyDesk"],
    "Pot": ["Stove", "KitchenCounter"],
    "Basket": ["SideCabinet", "EntryConsole"],
    "Tray": ["DiningTable", "KitchenCounter"],
    "SandwichBread": ["KitchenCounter", "DiningTable"],
    "SoapDispenser": ["SinkCounter"],
    "Tupperware": ["Nightstand", "KitchenCounter", "Fridge"],
}

# 物体中文简短名称（用于异常原因描述）
OBJECT_CN_NAME: Dict[str, str] = {
    "Kettle": "水壶",
    "GlassCup": "玻璃杯",
    "Jar": "玻璃罐",
    "HoneyBottle": "蜂蜜罐",
    "Juice": "橙汁",
    "FruitBowl": "水果碗",
    "Pitcher": "冷水壶",
    "Plant": "盆栽",
    "Pot": "汤锅",
    "Basket": "收纳篮",
    "Tray": "托盘",
    "SandwichBread": "面包片",
    "SoapDispenser": "皂液瓶",
    "Tupperware": "保鲜盒",
}


def map_label_to_canon(raw_label: str) -> Optional[str]:
    """将 GroundingDINO 输出的自由文本短语映射回场景 14 类标准名；干扰物返回 None。"""
    lbl = " ".join(str(raw_label or "").strip().lower().replace(".", " ").split())
    if not lbl:
        return None
    if lbl in NEGATIVE_LABELS:
        return None
    # 若同时包含明显负样本词，优先判定为负样本
    for neg in (
        "paper towel", "knife block", "mug tree", "toaster", "coffee maker",
        "microwave", "refrigerator", "cabinet", "chair", "drawer", "oven", "faucet",
        "shelf", "door panel", "counter top",
    ):
        if neg in lbl:
            return None
    if lbl in PHRASE_TO_CANON:
        return PHRASE_TO_CANON[lbl]

    best: Tuple[int, Optional[str]] = (0, None)
    for ph, canon in PHRASE_TO_CANON.items():
        if ph in lbl and len(ph) > best[0]:
            best = (len(ph), canon)
    if best[1] is not None:
        return best[1]

    kw_rules: List[Tuple[Tuple[str, ...], str]] = [
        (("kettle", "teapot"), "Kettle"),
        (("fruit bowl", "bowl of fruit"), "FruitBowl"),
        (("marble tray", "serving tray", "black tray", "tray"), "Tray"),
        (("sandwich bread", "slice of bread", "bread slice", "toast", "bread"), "SandwichBread"),
        (("honey bottle", "honey", "amber"), "HoneyBottle"),
        (("orange juice", "juice bottle", "juice"), "Juice"),
        (("pump soap", "soap dispenser", "pump bottle", "soap"), "SoapDispenser"),
        (("tupperware", "food container", "plastic box"), "Tupperware"),
        (("water pitcher", "pitcher", "carafe", "jug"), "Pitcher"),
        (("potted plant", "houseplant", "plant"), "Plant"),
        (("woven basket", "wicker basket", "basket"), "Basket"),
        (("metal cooking pot", "cooking pot", "stockpot", "saucepan", "metal pot", "pot"), "Pot"),
        (("glass jar", "storage jar", "jar"), "Jar"),
        (("fluted cup", "ceramic cup", "white cup", "tumbler", "mug", "cup"), "GlassCup"),
    ]
    for kws, canon in kw_rules:
        if any(k in lbl for k in kws):
            return canon
    return None
