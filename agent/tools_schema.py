#!/usr/bin/env python
"""agent/tools_schema.py — V3 宇树 G1 居家技能 Function Calling 工具描述（9 工具 / 双臂 / 电器 / 局部可观测）。"""
from __future__ import annotations

from typing import Any, Dict, List

TOOL_EXPORTS = {
    "list_objects": ("skills.home_skills", "list_objects"),
    "get_object_info": ("skills.home_skills", "get_object_info"),
    "navigate_to": ("skills.home_skills", "navigate_to"),
    "open_container": ("skills.home_skills", "open_container"),
    "close_container": ("skills.home_skills", "close_container"),
    "pickup": ("skills.home_skills", "pickup"),
    "put_down": ("skills.home_skills", "put_down"),
    "drop": ("skills.home_skills", "drop"),
    "toggle_appliance": ("skills.home_skills", "toggle_appliance"),
}

_HAND_PROP: Dict[str, Any] = {
    "type": "string",
    "enum": ["auto", "right", "left", "both"],
    "description": "可选：指定手臂或模式（auto=自动优先空手/大件用双手，right=右手，left=左手，both=双手协同）。",
}

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_objects",
        "description": (
            "列出当前可见的物体、家具/容器及可开关电器（按距机器人距离升序），"
            "返回每项的 name、kind、pickupable、openable、receptacle、toggleable、requires_bimanual、"
            "location、is_open、is_on、distance_m，同时返回 held_right/held_left/held_bimanual 及 "
            "unexplored_closed_containers（局部可观测模式下尚未打开查看的关闭容器列表）。"
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_object_info",
        "description": (
            "查询指定物体、容器或电器的详细状态（location、in_closed_container、requires_bimanual、held_by、"
            "is_open、is_on、has_free_slot、distance_m）。"
            "注意区分: NOT_VISIBLE=局部可观测下暂不可见（可能藏在 unexplored_closed_containers 关闭容器里，先打开再查）; "
            "OBJECT_NOT_FOUND=场景中不存在该名称。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": (
                        "标准英文名称：物体 GlassCup/Jar/Kettle/HoneyBottle/Juice/FruitBowl/Pitcher/Plant/Pot/Basket，"
                        "家具容器 KitchenCounter/Stove/DiningTable/SideCabinet/CoffeeTable/TVStand/Microwave/Fridge/Drawer，"
                        "电器 CoffeeMachine/Toaster/Stove/LivingLamp。"
                    ),
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "navigate_to",
        "description": (
            "规划无碰撞 A* 路径并驱动宇树 G1 双足走到目标物体、容器/家具或电器前停靠对齐。"
            "错误码应对: OBJECT_NOT_FOUND=目标不存在; "
            "NOT_VISIBLE=物体隐藏在未打开容器内，先导航打开 unexplored_closed_containers; "
            "PATH_BLOCKED=被障碍物堵住（若有备选目标则改选，否则汇报）; "
            "NAV_STUCK_HOLDING=手持重物卡死（可先 drop 脱手后重试或改用备选目标）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_name": {
                    "type": "string",
                    "description": "目标物体、家具/容器或电器名称（如 'GlassCup'、'Pot'、'Basket'、'CoffeeMachine'、'Stove'、'LivingLamp'、'DiningTable'）。",
                },
                "hand": _HAND_PROP,
            },
            "required": ["target_name"],
        },
    },
    {
        "name": "open_container",
        "description": (
            "用空闲手臂真实物理拉把手打开可开关容器或抽屉（'Microwave'、'Fridge'、'Drawer'；已开时幂等）。"
            "开启后返回 revealed_objects。局部可观测搜索或抓取密封容器内物体前必须先调用本工具。"
            "错误码: TOO_FAR=先 navigate_to; HANDS_BUSY=双手均占先放下至少一件; NOT_OPENABLE=非可开容器。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "container_name": {
                    "type": "string",
                    "description": "容器名称（'Microwave'、'Fridge' 或 'Drawer'）",
                },
            },
            "required": ["container_name"],
        },
    },
    {
        "name": "close_container",
        "description": (
            "用空闲手臂物理推/关已打开的容器门或抽屉（'Microwave'、'Fridge'、'Drawer'；已关时幂等）。"
            "错误码: TOO_FAR=先 navigate_to; HANDS_BUSY=双手均占先放下至少一件; NOT_OPENABLE=非可开容器。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "container_name": {
                    "type": "string",
                    "description": "容器名称（'Microwave'、'Fridge' 或 'Drawer'）",
                },
            },
            "required": ["container_name"],
        },
    },
    {
        "name": "pickup",
        "description": (
            "控制 G1 机械臂与 Inspire 五指灵巧手抓取指定物体。支持单手独立连拿两件轻小物品（右空用右、右忙用左，如 GlassCup+Jar）"
            "以及 16-DoF 双臂协同端持大件/重物（'Pot'、'Basket' 会自动启用双手）。"
            "错误码应对: TOO_FAR=先 navigate_to(object_name); "
            "OBJECT_IN_CLOSED_CONTAINER=先 navigate_to(container) + open_container(container); "
            "NOT_VISIBLE=物体未发现，先去打开 unexplored_closed_containers; "
            "HANDS_BUSY=大件('Pot'/'Basket')需双手空闲，请先 put_down 或 drop 已持物体; "
            "ALREADY_HOLDING=目标手(或双手)已被占用，先 put_down/drop; "
            "NOT_PICKUPABLE / OBJECT_NOT_FOUND。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "可抓物体名：GlassCup/Jar/Kettle/HoneyBottle/Juice/FruitBowl/Pitcher/Plant（单手），Pot/Basket（双手）。",
                },
                "hand": _HAND_PROP,
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "put_down",
        "description": (
            "将手中物体零瞬移轻放回指定承载体或容器（'KitchenCounter'、'Stove'、'DiningTable'、'SideCabinet'、"
            "'CoffeeTable'、'TVStand'、'Microwave'、'Fridge'、'Drawer'）。当双手各持一件不同物体时，可通过 object_name 或 hand 指定要放的那一件。"
            "错误码应对: NOT_HOLDING=无该物体; TOO_FAR=先 navigate_to(receptacle_name); "
            "RECEPTACLE_CLOSED=先 open_container; RECEPTACLE_FULL=改选其他承载体或先清空占位物体。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "receptacle_name": {
                    "type": "string",
                    "description": "目标承载体或容器名称（如 'DiningTable'、'CoffeeTable'、'KitchenCounter'）。",
                },
                "object_name": {
                    "type": "string",
                    "description": "可选：双手各持一物时指定要放置的物体名（如 'GlassCup' 或 'Jar'）。",
                },
                "hand": _HAND_PROP,
            },
            "required": ["receptacle_name"],
        },
    },
    {
        "name": "drop",
        "description": (
            "兜底脱手技能：将手持物体安全退后并放到身前地面。"
            "专用于 NAV_STUCK_HOLDING 卡死或急需腾空机械手时脱手恢复。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hand": _HAND_PROP,
            },
        },
    },
    {
        "name": "toggle_appliance",
        "description": (
            "用空闲手伸出食指按压/拨动真实可交互家用电器的物理开关或旋钮并同步切换灯光/指示态："
            "目前支持 'CoffeeMachine'（咖啡机按钮）、'Toaster'（烤面包机拉杆）、'Stove'（灶台旋钮）、'LivingLamp'（客厅落地灯）。"
            "错误码应对: TOO_FAR=先 navigate_to(appliance_name); HANDS_BUSY=先放下物体; "
            "NOT_TOGGLEABLE / OBJECT_NOT_FOUND。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "appliance_name": {
                    "type": "string",
                    "description": "电器名称：'CoffeeMachine'、'Toaster'、'Stove' 或 'LivingLamp'。",
                },
                "state": {
                    "type": "string",
                    "enum": ["on", "off"],
                    "description": "目标开关状态，默认 'on'（开启='on'，关闭='off'）。",
                },
            },
            "required": ["appliance_name"],
        },
    },
]


def anthropic_tools() -> List[Dict[str, Any]]:
    """转换为 Anthropic Messages API tools 格式。"""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in TOOLS
    ]


def openai_tools() -> List[Dict[str, Any]]:
    """转换为 OpenAI Chat Completions tools 格式。"""
    return [{"type": "function", "function": t} for t in TOOLS]
