#!/usr/bin/env python
"""agent/tools_schema.py — 宇树 G1 居家技能的 Function Calling 工具描述与模式映射。"""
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
}

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_objects",
        "description": (
            "列出厨房中所有可抓取物体与家具/容器（按距机器人距离升序），"
            "返回每项的 name、kind、pickupable、openable、receptacle、location、is_open、distance_m。"
            "只读工具，不改变仿真状态。适合在确认目标名称、寻找物体位置或检查当前持有状态时调用。"
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_object_info",
        "description": (
            "查询指定名称物体或容器的详细状态（location、in_closed_container、held_by_robot、"
            "openable、is_open、has_free_slot、distance_m、position）。"
            "若返回 OBJECT_NOT_FOUND，说明场景无此目标，应结合 list_objects 核实后停止或汇报无法完成。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "物体或容器的标准名称（如 'GlassCup'、'HoneyBottle'、'Pitcher'、'Plant'、'Microwave'、'DiningTable'、'CoffeeTable'、'TVStand'）",
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "navigate_to",
        "description": (
            "规划无碰撞 A* 路径并驱动宇树 G1 双足步行策略走到目标物体或容器/家具前停靠对齐。"
            "执行 open_container、close_container、pickup、put_down 前通常需先调用本工具靠近目标。"
            "错误码应对: OBJECT_NOT_FOUND=目标不存在（核实名称或汇报不可完成）; "
            "PATH_BLOCKED=A* 无可行路径，通常被障碍物堵住（若指令允许备选目标，可改走其他可达承载体；否则如实汇报受阻）; "
            "NAV_STUCK_HOLDING=手持物体行走受阻卡死（先调用 drop 原地脱手减轻负担，再轻装重试或改用备选路线）; "
            "BLOCKED / NAV_TIMEOUT=行走受阻或超时（可重试一次或改选备选目标）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_name": {
                    "type": "string",
                    "description": "目标物体或容器/家具名（如 'GlassCup'、'Microwave'、'Fridge'、'DiningTable'、'SideCabinet'、'CoffeeTable'、'TVStand'）",
                },
            },
            "required": ["target_name"],
        },
    },
    {
        "name": "open_container",
        "description": (
            "打开可开关容器门或抽屉（目前支持 'Microwave'、'Fridge'、'Drawer'；由机械手真实物理拉把手开启，已开启时幂等成功）。"
            "物体位于关闭的容器内时，必须先 navigate_to 该容器并 open_container，才能 pickup。"
            "错误码应对: TOO_FAR=距离停靠位过远（先 navigate_to 该容器）; "
            "NOT_OPENABLE=目标无开关机构（如 DiningTable）; OBJECT_NOT_FOUND=容器不存在。"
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
            "关闭已打开的容器门或抽屉（'Microwave'、'Fridge'、'Drawer'；已关闭时幂等成功）。"
            "错误码应对: TOO_FAR=先 navigate_to 该容器后再关闭; NOT_OPENABLE=目标无开关机构。"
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
            "控制 G1 右臂与五指灵巧手抓取指定物体。"
            "错误码应对: TOO_FAR=距离目标过远（先 navigate_to 该物体再拾取）; "
            "OBJECT_IN_CLOSED_CONTAINER=物体在关闭容器内，返回含 container 字段（先 navigate_to(container) 再 open_container(container)，之后再 pickup）; "
            "ALREADY_HOLDING=右手已有物体（先 put_down 到合适承载体或 drop 脱手，再拾取新物体）; "
            "NOT_PICKUPABLE=目标为固定家具不可拾取; OBJECT_NOT_FOUND=物体不存在; "
            "OUT_OF_REACH=当前位置右臂够取不可达（重新 navigate_to 对齐该物体后重试一次）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "要拾取的可抓物体名（如 'GlassCup'、'HoneyBottle'、'Juice'、'Jar'、'Kettle'、'FruitBowl'、'Pitcher'、'Plant'）",
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "put_down",
        "description": (
            "将当前右手持有的物体放到指定承载体或容器内（如 'DiningTable'、'KitchenCounter'、'SideCabinet'、'CoffeeTable'、'TVStand'、'Microwave'、'Fridge'、'Drawer'）。"
            "错误码应对: NOT_HOLDING=手里无物体（先 pickup 目标物体）; "
            "TOO_FAR=距离承载体过远（先 navigate_to 该承载体）; "
            "RECEPTACLE_CLOSED=目标容器当前关闭（先 open_container 打开后再放）; "
            "RECEPTACLE_FULL=该承载体预设空槽已满（改放其他有空槽的承载体，或先移走占用物）; "
            "NOT_A_RECEPTACLE / OBJECT_NOT_FOUND=目标不是合法承载体。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "receptacle_name": {
                    "type": "string",
                    "description": "目标承载体或容器名称（如 'DiningTable'、'KitchenCounter'、'SideCabinet'）",
                },
            },
            "required": ["receptacle_name"],
        },
    },
    {
        "name": "drop",
        "description": (
            "兜底脱手技能（无参数）：将当前右手持有的物体安全放到身前地面并张开五指。"
            "专用于手持物体遇到 NAV_STUCK_HOLDING 卡死或需腾出右手时脱手恢复。"
            "错误码应对: NOT_HOLDING=当前未持有物体，无需调用。"
        ),
        "parameters": {"type": "object", "properties": {}},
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
