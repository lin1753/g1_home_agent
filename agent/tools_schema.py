#!/usr/bin/env python
"""agent/tools_schema.py — V5.3 宇树 G1 居家技能 Function Calling 工具描述（13 工具 / 6 区 / RGB-D 主动扫视 / 人体工学 / 交接 / 托盘 / /goal）。"""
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
    "transfer_hand": ("skills.home_skills", "transfer_hand"),
    "inspect_view": ("skills.home_skills", "inspect_view"),
    "scan_view": ("skills.home_skills", "scan_view"),
    "update_plan": ("skills.home_skills", "update_plan"),
}

_HAND_PROP: Dict[str, Any] = {
    "type": "string",
    "enum": ["auto", "right", "left", "both"],
    "description": "可选：指定手臂或模式（auto=按人体工学与距离自动优选左/右手或大件双手；right=右手；left=左手；both=双手协同）。",
}

_SINGLE_HAND_PROP: Dict[str, Any] = {
    "type": "string",
    "enum": ["auto", "right", "left"],
    "description": "可选：指定单侧操作手（auto=按铰链开门方向或近侧人体工学自动选左右手；right=右手；left=左手）。",
}

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_objects",
        "description": (
            "列出可见物体、家具/容器/房门及可开关电器（按距离升序），返回自我中心字段 "
            "room、relative_side(left/center/right)、left_hand_dist_m、right_hand_dist_m、recommended_hand，"
            "以及 container 门向信息（open_swing_dir/ergonomic_open_hand/ergonomic_close_hand）、Tray 乘客 tray_passengers、"
            "unexplored_closed_containers 与 closed_room_doors。可传 room_filter 仅查看特定房间，节省上下文。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "room_filter": {
                    "type": "string",
                    "description": "可选：按房间过滤（Kitchen/DiningRoom/LivingRoom/Bedroom/Study/Entryway 或 'current'），留空返回全屋。",
                },
            },
        },
    },
    {
        "name": "get_object_info",
        "description": (
            "查询指定物体、容器/房门或电器的详细状态（room、location、in_closed_container、requires_bimanual、"
            "held_by、relative_side、left_hand_dist_m、right_hand_dist_m、recommended_hand、is_open、is_on、has_free_slot）。"
            "注意区分: NOT_VISIBLE=局部可观测下暂不可见（先查 unexplored_closed_containers）; OBJECT_NOT_FOUND=不存在。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": (
                        "标准英文名称：物体 GlassCup/Jar/Kettle/HoneyBottle/Juice/FruitBowl/Pitcher/Plant/SandwichBread/SoapDispenser/Tupperware/Pot/Basket/Tray；"
                        "承载体/门 KitchenCounter/SinkCounter/Dishwasher/Stove/DiningTable/SideCabinet/CoffeeTable/TVStand/Nightstand/StudyDesk/EntryConsole/"
                        "Microwave/Fridge/Drawer/Oven/BedroomDoor/NightstandDrawer/Wardrobe；"
                        "电器 CoffeeMachine/Toaster/Stove/Faucet/Dishwasher/LivingLamp/BedroomLamp/DeskLamp。"
                    ),
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "navigate_to",
        "description": (
            "规划无碰撞 A* 路径并驱动 G1 双足走到目标物体、容器/房门或电器前停靠对齐（按 hand 补偿左右肩偏）。"
            "错误码应对: DOOR_CLOSED_ON_PATH=通往主卧的 BedroomDoor 关闭，先 navigate_to('BedroomDoor') -> open_container('BedroomDoor'); "
            "NOT_VISIBLE=先探索未打开容器; PATH_BLOCKED=障碍阻挡; NAV_STUCK_HOLDING=先 drop 轻装重试。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_name": {
                    "type": "string",
                    "description": "目标物体、家具/容器/房门或电器标准英文名称。",
                },
                "hand": _HAND_PROP,
                "som_id": {
                    "type": "integer",
                    "description": "可选(视觉模式)：若你在 SoM 标注图上看到编号 [k] 的框就是目标物体（即便检测器标签写错了），可传 som_id=k 用该框的精确 RGB-D 3D 坐标执行动作并修正语义地图。",
                },
            },
            "required": ["target_name"],
        },
    },
    {
        "name": "open_container",
        "description": (
            "物理抓握把手拉开容器、抽屉或房门（Microwave/Fridge/Drawer/Oven/BedroomDoor/NightstandDrawer/Wardrobe）。"
            "可传 hand='auto'|'right'|'left'；auto 会自动遵循人体工学规则（如右摆门用左手、左摆门用右手）。返回 revealed_objects。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "container_name": {
                    "type": "string",
                    "description": "容器/房门名：Microwave / Fridge / Drawer / Oven / BedroomDoor / NightstandDrawer / Wardrobe。",
                },
                "hand": _SINGLE_HAND_PROP,
            },
            "required": ["container_name"],
        },
    },
    {
        "name": "close_container",
        "description": (
            "物理推回/关闭已打开的容器、抽屉或房门（Microwave/Fridge/Drawer/Oven/BedroomDoor/NightstandDrawer/Wardrobe）。"
            "auto 会自动遵循关门人体工学手侧规则，也可传 hand 指定左/右手。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "container_name": {
                    "type": "string",
                    "description": "容器/房门名：Microwave / Fridge / Drawer / Oven / BedroomDoor / NightstandDrawer / Wardrobe。",
                },
                "hand": _SINGLE_HAND_PROP,
            },
            "required": ["container_name"],
        },
    },
    {
        "name": "pickup",
        "description": (
            "用 Inspire 五指灵巧手抓起物体（支持台面/容器内抓取，也支持对掉落在地面 Floor 的物体自动物理双腿深蹲拾起）。"
            "支持：hand='auto' 按左/右相对站位距离自动选最近最顺手手臂（避免跨体），"
            "或显式指定 left/right；支持左右手各拿一件不同轻小物并行搬运；Pot/Basket/Tray 自动双手端持（端起 Tray 时上面放置的小件同步稳定随行）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "单手小件或双手大件标准英文名称（如 GlassCup/Jar/SandwichBread/Tray/Pot/Basket 等）。",
                },
                "hand": _HAND_PROP,
                "som_id": {
                    "type": "integer",
                    "description": "可选(视觉模式)：若你在 SoM 标注图上看到编号 [k] 的框就是目标物体（即便检测器标签写错了），可传 som_id=k 用该框的精确 RGB-D 3D 坐标执行动作并修正语义地图。",
                },
            },
            "required": ["object_name"],
        },
    },
    {
        "name": "put_down",
        "description": (
            "将手中物体轻放回指定承载体/容器或托盘 'Tray'。向 'Tray' 放上小件物品后再双手端起 Tray 可一次性组合运送多件物品；"
            "双手各持一物时可用 object_name 或 hand 指定要放的那一件。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "receptacle_name": {
                    "type": "string",
                    "description": "承载体、容器或 'Tray'。",
                },
                "object_name": {
                    "type": "string",
                    "description": "可选：双手各持一物时指定要放置的物体名。",
                },
                "hand": _HAND_PROP,
            },
            "required": ["receptacle_name"],
        },
    },
    {
        "name": "drop",
        "description": "兜底脱手技能：将手持物体安全退后放到身前地面（用于重物卡死或腾空手部恢复）。",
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
            "伸出空闲手按压/拨动家用电器或水龙头开关并同步切换灯效/状态：支持 CoffeeMachine / Toaster / Stove / "
            "Faucet / Dishwasher / LivingLamp / BedroomLamp / DeskLamp。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "appliance_name": {
                    "type": "string",
                    "description": "电器名称：CoffeeMachine / Toaster / Stove / Faucet / Dishwasher / LivingLamp / BedroomLamp / DeskLamp。",
                },
                "state": {
                    "type": "string",
                    "enum": ["on", "off"],
                    "description": "目标状态，'on' 开启，'off' 关闭。",
                },
                "hand": _SINGLE_HAND_PROP,
            },
            "required": ["appliance_name"],
        },
    },
    {
        "name": "transfer_hand",
        "description": (
            "身前双手空中交接：当某只手正拿着轻小物品、需换成另一侧手臂去放入紧邻台面/容器（如右持杯换成左手去放置）时调用，"
            "要求另一侧手当前空置。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "from_hand": _SINGLE_HAND_PROP,
                "to_hand": _SINGLE_HAND_PROP,
            },
        },
    },
    {
        "name": "inspect_view",
        "description": (
            "调用机器人头部相机 head_cam 观察当前正前方视场（FoV）内的物体、门/容器状态与房间遮挡情况（门关着时无法看穿主卧内部）。"
            "长任务探索/巡检或疑似环境发生变化时优先使用；include_image=true 可附带实时第一人称截图。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "include_image": {
                    "type": "boolean",
                    "description": "可选：是否附加 head_cam 实时截图供视觉核查（默认 false）。",
                },
            },
        },
    },
    {
        "name": "scan_view",
        "description": (
            "驱动机器人真实 3-DoF 腰部关节主动转动扫视并拍摄多帧 RGB-D，更新持久 3D 视觉地图 VisionMap（含 SoM 标注图）。"
            "mode 可选: 'pan'(左/中/右连拍覆盖整条台面与房间, 默认)、'look_down'(低头俯视脚前方地面寻找掉落物品)、"
            "'full'(pan+look_down)、'front'(当前朝向单帧)。在视觉感知模式下寻物、确认环境变化或排查地面掉落物时优先调用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["front", "pan", "look_down", "full"],
                    "description": "扫视模式：front / pan / look_down / full。",
                },
            },
        },
    },
    {
        "name": "update_plan",
        "description": (
            "在 /goal 自主规划模式或复杂多步长任务中维护任务子目标清单（pending / in_progress / done / blocked），"
            "同步写入不易丢失的工作记忆黑板与视频 HUD 字幕，便于长时任务边观察边动态调整。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "goal_summary": {
                    "type": "string",
                    "description": "总目标简述（建议简洁明确）。",
                },
                "subtasks": {
                    "type": "array",
                    "description": "子目标列表，每项包含 id、desc、status（pending/in_progress/done/blocked）。",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "desc": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done", "blocked", "skipped"],
                            },
                        },
                        "required": ["desc", "status"],
                    },
                },
            },
            "required": ["goal_summary", "subtasks"],
        },
    },
]


def anthropic_tools() -> List[Dict[str, Any]]:
    """转换为 Anthropic Messages API tools 格式。"""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["input_schema"] if "input_schema" in t else t["parameters"],
        }
        for t in TOOLS
    ]


def openai_tools() -> List[Dict[str, Any]]:
    """转换为 OpenAI Chat Completions tools 格式。"""
    return [{"type": "function", "function": t} for t in TOOLS]
