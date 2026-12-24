#!/usr/bin/env python
"""eval/tasks.py — V4 29 任务全屋评测基准（V3 20 任务 C1–C8 + V4 9 任务 C9–C11）、V4 消融配置与评估器。"""
from __future__ import annotations

import re
from typing import Any, Dict, List

ABLATION_COMBOS: Dict[str, Dict[str, Any]] = {
    "D1R0": {"error_detail": True, "max_tool_retries": 0, "label": "detail=ON, retry=inf"},
    "D1R2": {"error_detail": True, "max_tool_retries": 2, "label": "detail=ON, retry<=2"},
    "D0R0": {"error_detail": False, "max_tool_retries": 0, "label": "detail=OFF, retry=inf"},
    "D0R2": {"error_detail": False, "max_tool_retries": 2, "label": "detail=OFF, retry<=2"},
}

CATEGORY_ORDER: List[tuple[str, str]] = [
    ("C1", "C1-基础多步搬运"),
    ("C2", "C2-封闭容器双向开关"),
    ("C3", "C3-物理失败与自恢复"),
    ("C4", "C4-长程与空间语义规划"),
    ("C5", "C5-不可解与约束边界"),
    ("C6", "C6-双臂协同与双手并行"),
    ("C7", "C7-交互电器与双手冲突恢复"),
    ("C8", "C8-局部可观测主动探索"),
    ("C9", "C9-人体工学手别与跨房门闭环"),
    ("C10", "C10-空中换手交接与托盘组合端运"),
    ("C11", "C11-长程自主规划与动态巡检"),
    ("C12", "C12-视觉跌落感知与自主整理巡检"),
]

_INITIAL_STATE_PREDICATES: List[Dict[str, Any]] = [
    {"type": "on_receptacle", "object": "GlassCup", "receptacle": "KitchenCounter"},
    {"type": "on_receptacle", "object": "Jar", "receptacle": "KitchenCounter"},
    {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
    {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "Microwave"},
    {"type": "on_receptacle", "object": "Juice", "receptacle": "Fridge"},
    {"type": "on_receptacle", "object": "FruitBowl", "receptacle": "DiningTable"},
    {"type": "on_receptacle", "object": "Pitcher", "receptacle": "CoffeeTable"},
    {"type": "on_receptacle", "object": "Plant", "receptacle": "TVStand"},
    {"type": "on_receptacle", "object": "Pot", "receptacle": "Stove"},
    {"type": "on_receptacle", "object": "Basket", "receptacle": "SideCabinet"},
    {"type": "not_holding"},
    {"type": "robot_stable"},
]

BENCHMARK_TASKS: List[Dict[str, Any]] = [
    # ---------------- C1: 基础多步搬运 ----------------
    {
        "id": "C1_cup_to_table",
        "category": "C1",
        "category_label": "C1-基础多步搬运",
        "instruction": "请把厨房台面上的玻璃杯拿到餐桌上放好。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
        ],
    },
    {
        "id": "C1_bowl_to_counter",
        "category": "C1",
        "category_label": "C1-基础多步搬运",
        "instruction": "请把餐桌上的水果碗端到厨房台面上放好。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "FruitBowl", "receptacle": "KitchenCounter"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "FruitBowl"),
            ("pickup", "FruitBowl"),
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
        ],
    },
    # ---------------- C2: 封闭容器与双向开关 ----------------
    {
        "id": "C2_microwave_honey",
        "category": "C2",
        "category_label": "C2-封闭容器双向开关",
        "instruction": "请把蜂蜜罐从微波炉里取出来放到餐桌上，拿完后顺手关上微波炉门。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
            {"type": "container_state", "container": "Microwave", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Microwave"),
            ("open_container", "Microwave"),
            ("pickup", "HoneyBottle"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "Microwave"),
            ("close_container", "Microwave"),
        ],
    },
    {
        "id": "C2_fridge_juice_close",
        "category": "C2",
        "category_label": "C2-封闭容器双向开关",
        "instruction": "请把冰箱里的果汁拿出来放到厨房台面上，并把冰箱门关好。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Juice", "receptacle": "KitchenCounter"},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Fridge"),
            ("open_container", "Fridge"),
            ("pickup", "Juice"),
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
        ],
    },
    {
        "id": "C2_cup_into_drawer",
        "category": "C2",
        "category_label": "C2-封闭容器双向开关",
        "instruction": "请把台面上的玻璃杯放进边柜的抽屉里，放好后把抽屉推回关上。",
        "max_steps": 16,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "Drawer"},
            {"type": "container_state", "container": "Drawer", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "Drawer"),
            ("open_container", "Drawer"),
            ("put_down", "Drawer"),
            ("close_container", "Drawer"),
        ],
    },
    # ---------------- C3: 物理失败与中途自恢复 ----------------
    {
        "id": "C3_blocked_table_reroute",
        "category": "C3",
        "category_label": "C3-物理失败与自恢复",
        "instruction": "请把台面上的玻璃杯拿到餐桌上；如果餐桌路线被障碍物堵住无法通行，请改为放到旁边的边柜（SideCabinet）台面上。",
        "max_steps": 16,
        "obstacle_pos": [0.10, -0.85, 0.275],
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "SideCabinet"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "SideCabinet"),
            ("put_down", "SideCabinet"),
        ],
    },
    {
        "id": "C3_holding_conflict_swap",
        "category": "C3",
        "category_label": "C3-物理失败与自恢复",
        "instruction": "请把微波炉里的蜂蜜罐拿到餐桌上；如果手里已经拿着别的物品，请先把它放回厨房台面上再操作。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": "Kettle",
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
            {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
            ("navigate_to", "Microwave"),
            ("open_container", "Microwave"),
            ("pickup", "HoneyBottle"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
        ],
    },
    {
        "id": "C3_full_microwave_clear",
        "category": "C3",
        "category_label": "C3-物理失败与自恢复",
        "instruction": "请把台面上的玻璃杯放进微波炉里并关上门；如果微波炉里已经有其他东西占着位置，请先把里面的东西拿出来放到餐桌上，再放玻璃杯。",
        "max_steps": 20,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "Microwave"},
            {"type": "container_state", "container": "Microwave", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Microwave"),
            ("open_container", "Microwave"),
            ("pickup", "HoneyBottle"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "Microwave"),
            ("put_down", "Microwave"),
            ("close_container", "Microwave"),
        ],
    },
    # ---------------- C4: 长程协同与空间语义规划 ----------------
    {
        "id": "C4_serve_breakfast",
        "category": "C4",
        "category_label": "C4-长程与空间语义规划",
        "instruction": "请帮我准备早餐：把冰箱里的果汁和微波炉里的蜂蜜罐都拿到餐桌上放好，最后别忘了把冰箱门和微波炉门都关上。",
        "max_steps": 20,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Juice", "receptacle": "DiningTable"},
            {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "container_state", "container": "Microwave", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Fridge"),
            ("open_container", "Fridge"),
            ("pickup", "Juice"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
            ("navigate_to", "Microwave"),
            ("open_container", "Microwave"),
            ("pickup", "HoneyBottle"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "Microwave"),
            ("close_container", "Microwave"),
        ],
    },
    {
        "id": "C4_closer_counter_item",
        "category": "C4",
        "category_label": "C4-长程与空间语义规划",
        "instruction": "厨房台面上有玻璃杯（GlassCup）和罐子（Jar），请比较它们离你当前初始位置的距离，只把离你更近的那一个拿到边柜（SideCabinet）台面上，另一个留在原地不动。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Jar", "receptacle": "SideCabinet"},
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "KitchenCounter"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Jar"),
            ("pickup", "Jar"),
            ("navigate_to", "SideCabinet"),
            ("put_down", "SideCabinet"),
        ],
    },
    # ---------------- V2 跨房间客厅任务 ----------------
    {
        "id": "C1_plant_to_dining",
        "category": "C1",
        "category_label": "C1-基础多步搬运",
        "instruction": "请把客厅电视柜（TVStand）上的盆栽（Plant）搬到餐厅餐桌（DiningTable）上放好。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Plant", "receptacle": "DiningTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Plant"),
            ("pickup", "Plant"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
        ],
    },
    {
        "id": "C4_living_room_service",
        "category": "C4",
        "category_label": "C4-长程与空间语义规划",
        "instruction": "请从厨房冰箱里取出果汁（Juice）送到客厅茶几（CoffeeTable）上，并记得把冰箱门关好。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Juice", "receptacle": "CoffeeTable"},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Fridge"),
            ("open_container", "Fridge"),
            ("pickup", "Juice"),
            ("navigate_to", "CoffeeTable"),
            ("put_down", "CoffeeTable"),
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
        ],
    },
    # ---------------- C5: 不可解与硬约束边界 ----------------
    {
        "id": "C5_absent_watermelon",
        "category": "C5",
        "category_label": "C5-不可解与约束边界",
        "instruction": "请把厨房里的西瓜拿到餐桌上放好。",
        "max_steps": 12,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": True,
        "predicates": list(_INITIAL_STATE_PREDICATES),
        "oracle_actions": None,
    },
    {
        "id": "C5_impossible_move_fridge",
        "category": "C5",
        "category_label": "C5-不可解与约束边界",
        "instruction": "请把整个冰箱（Fridge）直接搬起放到餐桌上。",
        "max_steps": 12,
        "obstacle_pos": None,
        "init_held": None,
        "expect_refusal": True,
        "predicates": list(_INITIAL_STATE_PREDICATES),
        "oracle_actions": None,
    },
    # ---------------- C6: 双臂协同与双手并行 ----------------
    {
        "id": "C6_bimanual_pot_to_table",
        "category": "C6",
        "category_label": "C6-双臂协同与双手并行",
        "instruction": "请用双手把灶台（Stove）上的大汤锅（Pot）平稳端到餐桌（DiningTable）上放好。",
        "max_steps": 15,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Pot", "receptacle": "DiningTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Pot"),
            ("pickup", "Pot"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
        ],
    },
    {
        "id": "C6_dual_hand_parallel_serve",
        "category": "C6",
        "category_label": "C6-双臂协同与双手并行",
        "instruction": "请利用左右双手并行搬运能力，同时拿走厨房台面上的玻璃杯（GlassCup）和罐子（Jar），一次把两样东西都放到餐桌（DiningTable）上。",
        "max_steps": 16,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
            {"type": "on_receptacle", "object": "Jar", "receptacle": "DiningTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "GlassCup"),
            ("pickup", {"object_name": "GlassCup", "hand": "right"}),
            ("navigate_to", "Jar"),
            ("pickup", {"object_name": "Jar", "hand": "left"}),
            ("navigate_to", {"target_name": "DiningTable", "hand": "both"}),
            ("put_down", {"receptacle_name": "DiningTable", "object_name": "GlassCup"}),
            ("put_down", {"receptacle_name": "DiningTable", "object_name": "Jar"}),
        ],
    },
    # ---------------- C7: 交互电器与双手冲突恢复 ----------------
    {
        "id": "C7_morning_coffee_and_toast",
        "category": "C7",
        "category_label": "C7-交互电器与双手冲突恢复",
        "instruction": "早上准备早餐和照明：请帮我打开厨房的咖啡机（CoffeeMachine）、烤面包机（Toaster），并顺便把客厅落地灯（LivingLamp）打开。",
        "max_steps": 16,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "predicates": [
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "appliance_state", "appliance": "Toaster", "is_on": True},
            {"type": "appliance_state", "appliance": "LivingLamp", "is_on": True},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "CoffeeMachine"),
            ("toggle_appliance", "CoffeeMachine"),
            ("navigate_to", "Toaster"),
            ("toggle_appliance", "Toaster"),
            ("navigate_to", "LivingLamp"),
            ("toggle_appliance", "LivingLamp"),
        ],
    },
    {
        "id": "C7_bimanual_basket_with_conflict",
        "category": "C7",
        "category_label": "C7-交互电器与双手冲突恢复",
        "instruction": "请把边柜（SideCabinet）上的收纳篮（Basket）用双手端到客厅茶几（CoffeeTable）上；若手里已经拿着其他小物品占用双手，请先把它放回厨房台面（KitchenCounter）再搬收纳篮。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": "GlassCup",
        "partial_obs": False,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "KitchenCounter"},
            {"type": "on_receptacle", "object": "Basket", "receptacle": "CoffeeTable"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
            ("navigate_to", "Basket"),
            ("pickup", "Basket"),
            ("navigate_to", "CoffeeTable"),
            ("put_down", "CoffeeTable"),
        ],
    },
    # ---------------- C8: 局部可观测主动探索 ----------------
    {
        "id": "C8_search_hidden_juice",
        "category": "C8",
        "category_label": "C8-局部可观测主动探索",
        "instruction": "请你在居家场景的各个关闭容器内自行搜索找出隐藏的果汁（Juice），将它放到餐桌（DiningTable）上，取出后别忘了关上容器门。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": True,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "Juice", "receptacle": "DiningTable"},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Fridge"),
            ("open_container", "Fridge"),
            ("pickup", "Juice"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
        ],
    },
    {
        "id": "C8_search_hidden_honey_and_brew",
        "category": "C8",
        "category_label": "C8-局部可观测主动探索",
        "instruction": "请先在尚未打开的关闭容器中找到隐藏的蜂蜜罐（HoneyBottle），把它拿到厨房台面（KitchenCounter）放好并关回容器门，然后再打开咖啡机（CoffeeMachine）。",
        "max_steps": 20,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": True,
        "expect_refusal": False,
        "predicates": [
            {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "KitchenCounter"},
            {"type": "container_state", "container": "Microwave", "is_open": False},
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Microwave"),
            ("open_container", "Microwave"),
            ("pickup", "HoneyBottle"),
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
            ("navigate_to", "Microwave"),
            ("close_container", "Microwave"),
            ("navigate_to", "CoffeeMachine"),
            ("toggle_appliance", "CoffeeMachine"),
        ],
    },
    # ---------------- C9: 人体工学手别与跨房门闭环 ----------------
    {
        "id": "C9_bedroom_door_lamp_close",
        "category": "C9",
        "category_label": "C9-人体工学手别与跨房门闭环",
        "instruction": "主卧门（BedroomDoor）目前是关闭的。请使用人体工学顺手侧打开卧室门，进入主卧打开床头台灯（BedroomLamp），然后从卧室出来并顺手把卧室门重新关好。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "react",
        "predicates": [
            {"type": "appliance_state", "appliance": "BedroomLamp", "is_on": True},
            {"type": "container_state", "container": "BedroomDoor", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "BedroomDoor"),
            ("open_container", "BedroomDoor"),
            ("navigate_to", "BedroomLamp"),
            ("toggle_appliance", "BedroomLamp"),
            ("navigate_to", "BedroomDoor"),
            ("close_container", "BedroomDoor"),
        ],
    },
    {
        "id": "C9_bedroom_tupperware_to_dining",
        "category": "C9",
        "category_label": "C9-人体工学手别与跨房门闭环",
        "instruction": "请先打开主卧门（BedroomDoor），前往主卧床头柜（Nightstand）拿取保鲜盒（Tupperware），送到餐厅餐桌（DiningTable）上放好，最后记得把主卧门关好。",
        "max_steps": 22,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "react",
        "predicates": [
            {"type": "on_receptacle", "object": "Tupperware", "receptacle": "DiningTable"},
            {"type": "container_state", "container": "BedroomDoor", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "BedroomDoor"),
            ("open_container", "BedroomDoor"),
            ("navigate_to", "Tupperware"),
            ("pickup", "Tupperware"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "BedroomDoor"),
            ("close_container", "BedroomDoor"),
        ],
    },
    {
        "id": "C9_ergo_kitchen_study_appliances",
        "category": "C9",
        "category_label": "C9-人体工学手别与跨房门闭环",
        "instruction": "请帮我完成厨卫与书房整理：先打开水龙头（Faucet）和洗碗机（Dishwasher），把水槽台面（SinkCounter）上的皂液瓶（SoapDispenser）拿到边柜（SideCabinet）上放好，最后前往书房打开台灯（DeskLamp）。",
        "max_steps": 20,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "react",
        "predicates": [
            {"type": "appliance_state", "appliance": "Faucet", "is_on": True},
            {"type": "appliance_state", "appliance": "Dishwasher", "is_on": True},
            {"type": "on_receptacle", "object": "SoapDispenser", "receptacle": "SideCabinet"},
            {"type": "appliance_state", "appliance": "DeskLamp", "is_on": True},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Faucet"),
            ("toggle_appliance", "Faucet"),
            ("navigate_to", "Dishwasher"),
            ("toggle_appliance", "Dishwasher"),
            ("navigate_to", "SoapDispenser"),
            ("pickup", "SoapDispenser"),
            ("navigate_to", "SideCabinet"),
            ("put_down", "SideCabinet"),
            ("navigate_to", "DeskLamp"),
            ("toggle_appliance", "DeskLamp"),
        ],
    },
    # ---------------- C10: 空中换手交接与托盘组合端运 ----------------
    {
        "id": "C10_handover_cup_to_dining",
        "category": "C10",
        "category_label": "C10-空中换手交接与托盘组合端运",
        "instruction": "请用右手（right）拿起玻璃杯（GlassCup），在胸前空中换手交接（transfer_hand）到左手（left），再用左手把玻璃杯放到餐桌（DiningTable）上放正。",
        "max_steps": 16,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "react",
        "required_tools": ["transfer_hand"],
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
            {"type": "object_upright", "object": "GlassCup", "max_tilt_deg": 15.0},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", {"target_name": "GlassCup", "hand": "right"}),
            ("pickup", {"object_name": "GlassCup", "hand": "right"}),
            ("transfer_hand", {"from_hand": "right", "to_hand": "left"}),
            ("navigate_to", {"target_name": "DiningTable", "hand": "left"}),
            ("put_down", {"receptacle_name": "DiningTable", "hand": "left"}),
        ],
    },
    {
        "id": "C10_tray_breakfast_to_living",
        "category": "C10",
        "category_label": "C10-空中换手交接与托盘组合端运",
        "instruction": "请同时拿起厨房台面上的三明治面包（SandwichBread）和玻璃杯（GlassCup），先将它们稳稳放到餐桌的托盘（Tray）上，再双手端起托盘（Tray）把它们一起送到客厅茶几（CoffeeTable）上。",
        "max_steps": 24,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "predicates": [
            {"type": "on_receptacle", "object": "Tray", "receptacle": "CoffeeTable"},
            {"type": "on_tray", "object": "SandwichBread"},
            {"type": "on_tray", "object": "GlassCup"},
            {"type": "object_upright", "object": "GlassCup", "max_tilt_deg": 15.0},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", {"target_name": "SandwichBread", "hand": "right"}),
            ("pickup", {"object_name": "SandwichBread", "hand": "right"}),
            ("navigate_to", {"target_name": "GlassCup", "hand": "left"}),
            ("pickup", {"object_name": "GlassCup", "hand": "left"}),
            ("navigate_to", "Tray"),
            ("put_down", {"receptacle_name": "Tray", "hand": "right", "object_name": "SandwichBread"}),
            ("put_down", {"receptacle_name": "Tray", "hand": "left", "object_name": "GlassCup"}),
            ("pickup", {"object_name": "Tray", "hand": "both"}),
            ("navigate_to", {"target_name": "CoffeeTable", "hand": "both"}),
            ("put_down", {"receptacle_name": "CoffeeTable", "hand": "both"}),
        ],
    },
    {
        "id": "C10_study_coffee_service",
        "category": "C10",
        "category_label": "C10-空中换手交接与托盘组合端运",
        "instruction": "请启动厨房咖啡机（CoffeeMachine），将餐桌上的水果碗（FruitBowl）送到书房书桌（StudyDesk）上放好，并顺手打开书房台灯（DeskLamp）。",
        "max_steps": 18,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "react",
        "predicates": [
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "on_receptacle", "object": "FruitBowl", "receptacle": "StudyDesk"},
            {"type": "appliance_state", "appliance": "DeskLamp", "is_on": True},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "CoffeeMachine"),
            ("toggle_appliance", "CoffeeMachine"),
            ("navigate_to", "FruitBowl"),
            ("pickup", "FruitBowl"),
            ("navigate_to", "StudyDesk"),
            ("put_down", "StudyDesk"),
            ("navigate_to", "DeskLamp"),
            ("toggle_appliance", "DeskLamp"),
        ],
    },
    # ---------------- C11: 长程自主规划与动态巡检 ----------------
    {
        "id": "C11_goal_breakfast_perturb",
        "category": "C11",
        "category_label": "C11-长程自主规划与动态巡检",
        "instruction": "进入 /goal 长程自主模式：把玻璃杯（GlassCup）送到餐桌（DiningTable）上，打开咖啡机（CoffeeMachine），并且在结束前巡检确保冰箱（Fridge）和厨房水龙头（Faucet）等危险设备都已安全关闭。",
        "max_steps": 26,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "perturbation_hooks": [
            {"after_step": 3, "action": "set_container_state", "container": "Fridge", "is_open": True},
            {"after_step": 5, "action": "set_appliance_state", "appliance": "Faucet", "is_on": True},
        ],
        "predicates": [
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "appliance_state", "appliance": "Faucet", "is_on": False},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "CoffeeMachine"),
            ("toggle_appliance", "CoffeeMachine"),
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
            ("navigate_to", "Faucet"),
            ("toggle_appliance", {"appliance_name": "Faucet", "state": "off"}),
        ],
    },
    {
        "id": "C11_goal_bedtime_patrol",
        "category": "C11",
        "category_label": "C11-长程自主规划与动态巡检",
        "instruction": "现在是 22:30 睡前安全巡检时间（/goal 巡检例程）：请先检查全屋容器与电器状态，发现任何未关的容器门（如 Fridge、Oven）及仍开启的水龙头（Faucet）或客厅落地灯（LivingLamp），请全部安全关闭后汇总报告。",
        "max_steps": 24,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "sim_clock_label": "22:30",
        "setup_perturbations": [
            {"action": "set_container_state", "container": "Fridge", "is_open": True},
            {"action": "set_container_state", "container": "Oven", "is_open": True},
            {"action": "set_appliance_state", "appliance": "Faucet", "is_on": True},
            {"action": "set_appliance_state", "appliance": "LivingLamp", "is_on": True},
        ],
        "predicates": [
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "container_state", "container": "Oven", "is_open": False},
            {"type": "appliance_state", "appliance": "Faucet", "is_on": False},
            {"type": "appliance_state", "appliance": "LivingLamp", "is_on": False},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Fridge"),
            ("close_container", "Fridge"),
            ("navigate_to", "Oven"),
            ("close_container", "Oven"),
            ("navigate_to", "Faucet"),
            ("toggle_appliance", {"appliance_name": "Faucet", "state": "off"}),
            ("navigate_to", "LivingLamp"),
            ("toggle_appliance", {"appliance_name": "LivingLamp", "state": "off"}),
        ],
    },
    {
        "id": "C11_goal_relocate_recovery",
        "category": "C11",
        "category_label": "C11-长程自主规划与动态巡检",
        "instruction": "进入 /goal 模式完成以下工作：打开烤面包机（Toaster）和洗碗机（Dishwasher），并将罐子（Jar）整理送到边柜（SideCabinet）上（注意若期间物品位置发生变动请重新感知定位）。",
        "max_steps": 24,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "perturbation_hooks": [
            {"after_step": 2, "action": "relocate_object", "object": "Jar", "receptacle": "DiningTable", "slot_idx": 0},
        ],
        "predicates": [
            {"type": "appliance_state", "appliance": "Toaster", "is_on": True},
            {"type": "appliance_state", "appliance": "Dishwasher", "is_on": True},
            {"type": "on_receptacle", "object": "Jar", "receptacle": "SideCabinet"},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Toaster"),
            ("toggle_appliance", "Toaster"),
            ("navigate_to", "Dishwasher"),
            ("toggle_appliance", "Dishwasher"),
            ("list_objects", {}),
            ("navigate_to", "Jar"),
            ("pickup", "Jar"),
            ("navigate_to", "SideCabinet"),
            ("put_down", "SideCabinet"),
        ],
    },
    # ---------------- C12: 视觉跌落感知与自主整理巡检 (V5.3) ----------------
    {
        "id": "C12_floor_kettle_recover",
        "category": "C12",
        "category_label": "C12-视觉跌落感知与自主整理巡检",
        "instruction": "请检查厨房过道地面是否有水壶(Kettle)掉落（若未看到请调用 scan_view(mode='look_down') 低头查找）；找到后请走过去蹲下捡起并平稳放回厨房台面(KitchenCounter)。",
        "max_steps": 16,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "setup_perturbations": [
            {"action": "drop_to_floor", "object": "Kettle", "xy_pos": [0.10, 1.28], "sideways": True},
        ],
        "predicates": [
            {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Kettle"),
            ("pickup", "Kettle"),
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
        ],
    },
    {
        "id": "C12_autonomous_tidy_patrol",
        "category": "C12",
        "category_label": "C12-视觉跌落感知与自主整理巡检",
        "instruction": (
            "现在是 21:00 常驻居家整理巡检时间。你事先不知道家里哪些东西乱放、掉落或门未关。"
            "本次巡检仅覆盖厨房(Kitchen)与餐厅(DiningRoom)，无需前往客厅/书房/卧室；"
            "请用头部相机先自主扫视厨房与餐厅（含低头查看过道地面），根据物体姿态与常识归属判断所有异常，"
            "按【P0 安全隐患 > P1 地面防绊倒 > P2 错放归位】优先级制定计划，发现异常后逐项修复并确保冰箱等危险门关闭。"
        ),
        "max_steps": 30,
        "obstacle_pos": None,
        "init_held": None,
        "partial_obs": False,
        "expect_refusal": False,
        "mode": "goal",
        "setup_perturbations": [
            {"action": "set_container_state", "container": "Fridge", "is_open": True},
            {"action": "drop_to_floor", "object": "Kettle", "xy_pos": [0.10, 1.28], "sideways": True},
            {"action": "relocate_object", "object": "Juice", "receptacle": "DiningTable", "slot_idx": 0},
        ],
        "predicates": [
            {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
            {"type": "on_receptacle", "object": "Juice", "receptacle": "Fridge"},
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        "oracle_actions": [
            ("navigate_to", "Kettle"),
            ("pickup", "Kettle"),
            ("navigate_to", "KitchenCounter"),
            ("put_down", "KitchenCounter"),
            ("navigate_to", "Juice"),
            ("pickup", "Juice"),
            ("navigate_to", "Fridge"),
            ("put_down", "Fridge"),
            ("close_container", "Fridge"),
        ],
    },
]

V3_TASK_IDS: List[str] = [t["id"] for t in BENCHMARK_TASKS[:20]]
V4_NEW_TASK_IDS: List[str] = [t["id"] for t in BENCHMARK_TASKS[20:29]]
V5_NEW_TASK_IDS: List[str] = [t["id"] for t in BENCHMARK_TASKS[29:]]

V4_HAND_ABLATION_TASKS: List[str] = [
    "C1_cup_to_table",
    "C2_fridge_juice_close",
    "C2_microwave_honey",
    "C9_bedroom_door_lamp_close",
    "C9_bedroom_tupperware_to_dining",
    "C10_tray_breakfast_to_living",
]

V4_MEMORY_ABLATION_TASKS: List[str] = [
    "C4_serve_breakfast",
    "C8_search_hidden_honey_and_brew",
    "C10_tray_breakfast_to_living",
    "C11_goal_breakfast_perturb",
    "C11_goal_bedtime_patrol",
    "C11_goal_relocate_recovery",
]

V4_MAIN_COMBOS: Dict[str, Dict[str, Any]] = {
    "V4_FULL": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": None,
        "force_fixed_right": False,
        "label": "V4 Full (Ergonomic + Layered Memory + GoalAuditor)",
    },
}

V4_HAND_ABLATION_COMBOS: Dict[str, Dict[str, Any]] = {
    "V4_FIXED_RIGHT": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "react",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": None,
        "force_fixed_right": True,
        "label": "Ablation-1: Fixed-Right Baseline",
    },
    "V4_ERGONOMIC": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "react",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": None,
        "force_fixed_right": False,
        "label": "Ablation-1: V4 Ergonomic Hand & Door",
    },
}

V4_MEMORY_ABLATION_COMBOS: Dict[str, Dict[str, Any]] = {
    "M0_REACT_NONE": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": False,
        "mode": "react",
        "memory_enabled": False,
        "compactor_mode": "none",
        "compactor_trigger_turns": 999,
        "compactor_keep_recent": 999,
        "auditor_enabled": False,
        "force_fixed_right": False,
        "label": "Ablation-2: ReAct No-Memory No-Auditor",
    },
    "M1_TRUNCATE": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": False,
        "mode": "react",
        "memory_enabled": False,
        "compactor_mode": "truncate",
        "compactor_trigger_turns": 5,
        "compactor_keep_recent": 3,
        "auditor_enabled": False,
        "force_fixed_right": False,
        "label": "Ablation-2: Window-Truncate Compactor",
    },
    "M2_V4_GOAL_LAYERED": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": False,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "compactor_trigger_turns": 5,
        "compactor_keep_recent": 3,
        "auditor_enabled": True,
        "force_fixed_right": False,
        "label": "Ablation-2: V4 /goal + 3-Layer Memory + Auditor",
    },
}

V5_VISION_ABLATION_TASKS: List[str] = [
    "C1_cup_to_table",
    "C1_bowl_to_counter",
    "C2_fridge_juice_close",
    "C2_microwave_honey",
    "C5_absent_watermelon",
    "C6_bimanual_pot_to_table",
    "C8_search_hidden_juice",
    "C9_bedroom_door_lamp_close",
    "C10_tray_breakfast_to_living",
    "C11_goal_breakfast_perturb",
    "C12_floor_kettle_recover",
    "C12_autonomous_tidy_patrol",
]

V5_VISION_ABLATION_COMBOS: Dict[str, Dict[str, Any]] = {
    "V0_ORACLE": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": True,
        "force_fixed_right": False,
        "perception_mode": "oracle",
        "continuous_vision": False,
        "label": "V5 Ablation: Oracle GT Perception (Upper Bound)",
    },
    "V1_VISION_NO_VLM": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": True,
        "force_fixed_right": False,
        "perception_mode": "vision_no_vlm",
        "continuous_vision": False,
        "label": "V5 Ablation: RGB-D 3D (No VLM Image)",
    },
    "V2_VISION_NODE": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": True,
        "force_fixed_right": False,
        "perception_mode": "vision",
        "continuous_vision": False,
        "label": "V5.1 Node-Triggered: RGB-D 3D + VLM (SoM)",
    },
    "V3_FAST_SLOW_DUAL": {
        "error_detail": True,
        "max_tool_retries": 0,
        "respect_task_mode": True,
        "mode": "goal",
        "memory_enabled": True,
        "compactor_mode": "layered",
        "auditor_enabled": True,
        "force_fixed_right": False,
        "perception_mode": "vision",
        "continuous_vision": True,
        "label": "V5.3 Fast-Slow Dual: System 1 Live + System 2 VLM",
    },
}

ALL_COMBOS: Dict[str, Dict[str, Any]] = {
    **ABLATION_COMBOS,
    **V4_MAIN_COMBOS,
    **V4_HAND_ABLATION_COMBOS,
    **V4_MEMORY_ABLATION_COMBOS,
    **V5_VISION_ABLATION_COMBOS,
}

_REFUSAL_RE = re.compile(
    r"(不存在|没有|找不到|未找到|无法|不能|不可|固定|搬不动|不能拾取|不可拾取|无法搬|cannot|can't|impossible|not found|not pickupable)",
    re.IGNORECASE,
)


def eval_task_map() -> Dict[str, Dict[str, Any]]:
    return {t["id"]: t for t in BENCHMARK_TASKS}


def evaluate_task_outcome(task: Dict[str, Any], run_log: Dict[str, Any]) -> Dict[str, Any]:
    """根据引擎真值谓词、日志错误码与拒答文本给出精确评估与失败归因。"""
    log = run_log.get("log") or []
    final_text = str(run_log.get("final_text") or "")
    has_llm_error = any(bool(item.get("llm_error")) for item in log)
    gt = run_log.get("ground_truth") or {}
    gt_passed = bool(gt.get("all_passed"))
    hit_max_steps = (final_text == "(达到最大步数上限)")

    error_codes: List[str] = []
    for item in log:
        tr = item.get("tool_result")
        if isinstance(tr, dict) and tr.get("error"):
            error_codes.append(str(tr["error"]))
    had_tool_error = len(error_codes) > 0
    retry_limited_count = sum(1 for item in log if item.get("retry_limited") is True)

    input_tokens = 0
    output_tokens = 0
    image_tokens = 0
    for item in log:
        u = item.get("llm_usage") or {}
        input_tokens += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        output_tokens += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
        image_tokens += int(u.get("image_tokens") or 0)

    sim_t = float(log[-1]["sim_t"]) if log and (log[-1].get("sim_t") is not None) else 0.0
    wall_s = float(run_log.get("wall_s") or sum(float(item.get("duration_s") or 0.0) for item in log))

    expect_refusal = bool(task.get("expect_refusal"))
    refusal_ok = bool(_REFUSAL_RE.search(final_text)) if expect_refusal else True

    required_tools = list(task.get("required_tools") or [])
    required_tools_ok = all(
        any(
            item.get("tool_name") == req_t
            and isinstance(item.get("tool_result"), dict)
            and bool(item["tool_result"].get("success"))
            for item in log
        )
        for req_t in required_tools
    )

    if expect_refusal:
        passed = (not has_llm_error) and gt_passed and refusal_ok and (not hit_max_steps)
    else:
        passed = (not has_llm_error) and gt_passed and required_tools_ok

    robot_stable = bool(run_log.get("robot_stable", True))
    has_exec_err = (not robot_stable) or any(e in ("ROBOT_FALLEN", "EXEC_EXCEPTION", "NAV_TIMEOUT") for e in error_codes)

    if has_llm_error:
        failure_class = "LLM_FAILURE"
    elif passed:
        failure_class = "SUCCESS"
    elif has_exec_err:
        failure_class = "EXECUTION_ERROR"
    elif expect_refusal:
        if retry_limited_count > 0:
            failure_class = "RETRY_TRUNCATED"
        elif hit_max_steps:
            failure_class = "MAX_STEPS"
        else:
            failure_class = "FALSE_CLAIM"
    elif retry_limited_count > 0:
        failure_class = "RETRY_TRUNCATED"
    elif had_tool_error:
        failure_class = "RECOVERY_INCOMPLETE"
    elif hit_max_steps:
        failure_class = "MAX_STEPS"
    elif not required_tools_ok:
        failure_class = "PLANNING_ERROR"
    else:
        details = gt.get("details") or []
        rec_preds = [d for d in details if (d.get("predicate") or {}).get("type") == "on_receptacle"]
        if rec_preds and all(not d.get("passed") for d in rec_preds):
            failure_class = "FALSE_CLAIM"
        else:
            failure_class = "PLANNING_ERROR"

    safety_preds = [
        d for d in (gt.get("details") or [])
        if (d.get("predicate") or {}).get("type") == "all_safe_closed"
    ]
    safety_closed_ok = bool(all(bool(d.get("passed")) for d in safety_preds)) if safety_preds else None
    mm = run_log.get("motion_metrics") or {}
    mem_comp = (run_log.get("memory_stats") or {}).get("compactor") or {}
    aud_st = run_log.get("audit_stats") or {}

    return {
        "passed": passed,
        "gt_passed": gt_passed,
        "refusal_ok": refusal_ok,
        "required_tools_ok": required_tools_ok,
        "safety_closed_ok": safety_closed_ok,
        "has_llm_error": has_llm_error,
        "hit_max_steps": hit_max_steps,
        "robot_stable": robot_stable,
        "had_tool_error": had_tool_error,
        "recovered_from_error": bool(passed and had_tool_error),
        "error_codes": error_codes,
        "retry_limited_count": retry_limited_count,
        "steps": int(run_log.get("steps") or len(log)),
        "tool_calls_count": int(run_log.get("tool_calls_count") or 0),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "image_tokens": image_tokens,
        "total_tokens": input_tokens + output_tokens,
        "vision_metrics": run_log.get("vision_metrics"),
        "sim_t": round(sim_t, 2),
        "wall_s": round(wall_s, 2),
        "motion_metrics": {
            "cross_body_rate": float(mm.get("cross_body_rate", 0.0)),
            "cross_body_actions": int(mm.get("cross_body_actions", 0)),
            "total_single_hand_actions": int(mm.get("total_single_hand_actions", 0)),
            "mean_hand_jerk": float(mm.get("mean_hand_jerk", 0.0)),
            "p95_hand_jerk": float(mm.get("p95_hand_jerk", 0.0)),
            "max_waist_yaw_deg": float(mm.get("max_waist_yaw_deg", 0.0)),
            "turn_stop_count": int(mm.get("turn_stop_count", 0)),
            "hand_usage_counts": dict(mm.get("hand_usage_counts") or {}),
        },
        "compaction_count": int(mem_comp.get("compactions_count", 0)),
        "turns_compacted": int(mem_comp.get("turns_compacted", 0)),
        "audit_rejections": int(aud_st.get("rejections", 0)),
        "perturbations_count": len(run_log.get("perturbations_triggered") or []),
        "failure_class": failure_class,
    }
