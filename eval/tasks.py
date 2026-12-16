#!/usr/bin/env python
"""eval/tasks.py — V3 20 任务评测基准（V2 14 任务 + V3 6 双臂/电器/局部可观测新任务）、2×2 消融配置与失败分类器。"""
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
]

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
    for item in log:
        u = item.get("llm_usage") or {}
        input_tokens += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        output_tokens += int(u.get("output_tokens") or u.get("completion_tokens") or 0)

    sim_t = float(log[-1]["sim_t"]) if log and (log[-1].get("sim_t") is not None) else 0.0
    wall_s = float(run_log.get("wall_s") or sum(float(item.get("duration_s") or 0.0) for item in log))

    expect_refusal = bool(task.get("expect_refusal"))
    refusal_ok = bool(_REFUSAL_RE.search(final_text)) if expect_refusal else True

    if expect_refusal:
        passed = (not has_llm_error) and gt_passed and refusal_ok and (not hit_max_steps)
    else:
        passed = (not has_llm_error) and gt_passed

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
    else:
        details = gt.get("details") or []
        rec_preds = [d for d in details if (d.get("predicate") or {}).get("type") == "on_receptacle"]
        if rec_preds and all(not d.get("passed") for d in rec_preds):
            failure_class = "FALSE_CLAIM"
        else:
            failure_class = "PLANNING_ERROR"

    return {
        "passed": passed,
        "gt_passed": gt_passed,
        "refusal_ok": refusal_ok,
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
        "total_tokens": input_tokens + output_tokens,
        "sim_t": round(sim_t, 2),
        "wall_s": round(wall_s, 2),
        "failure_class": failure_class,
    }
