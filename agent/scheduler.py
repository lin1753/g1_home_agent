#!/usr/bin/env python
"""agent/scheduler.py — V4 居家定时日程与自主巡检调度器 (/schedule & /patrol)。"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from agent.agent_loop import run_agent
from agent.llm_client import create_llm_client
from agent.memory import PersistentHomeMemory
from sim.g1_sim import G1HomeSim

DEFAULT_DAILY_SCHEDULE: List[Dict[str, Any]] = [
    {
        "id": "morning_breakfast",
        "sim_clock": "07:30",
        "title": "早餐准备",
        "instruction": (
            "现在是早晨 07:30，请执行定时早餐例程：打开咖啡机(CoffeeMachine)，"
            "从厨房取出三明治面包(SandwichBread)和玻璃杯(GlassCup)摆到餐厅餐桌(DiningTable)上。"
        ),
        "setup_perturbations": [],
        "max_steps": 16,
        "predicates": [
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "on_receptacle", "object": "SandwichBread", "receptacle": "DiningTable"},
            {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
    },
    {
        "id": "midday_tidy",
        "sim_clock": "13:00",
        "title": "午间茶水归整",
        "instruction": (
            "现在是午间 13:00，请把客厅茶几(CoffeeTable)上的水壶(Pitcher)送回厨房操作台(KitchenCounter)，"
            "并关闭早晨留着开启的咖啡机(CoffeeMachine)。"
        ),
        "setup_perturbations": [
            {"action": "set_appliance_state", "appliance": "CoffeeMachine", "is_on": True},
        ],
        "max_steps": 14,
        "predicates": [
            {"type": "on_receptacle", "object": "Pitcher", "receptacle": "KitchenCounter"},
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": False},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
    },
    {
        "id": "evening_comfort",
        "sim_clock": "19:00",
        "title": "晚间书房照明",
        "instruction": (
            "现在是傍晚 19:00，请打开客厅落地灯(LivingLamp)，并前往书房打开台灯(DeskLamp)。"
        ),
        "setup_perturbations": [],
        "max_steps": 12,
        "predicates": [
            {"type": "appliance_state", "appliance": "LivingLamp", "is_on": True},
            {"type": "appliance_state", "appliance": "DeskLamp", "is_on": True},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
    },
    {
        "id": "bedtime_patrol",
        "sim_clock": "22:30",
        "title": "睡前全屋安全巡检",
        "instruction": (
            "现在是 22:30 睡前安全巡检时间：请先用 list_objects/inspect_view 检查全屋容器门与水电气开关状态，"
            "发现任何未关的危险门(如 Fridge/Oven/Microwave)、未关的水龙头(Faucet)或仍亮着的客厅落地灯(LivingLamp)，"
            "全部安全关闭后汇报巡检结果。"
        ),
        "setup_perturbations": [
            {"action": "set_container_state", "container": "Fridge", "is_open": True},
            {"action": "set_appliance_state", "appliance": "Faucet", "is_on": True},
            {"action": "set_appliance_state", "appliance": "LivingLamp", "is_on": True},
        ],
        "max_steps": 18,
        "predicates": [
            {"type": "container_state", "container": "Fridge", "is_open": False},
            {"type": "appliance_state", "appliance": "Faucet", "is_on": False},
            {"type": "appliance_state", "appliance": "LivingLamp", "is_on": False},
            {"type": "all_safe_closed"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
    },
]


def apply_world_perturbations(sim: G1HomeSim, events: List[Dict[str, Any]]) -> List[str]:
    """执行场景状态扰动脚本并返回生效事件描述。"""
    applied: List[str] = []
    for ev in events or []:
        act = ev.get("action")
        if act == "relocate_object":
            ok = sim.relocate_object(ev["object"], ev["receptacle"], slot_idx=int(ev.get("slot_idx", 0)))
            if ok:
                applied.append(f"relocate_object({ev['object']}->{ev['receptacle']})")
        elif act == "set_container_state":
            ok = sim.set_container_state(ev["container"], bool(ev.get("is_open", True)))
            if ok:
                applied.append(f"set_container_state({ev['container']}={bool(ev.get('is_open', True))})")
        elif act == "set_appliance_state":
            ok = sim.set_appliance_state(ev["appliance"], bool(ev.get("is_on", True)))
            if ok:
                applied.append(f"set_appliance_state({ev['appliance']}={bool(ev.get('is_on', True))})")
        elif act == "set_obstacle":
            pos = ev.get("pos")
            sim.set_obstacle(pos)
            applied.append(f"set_obstacle({pos})")
        elif act == "drop_to_floor":
            ok = sim.drop_object_to_floor(
                ev["object"],
                xy_pos=ev.get("xy_pos"),
                sideways=bool(ev.get("sideways", True)),
            )
            if ok:
                applied.append(f"drop_to_floor({ev['object']})")
    return applied


AUTONOMOUS_TIDY_ROUTINE: Dict[str, Any] = {
    "id": "autonomous_tidy_patrol",
    "sim_clock": "21:00",
    "title": "常驻居家自主整理巡检",
    "instruction": (
        "现在是 21:00 常驻居家整理巡检时间。你事先不知道家里哪些东西乱放、掉落或门未关。"
        "本次巡检仅覆盖厨房(Kitchen)与餐厅(DiningRoom)，无需前往客厅/书房/卧室；"
        "请用头部相机先自主扫视厨房与餐厅（含低头查看过道地面），根据物体姿态(pose_state)与"
        "常识归属(expected_home/location_status)判断所有异常，按【P0 安全隐患 > P1 地面防绊倒 > P2 错放归位】"
        "优先级制定计划，发现异常后逐项立即修复并确保冰箱等危险容器门全部关好后汇报整理清单。"
    ),
    "setup_perturbations": [
        {"action": "set_container_state", "container": "Fridge", "is_open": True},
        {"action": "drop_to_floor", "object": "Kettle", "xy_pos": [0.10, 1.28], "sideways": True},
        {"action": "relocate_object", "object": "Juice", "receptacle": "DiningTable", "slot_idx": 0},
    ],
    "max_steps": 30,
    "predicates": [
        {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
        {"type": "on_receptacle", "object": "Juice", "receptacle": "Fridge"},
        {"type": "container_state", "container": "Fridge", "is_open": False},
        {"type": "not_holding"},
        {"type": "robot_stable"},
    ],
}

VISION_DAILY_SCHEDULE: List[Dict[str, Any]] = list(DEFAULT_DAILY_SCHEDULE) + [AUTONOMOUS_TIDY_ROUTINE]


class HomeScheduler:
    """结合 PersistentHomeMemory 的家庭模拟时钟例程调度器。"""

    def __init__(
        self,
        sim: G1HomeSim,
        memory_store_path: Optional[str] = None,
        routines: Optional[List[Dict[str, Any]]] = None,
    ):
        self.sim = sim
        self.memory = PersistentHomeMemory(store_path=memory_store_path)
        self.routines = list(routines or DEFAULT_DAILY_SCHEDULE)

    def get_routine(self, routine_id: str) -> Dict[str, Any]:
        rid = (routine_id or "").strip().lower()
        for rt in self.routines + [AUTONOMOUS_TIDY_ROUTINE]:
            if rt["id"].lower() == rid or rt["sim_clock"] == rid:
                return rt
        raise KeyError(f"未知定时例程 '{routine_id}'，可选: {[r['id'] for r in self.routines] + [AUTONOMOUS_TIDY_ROUTINE['id']]}")

    def run_routine(
        self,
        routine_or_id: Any,
        llm_client: Optional[Any] = None,
        provider: str = "anthropic",
        model: Optional[str] = None,
        log_dir: Optional[str] = None,
        reset_scene: bool = True,
        verbose: bool = True,
        perception_mode: str = "oracle",
        vision_backend: str = "grounding_dino",
        continuous_vision: Optional[bool] = None,
    ) -> Dict[str, Any]:
        rt = self.get_routine(routine_or_id) if isinstance(routine_or_id, str) else dict(routine_or_id)
        if reset_scene:
            self.sim.reset(perception_mode=perception_mode)
        setup_applied = apply_world_perturbations(self.sim, rt.get("setup_perturbations") or [])
        client = llm_client
        if client is None and perception_mode == "oracle":
            client = create_llm_client(provider=provider, model=model)
        log_path = os.path.join(log_dir, f"schedule_{rt['id']}.json") if log_dir else None

        res = run_agent(
            self.sim,
            rt["instruction"],
            max_steps=int(rt.get("max_steps", 16)),
            log_path=log_path,
            verbose=verbose,
            llm_client=client,
            provider=provider,
            model=model,
            predicates=rt.get("predicates"),
            mode="goal",
            memory_enabled=True,
            compactor_mode="layered",
            auditor_enabled=True,
            persistent_memory=self.memory,
            sim_clock_label=f"{rt.get('sim_clock', '')} {rt.get('title', rt['id'])}".strip(),
            routine_name=rt["id"],
            perception_mode=perception_mode,
            vision_backend=vision_backend,
            continuous_vision=continuous_vision,
        )
        return {
            "routine_id": rt["id"],
            "sim_clock": rt.get("sim_clock"),
            "title": rt.get("title"),
            "setup_applied": setup_applied,
            "run_log": res,
            "passed": bool((res.get("ground_truth") or {}).get("all_passed", True)) and res.get("robot_stable", False),
        }

    def run_schedule(
        self,
        routine_ids: Optional[List[str]] = None,
        provider: str = "anthropic",
        model: Optional[str] = None,
        mock_map: Optional[Dict[str, Any]] = None,
        log_dir: Optional[str] = None,
        verbose: bool = True,
        perception_mode: str = "oracle",
        vision_backend: str = "grounding_dino",
        continuous_vision: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        targets = (
            [self.get_routine(rid) for rid in routine_ids]
            if routine_ids
            else (list(VISION_DAILY_SCHEDULE) if perception_mode != "oracle" else list(self.routines))
        )
        results = []
        for rt in targets:
            client = (
                create_llm_client(
                    provider="mock",
                    mock_responses=mock_map[rt["id"]],
                    supports_vision=(perception_mode == "vision"),
                )
                if (mock_map and rt["id"] in mock_map)
                else (create_llm_client(provider=provider, model=model) if perception_mode == "oracle" else None)
            )
            results.append(
                self.run_routine(
                    rt,
                    llm_client=client,
                    provider=provider,
                    model=model,
                    log_dir=log_dir,
                    verbose=verbose,
                    perception_mode=perception_mode,
                    vision_backend=vision_backend,
                    continuous_vision=continuous_vision,
                )
            )
        return results
