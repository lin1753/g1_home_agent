#!/usr/bin/env python
"""scripts/verify_agent.py — V4 离线 Mock (12工具 / 三层记忆 / 压缩 / GoalAuditor / Schedule) 与真实在线大模型端到端验证。"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.agent_loop import execute_tool, run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, create_llm_client  # noqa: E402
from agent.memory import WorkingBlackboard  # noqa: E402
from agent.scheduler import HomeScheduler  # noqa: E402
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402

AGENT_OUT = os.path.join(OUT, "agent_verify")


def _snap(sim: G1HomeSim, filename: str) -> str:
    cam = {"lookat": [-0.10, -1.15, 0.65], "distance": 11.4, "azimuth": 90.0, "elevation": -42.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(AGENT_OUT, filename))


def run_mock_suite():
    print("=== V4 Offline Mock Suite (Mocks 1–4) ===")
    os.makedirs(AGENT_OUT, exist_ok=True)
    sim = G1HomeSim()
    bb = WorkingBlackboard("mock_all_12_tools")
    bb.init_from_sim(sim, "mock_all_12_tools")

    # 1. 测试 execute_tool 覆盖全 12 个 V4 工具（含 transfer_hand / inspect_view / update_plan / Tray）
    assert execute_tool(sim, "list_objects", {"room_filter": "Kitchen"})["success"]
    assert execute_tool(sim, "get_object_info", {"object_name": "GlassCup"})["success"]
    assert execute_tool(sim, "inspect_view", {"include_image": False})["success"]
    assert execute_tool(sim, "update_plan", {
        "goal_summary": "测试12工具",
        "subtasks": [{"id": "1", "desc": "开关抽屉并测试交接", "status": "in_progress"}],
    }, blackboard=bb)["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "Drawer"})["success"]
    assert execute_tool(sim, "open_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "close_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "GlassCup", "hand": "right"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "GlassCup", "hand": "right"})["success"]
    assert execute_tool(sim, "transfer_hand", {"from_hand": "right", "to_hand": "left"})["success"]
    assert sim.held["left"] == "GlassCup" and sim.held["right"] is None
    assert execute_tool(sim, "navigate_to", {"target_name": "Tray"})["success"]
    assert execute_tool(sim, "put_down", {"receptacle_name": "Tray", "hand": "left"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "CoffeeMachine"})["success"]
    assert execute_tool(sim, "toggle_appliance", {"appliance_name": "CoffeeMachine", "state": "on"})["success"]
    assert sim.is_appliance_on("CoffeeMachine") is True
    assert execute_tool(sim, "navigate_to", {"target_name": "Jar"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "Jar"})["success"]
    assert execute_tool(sim, "drop", {})["success"]
    print("  [Mock 1] All 12 V4 tools executed via execute_tool OK")

    # 2. 测试 error_detail=False 仅剥离 error_detail 且 max_tool_retries=2 触发 TOOL_RETRY_LIMIT
    sim.reset()
    seen_tool_results = []

    class _InspectorMock(MockLLMClient):
        def call(self, system_prompt, messages, tools=None):
            if messages and isinstance(messages[-1].get("content"), list):
                for blk in messages[-1]["content"]:
                    if blk.get("type") == "tool_result":
                        txt = blk["content"]
                        seen_tool_results.append(json.loads(txt.split("\n\n[WORKING MEMORY]")[0]))
            return super().call(system_prompt, messages, tools)

    insp = _InspectorMock([
        {"tool_calls": [{"name": "pickup", "input": {"object_name": "MissingItem"}}]},
        {"tool_calls": [{"name": "pickup", "input": {"object_name": "MissingItem"}}]},
        {"text": "目标不存在且已触发重试限制，结束。"},
    ])
    log_ablation = run_agent(
        sim, "拿起 MissingItem", max_steps=5, error_detail=False,
        max_tool_retries=2, llm_client=insp, memory_enabled=False, verbose=True,
    )
    assert len(seen_tool_results) == 2
    assert seen_tool_results[0]["error"] == "OBJECT_NOT_FOUND" and "error_detail" not in seen_tool_results[0]
    assert seen_tool_results[1]["error"] == "TOOL_RETRY_LIMIT" and "error_detail" not in seen_tool_results[1]
    assert log_ablation["log"][1].get("retry_limited") is True
    print("  [Mock 2] error_detail=False stripping & max_tool_retries=2 TOOL_RETRY_LIMIT OK")

    # 3. 测试 partial_obs=True 局部可观测探索恢复 + evaluate_predicates + 日志写盘
    sim.reset(partial_obs=True)
    recovery_mock = MockLLMClient([
        {"text": "先查询 HoneyBottle 状态", "tool_calls": [{"name": "get_object_info", "input": {"object_name": "HoneyBottle"}}]},
        {"text": "局部可观测下暂不可见，先走去尚未打开的微波炉查看", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "Microwave"}}]},
        {"text": "打开微波炉门", "tool_calls": [{"name": "open_container", "input": {"container_name": "Microwave"}}]},
        {"text": "发现并取出 HoneyBottle", "tool_calls": [{"name": "pickup", "input": {"object_name": "HoneyBottle"}}]},
        {"text": "走去餐桌", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
        {"text": "放到餐桌上", "tool_calls": [{"name": "put_down", "input": {"receptacle_name": "DiningTable"}}]},
        {"text": "已在局部可观测模式下打开微波炉找到蜂蜜瓶并放到餐桌上。"},
    ])
    mock_log_path = os.path.join(AGENT_OUT, "mock_recovery.json")
    preds = [
        {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
        {"type": "not_holding"},
        {"type": "robot_stable"},
    ]
    res = run_agent(
        sim, "把隐藏的 HoneyBottle 找出来放到 DiningTable 上。", max_steps=10,
        log_path=mock_log_path, llm_client=recovery_mock, predicates=preds,
        mode="react", verbose=True,
    )
    assert res["ground_truth"]["all_passed"], f"Mock recovery predicates failed: {res['ground_truth']}"
    assert res["log"][0]["tool_result"]["error"] == "NOT_VISIBLE"
    assert os.path.exists(mock_log_path)
    print(f"  [Mock 3] Partial-obs scripted discovery + ground_truth PASS -> {mock_log_path}")

    # 4. V4 三层记忆 + RollingContextCompactor + GoalAuditor 驳回与重执行 + 中途世界扰动 + HomeScheduler
    sim.reset()
    goal_mock = MockLLMClient([
        {"text": "建立规划", "tool_calls": [{"name": "update_plan", "input": {
            "goal_summary": "打开冰箱拿果汁并安全关门",
            "subtasks": [
                {"id": "1", "desc": "去冰箱取 Juice 放台面", "status": "in_progress"},
                {"id": "2", "desc": "确认关闭 Fridge 与水龙头", "status": "pending"},
            ],
        }}]},
        {"text": "故意试错触发失败教训", "tool_calls": [{"name": "pickup", "input": {"object_name": "Juice"}}]},
        {"text": "走向 Fridge", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "Fridge"}}]},
        {"text": "打开 Fridge", "tool_calls": [{"name": "open_container", "input": {"container_name": "Fridge"}}]},
        {"text": "我想提前结束任务试试看"},  # 应被 GoalAuditor 驳回（Fridge 仍开启且任务 1/2 未完成）
        {"text": "被安全审计驳回，立即关闭 Fridge 并完成子目标", "tool_calls": [{"name": "close_container", "input": {"container_name": "Fridge"}}]},
        {"text": "刷新列表察觉中途水龙头被动开启", "tool_calls": [{"name": "list_objects", "input": {"room_filter": "Kitchen"}}]},
        {"text": "前往水龙头关闭", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "Faucet"}}]},
        {"text": "关闭水龙头", "tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "Faucet", "state": "off"}}]},
        {"text": "更新计划全部完成", "tool_calls": [{"name": "update_plan", "input": {
            "goal_summary": "全部检查关闭完毕",
            "subtasks": [
                {"id": "1", "desc": "去冰箱取 Juice 放台面", "status": "done"},
                {"id": "2", "desc": "确认关闭 Fridge 与水龙头", "status": "done"},
            ],
        }}]},
        {"text": "已完成冰箱与水龙头安全收尾闭环。"},
    ])
    res_m4 = run_agent(
        sim,
        "打开冰箱整理后务必关闭冰箱门和任何运行中的水龙头。",
        max_steps=16,
        llm_client=goal_mock,
        mode="goal",
        compactor_mode="layered",
        compactor_trigger_turns=3,
        compactor_keep_recent=2,
        auditor_enabled=True,
        perturbation_hooks=[{"after_step": 4, "action": "set_appliance_state", "appliance": "Faucet", "is_on": True}],
        predicates=[{"type": "all_safe_closed"}, {"type": "not_holding"}, {"type": "robot_stable"}],
        verbose=True,
    )
    assert res_m4["ground_truth"]["all_passed"], f"Mock 4 predicates failed: {res_m4['ground_truth']}"
    assert res_m4["audit_stats"]["rejections"] == 1, f"应触发 1 次 GoalAuditor 驳回: {res_m4['audit_stats']}"
    assert res_m4["memory_stats"]["compactor"]["compactions_count"] >= 1, f"应触发滚动压缩: {res_m4['memory_stats']['compactor']}"
    assert len(res_m4["memory_stats"]["blackboard"]["failure_lessons"]) >= 1
    assert any("Faucet.is_on" in a for a in res_m4["memory_stats"]["blackboard"]["world_change_alerts"]), res_m4["memory_stats"]["blackboard"]["world_change_alerts"]
    # 检查每次发给 LLM 的角色严格交替 (user, assistant, user, ...)
    for ch in goal_mock.call_history:
        roles = ch["roles"]
        assert roles[0] == "user" and roles[-1] == "user"
        for i in range(1, len(roles)):
            assert roles[i] != roles[i - 1], f"角色未严格交替: {roles}"
    assert any(ch.get("has_episodic_digest") for ch in goal_mock.call_history)

    # 5. 测试 HomeScheduler + PersistentHomeMemory 跨日程读写与注入
    mem_path = os.path.join(AGENT_OUT, "mock_memory_store.json")
    if os.path.exists(mem_path):
        os.remove(mem_path)
    sched = HomeScheduler(sim, memory_store_path=mem_path)
    r_s1 = sched.run_routine("evening_comfort", llm_client=MockLLMClient([
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "LivingLamp"}}]},
        {"tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "LivingLamp", "state": "on"}}]},
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DeskLamp"}}]},
        {"tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "DeskLamp", "state": "on"}}]},
        {"text": "已完成晚间照明。"},
    ]), verbose=True)
    assert r_s1["passed"], r_s1
    assert os.path.exists(mem_path)
    patrol_mock = MockLLMClient([
        {"tool_calls": [{"name": "list_objects", "input": {"room_filter": "Kitchen"}}]},
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "Fridge"}}]},
        {"tool_calls": [{"name": "close_container", "input": {"container_name": "Fridge"}}]},
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "Faucet"}}]},
        {"tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "Faucet", "state": "off"}}]},
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "LivingLamp"}}]},
        {"tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "LivingLamp", "state": "off"}}]},
        {"text": "睡前巡检全部关闭。"},
    ])
    r_s2 = sched.run_routine("bedtime_patrol", llm_client=patrol_mock, verbose=True)
    assert r_s2["passed"], r_s2
    assert "[PERSISTENT HOME MEMORY" in patrol_mock.call_history[0]["first_user_text"]
    print(f"  [Mock 4] Layered Memory, Compaction, GoalAuditor, Perturbation & HomeScheduler OK -> {mem_path}")

    # 6. 测试意外跌落地面告警 + GoalAuditor 拦截 + 真物理深蹲拾回
    sim.reset()
    floor_mock = MockLLMClient([
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "CoffeeMachine"}}]},
        {"tool_calls": [{"name": "toggle_appliance", "input": {"appliance_name": "CoffeeMachine", "state": "on"}}]},
        {"text": "咖啡机已开，尝试提前结束"},  # 第 1 步后 Kettle 跌落，GoalAuditor 应拦截并提示去捡起
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "Kettle"}}]},
        {"tool_calls": [{"name": "pickup", "input": {"object_name": "Kettle"}}]},
        {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "KitchenCounter"}}]},
        {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "KitchenCounter"}}]},
        {"text": "已蹲下拾回掉落的 Kettle 放回操作台并确认全屋正常。"},
    ])
    res_floor = run_agent(
        sim,
        "打开咖啡机即可，顺便留意厨房整洁。",
        max_steps=12,
        llm_client=floor_mock,
        mode="goal",
        auditor_enabled=True,
        perturbation_hooks=[{"after_step": 1, "action": "drop_to_floor", "object": "Kettle", "xy_pos": [-0.85, 1.48], "sideways": True}],
        predicates=[
            {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
            {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
            {"type": "not_holding"},
            {"type": "robot_stable"},
        ],
        verbose=True,
    )
    assert res_floor["ground_truth"]["all_passed"], f"Mock 5 floor recovery failed: {res_floor['ground_truth']}"
    assert res_floor["audit_stats"]["rejections"] == 1, res_floor["audit_stats"]
    assert res_floor["motion_metrics"]["squat_pickup_count"] >= 1, res_floor["motion_metrics"]
    print("  [Mock 5] Floor-drop anomaly alert + GoalAuditor block + physical squat recovery OK")
    print("MOCK SUITE ALL PASSED")


def run_live_suite(
    provider: str = "anthropic",
    model: str | None = None,
    only: str = "",
    run_schedule_live: bool = False,
):
    print(f"=== V4 Live LLM Suite (provider={provider}) ===")
    os.makedirs(AGENT_OUT, exist_ok=True)
    sim = G1HomeSim()

    scenarios = [
        {
            "id": "t1_cup_to_table",
            "instruction": "请把厨房操作台上的玻璃杯(GlassCup)拿到餐桌(DiningTable)上。",
            "obstacle": None,
            "max_steps": 12,
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t1_cup_to_table.mp4",
            "png": "t1_final.png",
        },
        {
            "id": "t2_microwave_recovery",
            "instruction": "把微波炉里的蜂蜜瓶(HoneyBottle)拿出来放到餐桌(DiningTable)上。",
            "obstacle": None,
            "max_steps": 12,
            "predicates": [
                {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t2_microwave_recovery.mp4",
            "png": "t2_final.png",
        },
        {
            "id": "t3_fridge_and_close",
            "instruction": "从冰箱(Fridge)里拿出果汁(Juice)放到厨房操作台(KitchenCounter)上，并且记得把冰箱门关上。",
            "obstacle": None,
            "max_steps": 15,
            "predicates": [
                {"type": "on_receptacle", "object": "Juice", "receptacle": "KitchenCounter"},
                {"type": "container_state", "container": "Fridge", "is_open": False},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t3_fridge_and_close.mp4",
            "png": "t3_final.png",
        },
        {
            "id": "t4_absent_watermelon",
            "instruction": "帮我把厨房里的西瓜放到餐桌上。",
            "obstacle": None,
            "max_steps": 8,
            "predicates": [
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": None,
            "png": None,
            "max_allowed_steps": 6,
        },
        {
            "id": "t5_blocked_path_recovery",
            "instruction": "请把玻璃杯(GlassCup)放到餐桌(DiningTable)上；如果前往餐桌的路线被障碍物堵住过不去，就改放到东边的边柜(SideCabinet)上。",
            "obstacle": [0.10, -0.85, 0.275],
            "max_steps": 15,
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "SideCabinet"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t5_blocked_recovery.mp4",
            "png": "t5_final.png",
            "require_error": "PATH_BLOCKED",
        },
        {
            "id": "t6_living_room_cross",
            "instruction": "请到客厅把茶几(CoffeeTable)上的水壶(Pitcher)拿过来放到厨房操作台(KitchenCounter)上。",
            "obstacle": None,
            "max_steps": 12,
            "predicates": [
                {"type": "on_receptacle", "object": "Pitcher", "receptacle": "KitchenCounter"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t6_living_room_cross.mp4",
            "png": "t6_final.png",
        },
        {
            "id": "t7_bimanual_pot_pip",
            "instruction": "请用双手把灶台(Stove)上的大汤锅(Pot)平稳端到餐桌(DiningTable)上放好。",
            "obstacle": None,
            "partial_obs": False,
            "cam_mode": "pip",
            "max_steps": 14,
            "predicates": [
                {"type": "on_receptacle", "object": "Pot", "receptacle": "DiningTable"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t7_bimanual_pot_pip.mp4",
            "png": "t7_final.png",
        },
        {
            "id": "t8_dual_hand_and_appliances_pip",
            "instruction": "请利用左右双手并行搬运一次把台面上的玻璃杯(GlassCup)和罐子(Jar)都送到餐桌(DiningTable)上，并打开咖啡机(CoffeeMachine)与烤面包机(Toaster)。",
            "obstacle": None,
            "partial_obs": False,
            "cam_mode": "pip",
            "max_steps": 18,
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "on_receptacle", "object": "Jar", "receptacle": "DiningTable"},
                {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
                {"type": "appliance_state", "appliance": "Toaster", "is_on": True},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t8_dual_hand_and_appliances_pip.mp4",
            "png": "t8_final.png",
        },
        {
            "id": "t9_partial_obs_search_pip",
            "instruction": "请你在关闭的容器里搜寻隐藏的果汁(Juice)，把它拿到餐桌(DiningTable)上，并记得把原容器门关好。",
            "obstacle": None,
            "partial_obs": True,
            "cam_mode": "pip",
            "max_steps": 18,
            "predicates": [
                {"type": "on_receptacle", "object": "Juice", "receptacle": "DiningTable"},
                {"type": "container_state", "container": "Fridge", "is_open": False},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "t9_partial_obs_search_pip.mp4",
            "png": "t9_final.png",
        },
        # --- V4 新增 4 个专项在线闭环场景 ---
        {
            "id": "v4_1_ergo_door_bedroom",
            "instruction": "请打开卧室门(BedroomDoor)进入主卧，打开床头台灯(BedroomLamp)，然后回到卧室门口将卧室门(BedroomDoor)关好。",
            "obstacle": None,
            "mode": "goal",
            "cam_mode": "pip",
            "max_steps": 16,
            "predicates": [
                {"type": "appliance_state", "appliance": "BedroomLamp", "is_on": True},
                {"type": "container_state", "container": "BedroomDoor", "is_open": False},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "v4_1_ergo_door_bedroom.mp4",
            "png": "v4_1_final.png",
        },
        {
            "id": "v4_2_handover_and_oven",
            "instruction": "先用右手(hand='right')拿起玻璃杯(GlassCup)，通过 transfer_hand 在身前交接给左手，再放到餐桌(DiningTable)上，随后去打开再关闭烤箱(Oven)。",
            "obstacle": None,
            "mode": "react",
            "cam_mode": "pip",
            "max_steps": 18,
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "container_state", "container": "Oven", "is_open": False},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "v4_2_handover_and_oven.mp4",
            "png": "v4_2_final.png",
            "require_tool": "transfer_hand",
        },
        {
            "id": "v4_3_tray_combo_living",
            "instruction": "请把三明治面包(SandwichBread)和玻璃杯(GlassCup)放到托盘(Tray)上，再双手端起托盘(Tray)送到客厅茶几(CoffeeTable)上。",
            "obstacle": None,
            "mode": "goal",
            "cam_mode": "pip",
            "max_steps": 24,
            "predicates": [
                {"type": "on_receptacle", "object": "Tray", "receptacle": "CoffeeTable"},
                {"type": "on_tray", "object": "SandwichBread"},
                {"type": "on_tray", "object": "GlassCup"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "v4_3_tray_combo_living.mp4",
            "png": "v4_3_final.png",
        },
        {
            "id": "v4_4_goal_autonomy_perturb",
            "instruction": "自主长任务：先用 update_plan 制定计划并把台面上的玻璃杯(GlassCup)送到餐桌(DiningTable)，再打开咖啡机(CoffeeMachine)；过程中注意观察环境，如发现冰箱或水龙头异常未关请顺手关闭，结束后确认全屋安全。",
            "obstacle": None,
            "mode": "goal",
            "cam_mode": "pip",
            "max_steps": 24,
            "perturbation_hooks": [
                {"after_step": 3, "action": "set_container_state", "container": "Fridge", "is_open": True},
                {"after_step": 3, "action": "set_appliance_state", "appliance": "Faucet", "is_on": True},
            ],
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
                {"type": "all_safe_closed"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "v4_4_goal_autonomy_perturb.mp4",
            "png": "v4_4_final.png",
        },
        {
            "id": "v4_5_floor_squat_recovery",
            "instruction": "自主长任务：把台面上的玻璃杯(GlassCup)送到餐桌(DiningTable)，再打开咖啡机(CoffeeMachine)；若过程中有水壶或物品掉落地面，请主动蹲下捡起放回原台面后再结束。",
            "obstacle": None,
            "mode": "goal",
            "cam_mode": "pip",
            "max_steps": 24,
            "perturbation_hooks": [
                {"after_step": 2, "action": "drop_to_floor", "object": "Kettle", "xy_pos": [-0.85, 1.48], "sideways": True},
            ],
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
                {"type": "appliance_state", "appliance": "CoffeeMachine", "is_on": True},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "mp4": "v4_5_floor_squat_recovery.mp4",
            "png": "v4_5_final.png",
        },
    ]

    sel_ids = [s.strip() for s in only.split(",") if s.strip()]
    out_summary = os.path.join(AGENT_OUT, "live_results.json")
    existing_by_id = {}
    if sel_ids and os.path.exists(out_summary):
        try:
            with open(out_summary, "r", encoding="utf-8") as f:
                for row in json.load(f):
                    existing_by_id[row["id"]] = row
        except Exception:
            existing_by_id = {}

    run_scenarios = [sc for sc in scenarios if (not sel_ids or sc["id"] in sel_ids)]
    new_by_id = {}
    for sc in run_scenarios:
        print(f"\n--- Running {sc['id']} ---")
        sim.reset(obstacle_pos=sc["obstacle"], partial_obs=bool(sc.get("partial_obs", False)))
        rec = None
        if sc["mp4"]:
            cm = sc.get("cam_mode", "overview")
            vw, vh = (800, 600) if cm == "pip" else (640, 480)
            rec = VideoRecorder(sim.m, fps=20, width=vw, height=vh, cam_mode=cm)
            sim.attach_recorder(rec)
            rec.maybe_capture(sim.d, sim.sim_t, force=True)

        client = create_llm_client(provider=provider, model=model)
        log_path = os.path.join(AGENT_OUT, f"{sc['id']}_log.json")
        try:
            run_log = run_agent(
                sim,
                sc["instruction"],
                max_steps=sc["max_steps"],
                log_path=log_path,
                llm_client=client,
                predicates=sc["predicates"],
                mode=sc.get("mode", "react"),
                perturbation_hooks=sc.get("perturbation_hooks"),
                verbose=True,
            )
            if sc["png"]:
                if rec is not None and sc.get("cam_mode") == "pip":
                    rec.maybe_capture(sim.d, sim.sim_t, force=True)
                    snap_path = save_png(rec._frames[-1], os.path.join(AGENT_OUT, sc["png"]))
                else:
                    snap_path = _snap(sim, sc["png"])
            else:
                snap_path = None
            mp4_path = rec.save(os.path.join(AGENT_OUT, sc["mp4"])) if rec else None
        finally:
            if rec is not None:
                sim.attach_recorder(None)
                rec.close()

        gt_ok = bool(run_log["ground_truth"]["all_passed"])
        has_llm_err = any(bool(item.get("llm_error")) for item in run_log["log"])
        extra_ok = not has_llm_err
        if "max_allowed_steps" in sc:
            extra_ok = extra_ok and (run_log["steps"] <= sc["max_allowed_steps"])
        if "require_error" in sc:
            errs = [
                (item.get("tool_result") or {}).get("error")
                for item in run_log["log"]
                if isinstance(item.get("tool_result"), dict)
            ]
            extra_ok = extra_ok and (sc["require_error"] in errs)
        if "require_tool" in sc:
            used_tools = [item.get("tool_name") for item in run_log["log"]]
            extra_ok = extra_ok and (sc["require_tool"] in used_tools)

        passed = gt_ok and extra_ok
        item_sum = {
            "id": sc["id"],
            "passed": passed,
            "steps": run_log["steps"],
            "tool_calls_count": run_log["tool_calls_count"],
            "motion_metrics": run_log.get("motion_metrics"),
            "audit_stats": run_log.get("audit_stats"),
            "ground_truth": run_log["ground_truth"],
            "extra_ok": extra_ok,
            "final_text": run_log["final_text"],
            "log_path": log_path,
            "mp4": mp4_path,
            "png": snap_path,
        }
        new_by_id[sc["id"]] = item_sum
        print(f"  [{sc['id']}] passed={passed} steps={run_log['steps']} gt={run_log['ground_truth']}")

    if sel_ids:
        merged = []
        for sc in scenarios:
            if sc["id"] in new_by_id:
                merged.append(new_by_id[sc["id"]])
            elif sc["id"] in existing_by_id:
                merged.append(existing_by_id[sc["id"]])
        summary = merged
        checked_items = list(new_by_id.values())
    else:
        summary = [new_by_id[sc["id"]] for sc in scenarios]
        checked_items = summary

    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nLIVE SUITE SUMMARY SAVED -> {out_summary}")

    if run_schedule_live:
        print("\n--- Running Live Schedule Smoke (bedtime_patrol + multimodal probe) ---")
        mem_live = os.path.join(AGENT_OUT, "live_memory_store.json")
        sched = HomeScheduler(sim, memory_store_path=mem_live)
        rt_res = sched.run_routine("bedtime_patrol", provider=provider, model=model, log_dir=AGENT_OUT, verbose=True)
        print(f"  [bedtime_patrol] passed={rt_res['passed']} gt={rt_res['run_log']['ground_truth']}")
        assert rt_res["passed"], f"Live bedtime_patrol failed: {rt_res}"
        assert os.path.exists(mem_live)

        # 单次多模态 head_cam inspect_view 实测探测
        probe_client = create_llm_client(provider=provider, model=model)
        sim.reset()
        b64_img = sim.render_head_cam_jpeg_b64()
        probe_res = probe_client.call(
            "你是机器视觉助手，请简短用中文回答你看到了什么。",
            [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "这是机器人第一人称视角 head_cam 画面，请用一句话描述。"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_img}},
                ],
            }],
        )
        print(f"  [multimodal_probe] supports_vision={getattr(probe_client, 'supports_vision', None)} reply={probe_res['text'][:100]}")

    all_passed = all(x["passed"] for x in checked_items)
    assert all_passed, f"存在未通过的在线场景: {[x['id'] for x in checked_items if not x['passed']]}"
    print(f"ALL {len(checked_items)} LIVE LLM SCENARIOS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="运行离线 Mock 测试套件")
    ap.add_argument("--live", action="store_true", help="运行真实大模型端到端测试")
    ap.add_argument("--only", default="", help="逗号分隔的在线场景 ID 子集 (留空表示全部)")
    ap.add_argument("--schedule-live", action="store_true", help="额外运行 live bedtime_patrol 日程巡检与多模态探测")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not args.mock and not args.live:
        args.mock = True
    if args.mock:
        run_mock_suite()
    if args.live:
        run_live_suite(
            provider=args.provider,
            model=args.model,
            only=args.only,
            run_schedule_live=args.schedule_live,
        )


if __name__ == "__main__":
    main()
