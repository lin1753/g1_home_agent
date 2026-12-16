#!/usr/bin/env python
"""scripts/verify_agent.py — Phase 3 离线 Mock 回归测试与真实在线大模型端到端验证。"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.agent_loop import execute_tool, run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, create_llm_client  # noqa: E402
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402

AGENT_OUT = os.path.join(OUT, "agent_verify")


def _snap(sim: G1HomeSim, filename: str) -> str:
    cam = {"lookat": [-0.55, 0.10, 0.75], "distance": 7.0, "azimuth": 78.0, "elevation": -30.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(AGENT_OUT, filename))


def run_mock_suite():
    print("=== Phase 3 Offline Mock Suite ===")
    os.makedirs(AGENT_OUT, exist_ok=True)
    sim = G1HomeSim()

    # 1. 测试 execute_tool 覆盖全 9 个工具（含电器开关 + 双手并行抓放）
    assert execute_tool(sim, "list_objects", {})["success"]
    assert execute_tool(sim, "get_object_info", {"object_name": "GlassCup"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "Drawer"})["success"]
    assert execute_tool(sim, "open_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "close_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "GlassCup"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "GlassCup", "hand": "right"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "Jar", "hand": "left"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "Jar", "hand": "left"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "DiningTable", "hand": "both"})["success"]
    assert execute_tool(sim, "put_down", {"receptacle_name": "DiningTable", "object_name": "GlassCup"})["success"]
    assert execute_tool(sim, "put_down", {"receptacle_name": "DiningTable", "object_name": "Jar"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "CoffeeMachine"})["success"]
    assert execute_tool(sim, "toggle_appliance", {"appliance_name": "CoffeeMachine", "state": "on"})["success"]
    assert sim.is_appliance_on("CoffeeMachine") is True
    assert execute_tool(sim, "navigate_to", {"target_name": "Kettle"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "Kettle"})["success"]
    assert execute_tool(sim, "drop", {})["success"]
    print("  [Mock 1] All 9 tools & dual-hand parallel executed via execute_tool OK")

    # 2. 测试 error_detail=False 仅剥离 error_detail 且 max_tool_retries=2 触发 TOOL_RETRY_LIMIT
    sim.reset()
    seen_tool_results = []

    class _InspectorMock(MockLLMClient):
        def call(self, system_prompt, messages, tools=None):
            if messages and isinstance(messages[-1].get("content"), list):
                for blk in messages[-1]["content"]:
                    if blk.get("type") == "tool_result":
                        seen_tool_results.append(json.loads(blk["content"]))
            return super().call(system_prompt, messages, tools)

    insp = _InspectorMock([
        {"tool_calls": [{"name": "pickup", "input": {"object_name": "MissingItem"}}]},
        {"tool_calls": [{"name": "pickup", "input": {"object_name": "MissingItem"}}]},
        {"text": "目标不存在且已触发重试限制，结束。"},
    ])
    log_ablation = run_agent(
        sim,
        "拿起 MissingItem",
        max_steps=5,
        error_detail=False,
        max_tool_retries=2,
        llm_client=insp,
        verbose=True,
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
        sim,
        "把隐藏的 HoneyBottle 找出来放到 DiningTable 上。",
        max_steps=10,
        log_path=mock_log_path,
        llm_client=recovery_mock,
        predicates=preds,
        verbose=True,
    )
    assert res["ground_truth"]["all_passed"], f"Mock recovery predicates failed: {res['ground_truth']}"
    assert res["log"][0]["tool_result"]["error"] == "NOT_VISIBLE"
    assert os.path.exists(mock_log_path)
    print(f"  [Mock 3] Partial-obs scripted discovery + ground_truth PASS -> {mock_log_path}")
    print("MOCK SUITE ALL PASSED")


def run_live_suite(provider: str = "anthropic", model: str | None = None, only: str = ""):
    print(f"=== V3 Live LLM Suite (provider={provider}) ===")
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

        passed = gt_ok and extra_ok
        item_sum = {
            "id": sc["id"],
            "passed": passed,
            "steps": run_log["steps"],
            "tool_calls_count": run_log["tool_calls_count"],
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
    all_passed = all(x["passed"] for x in checked_items)
    assert all_passed, f"存在未通过的在线场景: {[x['id'] for x in checked_items if not x['passed']]}"
    print(f"ALL {len(checked_items)} LIVE LLM SCENARIOS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="运行离线 Mock 测试套件")
    ap.add_argument("--live", action="store_true", help="运行真实大模型端到端 9 场景测试")
    ap.add_argument("--only", default="", help="逗号分隔的在线场景 ID 子集 (留空表示全部 9 项)")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not args.mock and not args.live:
        args.mock = True
    if args.mock:
        run_mock_suite()
    if args.live:
        run_live_suite(provider=args.provider, model=args.model, only=args.only)


if __name__ == "__main__":
    main()
