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
    cam = {"lookat": [-0.25, 0.10, 0.75], "distance": 6.4, "azimuth": 78.0, "elevation": -30.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(AGENT_OUT, filename))


def run_mock_suite():
    print("=== Phase 3 Offline Mock Suite ===")
    os.makedirs(AGENT_OUT, exist_ok=True)
    sim = G1HomeSim()

    # 1. 测试 execute_tool 覆盖全 8 个工具
    assert execute_tool(sim, "list_objects", {})["success"]
    assert execute_tool(sim, "get_object_info", {"object_name": "GlassCup"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "Drawer"})["success"]
    assert execute_tool(sim, "open_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "close_container", {"container_name": "Drawer"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "GlassCup"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "GlassCup"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "DiningTable"})["success"]
    assert execute_tool(sim, "put_down", {"receptacle_name": "DiningTable"})["success"]
    assert execute_tool(sim, "navigate_to", {"target_name": "Jar"})["success"]
    assert execute_tool(sim, "pickup", {"object_name": "Jar"})["success"]
    assert execute_tool(sim, "drop", {})["success"]
    print("  [Mock 1] All 8 tools executed via execute_tool OK")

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

    # 3. 测试脚本化容器自恢复链路 + evaluate_predicates + 日志写盘
    sim.reset()
    recovery_mock = MockLLMClient([
        {"text": "先尝试直接拿起 HoneyBottle", "tool_calls": [{"name": "pickup", "input": {"object_name": "HoneyBottle"}}]},
        {"text": "它在关闭的微波炉内，先走过去", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "Microwave"}}]},
        {"text": "打开微波炉门", "tool_calls": [{"name": "open_container", "input": {"container_name": "Microwave"}}]},
        {"text": "取出 HoneyBottle", "tool_calls": [{"name": "pickup", "input": {"object_name": "HoneyBottle"}}]},
        {"text": "走去餐桌", "tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
        {"text": "放到餐桌上", "tool_calls": [{"name": "put_down", "input": {"receptacle_name": "DiningTable"}}]},
        {"text": "已将蜂蜜瓶从微波炉取出放到餐桌上。"},
    ])
    mock_log_path = os.path.join(AGENT_OUT, "mock_recovery.json")
    preds = [
        {"type": "on_receptacle", "object": "HoneyBottle", "receptacle": "DiningTable"},
        {"type": "not_holding"},
        {"type": "robot_stable"},
    ]
    res = run_agent(
        sim,
        "把微波炉里的 HoneyBottle 拿出来放到 DiningTable 上。",
        max_steps=10,
        log_path=mock_log_path,
        llm_client=recovery_mock,
        predicates=preds,
        verbose=True,
    )
    assert res["ground_truth"]["all_passed"], f"Mock recovery predicates failed: {res['ground_truth']}"
    assert res["log"][0]["tool_result"]["error"] == "OBJECT_IN_CLOSED_CONTAINER"
    assert os.path.exists(mock_log_path)
    print(f"  [Mock 3] Scripted recovery + ground_truth PASS -> {mock_log_path}")
    print("MOCK SUITE ALL PASSED")


def run_live_suite(provider: str = "anthropic", model: str | None = None):
    print(f"=== Phase 3 Live LLM Suite (provider={provider}) ===")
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
    ]

    summary = []
    for sc in scenarios:
        print(f"\n--- Running {sc['id']} ---")
        sim.reset(obstacle_pos=sc["obstacle"])
        rec = None
        if sc["mp4"]:
            rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="overview")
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
            snap_path = _snap(sim, sc["png"]) if sc["png"] else None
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
        summary.append(item_sum)
        print(f"  [{sc['id']}] passed={passed} steps={run_log['steps']} gt={run_log['ground_truth']}")

    out_summary = os.path.join(AGENT_OUT, "live_results.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nLIVE SUITE SUMMARY SAVED -> {out_summary}")
    all_passed = all(x["passed"] for x in summary)
    assert all_passed, f"存在未通过的在线场景: {[x['id'] for x in summary if not x['passed']]}"
    print(f"ALL {len(summary)} LIVE LLM SCENARIOS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="运行离线 Mock 测试套件")
    ap.add_argument("--live", action="store_true", help="运行真实大模型端到端 5 场景测试")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not args.mock and not args.live:
        args.mock = True
    if args.mock:
        run_mock_suite()
    if args.live:
        run_live_suite(provider=args.provider, model=args.model)


if __name__ == "__main__":
    main()
