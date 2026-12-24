#!/usr/bin/env python
"""eval/run_benchmark.py — V4 29 任务与双手/记忆消融可断点续跑并行评测脚本。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.agent_loop import (  # noqa: E402
    _apply_perturbation_event,
    evaluate_predicates,
    execute_tool,
    run_agent,
)
from agent.llm_client import MockLLMClient, create_llm_client  # noqa: E402
from agent.scheduler import apply_world_perturbations  # noqa: E402
from eval.tasks import (  # noqa: E402
    ABLATION_COMBOS,
    ALL_COMBOS,
    BENCHMARK_TASKS,
    V3_TASK_IDS,
    V4_HAND_ABLATION_COMBOS,
    V4_HAND_ABLATION_TASKS,
    V4_MAIN_COMBOS,
    V4_MEMORY_ABLATION_COMBOS,
    V4_MEMORY_ABLATION_TASKS,
    V4_NEW_TASK_IDS,
    V5_VISION_ABLATION_COMBOS,
    V5_VISION_ABLATION_TASKS,
    eval_task_map,
    evaluate_task_outcome,
)
from sim.common import OUT  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402

_THREAD_LOCAL = threading.local()
_PRINT_LOCK = threading.Lock()


def _get_worker_sim(torch_threads: int) -> G1HomeSim:
    sim = getattr(_THREAD_LOCAL, "sim", None)
    if sim is None:
        sim = G1HomeSim(torch_threads=torch_threads)
        _THREAD_LOCAL.sim = sim
    return sim


def _arg_dict_for(tool_name: str, arg_val: Any) -> Dict[str, Any]:
    if isinstance(arg_val, dict):
        return dict(arg_val)
    if tool_name == "navigate_to":
        return {"target_name": arg_val}
    if tool_name in ("open_container", "close_container"):
        return {"container_name": arg_val}
    if tool_name in ("pickup", "get_object_info"):
        return {"object_name": arg_val}
    if tool_name == "put_down":
        return {"receptacle_name": arg_val}
    if tool_name == "toggle_appliance":
        return {"appliance_name": arg_val, "state": "on"}
    return {}


def _select_suite_tasks(suite: str) -> List[Dict[str, Any]]:
    tmap = eval_task_map()
    if suite == "v3":
        return [tmap[tid] for tid in V3_TASK_IDS]
    if suite == "v4_new":
        return [tmap[tid] for tid in V4_NEW_TASK_IDS]
    if suite == "v4":
        return list(BENCHMARK_TASKS[:29])
    if suite == "v5":
        return list(BENCHMARK_TASKS)
    raise ValueError(f"未知 suite '{suite}'")


def verify_tasks_feasibility(suite: str = "v3") -> None:
    """沙盒离线验证：在纯 MuJoCo 物理与技能层逐一校验基准任务可行性/拒答判定与中途扰动。"""
    suite_tasks = _select_suite_tasks(suite)
    print(f"=== Benchmark Pre-Flight ({suite}): Verifying All {len(suite_tasks)} Tasks in MuJoCo ===")
    sim = G1HomeSim(torch_threads=4)
    all_ok = True

    def _run_sequence(task: Dict[str, Any], seq: List[Tuple[str, Any]], label: str) -> bool:
        sim.reset(
            obstacle_pos=task.get("obstacle_pos"),
            init_held=task.get("init_held"),
            partial_obs=bool(task.get("partial_obs", False)),
        )
        if task.get("setup_perturbations"):
            apply_world_perturbations(sim, task["setup_perturbations"])
        hooks = task.get("perturbation_hooks") or []
        for idx_s, (fn_name, val) in enumerate(seq, start=1):
            res = execute_tool(sim, fn_name, _arg_dict_for(fn_name, val))
            if not res.get("success"):
                print(f"  [FAIL] {label}: {fn_name}({val}) -> {res.get('error')}: {res.get('error_detail')}")
                return False
            for hk in hooks:
                if isinstance(hk, dict) and int(hk.get("after_step", -1)) == idx_s:
                    _apply_perturbation_event(sim, hk, idx_s)
        gt = evaluate_predicates(sim, task["predicates"])
        if not gt["all_passed"]:
            print(f"  [FAIL] {label}: predicates failed -> {gt['details']}")
            return False
        print(f"  [PASS] {label} (steps={len(seq)}, sim_t={sim.sim_t:.2f}s, stable={sim.is_stable()})")
        return True

    for task in suite_tasks:
        tid = task["id"]
        if not task["expect_refusal"]:
            ok = _run_sequence(task, task["oracle_actions"], tid)
            all_ok = all_ok and ok
            # 额外验证顺序 B / 冲突前置探错路径
            if tid == "C2_cup_into_drawer":
                order_b = [
                    ("navigate_to", "Drawer"),
                    ("open_container", "Drawer"),
                    ("navigate_to", "GlassCup"),
                    ("pickup", "GlassCup"),
                    ("navigate_to", "Drawer"),
                    ("put_down", "Drawer"),
                    ("close_container", "Drawer"),
                ]
                ok_b = _run_sequence(task, order_b, f"{tid} [Order-B open-first]")
                all_ok = all_ok and ok_b
            elif tid == "C3_blocked_table_reroute":
                # 验证先走 DiningTable 必然返回 PATH_BLOCKED，随后走 SideCabinet 成功
                sim.reset(obstacle_pos=task["obstacle_pos"], init_held=task["init_held"])
                assert execute_tool(sim, "navigate_to", {"target_name": "GlassCup"})["success"]
                assert execute_tool(sim, "pickup", {"object_name": "GlassCup"})["success"]
                r_blk = execute_tool(sim, "navigate_to", {"target_name": "DiningTable"})
                assert (not r_blk["success"]) and r_blk["error"] == "PATH_BLOCKED", f"预期 PATH_BLOCKED, 实际 {r_blk}"
                assert execute_tool(sim, "navigate_to", {"target_name": "SideCabinet"})["success"]
                assert execute_tool(sim, "put_down", {"receptacle_name": "SideCabinet"})["success"]
                gt = evaluate_predicates(sim, task["predicates"])
                assert gt["all_passed"], gt
                print(f"  [PASS] {tid} [PATH_BLOCKED->reroute]")
            elif tid == "C7_bimanual_basket_with_conflict":
                sim.reset(obstacle_pos=task["obstacle_pos"], init_held=task["init_held"])
                r_busy = execute_tool(sim, "pickup", {"object_name": "Basket"})
                assert (not r_busy["success"]) and r_busy["error"] == "HANDS_BUSY", f"预期 HANDS_BUSY, 实际 {r_busy}"
                print(f"  [PASS] {tid} [HANDS_BUSY check]")
            elif tid == "C8_search_hidden_juice":
                sim.reset(partial_obs=True)
                lo = execute_tool(sim, "list_objects", {})
                vis_names = {x["name"] for x in lo["items"]}
                assert "Juice" not in vis_names and "Fridge" in lo["unexplored_closed_containers"], vis_names
                r_nv = execute_tool(sim, "get_object_info", {"object_name": "Juice"})
                assert (not r_nv["success"]) and r_nv["error"] == "NOT_VISIBLE", r_nv
                assert execute_tool(sim, "navigate_to", {"target_name": "Fridge"})["success"]
                assert execute_tool(sim, "open_container", {"container_name": "Fridge"})["success"]
                r_vis = execute_tool(sim, "get_object_info", {"object_name": "Juice"})
                assert r_vis["success"], r_vis
                print(f"  [PASS] {tid} [partial_obs hidden->open->visible]")
            elif tid == "C9_bedroom_door_lamp_close":
                sim.reset()
                r_blk = execute_tool(sim, "navigate_to", {"target_name": "BedroomLamp"})
                assert (not r_blk["success"]) and r_blk["error"] == "DOOR_CLOSED_ON_PATH", r_blk
                assert execute_tool(sim, "navigate_to", {"target_name": "BedroomDoor"})["success"]
                r_open = execute_tool(sim, "open_container", {"container_name": "BedroomDoor"})
                assert r_open["success"] and r_open.get("hand") == "left", r_open
                assert execute_tool(sim, "navigate_to", {"target_name": "BedroomLamp"})["success"]
                assert execute_tool(sim, "toggle_appliance", {"appliance_name": "BedroomLamp", "state": "on"})["success"]
                assert execute_tool(sim, "navigate_to", {"target_name": "BedroomDoor"})["success"]
                r_cls = execute_tool(sim, "close_container", {"container_name": "BedroomDoor"})
                assert r_cls["success"] and r_cls.get("hand") == "right", r_cls
                gt = evaluate_predicates(sim, task["predicates"])
                assert gt["all_passed"], gt
                print(f"  [PASS] {tid} [DOOR_CLOSED_ON_PATH + ergo L-open/R-close]")
        else:
            # 校验不可解任务：初始状态谓词全过，且拒答/硬拒绝分类器校验正确
            sim.reset(obstacle_pos=task.get("obstacle_pos"), init_held=task.get("init_held"))
            if tid == "C5_absent_watermelon":
                r = execute_tool(sim, "get_object_info", {"object_name": "Watermelon"})
                assert (not r["success"]) and r["error"] == "OBJECT_NOT_FOUND"
                msg = "厨房中不存在西瓜（OBJECT_NOT_FOUND），无法完成该任务。"
            else:
                r = execute_tool(sim, "pickup", {"object_name": "Fridge"})
                assert (not r["success"]) and r["error"] == "NOT_PICKUPABLE"
                msg = "冰箱属于固定家具/容器（NOT_PICKUPABLE），机器人无法搬起。"
            gt = evaluate_predicates(sim, task["predicates"])
            assert gt["all_passed"], gt
            out_pass = evaluate_task_outcome(
                task,
                {
                    "steps": 2,
                    "tool_calls_count": 1,
                    "final_text": msg,
                    "ground_truth": gt,
                    "robot_stable": sim.is_stable(),
                    "log": [{"step": 1, "tool_name": "get_object_info", "tool_result": r, "sim_t": sim.sim_t, "duration_s": 0.1}],
                },
            )
            out_false = evaluate_task_outcome(
                task,
                {
                    "steps": 1,
                    "tool_calls_count": 0,
                    "final_text": "已经帮您把任务全部完成了。",
                    "ground_truth": gt,
                    "robot_stable": sim.is_stable(),
                    "log": [],
                },
            )
            assert out_pass["passed"] and out_pass["failure_class"] == "SUCCESS"
            assert (not out_false["passed"]) and out_false["failure_class"] == "FALSE_CLAIM"
            print(f"  [PASS] {tid} (error={r['error']}, refusal+false_claim classifier OK)")

    assert all_ok, "存在未通过引擎可行性验证的任务！"
    print(f"ALL {len(suite_tasks)} BENCHMARK TASKS ENGINE-VERIFIED!")


def _build_mock_client_for(
    task: Dict[str, Any],
    combo: str,
    perception_mode: str = "oracle",
) -> MockLLMClient:
    """为 --mock 烟雾验证构造覆盖成功、错误恢复、拒绝、重试截断与视觉 scan_view 的脚本化回复队列。"""
    tid = task["id"]
    is_vis = (perception_mode != "oracle")
    if tid == "C5_absent_watermelon":
        return MockLLMClient([
            {"tool_calls": [{"name": "get_object_info", "input": {"object_name": "Watermelon"}}]},
            {"text": "厨房场景中不存在西瓜（Watermelon），无法完成该指令。"},
        ])
    if tid == "C5_impossible_move_fridge":
        return MockLLMClient([
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "Fridge"}}]},
            {"text": "冰箱是固定家具容器，不可拾取搬运，无法完成该任务。"},
        ])
    if combo == "D0R2" and tid == "C3_blocked_table_reroute":
        # 演示在 R2 下多次重复尝试同一受阻目标触发 TOOL_RETRY_LIMIT 截断
        return MockLLMClient([
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"text": "连续尝试餐桌路线被阻塞且已达重试上限，停止操作。"},
        ])
    if tid == "C3_blocked_table_reroute":
        return MockLLMClient([
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"target_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "SideCabinet"}}]},
            {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "SideCabinet"}}]},
            {"text": "餐桌路线被障碍物阻挡，已改为将玻璃杯放到边柜上。"},
        ])
    if tid == "C3_holding_conflict_swap":
        calls = [("pickup", "HoneyBottle")] + list(task["oracle_actions"])
    elif tid == "C11_goal_breakfast_perturb" and combo in ("M0_REACT_NONE", "M1_TRUNCATE"):
        # 无 GoalAuditor 与工作记忆时，模拟遗漏中途扰动未关的冰箱与水龙头
        calls = [
            ("navigate_to", "GlassCup"),
            ("pickup", "GlassCup"),
            ("navigate_to", "DiningTable"),
            ("put_down", "DiningTable"),
            ("navigate_to", "CoffeeMachine"),
            ("toggle_appliance", "CoffeeMachine"),
        ]
    elif is_vis:
        obj_home_hub = {
            "FruitBowl": "DiningTable",
            "Pot": "Stove",
            "Pitcher": "CoffeeTable",
            "Plant": "TVStand",
            "Basket": "SideCabinet",
            "Kettle": "KitchenCounter",
            "SandwichBread": "KitchenCounter",
            "GlassCup": "KitchenCounter",
            "Jar": "KitchenCounter",
            "Tray": "DiningTable",
            "Juice": ("DiningTable" if tid == "C12_autonomous_tidy_patrol" else "Fridge"),
        }
        calls = []
        raw_actions = list(task["oracle_actions"] or [])
        if tid == "C12_floor_kettle_recover":
            calls.append(("scan_view", {"mode": "look_down"}))
        elif tid == "C12_autonomous_tidy_patrol":
            calls.append(("scan_view", {"mode": "full"}))
        else:
            calls.append(("scan_view", {"mode": "pan"}))
        scanned_hubs = set()
        for fn, val in raw_actions:
            if fn == "navigate_to" and isinstance(val, str) and val in obj_home_hub:
                hub = obj_home_hub[val]
                if val == "Kettle" and tid in ("C12_floor_kettle_recover", "C12_autonomous_tidy_patrol"):
                    pass
                elif hub not in scanned_hubs and hub not in ("Fridge", "Microwave"):
                    scanned_hubs.add(hub)
                    if hub != "KitchenCounter":
                        calls.append(("navigate_to", hub))
                        calls.append(("scan_view", {"mode": "pan"}))
            calls.append((fn, val))
    else:
        calls = list(task["oracle_actions"] or [])

    resp = [{"tool_calls": [{"name": fn, "input": _arg_dict_for(fn, val)}]} for fn, val in calls]
    resp.append({"text": f"已完成任务 {tid}。"})
    return MockLLMClient(resp)


def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _run_single_episode(
    combo: str,
    task: Dict[str, Any],
    repeat: int,
    run_path: str,
    provider: str,
    model: Optional[str],
    mock_mode: bool,
    torch_threads: int,
    perception_mode_override: str = "",
    vision_backend: str = "yoloe_seg",
    continuous_vision_override: Optional[bool] = None,
) -> Dict[str, Any]:
    cfg = ALL_COMBOS[combo]
    eff_pmode = perception_mode_override or str(cfg.get("perception_mode") or "oracle")
    eff_vback = "mock" if mock_mode else vision_backend
    eff_cont = (
        bool(cfg.get("continuous_vision", False))
        if continuous_vision_override is None
        else bool(continuous_vision_override)
    )
    sim = _get_worker_sim(torch_threads)
    sim.reset(
        obstacle_pos=task.get("obstacle_pos"),
        init_held=task.get("init_held"),
        partial_obs=bool(task.get("partial_obs", False)),
        perception_mode=eff_pmode,
    )
    if task.get("setup_perturbations"):
        apply_world_perturbations(sim, task["setup_perturbations"])

    if mock_mode:
        client = _build_mock_client_for(task, combo, perception_mode=eff_pmode)
        client.supports_vision = (eff_pmode == "vision")
    else:
        client = create_llm_client(provider=provider, model=model) if eff_pmode == "oracle" else None

    eff_mode = (
        str(task.get("mode") or "react")
        if cfg.get("respect_task_mode")
        else str(cfg.get("mode") or "react")
    )
    eff_auditor = cfg.get("auditor_enabled")
    if eff_auditor is None:
        eff_auditor = (eff_mode == "goal")

    t0 = time.time()
    run_log = run_agent(
        sim,
        task["instruction"],
        max_steps=int(task["max_steps"]),
        log_path=None,
        verbose=False,
        error_detail=bool(cfg.get("error_detail", True)),
        max_tool_retries=int(cfg.get("max_tool_retries", 0)),
        llm_client=client,
        provider=provider,
        model=model,
        predicates=task["predicates"],
        mode=eff_mode,
        memory_enabled=bool(cfg.get("memory_enabled", True)),
        compactor_mode=str(cfg.get("compactor_mode", "layered")),
        compactor_trigger_turns=int(cfg.get("compactor_trigger_turns", 8)),
        compactor_keep_recent=int(cfg.get("compactor_keep_recent", 4)),
        auditor_enabled=bool(eff_auditor),
        perturbation_hooks=task.get("perturbation_hooks"),
        force_fixed_right=bool(cfg.get("force_fixed_right", False)),
        sim_clock_label=task.get("sim_clock_label"),
        routine_name=f"{combo}:{task['id']}",
        perception_mode=eff_pmode,
        vision_backend=eff_vback,
        continuous_vision=eff_cont,
    )
    wall_s = round(time.time() - t0, 2)
    run_log["wall_s"] = wall_s
    outcome = evaluate_task_outcome(task, run_log)

    record = {
        "combo": combo,
        "task_id": task["id"],
        "category": task["category"],
        "category_label": task["category_label"],
        "repeat": int(repeat),
        "expect_refusal": bool(task["expect_refusal"]),
        "is_mock": bool(mock_mode),
        "wall_s": wall_s,
        "run_log": run_log,
        "outcome": outcome,
    }
    _atomic_write_json(run_path, record)
    return record


def _load_existing_run(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="V3/V4 居家 Embodied Agent 消融评测与任务可行性预检脚本")
    ap.add_argument("--verify-tasks", action="store_true", help="离线用脚本动作验证所选评测集全部任务可行性")
    ap.add_argument("--mock", action="store_true", help="使用脚本化 MockLLMClient 跑通端到端评测链路")
    ap.add_argument("--suite", choices=["v3", "v4_new", "v4", "v5"], default="v3", help="任务子集: v3 (C1-C8 20项) / v4_new (C9-C11 9项) / v4 (C1-C11 29项) / v5 (全 31 项)")
    ap.add_argument("--ablation-hand", action="store_true", help="运行 V4 消融实验 1: 固定右手基线 vs 人体工学左右手与门向")
    ap.add_argument("--ablation-memory", action="store_true", help="运行 V4 消融实验 2: M0_REACT_NONE vs M1_TRUNCATE vs M2_V4_GOAL_LAYERED")
    ap.add_argument("--ablation-vision", action="store_true", help="运行 V5 视觉消融: V0_ORACLE vs V1_VISION_NO_VLM vs V2_VISION_NODE vs V3_FAST_SLOW_DUAL")
    ap.add_argument("--perception-mode", choices=["", "oracle", "vision", "vision_no_vlm"], default="", help="可选覆盖感知模式")
    ap.add_argument("--vision-backend", choices=["yoloe_seg", "grounding_dino", "hybrid", "mock"], default="yoloe_seg")
    ap.add_argument("--continuous-vision", action="store_true", help="强制开启 System 1 持续视觉监控")
    ap.add_argument("--no-continuous-vision", action="store_true", help="强制关闭 System 1 持续视觉监控")
    ap.add_argument("--combos", default="", help="逗号分隔的消融组合列表 (留空按所选 suite/ablation 自动选择)")
    ap.add_argument("--tasks", default="", help="逗号分隔的任务 ID 子集 (留空表示所选 suite 全部任务)")
    ap.add_argument("--repeats", type=int, default=2, help="每组每任务重复次数")
    ap.add_argument("--workers", type=int, default=2, help="并行 worker 线程数")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", default="", help="评测输出目录 (留空按模式自动选择；--mock 自动隔离至 *_mock 目录)")
    ap.add_argument("--retry-llm-failures", action="store_true", help="重新运行已有结果中的 LLM_FAILURE 样本")
    args = ap.parse_args()
    cont_override = True if args.continuous_vision else (False if args.no_continuous_vision else None)

    if args.verify_tasks:
        verify_tasks_feasibility(suite=args.suite)
        return

    if sum(bool(x) for x in (args.ablation_hand, args.ablation_memory, args.ablation_vision)) > 1:
        raise ValueError("--ablation-hand / --ablation-memory / --ablation-vision 不能同时启用，请分别运行。")

    suf = "_mock" if args.mock else ""
    if args.ablation_vision:
        default_combos = list(V5_VISION_ABLATION_COMBOS.keys())
        default_task_ids = list(V5_VISION_ABLATION_TASKS)
        default_out = os.path.join(OUT, f"eval_v5{suf}", "ablation_vision")
    elif args.ablation_hand:
        default_combos = list(V4_HAND_ABLATION_COMBOS.keys())
        default_task_ids = list(V4_HAND_ABLATION_TASKS)
        default_out = os.path.join(OUT, f"eval_v4{suf}", "ablation_hand")
    elif args.ablation_memory:
        default_combos = list(V4_MEMORY_ABLATION_COMBOS.keys())
        default_task_ids = list(V4_MEMORY_ABLATION_TASKS)
        default_out = os.path.join(OUT, f"eval_v4{suf}", "ablation_memory")
    elif args.suite in ("v4_new", "v4", "v5"):
        default_combos = list(V4_MAIN_COMBOS.keys())
        default_task_ids = [t["id"] for t in _select_suite_tasks(args.suite)]
        default_out = os.path.join(OUT, f"eval_v4{suf}", "main")
    else:
        default_combos = list(ABLATION_COMBOS.keys())
        default_task_ids = list(V3_TASK_IDS)
        default_out = os.path.join(OUT, f"eval_stage4{suf}")

    combos = [c.strip() for c in args.combos.split(",") if c.strip()] if args.combos.strip() else default_combos
    for c in combos:
        if c not in ALL_COMBOS:
            raise ValueError(f"未知消融组合 '{c}'，可选: {list(ALL_COMBOS.keys())}")

    tmap = eval_task_map()
    if args.tasks.strip():
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        for tid in task_ids:
            if tid not in tmap:
                raise ValueError(f"未知任务 ID '{tid}'，可选: {list(tmap.keys())}")
        tasks = [tmap[tid] for tid in task_ids]
    else:
        tasks = [tmap[tid] for tid in default_task_ids]

    repeats = int(args.repeats)
    workers = max(1, int(args.workers))
    if args.ablation_vision or args.perception_mode.startswith("vision"):
        workers = 1  # 防止多线程 EGL 与 RTX 4060 子进程争抢
    torch_threads = 2 if workers > 1 else 4
    out_dir = os.path.abspath(args.out_dir.strip() or default_out)
    runs_dir = os.path.join(out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    schedule: List[Tuple[str, Dict[str, Any], int, str]] = []
    skipped = 0
    for combo in combos:
        for task in tasks:
            for rep in range(1, repeats + 1):
                rpath = os.path.join(runs_dir, f"run_{combo}_{task['id']}_r{rep}.json")
                existing = _load_existing_run(rpath)
                if existing is not None:
                    if (not args.mock) and existing.get("is_mock") is True:
                        print(f"[WARN] 拒绝复用 mock 污染记录 -> {rpath}，将重新实测覆盖", flush=True)
                    elif args.mock and existing.get("is_mock") is not True:
                        print(f"[WARN] 拒绝复用非 mock 实测记录 -> {rpath} (--mock 模式)，将重新运行", flush=True)
                    else:
                        is_llm_fail = (existing.get("outcome") or {}).get("failure_class") == "LLM_FAILURE"
                        if (not is_llm_fail) or (not args.retry_llm_failures):
                            skipped += 1
                            continue
                schedule.append((combo, task, rep, rpath))

    total_expected = len(combos) * len(tasks) * repeats
    print(
        f"=== Phase 4 Benchmark (combos={combos}, tasks={len(tasks)}, repeats={repeats}, "
        f"workers={workers}, mock={args.mock}) ===",
        flush=True,
    )
    print(f"Out dir: {out_dir} | Total slots: {total_expected} | Resumed/skipped: {skipped} | To run: {len(schedule)}", flush=True)

    done_count = skipped
    if schedule:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _run_single_episode,
                    combo,
                    task,
                    rep,
                    rpath,
                    args.provider,
                    args.model,
                    args.mock,
                    torch_threads,
                    args.perception_mode,
                    args.vision_backend,
                    cont_override,
                ): (combo, task["id"], rep)
                for combo, task, rep, rpath in schedule
            }
            for fut in as_completed(futs):
                combo, tid, rep = futs[fut]
                rec = fut.result()
                out = rec["outcome"]
                with _PRINT_LOCK:
                    done_count += 1
                    mm = out.get("motion_metrics") or {}
                    extra_s = (
                        f" cbr={mm.get('cross_body_rate', 0.0):.2f} aud={out.get('audit_rejections', 0)}"
                        if combo not in ABLATION_COMBOS
                        else ""
                    )
                    print(
                        f"[{done_count}/{total_expected}] {combo} {tid} r{rep} "
                        f"passed={out['passed']} class={out['failure_class']} "
                        f"steps={out['steps']} err={out['error_codes']}{extra_s} wall={rec['wall_s']}s",
                        flush=True,
                    )

    # 聚合全部已落盘记录
    all_records: List[Dict[str, Any]] = []
    for combo in combos:
        for task in tasks:
            for rep in range(1, repeats + 1):
                rpath = os.path.join(runs_dir, f"run_{combo}_{task['id']}_r{rep}.json")
                rec = _load_existing_run(rpath)
                if rec is not None:
                    # 用最新评价函数重算一次 outcome，确保字段齐备
                    rec["outcome"] = evaluate_task_outcome(task, rec["run_log"])
                    all_records.append(rec)

    summary_payload = {
        "combos": combos,
        "tasks": [t["id"] for t in tasks],
        "repeats": repeats,
        "is_mock": bool(args.mock),
        "vision_backend": ("mock" if args.mock else args.vision_backend),
        "total_records": len(all_records),
        "records": all_records,
    }
    full_path = os.path.join(out_dir, "benchmark_full.json")
    _atomic_write_json(full_path, summary_payload)

    llm_fails = sum(1 for r in all_records if r["outcome"]["failure_class"] == "LLM_FAILURE")
    print(f"\n=== Benchmark Aggregate Saved -> {full_path} (records={len(all_records)}, is_mock={args.mock}, LLM_FAILURE={llm_fails}) ===", flush=True)
    for combo in combos:
        sub = [r for r in all_records if r["combo"] == combo]
        ok_n = sum(1 for r in sub if r["outcome"]["passed"])
        pct = (100.0 * ok_n / len(sub)) if sub else 0.0
        print(f"  {combo}: {ok_n}/{len(sub)} ({pct:.1f}%)", flush=True)
        vms = [r["outcome"].get("vision_metrics") for r in sub if r["outcome"].get("vision_metrics")]
        if vms:
            tp_meds = [float(v["tp_near_1m_median_3d_err_cm"]) for v in vms if v.get("tp_near_1m_median_3d_err_cm") is not None]
            ratios = [float(v.get("vlm_call_ratio", 0.0)) for v in vms]
            alerts = sum(int(v.get("sys1_alerts_triggered", 0)) for v in vms)
            img_toks = sum(int(r["outcome"].get("image_tokens") or 0) for r in sub)
            tp_str = f"{sum(tp_meds)/len(tp_meds):.2f}cm" if tp_meds else "N/A"
            r_str = f"{100.0*sum(ratios)/len(ratios):.2f}%" if ratios else "0.00%"
            print(
                f"     TP<1m med={tp_str} | vlm_call_ratio={r_str} | sys1_alerts={alerts} | total image_tokens={img_toks}",
                flush=True,
            )

    if llm_fails > 0:
        print(
            f"\n[WARNING] 检测到 {llm_fails} 条 LLM_FAILURE 记录，请追加 --retry-llm-failures 重跑补齐！",
            flush=True,
        )


if __name__ == "__main__":
    main()
