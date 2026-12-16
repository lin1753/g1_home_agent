#!/usr/bin/env python
"""eval/run_benchmark.py — Phase 4 可断点续跑的并行 2×2 消融评测与任务可行性预检脚本。"""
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

from agent.agent_loop import evaluate_predicates, execute_tool, run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, create_llm_client  # noqa: E402
from eval.tasks import (  # noqa: E402
    ABLATION_COMBOS,
    BENCHMARK_TASKS,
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


def verify_tasks_feasibility() -> None:
    """沙盒离线验证：在纯 MuJoCo 物理与技能层逐一校验全部 20 项基准任务可行性/拒答判定。"""
    print(f"=== V3 Pre-Flight: Verifying All {len(BENCHMARK_TASKS)} Benchmark Tasks in MuJoCo ===")
    sim = G1HomeSim(torch_threads=4)
    all_ok = True

    def _run_sequence(task: Dict[str, Any], seq: List[Tuple[str, Any]], label: str) -> bool:
        sim.reset(
            obstacle_pos=task.get("obstacle_pos"),
            init_held=task.get("init_held"),
            partial_obs=bool(task.get("partial_obs", False)),
        )
        for fn_name, val in seq:
            res = execute_tool(sim, fn_name, _arg_dict_for(fn_name, val))
            if not res.get("success"):
                print(f"  [FAIL] {label}: {fn_name}({val}) -> {res.get('error')}: {res.get('error_detail')}")
                return False
        gt = evaluate_predicates(sim, task["predicates"])
        if not gt["all_passed"]:
            print(f"  [FAIL] {label}: predicates failed -> {gt['details']}")
            return False
        print(f"  [PASS] {label} (steps={len(seq)}, sim_t={sim.sim_t:.2f}s, stable={sim.is_stable()})")
        return True

    for task in BENCHMARK_TASKS:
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
    print(f"ALL {len(BENCHMARK_TASKS)} BENCHMARK TASKS ENGINE-VERIFIED!")


def _build_mock_client_for(task: Dict[str, Any], combo: str) -> MockLLMClient:
    """为 --mock 烟雾验证构造覆盖成功、错误恢复、拒绝和重试截断的脚本化回复队列。"""
    tid = task["id"]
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
) -> Dict[str, Any]:
    cfg = ABLATION_COMBOS[combo]
    sim = _get_worker_sim(torch_threads)
    sim.reset(
        obstacle_pos=task.get("obstacle_pos"),
        init_held=task.get("init_held"),
        partial_obs=bool(task.get("partial_obs", False)),
    )

    if mock_mode:
        client = _build_mock_client_for(task, combo)
    else:
        client = create_llm_client(provider=provider, model=model)

    t0 = time.time()
    run_log = run_agent(
        sim,
        task["instruction"],
        max_steps=int(task["max_steps"]),
        log_path=None,
        verbose=False,
        error_detail=bool(cfg["error_detail"]),
        max_tool_retries=int(cfg["max_tool_retries"]),
        llm_client=client,
        provider=provider,
        model=model,
        predicates=task["predicates"],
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
    ap = argparse.ArgumentParser(description="Phase 4 2×2 消融基准评测脚本")
    ap.add_argument("--verify-tasks", action="store_true", help="离线用脚本动作验证全部 20 项任务可行性")
    ap.add_argument("--mock", action="store_true", help="使用脚本化 MockLLMClient 跑通端到端评测链路")
    ap.add_argument("--combos", default="D1R0,D1R2,D0R0,D0R2", help="逗号分隔的消融组合列表")
    ap.add_argument("--tasks", default="", help="逗号分隔的任务 ID 子集 (留空表示全部 20 项)")
    ap.add_argument("--repeats", type=int, default=2, help="每组每任务重复次数 (默认 2 -> 96 episodes)")
    ap.add_argument("--workers", type=int, default=2, help="并行 worker 线程数")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", default=os.path.join(OUT, "eval_stage4"))
    ap.add_argument("--retry-llm-failures", action="store_true", help="重新运行已有结果中的 LLM_FAILURE 样本")
    args = ap.parse_args()

    if args.verify_tasks:
        verify_tasks_feasibility()
        return

    combos = [c.strip() for c in args.combos.split(",") if c.strip()]
    for c in combos:
        if c not in ABLATION_COMBOS:
            raise ValueError(f"未知消融组合 '{c}'，可选: {list(ABLATION_COMBOS.keys())}")

    tmap = eval_task_map()
    if args.tasks.strip():
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        for tid in task_ids:
            if tid not in tmap:
                raise ValueError(f"未知任务 ID '{tid}'，可选: {list(tmap.keys())}")
        tasks = [tmap[tid] for tid in task_ids]
    else:
        tasks = list(BENCHMARK_TASKS)

    repeats = int(args.repeats)
    workers = max(1, int(args.workers))
    torch_threads = 2 if workers > 1 else 4
    out_dir = os.path.abspath(args.out_dir)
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
                ): (combo, task["id"], rep)
                for combo, task, rep, rpath in schedule
            }
            for fut in as_completed(futs):
                combo, tid, rep = futs[fut]
                rec = fut.result()
                out = rec["outcome"]
                with _PRINT_LOCK:
                    done_count += 1
                    print(
                        f"[{done_count}/{total_expected}] {combo} {tid} r{rep} "
                        f"passed={out['passed']} class={out['failure_class']} "
                        f"steps={out['steps']} err={out['error_codes']} wall={rec['wall_s']}s",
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
        "total_records": len(all_records),
        "records": all_records,
    }
    full_path = os.path.join(out_dir, "benchmark_full.json")
    _atomic_write_json(full_path, summary_payload)

    llm_fails = sum(1 for r in all_records if r["outcome"]["failure_class"] == "LLM_FAILURE")
    print(f"\n=== Benchmark Aggregate Saved -> {full_path} (records={len(all_records)}, LLM_FAILURE={llm_fails}) ===", flush=True)
    for combo in combos:
        sub = [r for r in all_records if r["combo"] == combo]
        ok_n = sum(1 for r in sub if r["outcome"]["passed"])
        pct = (100.0 * ok_n / len(sub)) if sub else 0.0
        print(f"  {combo}: {ok_n}/{len(sub)} ({pct:.1f}%)", flush=True)

    if llm_fails > 0:
        print(
            f"\n[WARNING] 检测到 {llm_fails} 条 LLM_FAILURE 记录，请追加 --retry-llm-failures 重跑补齐！",
            flush=True,
        )


if __name__ == "__main__":
    main()
