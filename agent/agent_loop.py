#!/usr/bin/env python
"""agent/agent_loop.py — 大模型 Agent 主循环、工具执行分发与引擎级谓词判定。"""
from __future__ import annotations

import importlib
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from agent.llm_client import create_llm_client
from agent.tools_schema import TOOL_EXPORTS, anthropic_tools
from sim.g1_sim import G1HomeSim
from skills.home_skills import list_objects

SYSTEM_PROMPT = """\
你是在 MuJoCo 三区居家套间（厨房 + 餐厅 + 客厅）仿真环境中控制宇树 G1（29-DoF + 因时 Inspire 五指灵巧手）人形机器人的智能 Agent。
机器人具备真实双足步行控制、双臂逆运动学协同（高位避障越台、零瞬移重力放置、真实物理五指抓把手拉推纯被动门/抽屉）能力。

可用工具:
- list_objects(): 列出所有物体与容器/家具的名称、位置与开关状态。
- get_object_info(object_name): 查询指定物体或容器的详情。
- navigate_to(target_name): A* 避障规划并双足走到目标前停靠对齐。
- open_container(container_name) / close_container(container_name): 开关 Microwave / Fridge / Drawer。
- pickup(object_name): 用五指灵巧手抓起指定物体。
- put_down(receptacle_name): 将手中物体放到指定承载体或容器上。
- drop(): 原地把手中物体放下到地面（用于卡死脱手恢复）。

执行规则:
1. 每次只调用一个工具；严格使用场景中存在的标准英文名称（区分大小写，如物体 'GlassCup'、'HoneyBottle'、'Juice'、'Jar'、'Kettle'、'FruitBowl'、'Pitcher'、'Plant'，承载体/容器 'KitchenCounter'、'DiningTable'、'SideCabinet'、'CoffeeTable'、'TVStand'、'Microwave'、'Fridge'、'Drawer'）。
2. 工具返回 success=false 时，根据 error 与 error_detail 立即采取恢复策略，切勿对同一失败参数盲目重复重试：
   - OBJECT_IN_CLOSED_CONTAINER：先 navigate_to(container) 再 open_container(container)，再 pickup。
   - RECEPTACLE_CLOSED：先 open_container(receptacle) 再 put_down。
   - TOO_FAR：先 navigate_to 靠近目标再操作。
   - ALREADY_HOLDING：先 put_down 或 drop 腾出手再拾取。
   - NAV_STUCK_HOLDING：先 drop 原地脱手，再轻装重试或改用备选路线。
   - PATH_BLOCKED：路线被障碍物阻挡；若指令提供了备选承载体（如 SideCabinet），直接改用备选目标；若无备选方案且确认阻塞无法绕过，向用户如实汇报原因并停止。
   - OBJECT_NOT_FOUND：用 list_objects 核实后，确认目标确实不存在则直接回复无法完成，不要编造名称。
3. 任务全部要求（包括顺带关门等要求）完成后，直接输出简短中文总结，不再调用工具。
"""


def execute_tool(sim: G1HomeSim, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """按 TOOL_EXPORTS 分发并执行指定技能。"""
    if name not in TOOL_EXPORTS:
        return {"success": False, "error": "UNKNOWN_TOOL", "error_detail": f"未知工具 '{name}'"}
    mod_name, fn_name = TOOL_EXPORTS[name]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    args = args or {}

    try:
        if name in ("list_objects", "drop"):
            return fn(sim)
        if name == "get_object_info":
            val = args.get("object_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val))
        if name == "navigate_to":
            val = args.get("target_name") or args.get("object_name") or args.get("container_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 target_name"}
            return fn(sim, str(val))
        if name in ("open_container", "close_container"):
            val = args.get("container_name") or args.get("target_name") or args.get("object_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 container_name"}
            return fn(sim, str(val))
        if name == "pickup":
            val = args.get("object_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val))
        if name == "put_down":
            val = args.get("receptacle_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 receptacle_name"}
            return fn(sim, str(val))
    except Exception as e:
        return {"success": False, "error": "EXEC_EXCEPTION", "error_detail": f"{type(e).__name__}: {e}"}

    return {"success": False, "error": "UNMAPPED_TOOL", "error_detail": f"未映射的工具 '{name}'"}


def evaluate_predicates(sim: G1HomeSim, predicates: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """基于 MuJoCo 引擎真实物理状态的任务完成判据核验。"""
    if not predicates:
        return {"all_passed": True, "details": []}
    details = []
    all_ok = True
    for pred in predicates:
        ptype = pred["type"]
        passed = False
        actual: Any = None
        if ptype == "on_receptacle":
            obj = pred["object"]
            exp = pred["receptacle"]
            actual = sim.infer_object_receptacle(obj)
            passed = (actual == exp)
        elif ptype == "container_state":
            cname = pred["container"]
            exp_open = bool(pred["is_open"])
            actual = sim.is_container_open(cname)
            passed = (actual == exp_open)
        elif ptype == "not_holding":
            actual = sim.held_object
            passed = (actual is None)
        elif ptype == "holding":
            exp_obj = pred["object"]
            actual = sim.held_object
            passed = (actual == exp_obj)
        elif ptype == "robot_stable":
            actual = sim.is_stable()
            passed = bool(actual)
        else:
            actual = f"unknown_predicate:{ptype}"
            passed = False

        if not passed:
            all_ok = False
        details.append({"predicate": pred, "passed": passed, "actual": actual})

    return {"all_passed": all_ok, "details": details}


def run_agent(
    sim: G1HomeSim,
    instruction: str,
    max_steps: int = 15,
    log_path: Optional[str] = None,
    verbose: bool = True,
    error_detail: bool = True,
    max_tool_retries: int = 0,
    llm_client: Optional[Any] = None,
    provider: str = "anthropic",
    model: Optional[str] = None,
    step_hook: Optional[Callable[[Dict[str, Any], G1HomeSim], None]] = None,
    predicates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """执行一条自然语言指令的完整 LLM Agent 循环。"""
    if llm_client is None:
        llm_client = create_llm_client(provider=provider, model=model)

    init_snap = list_objects(sim)
    init_ctx = {
        "scene": "home_kitchen_g1_inspire",
        "robot_pose": init_snap["robot_pose"],
        "held_object": init_snap["held_object"],
        "objects_and_receptacles": init_snap["items"],
    }
    messages: List[Dict[str, Any]] = [{
        "role": "user",
        "content": f"任务指令: {instruction}\n\n当前场景初始状态:\n{json.dumps(init_ctx, ensure_ascii=False)}",
    }]
    tools = anthropic_tools()

    log: List[Dict[str, Any]] = []
    step = 0
    final_text = None

    for step in range(1, max_steps + 1):
        t0 = time.time()
        try:
            resp = llm_client.call(SYSTEM_PROMPT, messages, tools)
        except RuntimeError as e:
            final_text = f"(LLM 调用失败，提前终止: {e})"
            log.append({
                "step": step,
                "llm_reasoning": None,
                "tool_name": None,
                "tool_args": None,
                "tool_result": None,
                "llm_error": str(e),
                "duration_s": round(time.time() - t0, 2),
                "sim_t": round(sim.sim_t, 2),
            })
            break

        reasoning = (resp.get("text") or "").strip()
        tcs = resp.get("tool_calls") or []
        if not tcs:
            final_text = reasoning
            log.append({
                "step": step,
                "llm_reasoning": reasoning,
                "tool_name": None,
                "tool_args": None,
                "tool_result": None,
                "llm_usage": resp.get("usage") or None,
                "duration_s": round(time.time() - t0, 2),
                "sim_t": round(sim.sim_t, 2),
            })
            if verbose:
                print(f"  [step {step}] DONE: {final_text[:120]}", flush=True)
            break

        tc = tcs[0]
        tool_name = tc["name"]
        tool_args = tc.get("input") or {}
        messages.append({
            "role": "assistant",
            "content": ([{"type": "text", "text": reasoning}] if reasoning else [])
            + [{"type": "tool_use", "id": tc["id"], "name": tool_name, "input": tool_args}],
        })

        result = execute_tool(sim, tool_name, tool_args)
        duration = round(time.time() - t0, 2)
        entry = {
            "step": step,
            "llm_reasoning": reasoning,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_result": result,
            "llm_usage": resp.get("usage") or None,
            "duration_s": duration,
            "sim_t": round(sim.sim_t, 2),
        }
        log.append(entry)

        if step_hook is not None:
            try:
                step_hook(entry, sim)
            except Exception:
                pass

        if verbose:
            print(
                f"  [step {step}] {tool_name}({tool_args}) -> "
                f"success={result.get('success')} err={result.get('error')} ({duration}s)",
                flush=True,
            )

        # 构造回填给模型的 tool_result (error_detail=False 仅隐去 error_detail 字段，其余载荷完整保留)
        fed_result = result
        if isinstance(result, dict) and (not error_detail) and ("error_detail" in result):
            fed_result = {k: v for k, v in result.items() if k != "error_detail"}

        if isinstance(result, dict) and result.get("error") and max_tool_retries > 0:
            same_fails = sum(
                1
                for item in log
                if item.get("tool_name") == tool_name
                and (item.get("tool_args") or {}) == tool_args
                and isinstance(item.get("tool_result"), dict)
                and not item["tool_result"].get("success")
            )
            if same_fails >= max_tool_retries:
                entry["retry_limited"] = True
                limit_payload: Dict[str, Any] = {"success": False, "error": "TOOL_RETRY_LIMIT"}
                if error_detail:
                    limit_payload["error_detail"] = (
                        f"同一调用已连续/累计失败 {same_fails} 次，系统强制限制重试，请更换目标或向用户汇报无法完成。"
                    )
                fed_result = limit_payload

        messages.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": json.dumps(fed_result, ensure_ascii=False, default=str),
            }],
        })
    else:
        final_text = "(达到最大步数上限)"

    gt = evaluate_predicates(sim, predicates) if predicates is not None else None
    run_log = {
        "instruction": instruction,
        "model": getattr(llm_client, "model", model or "unknown"),
        "steps": step,
        "tool_calls_count": sum(1 for x in log if x.get("tool_name")),
        "final_text": final_text,
        "config": {"error_detail": bool(error_detail), "max_tool_retries": int(max_tool_retries)},
        "ground_truth": gt,
        "robot_stable": sim.is_stable(),
        "log": log,
    }
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(run_log, f, ensure_ascii=False, indent=2)
    return run_log
