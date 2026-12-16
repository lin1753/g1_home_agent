#!/usr/bin/env python
"""agent/agent_loop.py — V3 大模型 Agent 主循环、9 工具执行分发与多维谓词判定。"""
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
你是在 MuJoCo 三区高清居家套间（厨房 + 餐厅 + 客厅）仿真环境中控制宇树 G1（29-DoF + 双侧 Inspire DFQ 五指灵巧手）人形机器人的智能 Agent。
机器人具备真实 50Hz 双足步行、双手并行持物（右+左手各自独立拎取不同轻小物品，一次端走两件更省步数）、16-DoF 双臂协同端持大件/重物（汤锅 Pot、收纳篮 Basket）、纯被动拉推门/抽屉以及真实物理按压电器开关能力。

可用工具 (共 9 个):
- list_objects(): 列出当前可见物体、容器/家具、电器及 unexplored_closed_containers（未探索的关闭容器）。
- get_object_info(object_name): 查询指定目标状态。
- navigate_to(target_name, hand="auto"): A* 避障走到物体/容器/电器前停靠对齐。
- open_container(container_name) / close_container(container_name): 物理开关 Microwave / Fridge / Drawer（开启后返回 revealed_objects）。
- pickup(object_name, hand="auto"): 抓起物体；GlassCup/Jar/Kettle 等轻小件可右空用右、右忙用左同时携两件；Pot/Basket 需双手空闲。
- put_down(receptacle_name, hand="auto", object_name=None): 放下物体；双手各持一物时可用 object_name 或 hand 指定先放哪件。
- drop(hand="auto"): 原地放到地面（用于卡死或腾空手部恢复）。
- toggle_appliance(appliance_name, state="on"): 物理按压/拨动 CoffeeMachine / Toaster / Stove / LivingLamp 开关（"on"/"off"）。

标准英文名称:
- 轻小物体(单手): 'GlassCup', 'Jar', 'Kettle', 'HoneyBottle', 'Juice', 'FruitBowl', 'Pitcher', 'Plant'
- 大件重物(必须双手): 'Pot', 'Basket'
- 家具/容器: 'KitchenCounter', 'Stove', 'DiningTable', 'SideCabinet', 'CoffeeTable', 'TVStand', 'Microwave', 'Fridge', 'Drawer'
- 可交互电器: 'CoffeeMachine', 'Toaster', 'Stove', 'LivingLamp'

执行规则:
1. 每次只调用一个工具，严格使用标准英文名称。需同时搬运两件轻小物体且未指定不能并行时，可连续 pickup(A) -> navigate_to(B) -> pickup(B) 再一次性送到目标桌台。
2. 若处于局部可观测模式（partial_obs=true），初始列表中不会显示尚未打开的容器（如 Fridge、Microwave、Drawer）内部的物品：
   - 遇到 NOT_VISIBLE 时，不要误判为物体不存在！先对照 unexplored_closed_containers 依次 navigate_to 并 open_container 搜索；打开后即可看到 revealed_objects 并继续抓取。
   - 只有确认目标名称根本不在场景列表且全部未探索容器排查完毕（或 get_object_info 返回 OBJECT_NOT_FOUND）才判断为不存在并停止。
3. 错误恢复规则（切勿重复盲试相同失败调用）:
   - OBJECT_IN_CLOSED_CONTAINER: 先 navigate_to(container) 再 open_container(container)，再 pickup。
   - RECEPTACLE_CLOSED: 先 open_container(receptacle) 再 put_down。
   - TOO_FAR: 先 navigate_to 靠近目标再操作。
   - HANDS_BUSY: 大件(Pot/Basket)或开关门/电器需至少单手或双手空闲，先将已持物体 put_down（或 drop）再继续。
   - ALREADY_HOLDING: 先 put_down 或 drop 再抓取下一件。
   - NAV_STUCK_HOLDING: 先 drop 原地脱手减轻负担，再轻装重试或改走备选路径。
   - PATH_BLOCKED: 被障碍物堵住；有备选目标则改走备选目标，否则如实汇报受阻并停止。
   - OBJECT_NOT_FOUND / NOT_PICKUPABLE: 用 list_objects 核实确认不可完成后直接如实回复，不编造名字。
4. 全部要求（含顺手关门、开关电器等）完成后，输出简短中文总结，不再调用工具。
"""


def execute_tool(sim: G1HomeSim, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """按 TOOL_EXPORTS 分发并执行指定技能。"""
    if name not in TOOL_EXPORTS:
        return {"success": False, "error": "UNKNOWN_TOOL", "error_detail": f"未知工具 '{name}'"}
    mod_name, fn_name = TOOL_EXPORTS[name]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    args = args or {}

    try:
        if name == "list_objects":
            return fn(sim)
        if name == "drop":
            return fn(sim, hand=str(args.get("hand") or "auto"))
        if name == "get_object_info":
            val = args.get("object_name") or args.get("target_name") or args.get("appliance_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val))
        if name == "navigate_to":
            val = args.get("target_name") or args.get("object_name") or args.get("container_name") or args.get("appliance_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 target_name"}
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"))
        if name in ("open_container", "close_container"):
            val = args.get("container_name") or args.get("target_name") or args.get("object_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 container_name"}
            return fn(sim, str(val))
        if name == "pickup":
            val = args.get("object_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"))
        if name == "put_down":
            val = args.get("receptacle_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 receptacle_name"}
            obj_v = args.get("object_name")
            return fn(
                sim,
                str(val),
                hand=str(args.get("hand") or "auto"),
                object_name=(str(obj_v) if obj_v else None),
            )
        if name == "toggle_appliance":
            val = args.get("appliance_name") or args.get("target_name") or args.get("object_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 appliance_name"}
            st = args.get("state", "on")
            return fn(sim, str(val), state=st)
    except Exception as e:
        return {"success": False, "error": "EXEC_EXCEPTION", "error_detail": f"{type(e).__name__}: {e}"}

    return {"success": False, "error": "UNMAPPED_TOOL", "error_detail": f"未映射的工具 '{name}'"}


def evaluate_predicates(sim: G1HomeSim, predicates: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """基于 MuJoCo 引擎真实物理状态的任务完成判据核验（含门/电器/双臂持有态）。"""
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
        elif ptype == "appliance_state":
            aname = pred["appliance"]
            exp_on = bool(pred["is_on"])
            actual = sim.is_appliance_on(aname)
            passed = (actual == exp_on)
        elif ptype == "not_holding":
            actual = sim.held_objects()
            passed = (len(actual) == 0)
        elif ptype == "holding":
            exp_obj = pred["object"]
            actual = sim.held_objects()
            passed = sim.is_holding(exp_obj)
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
        "scene": "home_apartment_v3_g1_inspire",
        "robot_pose": init_snap["robot_pose"],
        "held_object": init_snap["held_object"],
        "held_right": init_snap["held_right"],
        "held_left": init_snap["held_left"],
        "held_bimanual": init_snap["held_bimanual"],
        "partial_obs": init_snap["partial_obs"],
        "unexplored_closed_containers": init_snap["unexplored_closed_containers"],
        "objects_receptacles_appliances": init_snap["items"],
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

        arg_preview = next(iter(tool_args.values()), "")
        sim._sync_hud(step=f"{step}/{max_steps}", tool=f"{tool_name}({arg_preview})")
        result = execute_tool(sim, tool_name, tool_args)
        duration = round(time.time() - t0, 2)
        sim._sync_hud(
            step=f"{step}/{max_steps}",
            tool=f"{tool_name}({arg_preview})",
            status=("OK" if result.get("success") else str(result.get("error") or "ERR")),
        )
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
        "config": {
            "error_detail": bool(error_detail),
            "max_tool_retries": int(max_tool_retries),
            "partial_obs": bool(sim.partial_obs),
        },
        "ground_truth": gt,
        "robot_stable": sim.is_stable(),
        "log": log,
    }
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(run_log, f, ensure_ascii=False, indent=2)
    return run_log
