#!/usr/bin/env python
"""agent/agent_loop.py — V4 大模型 Agent 主循环、12 工具分发、三层记忆压缩、/goal 审计与多维物理谓词判定。"""
from __future__ import annotations

import importlib
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from agent.llm_client import create_llm_client
from agent.memory import (
    GoalAuditor,
    PersistentHomeMemory,
    RollingContextCompactor,
    WorkingBlackboard,
)
from agent.tools_schema import TOOL_EXPORTS, anthropic_tools
from sim.g1_sim import G1HomeSim
from skills.home_skills import list_objects

SYSTEM_PROMPT = """\
你是在 MuJoCo 六区全真居家套间（厨房 Kitchen / 餐厅 DiningRoom / 客厅 LivingRoom / 主卧 Bedroom / 书房 Study / 玄关 Entryway）仿真环境中控制宇树 G1（29-DoF + 双侧 Inspire DFQ 五指灵巧手）人形机器人的智能 Agent。

核心物理与人体工学原则:
1. 【人体工学就近选手，拒绝僵化右手】list_objects 与 get_object_info 会返回 relative_side、left_hand_dist_m、right_hand_dist_m 和 recommended_hand。单手抓取轻小件时，优先按 recommended_hand（或 hand="auto"）选最近最顺手一侧；右满左空时可双臂并行各拿一件轻小物一次送达；若某手正持物需换另一手放入紧邻台面，可调用 transfer_hand(from_hand, to_hand) 在身前空中安全交接。
2. 【人体工学门向规则】open_container / close_container 传 hand="auto" 会遵循门向：
   - 右铰链向右摆门（如 Fridge、西->东打开 BedroomDoor）-> 左手拉开 / 右手推关；
   - 左铰链向左摆门（如 Microwave、Wardrobe）-> 右手拉开 / 左手推关；
   - 下拉门 Oven / 抽屉 Drawer & NightstandDrawer -> 按近侧平滑拉推。
3. 【多物体托盘组合搬运】Tray（可随动托盘）既可作承载体 put_down("Tray") 放入 2 件轻小物品（如 SandwichBread + GlassCup），再调用 pickup("Tray") 双手端起一次性平稳送往远房间（如客厅 CoffeeTable）。Pot / Basket / Tray 均需双手空闲端持。
4. 【卧室门通行与局部可观测恢复】
   - 前往 Bedroom（Nightstand / NightstandDrawer / Wardrobe / BedroomLamp）若 BedroomDoor 关闭，navigate_to 会返回 DOOR_CLOSED_ON_PATH：先 navigate_to("BedroomDoor") -> open_container("BedroomDoor")，再导航进入主卧；离开卧室如任务要求可顺手 close_container("BedroomDoor")。
   - 若 partial_obs=true 且遇到 NOT_VISIBLE，对照 unexplored_closed_containers 依次打开搜寻（打开后会返回 revealed_objects）。
   - 环境可能中途变化！如怀疑目标被移动或进行长任务巡检，可调用 inspect_view() 用头部相机核查实时视场与房间遮挡情况。
5. 【自主长任务 /goal 规则与地面深蹲拾回】复杂多步任务或工作记忆中含环境变化告警时，应主动使用 update_plan(goal_summary, subtasks) 维护子目标进度清单，边观察边执行并及时更新 status="done"；若任何物体位于地面 (location="Floor") 或工作记忆出现“意外坠地告警”，pickup 会自动双足深蹲将其拾起并放回原台面；结束前务必确认无遗留手头物体、无意外跌落地面物体、危险容器门（Fridge/Oven/Microwave）及水龙头（Faucet）均已安全关闭（除非指令明确要求保持开启）。

可用工具（12 个）:
- list_objects(room_filter=None) / get_object_info(object_name) / inspect_view(include_image=False)
- navigate_to(target_name, hand="auto")
- open_container(container_name, hand="auto") / close_container(container_name, hand="auto")
- pickup(object_name, hand="auto") / put_down(receptacle_name, hand="auto", object_name=None) / drop(hand="auto")
- toggle_appliance(appliance_name, state="on", hand="auto")
- transfer_hand(from_hand="auto", to_hand="auto")
- update_plan(goal_summary, subtasks)

标准英文名称:
- 轻小物体(单手): 'GlassCup', 'Jar', 'Kettle', 'HoneyBottle', 'Juice', 'FruitBowl', 'Pitcher', 'Plant', 'SandwichBread', 'SoapDispenser', 'Tupperware'
- 大件/托盘(必须双手): 'Pot', 'Basket', 'Tray'
- 承载体/容器/房门: 'KitchenCounter', 'SinkCounter', 'Dishwasher', 'Stove', 'DiningTable', 'SideCabinet', 'CoffeeTable', 'TVStand', 'Nightstand', 'StudyDesk', 'EntryConsole', 'Tray', 'Microwave', 'Fridge', 'Drawer', 'Oven', 'BedroomDoor', 'NightstandDrawer', 'Wardrobe'
- 可交互电器/水龙头: 'CoffeeMachine', 'Toaster', 'Stove', 'Faucet', 'Dishwasher', 'LivingLamp', 'BedroomLamp', 'DeskLamp'

规则: 每次调用一个工具（必须使用标准英文名）；切勿重复盲试同一失败参数；全部要求与安全检查完成后输出简短中文总结。
"""


def execute_tool(
    sim: G1HomeSim,
    name: str,
    args: Dict[str, Any],
    blackboard: Optional[WorkingBlackboard] = None,
) -> Dict[str, Any]:
    """按 TOOL_EXPORTS 分发并执行 12 个 V4 技能。"""
    if name not in TOOL_EXPORTS:
        return {"success": False, "error": "UNKNOWN_TOOL", "error_detail": f"未知工具 '{name}'"}
    mod_name, fn_name = TOOL_EXPORTS[name]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    args = args or {}

    try:
        if name == "list_objects":
            return fn(sim, room_filter=args.get("room_filter"))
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
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"))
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
            return fn(sim, str(val), state=args.get("state", "on"), hand=str(args.get("hand") or "auto"))
        if name == "transfer_hand":
            return fn(
                sim,
                from_hand=str(args.get("from_hand") or "auto"),
                to_hand=str(args.get("to_hand") or "auto"),
            )
        if name == "inspect_view":
            return fn(sim, include_image=bool(args.get("include_image", False)))
        if name == "update_plan":
            return fn(
                sim,
                goal_summary=str(args.get("goal_summary") or ""),
                subtasks=list(args.get("subtasks") or []),
                blackboard=blackboard,
            )
    except Exception as e:
        return {"success": False, "error": "EXEC_EXCEPTION", "error_detail": f"{type(e).__name__}: {e}"}

    return {"success": False, "error": "UNMAPPED_TOOL", "error_detail": f"未映射的工具 '{name}'"}


def evaluate_predicates(sim: G1HomeSim, predicates: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """基于 MuJoCo 引擎真实物理状态的任务完成判据核验（含多房间 / 托盘 / 垂直度 / 安全闭门关水）。"""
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
        elif ptype == "on_tray":
            obj = pred["object"]
            tray_items = sim.objects_on_tray()
            actual = tray_items
            passed = (obj in tray_items)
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
        elif ptype == "held_by_hand":
            exp_obj = pred["object"]
            exp_hand = pred["hand"]
            actual = sim.hand_holding(exp_obj)
            passed = (actual == exp_hand)
        elif ptype == "in_room":
            exp_room = pred["room"]
            actual = sim.current_room()
            passed = (actual == exp_room)
        elif ptype == "object_upright":
            obj = pred["object"]
            bid = sim.m.body(sim.meta["objects"][obj]["body"]).id
            r_mat = sim.d.xmat[bid].reshape(3, 3)
            tilt = float(math.degrees(math.acos(np.clip(float(r_mat[2, 2]), -1.0, 1.0))))
            actual = round(tilt, 2)
            passed = tilt <= float(pred.get("max_tilt_deg", 15.0))
        elif ptype == "all_safe_closed":
            open_danger = [
                c for c in ("Fridge", "Oven", "Microwave")
                if c in sim.meta["receptacles"] and sim.is_container_open(c)
            ]
            faucet_on = bool(sim.is_appliance_on("Faucet"))
            actual = {"open_danger_containers": open_danger, "faucet_on": faucet_on}
            passed = (len(open_danger) == 0) and (not faucet_on)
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


def _apply_perturbation_event(sim: G1HomeSim, hook: Any, step: int) -> Optional[str]:
    if callable(hook):
        res = hook(step, sim)
        return str(res or f"custom_hook@step{step}")
    if not isinstance(hook, dict):
        return None
    act = hook.get("action")
    if act == "relocate_object":
        if sim.relocate_object(hook["object"], hook["receptacle"], slot_idx=int(hook.get("slot_idx", 0))):
            return f"relocate_object({hook['object']}->{hook['receptacle']})"
    elif act == "set_container_state":
        if sim.set_container_state(hook["container"], bool(hook.get("is_open", True))):
            return f"set_container_state({hook['container']}={bool(hook.get('is_open', True))})"
    elif act == "set_appliance_state":
        if sim.set_appliance_state(hook["appliance"], bool(hook.get("is_on", True))):
            return f"set_appliance_state({hook['appliance']}={bool(hook.get('is_on', True))})"
    elif act == "set_obstacle":
        sim.set_obstacle(hook.get("pos"))
        return f"set_obstacle({hook.get('pos')})"
    elif act == "drop_to_floor":
        if sim.drop_object_to_floor(
            hook["object"],
            xy_pos=hook.get("xy_pos"),
            sideways=bool(hook.get("sideways", True)),
        ):
            return f"drop_to_floor({hook['object']})"
    return None


def _short_reason(text: str, max_len: int = 86) -> str:
    if not text:
        return ""
    one = " ".join(text.strip().split())
    return one if len(one) <= max_len else (one[: max_len - 3].rstrip() + "...")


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
    # --- V4 新增参数（默认完全向后兼容 V3 调用方） ---
    mode: str = "react",
    memory_enabled: bool = True,
    compactor_mode: str = "layered",
    compactor_trigger_turns: int = 8,
    compactor_keep_recent: int = 4,
    auditor_enabled: Optional[bool] = None,
    max_audits: int = 2,
    persistent_memory: Optional[PersistentHomeMemory] = None,
    perturbation_hooks: Optional[List[Any]] = None,
    force_fixed_right: bool = False,
    sim_clock_label: Optional[str] = None,
    routine_name: Optional[str] = None,
) -> Dict[str, Any]:
    """执行一条自然语言指令的完整 V4 LLM Agent 循环。"""
    if llm_client is None:
        llm_client = create_llm_client(provider=provider, model=model)

    mode = mode if mode in ("react", "goal") else "react"
    use_auditor = (mode == "goal") if auditor_enabled is None else bool(auditor_enabled)
    eff_comp_mode = compactor_mode if memory_enabled else ("truncate" if compactor_mode == "truncate" else "none")

    blackboard = WorkingBlackboard(instruction=instruction)
    blackboard.init_from_sim(sim, instruction)
    compactor = RollingContextCompactor(
        mode=eff_comp_mode,
        trigger_turns=compactor_trigger_turns,
        keep_recent=compactor_keep_recent,
    )
    auditor = GoalAuditor(max_rejections=max_audits)

    prev_fixed_right = bool(sim.force_fixed_right)
    sim.force_fixed_right = bool(force_fixed_right)

    init_snap = list_objects(sim)
    init_ctx: Dict[str, Any] = {
        "scene": "home_apartment_v4_6zone_g1_inspire",
        "mode": mode,
        "current_room": init_snap["current_room"],
        "available_rooms": init_snap["available_rooms"],
        "robot_pose": init_snap["robot_pose"],
        "held_object": init_snap["held_object"],
        "held_right": init_snap["held_right"],
        "held_left": init_snap["held_left"],
        "held_bimanual": init_snap["held_bimanual"],
        "tray_passengers": init_snap["tray_passengers"],
        "partial_obs": init_snap["partial_obs"],
        "unexplored_closed_containers": init_snap["unexplored_closed_containers"],
        "closed_room_doors": init_snap["closed_room_doors"],
        "objects_receptacles_appliances": init_snap["items"],
    }
    if sim_clock_label:
        init_ctx["sim_clock"] = sim_clock_label

    mem_prefix = ""
    if memory_enabled and persistent_memory is not None:
        mem_prefix = persistent_memory.retrieve_topk_context(instruction, k=5)

    init_user_parts = [f"任务指令 ({mode} 模式): {instruction}"]
    if mem_prefix:
        init_user_parts.append(mem_prefix)
    init_user_parts.append(f"当前场景初始状态:\n{json.dumps(init_ctx, ensure_ascii=False)}")

    messages: List[Dict[str, Any]] = [{"role": "user", "content": "\n\n".join(init_user_parts)}]
    tools = anthropic_tools()

    log: List[Dict[str, Any]] = []
    step = 0
    final_text = None
    audit_rejections = 0
    audit_history: List[Dict[str, Any]] = []
    perturbations_triggered: List[Dict[str, Any]] = []
    triggered_hook_ids: set = set()
    total_in_tok = 0
    total_out_tok = 0

    sim._sync_hud(room=sim.current_room(), plan=blackboard.hud_plan_summary() or instruction[:48], thought="")

    try:
        for step in range(1, max_steps + 1):
            t0 = time.time()
            call_messages = compactor.maybe_compact(messages, blackboard)
            try:
                resp = llm_client.call(SYSTEM_PROMPT, call_messages, tools)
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

            usage = resp.get("usage") or {}
            total_in_tok += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            total_out_tok += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)

            reasoning = (resp.get("text") or "").strip()
            tcs = resp.get("tool_calls") or []
            if not tcs:
                if use_auditor and audit_rejections < auditor.max_rejections:
                    aud = auditor.audit(sim, instruction, blackboard)
                    audit_history.append({"step": step, **aud})
                    if not aud["passed"]:
                        audit_rejections += 1
                        if verbose:
                            print(f"  [step {step}] AUDITOR REJECT (#{audit_rejections}): {aud['issues']}", flush=True)
                        messages = list(call_messages)
                        messages.append({
                            "role": "assistant",
                            "content": [{"type": "text", "text": reasoning or "任务已完成。"}],
                        })
                        messages.append({
                            "role": "user",
                            "content": [{"type": "text", "text": aud["nudge_message"]}],
                        })
                        log.append({
                            "step": step,
                            "llm_reasoning": reasoning,
                            "tool_name": None,
                            "tool_args": None,
                            "tool_result": None,
                            "audit_rejected": aud["issues"],
                            "llm_usage": usage or None,
                            "duration_s": round(time.time() - t0, 2),
                            "sim_t": round(sim.sim_t, 2),
                        })
                        continue

                final_text = reasoning
                log.append({
                    "step": step,
                    "llm_reasoning": reasoning,
                    "tool_name": None,
                    "tool_args": None,
                    "tool_result": None,
                    "llm_usage": usage or None,
                    "duration_s": round(time.time() - t0, 2),
                    "sim_t": round(sim.sim_t, 2),
                })
                if verbose:
                    print(f"  [step {step}] DONE: {final_text[:120]}", flush=True)
                break

            tc = tcs[0]
            tool_name = tc["name"]
            tool_args = tc.get("input") or {}
            messages = list(call_messages)
            messages.append({
                "role": "assistant",
                "content": ([{"type": "text", "text": reasoning}] if reasoning else [])
                + [{"type": "tool_use", "id": tc["id"], "name": tool_name, "input": tool_args}],
            })

            arg_preview = next(iter(tool_args.values()), "")
            sim._sync_hud(
                step=f"{step}/{max_steps}",
                tool=f"{tool_name}({arg_preview})",
                thought=_short_reason(reasoning),
            )
            raw_result = execute_tool(sim, tool_name, tool_args, blackboard=blackboard)
            image_b64 = raw_result.pop("_image_b64", None) if isinstance(raw_result, dict) else None
            result = raw_result
            duration = round(time.time() - t0, 2)

            if memory_enabled:
                blackboard.update_from_tool_step(step, tool_name, tool_args, result, sim)

            sim._sync_hud(
                step=f"{step}/{max_steps}",
                tool=f"{tool_name}({arg_preview})",
                status=("OK" if result.get("success") else str(result.get("error") or "ERR")),
                room=sim.current_room(),
                plan=blackboard.hud_plan_summary() or None,
            )

            # 触发配置的中途动态世界扰动钩子
            if perturbation_hooks:
                for idx_h, hk in enumerate(perturbation_hooks):
                    if idx_h in triggered_hook_ids:
                        continue
                    after_s = int(hk.get("after_step", -1)) if isinstance(hk, dict) else -1
                    if (isinstance(hk, dict) and step == after_s) or callable(hk):
                        desc = _apply_perturbation_event(sim, hk, step)
                        if desc:
                            triggered_hook_ids.add(idx_h)
                            perturbations_triggered.append({"step": step, "event": desc})
                            if verbose:
                                print(f"  [step {step}] PERTURBATION -> {desc}", flush=True)

            entry = {
                "step": step,
                "llm_reasoning": reasoning,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "tool_result": result,
                "llm_usage": usage or None,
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

            res_text = json.dumps(fed_result, ensure_ascii=False, default=str)
            if memory_enabled and (mode == "goal" or eff_comp_mode == "layered"):
                res_text = f"{res_text}\n\n{blackboard.render_recitation()}"

            if image_b64 and getattr(llm_client, "supports_vision", False):
                tr_content: Any = [
                    {"type": "text", "text": res_text},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                ]
            else:
                tr_content = res_text

            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": tr_content,
                }],
            })
        else:
            final_text = "(达到最大步数上限)"
    finally:
        sim.force_fixed_right = prev_fixed_right

    gt = evaluate_predicates(sim, predicates) if predicates is not None else None
    motion_metrics = sim.get_motion_metrics()
    run_log: Dict[str, Any] = {
        "instruction": instruction,
        "mode": mode,
        "model": getattr(llm_client, "model", model or "unknown"),
        "steps": step,
        "tool_calls_count": sum(1 for x in log if x.get("tool_name")),
        "final_text": final_text,
        "config": {
            "mode": mode,
            "error_detail": bool(error_detail),
            "max_tool_retries": int(max_tool_retries),
            "partial_obs": bool(sim.partial_obs),
            "memory_enabled": bool(memory_enabled),
            "compactor_mode": eff_comp_mode,
            "auditor_enabled": bool(use_auditor),
            "force_fixed_right": bool(force_fixed_right),
        },
        "ground_truth": gt,
        "robot_stable": sim.is_stable(),
        "motion_metrics": motion_metrics,
        "token_usage": {
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "total_tokens": total_in_tok + total_out_tok,
        },
        "memory_stats": {
            "compactor": compactor.stats(),
            "blackboard": blackboard.to_dict(),
        },
        "audit_stats": {
            "enabled": bool(use_auditor),
            "rejections": audit_rejections,
            "history": audit_history,
        },
        "perturbations_triggered": perturbations_triggered,
        "log": log,
    }

    if memory_enabled and persistent_memory is not None:
        persistent_memory.record_episode(
            routine_name=routine_name or ("goal_task" if mode == "goal" else "react_task"),
            instruction=instruction,
            sim_clock=sim_clock_label,
            blackboard=blackboard,
            run_summary=run_log,
        )

    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(run_log, f, ensure_ascii=False, indent=2)
    return run_log
