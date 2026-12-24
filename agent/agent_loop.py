#!/usr/bin/env python
"""agent/agent_loop.py — V5.3 大模型 Agent 主循环、13 工具分发、感知-执行契约解耦、三层记忆压缩、/goal 审计与多维物理谓词判定。"""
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

可用工具（13 个）:
- list_objects(room_filter=None) / get_object_info(object_name) / inspect_view(include_image=False) / scan_view(mode="pan")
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

SYSTEM_PROMPT_VISION = SYSTEM_PROMPT + """
【V5 真视觉感知闭环模式 (RGB-D + 本地 3D 检测 + Agnes VLM)】
- 开局你 **不知道** 任何可移动物体的位置，且容器门 `is_open` 与电器开关 `is_on` 初始均为 `"unknown"`！list_objects 仅返回已观测到的物体、静态家具先验与已观测信念；请先通过 `scan_view` / `inspect_view(include_image=True)` 亲自看图确认门是否敞开、指示灯是否亮起后再决定开关操作。
- 【先看再拿】需要寻找物体时，先导航到可能区域并调用 `scan_view(mode='pan')` 左右转动腰部扫视建图；排查地面掉落物时调用 `scan_view(mode='look_down')` 低头俯视地面；需核验门/灯/箱内状态时调用 `inspect_view(include_image=True)`。
- 【SoM 标注图阅读与 VLM 类别纠偏】工具返回的彩色编号框标注图 `[k] Label 1.50m` 与全局单调递增编号 `som_id` 一一对应，结合真实画面核验物体类别、是否掉地、容器门内是否真有目标、电器指示灯是否亮起。检测器偶尔会将外观相近的物体标错类别（例如把某黄色饮品瓶误标成蜂蜜瓶）。你必须亲自观察 SoM 标注图：若图上编号 `[k]` 的物体就是目标，直接传 `som_id=k` 调用 `pickup(object_name=..., som_id=k)` 或 `navigate_to(target_name=..., som_id=k)`，系统会用 `[k]` 的精确 RGB-D 3D 坐标执行动作！
- 【诚实物理误差恢复】pickup 前系统会自动用近距 RGB-D 复核 3D 坐标（地面物体会自动短时低头精瞄）；若返回 `NOT_OBSERVED_YET`，请先扫视或打开关闭容器；若返回 `OUT_OF_REACH` 或抓空，请观察附带图像重新 `scan_view` 或调整站位后再试。若对同一物体连续 2 次 pickup 均报 `OUT_OF_REACH`，说明该条目可能是误检幻觉，立即放弃该伪目标并转去处理其余异常，切勿反复重试。
- 【四维物体状态与自主整理巡检】`list_objects`、`get_object_info` 与 `scan_view` 会返回每个已观测物体的 `pose_state`（upright/fallen_on_floor/tipped_over/inside_container/held）、`expected_home`（常识合理归属位）、`location_status`（normal/misplaced/anomaly_floor）及 `detected_anomalies`。执行巡检或整理任务时，请先扫视并结合生活常识按 **P0 安全隐患（未关的冰箱/微波炉/烤箱/水龙头）> P1 地面跌落（防绊倒捡回台面）> P2 错放归位（如易腐冷饮归回冰箱、餐具归回台面）** 优先级制定 `update_plan` 并逐项闭环。
- 【V5.3 快慢双系统（System 1 持续监控 + System 2 异常唤醒）】移动/转头期间本地视觉模型 + RGB-D 全程持续监控视野。若在安全节点收到 `system1_anomaly_alerts`（如 `FLOOR_ANOMALY_GEO` 或 `MISPLACED_ANOMALY_GEO`）及随附的 `[k]` SoM 异常抓拍图：YOLO 对侧躺俯视的地面物体可能标错类别（例如把掉落的红水壶标成 `SoapDispenser`），你必须**以图为准**判断真实物体名，然后直接传 `som_id=k` 调用 `navigate_to` / `pickup`（系统会自动绑定精确 3D 掩码坐标并清除旧误标）；用 `som_id=k` 调用 `navigate_to(obj, som_id=k)` 抵达目标点后，若返回 `target_3d_locked=true`，直接调用 `pickup(obj)` 抓握即可（无需再多做 `scan_view`）；若确认为背景误检则忽略即可。执行整理巡检时，在离开出生点前进前应先调用 `scan_view(mode='look_down')` 低头检查过道地面，避免从脚边掉落物旁走过。常见物体外观速查（仅用于看图纠偏误标）：红黑锥形水壶=Kettle、紫白按压泵瓶=SoapDispenser、黄色果汁瓶=Juice、白色竖纹杯=GlassCup、透明棕棒罐=Jar、棕色蜂蜜瓶=HoneyBottle、木碗水果=FruitBowl、黑大理石托盘=Tray、银色大汤锅=Pot。容器操作顺序：若视觉确认冰箱门本就开着且巡检可能发现需放回冰箱的错放饮品或食材，可先完成目标区域扫视并把物品放回冰箱后再一次性关门，避免反复开关；若冰箱已关且手持物品，请先放回附近台面(`KitchenCounter`)空手拉门，切勿原地丢地上(`drop`)。
"""


def execute_tool(
    sim: G1HomeSim,
    name: str,
    args: Dict[str, Any],
    blackboard: Optional[WorkingBlackboard] = None,
) -> Dict[str, Any]:
    """按 TOOL_EXPORTS 分发并执行 13 个 V5.3 技能。"""
    if name not in TOOL_EXPORTS:
        return {"success": False, "error": "UNKNOWN_TOOL", "error_detail": f"未知工具 '{name}'"}
    mod_name, fn_name = TOOL_EXPORTS[name]
    fn = getattr(importlib.import_module(mod_name), fn_name)
    args = args or {}

    try:
        if name == "list_objects":
            return fn(sim, room_filter=args.get("room_filter"), blackboard=blackboard)
        if name == "drop":
            return fn(sim, hand=str(args.get("hand") or "auto"))
        if name == "get_object_info":
            val = args.get("object_name") or args.get("target_name") or args.get("appliance_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val), blackboard=blackboard)
        if name == "navigate_to":
            val = args.get("target_name") or args.get("object_name") or args.get("container_name") or args.get("appliance_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 target_name"}
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"), som_id=args.get("som_id"))
        if name in ("open_container", "close_container"):
            val = args.get("container_name") or args.get("target_name") or args.get("object_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 container_name"}
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"))
        if name == "pickup":
            val = args.get("object_name") or args.get("target_name")
            if not val:
                return {"success": False, "error": "BAD_ARGS", "error_detail": "缺少参数 object_name"}
            return fn(sim, str(val), hand=str(args.get("hand") or "auto"), som_id=args.get("som_id"))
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
            return fn(sim, include_image=bool(args.get("include_image", getattr(sim, "perception_mode", "oracle") == "vision")))
        if name == "scan_view":
            return fn(sim, mode=str(args.get("mode") or "pan"))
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
    # --- V5 视觉感知模式参数（默认 oracle 完全向后兼容 V4.2） ---
    perception_mode: str = "oracle",
    vision_backend: str = "grounding_dino",
    continuous_vision: Optional[bool] = None,
) -> Dict[str, Any]:
    """执行一条自然语言指令的完整 V4/V5 LLM Agent 循环。"""
    p_mode = str(perception_mode or "oracle")
    if p_mode not in ("oracle", "vision", "vision_no_vlm"):
        raise ValueError(f"不支持的 perception_mode: {p_mode}")
    sim.perception_mode = p_mode

    eff_continuous = False
    if p_mode != "oracle":
        eff_continuous = (
            (p_mode == "vision" and vision_backend in ("yoloe_seg", "hybrid"))
            if continuous_vision is None
            else bool(continuous_vision)
        )
        from vision.vision_map import VisionPipeline
        if sim.vision_pipeline is None or getattr(sim.vision_pipeline.detector, "backend", None) != vision_backend:
            if sim.vision_pipeline is not None and hasattr(sim.vision_pipeline, "close"):
                sim.vision_pipeline.close()
            VisionPipeline(sim, backend=vision_backend, continuous_monitor=eff_continuous)
        elif hasattr(sim.vision_pipeline, "set_continuous_monitor"):
            sim.vision_pipeline.set_continuous_monitor(eff_continuous)
        if hasattr(sim.vision_pipeline, "reset_monitor"):
            sim.vision_pipeline.reset_monitor()
        if sim.vision_map is not None:
            sim.vision_map.reset()
            if hasattr(sim.vision_map, "attach_home_memory"):
                sim.vision_map.attach_home_memory(persistent_memory)
        if hasattr(sim, "_sync_recorder_live_vision"):
            sim._sync_recorder_live_vision()
        if sim.recorder is not None and hasattr(sim.recorder, "set_vision_overlay"):
            sim.recorder.set_vision_overlay([], vision_badge=sim._vision_badge())

    if llm_client is None:
        if p_mode == "vision":
            # 实测 Agnes /v1/messages 图片网关存在兼容 Bug，视觉模式默认走 OpenAI /v1/chat/completions image_url
            eff_prov = "openai" if provider in ("anthropic", "openai") else provider
            eff_model = model or ("agnes-2.5-flash" if provider == "anthropic" else None)
            llm_client = create_llm_client(provider=eff_prov, model=eff_model, supports_vision=True)
        elif p_mode == "vision_no_vlm":
            llm_client = create_llm_client(provider=provider, model=model, supports_vision=False)
        else:
            llm_client = create_llm_client(provider=provider, model=model)
    elif p_mode == "vision_no_vlm" and hasattr(llm_client, "supports_vision"):
        llm_client.supports_vision = False

    mode = mode if mode in ("react", "goal") else "react"
    use_auditor = (mode == "goal") if auditor_enabled is None else bool(auditor_enabled)
    eff_comp_mode = compactor_mode if memory_enabled else ("truncate" if compactor_mode == "truncate" else "none")

    blackboard = WorkingBlackboard(instruction=instruction)
    blackboard.init_from_sim(sim, instruction)
    sim._active_blackboard = blackboard
    compactor = RollingContextCompactor(
        mode=eff_comp_mode,
        trigger_turns=compactor_trigger_turns,
        keep_recent=compactor_keep_recent,
    )
    auditor = GoalAuditor(max_rejections=max_audits)

    prev_fixed_right = bool(sim.force_fixed_right)
    sim.force_fixed_right = bool(force_fixed_right)

    init_image_b64: Optional[str] = None
    if p_mode != "oracle" and sim.vision_pipeline is not None:
        init_vis = sim.vision_pipeline.perceive_current_view(step=0, annotate=(p_mode == "vision"))
        init_image_b64 = init_vis.get("som_image_b64") if p_mode == "vision" else None
        init_snap = list_objects(sim, blackboard=blackboard)
        init_ctx: Dict[str, Any] = {
            "scene": "home_apartment_v5_6zone_rgbd_vision",
            "mode": mode,
            "perception_mode": p_mode,
            "current_room": init_snap["current_room"],
            "available_rooms": init_snap["available_rooms"],
            "robot_pose": init_snap["robot_pose"],
            "held_object": init_snap["held_object"],
            "held_right": init_snap["held_right"],
            "held_left": init_snap["held_left"],
            "held_bimanual": init_snap["held_bimanual"],
            "initial_head_cam_detections": init_vis["detections"],
            "static_furniture_and_appliances": [it for it in init_snap["items"] if it["kind"] != "object"],
            "note": "可移动物体初始位置未知，请基于当前首帧视野或主动调用 scan_view/open_container 建图后操作。",
        }
    else:
        init_snap = list_objects(sim)
        init_ctx = {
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
    init_text = "\n\n".join(init_user_parts)
    if init_image_b64 and getattr(llm_client, "supports_vision", False):
        if sim.vision_map is not None:
            sim.vision_map._eval_vlm_images_sent += 1
        messages: List[Dict[str, Any]] = [{
            "role": "user",
            "content": [
                {"type": "text", "text": init_text},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": init_image_b64}},
            ],
        }]
    else:
        messages = [{"role": "user", "content": init_text}]
    active_sys_prompt = SYSTEM_PROMPT_VISION if p_mode != "oracle" else SYSTEM_PROMPT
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
    total_img_tok = 0

    sim._sync_hud(room=sim.current_room(), plan=blackboard.hud_plan_summary() or instruction[:48], thought="")

    try:
        for step in range(1, max_steps + 1):
            t0 = time.time()
            call_messages = compactor.maybe_compact(messages, blackboard)
            try:
                resp = llm_client.call(active_sys_prompt, call_messages, tools)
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
            total_img_tok += int(usage.get("image_tokens") or 0)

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
                        nudge_text = aud["nudge_message"]
                        aud_img_b64 = None
                        if p_mode != "oracle" and sim.vision_pipeline is not None and hasattr(sim.vision_pipeline, "pop_next_alert"):
                            aud_al = sim.vision_pipeline.pop_next_alert(allow_p2=True)
                            if aud_al is not None:
                                blackboard.add_system1_alert(aud_al)
                                nudge_text = (
                                    f"{nudge_text}\n\n"
                                    f"[待核实 System 1 异常抓拍] [som_id={aud_al.get('som_id')}] "
                                    f"{aud_al.get('reason', '')}"
                                )
                                if aud_al.get("detections_3d") is not None and sim.vision_map is not None:
                                    sim.vision_map.set_last_som(aud_al["detections_3d"])
                                aud_img_b64 = aud_al.get("som_image_b64")
                        messages = list(call_messages)
                        messages.append({
                            "role": "assistant",
                            "content": [{"type": "text", "text": reasoning or "任务已完成。"}],
                        })
                        if aud_img_b64 and getattr(llm_client, "supports_vision", False):
                            if sim.vision_map is not None:
                                sim.vision_map._eval_vlm_images_sent += 1
                            nudge_content: Any = [
                                {"type": "text", "text": nudge_text},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": aud_img_b64}},
                            ]
                        else:
                            nudge_content = [{"type": "text", "text": nudge_text}]
                        messages.append({
                            "role": "user",
                            "content": nudge_content,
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

            # V5.3 安全中断点：显式 som_frame_source 仲裁，单节点最多下发 1 条带图告警（全局单调 som_id 杜绝错帧撞车）
            if p_mode != "oracle" and sim.vision_pipeline is not None:
                top_al = None
                if hasattr(sim.vision_pipeline, "pop_next_alert"):
                    top_al = sim.vision_pipeline.pop_next_alert(allow_p2=(image_b64 is None))
                elif hasattr(sim.vision_pipeline, "pop_pending_alerts"):
                    _als = sim.vision_pipeline.pop_pending_alerts()
                    top_al = _als[0] if _als else None
                if top_al is not None:
                    compact_al = {k: v for k, v in top_al.items() if k not in ("som_image_b64", "detections_3d")}
                    if isinstance(result, dict):
                        result["system1_anomaly_alerts"] = [compact_al]
                    blackboard.add_system1_alert(top_al)
                    if top_al.get("som_image_b64"):
                        image_b64 = top_al["som_image_b64"]
                        if isinstance(result, dict):
                            result["som_frame_source"] = "system1_alert"
                            if result.get("views") or result.get("detections"):
                                result["tool_som_note"] = "当前附图已切换为最高优先级的 System 1 异常抓拍图，请以 system1_anomaly_alerts 中的全局 som_id 为准"
                        if sim.vision_map is not None and top_al.get("detections_3d") is not None:
                            sim.vision_map.set_last_som(top_al["detections_3d"])
                    if verbose:
                        print(
                            f"  [step {step}] SYS1 ALERT -> [{compact_al['type']}:{compact_al.get('yolo_label')} som_id={compact_al.get('som_id')}]",
                            flush=True,
                        )

            # pickup OUT_OF_REACH 恢复：VLM 重绑定目标立刻解绑释放被压制真实物体；累计 >=2 次加入否决冷却表
            if (
                p_mode != "oracle"
                and tool_name == "pickup"
                and isinstance(result, dict)
                and result.get("error") == "OUT_OF_REACH"
                and sim.vision_pipeline is not None
                and sim.vision_map is not None
            ):
                bad_obj = str(tool_args.get("object_name") or tool_args.get("target_name") or "")
                oor_cnt = 1 + sum(
                    1
                    for item in log
                    if item.get("tool_name") == "pickup"
                    and str((item.get("tool_args") or {}).get("object_name") or (item.get("tool_args") or {}).get("target_name") or "") == bad_obj
                    and isinstance(item.get("tool_result"), dict)
                    and item["tool_result"].get("error") == "OUT_OF_REACH"
                )
                bad_ent = sim.vision_map.get_entry(bad_obj, allow_stale=True) if bad_obj else None
                if bad_ent is not None and (bad_ent.get("vlm_rebound_from") or bad_ent.get("vlm_confirmed")):
                    sim.vision_map.invalidate_object(bad_obj, clear_lock=True)
                    blackboard.clear_alerts_for(
                        obj_name=bad_obj,
                        track_id=bad_ent.get("track_id"),
                        pos=bad_ent.get("est_pos"),
                        radius=0.25,
                    )
                if bad_obj and oor_cnt >= 2 and bad_ent is not None:
                    if hasattr(sim.vision_pipeline, "add_veto_spot"):
                        sim.vision_pipeline.add_veto_spot(bad_ent["est_pos"], sim.sim_t, ttl_s=60.0)
                    sim.vision_map.invalidate_object(bad_obj, clear_lock=True)
                    blackboard.clear_alerts_for(
                        obj_name=bad_obj,
                        track_id=bad_ent.get("track_id"),
                        pos=bad_ent.get("est_pos"),
                        radius=0.25,
                    )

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
                    if "system1_anomaly_alerts" in result:
                        limit_payload["system1_anomaly_alerts"] = result["system1_anomaly_alerts"]
                    if "som_frame_source" in result:
                        limit_payload["som_frame_source"] = result["som_frame_source"]
                    fed_result = limit_payload

            res_text = json.dumps(fed_result, ensure_ascii=False, default=str)
            if memory_enabled and (mode == "goal" or eff_comp_mode == "layered"):
                res_text = f"{res_text}\n\n{blackboard.render_recitation()}"

            if image_b64 and getattr(llm_client, "supports_vision", False):
                if sim.vision_map is not None:
                    sim.vision_map._eval_vlm_images_sent += 1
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
        sim._active_blackboard = None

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
            "perception_mode": p_mode,
            "vision_backend": (vision_backend if p_mode != "oracle" else None),
            "continuous_vision": (bool(eff_continuous) if p_mode != "oracle" else False),
        },
        "ground_truth": gt,
        "robot_stable": sim.is_stable(),
        "motion_metrics": motion_metrics,
        "vision_metrics": (sim.vision_map.eval_metrics() if (p_mode != "oracle" and sim.vision_map is not None) else None),
        "token_usage": {
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "image_tokens": total_img_tok,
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
