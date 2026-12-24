#!/usr/bin/env python
"""agent/memory.py — V4 具身长任务三层记忆体系、滚动上下文压缩、跨日程持久化记忆与物理目标审计器。

借鉴 Claude Code / Codex / Manus 的上下文工程最佳实践，面向具身 MuJoCo 仿真场景定制：
1. Layer 1 — WorkingBlackboard（永不压缩工作记忆黑板 + Plan Recitation + 失败教训保留 + 世界变化告警）
2. Layer 2 — RollingContextCompactor（严格保持 tool_use/tool_result 边界对齐的确定性滚动摘要压缩）
3. Layer 3 — PersistentHomeMemory（跨 `/schedule` 定时例程持久化 JSON 家庭知识库与 Top-K 注入）
4. GoalAuditor — 无 GT 泄露的独立物理完工与居家安全不变量审计器
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sim.common import OUT
from sim.g1_sim import G1HomeSim
from sim.nav_planner import get_room_name

DEFAULT_ERGONOMIC_NOTES = [
    "右铰链向右外开容器(如 Fridge)或向右内摆房门(BedroomDoor西->东进入)优先用左手拉，推回关闭用右手。",
    "左铰链向左外开容器(如 Microwave/Wardrobe)优先用右手拉，推回关闭用左手。",
    "台面近侧物体按左右肩距离就近选用左/右手避免跨体动作；右满左空时可直接双臂并行端两件轻小物品。",
    "同时搬运多件小件物体往远房间(如 CoffeeTable)时，可先放上托盘 Tray 再双手平稳端送 Tray。",
]


def _extract_target(args: Dict[str, Any]) -> str:
    for k in ("target_name", "object_name", "container_name", "receptacle_name", "appliance_name", "goal_summary"):
        if args.get(k):
            return str(args[k])
    return ""


class WorkingBlackboard:
    """Layer 1: 永不被上下文压缩覆盖的具身工作记忆黑板。"""

    def __init__(self, instruction: str = ""):
        self.instruction: str = instruction
        self.goal_summary: str = ""
        self.subtasks: List[Dict[str, str]] = []
        self.spatial_belief: Dict[str, Dict[str, Any]] = {
            "objects": {},
            "containers": {},
            "appliances": {},
            "room_doors": {},
        }
        self.robot_state: Dict[str, Any] = {
            "current_room": "Unknown",
            "held_right": None,
            "held_left": None,
            "held_bimanual": None,
            "tray_passengers": [],
        }
        self.failure_lessons: List[str] = []
        self._lesson_keys: set = set()
        self._alerts_meta: List[Dict[str, Any]] = []
        self.world_change_alerts: List[str] = []
        self._seen_alerts: set = set()
        self.initial_receptacles: Dict[str, str] = {}
        self.intentionally_dropped: set = set()

    def _sync_alert_strings(self):
        self.world_change_alerts = [str(a["msg"]) for a in self._alerts_meta]

    def init_from_sim(self, sim: G1HomeSim, instruction: str):
        self.instruction = str(instruction)
        is_oracle = (getattr(sim, "perception_mode", "oracle") == "oracle")
        self.robot_state = {
            "current_room": sim.current_room(),
            "held_right": sim.held["right"],
            "held_left": sim.held["left"],
            "held_bimanual": sim.held_bimanual,
            "tray_passengers": (sim.objects_on_tray() if (is_oracle or sim.held_bimanual == "Tray") else []),
        }
        # 视觉模式下开局严禁读取任何可移动物体/容器开关真值，仅靠本体感觉与后续相机观测建图
        if not is_oracle:
            return
        for oname in sim.meta["objects"]:
            if not sim.is_object_visible(oname):
                continue
            pos = sim.object_pos(oname)
            loc_init = sim.infer_object_receptacle(oname)
            if loc_init:
                self.initial_receptacles[oname] = str(loc_init)
            self.spatial_belief["objects"][oname] = {
                "location": loc_init,
                "room": sim.current_room() if sim.is_holding(oname) else get_room_name(sim.meta, float(pos[0]), float(pos[1])),
            }
        for rname, rec in sim.meta["receptacles"].items():
            if not rec.get("openable"):
                continue
            info = {"is_open": sim.is_container_open(rname), "room": rec.get("room", "Unknown")}
            if rec.get("is_room_door"):
                self.spatial_belief["room_doors"][rname] = info
            else:
                self.spatial_belief["containers"][rname] = info
        for aname, app in sim.meta.get("appliances", {}).items():
            self.spatial_belief["appliances"][aname] = {
                "is_on": sim.is_appliance_on(aname),
                "room": app.get("room", "Unknown"),
            }

    def set_plan(self, goal_summary: str, subtasks: List[Dict[str, str]]):
        self.goal_summary = str(goal_summary or "")
        self.subtasks = [dict(st) for st in subtasks]

    def _clear_floor_alert(self, obj_name: str):
        self.clear_alerts_for(obj_name=obj_name)

    def clear_alerts_for(
        self,
        obj_name: Optional[str] = None,
        som_id: Optional[int] = None,
        track_id: Optional[str] = None,
        pos: Optional[Any] = None,
        radius: float = 0.25,
    ) -> int:
        """按物体名、全局 som_id、track_id 或 3D 半径精确清除黑板告警（同步清理 _seen_alerts 防泄漏）。"""
        p_arr = np.asarray(pos, dtype=float) if pos is not None else None
        kept: List[Dict[str, Any]] = []
        removed = 0
        for a in self._alerts_meta:
            match = False
            if obj_name and a.get("kind") in ("floor", "sys1", "misplaced") and a.get("object") == obj_name:
                match = True
            if (not match) and som_id is not None and a.get("som_id") is not None:
                try:
                    if int(a["som_id"]) == int(som_id):
                        match = True
                except Exception:
                    pass
            if (not match) and track_id and a.get("track_id") and str(a["track_id"]) == str(track_id):
                match = True
            if (not match) and p_arr is not None and a.get("pos") is not None:
                try:
                    if float(np.linalg.norm(p_arr - np.asarray(a["pos"], dtype=float))) <= float(radius):
                        match = True
                except Exception:
                    pass
            if match:
                self._seen_alerts.discard(a["key"])
                removed += 1
            else:
                kept.append(a)
        if removed:
            self._alerts_meta = kept
            self._sync_alert_strings()
        return removed

    def detect_floor_anomalies(self, sim: G1HomeSim, require_same_room: bool = False) -> List[Dict[str, str]]:
        """检测非主动放下且原属台面/容器的可见物体是否意外掉落至地面 (Floor)。"""
        anomalies: List[Dict[str, str]] = []
        cur_room = sim.current_room()
        if getattr(sim, "perception_mode", "oracle") != "oracle":
            vmap = getattr(sim, "vision_map", None)
            if vmap is None:
                return anomalies
            for oname, entry in vmap.objects.items():
                if oname in self.intentionally_dropped or sim.is_holding(oname) or entry.get("stale"):
                    continue
                if entry.get("est_receptacle") != "Floor":
                    continue
                rm = str(entry.get("est_room") or cur_room)
                if require_same_room and rm != cur_room:
                    continue
                orig_rec = self.initial_receptacles.get(oname) or "台面"
                anomalies.append({"object": oname, "orig_receptacle": orig_rec, "room": rm})
            return anomalies
        for oname in sim.meta["objects"]:
            if oname in self.intentionally_dropped or sim.is_holding(oname) or not sim.is_object_visible(oname):
                continue
            orig_rec = self.initial_receptacles.get(oname)
            if not orig_rec or orig_rec == "Floor":
                continue
            live_loc = sim.infer_object_receptacle(oname)
            if live_loc != "Floor":
                continue
            pos = sim.object_pos(oname)
            rm = get_room_name(sim.meta, float(pos[0]), float(pos[1]))
            if require_same_room and rm != cur_room:
                continue
            anomalies.append({"object": oname, "orig_receptacle": orig_rec, "room": rm})
        return anomalies

    def _add_alert(
        self,
        msg: str,
        key: Optional[Any] = None,
        kind: str = "generic",
        obj_name: Optional[str] = None,
        track_id: Optional[str] = None,
        som_id: Optional[int] = None,
        pos: Optional[Any] = None,
    ):
        akey = key if key is not None else msg
        if akey in self._seen_alerts:
            return
        self._seen_alerts.add(akey)
        self._alerts_meta.append({
            "key": akey,
            "msg": msg,
            "kind": kind,
            "object": obj_name,
            "track_id": track_id,
            "som_id": (int(som_id) if som_id is not None else None),
            "pos": ([round(float(v), 3) for v in pos] if pos is not None else None),
        })
        while len(self._alerts_meta) > 8:
            evicted = self._alerts_meta.pop(0)
            self._seen_alerts.discard(evicted["key"])
        self._sync_alert_strings()

    def add_system1_alert(self, alert: Dict[str, Any]):
        """写入来自 System 1 持续视觉监控的结构化异步几何异常告警（支持按 som_id / track_id / pos 自动消警）。"""
        prio = str(alert.get("priority") or "P1_FLOOR_DROP")
        lbl = str(alert.get("yolo_label") or "?")
        sid = alert.get("som_id")
        tid = alert.get("track_id")
        aid = alert.get("alert_id")
        rec = str(alert.get("est_receptacle") or "Floor")
        rm = str(alert.get("room") or "Unknown")
        pos = alert.get("est_pos")
        self._add_alert(
            f"[System1 {prio}] 异步视觉捕获 [som_id={sid}] 暂标={lbl} 位于 {rec}({rm}) pos={pos}，"
            f"请看图核实真实物品并直接传 som_id={sid} 拾取归位(若为误检可忽略)",
            key=("sys1", aid or tid or sid or lbl),
            kind="sys1",
            obj_name=lbl,
            track_id=tid,
            som_id=sid,
            pos=pos,
        )

    def _sync_belief_item(
        self,
        category: str,
        name: str,
        new_info: Dict[str, Any],
        detect_unexpected: bool,
        expected_target: str = "",
    ):
        bucket = self.spatial_belief[category]
        prev = bucket.get(name)
        cleaned: Dict[str, Any] = {}
        for k, v in new_info.items():
            # 三值信念保护：绝不用 "unknown" 覆盖已观测到的真实布尔状态，也不触发伪变化告警
            if k in ("is_open", "is_on") and v == "unknown":
                continue
            cleaned[k] = v
        if detect_unexpected and prev is not None and name != expected_target:
            for k in ("location", "is_open", "is_on"):
                if k in cleaned and k in prev and cleaned[k] != prev[k] and prev[k] != "unknown":
                    self._add_alert(f"{name}.{k} 由 {prev[k]} 变为 {cleaned[k]}")
        bucket[name] = {**(prev or {}), **cleaned}

    def update_from_tool_step(
        self,
        step: int,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_result: Dict[str, Any],
        sim: G1HomeSim,
    ):
        is_oracle = (getattr(sim, "perception_mode", "oracle") == "oracle")
        self.robot_state = {
            "current_room": sim.current_room(),
            "held_right": sim.held["right"],
            "held_left": sim.held["left"],
            "held_bimanual": sim.held_bimanual,
            "tray_passengers": (sim.objects_on_tray() if (is_oracle or sim.held_bimanual == "Tray") else []),
        }
        tgt = _extract_target(tool_args)

        if isinstance(tool_result, dict) and tool_result.get("success"):
            if tool_name == "list_objects":
                for it in tool_result.get("items") or []:
                    nm = it.get("name")
                    if not nm:
                        continue
                    if it.get("kind") == "object":
                        if it.get("stale"):
                            continue
                        self._sync_belief_item(
                            "objects", nm,
                            {"location": it.get("location"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
                    elif it.get("kind") == "door":
                        self._sync_belief_item(
                            "room_doors", nm,
                            {"is_open": it.get("is_open"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
                    elif it.get("openable"):
                        self._sync_belief_item(
                            "containers", nm,
                            {"is_open": it.get("is_open"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
                    if it.get("toggleable"):
                        self._sync_belief_item(
                            "appliances", nm,
                            {"is_on": it.get("is_on"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
            elif tool_name in ("scan_view",):
                for vw in tool_result.get("views") or []:
                    for det in vw.get("detections") or []:
                        nm = det.get("name")
                        if not nm:
                            continue
                        loc_d = det.get("est_receptacle")
                        if loc_d and loc_d != "Floor":
                            self.initial_receptacles.setdefault(nm, str(loc_d))
                        self._sync_belief_item(
                            "objects", nm,
                            {"location": loc_d, "room": sim.current_room()},
                            detect_unexpected=True,
                        )
                for ev in tool_result.get("vision_events") or tool_result.get("events") or []:
                    if ev.get("type") == "MISSING_FROM_PREV_SPOT":
                        rsn = f"({ev.get('reason')})" if ev.get("reason") else ""
                        self._add_alert(f"视觉变化告警: {ev.get('object')} 在原位 {ev.get('prev_receptacle')} 未再检测到{rsn}")
                    elif ev.get("type") == "OBJECT_MOVED_VISUAL":
                        self._add_alert(
                            f"物体移动告警: {ev.get('object')} 由 {ev.get('prev_receptacle')} 移至 {ev.get('new_receptacle')}"
                        )
                    elif ev.get("type") == "FLOOR_ANOMALY_VISUAL":
                        onm = ev.get("object")
                        orig_r = ev.get("prev_receptacle") or self.initial_receptacles.get(str(onm), "台面")
                        self._add_alert(
                            f"意外坠地告警: {onm} 在地面 Floor ({ev.get('room')}) 被视觉发现，原位 {orig_r}，"
                            f"请 navigate_to('{onm}') -> pickup('{onm}') 蹲下捡起",
                            key=("floor", str(onm)),
                            kind="floor",
                            obj_name=str(onm),
                            pos=ev.get("est_pos"),
                        )
                for an in tool_result.get("detected_anomalies") or []:
                    if an.get("priority") == "P2_MISPLACED" and an.get("reason"):
                        self._add_alert(
                            f"错放归位提示: {an['reason']}",
                            key=("misplaced", str(an.get("object"))),
                            kind="misplaced",
                            obj_name=str(an.get("object")),
                            track_id=an.get("track_id"),
                            som_id=an.get("som_id"),
                            pos=an.get("est_pos"),
                        )
            elif tool_name == "inspect_view":
                if getattr(sim, "perception_mode", "oracle") != "oracle":
                    for det in tool_result.get("detections") or []:
                        nm = det.get("name")
                        if not nm:
                            continue
                        loc_d = det.get("est_receptacle")
                        if loc_d and loc_d != "Floor":
                            self.initial_receptacles.setdefault(nm, str(loc_d))
                        self._sync_belief_item(
                            "objects", nm,
                            {"location": loc_d, "room": sim.current_room()},
                            detect_unexpected=True,
                        )
                    for ev in tool_result.get("vision_events") or tool_result.get("events") or []:
                        if ev.get("type") == "FLOOR_ANOMALY_VISUAL":
                            onm = ev.get("object")
                            self._add_alert(
                                f"意外坠地告警: {onm} 在地面 Floor 被视觉发现，请 navigate_to('{onm}') -> pickup('{onm}') 蹲下捡起",
                                key=("floor", str(onm)),
                                kind="floor",
                                obj_name=str(onm),
                                pos=ev.get("est_pos"),
                            )
                else:
                    for it in tool_result.get("in_view_objects") or []:
                        self._sync_belief_item(
                            "objects", it["name"],
                            {"location": it.get("location"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
                    for it in tool_result.get("in_view_containers") or []:
                        if "is_open" in it:
                            cat = "room_doors" if it["name"] == "BedroomDoor" else "containers"
                            self._sync_belief_item(
                                cat, it["name"],
                                {"is_open": it.get("is_open"), "room": it.get("room")},
                                detect_unexpected=True,
                            )
                    for it in tool_result.get("in_view_appliances") or []:
                        self._sync_belief_item(
                            "appliances", it["name"],
                            {"is_on": it.get("is_on"), "room": it.get("room")},
                            detect_unexpected=True,
                        )
            elif tool_name == "get_object_info":
                nm = tool_result.get("name")
                if nm and tool_result.get("kind") == "object":
                    self._sync_belief_item(
                        "objects", nm,
                        {"location": tool_result.get("location"), "room": tool_result.get("room")},
                        detect_unexpected=True,
                    )
                elif nm and tool_result.get("openable"):
                    cat = "room_doors" if tool_result.get("is_room_door") else "containers"
                    self._sync_belief_item(
                        cat, nm,
                        {"is_open": tool_result.get("is_open"), "room": tool_result.get("room")},
                        detect_unexpected=True,
                    )
                if nm and tool_result.get("toggleable"):
                    self._sync_belief_item(
                        "appliances", nm,
                        {"is_on": tool_result.get("is_on"), "room": tool_result.get("room")},
                        detect_unexpected=True,
                    )
            elif tool_name in ("open_container", "close_container"):
                cn = tool_result.get("container")
                if cn:
                    cat = "room_doors" if sim.meta["receptacles"].get(cn, {}).get("is_room_door") else "containers"
                    self._sync_belief_item(cat, cn, {"is_open": tool_result.get("is_open")}, detect_unexpected=False)
                for rev in tool_result.get("revealed_objects") or []:
                    self.initial_receptacles.setdefault(rev, str(cn or ""))
                    self._sync_belief_item("objects", rev, {"location": cn}, detect_unexpected=False)
            elif tool_name == "navigate_to":
                bound_sid = tool_args.get("som_id")
                t_nm = tool_result.get("target")
                if bound_sid is not None or t_nm:
                    vmap = getattr(sim, "vision_map", None)
                    ent_b = vmap.get_entry(str(t_nm), allow_stale=True) if (vmap is not None and t_nm) else None
                    if bound_sid is not None:
                        self.clear_alerts_for(
                            obj_name=(str(t_nm) if t_nm else None),
                            som_id=int(bound_sid),
                            track_id=(ent_b.get("track_id") if ent_b else None),
                            pos=(ent_b.get("est_pos") if ent_b else None),
                            radius=0.25,
                        )
            elif tool_name == "pickup":
                onm = tool_result.get("object")
                bound_sid = tool_args.get("som_id")
                if onm:
                    self.intentionally_dropped.discard(onm)
                    vmap = getattr(sim, "vision_map", None)
                    ent_b = vmap.get_entry(str(onm), allow_stale=True) if vmap is not None else None
                    self.clear_alerts_for(
                        obj_name=str(onm),
                        som_id=(int(bound_sid) if bound_sid is not None else None),
                        track_id=(ent_b.get("track_id") if ent_b else None),
                        pos=(ent_b.get("est_pos") if ent_b else None),
                        radius=0.25,
                    )
                    self._sync_belief_item("objects", onm, {"location": "HeldByRobot", "room": sim.current_room()}, detect_unexpected=False)
            elif tool_name == "put_down":
                onm = tool_result.get("object")
                rec = tool_result.get("receptacle")
                if onm:
                    self.intentionally_dropped.discard(onm)
                    vmap = getattr(sim, "vision_map", None)
                    ent_b = vmap.get_entry(str(onm), allow_stale=True) if vmap is not None else None
                    self.clear_alerts_for(
                        obj_name=str(onm),
                        track_id=(ent_b.get("track_id") if ent_b else None),
                        pos=(ent_b.get("est_pos") if ent_b else None),
                        radius=0.25,
                    )
                    self._sync_belief_item("objects", onm, {"location": rec, "room": sim.current_room()}, detect_unexpected=False)
            elif tool_name == "drop":
                onm = tool_result.get("object")
                if onm:
                    self.intentionally_dropped.add(onm)
                    self.clear_alerts_for(obj_name=str(onm))
                    self._sync_belief_item("objects", onm, {"location": tool_result.get("location", "Floor")}, detect_unexpected=False)
            elif tool_name == "toggle_appliance":
                anm = tool_result.get("appliance")
                if anm:
                    self._sync_belief_item("appliances", anm, {"is_on": tool_result.get("is_on")}, detect_unexpected=False)
        elif isinstance(tool_result, dict) and not tool_result.get("success"):
            err = str(tool_result.get("error") or "UNKNOWN_ERR")
            if err == "DOOR_CLOSED_ON_PATH":
                for bd in tool_result.get("blocking_doors") or []:
                    self._sync_belief_item("room_doors", str(bd), {"is_open": False}, detect_unexpected=False)
            det = str(tool_result.get("error_detail") or "")[:90]
            lkey = (tool_name, err, tgt)
            if lkey not in self._lesson_keys:
                self._lesson_keys.add(lkey)
                self.failure_lessons.append(f"Step {step} [{err}] {tool_name}({tgt}): {det}".strip())
                if len(self.failure_lessons) > 10:
                    self.failure_lessons = self.failure_lessons[-10:]

        # 物理动作或感知后核查当前房间内是否有意外坠落至地面的物体，并同步清理已恢复告警
        if tool_name in ("navigate_to", "pickup", "put_down", "toggle_appliance", "open_container", "close_container", "inspect_view", "scan_view", "list_objects", "get_object_info"):
            same_rm = tool_name not in ("list_objects", "get_object_info", "inspect_view", "scan_view")
            fallen = self.detect_floor_anomalies(sim, require_same_room=same_rm)
            fallen_names = {f["object"] for f in fallen}
            is_oracle = (getattr(sim, "perception_mode", "oracle") == "oracle")
            check_names = set(self.initial_receptacles.keys()) | {
                str(a["object"]) for a in self._alerts_meta if a.get("kind") == "floor" and a.get("object")
            }
            for oname in check_names:
                if oname in fallen_names:
                    continue
                if is_oracle:
                    if sim.infer_object_receptacle(oname) != "Floor":
                        self.clear_alerts_for(obj_name=oname)
                else:
                    vmap = getattr(sim, "vision_map", None)
                    ent = vmap.get_entry(oname, allow_stale=True) if vmap is not None else None
                    if ent is not None and ent.get("est_receptacle") != "Floor":
                        self.clear_alerts_for(obj_name=oname)
            for fa in fallen:
                oname, orig_rec, rm = fa["object"], fa["orig_receptacle"], fa["room"]
                self._sync_belief_item("objects", oname, {"location": "Floor", "room": rm}, detect_unexpected=False)
                self._add_alert(
                    f"意外坠地告警: {oname} 掉落在地面 Floor ({rm})，原位 {orig_rec}，"
                    f"请 navigate_to('{oname}') -> pickup('{oname}') 蹲下捡起并放回 '{orig_rec}'",
                    key=("floor", str(oname)),
                    kind="floor",
                    obj_name=str(oname),
                )

    def hud_plan_summary(self) -> str:
        if not self.subtasks and not self.goal_summary:
            return ""
        if self.subtasks:
            done_n = sum(1 for s in self.subtasks if s.get("status") == "done")
            cur = next((s.get("desc", "") for s in self.subtasks if s.get("status") == "in_progress"), "")
            head = f"{done_n}/{len(self.subtasks)}"
            if cur:
                return f"{head} {cur}"
            if self.goal_summary:
                return f"{head} {self.goal_summary}"
            return head
        return self.goal_summary

    def render_recitation(self) -> str:
        lines = ["[WORKING MEMORY]"]
        rs = self.robot_state
        hands = (
            f"bimanual={rs['held_bimanual']}"
            if rs.get("held_bimanual")
            else f"R={rs.get('held_right') or '-'}, L={rs.get('held_left') or '-'}"
        )
        tray_str = f", tray={rs['tray_passengers']}" if rs.get("tray_passengers") else ""
        lines.append(f"状态: room={rs.get('current_room')}, hands=({hands}){tray_str}")

        if self.goal_summary or self.subtasks:
            done_n = sum(1 for s in self.subtasks if s.get("status") == "done")
            lines.append(f"规划: {self.goal_summary or '当前目标'} ({done_n}/{len(self.subtasks)} done)")
            for s in self.subtasks:
                st = s.get("status", "pending")
                if st != "done" or len(self.subtasks) <= 6:
                    lines.append(f"  - [{st}] ({s.get('id')}) {s.get('desc')}")

        open_c = [k for k, v in self.spatial_belief["containers"].items() if v.get("is_open")]
        open_d = [k for k, v in self.spatial_belief["room_doors"].items() if v.get("is_open")]
        on_app = [k for k, v in self.spatial_belief["appliances"].items() if v.get("is_on")]
        lines.append(f"已开容器={open_c or '无'}, 已开房门={open_d or '无'}, 运行中电器/水龙头={on_app or '无'}")

        if self.world_change_alerts:
            lines.append("环境变化告警(需优先核实处理): " + " | ".join(self.world_change_alerts[-4:]))
        if self.failure_lessons:
            lines.append("历史失败教训(禁止盲目重犯):")
            for les in self.failure_lessons[-5:]:
                lines.append(f"  * {les}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction": self.instruction,
            "goal_summary": self.goal_summary,
            "subtasks": list(self.subtasks),
            "robot_state": dict(self.robot_state),
            "failure_lessons": list(self.failure_lessons),
            "world_change_alerts": list(self.world_change_alerts),
            "spatial_belief": self.spatial_belief,
        }


class RollingContextCompactor:
    """Layer 2: 保持 (assistant[tool_use], user[tool_result]) 成对边界完整的确定性滚动压缩器。"""

    def __init__(
        self,
        mode: str = "layered",
        trigger_turns: int = 8,
        keep_recent: int = 4,
        max_recent_images: int = 2,
    ):
        if mode not in ("layered", "truncate", "none"):
            raise ValueError(f"不支持的 compactor mode: {mode}")
        self.mode = mode
        self.trigger_turns = max(2, int(trigger_turns))
        self.keep_recent = max(1, int(keep_recent))
        self.max_recent_images = max(0, int(max_recent_images))
        self.compactions_count: int = 0
        self.turns_compacted: int = 0
        self.chars_saved_est: int = 0
        self.images_pruned_count: int = 0

    @staticmethod
    def _msg_has_image(msg: Dict[str, Any]) -> bool:
        content = msg.get("content")
        if not isinstance(content, list):
            return False
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") in ("image", "image_url"):
                return True
            if b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                if any(isinstance(sub, dict) and sub.get("type") in ("image", "image_url") for sub in b["content"]):
                    return True
        return False

    def _prune_old_images(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """滑动窗口裁剪旧图像，仅保留最近 max_recent_images 条含图像消息，避免长任务 Token 爆炸。"""
        img_indices = [i for i, m in enumerate(messages) if self._msg_has_image(m)]
        if len(img_indices) <= self.max_recent_images:
            return messages
        drop_set = set(img_indices[: len(img_indices) - self.max_recent_images])
        out: List[Dict[str, Any]] = []
        for idx, m in enumerate(messages):
            if idx not in drop_set:
                out.append(m)
                continue
            content = m.get("content")
            if not isinstance(content, list):
                out.append(m)
                continue
            new_blocks = []
            for b in content:
                if not isinstance(b, dict):
                    new_blocks.append(b)
                    continue
                if b.get("type") in ("image", "image_url"):
                    self.images_pruned_count += 1
                    new_blocks.append({"type": "text", "text": "[早期图像帧已折叠，观测记录保留在文字摘要与视觉地图中]"})
                elif b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    sub_new = []
                    for sub in b["content"]:
                        if isinstance(sub, dict) and sub.get("type") in ("image", "image_url"):
                            self.images_pruned_count += 1
                            sub_new.append({"type": "text", "text": "[早期图像帧已折叠，观测记录保留在文字摘要与视觉地图中]"})
                        else:
                            sub_new.append(sub)
                    new_blocks.append({**b, "content": sub_new})
                else:
                    new_blocks.append(b)
            out.append({**m, "content": new_blocks})
        return out

    @staticmethod
    def _summarize_pairs(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> str:
        lines: List[str] = ["[EPISODIC DIGEST — 早期步骤精简摘要]"]
        for idx, (a_msg, u_msg) in enumerate(pairs, start=1):
            a_blocks = a_msg.get("content") if isinstance(a_msg.get("content"), list) else []
            u_blocks = u_msg.get("content") if isinstance(u_msg.get("content"), list) else []
            tcs = [b for b in a_blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            trs = {
                b.get("tool_use_id"): b
                for b in u_blocks
                if isinstance(b, dict) and b.get("type") == "tool_result"
            }
            if tcs:
                parts = []
                for tc in tcs:
                    nm = tc.get("name")
                    inp = tc.get("input") or {}
                    arg_s = ", ".join(f"{k}={v}" for k, v in list(inp.items())[:2])
                    tr = trs.get(tc.get("id"))
                    res_s = "?"
                    if tr is not None:
                        raw_c = tr.get("content")
                        if isinstance(raw_c, list):
                            txt = "\n".join(
                                str(sub.get("text", ""))
                                for sub in raw_c
                                if isinstance(sub, dict) and sub.get("type") == "text"
                            )
                        else:
                            txt = raw_c if isinstance(raw_c, str) else json.dumps(raw_c, ensure_ascii=False)
                        try:
                            txt_json = txt.split("\n\n[WORKING MEMORY]")[0].strip()
                            obj = json.loads(txt_json)
                            if obj.get("success"):
                                extra = ""
                                if obj.get("location"):
                                    extra = f"@{obj['location']}"
                                elif obj.get("receptacle"):
                                    extra = f"->{obj['receptacle']}"
                                elif "is_open" in obj:
                                    extra = f"open={obj['is_open']}"
                                elif "is_on" in obj:
                                    extra = f"on={obj['is_on']}"
                                elif obj.get("hand"):
                                    extra = f"hand={obj['hand']}"
                                res_s = f"OK({extra})" if extra else "OK"
                            else:
                                res_s = f"ERR:{obj.get('error')}"
                        except Exception:
                            res_s = txt[:40]
                    parts.append(f"{nm}({arg_s})=>{res_s}")
                lines.append(f"  {idx}. " + "; ".join(parts))
            else:
                a_txt = " ".join(str(b.get("text", ""))[:50] for b in a_blocks if isinstance(b, dict))
                lines.append(f"  {idx}. [note] {a_txt}")
        return "\n".join(lines)

    def maybe_compact(
        self,
        messages: List[Dict[str, Any]],
        blackboard: Optional[WorkingBlackboard] = None,
    ) -> List[Dict[str, Any]]:
        messages = self._prune_old_images(messages)
        if self.mode == "none" or len(messages) <= 1:
            return messages
        tail = messages[1:]
        if len(tail) % 2 != 0:
            return messages
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = [
            (tail[i], tail[i + 1]) for i in range(0, len(tail), 2)
        ]
        # 严格校验每对均为 assistant -> user
        if any(p[0].get("role") != "assistant" or p[1].get("role") != "user" for p in pairs):
            return messages
        if len(pairs) <= self.trigger_turns:
            return messages

        cut = len(pairs) - self.keep_recent
        if cut <= 1:
            return messages
        compacted_pairs = pairs[:cut]
        kept_pairs = pairs[cut:]

        old_chars = sum(len(json.dumps([p[0], p[1]], ensure_ascii=False, default=str)) for p in compacted_pairs)
        if self.mode == "layered":
            digest_text = self._summarize_pairs(compacted_pairs)
            if blackboard is not None:
                digest_text = f"{digest_text}\n\n{blackboard.render_recitation()}"
            bridge_assistant = {
                "role": "assistant",
                "content": [{"type": "text", "text": "已将早期对话历史整理为阶段摘要并与工作记忆同步，继续当前任务。"}],
            }
        else:
            digest_text = "[已截断更早历史记录]"
            bridge_assistant = {
                "role": "assistant",
                "content": [{"type": "text", "text": "收到。"}],
            }

        bridge_user = {"role": "user", "content": [{"type": "text", "text": digest_text}]}
        new_chars = len(digest_text) + 64
        self.compactions_count += 1
        self.turns_compacted += len(compacted_pairs)
        self.chars_saved_est += max(0, old_chars - new_chars)

        out: List[Dict[str, Any]] = [messages[0], bridge_assistant, bridge_user]
        for a_msg, u_msg in kept_pairs:
            out.extend([a_msg, u_msg])
        return out

    def stats(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "compactions_count": self.compactions_count,
            "turns_compacted": self.turns_compacted,
            "chars_saved_est": self.chars_saved_est,
            "images_pruned_count": self.images_pruned_count,
        }


class PersistentHomeMemory:
    """Layer 3: 跨 `/schedule` 日程例程的持久化居家常识与经验记忆库。"""

    def __init__(self, store_path: Optional[str] = None):
        self.store_path = store_path or os.path.join(OUT, "memory_store.json")
        self.data: Dict[str, Any] = {
            "version": "v4",
            "ergonomic_notes": list(DEFAULT_ERGONOMIC_NOTES),
            "object_home_locations": {},
            "user_habits": [],
            "routine_history": [],
        }
        self._load()

    def _load(self):
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k in ("ergonomic_notes", "object_home_locations", "user_habits", "routine_history"):
                        if k in loaded and loaded[k]:
                            self.data[k] = loaded[k]
            except Exception:
                pass

    def save(self):
        os.makedirs(os.path.dirname(self.store_path) or ".", exist_ok=True)
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def retrieve_topk_context(self, query: str, k: int = 5) -> str:
        q_low = (query or "").lower()
        candidates: List[Tuple[int, str]] = []

        for note in self.data.get("ergonomic_notes", []):
            score = 2 if any(w in q_low for w in ("左", "右", "门", "fridge", "microwave", "bedroom", "tray", "交接")) else 1
            candidates.append((score, f"[人体工学常识] {note}"))

        for oname, loc in (self.data.get("object_home_locations") or {}).items():
            score = 5 if oname.lower() in q_low else 1
            candidates.append((score, f"[常见位置] {oname} 最近常位于 {loc}"))

        for habit in self.data.get("user_habits", []):
            score = 3 if any(tok in habit.lower() for tok in q_low.split() if len(tok) >= 2) else 1
            candidates.append((score, f"[居家习惯] {habit}"))

        hist = self.data.get("routine_history", [])
        for idx, ep in enumerate(reversed(hist[-8:])):
            title = ep.get("routine_name") or ep.get("sim_clock") or "history"
            summ = ep.get("summary") or ""
            score = 4 - min(idx, 3)
            if any(w in summ.lower() for w in q_low.split() if len(w) >= 2):
                score += 2
            candidates.append((score, f"[近期例程 {title}] {summ}"))

        candidates.sort(key=lambda x: -x[0])
        top = [text for _, text in candidates[: max(1, int(k))]]
        if not top:
            return ""
        return "[PERSISTENT HOME MEMORY — 长期记忆参考]\n" + "\n".join(f"- {t}" for t in top)

    def record_episode(
        self,
        routine_name: str,
        instruction: str,
        sim_clock: Optional[str],
        blackboard: Optional[WorkingBlackboard],
        run_summary: Dict[str, Any],
    ):
        if blackboard is not None:
            for oname, info in blackboard.spatial_belief.get("objects", {}).items():
                loc = info.get("location")
                if loc and loc not in ("HeldByRobot", "Floor"):
                    self.data["object_home_locations"][oname] = loc

        ok_flag = True
        if isinstance(run_summary.get("ground_truth"), dict):
            ok_flag = bool(run_summary["ground_truth"].get("all_passed", True))
        final_t = str(run_summary.get("final_text") or "")[:90].replace("\n", " ")
        self.data["routine_history"].append({
            "timestamp": int(time.time()),
            "routine_name": routine_name,
            "sim_clock": sim_clock,
            "instruction": instruction[:100],
            "passed": ok_flag,
            "steps": run_summary.get("steps"),
            "summary": final_t or f"steps={run_summary.get('steps')}, passed={ok_flag}",
        })
        self.data["routine_history"] = self.data["routine_history"][-30:]
        self.save()


class GoalAuditor:
    """独立目标完工与居家物理安全不变量审计器（严禁偷窥 Benchmark GT 谓词）。"""

    def __init__(self, max_rejections: int = 2):
        self.max_rejections = max(0, int(max_rejections))

    @staticmethod
    def _wants_keep_holding(inst: str) -> bool:
        s = inst.lower()
        hold_cues = ("拿着", "端着", "握着", "举着", "hold", "keep holding")
        place_cues = ("放到", "放回", "放在", "送去", "送到", "拿给", "put", "place", "交给")
        return any(c in s for c in hold_cues) and not any(p in s for p in place_cues)

    @staticmethod
    def _allows_open_container(inst: str, cname: str) -> bool:
        s = inst.lower()
        if any(k in s for k in ("保持打开", "不要关", "别关", "别关闭", "leave open", "keep open")):
            return True
        aliases = {
            "Fridge": ("冰箱", "fridge"),
            "Oven": ("烤箱", "oven"),
            "Microwave": ("微波炉", "microwave"),
        }.get(cname, (cname.lower(),))
        mentioned = any(a in s for a in aliases)
        only_open_cmd = mentioned and any(k in s for k in ("打开", "拉开", "open")) and not any(
            k in s for k in ("拿", "取", "放", "关", "巡检", "检查", "睡前", "整理", "准备", "close", "tidy", "patrol")
        )
        return only_open_cmd

    @staticmethod
    def _wants_faucet_running(inst: str) -> bool:
        s = inst.lower()
        wants_on = any(k in s for k in ("打开水龙头", "开启水龙头", "开水龙头", "turn on faucet", "faucet on"))
        has_off = any(k in s for k in ("关", "巡检", "检查", "睡前", "off", "close", "patrol"))
        return wants_on and not has_off

    @staticmethod
    def _allows_on_floor(inst: str, obj_name: str) -> bool:
        s = inst.lower()
        return any(k in s for k in ("放地上", "放地面", "扔地上", "留在地上", "on floor", "on the floor"))

    def audit(
        self,
        sim: G1HomeSim,
        instruction: str,
        blackboard: Optional[WorkingBlackboard] = None,
    ) -> Dict[str, Any]:
        issues: List[str] = []

        if not sim.is_stable():
            issues.append("机器人当前姿态失稳 (robot_stable=False)")

        if sim.held_objects() and not self._wants_keep_holding(instruction):
            issues.append(f"手中仍拿着未放置的物体 {sim.held_objects()}，请放回指定位置后再结束")

        is_oracle = (getattr(sim, "perception_mode", "oracle") == "oracle")
        if blackboard is not None:
            floor_anoms = blackboard.detect_floor_anomalies(sim, require_same_room=False)
        elif not is_oracle:
            vmap = getattr(sim, "vision_map", None)
            floor_anoms = []
            if vmap is not None:
                for o, ent in vmap.objects.items():
                    if ent.get("stale") or sim.is_holding(o):
                        continue
                    if ent.get("est_receptacle") == "Floor":
                        floor_anoms.append({"object": o, "orig_receptacle": str(ent.get("expected_home") or "KitchenCounter")})
        else:
            floor_anoms = [
                {"object": o, "orig_receptacle": str(meta_o.get("initial_receptacle") or "KitchenCounter")}
                for o, meta_o in sim.meta["objects"].items()
                if (meta_o.get("initial_receptacle") or "Floor") != "Floor"
                and (not sim.is_holding(o))
                and sim.is_object_visible(o)
                and sim.infer_object_receptacle(o) == "Floor"
            ]
        for fa in floor_anoms:
            onm, orig_rec = fa["object"], fa["orig_receptacle"]
            if not self._allows_on_floor(instruction, onm):
                issues.append(
                    f"物品跌落审计拦截: '{onm}' 意外掉落在地面 Floor 上（原属 '{orig_rec}'），"
                    f"请 navigate_to('{onm}') 并调用 pickup('{onm}') 蹲下拾起后放回 '{orig_rec}'"
                )

        if not is_oracle:
            pipe = getattr(sim, "vision_pipeline", None)
            pend = getattr(pipe, "pending_vlm_alerts", None) if pipe is not None else None
            if pend:
                issues.append(
                    f"System 1 实时告警尚未核实: 仍有 {len(pend)} 条待处理视觉异常，请先查看附带 SoM 图像并处理或忽略"
                )
        for cname in ("Fridge", "Oven", "Microwave"):
            if cname not in sim.meta["receptacles"]:
                continue
            if is_oracle:
                is_op = sim.is_container_open(cname)
            else:
                bel = (blackboard.spatial_belief["containers"].get(cname) if blackboard is not None else None) or {}
                is_op = bool(bel.get("is_open", False))
            if is_op and not self._allows_open_container(instruction, cname):
                issues.append(f"安全审计拦截: 容器 '{cname}' 仍处于打开状态，请前往关闭 ({cname}) 以确保居家安全")

        if is_oracle:
            faucet_on = bool(sim.is_appliance_on("Faucet"))
        else:
            f_bel = (blackboard.spatial_belief["appliances"].get("Faucet") if blackboard is not None else None) or {}
            faucet_on = bool(f_bel.get("is_on", False))
        if faucet_on and not self._wants_faucet_running(instruction):
            issues.append("安全审计拦截: 厨房水龙头 'Faucet' 仍处于开启状态，请前往关闭 (toggle_appliance('Faucet', 'off'))")

        if blackboard is not None and blackboard.subtasks:
            pending = [
                f"({s.get('id')}) {s.get('desc')} [{s.get('status')}]"
                for s in blackboard.subtasks
                if s.get("status") in ("pending", "in_progress")
            ]
            if pending:
                issues.append("自身任务清单尚有未完成子目标: " + "; ".join(pending))

        passed = len(issues) == 0
        nudge = ""
        if not passed:
            nudge = (
                "[GOAL AUDITOR — 未通过完工与居家安全审计，禁止提前结束]\n"
                "检测到以下待处理问题，请立即规划工具调用完成收尾后再汇报结束:\n"
                + "\n".join(f"- {it}" for it in issues)
            )
        return {"passed": passed, "issues": issues, "nudge_message": nudge}
