#!/usr/bin/env python
"""skills/home_skills.py — V5.3 宇树 G1 自我中心高层技能层（13 工具 / 感知-执行契约解耦 / 人体工学选臂与门向 / 交接 / 托盘 / 视野 / 规划）。"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sim.g1_sim import G1HomeSim, _wrap_pi
from sim.nav_planner import compute_dock_pose, get_room_name
from skills.world_provider import get_world_provider


def _ok(**kwargs) -> Dict[str, Any]:
    return {"success": True, "error": None, "error_detail": "", **kwargs}


def _err(code: str, detail: str, **kwargs) -> Dict[str, Any]:
    return {"success": False, "error": code, "error_detail": detail, **kwargs}


def _resolve_name(sim: G1HomeSim, query: str) -> Optional[str]:
    if not query:
        return None
    q = query.strip()
    all_names: List[str] = (
        list(sim.meta["objects"].keys())
        + list(sim.meta["receptacles"].keys())
        + list(sim.meta.get("appliances", {}).keys())
    )
    if q in all_names:
        return q
    q_low = q.lower()
    for name in all_names:
        if name.lower() == q_low:
            return name
    return None


def _resolve_room(sim: G1HomeSim, room_filter: Optional[str]) -> Optional[str]:
    if not room_filter:
        return None
    rf = room_filter.strip()
    if not rf or rf.lower() in ("all", "*"):
        return None
    if rf.lower() == "current":
        return sim.current_room()
    for rname in sim.meta.get("rooms", {}):
        if rname.lower() == rf.lower():
            return rname
    return "__INVALID__"


def _unexplored_containers(sim: G1HomeSim) -> List[str]:
    return [
        r
        for r, rec in sim.meta["receptacles"].items()
        if rec["openable"]
        and (not rec.get("is_room_door", False))
        and (not sim.is_container_open(r))
        and (r not in sim.discovered_containers)
    ]


def _closed_room_doors(sim: G1HomeSim) -> List[str]:
    return [
        r
        for r, rec in sim.meta["receptacles"].items()
        if rec.get("is_room_door", False) and (not sim.is_container_open(r))
    ]


def _rec_room(sim: G1HomeSim, rname: str, rec: Dict[str, Any]) -> str:
    if rec.get("room"):
        return str(rec["room"])
    ax0, ax1, ay0, ay1, _, _ = rec["aabb"]
    return get_room_name(sim.meta, 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1))


def _is_vision_mode(sim: G1HomeSim) -> bool:
    return getattr(sim, "perception_mode", "oracle") != "oracle"


def _attach_vlm_image_if_enabled(sim: G1HomeSim, extra: Dict[str, Any], img_b64: Optional[str]) -> None:
    if img_b64 and getattr(sim, "perception_mode", "oracle") == "vision":
        extra["_image_b64"] = img_b64
        extra["image_captured"] = True


def _quick_vision_refresh(
    sim: G1HomeSim,
    step: int = 0,
    annotate: bool = True,
    high_recall: bool = False,
) -> Optional[Dict[str, Any]]:
    pipe = getattr(sim, "vision_pipeline", None)
    if pipe is None:
        return None
    try:
        return pipe.perceive_current_view(step=step, annotate=annotate, high_recall=high_recall)
    except TypeError:
        return pipe.perceive_current_view(step=step, annotate=annotate)
    except Exception:
        return None


def list_objects(
    sim: G1HomeSim,
    room_filter: Optional[str] = None,
    blackboard: Optional[Any] = None,
) -> Dict[str, Any]:
    rooms_avail = list(sim.meta.get("rooms", {}).keys())
    flt_room = _resolve_room(sim, room_filter)
    if flt_room == "__INVALID__":
        return _err(
            "BAD_ARGS",
            f"未知房间名 '{room_filter}'，可选: {rooms_avail} 或 'current'",
            available_rooms=rooms_avail,
        )

    px, py, _, _ = sim.robot_pose()
    cur_room = sim.current_room()
    apps = sim.meta.get("appliances", {})
    items = []
    prov = get_world_provider(sim, blackboard=blackboard)
    vis_mode = prov.is_vision

    if vis_mode:
        vmap = getattr(sim, "vision_map", None)
        if vmap is not None:
            for oname, ent in vmap.objects.items():
                if oname not in sim.meta["objects"]:
                    continue
                ometa = sim.meta["objects"][oname]
                pos = np.asarray(ent["est_pos"], dtype=float)
                rec = str(ent.get("est_receptacle") or "Floor")
                rm = cur_room if sim.is_holding(oname) else str(ent.get("est_room") or get_room_name(sim.meta, float(pos[0]), float(pos[1])))
                if flt_room is not None and rm != flt_room and (not sim.is_holding(oname)):
                    continue
                ego = sim.egocentric_point_info(pos)
                dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
                is_tray = bool(ometa.get("is_tray", False))
                entry: Dict[str, Any] = {
                    "name": oname,
                    "kind": "object",
                    "room": rm,
                    "pickupable": True,
                    "openable": False,
                    "receptacle": is_tray,
                    "is_tray": is_tray,
                    "requires_bimanual": bool(ometa.get("requires_bimanual", False)),
                    "grasp_type": ometa.get("grasp_type", "cylindrical_side"),
                    "held_by": sim.hand_holding(oname),
                    "location": rec,
                    "observed_by_vision": True,
                    "est_confidence": round(float(ent.get("confidence", 0.0)), 3),
                    "pose_state": ent.get("pose_state", "upright"),
                    "expected_home": ent.get("expected_home"),
                    "location_status": ent.get("location_status", "normal"),
                    "anomaly_reason": ent.get("anomaly_reason", ""),
                    "stale": bool(ent.get("stale", False)),
                    "relative_side": ego["relative_side"],
                    "left_hand_dist_m": ego["left_hand_dist_m"],
                    "right_hand_dist_m": ego["right_hand_dist_m"],
                    "recommended_hand": "both" if ometa.get("requires_bimanual") else ego["nearest_hand"],
                    "distance_m": round(dist, 3),
                    "position": [round(float(v), 3) for v in pos],
                }
                items.append(entry)
    else:
        for oname, ometa in sim.meta["objects"].items():
            if not sim.is_object_visible(oname):
                continue
            pos = sim.object_pos(oname)
            rec = sim.infer_object_receptacle(oname)
            rm = cur_room if sim.is_holding(oname) else get_room_name(sim.meta, float(pos[0]), float(pos[1]))
            if flt_room is not None and rm != flt_room and (not sim.is_holding(oname)):
                continue
            ego = sim.egocentric_point_info(pos)
            dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
            is_tray = bool(ometa.get("is_tray", False))
            entry = {
                "name": oname,
                "kind": "object",
                "room": rm,
                "pickupable": True,
                "openable": False,
                "receptacle": is_tray,
                "is_tray": is_tray,
                "requires_bimanual": bool(ometa.get("requires_bimanual", False)),
                "grasp_type": ometa.get("grasp_type", "cylindrical_side"),
                "held_by": sim.hand_holding(oname),
                "location": rec,
                "relative_side": ego["relative_side"],
                "left_hand_dist_m": ego["left_hand_dist_m"],
                "right_hand_dist_m": ego["right_hand_dist_m"],
                "recommended_hand": "both" if ometa.get("requires_bimanual") else ego["nearest_hand"],
                "distance_m": round(dist, 3),
                "position": [round(float(v), 3) for v in pos],
            }
            if is_tray:
                entry["tray_passengers"] = sim.objects_on_tray()
            items.append(entry)

    for rname, rec in sim.meta["receptacles"].items():
        rm = _rec_room(sim, rname, rec)
        if flt_room is not None and rm != flt_room and (not rec.get("is_room_door", False)):
            continue
        ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
        cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
        pos_arr = np.array([cx, cy, float(az1)], dtype=float)
        ego = sim.egocentric_point_info(pos_arr)
        dist = math.hypot(cx - px, cy - py)
        toggleable = rname in apps
        is_door = bool(rec.get("is_room_door", False))
        entry = {
            "name": rname,
            "kind": "door" if is_door else "receptacle",
            "room": rm,
            "pickupable": False,
            "openable": bool(rec["openable"]),
            "is_room_door": is_door,
            "receptacle": not is_door,
            "toggleable": toggleable,
            "relative_side": ego["relative_side"],
            "left_hand_dist_m": ego["left_hand_dist_m"],
            "right_hand_dist_m": ego["right_hand_dist_m"],
            "recommended_hand": rec.get("ergonomic_open_hand") if rec["openable"] else ego["nearest_hand"],
            "distance_m": round(dist, 3),
            "position": [round(cx, 3), round(cy, 3), round(float(az1), 3)],
        }
        if rec["openable"]:
            entry["is_open"] = prov.container_open_belief(rname)
            entry["open_swing_dir"] = rec.get("open_swing_dir")
            entry["ergonomic_open_hand"] = rec.get("ergonomic_open_hand")
            entry["ergonomic_close_hand"] = rec.get("ergonomic_close_hand")
        if toggleable:
            entry["is_on"] = prov.appliance_on_belief(rname)
        items.append(entry)

    for aname, app in apps.items():
        if aname in sim.meta["receptacles"]:
            continue
        rm = app.get("room", get_room_name(sim.meta, float(app["switch_pos"][0]), float(app["switch_pos"][1])))
        if flt_room is not None and rm != flt_room:
            continue
        sw = np.array(app["switch_pos"], dtype=float)
        ego = sim.egocentric_point_info(sw)
        dist = math.hypot(float(sw[0]) - px, float(sw[1]) - py)
        items.append({
            "name": aname,
            "kind": "appliance",
            "room": rm,
            "pickupable": False,
            "openable": False,
            "receptacle": False,
            "toggleable": True,
            "is_on": prov.appliance_on_belief(aname),
            "relative_side": ego["relative_side"],
            "left_hand_dist_m": ego["left_hand_dist_m"],
            "right_hand_dist_m": ego["right_hand_dist_m"],
            "recommended_hand": ego["nearest_hand"],
            "distance_m": round(dist, 3),
            "position": [round(float(v), 3) for v in sw],
        })

    items.sort(key=lambda x: x["distance_m"])
    if vis_mode:
        vmap = getattr(sim, "vision_map", None)
        scanned_rooms = sorted(vmap.scanned_rooms) if vmap is not None else []
        unscanned = [r for r in rooms_avail if r not in scanned_rooms]
        return _ok(
            robot_pose=[round(v, 3) for v in sim.robot_pose()],
            current_room=cur_room,
            filtered_room=flt_room,
            available_rooms=rooms_avail,
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            perception_mode=sim.perception_mode,
            scanned_rooms=scanned_rooms,
            unscanned_rooms=unscanned,
            unexplored_closed_containers=prov.unexplored_containers(),
            closed_room_doors=prov.closed_room_doors(),
            items=items,
        )
    return _ok(
        robot_pose=[round(v, 3) for v in sim.robot_pose()],
        current_room=cur_room,
        filtered_room=flt_room,
        available_rooms=rooms_avail,
        held_object=sim.held_object,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
        tray_passengers=sim.objects_on_tray(),
        partial_obs=sim.partial_obs,
        unexplored_closed_containers=_unexplored_containers(sim),
        closed_room_doors=_closed_room_doors(sim),
        items=items,
    )


def get_object_info(
    sim: G1HomeSim,
    object_name: str,
    blackboard: Optional[Any] = None,
) -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{object_name}'", query=object_name)

    prov = get_world_provider(sim, blackboard=blackboard)
    px, py, _, _ = sim.robot_pose()
    apps = sim.meta.get("appliances", {})
    if canon in sim.meta["objects"]:
        if prov.is_vision:
            vmap = getattr(sim, "vision_map", None)
            ent = vmap.get_entry(canon, allow_stale=False) if vmap is not None else None
            if ent is None and not sim.is_holding(canon):
                unexp = prov.unexplored_containers()
                return _err(
                    "NOT_OBSERVED_YET",
                    f"视觉地图中尚未稳定观测到 '{canon}'，请先导航到可能所在家具/容器并调用 scan_view(mode='pan')（或打开容器 {unexp} 后看图确认）",
                    query=canon,
                    unexplored_closed_containers=unexp,
                )
            ometa = sim.meta["objects"][canon]
            pos = np.asarray(ent["est_pos"], dtype=float) if ent is not None else prov.held_object_proprio_pos(canon)
            rec = str(ent.get("est_receptacle") or "HeldByRobot") if ent is not None else "HeldByRobot"
            rm = sim.current_room() if sim.is_holding(canon) else str(ent.get("est_room") or get_room_name(sim.meta, float(pos[0]), float(pos[1])))
            ego = sim.egocentric_point_info(pos)
            dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
            is_tray = bool(ometa.get("is_tray", False))
            extra_tv: Dict[str, Any] = {}
            if is_tray and sim.held_bimanual == "Tray":
                extra_tv["tray_passengers"] = prov.tray_passengers()
            return _ok(
                name=canon,
                kind="object",
                room=rm,
                pickupable=True,
                openable=False,
                receptacle=is_tray,
                is_tray=is_tray,
                requires_bimanual=bool(ometa.get("requires_bimanual", False)),
                grasp_type=ometa.get("grasp_type", "cylindrical_side"),
                location=rec,
                observed_by_vision=True,
                est_confidence=(round(float(ent.get("confidence", 0.0)), 3) if ent is not None else 1.0),
                pose_state=(ent.get("pose_state", "upright") if ent is not None else "held"),
                expected_home=(ent.get("expected_home") if ent is not None else None),
                location_status=(ent.get("location_status", "normal") if ent is not None else "held"),
                anomaly_reason=(ent.get("anomaly_reason", "") if ent is not None else ""),
                held_by=sim.hand_holding(canon),
                held_by_robot=sim.is_holding(canon),
                relative_side=ego["relative_side"],
                left_hand_dist_m=ego["left_hand_dist_m"],
                right_hand_dist_m=ego["right_hand_dist_m"],
                recommended_hand="both" if ometa.get("requires_bimanual") else ego["nearest_hand"],
                distance_m=round(dist, 3),
                position=[round(float(v), 3) for v in pos],
                **extra_tv,
            )
        if not sim.is_object_visible(canon):
            unexp = _unexplored_containers(sim)
            return _err(
                "NOT_VISIBLE",
                f"局部可观测模式下暂未发现 '{canon}'，它可能位于尚未打开探索的容器 {unexp} 内，请先打开相关容器搜索",
                query=canon,
                unexplored_closed_containers=unexp,
            )
        ometa = sim.meta["objects"][canon]
        pos = sim.object_pos(canon)
        rec = sim.infer_object_receptacle(canon)
        rm = sim.current_room() if sim.is_holding(canon) else get_room_name(sim.meta, float(pos[0]), float(pos[1]))
        ego = sim.egocentric_point_info(pos)
        dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
        in_closed = bool(
            rec in sim.meta["receptacles"]
            and sim.meta["receptacles"][rec]["openable"]
            and not sim.is_container_open(rec)
        )
        is_tray = bool(ometa.get("is_tray", False))
        extra_t: Dict[str, Any] = {}
        if is_tray:
            extra_t["tray_passengers"] = sim.objects_on_tray()
        return _ok(
            name=canon,
            kind="object",
            room=rm,
            pickupable=True,
            openable=False,
            receptacle=is_tray,
            is_tray=is_tray,
            requires_bimanual=bool(ometa.get("requires_bimanual", False)),
            grasp_type=ometa.get("grasp_type", "cylindrical_side"),
            location=rec,
            in_closed_container=in_closed,
            held_by=sim.hand_holding(canon),
            held_by_robot=sim.is_holding(canon),
            relative_side=ego["relative_side"],
            left_hand_dist_m=ego["left_hand_dist_m"],
            right_hand_dist_m=ego["right_hand_dist_m"],
            recommended_hand="both" if ometa.get("requires_bimanual") else ego["nearest_hand"],
            distance_m=round(dist, 3),
            position=[round(float(v), 3) for v in pos],
            **extra_t,
        )

    if canon in sim.meta["receptacles"]:
        rec = sim.meta["receptacles"][canon]
        ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
        cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
        ego = sim.egocentric_point_info(np.array([cx, cy, float(az1)], dtype=float))
        dist = math.hypot(cx - px, cy - py)
        toggleable = canon in apps
        is_door = bool(rec.get("is_room_door", False))
        extra: Dict[str, Any] = {}
        if toggleable:
            extra["is_on"] = prov.appliance_on_belief(canon)
        if rec["openable"]:
            extra["open_swing_dir"] = rec.get("open_swing_dir")
            extra["ergonomic_open_hand"] = rec.get("ergonomic_open_hand")
            extra["ergonomic_close_hand"] = rec.get("ergonomic_close_hand")
        return _ok(
            name=canon,
            kind="door" if is_door else "receptacle",
            room=_rec_room(sim, canon, rec),
            pickupable=False,
            openable=bool(rec["openable"]),
            is_room_door=is_door,
            is_open=prov.container_open_belief(canon),
            receptacle=not is_door,
            toggleable=toggleable,
            has_free_slot=(False if is_door else prov.has_free_slot(canon)),
            relative_side=ego["relative_side"],
            left_hand_dist_m=ego["left_hand_dist_m"],
            right_hand_dist_m=ego["right_hand_dist_m"],
            recommended_hand=rec.get("ergonomic_open_hand") if rec["openable"] else ego["nearest_hand"],
            distance_m=round(dist, 3),
            position=[round(cx, 3), round(cy, 3), round(float(az1), 3)],
            **extra,
        )

    app = apps[canon]
    sw = np.array(app["switch_pos"], dtype=float)
    ego = sim.egocentric_point_info(sw)
    dist = math.hypot(float(sw[0]) - px, float(sw[1]) - py)
    return _ok(
        name=canon,
        kind="appliance",
        room=app.get("room", get_room_name(sim.meta, float(sw[0]), float(sw[1]))),
        pickupable=False,
        openable=False,
        receptacle=False,
        toggleable=True,
        is_on=prov.appliance_on_belief(canon),
        relative_side=ego["relative_side"],
        left_hand_dist_m=ego["left_hand_dist_m"],
        right_hand_dist_m=ego["right_hand_dist_m"],
        recommended_hand=ego["nearest_hand"],
        distance_m=round(dist, 3),
        position=[round(float(v), 3) for v in sw],
    )


def navigate_to(sim: G1HomeSim, target_name: str, hand: str = "auto", som_id: Optional[int] = None) -> Dict[str, Any]:
    canon = _resolve_name(sim, target_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{target_name}'")

    px, py, _, _ = sim.robot_pose()
    ost = sim.open_states()
    dock_hand = hand
    locked_via_som = False
    locked_rec_name = ""

    if canon in sim.meta["objects"]:
        if _is_vision_mode(sim):
            vmap = getattr(sim, "vision_map", None)
            if som_id is not None and vmap is not None:
                bound = vmap.bind_som_target(int(som_id), canon)
                if bound is None:
                    return _err("BAD_ARGS", f"当前最新 SoM 帧中不存在编号 som_id={som_id}，请先 inspect_view/scan_view 查看编号")
                locked_via_som = True
                if getattr(sim, "vision_pipeline", None) is not None and hasattr(sim.vision_pipeline, "clear_spot_around"):
                    sim.vision_pipeline.clear_spot_around(bound["est_pos"], radius=0.25)
            ent = vmap.get_entry(canon, allow_stale=False) if vmap is not None else None
            if ent is None:
                unexp = get_world_provider(sim).unexplored_containers()
                return _err(
                    "NOT_OBSERVED_YET",
                    f"视觉模式下尚未看到 '{canon}'，无法直接导航过去。请先 navigate_to 对应家具/区域后调用 scan_view('pan')，或打开容器 {unexp} 搜寻",
                    target=canon,
                    unexplored_closed_containers=unexp,
                )
            ometa = sim.meta["objects"][canon]
            obj_pos = np.asarray(ent["est_pos"], dtype=float)
            rec_name = str(ent.get("est_receptacle") or "Floor")
            locked_rec_name = rec_name
        else:
            if not sim.is_object_visible(canon):
                unexp = _unexplored_containers(sim)
                return _err(
                    "NOT_VISIBLE",
                    f"局部可观测模式下暂未发现 '{canon}'，请先导航并打开未探索的关闭容器 {unexp} 寻找",
                    target=canon,
                    unexplored_closed_containers=unexp,
                )
            ometa = sim.meta["objects"][canon]
            obj_pos = sim.object_pos(canon)
            rec_name = sim.infer_object_receptacle(canon)
        if canon == "Tray" and (sim.held["right"] is not None or sim.held["left"] is not None):
            dock_hand = "right" if sim.held["right"] is not None else "left"
        elif ometa.get("requires_bimanual") or hand == "both":
            dock_hand = "both"
        elif hand in ("right", "left"):
            dock_hand = hand
        else:
            dock_hand = (sim.free_hand(prefer="right") if rec_name == "Microwave" else sim.choose_ergonomic_hand(obj_pos)) or "right"
        gx, gy, gyaw = compute_dock_pose(
            sim.meta,
            canon,
            live_obj_pos=obj_pos,
            live_obj_receptacle=rec_name,
            hand=dock_hand,
            open_states=ost,
            robot_xy=(px, py),
        )
    elif canon in sim.meta["receptacles"]:
        rec = sim.meta["receptacles"][canon]
        if sim.held_bimanual is not None:
            ref_obj: Optional[str] = sim.held_bimanual
            dock_hand = "both"
        elif hand == "both" and sim.held["right"] is not None and sim.held["left"] is not None:
            ref_obj = None
            dock_hand = "both"
        elif hand in ("right", "left") and sim.held[hand] is not None:
            ref_obj = sim.held[hand]
            dock_hand = hand
        elif sim.held["right"] is not None:
            ref_obj = sim.held["right"]
            dock_hand = "right"
        elif sim.held["left"] is not None:
            ref_obj = sim.held["left"]
            dock_hand = "left"
        else:
            ref_obj = None
            dock_hand = hand if hand in ("right", "left") else "right"

        if (not rec["openable"]) and (not rec.get("is_room_door")) and (ref_obj is not None):
            min_clr = 0.38 if dock_hand == "both" else 0.15
            slot = sim.find_free_slot(canon, hand=dock_hand, min_clear=min_clr)
            if slot is None and min_clr > 0.26:
                slot = sim.find_free_slot(canon, hand=dock_hand, min_clear=0.26)
            if slot is not None:
                gx, gy, gyaw = compute_dock_pose(
                    sim.meta,
                    ref_obj,
                    live_obj_pos=np.array([slot[0], slot[1], slot[2]], dtype=float),
                    live_obj_receptacle=canon,
                    hand=dock_hand,
                    open_states=ost,
                    robot_xy=(px, py),
                )
            else:
                gx, gy, gyaw = compute_dock_pose(sim.meta, canon, open_states=ost, robot_xy=(px, py))
        elif canon == "Microwave" and sim.held_object is not None:
            gx, gy, gyaw = (1.01, 1.50, math.pi / 2.0)
        elif canon == "Fridge" and sim.is_container_open("Fridge") and sim.held_object is not None and sim.held_bimanual is None:
            gx, gy, gyaw = (2.46, 1.56, math.pi / 2.0) if dock_hand == "left" else (2.43, 1.58, math.pi / 2.0)
        else:
            gx, gy, gyaw = compute_dock_pose(sim.meta, canon, open_states=ost, robot_xy=(px, py))
            if canon == "Fridge" and (not sim.is_container_open("Fridge")) and sim.held_object is not None:
                gy = min(float(gy), 1.35)
    else:
        dock_hand = hand if hand in ("right", "left") else "right"
        gx, gy, gyaw = compute_dock_pose(sim.meta, canon, hand=dock_hand, open_states=ost, robot_xy=(px, py))

    waypoints = None
    blockers: List[str] = []
    if (
        sim.held_object is not None
        and sim.held_bimanual is None
        and canon in ("KitchenCounter", "SinkCounter", "Stove", "Dishwasher", "Microwave", "Fridge")
        and abs(_wrap_pi(gyaw - math.pi / 2.0)) < 0.25
        and (
            abs(gx - px) > 0.65
            or (canon == "Fridge" and sim.is_container_open("Fridge") and (px < 2.28 or py < 1.32))
        )
    ):
        pre_xy = (gx, 1.25 if canon == "Fridge" else min(gy - 0.30, 1.32))
        if math.hypot(px - pre_xy[0], py - pre_xy[1]) > 0.25:
            wps_pre, _ = sim.planner.plan_with_door_check(
                (px, py), pre_xy, obstacle_pos=sim.obstacle_pos(), open_states=ost,
            )
            wps_tail = sim.planner.plan(
                pre_xy, (gx, gy), obstacle_pos=sim.obstacle_pos(), open_states=ost,
            )
            if wps_pre is not None and wps_tail is not None:
                waypoints = list(wps_pre)
                for pt_t in wps_tail:
                    if not waypoints or math.hypot(pt_t[0] - waypoints[-1][0], pt_t[1] - waypoints[-1][1]) >= 0.08:
                        waypoints.append(pt_t)
    if waypoints is None:
        waypoints, blockers = sim.planner.plan_with_door_check(
            (px, py),
            (gx, gy),
            obstacle_pos=sim.obstacle_pos(),
            open_states=ost,
        )
    if waypoints is None and blockers:
        return _err(
            "DOOR_CLOSED_ON_PATH",
            f"通往 '{canon}' 的必经房门 {blockers} 当前关闭，请先 navigate_to('{blockers[0]}') 并 open_container('{blockers[0]}') 打开房门后再前往 '{canon}'",
            target=canon,
            blocking_doors=blockers,
            current_room=sim.current_room(),
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            robot_position=[round(px, 3), round(py, 3)],
        )
    if waypoints is None:
        return _err(
            "PATH_BLOCKED",
            f"A* 规划不到前往 '{canon}' 停靠位 ({gx:.2f}, {gy:.2f}) 的无碰撞路径",
            target=canon,
            current_room=sim.current_room(),
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            robot_position=[round(px, 3), round(py, 3)],
        )

    sim._sync_hud(hand_note=f"nav->{canon} ({dock_hand})")
    ok, err_code, detail = sim.walk_to_pose((gx, gy), gyaw, waypoints)
    if not ok:
        npx, npy, _, _ = sim.robot_pose()
        return _err(
            err_code,
            detail,
            target=canon,
            current_room=sim.current_room(),
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            robot_position=[round(npx, 3), round(npy, 3)],
        )

    npx, npy, _, nyaw = sim.robot_pose()
    extra_nav: Dict[str, Any] = {}
    if _is_vision_mode(sim):
        if locked_via_som:
            vmap_now = getattr(sim, "vision_map", None)
            if vmap_now is not None and vmap_now.has_object(canon, allow_stale=False):
                extra_nav["target_3d_locked"] = True
                extra_nav["locked_receptacle"] = locked_rec_name
                extra_nav["next_hint"] = (
                    f"已抵达视觉锁定目标 '{canon}' ({locked_rec_name}) 正前方，请立即直接调用 pickup('{canon}') 执行抓取，无需再调用 scan_view"
                )
            else:
                extra_nav["target_3d_locked"] = False
                extra_nav["next_hint"] = (
                    f"抵达途中视觉锁定目标 '{canon}' 变为过期或被清空，请先调用 scan_view('pan' 或 'look_down') 重新确认后再拾取"
                )
        else:
            v_res = _quick_vision_refresh(sim, annotate=False)
            if v_res is not None:
                extra_nav["in_view_detected"] = [
                    {"name": d["name"], "dist_m": d["dist_m"], "est_receptacle": d["est_receptacle"]}
                    for d in v_res["detections"]
                ]
                if v_res["events"]:
                    extra_nav["vision_events"] = v_res["events"]
    return _ok(
        target=canon,
        current_room=sim.current_room(),
        hand_hint=dock_hand,
        robot_pose=[round(npx, 3), round(npy, 3), round(nyaw, 3)],
        waypoints_used=len(waypoints),
        **extra_nav,
    )


def _toggle_container(sim: G1HomeSim, container_name: str, open_it: bool, hand: str = "auto") -> Dict[str, Any]:
    if hand not in ("auto", "right", "left"):
        return _err("BAD_ARGS", f"开关门/抽屉仅支持 hand='auto'|'right'|'left'，实得 '{hand}'")
    canon = _resolve_name(sim, container_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在容器 '{container_name}'")
    if canon not in sim.meta["receptacles"] or not sim.meta["receptacles"][canon]["openable"]:
        return _err("NOT_OPENABLE", f"'{canon}' 不是可开关的容器/抽屉/房门")

    rec = sim.meta["receptacles"][canon]
    vis_mode = _is_vision_mode(sim)
    px, py, _, _ = sim.robot_pose()
    thr = 1.45 if rec.get("is_room_door") else 1.25

    if vis_mode:
        # 视觉模式严格禁止跨房间零成本探测容器真值开关：必须先走近再局部观察判定
        dock_cands = [rec["dock_pose"]]
        if rec.get("open_dock_pose"):
            dock_cands.append(rec["open_dock_pose"])
        if rec.get("dock_pose_alt"):
            dock_cands.append(rec["dock_pose_alt"])
        dist_dock_vis = min(math.hypot(px - float(d[0]), py - float(d[1])) for d in dock_cands)
        if dist_dock_vis > thr:
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 停靠位 {dist_dock_vis:.2f}m (>{thr:.2f}m)，请先 navigate_to('{canon}')",
                container=canon,
                distance_to_dock=round(dist_dock_vis, 3),
            )
        already = sim.is_container_open(canon)
        if open_it and already:
            extra_ao: Dict[str, Any] = {}
            v_res = _quick_vision_refresh(sim, annotate=True, high_recall=True)
            if v_res is not None:
                extra_ao["observed_after_open"] = v_res["detections"]
                if v_res["events"]:
                    extra_ao["vision_events"] = v_res["events"]
                _attach_vlm_image_if_enabled(sim, extra_ao, v_res.get("som_image_b64"))
            return _ok(container=canon, is_open=True, note="already_open", **extra_ao)
        if (not open_it) and (not already):
            return _ok(container=canon, is_open=False, note="already_closed")
    else:
        already = sim.is_container_open(canon)
        if open_it and already:
            revealed = [o for o in sim.meta["objects"] if sim.infer_object_receptacle(o) == canon]
            return _ok(container=canon, is_open=True, note="already_open", revealed_objects=revealed)
        if (not open_it) and (not already):
            return _ok(container=canon, is_open=False, note="already_closed")

    if sim.held_bimanual is not None or sim.free_hand(prefer="right") is None:
        return _err(
            "HANDS_BUSY",
            "双手均被占用，请先放下至少一件物体再开关容器/房门",
            container=canon,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
        )
    if hand in ("right", "left") and sim.held[hand] is not None:
        return _err(
            "HANDS_BUSY",
            f"指定手臂 '{hand}' 正持握 '{sim.held[hand]}'，请先放下或改用另一侧空闲手",
            container=canon,
            hand=hand,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
        )
    if canon == "Fridge" and open_it and (sim.held["right"] is not None or sim.held["left"] is not None):
        held_any = sim.held["right"] or sim.held["left"]
        return _err(
            "HANDS_BUSY",
            f"冰箱门向右大角度外摆，单手持握 '{held_any}' 时拉门易失稳；请先就近 put_down('KitchenCounter') 暂放 '{held_any}'，空手打开 Fridge 后再放入",
            container="Fridge",
            held_right=sim.held["right"],
            held_left=sim.held["left"],
        )

    ost = sim.open_states()
    dx, dy, _ = compute_dock_pose(sim.meta, canon, open_states=ost, robot_xy=(px, py))
    dist_dock = math.hypot(px - dx, py - dy)
    # 房门关闭时可能站在已打开侧停靠位附近；放宽室内房门容差到 1.45m（execute_container 内部会精对位）
    if dist_dock > thr:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>{thr:.2f}m)，请先 navigate_to('{canon}')",
            container=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_container(canon, open_it=open_it, side=hand)
    if not ok:
        return _err(err_code, detail, container=canon, hand=sim.last_used_hand)

    used_hand = sim.last_used_hand
    swing_dir = rec.get("open_swing_dir")
    ergo_hand = rec.get("ergonomic_open_hand" if open_it else "ergonomic_close_hand")
    sim._sync_hud(hand_note=f"{used_hand} ({'open' if open_it else 'close'} {canon})")
    extra: Dict[str, Any] = {
        "hand": used_hand,
        "open_swing_dir": swing_dir,
        "ergonomic_hand": ergo_hand,
    }
    if open_it:
        if _is_vision_mode(sim):
            v_res = _quick_vision_refresh(sim, annotate=True, high_recall=True)
            if v_res is not None:
                extra["observed_after_open"] = v_res["detections"]
                if v_res["events"]:
                    extra["vision_events"] = v_res["events"]
                _attach_vlm_image_if_enabled(sim, extra, v_res.get("som_image_b64"))
        else:
            extra["revealed_objects"] = [o for o in sim.meta["objects"] if sim.infer_object_receptacle(o) == canon]
    elif _is_vision_mode(sim):
        v_res = _quick_vision_refresh(sim, annotate=False)
        if v_res is not None:
            extra["in_view_detected"] = [d["name"] for d in v_res["detections"]]
    return _ok(container=canon, is_open=sim.is_container_open(canon), **extra)


def open_container(sim: G1HomeSim, container_name: str, hand: str = "auto") -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=True, hand=hand)


def close_container(sim: G1HomeSim, container_name: str, hand: str = "auto") -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=False, hand=hand)


def pickup(sim: G1HomeSim, object_name: str, hand: str = "auto", som_id: Optional[int] = None) -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在物体 '{object_name}'")
    if canon not in sim.meta["objects"]:
        return _err("NOT_PICKUPABLE", f"'{canon}' 是固定家具/容器/电器，不可拾取")
    if hand not in ("auto", "right", "left", "both"):
        return _err("BAD_ARGS", f"未知手臂参数 hand='{hand}'，可选 auto/right/left/both")

    vis_mode = _is_vision_mode(sim)
    ometa = sim.meta["objects"][canon]
    wants_bimanual = bool(ometa.get("requires_bimanual", False)) or (hand == "both")

    # 前置校验必须先于低头视觉伺服 (waist_pitch=0.24)，避免双手持托盘或远距误触触发不必要俯身
    if wants_bimanual:
        if not sim.both_hands_free():
            return _err(
                "HANDS_BUSY",
                f"'{canon}' 需要双手协同端持，但当前手部被占用 (右={sim.held['right']}, 左={sim.held['left']}, 双手={sim.held_bimanual})，请先放下",
                object=canon,
                held_right=sim.held["right"],
                held_left=sim.held["left"],
                held_bimanual=sim.held_bimanual,
            )
    elif hand == "auto":
        if sim.held_bimanual is not None:
            return _err(
                "ALREADY_HOLDING",
                f"正双手端持 '{sim.held_bimanual}'，请先 put_down 或 drop",
                held_object=sim.held_object,
                held_bimanual=sim.held_bimanual,
            )
        if sim.held["right"] is not None and sim.held["left"] is not None:
            return _err(
                "ALREADY_HOLDING",
                f"双手均已持物 (右={sim.held['right']}, 左={sim.held['left']})，请先 put_down 或 drop 至少一件",
                held_object=sim.held_object,
                held_right=sim.held["right"],
                held_left=sim.held["left"],
            )
    elif hand in ("right", "left"):
        if sim.held_bimanual is not None or sim.held[hand] is not None:
            return _err(
                "ALREADY_HOLDING",
                f"{'右' if hand == 'right' else '左'}手已被占用 (held={sim.held_bimanual or sim.held[hand]})",
                held_object=sim.held_object,
                held_right=sim.held["right"],
                held_left=sim.held["left"],
                held_bimanual=sim.held_bimanual,
            )

    target_pos_override: Optional[np.ndarray] = None
    target_rec_override: Optional[str] = None
    if vis_mode:
        vmap = getattr(sim, "vision_map", None)
        if som_id is not None and vmap is not None:
            bound = vmap.bind_som_target(int(som_id), canon)
            if bound is None:
                return _err("BAD_ARGS", f"当前最新 SoM 帧中不存在编号 som_id={som_id}，请先 inspect_view/scan_view 查看编号")
            if getattr(sim, "vision_pipeline", None) is not None and hasattr(sim.vision_pipeline, "clear_spot_around"):
                sim.vision_pipeline.clear_spot_around(bound["est_pos"], radius=0.25)
        ent = vmap.get_entry(canon, allow_stale=False) if vmap is not None else None
        if ent is None:
            unexp = get_world_provider(sim).unexplored_containers()
            return _err(
                "NOT_OBSERVED_YET",
                f"视觉地图中尚未观测到 '{canon}'，请先导航到目标区域调用 scan_view('pan')/scan_view('look_down') 确认其位置",
                object=canon,
                unexplored_closed_containers=unexp,
            )
        obj_pos_pre = np.asarray(ent["est_pos"], dtype=float).copy()
        rec_pre = str(ent.get("est_receptacle") or "Floor")
        px_pre, py_pre, _, _ = sim.robot_pose()
        side_pre = "both" if wants_bimanual else (
            hand if hand in ("right", "left") else (
                (sim.free_hand(prefer="right") if rec_pre == "Microwave" else sim.choose_ergonomic_hand(obj_pos_pre)) or "right"
            )
        )
        # 零 GT 泄露守卫：先依据静态先验/视觉估计检查 TOO_FAR，再在近距查询容器开闭状态
        cand_ost_list = (
            [{rec_pre: False}, {rec_pre: True}]
            if (rec_pre in sim.meta["receptacles"] and sim.meta["receptacles"][rec_pre].get("openable"))
            else [{}]
        )
        dist_dock_pre = min(
            math.hypot(px_pre - cx, py_pre - cy)
            for cx, cy, _ in (
                compute_dock_pose(
                    sim.meta, canon, live_obj_pos=obj_pos_pre, live_obj_receptacle=rec_pre,
                    hand=side_pre, open_states=cand_ost, robot_xy=(px_pre, py_pre),
                )
                for cand_ost in cand_ost_list
            )
        )
        dist_obj_pre = math.hypot(px_pre - float(obj_pos_pre[0]), py_pre - float(obj_pos_pre[1]))
        if dist_dock_pre > 0.50 and not (rec_pre == "Floor" and dist_obj_pre <= 0.78):
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 停靠位 {dist_dock_pre:.2f}m (>0.50m)，请先 navigate_to('{canon}')",
                object=canon,
                distance_to_dock=round(dist_dock_pre, 3),
            )
        if rec_pre in sim.meta["receptacles"] and sim.meta["receptacles"][rec_pre]["openable"]:
            if not sim.is_container_open(rec_pre):
                return _err(
                    "OBJECT_IN_CLOSED_CONTAINER",
                    f"'{canon}' 位于关闭的容器 '{rec_pre}' 内，请先 open_container('{rec_pre}')",
                    object=canon,
                    container=rec_pre,
                )
        # 若未由 VLM 通过 som_id 显式纠偏，则执行近距视觉伺服复核刷新 3D 坐标
        if som_id is None and not ent.get("vlm_rebound_from"):
            prev_rec = rec_pre
            prev_obs = int(ent.get("obs_count", 0))
            _quick_vision_refresh(sim, annotate=False)
            ent_fresh = vmap.get_entry(canon, allow_stale=False)
            if ent_fresh is None:
                return _err(
                    "NOT_OBSERVED_YET",
                    f"近距复核后 '{canon}' 已不在原观测位（已被深度清空/失效），请重新 scan_view 确认",
                    object=canon,
                )
            ent = ent_fresh
            # 地面物体近距容易跌出水平视野下缘：若平视未刷新到则低头 0.24 rad 做一次近距视觉伺服重瞄
            if (
                prev_rec == "Floor"
                and int(ent.get("obs_count", 0)) == prev_obs
                and sim.held_bimanual is None
                and getattr(sim, "vision_pipeline", None) is not None
            ):
                from sim.ik_arm import strip_waist
                px_r, py_r, _, yaw_r = sim.robot_pose()
                other_keep: Dict[str, float] = {}
                for sd in ("right", "left"):
                    if sim.held[sd] is not None:
                        cg = sim.single_carry_goals.get(sd)
                        other_keep.update(strip_waist(cg if cg else sim._arm_carry(sd)))
                try:
                    sim.hold_station(
                        0.45,
                        hold_xy=(px_r, py_r),
                        hold_yaw=yaw_r,
                        act_goals={**other_keep, "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.24},
                        precise=True,
                        quiet_stance=True,
                    )
                    _quick_vision_refresh(sim, annotate=False)
                    ent_ld = vmap.get_entry(canon, allow_stale=False)
                    if ent_ld is None:
                        return _err(
                            "NOT_OBSERVED_YET",
                            f"低头近距复核后 '{canon}' 已不在原观测位（已被深度清空/失效），请重新 scan_view 确认",
                            object=canon,
                        )
                    ent = ent_ld
                finally:
                    sim.hold_station(
                        0.32,
                        hold_xy=(px_r, py_r),
                        hold_yaw=yaw_r,
                        act_goals={**other_keep, "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
                        precise=True,
                        quiet_stance=True,
                    )
        obj_pos = np.asarray(ent["est_pos"], dtype=float).copy()
        rec_name = str(ent.get("est_receptacle") or "Floor")
        target_pos_override = obj_pos
        target_rec_override = rec_name
    else:
        if not sim.is_object_visible(canon):
            unexp = _unexplored_containers(sim)
            return _err(
                "NOT_VISIBLE",
                f"局部可观测模式下暂未发现 '{canon}'，请先导航并打开未探索容器 {unexp} 寻找",
                object=canon,
                unexplored_closed_containers=unexp,
            )
        obj_pos = sim.object_pos(canon)
        rec_name = sim.infer_object_receptacle(canon)
    ego = sim.egocentric_point_info(obj_pos)

    if wants_bimanual:
        use_side = "both"
        hand_reason = "bimanual"
    elif hand == "auto":
        use_side = sim.free_hand(prefer="right") if rec_name == "Microwave" else sim.choose_ergonomic_hand(obj_pos)
        if use_side is None:
            return _err(
                "ALREADY_HOLDING",
                f"双手均已持物 (右={sim.held['right']}, 左={sim.held['left']})，请先 put_down 或 drop 至少一件",
                held_object=sim.held_object,
                held_right=sim.held["right"],
                held_left=sim.held["left"],
            )
        if sim.force_fixed_right:
            hand_reason = "fixed_right_baseline"
        elif rec_name == "Microwave" and use_side == "right":
            hand_reason = "cavity_clear_right (Microwave)"
        elif sim.both_hands_free():
            hand_reason = f"ergonomic_{use_side} (side={ego['relative_side']})"
        else:
            hand_reason = "only_free_hand"
    else:
        use_side = hand
        hand_reason = "explicit"

    px, py, _, _ = sim.robot_pose()
    if vis_mode:
        cand_ost_list = (
            [{rec_name: False}, {rec_name: True}]
            if (rec_name in sim.meta["receptacles"] and sim.meta["receptacles"][rec_name].get("openable"))
            else [{}]
        )
        dist_dock = min(
            math.hypot(px - cx, py - cy)
            for cx, cy, _ in (
                compute_dock_pose(
                    sim.meta, canon, live_obj_pos=obj_pos, live_obj_receptacle=rec_name,
                    hand=use_side, open_states=cand_ost, robot_xy=(px, py),
                )
                for cand_ost in cand_ost_list
            )
        )
        dist_obj = math.hypot(px - float(obj_pos[0]), py - float(obj_pos[1]))
        if dist_dock > 0.50 and not (rec_name == "Floor" and dist_obj <= 0.78):
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>0.50m)，请先 navigate_to('{canon}')",
                object=canon,
                distance_to_dock=round(dist_dock, 3),
            )
        if rec_name in sim.meta["receptacles"] and sim.meta["receptacles"][rec_name]["openable"]:
            if not sim.is_container_open(rec_name):
                return _err(
                    "OBJECT_IN_CLOSED_CONTAINER",
                    f"'{canon}' 位于关闭的容器 '{rec_name}' 内，请先 open_container('{rec_name}')",
                    object=canon,
                    container=rec_name,
                )
        ost = sim.open_states()
        dx, dy, dyaw = compute_dock_pose(
            sim.meta,
            canon,
            live_obj_pos=obj_pos,
            live_obj_receptacle=rec_name,
            hand=use_side,
            open_states=ost,
            robot_xy=(px, py),
        )
    else:
        if rec_name in sim.meta["receptacles"] and sim.meta["receptacles"][rec_name]["openable"]:
            if not sim.is_container_open(rec_name):
                return _err(
                    "OBJECT_IN_CLOSED_CONTAINER",
                    f"'{canon}' 位于关闭的容器 '{rec_name}' 内，请先 open_container('{rec_name}')",
                    object=canon,
                    container=rec_name,
                )
        ost = sim.open_states()
        dx, dy, dyaw = compute_dock_pose(
            sim.meta,
            canon,
            live_obj_pos=obj_pos,
            live_obj_receptacle=rec_name,
            hand=use_side,
            open_states=ost,
            robot_xy=(px, py),
        )
        dist_dock = math.hypot(px - dx, py - dy)
        dist_obj = math.hypot(px - float(obj_pos[0]), py - float(obj_pos[1]))
        if dist_dock > 0.50 and not (rec_name == "Floor" and dist_obj <= 0.78):
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>0.50m)，请先 navigate_to('{canon}')",
                object=canon,
                distance_to_dock=round(dist_dock, 3),
            )

    if use_side == "both":
        _, _, _, pyaw_cur = sim.robot_pose()
        yaw_err = abs(((dyaw - pyaw_cur + math.pi) % (2.0 * math.pi)) - math.pi)
        if dist_dock > 0.12 or yaw_err > 0.12:
            if dist_dock > 0.28:
                wps = sim.planner.plan((px, py), (dx, dy), obstacle_pos=sim.obstacle_pos(), open_states=ost)
                if wps is not None:
                    ok_w, err_w, det_w = sim.walk_to_pose((dx, dy), dyaw, wps)
                    if not ok_w:
                        return _err(err_w, det_w, object=canon, hand=use_side)
            elif not ometa.get("is_tray"):
                if not sim.hold_station(0.65, hold_xy=(dx, dy), hold_yaw=dyaw, precise=True, quiet_stance=False):
                    return _err("ROBOT_FALLEN", "双手抓取对正时失稳", object=canon, hand=use_side)

    sim._sync_hud(hand_note=f"{use_side}: {hand_reason}")
    ok, err_code, detail = sim.execute_pickup(
        canon,
        side=use_side,
        target_pos_override=target_pos_override,
        target_rec_override=target_rec_override,
    )
    if not ok:
        err_extra: Dict[str, Any] = {}
        if vis_mode:
            v_fail = _quick_vision_refresh(sim, annotate=True, high_recall=True)
            if v_fail is not None:
                _attach_vlm_image_if_enabled(sim, err_extra, v_fail.get("som_image_b64"))
        return _err(err_code, detail, object=canon, hand=use_side, **err_extra)

    if vis_mode and getattr(sim, "vision_map", None) is not None:
        prev_held_ent = sim.vision_map.get_entry(canon, allow_stale=True)
        if prev_held_ent is not None and getattr(sim, "vision_pipeline", None) is not None and hasattr(sim.vision_pipeline, "clear_spot_around"):
            sim.vision_pipeline.clear_spot_around(prev_held_ent["est_pos"], radius=0.25)
        sim.vision_map.mark_held(canon, sim.current_room())

    extra: Dict[str, Any] = {"squat_pickup": bool(rec_name == "Floor" or float(obj_pos[2]) < 0.26)}
    if vis_mode:
        extra["used_vision_3d_pos"] = [round(float(v), 3) for v in obj_pos]
    if ometa.get("is_tray") and ((not vis_mode) or sim.held_bimanual == "Tray"):
        extra["tray_passengers"] = sim.objects_on_tray()
    return _ok(
        object=canon,
        hand=use_side,
        hand_reason=hand_reason,
        relative_side=ego["relative_side"],
        held_object=sim.held_object,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
        **extra,
    )


def _resolve_putdown_target(sim: G1HomeSim, hand: str, object_name: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    if sim.held_bimanual is not None:
        if object_name and (_resolve_name(sim, object_name) != sim.held_bimanual):
            return None, None, _err("NOT_HOLDING", f"当前双手端持的是 '{sim.held_bimanual}'，并非 '{object_name}'")
        return "both", sim.held_bimanual, None

    if object_name:
        canon_obj = _resolve_name(sim, object_name)
        s = sim.hand_holding(canon_obj) if canon_obj else None
        if s is None:
            return None, None, _err("NOT_HOLDING", f"当前未持有 '{object_name}' (右={sim.held['right']}, 左={sim.held['left']})")
        return s, canon_obj, None

    if hand in ("right", "left"):
        if sim.held[hand] is None:
            return None, None, _err("NOT_HOLDING", f"{'右' if hand == 'right' else '左'}手当前空置，无物体可放")
        return hand, sim.held[hand], None

    if hand == "auto":
        if sim.held["right"] is not None:
            return "right", sim.held["right"], None
        if sim.held["left"] is not None:
            return "left", sim.held["left"], None
        return None, None, _err("NOT_HOLDING", "当前未持有任何物体，无法放置")

    return None, None, _err("BAD_ARGS", f"未知手臂参数 hand='{hand}'")


def put_down(
    sim: G1HomeSim,
    receptacle_name: str,
    hand: str = "auto",
    object_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not sim.is_holding():
        return _err("NOT_HOLDING", "当前未持有任何物体，无法放置")
    canon = _resolve_name(sim, receptacle_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在承载体 '{receptacle_name}'")

    vis_mode = _is_vision_mode(sim)
    is_tray_target = (canon == "Tray")
    if not is_tray_target:
        if canon not in sim.meta["receptacles"] or sim.meta["receptacles"][canon].get("is_room_door"):
            return _err("NOT_A_RECEPTACLE", f"'{canon}' 不是可放置物体的承载体")
        if (not vis_mode) and sim.meta["receptacles"][canon]["openable"] and not sim.is_container_open(canon):
            return _err(
                "RECEPTACLE_CLOSED",
                f"承载体 '{canon}' 当前关闭，请先 open_container('{canon}')",
                receptacle=canon,
            )

    use_side, placed_obj, err_res = _resolve_putdown_target(sim, hand=hand, object_name=object_name)
    if err_res is not None or use_side is None or placed_obj is None:
        return err_res or _err("NOT_HOLDING", "未找到可放置的已持物体")

    tray_ent = None
    if is_tray_target:
        if placed_obj == "Tray" or sim.is_holding("Tray"):
            return _err("BAD_ARGS", "正端持托盘或目标为托盘本身，请先将 Tray 放到桌台再向其装载物品")
        if use_side == "both" or sim.meta["objects"][placed_obj].get("requires_bimanual"):
            return _err("BAD_ARGS", f"'{placed_obj}' 需双手端持，不能装载进托盘 Tray")
        if vis_mode:
            vmap = getattr(sim, "vision_map", None)
            tray_ent = vmap.get_entry("Tray", allow_stale=False) if vmap is not None else None
            if tray_ent is None:
                return _err(
                    "NOT_OBSERVED_YET",
                    "视觉模式下尚未观测到托盘 'Tray'，请先导航到可能区域并调用 scan_view('pan') 确认托盘位置",
                    receptacle="Tray",
                )

    px, py, _, _ = sim.robot_pose()
    if vis_mode:
        # 零 GT 泄露守卫：视觉模式下先按先验停靠位校验 TOO_FAR，再在近距查询容器开闭状态与空槽
        if is_tray_target and tray_ent is not None:
            tray_pos_pre = np.asarray(tray_ent["est_pos"], dtype=float)
            tray_host_pre = str(tray_ent.get("est_receptacle") or "KitchenCounter")
            dx_pre, dy_pre, _ = compute_dock_pose(
                sim.meta, "Tray", live_obj_pos=tray_pos_pre, live_obj_receptacle=tray_host_pre,
                hand=use_side, open_states={}, robot_xy=(px, py),
            )
            dist_pre = math.hypot(px - dx_pre, py - dy_pre)
            dist_thr_pre = 1.25
        else:
            rmeta_pre = sim.meta["receptacles"][canon]
            cand_docks = [rmeta_pre["dock_pose"]]
            if rmeta_pre.get("open_dock_pose"):
                cand_docks.append(rmeta_pre["open_dock_pose"])
            dx0, dy0, _ = compute_dock_pose(sim.meta, canon, open_states={}, robot_xy=(px, py))
            cand_docks.append([dx0, dy0, 0.0])
            dist_pre = min(math.hypot(px - float(dp[0]), py - float(dp[1])) for dp in cand_docks)
            dist_thr_pre = 1.15
        if dist_pre > dist_thr_pre:
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 停靠位 {dist_pre:.2f}m (>{dist_thr_pre:.2f}m)，请先 navigate_to('{canon}')",
                receptacle=canon,
                distance_to_dock=round(dist_pre, 3),
            )
        if (not is_tray_target) and sim.meta["receptacles"][canon]["openable"] and not sim.is_container_open(canon):
            return _err(
                "RECEPTACLE_CLOSED",
                f"承载体 '{canon}' 当前关闭，请先 open_container('{canon}')",
                receptacle=canon,
            )

    min_clr = 0.10 if is_tray_target else (0.38 if use_side == "both" else 0.15)
    slot = sim.find_free_slot(canon, hand=use_side, min_clear=min_clr)
    if slot is None and min_clr > 0.26:
        slot = sim.find_free_slot(canon, hand=use_side, min_clear=0.26)
    if slot is None:
        return _err("RECEPTACLE_FULL", f"承载体 '{canon}' 的所有预设放置槽位均已被占用", receptacle=canon)

    ost = sim.open_states()
    if is_tray_target:
        if vis_mode and tray_ent is not None:
            tray_pos = np.asarray(tray_ent["est_pos"], dtype=float)
            tray_host = str(tray_ent.get("est_receptacle") or "KitchenCounter")
        else:
            tray_pos = sim.object_pos("Tray")
            tray_host = sim.infer_object_receptacle("Tray")
        dx_rec, dy_rec, dyaw_rec = compute_dock_pose(
            sim.meta, "Tray", live_obj_pos=tray_pos, live_obj_receptacle=tray_host,
            hand=use_side, open_states=ost, robot_xy=(px, py),
        )
        sdx, sdy, sdyaw = compute_dock_pose(
            sim.meta, "Tray", live_obj_pos=np.array(slot, dtype=float), live_obj_receptacle=tray_host,
            hand=use_side, open_states=ost, robot_xy=(px, py),
        )
        dist_thr = 1.25
    else:
        dx_rec, dy_rec, _ = compute_dock_pose(sim.meta, canon, open_states=ost, robot_xy=(px, py))
        sdx, sdy, sdyaw = compute_dock_pose(
            sim.meta,
            placed_obj,
            live_obj_pos=np.array([slot[0], slot[1], slot[2]], dtype=float),
            live_obj_receptacle=canon,
            hand=use_side,
            open_states=ost,
            robot_xy=(px, py),
        )
        dist_thr = 1.15

    dist_dock = min(math.hypot(px - dx_rec, py - dy_rec), math.hypot(px - sdx, py - sdy))
    if dist_dock > dist_thr:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>{dist_thr:.2f}m)，请先 navigate_to('{canon}')",
            receptacle=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    # 双手协同端持非密封台面时，自动正对可用空槽中心位以保证 16-DoF IK 左右对称可达
    if use_side == "both" and (not is_tray_target) and (not sim.meta["receptacles"][canon]["openable"]):
        need_realign_b = math.hypot(px - sdx, py - sdy) > 0.14
        if placed_obj == "Tray":
            _, _, _, pyaw_now = sim.robot_pose()
            uf_x, uf_y = math.cos(sdyaw), math.sin(sdyaw)
            ur_x, ur_y = math.sin(sdyaw), -math.cos(sdyaw)
            d_sx, d_sy = float(slot[0]) - px, float(slot[1]) - py
            fwd_slot = d_sx * uf_x + d_sy * uf_y
            lat_slot = d_sx * ur_x + d_sy * ur_y
            yaw_err_b = abs(_wrap_pi(sdyaw - pyaw_now))
            need_realign_b = (abs(lat_slot) > 0.14 or fwd_slot < 0.40 or fwd_slot > 0.66 or yaw_err_b > 0.35)
        if need_realign_b:
            wps = sim.planner.plan(
                (px, py),
                (sdx, sdy),
                obstacle_pos=sim.obstacle_pos(),
                open_states=ost,
            )
            if wps is None:
                return _err("PATH_BLOCKED", f"A* 无法对正 '{canon}' 槽位 ({sdx:.2f}, {sdy:.2f})", receptacle=canon)
            ok_w, err_w, det_w = sim.walk_to_pose((sdx, sdy), sdyaw, wps)
            if not ok_w:
                return _err(err_w, det_w, object=placed_obj, receptacle=canon)
    elif is_tray_target and math.hypot(px - dx_rec, py - dy_rec) > 0.22:
        wps = sim.planner.plan(
            (px, py),
            (dx_rec, dy_rec),
            obstacle_pos=sim.obstacle_pos(),
            open_states=ost,
        )
        if wps is None:
            return _err("PATH_BLOCKED", f"A* 无法横向对正托盘 ({dx_rec:.2f}, {dy_rec:.2f})", receptacle=canon)
        ok_w, err_w, det_w = sim.walk_to_pose((dx_rec, dy_rec), dyaw_rec, wps)
        if not ok_w:
            return _err(err_w, det_w, object=placed_obj, receptacle=canon)
    elif (not is_tray_target) and (not sim.meta["receptacles"][canon]["openable"]):
        px_c, py_c, _, pyaw_c = sim.robot_pose()
        ax0, ax1, ay0, ay1 = sim.meta["receptacles"][canon]["aabb"][:4]
        u_fx, u_fy = math.cos(sdyaw), math.sin(sdyaw)
        if u_fy > 0.7:
            front_gap = float(ay0) - py_c
        elif u_fy < -0.7:
            front_gap = py_c - float(ay1)
        elif u_fx > 0.7:
            front_gap = float(ax0) - px_c
        elif u_fx < -0.7:
            front_gap = px_c - float(ax1)
        else:
            front_gap = 1.0
        too_close = front_gap < 0.22
        if abs(_wrap_pi(sdyaw - pyaw_c)) > 0.65 or math.hypot(px_c - sdx, py_c - sdy) > 0.42:
            wps = sim.planner.plan(
                (px_c, py_c),
                (sdx, sdy),
                obstacle_pos=sim.obstacle_pos(),
                open_states=ost,
            ) or [(sdx, sdy)]
            ok_w, err_w, det_w = sim.walk_to_pose((sdx, sdy), sdyaw, wps)
            if not ok_w:
                return _err(err_w, det_w, object=placed_obj, receptacle=canon)
        elif too_close:
            if not sim.hold_station(0.55, hold_xy=(sdx, sdy), hold_yaw=sdyaw, precise=True, quiet_stance=False):
                return _err("ROBOT_FALLEN", "放置前退离台面边缘时失稳", object=placed_obj, receptacle=canon, hand=use_side)

    sim._sync_hud(hand_note=f"put {placed_obj} -> {canon} ({use_side})")
    ok, err_code, detail = sim.execute_put_down(slot, placed_obj, rec_name=canon, side=use_side)
    if not ok:
        err_extra: Dict[str, Any] = {}
        if err_code == "PLACE_FAILED" and _is_vision_mode(sim):
            if getattr(sim, "vision_map", None) is not None and hasattr(sim.vision_map, "mark_dropped"):
                px_f, py_f, _, pyaw_f = sim.robot_pose()
                est_drop_f = np.array([px_f + 0.35 * math.cos(pyaw_f), py_f + 0.35 * math.sin(pyaw_f), 0.08], dtype=float)
                sim.vision_map.mark_dropped(placed_obj, est_drop_f, sim.current_room())
            v_fail = _quick_vision_refresh(sim, annotate=True)
            if v_fail is not None:
                _attach_vlm_image_if_enabled(sim, err_extra, v_fail.get("som_image_b64"))
        return _err(err_code, detail, object=placed_obj, receptacle=canon, hand=use_side, **err_extra)
    extra_p: Dict[str, Any] = {}
    if _is_vision_mode(sim):
        if getattr(sim, "vision_map", None) is not None:
            sim.vision_map.mark_placed(placed_obj, canon, np.asarray(slot, dtype=float), sim.current_room())
        v_after = _quick_vision_refresh(sim, annotate=True)
        if v_after is not None:
            extra_p["in_view_after_place"] = [d["name"] for d in v_after["detections"]]
            _attach_vlm_image_if_enabled(sim, extra_p, v_after.get("som_image_b64"))
        if is_tray_target and getattr(sim, "vision_map", None) is not None:
            ent_tray_post = sim.vision_map.get_entry("Tray", allow_stale=True)
            if ent_tray_post is not None and ent_tray_post.get("stale"):
                ent_tray_post["stale"] = False
                ent_tray_post["miss_count"] = 0
    if (is_tray_target or placed_obj == "Tray") and ((not vis_mode) or sim.held_bimanual == "Tray"):
        extra_p["tray_passengers"] = sim.objects_on_tray()
    return _ok(
        object=placed_obj,
        hand=use_side,
        receptacle=canon,
        slot=slot,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
        **extra_p,
    )


def drop(sim: G1HomeSim, hand: str = "auto") -> Dict[str, Any]:
    if not sim.is_holding():
        return _err("NOT_HOLDING", "当前未持有任何物体，无需原地放下")
    if sim.held_bimanual is not None:
        use_side = "both"
        dropped_obj = sim.held_bimanual
    elif hand in ("right", "left"):
        if sim.held[hand] is None:
            return _err("NOT_HOLDING", f"{'右' if hand == 'right' else '左'}手当前空置")
        use_side = hand
        dropped_obj = sim.held[hand]
    elif hand == "auto":
        use_side = "right" if sim.held["right"] is not None else "left"
        dropped_obj = sim.held[use_side]
    else:
        return _err("BAD_ARGS", f"未知手臂参数 hand='{hand}'")

    assert dropped_obj is not None
    ok, err_code, detail = sim.execute_drop(side=use_side)
    if not ok:
        return _err(err_code, detail, object=dropped_obj, hand=use_side)
    if _is_vision_mode(sim):
        px, py, _, pyaw = sim.robot_pose()
        est_drop = np.array([px + 0.35 * math.cos(pyaw), py + 0.35 * math.sin(pyaw), 0.08], dtype=float)
        if getattr(sim, "vision_map", None) is not None and hasattr(sim.vision_map, "mark_dropped"):
            sim.vision_map.mark_dropped(dropped_obj, est_drop, sim.current_room())
        drop_loc = "Floor"
    else:
        drop_loc = sim.infer_object_receptacle(dropped_obj)
    return _ok(
        object=dropped_obj,
        hand=use_side,
        location=drop_loc,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
    )


def toggle_appliance(sim: G1HomeSim, appliance_name: str, state: Any = "on", hand: str = "auto") -> Dict[str, Any]:
    if hand not in ("auto", "right", "left"):
        return _err("BAD_ARGS", f"拨动电器开关仅支持 hand='auto'|'right'|'left'，实得 '{hand}'")
    canon = _resolve_name(sim, appliance_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在电器 '{appliance_name}'")
    apps = sim.meta.get("appliances", {})
    if canon not in apps:
        return _err("NOT_TOGGLEABLE", f"'{canon}' 不是可开关控制的交互电器（支持: {list(apps.keys())}）")

    if isinstance(state, bool):
        turn_on = state
    elif isinstance(state, str):
        s_low = state.strip().lower()
        if s_low in ("on", "true", "1", "open", "start"):
            turn_on = True
        elif s_low in ("off", "false", "0", "close", "stop"):
            turn_on = False
        else:
            return _err("BAD_ARGS", f"未知电器开关状态 '{state}'，请传 'on' 或 'off'")
    else:
        return _err("BAD_ARGS", f"未知电器开关状态 '{state}'")

    px, py, _, _ = sim.robot_pose()
    candidates = [apps[canon]["dock_pose"]]
    if canon in sim.meta["receptacles"]:
        candidates.append(sim.meta["receptacles"][canon]["dock_pose"])
    dist_dock = min(math.hypot(px - float(d[0]), py - float(d[1])) for d in candidates)

    if _is_vision_mode(sim):
        if dist_dock > 1.15:
            return _err(
                "TOO_FAR",
                f"距 '{canon}' 开关停靠位 {dist_dock:.2f}m (>1.15m)，请先 navigate_to('{canon}')",
                appliance=canon,
                distance_to_dock=round(dist_dock, 3),
            )
        cur = sim.is_appliance_on(canon)
        if cur == turn_on:
            return _ok(appliance=canon, is_on=cur, note="already_in_target_state")
    else:
        cur = sim.is_appliance_on(canon)
        if cur == turn_on:
            return _ok(appliance=canon, is_on=cur, note="already_in_target_state")

    if sim.held_bimanual is not None or sim.free_hand(prefer="right") is None:
        return _err(
            "HANDS_BUSY",
            f"双手均被占用，请先放下至少一件物体再操作 '{canon}'",
            appliance=canon,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
        )
    if hand in ("right", "left") and sim.held[hand] is not None:
        return _err(
            "HANDS_BUSY",
            f"指定手臂 '{hand}' 正持握 '{sim.held[hand]}'，请先放下或改用另一侧空闲手",
            appliance=canon,
            hand=hand,
        )

    if dist_dock > 1.15:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 开关停靠位 {dist_dock:.2f}m (>1.15m)，请先 navigate_to('{canon}')",
            appliance=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_toggle_appliance(canon, turn_on=turn_on, side=hand)
    if not ok:
        return _err(err_code, detail, appliance=canon, hand=sim.last_used_hand)
    sim._sync_hud(hand_note=f"{sim.last_used_hand} (toggle {canon} -> {'on' if turn_on else 'off'})")
    return _ok(appliance=canon, is_on=sim.is_appliance_on(canon), hand=sim.last_used_hand)


def transfer_hand(sim: G1HomeSim, from_hand: str = "auto", to_hand: str = "auto") -> Dict[str, Any]:
    """身前双手空中交接，将轻小物品从一手交至另一空闲手。"""
    if sim.held_bimanual is not None:
        return _err("BIMANUAL_HOLDING", f"当前正双手协同端持 '{sim.held_bimanual}'，无需也不可执行单手交接", held_bimanual=sim.held_bimanual)

    fh = str(from_hand or "auto").lower()
    th = str(to_hand or "auto").lower()
    if fh not in ("auto", "right", "left") or th not in ("auto", "right", "left"):
        return _err("BAD_ARGS", f"transfer_hand 仅支持 auto/right/left，实得 from_hand={from_hand!r}, to_hand={to_hand!r}")

    if fh == "auto":
        if sim.held["right"] is not None:
            fh = "right"
        elif sim.held["left"] is not None:
            fh = "left"
        else:
            return _err("NOT_HOLDING", "双手均空置，无物体可交接")
    if th == "auto":
        th = "left" if fh == "right" else "right"

    if fh == th:
        return _err("BAD_ARGS", f"交出侧与接收侧不能相同 ({fh} -> {th})")
    obj_name = sim.held.get(fh)
    if obj_name is None:
        return _err("NOT_HOLDING", f"{fh} 手当前空置，无物体可交出", held_right=sim.held["right"], held_left=sim.held["left"])
    if sim.held.get(th) is not None:
        return _err("ALREADY_HOLDING", f"接收侧 {th} 手已被 '{sim.held[th]}' 占用，请先腾空", held_right=sim.held["right"], held_left=sim.held["left"])

    sim._sync_hud(hand_note=f"handover {fh}->{th}: {obj_name}")
    ok, err_code, detail = sim.execute_transfer_hand(fh, th)
    if not ok:
        return _err(err_code, detail, object=obj_name, from_hand=fh, to_hand=th)
    return _ok(
        object=obj_name,
        from_hand=fh,
        to_hand=th,
        held_object=sim.held_object,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
    )


def inspect_view(sim: G1HomeSim, include_image: bool = False) -> Dict[str, Any]:
    """用机器人第一人称头部相机 head_cam 观察当前视场内物体、容器及可选截图。"""
    if _is_vision_mode(sim):
        want_img = (sim.perception_mode == "vision") and (include_image is not False)
        v_res = _quick_vision_refresh(sim, annotate=want_img, high_recall=True)
        if v_res is None:
            return _err("VISION_UNAVAILABLE", "视觉感知管道尚未挂载")
        extra_v: Dict[str, Any] = {
            "current_room": sim.current_room(),
            "perception_mode": sim.perception_mode,
            "detections": v_res["detections"],
            "latency_ms": v_res["latency_ms"],
        }
        if v_res["events"]:
            extra_v["vision_events"] = v_res["events"]
        if want_img:
            _attach_vlm_image_if_enabled(sim, extra_v, v_res.get("som_image_b64"))
        return _ok(**extra_v)
    fov = sim.get_head_cam_fov_items()
    extra: Dict[str, Any] = {}
    if bool(include_image):
        extra["_image_b64"] = sim.render_head_cam_jpeg_b64()
        extra["image_captured"] = True
    return _ok(**fov, **extra)


def scan_view(sim: G1HomeSim, mode: str = "pan") -> Dict[str, Any]:
    """驱动 G1 真实 3-DoF 腰部关节主动转动扫视，采集多视角 RGB-D 并更新持久 3D 视觉地图。"""
    m_low = str(mode or "pan").strip().lower()
    ok, err_code, detail, frames = sim.execute_scan_view(mode=m_low)
    if not ok:
        return _err(err_code, detail, mode=m_low)
    if _is_vision_mode(sim) and getattr(sim, "vision_pipeline", None) is not None:
        want_img = (sim.perception_mode == "vision")
        res = sim.vision_pipeline.perceive_frames(frames, annotate_best=want_img)
        extra_s: Dict[str, Any] = {}
        if want_img:
            _attach_vlm_image_if_enabled(sim, extra_s, res.get("som_image_b64"))
        return _ok(
            mode=m_low,
            current_room=sim.current_room(),
            views=res["views"],
            vision_events=res["events"],
            vision_map_objects=res["vision_map_objects"],
            detected_anomalies=(sim.vision_map.get_anomalies() if sim.vision_map is not None else []),
            **extra_s,
        )
    fov = sim.get_head_cam_fov_items()
    return _ok(mode=m_low, views=[{"view_tag": "front", **fov}])


def update_plan(
    sim: G1HomeSim,
    goal_summary: str,
    subtasks: List[Dict[str, Any]],
    blackboard: Optional[Any] = None,
) -> Dict[str, Any]:
    """显式更新 /goal 长任务规划清单并同步至工作记忆黑板与 PiP HUD。"""
    norm: List[Dict[str, str]] = []
    for idx, st in enumerate(subtasks or [], start=1):
        if isinstance(st, str):
            norm.append({"id": str(idx), "desc": st.strip(), "status": "pending"})
        elif isinstance(st, dict):
            sid = str(st.get("id") or idx)
            desc = str(st.get("desc") or st.get("description") or st.get("title") or f"subtask_{idx}").strip()
            status = str(st.get("status") or "pending").lower()
            if status not in ("pending", "in_progress", "done", "blocked", "skipped"):
                status = "pending"
            norm.append({"id": sid, "desc": desc, "status": status})

    if blackboard is not None and hasattr(blackboard, "set_plan"):
        blackboard.set_plan(str(goal_summary or ""), norm)
        plan_hud = blackboard.hud_plan_summary()
    else:
        done_n = sum(1 for s in norm if s["status"] == "done")
        plan_hud = f"{done_n}/{len(norm)} {goal_summary}" if norm else str(goal_summary or "")

    sim._sync_hud(plan=plan_hud)
    pending_n = sum(1 for s in norm if s["status"] in ("pending", "in_progress"))
    done_n = sum(1 for s in norm if s["status"] == "done")
    return _ok(
        goal_summary=str(goal_summary or ""),
        subtasks=norm,
        done_count=done_n,
        pending_count=pending_n,
    )
