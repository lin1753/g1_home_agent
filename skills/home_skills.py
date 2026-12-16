#!/usr/bin/env python
"""skills/home_skills.py — V3 宇树 G1 居家场景高层技能层（双臂协同 / 电器开关 / 局部可观测）与结构化错误码接口。"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sim.g1_sim import G1HomeSim
from sim.nav_planner import compute_dock_pose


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


def _unexplored_containers(sim: G1HomeSim) -> List[str]:
    return [
        r
        for r, rec in sim.meta["receptacles"].items()
        if rec["openable"] and (not sim.is_container_open(r)) and (r not in sim.discovered_containers)
    ]


def list_objects(sim: G1HomeSim) -> Dict[str, Any]:
    px, py, _, _ = sim.robot_pose()
    apps = sim.meta.get("appliances", {})
    items = []
    for oname, ometa in sim.meta["objects"].items():
        if not sim.is_object_visible(oname):
            continue
        pos = sim.object_pos(oname)
        rec = sim.infer_object_receptacle(oname)
        dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
        items.append({
            "name": oname,
            "kind": "object",
            "pickupable": True,
            "openable": False,
            "receptacle": False,
            "requires_bimanual": bool(ometa.get("requires_bimanual", False)),
            "grasp_type": ometa.get("grasp_type", "cylindrical_side"),
            "held_by": sim.hand_holding(oname),
            "location": rec,
            "distance_m": round(dist, 3),
            "position": [round(float(v), 3) for v in pos],
        })

    for rname, rec in sim.meta["receptacles"].items():
        ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
        cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
        dist = math.hypot(cx - px, cy - py)
        toggleable = rname in apps
        entry: Dict[str, Any] = {
            "name": rname,
            "kind": "receptacle",
            "pickupable": False,
            "openable": bool(rec["openable"]),
            "receptacle": True,
            "toggleable": toggleable,
            "distance_m": round(dist, 3),
            "position": [round(cx, 3), round(cy, 3), round(float(az1), 3)],
        }
        if rec["openable"]:
            entry["is_open"] = sim.is_container_open(rname)
        if toggleable:
            entry["is_on"] = sim.is_appliance_on(rname)
        items.append(entry)

    for aname, app in apps.items():
        if aname in sim.meta["receptacles"]:
            continue
        sw = app["switch_pos"]
        dist = math.hypot(float(sw[0]) - px, float(sw[1]) - py)
        items.append({
            "name": aname,
            "kind": "appliance",
            "pickupable": False,
            "openable": False,
            "receptacle": False,
            "toggleable": True,
            "is_on": sim.is_appliance_on(aname),
            "distance_m": round(dist, 3),
            "position": [round(float(v), 3) for v in sw],
        })

    items.sort(key=lambda x: x["distance_m"])
    return _ok(
        robot_pose=[round(v, 3) for v in sim.robot_pose()],
        held_object=sim.held_object,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
        partial_obs=sim.partial_obs,
        unexplored_closed_containers=_unexplored_containers(sim),
        items=items,
    )


def get_object_info(sim: G1HomeSim, object_name: str) -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{object_name}'", query=object_name)

    px, py, _, _ = sim.robot_pose()
    apps = sim.meta.get("appliances", {})
    if canon in sim.meta["objects"]:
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
        dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
        in_closed = bool(
            rec in sim.meta["receptacles"]
            and sim.meta["receptacles"][rec]["openable"]
            and not sim.is_container_open(rec)
        )
        return _ok(
            name=canon,
            kind="object",
            pickupable=True,
            openable=False,
            receptacle=False,
            requires_bimanual=bool(ometa.get("requires_bimanual", False)),
            grasp_type=ometa.get("grasp_type", "cylindrical_side"),
            location=rec,
            in_closed_container=in_closed,
            held_by=sim.hand_holding(canon),
            held_by_robot=sim.is_holding(canon),
            distance_m=round(dist, 3),
            position=[round(float(v), 3) for v in pos],
        )

    if canon in sim.meta["receptacles"]:
        rec = sim.meta["receptacles"][canon]
        ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
        cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
        dist = math.hypot(cx - px, cy - py)
        toggleable = canon in apps
        extra: Dict[str, Any] = {}
        if toggleable:
            extra["is_on"] = sim.is_appliance_on(canon)
        return _ok(
            name=canon,
            kind="receptacle",
            pickupable=False,
            openable=bool(rec["openable"]),
            is_open=sim.is_container_open(canon),
            receptacle=True,
            toggleable=toggleable,
            has_free_slot=(sim.find_free_slot(canon) is not None),
            distance_m=round(dist, 3),
            position=[round(cx, 3), round(cy, 3), round(float(az1), 3)],
            **extra,
        )

    app = apps[canon]
    sw = app["switch_pos"]
    dist = math.hypot(float(sw[0]) - px, float(sw[1]) - py)
    return _ok(
        name=canon,
        kind="appliance",
        pickupable=False,
        openable=False,
        receptacle=False,
        toggleable=True,
        is_on=sim.is_appliance_on(canon),
        distance_m=round(dist, 3),
        position=[round(float(v), 3) for v in sw],
    )


def navigate_to(sim: G1HomeSim, target_name: str, hand: str = "auto") -> Dict[str, Any]:
    canon = _resolve_name(sim, target_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{target_name}'")

    drawer_open = bool(sim.is_container_open("Drawer"))
    fridge_open = bool(sim.is_container_open("Fridge"))
    if canon in sim.meta["objects"]:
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
        if ometa.get("requires_bimanual") or hand == "both":
            dock_hand = "both"
        elif hand in ("right", "left"):
            dock_hand = hand
        else:
            dock_hand = sim.free_hand(prefer="right") or "right"
        gx, gy, gyaw = compute_dock_pose(
            sim.meta, canon, live_obj_pos=obj_pos, live_obj_receptacle=rec_name,
            drawer_open=drawer_open, fridge_open=fridge_open, hand=dock_hand,
        )
    elif canon in sim.meta["receptacles"]:
        rec = sim.meta["receptacles"][canon]
        if sim.held_bimanual is not None:
            ref_obj: Optional[str] = sim.held_bimanual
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
            dock_hand = "right"

        if (not rec["openable"]) and (ref_obj is not None):
            min_clr = 0.38 if dock_hand == "both" else 0.15
            slot = sim.find_free_slot(canon, hand=dock_hand, min_clear=min_clr)
            if slot is None and min_clr > 0.15:
                slot = sim.find_free_slot(canon, hand=dock_hand, min_clear=0.15)
            if slot is not None:
                gx, gy, gyaw = compute_dock_pose(
                    sim.meta,
                    ref_obj,
                    live_obj_pos=np.array([slot[0], slot[1], slot[2]], dtype=float),
                    live_obj_receptacle=canon,
                    drawer_open=drawer_open,
                    fridge_open=fridge_open,
                    hand=dock_hand,
                )
            else:
                gx, gy, gyaw = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open)
        elif canon == "Microwave" and sim.held_object is not None:
            gx, gy, gyaw = (1.01, 1.50, math.pi / 2.0)
        else:
            gx, gy, gyaw = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open)
    else:
        gx, gy, gyaw = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open, hand="right")

    px, py, _, _ = sim.robot_pose()
    waypoints = sim.planner.plan(
        (px, py),
        (gx, gy),
        obstacle_pos=sim.obstacle_pos(),
        fridge_open=fridge_open,
        mw_open=bool(sim.is_container_open("Microwave")),
        drawer_open=drawer_open,
    )
    if waypoints is None:
        return _err(
            "PATH_BLOCKED",
            f"A* 规划不到前往 '{canon}' 停靠位 ({gx:.2f}, {gy:.2f}) 的无碰撞路径",
            target=canon,
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            robot_position=[round(px, 3), round(py, 3)],
        )

    ok, err_code, detail = sim.walk_to_pose((gx, gy), gyaw, waypoints)
    if not ok:
        npx, npy, _, _ = sim.robot_pose()
        return _err(
            err_code,
            detail,
            target=canon,
            held_object=sim.held_object,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
            robot_position=[round(npx, 3), round(npy, 3)],
        )

    npx, npy, _, nyaw = sim.robot_pose()
    return _ok(
        target=canon,
        robot_pose=[round(npx, 3), round(npy, 3), round(nyaw, 3)],
        waypoints_used=len(waypoints),
    )


def _toggle_container(sim: G1HomeSim, container_name: str, open_it: bool) -> Dict[str, Any]:
    canon = _resolve_name(sim, container_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在容器 '{container_name}'")
    if canon not in sim.meta["receptacles"] or not sim.meta["receptacles"][canon]["openable"]:
        return _err("NOT_OPENABLE", f"'{canon}' 不是可开关的容器/抽屉")

    already = sim.is_container_open(canon)
    if open_it and already:
        revealed = [o for o in sim.meta["objects"] if sim.infer_object_receptacle(o) == canon]
        return _ok(container=canon, is_open=True, note="already_open", revealed_objects=revealed)
    if (not open_it) and (not already):
        return _ok(container=canon, is_open=False, note="already_closed")

    if sim.free_hand(prefer="right") is None:
        return _err(
            "HANDS_BUSY",
            "双手均被占用，请先放下至少一件物体再开关容器",
            container=canon,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
        )

    px, py, _, _ = sim.robot_pose()
    dx, dy, _ = compute_dock_pose(
        sim.meta,
        canon,
        drawer_open=bool(sim.is_container_open("Drawer")),
        fridge_open=bool(sim.is_container_open("Fridge")),
    )
    dist_dock = math.hypot(px - dx, py - dy)
    if dist_dock > 1.25:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>1.25m)，请先 navigate_to('{canon}')",
            container=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_container(canon, open_it=open_it)
    if not ok:
        return _err(err_code, detail, container=canon)
    extra: Dict[str, Any] = {}
    if open_it:
        extra["revealed_objects"] = [o for o in sim.meta["objects"] if sim.infer_object_receptacle(o) == canon]
    return _ok(container=canon, is_open=sim.is_container_open(canon), **extra)


def open_container(sim: G1HomeSim, container_name: str) -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=True)


def close_container(sim: G1HomeSim, container_name: str) -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=False)


def pickup(sim: G1HomeSim, object_name: str, hand: str = "auto") -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在物体 '{object_name}'")
    if canon not in sim.meta["objects"]:
        return _err("NOT_PICKUPABLE", f"'{canon}' 是固定家具/容器/电器，不可拾取")
    if not sim.is_object_visible(canon):
        unexp = _unexplored_containers(sim)
        return _err(
            "NOT_VISIBLE",
            f"局部可观测模式下暂未发现 '{canon}'，请先导航并打开未探索容器 {unexp} 寻找",
            object=canon,
            unexplored_closed_containers=unexp,
        )

    ometa = sim.meta["objects"][canon]
    wants_bimanual = bool(ometa.get("requires_bimanual", False)) or (hand == "both")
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
        use_side = "both"
    elif hand == "auto":
        if sim.held_bimanual is not None:
            return _err(
                "ALREADY_HOLDING",
                f"正双手端持 '{sim.held_bimanual}'，请先 put_down 或 drop",
                held_object=sim.held_object,
                held_bimanual=sim.held_bimanual,
            )
        use_side = sim.free_hand(prefer="right")
        if use_side is None:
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
        use_side = hand
    else:
        return _err("BAD_ARGS", f"未知手臂参数 hand='{hand}'，可选 auto/right/left/both")

    rec_name = sim.infer_object_receptacle(canon)
    if rec_name in sim.meta["receptacles"] and sim.meta["receptacles"][rec_name]["openable"]:
        if not sim.is_container_open(rec_name):
            return _err(
                "OBJECT_IN_CLOSED_CONTAINER",
                f"'{canon}' 位于关闭的容器 '{rec_name}' 内，请先 open_container('{rec_name}')",
                object=canon,
                container=rec_name,
            )

    px, py, _, _ = sim.robot_pose()
    obj_pos = sim.object_pos(canon)
    dx, dy, _ = compute_dock_pose(
        sim.meta,
        canon,
        live_obj_pos=obj_pos,
        live_obj_receptacle=rec_name,
        drawer_open=bool(sim.is_container_open("Drawer")),
        fridge_open=bool(sim.is_container_open("Fridge")),
        hand=use_side,
    )
    dist_dock = math.hypot(px - dx, py - dy)
    if dist_dock > 1.05:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>1.05m)，请先 navigate_to('{canon}')",
            object=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_pickup(canon, side=use_side)
    if not ok:
        return _err(err_code, detail, object=canon, hand=use_side)
    return _ok(
        object=canon,
        hand=use_side,
        held_object=sim.held_object,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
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
    if canon not in sim.meta["receptacles"]:
        return _err("NOT_A_RECEPTACLE", f"'{canon}' 不是可放置物体的承载体")

    if sim.meta["receptacles"][canon]["openable"] and not sim.is_container_open(canon):
        return _err(
            "RECEPTACLE_CLOSED",
            f"承载体 '{canon}' 当前关闭，请先 open_container('{canon}')",
            receptacle=canon,
        )

    use_side, placed_obj, err_res = _resolve_putdown_target(sim, hand=hand, object_name=object_name)
    if err_res is not None or use_side is None or placed_obj is None:
        return err_res or _err("NOT_HOLDING", "未找到可放置的已持物体")

    min_clr = 0.38 if use_side == "both" else 0.15
    slot = sim.find_free_slot(canon, hand=use_side, min_clear=min_clr)
    if slot is None and min_clr > 0.26:
        slot = sim.find_free_slot(canon, hand=use_side, min_clear=0.26)
    if slot is None:
        return _err("RECEPTACLE_FULL", f"承载体 '{canon}' 的所有预设放置槽位均已被占用", receptacle=canon)

    drawer_open = bool(sim.is_container_open("Drawer"))
    fridge_open = bool(sim.is_container_open("Fridge"))
    px, py, _, _ = sim.robot_pose()
    dx_rec, dy_rec, _ = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open)
    sdx, sdy, sdyaw = compute_dock_pose(
        sim.meta,
        placed_obj,
        live_obj_pos=np.array([slot[0], slot[1], slot[2]], dtype=float),
        live_obj_receptacle=canon,
        drawer_open=drawer_open,
        fridge_open=fridge_open,
        hand=use_side,
    )
    dist_dock = min(math.hypot(px - dx_rec, py - dy_rec), math.hypot(px - sdx, py - sdy))
    if dist_dock > 1.15:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>1.15m)，请先 navigate_to('{canon}')",
            receptacle=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    # 双手协同端持非密封台面时，自动正对可用空槽中心位以保证 16-DoF IK 左右对称可达
    if use_side == "both" and (not sim.meta["receptacles"][canon]["openable"]):
        if math.hypot(px - sdx, py - sdy) > 0.14:
            wps = sim.planner.plan(
                (px, py),
                (sdx, sdy),
                obstacle_pos=sim.obstacle_pos(),
                fridge_open=fridge_open,
                mw_open=bool(sim.is_container_open("Microwave")),
                drawer_open=drawer_open,
            )
            if wps is None:
                return _err("PATH_BLOCKED", f"A* 无法对正 '{canon}' 槽位 ({sdx:.2f}, {sdy:.2f})", receptacle=canon)
            ok_w, err_w, det_w = sim.walk_to_pose((sdx, sdy), sdyaw, wps)
            if not ok_w:
                return _err(err_w, det_w, object=placed_obj, receptacle=canon)

    ok, err_code, detail = sim.execute_put_down(slot, placed_obj, rec_name=canon, side=use_side)
    if not ok:
        return _err(err_code, detail, object=placed_obj, receptacle=canon, hand=use_side)
    return _ok(
        object=placed_obj,
        hand=use_side,
        receptacle=canon,
        slot=slot,
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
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
    return _ok(
        object=dropped_obj,
        hand=use_side,
        location=sim.infer_object_receptacle(dropped_obj),
        held_right=sim.held["right"],
        held_left=sim.held["left"],
        held_bimanual=sim.held_bimanual,
    )


def toggle_appliance(sim: G1HomeSim, appliance_name: str, state: Any = "on") -> Dict[str, Any]:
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

    cur = sim.is_appliance_on(canon)
    if cur == turn_on:
        return _ok(appliance=canon, is_on=cur, note="already_in_target_state")

    if sim.free_hand(prefer="right") is None:
        return _err(
            "HANDS_BUSY",
            f"双手均被占用，请先放下至少一件物体再操作 '{canon}'",
            appliance=canon,
            held_right=sim.held["right"],
            held_left=sim.held["left"],
            held_bimanual=sim.held_bimanual,
        )

    px, py, _, _ = sim.robot_pose()
    candidates = [apps[canon]["dock_pose"]]
    if canon in sim.meta["receptacles"]:
        candidates.append(sim.meta["receptacles"][canon]["dock_pose"])
    dist_dock = min(math.hypot(px - float(d[0]), py - float(d[1])) for d in candidates)
    if dist_dock > 1.15:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 开关停靠位 {dist_dock:.2f}m (>1.15m)，请先 navigate_to('{canon}')",
            appliance=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_toggle_appliance(canon, turn_on=turn_on)
    if not ok:
        return _err(err_code, detail, appliance=canon)
    return _ok(appliance=canon, is_on=sim.is_appliance_on(canon))
