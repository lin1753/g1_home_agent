#!/usr/bin/env python
"""skills/home_skills.py — 宇树 G1 居家场景高层技能层与结构化错误码接口。"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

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
    all_names = list(sim.meta["objects"].keys()) + list(sim.meta["receptacles"].keys())
    if q in all_names:
        return q
    q_low = q.lower()
    for name in all_names:
        if name.lower() == q_low:
            return name
    return None


def list_objects(sim: G1HomeSim) -> Dict[str, Any]:
    px, py, _, _ = sim.robot_pose()
    items = []
    for oname in sim.meta["objects"]:
        pos = sim.object_pos(oname)
        rec = sim.infer_object_receptacle(oname)
        dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
        items.append({
            "name": oname,
            "kind": "object",
            "pickupable": True,
            "openable": False,
            "receptacle": False,
            "location": rec,
            "distance_m": round(dist, 3),
            "position": [round(float(v), 3) for v in pos],
        })
    for rname, rec in sim.meta["receptacles"].items():
        ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
        cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
        dist = math.hypot(cx - px, cy - py)
        entry = {
            "name": rname,
            "kind": "receptacle",
            "pickupable": False,
            "openable": bool(rec["openable"]),
            "receptacle": True,
            "distance_m": round(dist, 3),
            "position": [round(cx, 3), round(cy, 3), round(float(az1), 3)],
        }
        if rec["openable"]:
            entry["is_open"] = sim.is_container_open(rname)
        items.append(entry)

    items.sort(key=lambda x: x["distance_m"])
    return _ok(
        robot_pose=[round(v, 3) for v in sim.robot_pose()],
        held_object=sim.held_object,
        items=items,
    )


def get_object_info(sim: G1HomeSim, object_name: str) -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{object_name}'", query=object_name)

    px, py, _, _ = sim.robot_pose()
    if canon in sim.meta["objects"]:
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
            location=rec,
            in_closed_container=in_closed,
            held_by_robot=(sim.held_object == canon),
            distance_m=round(dist, 3),
            position=[round(float(v), 3) for v in pos],
        )

    rec = sim.meta["receptacles"][canon]
    ax0, ax1, ay0, ay1, _, az1 = rec["aabb"]
    cx, cy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    dist = math.hypot(cx - px, cy - py)
    return _ok(
        name=canon,
        kind="receptacle",
        pickupable=False,
        openable=bool(rec["openable"]),
        is_open=sim.is_container_open(canon),
        receptacle=True,
        has_free_slot=(sim.find_free_slot(canon) is not None),
        distance_m=round(dist, 3),
        position=[round(cx, 3), round(cy, 3), round(float(az1), 3)],
    )


def navigate_to(sim: G1HomeSim, target_name: str) -> Dict[str, Any]:
    canon = _resolve_name(sim, target_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在 '{target_name}'")

    drawer_open = bool(sim.is_container_open("Drawer"))
    fridge_open = bool(sim.is_container_open("Fridge"))
    if canon in sim.meta["objects"]:
        obj_pos = sim.object_pos(canon)
        rec_name = sim.infer_object_receptacle(canon)
        gx, gy, gyaw = compute_dock_pose(
            sim.meta, canon, live_obj_pos=obj_pos, live_obj_receptacle=rec_name,
            drawer_open=drawer_open, fridge_open=fridge_open,
        )
    elif canon in sim.meta["receptacles"] and (not sim.meta["receptacles"][canon]["openable"]) and (sim.held_object is not None):
        slot = sim.find_free_slot(canon)
        if slot is not None:
            gx, gy, gyaw = compute_dock_pose(
                sim.meta,
                sim.held_object,
                live_obj_pos=np.array([slot[0], slot[1], slot[2]], dtype=float),
                live_obj_receptacle=canon,
                drawer_open=drawer_open,
                fridge_open=fridge_open,
            )
        else:
            gx, gy, gyaw = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open)
    elif canon == "Microwave" and sim.held_object is not None:
        gx, gy, gyaw = (1.01, 1.50, math.pi / 2.0)
    else:
        gx, gy, gyaw = compute_dock_pose(sim.meta, canon, drawer_open=drawer_open, fridge_open=fridge_open)

    px, py, _, _ = sim.robot_pose()
    waypoints = sim.planner.plan(
        (px, py),
        (gx, gy),
        obstacle_pos=sim.obstacle_pos(),
        fridge_open=bool(sim.is_container_open("Fridge")),
        mw_open=bool(sim.is_container_open("Microwave")),
        drawer_open=bool(sim.is_container_open("Drawer")),
    )
    if waypoints is None:
        return _err(
            "PATH_BLOCKED",
            f"A* 规划不到前往 '{canon}' 停靠位 ({gx:.2f}, {gy:.2f}) 的无碰撞路径",
            target=canon,
            held_object=sim.held_object,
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
        return _ok(container=canon, is_open=True, note="already_open")
    if (not open_it) and (not already):
        return _ok(container=canon, is_open=False, note="already_closed")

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
    return _ok(container=canon, is_open=sim.is_container_open(canon))


def open_container(sim: G1HomeSim, container_name: str) -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=True)


def close_container(sim: G1HomeSim, container_name: str) -> Dict[str, Any]:
    return _toggle_container(sim, container_name, open_it=False)


def pickup(sim: G1HomeSim, object_name: str) -> Dict[str, Any]:
    canon = _resolve_name(sim, object_name)
    if canon is None:
        return _err("OBJECT_NOT_FOUND", f"场景中不存在物体 '{object_name}'")
    if canon not in sim.meta["objects"]:
        return _err("NOT_PICKUPABLE", f"'{canon}' 是固定家具/容器，不可拾取")
    if sim.held_object is not None:
        return _err(
            "ALREADY_HOLDING",
            f"右手已持有 '{sim.held_object}'，请先 put_down 或 drop",
            held_object=sim.held_object,
        )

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
    )
    dist_dock = math.hypot(px - dx, py - dy)
    if dist_dock > 1.05:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>1.05m)，请先 navigate_to('{canon}')",
            object=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    ok, err_code, detail = sim.execute_pickup(canon)
    if not ok:
        return _err(err_code, detail, object=canon)
    return _ok(object=canon, held_object=sim.held_object)


def put_down(sim: G1HomeSim, receptacle_name: str) -> Dict[str, Any]:
    if sim.held_object is None:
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

    px, py, _, _ = sim.robot_pose()
    dx, dy, _ = compute_dock_pose(
        sim.meta,
        canon,
        drawer_open=bool(sim.is_container_open("Drawer")),
        fridge_open=bool(sim.is_container_open("Fridge")),
    )
    dist_dock = math.hypot(px - dx, py - dy)
    if dist_dock > 1.15:
        return _err(
            "TOO_FAR",
            f"距 '{canon}' 停靠位 {dist_dock:.2f}m (>1.15m)，请先 navigate_to('{canon}')",
            receptacle=canon,
            distance_to_dock=round(dist_dock, 3),
        )

    slot = sim.find_free_slot(canon)
    if slot is None:
        return _err("RECEPTACLE_FULL", f"承载体 '{canon}' 的所有预设放置槽位均已被占用", receptacle=canon)

    placed_obj = sim.held_object
    ok, err_code, detail = sim.execute_put_down(slot, placed_obj, rec_name=canon)
    if not ok:
        return _err(err_code, detail, object=placed_obj, receptacle=canon)
    return _ok(object=placed_obj, receptacle=canon, slot=slot)


def drop(sim: G1HomeSim) -> Dict[str, Any]:
    if sim.held_object is None:
        return _err("NOT_HOLDING", "当前未持有任何物体，无需原地放下")
    dropped_obj = sim.held_object
    ok, err_code, detail = sim.execute_drop()
    if not ok:
        return _err(err_code, detail, object=dropped_obj)
    return _ok(object=dropped_obj, location=sim.infer_object_receptacle(dropped_obj))
