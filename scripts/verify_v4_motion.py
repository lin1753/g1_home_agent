#!/usr/bin/env python
"""verify_v4_motion.py — V4 Milestone 2 物理专项验证（人体工学选手/门向、样条平滑、身前交接、托盘搬运、8电器与卧室穿门）。"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.nav_planner import compute_dock_pose  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402

import numpy as np  # noqa: E402

V4_OUT = os.path.join(OUT, "v4_verify")


def _nav(sim: G1HomeSim, target: str, hand: str = "auto") -> None:
    px, py, _, _ = sim.robot_pose()
    live_pos = sim.object_pos(target) if target in sim.meta["objects"] else None
    live_rec = sim.infer_object_receptacle(target) if target in sim.meta["objects"] else None
    ost = sim.open_states()
    dx, dy, dyaw = compute_dock_pose(
        sim.meta, target,
        live_obj_pos=live_pos, live_obj_receptacle=live_rec,
        hand=hand, open_states=ost, robot_xy=(px, py),
    )
    wps, blockers = sim.planner.plan_with_door_check(
        (px, py), (dx, dy), obstacle_pos=sim.obstacle_pos(), open_states=ost,
    )
    assert wps is not None and not blockers, f"导航至 {target} 失败: wps={wps}, blockers={blockers}"
    ok, err_c, det = sim.walk_to_pose((dx, dy), dyaw, wps, timeout_s=35.0)
    assert ok, f"行走至 {target} 失败: {err_c} / {det}"


def _obj_tilt_deg(sim: G1HomeSim, obj_name: str) -> float:
    bid = sim.m.body(sim.meta["objects"][obj_name]["body"]).id
    R = sim.d.xmat[bid].reshape(3, 3)
    return float(math.degrees(math.acos(np.clip(float(R[2, 2]), -1.0, 1.0))))


def _snap(sim: G1HomeSim, fname: str, lookat, dist: float, azim: float, elev: float) -> str:
    return save_png(
        render_offscreen(sim.m, sim.d, cam={"lookat": lookat, "distance": dist, "azimuth": azim, "elevation": elev}, height=720, width=960),
        os.path.join(V4_OUT, fname),
    )


def run_check1(sim: G1HomeSim):
    """Check 1: 人体工学自动左右选手 vs 强制右手基线 (跨体率 & 急动度 Jerk 对比)。"""
    sim.reset()
    # 站在 KitchenCounter 中段 (-0.30, 1.65, pi/2)：GlassCup 在左侧 (x=-0.55)，Jar 在右侧 (x=-0.05)
    wps = sim.planner.plan(sim.robot_pose()[:2], (-0.30, 1.65), obstacle_pos=sim.obstacle_pos(), open_states=sim.open_states())
    ok, err_c, det = sim.walk_to_pose((-0.30, 1.65), math.pi / 2.0, wps or [(-0.30, 1.65)])
    assert ok, f"Check1 走到操作台前失败: {err_c} / {det}"

    ego_cup = sim.egocentric_point_info(sim.object_pos("GlassCup"))
    ego_jar = sim.egocentric_point_info(sim.object_pos("Jar"))
    assert ego_cup["relative_side"] == "left" and ego_cup["nearest_hand"] == "left", f"GlassCup 应在左侧: {ego_cup}"
    assert ego_jar["relative_side"] == "right" and ego_jar["nearest_hand"] == "right", f"Jar 应在右侧: {ego_jar}"

    ok, err_c, det = sim.execute_pickup("GlassCup", side="auto")
    assert ok, f"Check1 人体工学抓取 GlassCup 失败: {err_c} / {det}"
    cup_hand = sim.last_used_hand
    assert cup_hand == "left", f"左侧物体 GlassCup 应自动选用左手，实际: {cup_hand}"

    _nav(sim, "Jar", hand="auto")
    ok, err_c, det = sim.execute_pickup("Jar", side="auto")
    assert ok, f"Check1 人体工学并行抓取 Jar 失败: {err_c} / {det}"
    jar_hand = sim.last_used_hand
    assert jar_hand == "right", f"右侧物体 Jar 应自动选用右手，实际: {jar_hand}"

    _nav(sim, "DiningTable", hand="right")
    slot1 = sim.find_free_slot("DiningTable", hand="left")
    assert slot1 is not None
    ok, err_c, det = sim.execute_put_down(slot1, "GlassCup", "DiningTable", side="left")
    assert ok, f"放下 GlassCup 失败: {err_c} / {det}"
    slot2 = sim.find_free_slot("DiningTable", hand="right")
    assert slot2 is not None
    ok, err_c, det = sim.execute_put_down(slot2, "Jar", "DiningTable", side="right")
    assert ok, f"放下 Jar 失败: {err_c} / {det}"

    ergo_metrics = sim.get_motion_metrics()
    assert ergo_metrics["cross_body_actions"] == 0, f"人体工学模式下不应有跨体动作: {ergo_metrics}"
    assert sim.is_stable()
    cup_tilt = round(_obj_tilt_deg(sim, "GlassCup"), 2)

    # 强制固定右手基线对照组（同样从 -0.30 抓左侧 GlassCup）
    sim.reset()
    sim.force_fixed_right = True
    try:
        wps = sim.planner.plan(sim.robot_pose()[:2], (-0.30, 1.65), obstacle_pos=sim.obstacle_pos(), open_states=sim.open_states())
        ok, err_c, det = sim.walk_to_pose((-0.30, 1.65), math.pi / 2.0, wps or [(-0.30, 1.65)])
        assert ok, f"Check1 基线站位失败: {err_c} / {det}"
        ok, err_c, det = sim.execute_pickup("GlassCup", side="auto")
        assert ok, f"Check1 强制右手抓取失败: {err_c} / {det}"
        assert sim.last_used_hand == "right"
        base_metrics = sim.get_motion_metrics()
        assert base_metrics["cross_body_actions"] >= 1, f"强迫右手抓左侧物体应记入跨体动作: {base_metrics}"
    finally:
        sim.force_fixed_right = False

    out = {
        "cup_hand": cup_hand, "jar_hand": jar_hand,
        "ergo_metrics": ergo_metrics, "fixed_right_baseline": base_metrics,
        "cup_tilt_deg": cup_tilt,
    }
    print("[Check 1 PASS]", out)
    return out


def run_check2(sim: G1HomeSim):
    """Check 2: 人体工学门向（冰箱左开右关、微波炉右开左关、烤箱下拉）+ 穿卧室门+衣柜/床头柜/卧室灯。"""
    sim.reset()

    # 2.1 Fridge: 右铰链左把手向右摆 -> 左手拉开，右手推关
    _nav(sim, "Fridge")
    ok, err_c, det = sim.execute_container("Fridge", open_it=True)
    assert ok and sim.is_container_open("Fridge"), f"Fridge 开启失败: {err_c} / {det}"
    fr_open_hand = sim.last_used_hand
    assert fr_open_hand == "left", f"Fridge 向右外开应使用左手，实际: {fr_open_hand}"
    _snap(sim, "v4_m2_fridge_left.png", [2.40, 1.80, 1.05], 2.5, 118, -22)
    ok, err_c, det = sim.execute_container("Fridge", open_it=False)
    assert ok and (not sim.is_container_open("Fridge")), f"Fridge 关闭失败: {err_c} / {det}"
    fr_close_hand = sim.last_used_hand
    assert fr_close_hand == "right", f"Fridge 关闭应使用右手，实际: {fr_close_hand}"

    # 2.2 Microwave: 左铰链右把手向左摆 -> 右手拉开，左手推关
    _nav(sim, "Microwave")
    ok, err_c, det = sim.execute_container("Microwave", open_it=True)
    assert ok and sim.is_container_open("Microwave"), f"Microwave 开启失败: {err_c} / {det}"
    mw_open_hand = sim.last_used_hand
    assert mw_open_hand == "right", f"Microwave 向左摆开应使用右手，实际: {mw_open_hand}"
    ok, err_c, det = sim.execute_container("Microwave", open_it=False)
    assert ok and (not sim.is_container_open("Microwave")), f"Microwave 关闭失败: {err_c} / {det}"
    mw_close_hand = sim.last_used_hand
    assert mw_close_hand == "left", f"Microwave 关闭应使用左手，实际: {mw_close_hand}"

    # 2.3 Oven: 下嵌纯被动下拉门
    _nav(sim, "Oven")
    ok, err_c, det = sim.execute_container("Oven", open_it=True)
    assert ok and sim.is_container_open("Oven"), f"Oven 拉开失败: {err_c} / {det}"
    _snap(sim, "v4_m2_oven_open.png", [-0.35, 1.95, 0.55], 2.2, 110, -24)
    ok, err_c, det = sim.execute_container("Oven", open_it=False)
    assert ok and (not sim.is_container_open("Oven")), f"Oven 闭合失败: {err_c} / {det}"

    # 2.4 打开卧室门 BedroomDoor -> 穿门进入 Bedroom -> 操作衣柜/床头抽屉/卧室灯 -> 出门关门
    _nav(sim, "BedroomDoor")
    ok, err_c, det = sim.execute_container("BedroomDoor", open_it=True)
    assert ok and sim.is_container_open("BedroomDoor"), f"BedroomDoor 打开失败: {err_c} / {det}"
    bd_open_hand = sim.last_used_hand
    assert bd_open_hand == "left", f"BedroomDoor 向右内摆开应使用左手，实际: {bd_open_hand}"

    _nav(sim, "Nightstand")
    room_in = sim.current_room()
    assert room_in == "Bedroom", f"穿门后应位于 Bedroom，实际: {room_in}"

    _nav(sim, "Wardrobe")
    ok, err_c, det = sim.execute_container("Wardrobe", open_it=True)
    assert ok and sim.is_container_open("Wardrobe"), f"Wardrobe 打开失败: {err_c} / {det}"
    wdr_open_hand = sim.last_used_hand
    ok, err_c, det = sim.execute_container("Wardrobe", open_it=False)
    assert ok and (not sim.is_container_open("Wardrobe")), f"Wardrobe 关闭失败: {err_c} / {det}"

    _nav(sim, "NightstandDrawer")
    ok, err_c, det = sim.execute_container("NightstandDrawer", open_it=True)
    assert ok and sim.is_container_open("NightstandDrawer"), f"NightstandDrawer 打开失败: {err_c} / {det}"
    ok, err_c, det = sim.execute_container("NightstandDrawer", open_it=False)
    assert ok and (not sim.is_container_open("NightstandDrawer")), f"NightstandDrawer 关闭失败: {err_c} / {det}"

    _nav(sim, "BedroomLamp")
    ok, err_c, det = sim.execute_toggle_appliance("BedroomLamp", turn_on=True)
    assert ok and sim.is_appliance_on("BedroomLamp"), f"BedroomLamp 开启失败: {err_c} / {det}"
    _snap(sim, "v4_m2_bedroom_inside.png", [5.25, -0.10, 0.90], 2.3, 78, -22)

    _nav(sim, "BedroomDoor")
    ok, err_c, det = sim.execute_container("BedroomDoor", open_it=False)
    assert ok and (not sim.is_container_open("BedroomDoor")), f"BedroomDoor 关闭失败: {err_c} / {det}"
    assert sim.is_stable()

    out = {
        "fridge": (fr_open_hand, fr_close_hand),
        "microwave": (mw_open_hand, mw_close_hand),
        "oven_ok": True,
        "bedroom_door_open_hand": bd_open_hand,
        "wardrobe_open_hand": wdr_open_hand,
        "entered_room": room_in,
        "bedroom_lamp_on": sim.is_appliance_on("BedroomLamp"),
    }
    print("[Check 2 PASS]", out)
    return out


def run_check3(sim: G1HomeSim):
    """Check 3: 身前双手空中交接 (Right -> Left) 后用左手放至 DiningTable。"""
    sim.reset()
    _nav(sim, "GlassCup", hand="right")
    ok, err_c, det = sim.execute_pickup("GlassCup", side="right")
    assert ok and sim.held["right"] == "GlassCup", f"右手抓 GlassCup 失败: {err_c} / {det}"

    ok, err_c, det = sim.execute_transfer_hand("right", "left")
    assert ok and sim.held == {"right": None, "left": "GlassCup"}, f"身前交接失败: {err_c} / {det}, held={sim.held}"
    _snap(sim, "v4_m2_handover.png", [sim.robot_pose()[0], sim.robot_pose()[1], 0.95], 1.45, -22, -22)

    _nav(sim, "DiningTable", hand="left")
    slot = sim.find_free_slot("DiningTable", hand="left")
    assert slot is not None
    ok, err_c, det = sim.execute_put_down(slot, "GlassCup", "DiningTable", side="left")
    assert ok and sim.infer_object_receptacle("GlassCup") == "DiningTable", f"交接后左手放置失败: {err_c} / {det}, rec={sim.infer_object_receptacle('GlassCup')}"
    assert _obj_tilt_deg(sim, "GlassCup") < 10.0 and sim.is_stable()
    out = {"held_after_handover": "left:GlassCup", "final_rec": sim.infer_object_receptacle("GlassCup"), "tilt_deg": round(_obj_tilt_deg(sim, "GlassCup"), 2)}
    print("[Check 3 PASS]", out)
    return out


def run_check4(sim: G1HomeSim, record_v42: bool = False):
    """Check 4: 多物体纯物理托盘组合搬运 (SandwichBread + GlassCup -> Tray -> 双手水平端至 CoffeeTable)。"""
    sim.reset()
    rec = VideoRecorder(sim.m, fps=12, width=640, height=480, cam_mode="pip") if record_v42 else None
    try:
        _nav(sim, "SandwichBread", hand="right")
        ok, err_c, det = sim.execute_pickup("SandwichBread", side="right")
        assert ok, f"抓 SandwichBread 失败: {err_c} / {det}"

        _nav(sim, "Tray", hand="right")
        s1 = sim.find_free_slot("Tray", hand="right")
        assert s1 is not None
        ok, err_c, det = sim.execute_put_down(s1, "SandwichBread", "Tray", side="right")
        assert ok, f"SandwichBread 放上 Tray 失败: {err_c} / {det}"

        if rec is not None:
            sim.attach_recorder(rec)

        _nav(sim, "GlassCup", hand="left")
        ok, err_c, det = sim.execute_pickup("GlassCup", side="left")
        assert ok, f"抓 GlassCup 失败: {err_c} / {det}"
        if record_v42:
            px_c, py_c, _, yaw_c = sim.robot_pose()
            _snap(sim, "v4_2_cup_natural_carry.png", [px_c, py_c, 0.92], 1.65, math.degrees(yaw_c) - 48.0, -14.0)

        _nav(sim, "Tray", hand="left")
        s2 = sim.find_free_slot("Tray", hand="left")
        assert s2 is not None
        ok, err_c, det = sim.execute_put_down(s2, "GlassCup", "Tray", side="left")
        assert ok, f"GlassCup 放上 Tray 失败: {err_c} / {det}"

        on_tray = sim.objects_on_tray()
        assert "SandwichBread" in on_tray and "GlassCup" in on_tray, f"托盘上乘客不足: {on_tray}"

        _nav(sim, "Tray", hand="both")
        ok, err_c, det = sim.execute_pickup_bimanual("Tray")
        assert ok and sim.held_bimanual == "Tray", f"双手端起 Tray 失败: {err_c} / {det}"
        assert sim.tray_passengers == [], f"V4.2 应使用纯物理承载托盘乘客，不应冻结 tray_passengers: {sim.tray_passengers}"

        static_tilt = _obj_tilt_deg(sim, "Tray")
        z_r = float(sim.d.xpos[sim.r_hand_bid][2])
        z_l = float(sim.d.xpos[sim.l_hand_bid][2])
        hand_z_diff = abs(z_r - z_l)
        assert static_tilt < 2.5, f"静止双臂端持 Tray 倾斜过大: {static_tilt:.2f}° >= 2.5°"
        assert hand_z_diff < 0.03, f"左右手掌高度差过大: |zR-zL|={hand_z_diff:.3f}m >= 0.03m"

        if record_v42:
            tp = sim.object_pos("Tray")
            _, _, _, pyaw_t = sim.robot_pose()
            _snap(sim, "v4_2_tray_grasp_closeup.png", [float(tp[0]), float(tp[1]), float(tp[2]) + 0.02], 0.92, math.degrees(pyaw_t) - 38.0, -18.0)
            _snap(sim, "v4_2_tray_level_carry.png", [float(tp[0]), float(tp[1]), float(tp[2])], 1.85, math.degrees(pyaw_t) - 50.0, -14.0)

        slot_ct = sim.find_free_slot("CoffeeTable", hand="both", min_clear=0.22) or [-4.66, -0.34, 0.682]
        ost = sim.open_states()
        px, py, _, _ = sim.robot_pose()
        sdx, sdy, sdyaw = compute_dock_pose(
            sim.meta, "Tray", live_obj_pos=np.array(slot_ct, dtype=float),
            live_obj_receptacle="CoffeeTable", hand="both", open_states=ost,
        )
        wps_ct, blk_ct = sim.planner.plan_with_door_check((px, py), (sdx, sdy), obstacle_pos=sim.obstacle_pos(), open_states=ost)
        assert wps_ct is not None and not blk_ct, f"Tray 导航对齐 CoffeeTable 失败: {wps_ct}, {blk_ct}"

        max_walk_tilt = [static_tilt]
        orig_step_tick = sim.step_tick

        def _hook_walk_tick(*args, **kwargs):
            res = orig_step_tick(*args, **kwargs)
            max_walk_tilt[0] = max(max_walk_tilt[0], _obj_tilt_deg(sim, "Tray"))
            return res

        sim.step_tick = _hook_walk_tick
        try:
            ok, err_c, det = sim.walk_to_pose((sdx, sdy), sdyaw, wps_ct, timeout_s=35.0)
        finally:
            sim.step_tick = orig_step_tick
        assert ok, f"Tray 行走对齐 CoffeeTable 失败: {err_c} / {det}"
        assert max_walk_tilt[0] < 6.0, f"行走期间 Tray 最大倾斜过大: {max_walk_tilt[0]:.2f}° >= 6.0°"
        _snap(sim, "v4_m2_tray_carry.png", [-4.25, -0.65, 0.88], 2.6, 130, -24)

        ok, err_c, det = sim.execute_put_down_bimanual(slot_ct, "Tray", "CoffeeTable")
        assert ok, f"CoffeeTable 放下 Tray 失败: {err_c} / {det}"
        _snap(sim, "v4_m2_tray_landed.png", [-4.65, -0.55, 0.78], 2.2, 135, -26)

        tray_rec = sim.infer_object_receptacle("Tray")
        bread_on_tray = sim.infer_object_receptacle("SandwichBread") == "Tray"
        cup_on_tray = sim.infer_object_receptacle("GlassCup") == "Tray"
        assert tray_rec == "CoffeeTable", f"Tray 未落在 CoffeeTable 上: {tray_rec}"
        assert bread_on_tray and cup_on_tray, f"纯物理乘客应仍在托盘上: bread={sim.infer_object_receptacle('SandwichBread')}, cup={sim.infer_object_receptacle('GlassCup')}"
        assert _obj_tilt_deg(sim, "Tray") < 10.0 and _obj_tilt_deg(sim, "GlassCup") < 12.0 and sim.is_stable()
        assert sim.infer_object_receptacle("Pitcher") == "CoffeeTable" and _obj_tilt_deg(sim, "Pitcher") < 12.0, "Tray 放置不应撞倒 Pitcher"
        mp4_out = rec.save(os.path.join(V4_OUT, "v4_2_bimanual_tray_and_grasp.mp4")) if rec is not None else None
        out = {
            "tray_rec": tray_rec,
            "passengers_on_tray": sim.objects_on_tray(),
            "static_tray_tilt_deg": round(static_tilt, 2),
            "max_walk_tray_tilt_deg": round(max_walk_tilt[0], 2),
            "hand_z_diff_m": round(hand_z_diff, 4),
            "cup_tilt_deg": round(_obj_tilt_deg(sim, "GlassCup"), 2),
            "mp4": mp4_out,
        }
        print("[Check 4 PASS]", out)
        return out
    finally:
        if rec is not None:
            sim.attach_recorder(None)
            rec.close()


def run_check5(sim: G1HomeSim):
    """Check 5: 新增电器物理按压/开关与灯光水流反馈 (Faucet, Dishwasher, DeskLamp, LivingLamp)。"""
    sim.reset()
    for app in ("Faucet", "Dishwasher"):
        _nav(sim, app)
        ok, err_c, det = sim.execute_toggle_appliance(app, turn_on=True)
        assert ok and sim.is_appliance_on(app), f"{app} 开关失败: {err_c} / {det}"
    _snap(sim, "v4_m2_faucet_dw.png", [-2.90, 2.15, 0.90], 2.8, 95, -24)

    _nav(sim, "DeskLamp")
    ok, err_c, det = sim.execute_toggle_appliance("DeskLamp", turn_on=True)
    assert ok and sim.is_appliance_on("DeskLamp"), f"DeskLamp 开启失败: {err_c} / {det}"
    _snap(sim, "v4_m2_study_lamp.png", [-4.70, -4.40, 0.90], 3.2, 120, -28)

    _nav(sim, "LivingLamp")
    ok, err_c, det = sim.execute_toggle_appliance("LivingLamp", turn_on=True)
    assert ok and sim.is_appliance_on("LivingLamp"), f"LivingLamp 开启失败: {err_c} / {det}"
    assert sim.is_stable()

    out = {app: sim.is_appliance_on(app) for app in ("Faucet", "Dishwasher", "DeskLamp", "LivingLamp")}
    print("[Check 5 PASS]", out)
    return out


def run_check6(sim: G1HomeSim, record_v41: bool = False):
    """Check 6 (V4.1): 静止去碎步踩实、自然放松姿态、以及水壶掉落地面真物理深蹲拾回全闭环。"""
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="pip") if record_v41 else None
    if rec is not None:
        sim.attach_recorder(rec)
    try:
        # 1. 验证自然放松站姿与双足踩实静止平衡
        assert sim.hold_station(1.2, idle_breathe=True, quiet_stance=True)
        lz = float(sim.d.xpos[sim.l_foot_bid][2])
        rz = float(sim.d.xpos[sim.r_foot_bid][2])
        assert max(lz, rz) < 0.045, f"静止时双足应踏实地面: lz={lz:.3f}, rz={rz:.3f}"
        _snap(sim, "v4_1_relaxed_stand.png", [sim.robot_pose()[0], sim.robot_pose()[1], 0.80], 2.1, 130, -16)

        # 2. 模拟红色 Kettle 意外跌落并侧倒在厨房地面
        assert sim.drop_object_to_floor("Kettle", xy_pos=[-0.85, 1.48], sideways=True)
        assert sim.infer_object_receptacle("Kettle") == "Floor"
        _nav(sim, "Kettle", hand="auto")

        # 记录蹲下抓握瞬间的最低骨盆高度与高清特写截图
        min_pz = [9.9]
        orig_attach = sim._attach_object_weld
        snap_taken = [False]

        def _hook_attach(obj_name: str, side: str = "right"):
            min_pz[0] = min(min_pz[0], float(sim.d.qpos[2]))
            if not snap_taken[0]:
                px, py, pz_now, pyaw = sim.robot_pose()
                _snap(
                    sim,
                    "v4_1_deep_squat_grasp.png",
                    [0.5 * (px + sim.object_pos("Kettle")[0]), 0.5 * (py + sim.object_pos("Kettle")[1]), 0.34],
                    1.75,
                    math.degrees(pyaw) - 68.0,
                    -18.0,
                )
                snap_taken[0] = True
            return orig_attach(obj_name, side=side)

        sim._attach_object_weld = _hook_attach
        try:
            ok, err_c, det = sim.execute_pickup("Kettle", side="auto")
        finally:
            sim._attach_object_weld = orig_attach
        assert ok, f"地面 Kettle 深蹲拾取失败: {err_c} / {det}"
        assert min_pz[0] < 0.52, f"深蹲最低骨盆高度未达标 (<0.52m): {min_pz[0]:.3f}m"
        assert sim.is_holding("Kettle") and sim.is_stable()

        # 3. 端起水壶走回 KitchenCounter 并直立轻放归位
        _nav(sim, "KitchenCounter", hand=sim.last_used_hand or "right")
        slot_kc = sim.find_free_slot("KitchenCounter", hand=sim.last_used_hand or "right")
        assert slot_kc is not None
        ok, err_c, det = sim.execute_put_down(slot_kc, "Kettle", "KitchenCounter", side=sim.last_used_hand)
        assert ok, f"放回 Kettle 失败: {err_c} / {det}"
        rec_after = sim.infer_object_receptacle("Kettle")
        tilt_after = _obj_tilt_deg(sim, "Kettle")
        assert rec_after == "KitchenCounter", f"Kettle 应回到 KitchenCounter, 实际 {rec_after}"
        assert tilt_after < 12.0 and sim.is_stable(), f"Kettle 应直立稳定, tilt={tilt_after:.2f}"
        _snap(sim, "v4_1_kettle_recovered.png", [-0.25, 1.95, 0.85], 2.25, 58, -20)

        mm = sim.get_motion_metrics()
        assert mm["stand_roll_std_deg"] < 0.8 and mm["stand_pitch_std_deg"] < 1.5, mm
        assert mm["squat_pickup_count"] >= 1, mm

        mp4_out = rec.save(os.path.join(V4_OUT, "v4_1_squat_and_natural_motion.mp4")) if rec is not None else None
        out = {
            "min_squat_pelvis_z": round(min_pz[0], 3),
            "kettle_recovered_rec": rec_after,
            "kettle_tilt_deg": round(tilt_after, 2),
            "stand_roll_std_deg": mm["stand_roll_std_deg"],
            "stand_pitch_std_deg": mm["stand_pitch_std_deg"],
            "squat_pickup_count": mm["squat_pickup_count"],
            "mp4": mp4_out,
        }
        print("[Check 6 PASS]", out)
        return out
    finally:
        if rec is not None:
            sim.attach_recorder(None)
            rec.close()


def run_check7(sim: G1HomeSim):
    """Check 7 (V4.2): 全部14个静止物体零穿模审计、五指柔顺触物防穿模、及单手屈肘自然携行角检验。"""
    sim.reset()
    assert sim.hold_station(0.5, quiet_stance=True, idle_breathe=True)
    all_obj_geoms = set()
    for gset in sim.obj_geom_sets.values():
        all_obj_geoms.update(gset)
    rest_min_dist = 0.0
    for ci in range(int(sim.d.ncon)):
        con = sim.d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 in all_obj_geoms or g2 in all_obj_geoms:
            rest_min_dist = min(rest_min_dist, float(con.dist))
    assert rest_min_dist >= -0.002, f"静止物体存在穿模接触: min_dist={rest_min_dist:.5f}m < -0.002m"

    # 单手柔顺抓持 GlassCup + 屈肘携带检验
    _nav(sim, "GlassCup", hand="auto")
    ok, err_c, det = sim.execute_pickup("GlassCup", side="auto")
    assert ok, f"Check7 抓 GlassCup 失败: {err_c} / {det}"
    used_side = sim.last_used_hand or "right"
    elbow_q = float(sim.d.qpos[int(sim.m.joint(f"{used_side}_elbow_joint").qposadr[0])])
    assert -0.35 <= elbow_q <= 0.65, f"单手携行肘关节未保持胸前弯曲 [-0.35, 0.65]: {elbow_q:.3f} rad"
    b_sh = sim.m.body(f"{used_side}_shoulder_yaw_link").id
    b_el = sim.m.body(f"{used_side}_elbow_link").id
    b_wr = sim.m.body(f"{used_side}_wrist_roll_link").id
    v_up = sim.d.xpos[b_el] - sim.d.xpos[b_sh]
    v_lo = sim.d.xpos[b_wr] - sim.d.xpos[b_el]
    bend_deg = float(math.degrees(math.acos(np.clip(float(np.dot(v_up, v_lo)) / max(float(np.linalg.norm(v_up) * np.linalg.norm(v_lo)), 1e-9), -1.0, 1.0))))
    assert 35.0 <= bend_deg <= 100.0, f"单手携行肘部真实弯折角不自然 [35, 100]°: {bend_deg:.1f}°"
    _nav(sim, "KitchenCounter", hand=used_side)
    slot_kc = sim.find_free_slot("KitchenCounter", hand=used_side) or [-0.55, 2.02, 0.858]
    ok, err_c, det = sim.execute_put_down(slot_kc, "GlassCup", "KitchenCounter", side=used_side)
    assert ok, f"Check7 放回 GlassCup 失败: {err_c} / {det}"

    # 双手柔顺抓持 Tray 盘缘水平检验
    _nav(sim, "Tray", hand="both")
    ok, err_c, det = sim.execute_pickup_bimanual("Tray")
    assert ok, f"Check7 端 Tray 失败: {err_c} / {det}"
    tray_tilt = _obj_tilt_deg(sim, "Tray")
    el_r = float(sim.d.qpos[int(sim.m.joint("right_elbow_joint").qposadr[0])])
    el_l = float(sim.d.qpos[int(sim.m.joint("left_elbow_joint").qposadr[0])])
    z_diff = abs(float(sim.d.xpos[sim.r_hand_bid][2]) - float(sim.d.xpos[sim.l_hand_bid][2]))
    assert tray_tilt < 2.5 and z_diff < 0.03, f"Check7 Tray 水平度不足: tilt={tray_tilt:.2f}°, |zR-zL|={z_diff:.3f}m"
    assert -0.45 <= el_r <= 0.70 and -0.45 <= el_l <= 0.70, f"Check7 双臂端持肘角不在胸前屈肘范围 [-0.45, 0.70]: R={el_r:.3f}, L={el_l:.3f}"

    out = {
        "rest_min_contact_dist_m": round(rest_min_dist, 6),
        "single_carry_side": used_side,
        "single_carry_elbow_rad": round(elbow_q, 3),
        "single_carry_bend_deg": round(bend_deg, 1),
        "bimanual_tray_tilt_deg": round(tray_tilt, 2),
        "bimanual_elbow_r_rad": round(el_r, 3),
        "bimanual_elbow_l_rad": round(el_l, 3),
        "bimanual_hand_z_diff_m": round(z_diff, 4),
    }
    print("[Check 7 PASS]", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0, help="仅运行指定 Check (1..7), 默认 0 全跑")
    ap.add_argument("--record-v41", action="store_true", help="为 Check 6 录制 V4.1 自然动作与深蹲捡水壶高清对比视频")
    ap.add_argument("--record-v42", action="store_true", help="为 Check 4 录制 V4.2 双手水平端托盘与柔顺抓取对比视频与特写截图")
    args = ap.parse_args()

    os.makedirs(V4_OUT, exist_ok=True)
    sim = G1HomeSim()
    runners = {
        1: lambda s: run_check1(s),
        2: lambda s: run_check2(s),
        3: lambda s: run_check3(s),
        4: lambda s: run_check4(s, record_v42=args.record_v42),
        5: lambda s: run_check5(s),
        6: lambda s: run_check6(s, record_v41=args.record_v41),
        7: lambda s: run_check7(s),
    }
    results = {}
    for cid, fn in runners.items():
        if args.check and args.check != cid:
            continue
        results[f"check{cid}"] = fn(sim)

    res_path = os.path.join(V4_OUT, "m2_results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"ALL V4 M2 MOTION VERIFICATION PASSED -> {res_path}")


if __name__ == "__main__":
    main()
