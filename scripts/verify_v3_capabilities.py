#!/usr/bin/env python
"""verify_v3_capabilities.py — V3 核心能力专项物理验证与画中画 MP4 录制。

验证项目:
  1. 双手各持不同物体并行搬运 (GlassCup 右手 + Jar 左手 -> DiningTable, 零瞬移落台)
  2. 双臂 16-DoF 协同端持大件 (Pot: Stove -> DiningTable; Basket: SideCabinet -> CoffeeTable)
  3. 真实物理按压/拨动居家电器开关与灯效 (CoffeeMachine, Toaster, Stove, LivingLamp)
"""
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

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

V3_OUT = os.path.join(OUT, "v3_verify")


def _walk_to(sim: G1HomeSim, target_name: str, hand: str = "right", slot_pos=None):
    drawer_open = bool(sim.is_container_open("Drawer"))
    fridge_open = bool(sim.is_container_open("Fridge"))
    if target_name in sim.meta["objects"]:
        gx, gy, gyaw = compute_dock_pose(
            sim.meta, target_name,
            live_obj_pos=sim.object_pos(target_name),
            live_obj_receptacle=sim.infer_object_receptacle(target_name),
            drawer_open=drawer_open, fridge_open=fridge_open, hand=hand,
        )
    elif slot_pos is not None and target_name in sim.meta["receptacles"]:
        ref_obj = sim.held_bimanual or sim.held_object or "Pot"
        gx, gy, gyaw = compute_dock_pose(
            sim.meta, ref_obj,
            live_obj_pos=np.array(slot_pos, dtype=float),
            live_obj_receptacle=target_name,
            drawer_open=drawer_open, fridge_open=fridge_open, hand=hand,
        )
    else:
        gx, gy, gyaw = compute_dock_pose(
            sim.meta, target_name,
            drawer_open=drawer_open, fridge_open=fridge_open, hand=hand,
        )
    px, py, _, _ = sim.robot_pose()
    wps = sim.planner.plan(
        (px, py), (gx, gy),
        obstacle_pos=sim.obstacle_pos(),
        fridge_open=fridge_open,
        mw_open=bool(sim.is_container_open("Microwave")),
        drawer_open=drawer_open,
    )
    assert wps is not None, f"A* 未找到前往 {target_name} ({gx:.2f},{gy:.2f}) 的路径"
    ok, err, det = sim.walk_to_pose((gx, gy), gyaw, wps)
    assert ok, f"walk_to({target_name}) 失败: {err} {det}"


def _obj_tilt_deg(sim: G1HomeSim, obj_name: str) -> float:
    qa = int(sim.m.joint(sim.meta["objects"][obj_name]["joint"]).qposadr[0])
    w, x, y, z = sim.d.qpos[qa + 3:qa + 7]
    cos_t = float(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_t)))


def _snap_pip(sim: G1HomeSim, rec: VideoRecorder, fname: str) -> str:
    rec.maybe_capture(sim.d, sim.sim_t, force=True)
    return save_png(rec._frames[-1], os.path.join(V3_OUT, fname))


def _snap_focus(sim: G1HomeSim, lookat, dist: float, az: float, el: float, fname: str) -> str:
    img = render_offscreen(
        sim.m, sim.d,
        cam={"lookat": list(lookat), "distance": dist, "azimuth": az, "elevation": el},
        height=600, width=800,
    )
    return save_png(img, os.path.join(V3_OUT, fname))


def check_dual_hand_parallel(sim: G1HomeSim):
    print("\n=== Check 1: Dual-Hand Parallel Carry (R=GlassCup, L=Jar -> DiningTable) ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=800, height=600, cam_mode="pip")
    sim.attach_recorder(rec)
    try:
        sim._sync_hud(step="1/4", tool="navigate(GlassCup)")
        _walk_to(sim, "GlassCup", hand="right")
        sim._sync_hud(step="1/4", tool="pickup(GlassCup,R)")
        ok, err, det = sim.execute_pickup("GlassCup", side="right")
        assert ok, f"右手抓取 GlassCup 失败: {err} {det}"

        sim._sync_hud(step="2/4", tool="navigate(Jar)")
        _walk_to(sim, "Jar", hand="left")
        sim._sync_hud(step="2/4", tool="pickup(Jar,L)")
        ok, err, det = sim.execute_pickup("Jar", side="left")
        assert ok, f"左手抓取 Jar 失败: {err} {det}"
        assert sim.held == {"right": "GlassCup", "left": "Jar"}, f"双手持物状态异常: {sim.held}"
        p_carry = _snap_pip(sim, rec, "v3_dual_hand_carrying.png")

        sim._sync_hud(step="3/4", tool="navigate(DiningTable)")
        _walk_to(sim, "DiningTable", hand="both")

        slot_r = sim.find_free_slot("DiningTable", hand="right")
        assert slot_r is not None
        sim._sync_hud(step="4/4", tool="put_down(GlassCup,R)")
        ok, err, det = sim.execute_put_down(slot_r, "GlassCup", rec_name="DiningTable", side="right")
        assert ok, f"右手放 GlassCup 失败: {err} {det}"

        slot_l = sim.find_free_slot("DiningTable", hand="left")
        assert slot_l is not None
        sim._sync_hud(step="4/4", tool="put_down(Jar,L)")
        ok, err, det = sim.execute_put_down(slot_l, "Jar", rec_name="DiningTable", side="left")
        assert ok, f"左手放 Jar 失败: {err} {det}"

        sim.hold_station(0.5)
        cup_loc = sim.infer_object_receptacle("GlassCup")
        jar_loc = sim.infer_object_receptacle("Jar")
        cup_tilt = _obj_tilt_deg(sim, "GlassCup")
        jar_tilt = _obj_tilt_deg(sim, "Jar")
        assert cup_loc == "DiningTable" and jar_loc == "DiningTable", f"loc err: cup={cup_loc}, jar={jar_loc}"
        assert cup_tilt < 10.0 and jar_tilt < 10.0, f"倾角过大: cup={cup_tilt:.2f}, jar={jar_tilt:.2f}"
        assert sim.is_stable()
        p_landed = _snap_pip(sim, rec, "v3_dual_hand_landed.png")
        mp4 = rec.save(os.path.join(V3_OUT, "v3_dual_hand_parallel_pip.mp4"))
    finally:
        sim.attach_recorder(None)
        rec.close()

    out = {
        "cup_loc": cup_loc, "cup_tilt_deg": round(cup_tilt, 2),
        "jar_loc": jar_loc, "jar_tilt_deg": round(jar_tilt, 2),
        "stable": sim.is_stable(), "mp4": mp4, "renders": [p_carry, p_landed],
    }
    print(f"  [Check 1 PASS] {out}")
    return out


def check_bimanual_large_items(sim: G1HomeSim):
    print("\n=== Check 2: Bimanual 16-DoF Carry (Pot->DiningTable & Basket->CoffeeTable) ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=800, height=600, cam_mode="pip")
    sim.attach_recorder(rec)
    try:
        # 2A: Pot (Stove -> DiningTable)
        sim._sync_hud(step="1/4", tool="navigate(Pot)")
        _walk_to(sim, "Pot", hand="both")
        sim._sync_hud(step="1/4", tool="pickup_bimanual(Pot)")
        ok, err, det = sim.execute_pickup("Pot", side="both")
        assert ok and sim.held_bimanual == "Pot", f"双手端锅失败: {err} {det}"
        p_pot_carry = _snap_pip(sim, rec, "v3_bimanual_pot_carry.png")

        sim._sync_hud(step="2/4", tool="navigate(DiningTable)")
        _walk_to(sim, "DiningTable", hand="both", slot_pos=[0.38, -1.33, 0.752])
        sim._sync_hud(step="2/4", tool="put_down_bimanual(Pot)")
        ok, err, det = sim.execute_put_down([0.38, -1.33, 0.752], "Pot", rec_name="DiningTable", side="both")
        assert ok, f"双手放锅失败: {err} {det}"
        sim.hold_station(0.4)
        pot_loc = sim.infer_object_receptacle("Pot")
        pot_tilt = _obj_tilt_deg(sim, "Pot")
        assert pot_loc == "DiningTable" and pot_tilt < 10.0, f"Pot err: loc={pot_loc}, tilt={pot_tilt:.2f}"
        assert sim.infer_object_receptacle("FruitBowl") == "DiningTable", "FruitBowl 被误碰掉落餐桌!"
        p_pot_land = _snap_pip(sim, rec, "v3_bimanual_pot_landed.png")

        # 2B: Basket (SideCabinet -> CoffeeTable)
        sim._sync_hud(step="3/4", tool="navigate(Basket)")
        _walk_to(sim, "Basket", hand="both")
        sim._sync_hud(step="3/4", tool="pickup_bimanual(Basket)")
        ok, err, det = sim.execute_pickup("Basket", side="both")
        assert ok and sim.held_bimanual == "Basket", f"双手端收纳篮失败: {err} {det}"
        p_bsk_carry = _snap_pip(sim, rec, "v3_bimanual_basket_carry.png")

        sim._sync_hud(step="4/4", tool="navigate(CoffeeTable)")
        _walk_to(sim, "CoffeeTable", hand="both", slot_pos=[-3.00, -0.35, 0.682])
        sim._sync_hud(step="4/4", tool="put_down_bimanual(Basket)")
        ok, err, det = sim.execute_put_down([-3.00, -0.35, 0.682], "Basket", rec_name="CoffeeTable", side="both")
        assert ok, f"双手放收纳篮失败: {err} {det}"
        sim.hold_station(0.4)
        bsk_loc = sim.infer_object_receptacle("Basket")
        bsk_tilt = _obj_tilt_deg(sim, "Basket")
        assert bsk_loc == "CoffeeTable" and bsk_tilt < 10.0, f"Basket err: loc={bsk_loc}, tilt={bsk_tilt:.2f}"
        assert sim.infer_object_receptacle("Pitcher") == "CoffeeTable", "Pitcher 被误碰掉落茶几!"
        assert sim.is_stable()
        p_bsk_land = _snap_pip(sim, rec, "v3_bimanual_basket_landed.png")
        mp4 = rec.save(os.path.join(V3_OUT, "v3_bimanual_pot_and_basket_pip.mp4"))
    finally:
        sim.attach_recorder(None)
        rec.close()

    out = {
        "pot_loc": pot_loc, "pot_tilt_deg": round(pot_tilt, 2),
        "basket_loc": bsk_loc, "basket_tilt_deg": round(bsk_tilt, 2),
        "stable": sim.is_stable(), "mp4": mp4,
        "renders": [p_pot_carry, p_pot_land, p_bsk_carry, p_bsk_land],
    }
    print(f"  [Check 2 PASS] {out}")
    return out


def check_interactive_appliances(sim: G1HomeSim):
    print("\n=== Check 3: Interactive Appliances (CoffeeMachine, Toaster, Stove, LivingLamp) ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=800, height=600, cam_mode="pip")
    sim.attach_recorder(rec)
    try:
        for idx, app in enumerate(["CoffeeMachine", "Toaster", "Stove"], start=1):
            sim._sync_hud(step=f"{idx}/4", tool=f"toggle_on({app})")
            _walk_to(sim, app, hand="right")
            ok, err, det = sim.execute_toggle_appliance(app, turn_on=True)
            assert ok and sim.is_appliance_on(app), f"{app} 开启失败: {err} {det}"

        p_kitchen = _snap_focus(sim, [-0.55, 2.20, 0.95], 2.7, 90.0, -18.0, "v3_appliances_kitchen_on.png")

        sim._sync_hud(step="4/4", tool="toggle_on(LivingLamp)")
        _walk_to(sim, "LivingLamp", hand="right")
        ok, err, det = sim.execute_toggle_appliance("LivingLamp", turn_on=True)
        assert ok and sim.is_appliance_on("LivingLamp"), f"LivingLamp 开启失败: {err} {det}"
        p_lamp = _snap_focus(sim, [-3.65, -1.35, 0.85], 3.3, 125.0, -20.0, "v3_living_lamp_on.png")
        mp4 = rec.save(os.path.join(V3_OUT, "v3_appliances_pip.mp4"))
    finally:
        sim.attach_recorder(None)
        rec.close()

    states = {k: sim.is_appliance_on(k) for k in ("CoffeeMachine", "Toaster", "Stove", "LivingLamp")}
    assert all(states.values()) and sim.is_stable()
    assert sim.infer_object_receptacle("Kettle") == "KitchenCounter", "Kettle 被误碰掉落台面!"
    out = {"appliance_states": states, "kettle_loc": "KitchenCounter", "stable": sim.is_stable(), "mp4": mp4, "renders": [p_kitchen, p_lamp]}
    print(f"  [Check 3 PASS] {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,3", help="逗号分隔的检查编号 (默认 1,2,3)")
    args = ap.parse_args()
    sel = {int(x.strip()) for x in args.only.split(",") if x.strip()}

    os.makedirs(V3_OUT, exist_ok=True)
    res_path = os.path.join(V3_OUT, "results.json")
    results = {}
    if os.path.exists(res_path):
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = {}

    sim = G1HomeSim()
    if 1 in sel:
        results["check_1_dual_hand_parallel"] = check_dual_hand_parallel(sim)
    if 2 in sel:
        results["check_2_bimanual_large_items"] = check_bimanual_large_items(sim)
    if 3 in sel:
        results["check_3_interactive_appliances"] = check_interactive_appliances(sim)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL V3 CAPABILITY CHECKS PASSED -> {res_path}")


if __name__ == "__main__":
    main()
