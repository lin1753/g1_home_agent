#!/usr/bin/env python
"""scripts/verify_v2_realism.py — V2 四项真实度专项验证与近景/全景高清视频录制。"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402
from skills.home_skills import (  # noqa: E402
    close_container,
    navigate_to,
    open_container,
    pickup,
    put_down,
)

V2_OUT = os.path.join(OUT, "v2_verify")


def _tilt_deg(sim: G1HomeSim, obj_name: str) -> float:
    bid = sim.m.body(sim.meta["objects"][obj_name]["body"]).id
    R = sim.d.xmat[bid].reshape(3, 3)
    return float(math.degrees(math.acos(np.clip(float(R[2, 2]), -1.0, 1.0))))


def _body_rpy(sim: G1HomeSim) -> tuple[float, float]:
    w, x, y, z = sim.d.qpos[3:7]
    roll = float(math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))
    pitch = float(math.degrees(math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))))
    return roll, pitch


def _snap_follow(sim: G1HomeSim, fname: str, az_offset: float = -52.0) -> str:
    px, py, pz, yaw = sim.robot_pose()
    cam = {
        "lookat": [px, py, max(0.78, pz + 0.05)],
        "distance": 2.05,
        "azimuth": float(math.degrees(yaw)) + float(az_offset),
        "elevation": -18.0,
    }
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(V2_OUT, fname))


def _snap_overview(sim: G1HomeSim, fname: str) -> str:
    cam = {"lookat": [-0.25, 0.10, 0.75], "distance": 6.4, "azimuth": 78.0, "elevation": -30.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(V2_OUT, fname))


def check_1_gait_smoothness(sim: G1HomeSim):
    print("\n=== Check 1 (A): Smooth Gait & Standing Stability Quantification ===")
    sim.reset()
    rolls_w, pitches_w = [], []
    orig_step = sim.step_tick

    def _rec_walk(vx, vy, vyaw, **kwargs):
        orig_step(vx, vy, vyaw, **kwargs)
        r, p = _body_rpy(sim)
        rolls_w.append(r)
        pitches_w.append(p)

    sim.step_tick = _rec_walk
    res = navigate_to(sim, "DiningTable")
    assert res["success"], res
    n_walk = len(rolls_w)
    assert sim.hold_station(2.5)
    sim.step_tick = orig_step

    walk_r, walk_p = rolls_w[:n_walk], pitches_w[:n_walk]
    stand_r, stand_p = rolls_w[n_walk:], pitches_w[n_walk:]
    stats = {
        "walk_roll_std_deg": round(float(np.std(walk_r)), 3),
        "walk_pitch_std_deg": round(float(np.std(walk_p)), 3),
        "stand_roll_std_deg": round(float(np.std(stand_r)), 3),
        "stand_pitch_std_deg": round(float(np.std(stand_p)), 3),
        "max_tilt_deg": round(float(max(max(abs(v) for v in rolls_w), max(abs(v) for v in pitches_w))), 3),
    }
    print(f"  [Check 1] PASS: {stats}")
    assert stats["max_tilt_deg"] < 14.0, stats
    return stats


def check_2_zero_teleport(sim: G1HomeSim):
    print("\n=== Check 2 (B): Over-Table Clearance & Zero-Teleport Cup + Tall Juice ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="follow")
    sim.attach_recorder(rec)
    try:
        for fn, arg in [(navigate_to, "GlassCup"), (pickup, "GlassCup")]:
            r = fn(sim, arg)
            assert r["success"], r
        p_cup_held = _snap_follow(sim, "v2_cup_held.png", az_offset=42.0)
        for fn, arg in [(navigate_to, "DiningTable"), (put_down, "DiningTable")]:
            r = fn(sim, arg)
            assert r["success"], r
        cup_tilt = _tilt_deg(sim, "GlassCup")
        cup_loc = sim.infer_object_receptacle("GlassCup")
        assert cup_loc == "DiningTable" and cup_tilt < 6.0, f"GlassCup loc={cup_loc}, tilt={cup_tilt}"
        p_cup_landed = _snap_follow(sim, "v2_cup_landed.png")

        for fn, arg in [
            (navigate_to, "Fridge"),
            (open_container, "Fridge"),
            (pickup, "Juice"),
            (navigate_to, "KitchenCounter"),
            (put_down, "KitchenCounter"),
        ]:
            r = fn(sim, arg)
            assert r["success"], f"{fn.__name__}({arg}) failed: {r}"
        juice_tilt = _tilt_deg(sim, "Juice")
        juice_loc = sim.infer_object_receptacle("Juice")
        assert juice_loc == "KitchenCounter" and juice_tilt < 8.0, f"Juice loc={juice_loc}, tilt={juice_tilt}"
        p_juice_landed = _snap_follow(sim, "v2_juice_landed.png")

        assert navigate_to(sim, "Fridge")["success"]
        assert close_container(sim, "Fridge")["success"]
        mp4 = rec.save(os.path.join(V2_OUT, "v2_zero_teleport_cup_and_juice.mp4"))
        out = {
            "cup_loc": cup_loc,
            "cup_tilt_deg": round(cup_tilt, 2),
            "juice_loc": juice_loc,
            "juice_tilt_deg": round(juice_tilt, 2),
            "mp4": mp4,
            "renders": [p_cup_held, p_cup_landed, p_juice_landed],
        }
        print(f"  [Check 2] PASS: {out}")
        return out
    finally:
        sim.attach_recorder(None)
        rec.close()


def check_3_passive_doors(sim: G1HomeSim):
    print("\n=== Check 3 (C): Passive Hand-Pulled Doors + Dual-Hand Drawer Manipulation ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="follow")
    sim.attach_recorder(rec)
    try:
        # 1. Microwave passive pull open & push close
        assert navigate_to(sim, "Microwave")["success"]
        r_mw_o = open_container(sim, "Microwave")
        assert r_mw_o["success"] and r_mw_o["is_open"] is True, r_mw_o
        p_mw = _snap_follow(sim, "v2_passive_mw_open.png")
        r_mw_c = close_container(sim, "Microwave")
        assert r_mw_c["success"] and r_mw_c["is_open"] is False, r_mw_c

        # 2. Fridge passive whole-body pull open & close
        assert navigate_to(sim, "Fridge")["success"]
        r_fr_o = open_container(sim, "Fridge")
        assert r_fr_o["success"] and r_fr_o["is_open"] is True, r_fr_o
        p_fr = _snap_follow(sim, "v2_passive_fridge_open.png")
        assert navigate_to(sim, "Fridge")["success"]
        r_fr_c = close_container(sim, "Fridge")
        assert r_fr_c["success"] and r_fr_c["is_open"] is False, r_fr_c

        # 3. Dual-hand Drawer: hold GlassCup in RIGHT hand -> LEFT hand pulls passive Drawer -> put_down -> LEFT hand closes!
        assert navigate_to(sim, "GlassCup")["success"]
        assert pickup(sim, "GlassCup")["success"]
        assert navigate_to(sim, "Drawer")["success"]
        r_dr_o = open_container(sim, "Drawer")
        assert r_dr_o["success"] and r_dr_o["is_open"] is True, r_dr_o
        p_dr = _snap_follow(sim, "v2_passive_drawer_dual_hand.png")
        r_put = put_down(sim, "Drawer")
        assert r_put["success"], r_put
        r_dr_c = close_container(sim, "Drawer")
        assert r_dr_c["success"] and r_dr_c["is_open"] is False, r_dr_c
        cup_loc = sim.infer_object_receptacle("GlassCup")
        assert cup_loc == "Drawer", f"期望 GlassCup 在 Drawer, 实得 {cup_loc}"

        mp4 = rec.save(os.path.join(V2_OUT, "v2_passive_doors_and_drawer.mp4"))
        out = {
            "microwave_passive_ok": True,
            "fridge_passive_ok": True,
            "drawer_dual_hand_cup_loc": cup_loc,
            "mp4": mp4,
            "renders": [p_mw, p_fr, p_dr],
        }
        print(f"  [Check 3] PASS: {out}")
        return out
    finally:
        sim.attach_recorder(None)
        rec.close()


def check_4_cross_room(sim: G1HomeSim):
    print("\n=== Check 4 (D): 3-Zone Cross-Room Living/Dining/Kitchen Navigation ===")
    sim.reset()
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="overview")
    sim.attach_recorder(rec)
    try:
        seq = [
            (navigate_to, "Plant"),
            (pickup, "Plant"),
            (navigate_to, "DiningTable"),
            (put_down, "DiningTable"),
            (navigate_to, "Pitcher"),
            (pickup, "Pitcher"),
            (navigate_to, "KitchenCounter"),
            (put_down, "KitchenCounter"),
        ]
        for fn, arg in seq:
            r = fn(sim, arg)
            assert r["success"], f"{fn.__name__}({arg}) failed: {r}"
        plant_loc = sim.infer_object_receptacle("Plant")
        pitcher_loc = sim.infer_object_receptacle("Pitcher")
        assert plant_loc == "DiningTable" and pitcher_loc == "KitchenCounter"
        p_fin = _snap_overview(sim, "v2_cross_room_final.png")
        mp4 = rec.save(os.path.join(V2_OUT, "v2_cross_room_apartment.mp4"))
        out = {
            "plant_loc": plant_loc,
            "pitcher_loc": pitcher_loc,
            "sim_t_s": round(sim.sim_t, 2),
            "mp4": mp4,
            "render": p_fin,
        }
        print(f"  [Check 4] PASS: {out}")
        return out
    finally:
        sim.attach_recorder(None)
        rec.close()


def main():
    os.makedirs(V2_OUT, exist_ok=True)
    sim = G1HomeSim(torch_threads=4)
    results = {
        "check_1_gait": check_1_gait_smoothness(sim),
        "check_2_zero_teleport": check_2_zero_teleport(sim),
        "check_3_passive_doors": check_3_passive_doors(sim),
        "check_4_cross_room": check_4_cross_room(sim),
    }
    out_p = os.path.join(V2_OUT, "results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL 4 V2 REALISM CHECKS PASSED -> {out_p}")


if __name__ == "__main__":
    main()
