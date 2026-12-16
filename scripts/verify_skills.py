#!/usr/bin/env python
"""verify_skills.py — Phase 2 技能层、结构化错误码、多步搬运链与 MP4 回放端到端验证。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402
from skills.home_skills import (  # noqa: E402
    close_container,
    drop,
    get_object_info,
    list_objects,
    navigate_to,
    open_container,
    pickup,
    put_down,
    toggle_appliance,
)

SKILL_OUT = os.path.join(OUT, "skill_verify")


def _snap(sim: G1HomeSim, filename: str, cam=None) -> str:
    if cam is None:
        cam = {"lookat": [-0.25, 0.10, 0.75], "distance": 6.4, "azimuth": 78.0, "elevation": -30.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(SKILL_OUT, filename))


def run_suite_a(sim: G1HomeSim):
    sim.reset()
    cases = []

    def _check(label, res, exp_err, extra_check=None):
        assert not res["success"] and res["error"] == exp_err, f"[{label}] 期望 {exp_err}, 实得 {res}"
        if extra_check is not None:
            extra_check(res)
        cases.append({"case": label, "error": res["error"], "detail": res["error_detail"]})
        print(f"  [Suite A] {label}: {res['error']} OK")

    # 感知只读检查 (V3: 10 物体 + 9 承载体 + 3 独立电器 = 22)
    lo = list_objects(sim)
    assert lo["success"] and len(lo["items"]) == 22, f"期望 22 项, 实得 {len(lo['items'])}"
    gi = get_object_info(sim, "honeybottle")
    assert gi["success"] and gi["name"] == "HoneyBottle" and gi["in_closed_container"] is True

    _check("pickup_closed_microwave", pickup(sim, "HoneyBottle"), "OBJECT_IN_CLOSED_CONTAINER",
           lambda r: _assert(r.get("container") == "Microwave", "container mismatch"))
    _check("pickup_closed_fridge", pickup(sim, "Juice"), "OBJECT_IN_CLOSED_CONTAINER",
           lambda r: _assert(r.get("container") == "Fridge", "container mismatch"))
    _check("pickup_furniture", pickup(sim, "DiningTable"), "NOT_PICKUPABLE")
    _check("pickup_missing", pickup(sim, "MissingApple"), "OBJECT_NOT_FOUND")
    _check("putdown_not_holding", put_down(sim, "DiningTable"), "NOT_HOLDING")
    _check("open_non_container", open_container(sim, "DiningTable"), "NOT_OPENABLE")
    _check("toggle_non_appliance", toggle_appliance(sim, "DiningTable"), "NOT_TOGGLEABLE")
    _check("open_fridge_too_far", open_container(sim, "Fridge"), "TOO_FAR")
    _check("pickup_cup_too_far", pickup(sim, "GlassCup"), "TOO_FAR")

    sim.set_obstacle([0.10, -0.85, 0.275])
    _check("nav_path_blocked", navigate_to(sim, "DiningTable"), "PATH_BLOCKED")
    sim.set_obstacle(None)

    sim.reset(init_held="GlassCup")
    _check("bimanual_hands_busy", pickup(sim, "Pot"), "HANDS_BUSY")
    sim.reset(partial_obs=True)
    _check("partial_obs_not_visible", get_object_info(sim, "Juice"), "NOT_VISIBLE")
    sim.reset()
    return cases


def _assert(cond, msg):
    assert cond, msg


def run_suite_b(sim: G1HomeSim):
    print("\n=== Suite B: Chain 1 (GlassCup: KitchenCounter -> DiningTable) ===")
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="overview")
    sim.attach_recorder(rec)
    try:
        sim.reset()
        steps = []

        for fn, arg in [
            (navigate_to, "GlassCup"),
            (pickup, "GlassCup"),
        ]:
            r = fn(sim, arg)
            print(f"  {fn.__name__}({arg}): {r}")
            assert r["success"], f"Suite B 失败: {r}"
            steps.append({"op": f"{fn.__name__}({arg})", "res": r})

        p_picked = _snap(
            sim, "chain1_picked.png",
            cam={"lookat": [-0.35, 1.65, 0.90], "distance": 1.65, "azimuth": 40.0, "elevation": -18.0},
        )

        for fn, arg in [
            (navigate_to, "DiningTable"),
            (put_down, "DiningTable"),
        ]:
            r = fn(sim, arg)
            print(f"  {fn.__name__}({arg}): {r}")
            assert r["success"], f"Suite B 失败: {r}"
            steps.append({"op": f"{fn.__name__}({arg})", "res": r})

        assert sim.is_stable() and sim.held_object is None
        loc = sim.infer_object_receptacle("GlassCup")
        assert loc == "DiningTable", f"GlassCup 期望在 DiningTable, 实得 {loc}"
        p_placed = _snap(
            sim, "chain1_placed.png",
            cam={"lookat": [0.05, -1.25, 0.85], "distance": 1.85, "azimuth": 135.0, "elevation": -22.0},
        )
        mp4 = rec.save(os.path.join(SKILL_OUT, "chain1_cup_to_table.mp4"))
        print(f"  [Suite B] PASS -> loc={loc}, mp4={mp4}")
        return {"steps": steps, "final_location": loc, "mp4": mp4, "renders": [p_picked, p_placed]}
    finally:
        sim.attach_recorder(None)
        rec.close()


def run_suite_c(sim: G1HomeSim):
    print("\n=== Suite C: Chain 2 (Microwave HoneyBottle -> DiningTable & Fridge Juice -> KitchenCounter) ===")
    rec = VideoRecorder(sim.m, fps=20, width=640, height=480, cam_mode="overview")
    sim.attach_recorder(rec)
    try:
        sim.reset()
        steps = []
        renders = []

        seq1 = [
            (navigate_to, "Microwave"),
            (open_container, "Microwave"),
            (pickup, "HoneyBottle"),
        ]
        for fn, arg in seq1:
            r = fn(sim, arg)
            print(f"  {fn.__name__}({arg}): {r}")
            assert r["success"], f"Suite C 失败: {r}"
            steps.append({"op": f"{fn.__name__}({arg})", "res": r})
        renders.append(_snap(
            sim, "chain2_honey_picked.png",
            cam={"lookat": [1.00, 1.80, 0.92], "distance": 1.65, "azimuth": 125.0, "elevation": -18.0},
        ))

        seq2 = [
            (navigate_to, "DiningTable"),
            (put_down, "DiningTable"),
            (navigate_to, "Fridge"),
            (open_container, "Fridge"),
            (pickup, "Juice"),
        ]
        for fn, arg in seq2:
            r = fn(sim, arg)
            print(f"  {fn.__name__}({arg}): {r}")
            assert r["success"], f"Suite C 失败: {r}"
            steps.append({"op": f"{fn.__name__}({arg})", "res": r})
        renders.append(_snap(
            sim, "chain2_juice_picked.png",
            cam={"lookat": [2.35, 1.75, 0.95], "distance": 1.85, "azimuth": 48.0, "elevation": -18.0},
        ))

        seq3 = [
            (navigate_to, "KitchenCounter"),
            (put_down, "KitchenCounter"),
        ]
        for fn, arg in seq3:
            r = fn(sim, arg)
            print(f"  {fn.__name__}({arg}): {r}")
            assert r["success"], f"Suite C 失败: {r}"
            steps.append({"op": f"{fn.__name__}({arg})", "res": r})
        renders.append(_snap(sim, "chain2_final.png"))

        assert sim.is_stable() and sim.held_object is None
        loc_honey = sim.infer_object_receptacle("HoneyBottle")
        loc_juice = sim.infer_object_receptacle("Juice")
        assert loc_honey == "DiningTable", f"HoneyBottle 期望在 DiningTable, 实得 {loc_honey}"
        assert loc_juice == "KitchenCounter", f"Juice 期望在 KitchenCounter, 实得 {loc_juice}"
        mp4 = rec.save(os.path.join(SKILL_OUT, "chain2_containers.mp4"))
        print(f"  [Suite C] PASS -> HoneyBottle={loc_honey}, Juice={loc_juice}, mp4={mp4}")
        return {
            "steps": steps,
            "honey_location": loc_honey,
            "juice_location": loc_juice,
            "mp4": mp4,
            "renders": renders,
        }
    finally:
        sim.attach_recorder(None)
        rec.close()


def run_suite_d(sim: G1HomeSim):
    print("\n=== Suite D: RECEPTACLE_CLOSED + drop() Recovery + Drawer Open/Close ===")
    sim.reset()
    r1 = navigate_to(sim, "Jar")
    assert r1["success"], r1
    r2 = pickup(sim, "Jar")
    assert r2["success"], r2

    r_closed = put_down(sim, "Microwave")
    assert not r_closed["success"] and r_closed["error"] == "RECEPTACLE_CLOSED", r_closed
    print(f"  put_down(Microwave) while closed -> {r_closed['error']} OK")

    r_drop = drop(sim)
    assert r_drop["success"] and sim.held_object is None, r_drop
    loc_jar = sim.infer_object_receptacle("Jar")
    assert loc_jar == "Floor", f"Jar drop 后期望在 Floor, 实得 {loc_jar}"
    print(f"  drop(Jar) -> location={loc_jar} OK")

    r3 = navigate_to(sim, "Drawer")
    assert r3["success"], r3
    r4 = open_container(sim, "Drawer")
    assert r4["success"] and r4["is_open"] is True, r4
    r5 = close_container(sim, "Drawer")
    assert r5["success"] and r5["is_open"] is False, r5
    assert sim.is_stable()
    print("  [Suite D] PASS")
    return {
        "receptacle_closed_ok": True,
        "jar_after_drop": loc_jar,
        "drawer_open_close_ok": True,
    }


def run_suite_e(sim: G1HomeSim):
    print("\n=== Suite E: V3 Dual-Hand Parallel + Bimanual Pot + Appliance + Partial Obs ===")
    sim.reset()
    # 1. Dual-hand parallel GlassCup (R) + Jar (L) -> DiningTable
    for fn, kw in [
        (navigate_to, {"target_name": "GlassCup"}),
        (pickup, {"object_name": "GlassCup", "hand": "right"}),
        (navigate_to, {"target_name": "Jar", "hand": "left"}),
        (pickup, {"object_name": "Jar", "hand": "left"}),
        (navigate_to, {"target_name": "DiningTable", "hand": "both"}),
        (put_down, {"receptacle_name": "DiningTable", "object_name": "GlassCup"}),
        (put_down, {"receptacle_name": "DiningTable", "object_name": "Jar"}),
    ]:
        r = fn(sim, **kw)
        assert r["success"], f"Suite E dual-hand 失败: {kw} -> {r}"
    assert sim.infer_object_receptacle("GlassCup") == "DiningTable"
    assert sim.infer_object_receptacle("Jar") == "DiningTable"

    # 2. Bimanual Pot -> DiningTable + toggle CoffeeMachine
    sim.reset()
    for fn, kw in [
        (navigate_to, {"target_name": "Pot"}),
        (pickup, {"object_name": "Pot"}),
        (navigate_to, {"target_name": "DiningTable"}),
        (put_down, {"receptacle_name": "DiningTable"}),
        (navigate_to, {"target_name": "CoffeeMachine"}),
        (toggle_appliance, {"appliance_name": "CoffeeMachine", "state": "on"}),
    ]:
        r = fn(sim, **kw)
        assert r["success"], f"Suite E bimanual/appliance 失败: {kw} -> {r}"
    assert sim.infer_object_receptacle("Pot") == "DiningTable"
    assert sim.is_appliance_on("CoffeeMachine") is True

    # 3. Partial-obs discovery of HoneyBottle inside Microwave
    sim.reset(partial_obs=True)
    assert all(x["name"] != "HoneyBottle" for x in list_objects(sim)["items"])
    assert navigate_to(sim, "Microwave")["success"]
    ro = open_container(sim, "Microwave")
    assert ro["success"] and "HoneyBottle" in ro.get("revealed_objects", []), ro
    assert get_object_info(sim, "HoneyBottle")["success"]
    print("  [Suite E] PASS")
    return {"dual_hand_ok": True, "bimanual_pot_ok": True, "appliance_ok": True, "partial_obs_ok": True}


def main():
    os.makedirs(SKILL_OUT, exist_ok=True)
    sim = G1HomeSim()
    print("=== Suite A: Structured Error-Code Verification ===")
    sa = run_suite_a(sim)
    sb = run_suite_b(sim)
    sc = run_suite_c(sim)
    sd = run_suite_d(sim)
    se = run_suite_e(sim)

    summary = {
        "suite_a_errors": sa,
        "suite_b_chain1": sb,
        "suite_c_chain2": sc,
        "suite_d_recovery": sd,
        "suite_e_v3": se,
    }
    out_json = os.path.join(SKILL_OUT, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nALL SKILL SUITES PASSED -> {out_json}")


if __name__ == "__main__":
    main()
