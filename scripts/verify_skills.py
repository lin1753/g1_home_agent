#!/usr/bin/env python
"""verify_skills.py — V4 技能层、结构化错误码、多步搬运链、卧室穿门、交接与托盘端到端验证 (Suites A–F)。"""
import base64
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
    inspect_view,
    list_objects,
    navigate_to,
    open_container,
    pickup,
    put_down,
    toggle_appliance,
    transfer_hand,
)

SKILL_OUT = os.path.join(OUT, "skill_verify")


def _snap(sim: G1HomeSim, filename: str, cam=None) -> str:
    if cam is None:
        cam = {"lookat": [-0.10, -1.15, 0.65], "distance": 11.4, "azimuth": 90.0, "elevation": -42.0}
    return save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), os.path.join(SKILL_OUT, filename))


def _assert(cond, msg):
    assert cond, msg


def run_suite_a(sim: G1HomeSim):
    sim.reset()
    cases = []

    def _check(label, res, exp_err, extra_check=None):
        assert not res["success"] and res["error"] == exp_err, f"[{label}] 期望 {exp_err}, 实得 {res}"
        if extra_check is not None:
            extra_check(res)
        cases.append({"case": label, "error": res["error"], "detail": res["error_detail"]})
        print(f"  [Suite A] {label}: {res['error']} OK")

    # 感知只读检查 (V4: 14 物体 + 18 承载体/房门 + 6 独立电器 = 38)
    lo = list_objects(sim)
    assert lo["success"] and len(lo["items"]) == 38, f"期望 38 项, 实得 {len(lo['items'])}"
    assert lo["current_room"] in ("DiningRoom", "Kitchen")
    assert "BedroomDoor" in lo["closed_room_doors"]

    lo_bed = list_objects(sim, room_filter="Bedroom")
    assert lo_bed["success"] and all(
        (x["room"] == "Bedroom" or x.get("is_room_door")) for x in lo_bed["items"]
    ), f"room_filter=Bedroom 异常: {lo_bed['items']}"
    _check("invalid_room_filter", list_objects(sim, room_filter="Attic"), "BAD_ARGS")

    gi = get_object_info(sim, "honeybottle")
    assert gi["success"] and gi["name"] == "HoneyBottle" and gi["in_closed_container"] is True
    assert "relative_side" in gi and "recommended_hand" in gi and "room" in gi

    gi_tray = get_object_info(sim, "Tray")
    assert gi_tray["success"] and gi_tray["receptacle"] is True and gi_tray["is_tray"] is True

    iv = inspect_view(sim, include_image=False)
    assert iv["success"] and "Bedroom" in iv["occluded_rooms"], f"门关时 Bedroom 应在遮挡列表: {iv}"

    _check("door_closed_on_path", navigate_to(sim, "Nightstand"), "DOOR_CLOSED_ON_PATH",
           lambda r: _assert("BedroomDoor" in (r.get("blocking_doors") or []), f"blockers mismatch: {r}"))
    _check("pickup_closed_microwave", pickup(sim, "HoneyBottle"), "OBJECT_IN_CLOSED_CONTAINER",
           lambda r: _assert(r.get("container") == "Microwave", "container mismatch"))
    _check("pickup_closed_fridge", pickup(sim, "Juice"), "OBJECT_IN_CLOSED_CONTAINER",
           lambda r: _assert(r.get("container") == "Fridge", "container mismatch"))
    _check("pickup_furniture", pickup(sim, "DiningTable"), "NOT_PICKUPABLE")
    _check("pickup_missing", pickup(sim, "MissingApple"), "OBJECT_NOT_FOUND")
    _check("putdown_not_holding", put_down(sim, "DiningTable"), "NOT_HOLDING")
    _check("putdown_room_door", put_down(sim, "DiningTable") if False else None or {"success": False, "error": "SKIP"} if False else (lambda: (sim.reset(init_held="GlassCup"), put_down(sim, "BedroomDoor"))[1])(), "NOT_A_RECEPTACLE")
    sim.reset()
    _check("open_non_container", open_container(sim, "DiningTable"), "NOT_OPENABLE")
    _check("toggle_non_appliance", toggle_appliance(sim, "DiningTable"), "NOT_TOGGLEABLE")
    _check("open_fridge_too_far", open_container(sim, "Fridge"), "TOO_FAR")
    _check("pickup_cup_too_far", pickup(sim, "GlassCup"), "TOO_FAR")
    _check("transfer_not_holding", transfer_hand(sim), "NOT_HOLDING")

    sim.set_obstacle([0.10, -0.85, 0.275])
    _check("nav_path_blocked", navigate_to(sim, "DiningTable"), "PATH_BLOCKED")
    sim.set_obstacle(None)

    sim.reset(init_held="GlassCup")
    _check("bimanual_hands_busy", pickup(sim, "Pot"), "HANDS_BUSY")
    sim.reset(partial_obs=True)
    _check("partial_obs_not_visible", get_object_info(sim, "Juice"), "NOT_VISIBLE")
    sim.reset()
    return cases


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
        (navigate_to, {"target_name": "GlassCup", "hand": "right"}),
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


def run_suite_f(sim: G1HomeSim):
    print("\n=== Suite F: V4 Handover, Bedroom Door Recovery, Tray Combo, Oven/Appliances & inspect_view ===")
    # 1. Right pickup -> transfer_hand (right->left) -> left put_down + inspect_view(include_image=True)
    sim.reset()
    assert navigate_to(sim, "GlassCup", hand="right")["success"]
    rp = pickup(sim, "GlassCup", hand="right")
    assert rp["success"] and rp["hand"] == "right", rp
    rt = transfer_hand(sim, from_hand="right", to_hand="left")
    assert rt["success"] and rt["held_left"] == "GlassCup" and rt["held_right"] is None, rt
    assert navigate_to(sim, "DiningTable", hand="left")["success"]
    rput = put_down(sim, "DiningTable", hand="left")
    assert rput["success"] and sim.infer_object_receptacle("GlassCup") == "DiningTable", rput

    iv = inspect_view(sim, include_image=True)
    assert iv["success"] and iv.get("image_captured") and len(base64.b64decode(iv["_image_b64"])) > 500, iv

    # 2. BedroomDoor DOOR_CLOSED_ON_PATH -> ergonomic left open -> BedroomLamp -> ergonomic right close
    r_blk = navigate_to(sim, "BedroomLamp")
    assert (not r_blk["success"]) and r_blk["error"] == "DOOR_CLOSED_ON_PATH", r_blk
    assert navigate_to(sim, "BedroomDoor")["success"]
    ro_bd = open_container(sim, "BedroomDoor")
    assert ro_bd["success"] and ro_bd["hand"] == "left" and ro_bd["is_open"] is True, ro_bd
    assert navigate_to(sim, "BedroomLamp")["success"]
    assert sim.current_room() == "Bedroom"
    rt_bl = toggle_appliance(sim, "BedroomLamp", state="on")
    assert rt_bl["success"] and sim.is_appliance_on("BedroomLamp") is True, rt_bl
    assert navigate_to(sim, "BedroomDoor")["success"]
    rc_bd = close_container(sim, "BedroomDoor")
    assert rc_bd["success"] and rc_bd["hand"] == "right" and rc_bd["is_open"] is False, rc_bd

    # 3. Tray combo transport: SandwichBread + GlassCup -> Tray -> CoffeeTable
    sim.reset()
    for fn, kw in [
        (navigate_to, {"target_name": "SandwichBread"}),
        (pickup, {"object_name": "SandwichBread"}),
        (navigate_to, {"target_name": "Tray"}),
        (put_down, {"receptacle_name": "Tray"}),
        (navigate_to, {"target_name": "GlassCup"}),
        (pickup, {"object_name": "GlassCup"}),
        (navigate_to, {"target_name": "Tray"}),
        (put_down, {"receptacle_name": "Tray"}),
        (navigate_to, {"target_name": "Tray"}),
        (pickup, {"object_name": "Tray"}),
        (navigate_to, {"target_name": "CoffeeTable"}),
        (put_down, {"receptacle_name": "CoffeeTable"}),
    ]:
        r = fn(sim, **kw)
        assert r["success"], f"Suite F Tray combo 失败: {kw} -> {r}"
    assert sim.infer_object_receptacle("Tray") == "CoffeeTable"
    assert set(sim.objects_on_tray()) >= {"SandwichBread", "GlassCup"}

    # 4. Oven open/close + Faucet + DeskLamp
    assert navigate_to(sim, "Oven")["success"]
    assert open_container(sim, "Oven")["success"]
    assert close_container(sim, "Oven")["success"]
    assert navigate_to(sim, "Faucet")["success"]
    assert toggle_appliance(sim, "Faucet", state="on")["success"]
    assert navigate_to(sim, "DeskLamp")["success"]
    assert toggle_appliance(sim, "DeskLamp", state="on")["success"]
    assert sim.current_room() == "Study"
    assert sim.is_appliance_on("Faucet") and sim.is_appliance_on("DeskLamp")
    print("  [Suite F] PASS")
    return {
        "handover_ok": True,
        "inspect_view_image_ok": True,
        "bedroom_door_ergo": (ro_bd["hand"], rc_bd["hand"]),
        "tray_combo_passengers": sim.objects_on_tray(),
        "oven_faucet_desklamp_ok": True,
    }


def main():
    os.makedirs(SKILL_OUT, exist_ok=True)
    sim = G1HomeSim()
    print("=== Suite A: V4 Structured Error-Code & Egocentric Verification ===")
    sa = run_suite_a(sim)
    sb = run_suite_b(sim)
    sc = run_suite_c(sim)
    sd = run_suite_d(sim)
    se = run_suite_e(sim)
    sf = run_suite_f(sim)

    summary = {
        "suite_a_errors": sa,
        "suite_b_chain1": sb,
        "suite_c_chain2": sc,
        "suite_d_recovery": sd,
        "suite_e_v3": se,
        "suite_f_v4": sf,
    }
    out_json = os.path.join(SKILL_OUT, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nALL SKILL SUITES PASSED -> {out_json}")


if __name__ == "__main__":
    main()
