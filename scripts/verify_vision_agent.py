#!/usr/bin/env python
"""scripts/verify_vision_agent.py — V5 视觉闭环端到端离线 Mock 验证（含无 GT 泄露 & 图像窗口裁剪断言）。"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, OpenAILLMClient  # noqa: E402
from agent.memory import RollingContextCompactor, WorkingBlackboard  # noqa: E402
from agent.scheduler import HomeScheduler  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402
from skills.home_skills import (  # noqa: E402
    close_container,
    drop as skill_drop,
    get_object_info,
    list_objects,
    navigate_to,
    open_container,
    pickup,
    put_down,
)
from vision.detector_client import OpenVocabDetectorClient  # noqa: E402
from vision.vision_map import VisionMap, VisionPipeline  # noqa: E402


def _make_synth_frame(depth_val: float, cam_pos=None, width: int = 320, height: int = 240):
    cam = np.array([0.0, 0.0, 1.0] if cam_pos is None else cam_pos, dtype=float)
    # MuJoCo camera axes: +X right, +Y up, -Z forward (+Y world)
    R_cam = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ], dtype=float)
    fovy_deg = 60.0
    fy = (height * 0.5) / np.tan(np.radians(fovy_deg * 0.5))
    fx = fy
    return {
        "cam_pos": cam,
        "R_cam": R_cam,
        "fovy_deg": fovy_deg,
        "fx": fx,
        "fy": fy,
        "cx": width * 0.5,
        "cy": height * 0.5,
        "width": width,
        "height": height,
        "room": "Kitchen",
        "held_objects": [],
        "depth": np.full((height, width), float(depth_val), dtype=np.float32),
    }


def _verify_v51_dynamic_map_and_state(meta: dict) -> None:
    vmap = VisionMap(meta)
    # Seed Kettle at KitchenCounter (pos=[x, y, z]) ~1.0m forward of synthetic cam (0, 0, 1.0)
    kc = meta["receptacles"]["KitchenCounter"]["aabb"]
    kx = 0.5 * (kc[0] + kc[1])
    ky = 0.5 * (kc[2] + kc[3])
    kz = float(kc[5]) + 0.08
    # Position camera 1.0m behind (kx, ky, kz) looking +Y
    cam = [kx, ky - 1.0, kz]
    f_see = _make_synth_frame(depth_val=1.0, cam_pos=cam)
    vmap.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.82, "dist_m": 1.0, "pos_3d": [kx, ky, kz], "est_height_m": 0.19, "est_span_m": 0.16}],
        f_see,
        step=1,
    )
    e0 = vmap.get_entry("Kettle")
    assert e0 is not None and e0["pose_state"] == "upright" and e0["location_status"] == "normal", e0

    # A. Occlusion test: depth at 0.55m (< zc - 0.16 = 0.84m) must NOT mark stale
    f_occ = _make_synth_frame(depth_val=0.55, cam_pos=cam)
    for st in range(2, 6):
        r_occ = vmap.update_from_frame([], f_occ, step=st)
        assert not r_occ["events"], f"Occluded frame falsely triggered event: {r_occ}"
    assert vmap.has_object("Kettle", allow_stale=False)
    print("  [PASS] V5.1 Occlusion guard: near depth (0.55m < 1.0m) keeps object alive")

    # B. Depth Ray Free-space Carving: depth at 1.45m (> zc + 0.16 = 1.16m) must mark stale in 1 frame
    f_empty = _make_synth_frame(depth_val=1.45, cam_pos=cam)
    r_emp = vmap.update_from_frame([], f_empty, step=6)
    assert any(ev["type"] == "MISSING_FROM_PREV_SPOT" and ev.get("reason") == "depth_freed" for ev in r_emp["events"]), r_emp
    assert not vmap.has_object("Kettle", allow_stale=False)
    print("  [PASS] V5.1 Depth Ray Free-space Carving: empty ray marks stale in 1 frame (depth_freed)")

    # C. Jump anti-FP gate & OBJECT_MOVED_VISUAL
    vmap2 = VisionMap(meta)
    vmap2.update_from_frame(
        [{"canon_name": "Juice", "score": 0.85, "dist_m": 0.9, "pos_3d": [kx, ky, kz], "est_height_m": 0.21, "est_span_m": 0.08}],
        f_see,
        step=1,
    )
    dt = meta["receptacles"]["DiningTable"]["aabb"]
    dx, dy, dz = 0.5 * (dt[0] + dt[1]), 0.5 * (dt[2] + dt[3]), float(dt[5]) + 0.10
    # 1st low-conf far jump should be buffered in _pending_moves, NOT committed
    r_j1 = vmap2.update_from_frame(
        [{"canon_name": "Juice", "score": 0.35, "dist_m": 1.8, "pos_3d": [dx, dy, dz], "est_height_m": 0.21, "est_span_m": 0.08}],
        _make_synth_frame(depth_val=1.8, cam_pos=[dx, dy - 1.8, dz]),
        step=2,
    )
    assert "Juice" in vmap2._pending_moves and vmap2.get_entry("Juice")["est_receptacle"] == "KitchenCounter", r_j1
    # 2nd consistent observation commits the move and emits OBJECT_MOVED_VISUAL
    r_j2 = vmap2.update_from_frame(
        [{"canon_name": "Juice", "score": 0.38, "dist_m": 1.75, "pos_3d": [dx + 0.03, dy, dz], "est_height_m": 0.21, "est_span_m": 0.08}],
        _make_synth_frame(depth_val=1.75, cam_pos=[dx, dy - 1.75, dz]),
        step=3,
    )
    assert any(ev["type"] == "OBJECT_MOVED_VISUAL" and ev["new_receptacle"] == "DiningTable" for ev in r_j2["events"]), r_j2
    ej = vmap2.get_entry("Juice")
    assert ej["location_status"] == "misplaced" and ej["expected_home"] == "Fridge", ej
    print("  [PASS] V5.1 Jump anti-FP gate + OBJECT_MOVED_VISUAL + misplaced state (Juice on DiningTable -> Fridge)")

    # D. 4D fallen_on_floor anomaly & priority sorting (P1 before P2)
    f_flr = _make_synth_frame(depth_val=0.9, cam_pos=[0.10, 0.38, 0.90])
    vmap2.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.88, "dist_m": 0.9, "pos_3d": [0.10, 1.28, 0.08], "est_height_m": 0.09, "est_span_m": 0.21}],
        f_flr,
        step=4,
    )
    anoms = vmap2.get_anomalies()
    assert len(anoms) >= 2 and anoms[0]["priority"] == "P1_FLOOR_DROP" and anoms[0]["object"] == "Kettle", anoms
    assert anoms[1]["priority"] == "P2_MISPLACED" and anoms[1]["object"] == "Juice", anoms
    print("  [PASS] V5.1 4D anomaly detection & P1>P2 priority ordering")

    # E. 3D Spatial Mutual-Exclusion (weaker competing label at same 3D spot suppressed)
    vmap2.update_from_frame(
        [{"canon_name": "Pot", "score": 0.44, "dist_m": 0.9, "pos_3d": [0.11, 1.29, 0.08], "est_height_m": 0.09, "est_span_m": 0.21}],
        f_flr,
        step=5,
    )
    assert not vmap2.has_object("Pot"), "Weaker Pot label should be suppressed by Kettle at same 3D volume!"
    print("  [PASS] V5.1 3D spatial mutual-exclusion suppresses weaker competing label")

    # F. Multi-view Object Permanence (established >=2 obs, conf>=0.50 not overwritten by weaker cross-receptacle hit)
    vmap2.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.86, "dist_m": 0.9, "pos_3d": [0.10, 1.28, 0.08], "est_height_m": 0.09, "est_span_m": 0.21}],
        f_flr,
        step=6,
    )
    assert int(vmap2.get_entry("Kettle")["obs_count"]) >= 2
    vmap2.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.48, "dist_m": 0.5, "pos_3d": [dx, dy, dz], "est_height_m": 0.19, "est_span_m": 0.16}],
        _make_synth_frame(depth_val=0.5, cam_pos=[dx, dy - 0.5, dz]),
        step=7,
    )
    ek = vmap2.get_entry("Kettle")
    assert ek["est_receptacle"] == "Floor", f"Kettle should remain at Floor, got {ek}"
    print("  [PASS] V5.1 Multi-view object permanence guards against weaker cross-receptacle overwrite")


def _verify_v52_fast_slow_dual_system(sim: G1HomeSim) -> None:
    """V5.2 快慢双系统离线单测：类别无关防抖聚类、VLM som_id 覆盖清幽灵、冷却/否决抑制与 VideoRecorder 实时回调。"""
    pipe = VisionPipeline(sim, backend="mock", continuous_monitor=True)
    pipe.reset_monitor()
    pipe.vision_map.floor_min_score = 0.22
    pipe.vision_map.reset()
    rgb_dummy = np.full((480, 640, 3), 128, dtype=np.uint8)
    fr_flr = {**_make_synth_frame(depth_val=1.0, cam_pos=[0.10, 0.28, 0.85], width=640, height=480), "rgb": rgb_dummy}

    # G. Class-agnostic geometric floor anomaly temporal debounce (SoapDispenser + Kettle at same spot -> 1 alert)
    d1 = [{"som_id": 1, "canon_name": "SoapDispenser", "score": 0.36, "dist_m": 1.08, "pos_3d": [0.10, 1.28, 0.06], "box_xyxy": [280, 320, 360, 410]}]
    al1 = pipe._process_geometric_anomalies(d1, fr_flr, sim_t=1.0)
    assert not al1 and not pipe.pending_vlm_alerts and d1[0].get("is_anomaly"), f"Hit 1 should debounce, got {al1}"
    d2 = [{"som_id": 1, "canon_name": "Kettle", "score": 0.39, "dist_m": 1.06, "pos_3d": [0.11, 1.29, 0.06], "box_xyxy": [278, 318, 362, 412]}]
    al2 = pipe._process_geometric_anomalies(d2, fr_flr, sim_t=1.4)
    assert len(al2) == 1 and al2[0]["type"] == "FLOOR_ANOMALY_GEO" and al2[0]["priority"] == "P1_FLOOR_DROP", al2
    assert al2[0]["som_image_b64"] and al2[0]["som_id"] == 1 and al2[0]["hits"] == 2
    assert len(pipe.pop_pending_alerts()) == 1 and not pipe.pending_vlm_alerts
    print("  [PASS] V5.2 G: Class-agnostic floor anomaly debounce (SoapDispenser+Kettle -> 1 P1 alert + SoM)")

    # H. VLM bind_som_target semantic rebinding evicts ghost mislabel & locks 3D spot
    pipe.vision_map.update_from_frame(d1, fr_flr, step=1)
    assert pipe.vision_map.has_object("SoapDispenser")
    pipe.vision_map.set_last_som(al2[0]["detections_3d"])
    bound = pipe.vision_map.bind_som_target(1, "Kettle", step=2)
    assert bound is not None and bound["name"] == "Kettle"
    assert not pipe.vision_map.has_object("SoapDispenser"), "Ghost SoapDispenser within 0.18m must be evicted!"
    pipe.vision_map.update_from_frame(
        [{"canon_name": "SoapDispenser", "score": 0.90, "dist_m": 1.0, "pos_3d": [0.11, 1.29, 0.06]}],
        fr_flr,
        step=3,
    )
    assert not pipe.vision_map.has_object("SoapDispenser"), "VLM rebound Kettle must block YOLO SoapDispenser overwrite!"
    # VLM-bound Kettle@Floor must NOT be overwritten by raw YOLO Kettle@KitchenCounter jump
    kc_box = pipe.vision_map.meta["receptacles"]["KitchenCounter"]["aabb"]
    kc_pos = [0.5 * (kc_box[0] + kc_box[1]), 0.5 * (kc_box[2] + kc_box[3]), float(kc_box[5]) + 0.08]
    pipe.vision_map.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.92, "dist_m": 0.8, "pos_3d": kc_pos}],
        fr_flr,
        step=4,
    )
    ek_lock = pipe.vision_map.get_entry("Kettle")
    assert ek_lock is not None and ek_lock["est_receptacle"] == "Floor", f"VLM rebound Kettle should stay locked on Floor, got {ek_lock}"
    # Floating high-z point must infer UnknownSurface (NOT Floor)
    assert pipe.vision_map.infer_receptacle_from_pos(np.array([-1.64, 2.55, 1.64])) == "UnknownSurface"
    print("  [PASS] V5.2 H: VLM som_id rebinding evicts ghost, locks 3D target & rejects high-z Floor")

    # I. Alert cooldown (45s) & VLM veto cooldown (60s)
    al3 = pipe._process_geometric_anomalies(d2, fr_flr, sim_t=10.0)
    assert not al3, f"Alert cooldown should suppress duplicate alert at t=10s, got {al3}"
    veto_pos = [0.80, 1.30, 0.06]
    pipe.add_veto_spot(veto_pos, sim_t=10.0, ttl_s=60.0)
    d_veto = [{"som_id": 2, "canon_name": "Kettle", "score": 0.55, "dist_m": 1.1, "pos_3d": veto_pos, "box_xyxy": [100, 300, 180, 380]}]
    assert not pipe._process_geometric_anomalies(d_veto, fr_flr, sim_t=15.0)
    assert not pipe._process_geometric_anomalies(d_veto, fr_flr, sim_t=15.5)
    print("  [PASS] V5.2 I: Alert cooldown (45s) & VLM veto cooldown (60s) suppress repeats")

    # J. VideoRecorder live vision callback fires BEFORE _compose_pip with zero-lag frame reuse
    rec = VideoRecorder(sim.m, fps=10, width=720, height=540, cam_mode="pip")
    cb_calls = []

    def _cb(rgb_arr, sim_t_val):
        cb_calls.append((rgb_arr.shape, sim_t_val))
        pipe.vision_map._eval_sys1_overlay_frames += 1
        rec.set_vision_overlay(
            [{"canon_name": "Kettle", "box_xyxy": [260, 260, 380, 380], "dist_m": 1.0, "is_anomaly": True}],
            src_size=(rgb_arr.shape[1], rgb_arr.shape[0]),
            vision_badge="YOLOE-LIVE+VLM",
            alert_banner="ALERT->VLM",
        )

    rec.set_live_vision_callback(_cb, render_size=(640, 480))
    try:
        rec.maybe_capture(sim.d, sim_t=0.0, force=True)
        assert len(cb_calls) == 1 and cb_calls[0][0] == (480, 640, 3), cb_calls
        assert pipe.vision_map.eval_metrics()["sys1_overlay_frames"] >= 1
        assert len(rec._frames) == 1 and rec._frames[0].shape == (540, 720, 3)
        print("  [PASS] V5.2 J: VideoRecorder live 640x480 RGB reuse callback + anomaly red overlay")
    finally:
        rec.close()


def _verify_v53_regressions(sim: G1HomeSim) -> None:
    """V5.3 核心回归门禁（Tests K–P）：零 GT Spy / 先渲染再绑回调 / Track 存活与清锁 / 全局单调 som_id / 去重遥测 / Hybrid 融合与对称守卫。"""
    # K. Zero-GT Leakage Spy Test (P0-1, P0-2, P1-1)
    sim.reset(perception_mode="vision")
    sim.set_container_state("Fridge", True)
    sim.set_appliance_state("Faucet", True)
    pipe = VisionPipeline(sim, backend="mock", continuous_monitor=False)
    bb = WorkingBlackboard("zero_gt_spy")
    with (
        patch.object(sim, "object_pos", wraps=sim.object_pos) as sp_pos,
        patch.object(sim, "infer_object_receptacle", wraps=sim.infer_object_receptacle) as sp_rec,
        patch.object(sim, "is_container_open", wraps=sim.is_container_open) as sp_open,
        patch.object(sim, "is_appliance_on", wraps=sim.is_appliance_on) as sp_app,
        patch.object(sim, "objects_on_tray", wraps=sim.objects_on_tray) as sp_tray,
        patch.object(sim, "find_free_slot", wraps=sim.find_free_slot) as sp_slot,
    ):
        bb.init_from_sim(sim, "zero_gt_spy")
        sim._active_blackboard = bb
        try:
            lo = list_objects(sim, blackboard=bb)
            fr_it = next(x for x in lo["items"] if x["name"] == "Fridge")
            fa_it = next(x for x in lo["items"] if x["name"] == "Faucet")
            assert fr_it["is_open"] == "unknown", fr_it
            assert fa_it["is_on"] == "unknown", fa_it
            gi_fr = get_object_info(sim, "Fridge", blackboard=bb)
            gi_mw = get_object_info(sim, "Microwave", blackboard=bb)
            gi_fa = get_object_info(sim, "Faucet", blackboard=bb)
            assert gi_fr["is_open"] == "unknown" and gi_mw["has_free_slot"] is None and gi_fa["is_on"] == "unknown"
            # From spawn (far from Fridge), open_container must return TOO_FAR without leaking revealed_objects
            oc_far = open_container(sim, "Fridge")
            assert (not oc_far["success"]) and oc_far["error"] == "TOO_FAR" and "revealed_objects" not in oc_far, oc_far
            assert sp_pos.call_count == 0, f"object_pos called {sp_pos.call_count} times!"
            assert sp_rec.call_count == 0, f"infer_object_receptacle called {sp_rec.call_count} times!"
            assert sp_open.call_count == 0, f"is_container_open called {sp_open.call_count} times!"
            assert sp_app.call_count == 0, f"is_appliance_on called {sp_app.call_count} times!"
            assert sp_tray.call_count == 0, f"objects_on_tray called {sp_tray.call_count} times!"
            assert sp_slot.call_count == 0, f"find_free_slot called {sp_slot.call_count} times!"
        finally:
            sim._active_blackboard = None
    # put_down("Tray") without observing Tray must return NOT_OBSERVED_YET (0 object_pos calls)
    sim.reset(init_held="GlassCup", perception_mode="vision")
    with (
        patch.object(sim, "object_pos", wraps=sim.object_pos) as sp_pos2,
        patch.object(sim, "is_container_open", wraps=sim.is_container_open) as sp_open2,
        patch.object(sim, "find_free_slot", wraps=sim.find_free_slot) as sp_slot2,
    ):
        pd_tray = put_down(sim, "Tray")
        assert (not pd_tray["success"]) and pd_tray["error"] == "NOT_OBSERVED_YET", pd_tray
        assert sp_pos2.call_count == 0, sp_pos2.call_count
        # put_down("Fridge") from afar must return TOO_FAR without probing is_container_open or find_free_slot
        pd_fr_far = put_down(sim, "Fridge")
        assert (not pd_fr_far["success"]) and pd_fr_far["error"] == "TOO_FAR", pd_fr_far
        assert sp_open2.call_count == 0, f"put_down(Fridge) leaked is_container_open {sp_open2.call_count} times!"
        assert sp_slot2.call_count == 0, f"put_down(Fridge) leaked find_free_slot {sp_slot2.call_count} times!"
    # pickup(obj_in_closed_container) from afar must return TOO_FAR without probing is_container_open
    sim.reset(perception_mode="vision")
    sim.set_container_state("Fridge", False)
    fr_aabb = sim.meta["receptacles"]["Fridge"]["aabb"]
    fr_pos_spy = np.array([0.5 * (fr_aabb[0] + fr_aabb[1]), 0.5 * (fr_aabb[2] + fr_aabb[3]), float(fr_aabb[4]) + 0.5], dtype=float)
    sim.vision_map.mark_placed("Juice", "Fridge", fr_pos_spy, "Kitchen")
    with patch.object(sim, "is_container_open", wraps=sim.is_container_open) as sp_open3:
        pk_fr_far = pickup(sim, "Juice")
        assert (not pk_fr_far["success"]) and pk_fr_far["error"] == "TOO_FAR", pk_fr_far
        assert sp_open3.call_count == 0, f"pickup(Juice@Fridge) leaked is_container_open {sp_open3.call_count} times!"
    # drop() in vision mode must NOT call infer_object_receptacle and must clear HeldByRobot
    sim.reset(init_held="GlassCup", perception_mode="vision")
    sim.vision_map.mark_placed("GlassCup", "KitchenCounter", np.array([0.0, 2.0, 0.9]), "Kitchen")
    sim.vision_map.mark_held("GlassCup", "Kitchen")
    with patch.object(sim, "infer_object_receptacle", wraps=sim.infer_object_receptacle) as sp_rec2:
        dr_res = skill_drop(sim)
        assert dr_res["success"] and dr_res["location"] == "Floor", dr_res
        assert sp_rec2.call_count == 0, sp_rec2.call_count
        ent_dr = sim.vision_map.get_entry("GlassCup", allow_stale=True)
        assert ent_dr is not None and ent_dr["est_receptacle"] == "Floor" and ent_dr["stale"] is True, ent_dr
    print("  [PASS] V5.3 K: Zero-GT Leakage Spy Gate (0 unauthorized GT calls + Tray/drop isolation)")

    # L. VideoRecorder Capture-Before-Attach Regression (P0-3)
    rec = VideoRecorder(sim.m, fps=10, width=720, height=540, cam_mode="pip")
    cb_shapes = []
    try:
        rec.maybe_capture(sim.d, sim_t=0.0, force=True)
        assert rec._head_renderer is not None and rec._head_renderer.width < 640
        rec.set_live_vision_callback(lambda rgb, t: cb_shapes.append(rgb.shape), render_size=(640, 480))
        rec.maybe_capture(sim.d, sim_t=0.2, force=True)
        assert cb_shapes == [(480, 640, 3)], cb_shapes
        assert rec._head_renderer.width == 640 and rec._head_renderer.height == 480
        rec.set_live_vision_callback(None)
        rec.maybe_capture(sim.d, sim_t=0.4, force=True)
        assert rec._head_renderer.width < 640 and rec._head_renderer.height < 480
        print("  [PASS] V5.3 L: VideoRecorder capture-before-attach rebuilds 640x480 & restores PiP")
    finally:
        rec.close()

    # M. Spatial Track Persistence & Atomic VLM Lock Eviction (P0-4)
    vmap = VisionMap(sim.meta, floor_min_score=0.22)
    fr_flr = _make_synth_frame(depth_val=1.0, cam_pos=[0.10, 0.28, 0.12], width=640, height=480)
    d_bind = [{"canon_name": "SoapDispenser", "score": 0.40, "dist_m": 1.0, "pos_3d": [0.10, 1.28, 0.08], "box_xyxy": [280, 320, 360, 410]}]
    vmap.register_som_frame(d_bind, assign_new_ids=True, step=1)
    sid_bound = d_bind[0]["som_id"]
    bound_e = vmap.bind_som_target(sid_bound, "Kettle", step=1)
    assert bound_e is not None and bound_e.get("vlm_rebound_from") == "SoapDispenser"
    # 5 consecutive frames with YOLO mislabeling as SoapDispenser + depth still hitting object -> Kettle MUST stay alive
    for st in range(2, 7):
        vmap.update_from_frame(
            [{"canon_name": "SoapDispenser", "score": 0.85, "dist_m": 1.0, "pos_3d": [0.10, 1.28, 0.08]}],
            fr_flr, step=st,
        )
    assert vmap.has_object("Kettle", allow_stale=False), "VLM-bound Kettle must survive YOLO mislabel frames!"
    # 1 depth_freed frame MUST invalidate Kettle AND clear vlm_rebound_from
    fr_empty = _make_synth_frame(depth_val=1.50, cam_pos=[0.10, 0.28, 0.12], width=640, height=480)
    r_emp = vmap.update_from_frame([], fr_empty, step=7)
    assert any(ev["type"] == "MISSING_FROM_PREV_SPOT" for ev in r_emp["events"]), r_emp
    e_stale = vmap.get_entry("Kettle", allow_stale=True)
    assert e_stale is not None and e_stale["stale"] is True and "vlm_rebound_from" not in e_stale, e_stale
    # Reviving Kettle at a new spot must NOT inherit old vlm_rebound_from lock
    vmap.update_from_frame(
        [{"canon_name": "Kettle", "score": 0.80, "dist_m": 0.9, "pos_3d": [-0.5, 2.0, 0.95]}],
        _make_synth_frame(depth_val=0.9, cam_pos=[-0.5, 1.1, 0.95]), step=8,
    )
    assert "vlm_rebound_from" not in vmap.get_entry("Kettle", allow_stale=False)
    print("  [PASS] V5.3 M: Spatial Track keeps VLM Kettle alive in transit & atomically clears stale lock")

    # N. Monotonic Global som_id + [System1] Alert Auto-Clear + Compactor [WORKING MEMORY] Split (P0-5, P1-8, P2-1)
    f1_d = [{"canon_name": "Kettle", "score": 0.6, "dist_m": 1.0, "pos_3d": [0.1, 1.3, 0.08]}]
    f2_d = [{"canon_name": "Juice", "score": 0.7, "dist_m": 1.1, "pos_3d": [0.2, -1.0, 0.9]}]
    vmap.register_som_frame(f1_d, assign_new_ids=True)
    vmap.register_som_frame(f2_d, assign_new_ids=True)
    assert f2_d[0]["som_id"] > f1_d[0]["som_id"]
    assert f1_d[0]["som_id"] in vmap.som_registry and f2_d[0]["som_id"] in vmap.som_registry
    bb2 = WorkingBlackboard("alert_clear")
    bb2.add_system1_alert({"alert_id": "a1", "priority": "P1_FLOOR_DROP", "yolo_label": "SoapDispenser", "som_id": 7, "track_id": "trk_9", "est_pos": [0.1, 1.28, 0.08], "est_receptacle": "Floor", "room": "Kitchen"})
    assert len(bb2.world_change_alerts) == 1
    assert bb2.clear_alerts_for(som_id=7) == 1 and not bb2.world_change_alerts
    # Trim >8 alerts must not leak _seen_alerts
    for k in range(10):
        bb2._add_alert(f"alert_{k}", key=f"k_{k}")
    assert len(bb2.world_change_alerts) == 8 and "k_0" not in bb2._seen_alerts and "k_1" not in bb2._seen_alerts
    # Compactor _summarize_pairs handles trailing [WORKING MEMORY] suffix cleanly
    digest = RollingContextCompactor._summarize_pairs([(
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "put_down", "input": {"receptacle_name": "DiningTable"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "{\"success\": true, \"location\": \"DiningTable\"}\n\n[WORKING MEMORY]\n状态: room=DiningRoom"}]},
    )])
    assert "OK(@DiningTable)" in digest, digest
    print("  [PASS] V5.3 N: Monotonic som_id, [System1] auto-clear, trim hygiene & Compactor JSON split")

    # O. Deduplicated vlm_call_ratio & Split 3D/Semantic Error Metrics (P0-6)
    vm_eval = VisionMap(sim.meta)
    vm_eval._eval_tool_frames = 18
    vm_eval._eval_sys1_overlay_frames = 456
    vm_eval._eval_sys1_3d_frames = 111
    vm_eval._eval_total_frames = 18 + 111
    vm_eval._eval_vlm_images_sent = 8
    vm_eval._eval_err_samples = [
        {"object": "GlassCup", "dist_m": 0.8, "err_cm": 3.0, "geo_err_cm": 3.0, "is_tp_3d": True, "is_semantic_mislabel": False, "is_bg_fp": False, "score": 0.8, "step": 1},
        {"object": "Kettle", "dist_m": 0.9, "err_cm": 5.0, "geo_err_cm": 5.0, "is_tp_3d": True, "is_semantic_mislabel": False, "is_bg_fp": False, "score": 0.7, "step": 2},
        {"object": "SoapDispenser", "dist_m": 0.9, "err_cm": 330.0, "geo_err_cm": 4.0, "is_tp_3d": False, "is_semantic_mislabel": True, "is_bg_fp": False, "score": 0.5, "step": 3},
        {"object": "Tray", "dist_m": 1.2, "err_cm": 200.0, "geo_err_cm": 200.0, "is_tp_3d": False, "is_semantic_mislabel": False, "is_bg_fp": True, "score": 0.4, "step": 4},
    ]
    em = vm_eval.eval_metrics()
    assert em["total_obs_frames"] == 474, em
    assert abs(em["vlm_call_ratio"] - round(8 / 474.0, 4)) < 1e-6, em
    assert em["tp_near_1m_median_3d_err_cm"] == 4.0, em
    assert em["geo_median_3d_err_cm"] == 4.5, em
    assert em["semantic_mislabel_rate"] == 0.25 and em["background_fp_rate"] == 0.25, em
    print("  [PASS] V5.3 O: Deduplicated vlm_call_ratio (1.69%) & split TP/Geo/Mislabel/FP metrics")

    # P. Scheme 4 Hybrid Fusion + OpenAILLMClient Transient-400 Resilience + Symmetric Fridge Guard (P1-3, P1-7)
    ye_dets = [
        {"canon_name": "GlassCup", "label": "white fluted cup", "score": 0.50, "box_xyxy": [10, 10, 50, 60], "mask_crop": np.ones((50, 40), dtype=bool), "mask_crop_origin": [10, 10]},
        {"canon_name": "HoneyBottle", "label": "honey bottle", "score": 0.40, "box_xyxy": [100, 10, 140, 80], "mask_crop": np.ones((70, 40), dtype=bool), "mask_crop_origin": [100, 10]},
    ]
    gd_dets = [
        {"canon_name": "GlassCup", "label": "white cup", "score": 0.72, "box_xyxy": [12, 12, 52, 62]},
        {"canon_name": "Juice", "label": "yellow juice bottle", "score": 0.65, "box_xyxy": [101, 11, 141, 81]},
        {"canon_name": "Kettle", "label": "red kettle", "score": 0.55, "box_xyxy": [250, 100, 320, 180]},
    ]
    fused = OpenVocabDetectorClient.fuse_hybrid_detections(ye_dets, gd_dets, iou_thr=0.50)
    f_map = {d["canon_name"]: d for d in fused}
    assert set(f_map.keys()) == {"GlassCup", "Juice", "Kettle"}, f_map
    assert f_map["GlassCup"]["score"] == 0.72 and "mask_crop" in f_map["GlassCup"]
    assert "mask_crop" in f_map["Juice"] and f_map["Juice"]["detector_src"] == "gdino_override_with_mask"
    # Transient HTTP 400 (non-vision body) must NOT permanently disable supports_vision
    oai_c = OpenAILLMClient(model="agnes-2.5-flash", supports_vision=True, retries=2)
    import io as _io
    calls_n = {"n": 0}
    def _fake_open(req, timeout_s):
        calls_n["n"] += 1
        if calls_n["n"] == 1:
            raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, _io.BytesIO(b'{"error":"temporary bad payload"}'))
        class _R:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b'{"choices":[{"message":{"content":"ok","tool_calls":[]},"finish_reason":"stop"}],"usage":{}}'
        return _R()
    with patch("agent.llm_client._llm_open", side_effect=_fake_open):
        r_t = oai_c.call("sys", [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}]}])
    assert r_t["text"] == "ok" and oai_c.supports_vision is True, oai_c.supports_vision
    # Symmetric Fridge holding guard blocks BOTH held["right"] and held["left"]
    sim.reset(init_held_left="GlassCup", perception_mode="oracle")
    sim.set_container_state("Fridge", False)
    r_fr_l = open_container(sim, "Fridge")
    assert (not r_fr_l["success"]) and r_fr_l["error"] == "HANDS_BUSY", r_fr_l
    print("  [PASS] V5.3 P: Hybrid fusion + transient-400 resilience + symmetric Fridge holding guard")

    # Q. Step 13 Regression: MISPLACED_ANOMALY_GEO must not fire when SoapDispenser is seen on SinkCounter
    pipe_q = VisionPipeline(sim, backend="mock", continuous_monitor=False)
    dw_aabb = sim.meta["receptacles"]["Dishwasher"]["aabb"]
    sc_aabb = sim.meta["receptacles"]["SinkCounter"]["aabb"]
    dw_pos = np.array([0.5 * (dw_aabb[0] + dw_aabb[1]), 0.5 * (dw_aabb[2] + dw_aabb[3]), float(dw_aabb[5]) + 0.08], dtype=float)
    sc_pos = np.array([0.5 * (sc_aabb[0] + sc_aabb[1]), 0.5 * (sc_aabb[2] + sc_aabb[3]), float(sc_aabb[5]) + 0.08], dtype=float)
    assert pipe_q.vision_map.infer_receptacle_from_pos(dw_pos) == "Dishwasher"
    assert pipe_q.vision_map.infer_receptacle_from_pos(sc_pos) == "SinkCounter"
    pipe_q.vision_map.mark_placed("SoapDispenser", "Dishwasher", dw_pos, "Kitchen")
    ent_soap = pipe_q.vision_map.get_entry("SoapDispenser", allow_stale=False)
    assert ent_soap is not None and ent_soap.get("location_status") == "misplaced", ent_soap
    fr_sc = _make_synth_frame(depth_val=1.2, cam_pos=[sc_pos[0], sc_pos[1] - 1.2, sc_pos[2]])
    fr_sc["rgb"] = np.zeros((fr_sc["height"], fr_sc["width"], 3), dtype=np.uint8)
    det_sc = {"canon_name": "SoapDispenser", "score": 0.78, "dist_m": 1.2, "pos_3d": sc_pos.tolist(), "box_xyxy": [120, 80, 200, 160]}
    for idx in range(2):
        promoted_q = pipe_q._process_geometric_anomalies([dict(det_sc)], fr_sc, sim_t=10.0 + idx * 0.4)
        assert not promoted_q, f"Step 13 false positive promoted on SinkCounter: {promoted_q}"
    # Also exercise promote-time guard directly when a stale track has best_rec in expected homes
    det_dw = {"canon_name": "SoapDispenser", "score": 0.60, "dist_m": 1.2, "pos_3d": dw_pos.tolist(), "box_xyxy": [120, 80, 200, 160]}
    pipe_q._anomaly_tracks.append({
        "type": "MISPLACED_ANOMALY_GEO",
        "priority": "P2_MISPLACED",
        "yolo_label": "SoapDispenser",
        "pos": dw_pos.copy(),
        "hits": 1,
        "last_t": 11.0,
        "best_score": 0.85,
        "best_dist": 1.1,
        "best_det": dict(det_sc),
        "best_rec": "SinkCounter",
        "best_frame": fr_sc,
        "best_dets_3d": [dict(det_sc)],
        "promoted": False,
    })
    promoted_q2 = pipe_q._process_geometric_anomalies([dict(det_dw)], fr_sc, sim_t=11.4)
    assert not promoted_q2, f"Promote-time guard failed for expected home best_rec: {promoted_q2}"
    assert not pipe_q.pending_vlm_alerts, pipe_q.pending_vlm_alerts
    assert pipe_q.vision_map._eval_sys1_alerts_triggered == 0, pipe_q.vision_map._eval_sys1_alerts_triggered
    print("  [PASS] V5.3 Q: Step 13 MISPLACED_ANOMALY_GEO guard blocks expected-home & promote-time false positives")

    # R. Review Triage Regressions: border tie-break, hits>=2 + no last_som clobber, PiP empty carving, vision_events & misplaced clear
    # 1) SinkCounter / Dishwasher shared-border tie-break (exact footprint beats tol_xy-expanded neighbor)
    border_pos = np.array([-2.819, 2.122, 0.833], dtype=float)
    assert pipe_q.vision_map.infer_receptacle_from_pos(border_pos) == "SinkCounter", pipe_q.vision_map.infer_receptacle_from_pos(border_pos)
    # 2) MISPLACED_ANOMALY_GEO requires hits >= 2 AND must NOT clobber last_som_detections
    pipe_r = VisionPipeline(sim, backend="mock", continuous_monitor=False)
    pipe_r.vision_map.mark_placed("SoapDispenser", "Dishwasher", dw_pos, "Kitchen")
    prev_som_det = [{"canon_name": "GlassCup", "score": 0.9, "dist_m": 0.8, "pos_3d": [0.0, 2.0, 0.9]}]
    pipe_r.vision_map.register_som_frame(prev_som_det, assign_new_ids=True, update_last_som=True)
    prev_sid = int(prev_som_det[0]["som_id"])
    det_dw_hi = {"canon_name": "SoapDispenser", "score": 0.80, "dist_m": 1.2, "pos_3d": dw_pos.tolist(), "box_xyxy": [120, 80, 200, 160]}
    p1 = pipe_r._process_geometric_anomalies([dict(det_dw_hi)], fr_sc, sim_t=20.0)
    assert not p1, f"MISPLACED_ANOMALY_GEO promoted in 1 frame: {p1}"
    p2 = pipe_r._process_geometric_anomalies([dict(det_dw_hi)], fr_sc, sim_t=20.4)
    assert len(p2) == 1 and p2[0]["type"] == "MISPLACED_ANOMALY_GEO", p2
    assert list(pipe_r.vision_map.last_som_detections.keys()) == [prev_sid], pipe_r.vision_map.last_som_detections
    # 3) on_live_head_rgb empty-surface Free-space Carving in PiP mode
    pipe_c = VisionPipeline(sim, backend="mock", continuous_monitor=True)
    fr_c_see = _make_synth_frame(depth_val=1.0, cam_pos=[0.0, 1.0, 0.9], width=640, height=480)
    pipe_c.vision_map.update_from_frame(
        [{"canon_name": "GlassCup", "score": 0.85, "dist_m": 1.0, "pos_3d": [0.0, 2.0, 0.9]}],
        fr_c_see,
        step=1,
    )
    assert pipe_c.vision_map.has_object("GlassCup", allow_stale=False)
    fr_c_emp = _make_synth_frame(depth_val=1.50, cam_pos=[0.0, 1.0, 0.9], width=640, height=480)
    pipe_c.detector.backend = "yoloe_seg"
    try:
        with (
            patch.object(pipe_c.detector, "detect_rgb", return_value=([], 5.0)),
            patch.object(sim, "render_head_cam_depth_only", return_value=fr_c_emp),
            patch.object(sim, "set_vision_overlay"),
        ):
            pipe_c.on_live_head_rgb(np.zeros((480, 640, 3), dtype=np.uint8), sim_t=2.0)
    finally:
        pipe_c.detector.backend = "mock"
    assert not pipe_c.vision_map.has_object("GlassCup", allow_stale=False), "on_live_head_rgb failed to carve emptied surface!"
    # 4) inspect_view vision_events & clear_alerts_for('misplaced')
    bb_r = WorkingBlackboard("triage_r")
    old_pm = sim.perception_mode
    sim.perception_mode = "vision"
    try:
        bb_r.update_from_tool_step(
            1, "inspect_view", {},
            {"success": True, "detections": [], "vision_events": [{"type": "FLOOR_ANOMALY_VISUAL", "object": "Kettle", "est_pos": [0.1, 1.2, 0.08]}]},
            sim,
        )
        assert any("Kettle" in s for s in bb_r.world_change_alerts), bb_r.world_change_alerts
        bb_r.update_from_tool_step(
            2, "scan_view", {"mode": "pan"},
            {"success": True, "views": [], "detected_anomalies": [{"priority": "P2_MISPLACED", "object": "Juice", "reason": "Juice misplaced on DiningTable"}]},
            sim,
        )
        assert any("Juice" in s for s in bb_r.world_change_alerts), bb_r.world_change_alerts
        assert bb_r.clear_alerts_for(obj_name="Juice") == 1
        assert not any("Juice" in s for s in bb_r.world_change_alerts), bb_r.world_change_alerts
    finally:
        sim.perception_mode = old_pm
    print("  [PASS] V5.3 R: Border tie-break, hits>=2 + last_som intact, PiP carving, vision_events & misplaced clear")

    # S. Remaining Physics & Navigation Fixes: Fridge left/right carry + deep placement, C2 KitchenCounter, PLACE_FAILED honesty
    # S1: V0 C12 left-hand Juice -> open Fridge + put_down + close_container
    sim.reset(perception_mode="oracle")
    sim.set_container_state("Fridge", True)
    sim.relocate_object("Juice", "DiningTable", slot_idx=0)
    assert navigate_to(sim, "Juice", hand="left")["success"], "S1 nav Juice failed"
    assert pickup(sim, "Juice", hand="left")["success"], "S1 pickup left Juice failed"
    r_s1_nav = navigate_to(sim, "Fridge")
    assert r_s1_nav["success"], f"S1 left-hand nav open Fridge failed: {r_s1_nav}"
    r_s1_put = put_down(sim, "Fridge")
    assert r_s1_put["success"], f"S1 left-hand put_down Fridge failed: {r_s1_put}"
    jp_s1 = sim.object_pos("Juice")
    assert float(jp_s1[1]) >= 2.05 and sim.infer_object_receptacle("Juice") == "Fridge", (jp_s1, sim.infer_object_receptacle("Juice"))
    r_s1_cls = close_container(sim, "Fridge")
    assert r_s1_cls["success"] and sim.infer_object_receptacle("Juice") == "Fridge", (r_s1_cls, sim.infer_object_receptacle("Juice"))

    # S2: V2 C12 right-hand Juice -> open Fridge + put_down + close_container
    sim.reset(perception_mode="oracle")
    sim.set_container_state("Fridge", True)
    sim.relocate_object("Juice", "DiningTable", slot_idx=0)
    assert navigate_to(sim, "Juice", hand="right")["success"], "S2 nav Juice failed"
    assert pickup(sim, "Juice", hand="right")["success"], "S2 pickup right Juice failed"
    r_s2_nav = navigate_to(sim, "Fridge")
    assert r_s2_nav["success"], f"S2 right-hand nav open Fridge failed: {r_s2_nav}"
    r_s2_put = put_down(sim, "Fridge")
    assert r_s2_put["success"], f"S2 right-hand put_down Fridge failed: {r_s2_put}"
    jp_s2 = sim.object_pos("Juice")
    assert float(jp_s2[1]) >= 2.05 and sim.infer_object_receptacle("Juice") == "Fridge", (jp_s2, sim.infer_object_receptacle("Juice"))
    r_s2_cls = close_container(sim, "Fridge")
    assert r_s2_cls["success"] and sim.infer_object_receptacle("Juice") == "Fridge", (r_s2_cls, sim.infer_object_receptacle("Juice"))

    # S3: C2 right-hand Juice from Fridge -> KitchenCounter + put_down (no NAV_STUCK_HOLDING / ROBOT_FALLEN)
    sim.reset(perception_mode="oracle")
    assert navigate_to(sim, "Fridge")["success"], "S3 nav Fridge failed"
    assert open_container(sim, "Fridge")["success"], "S3 open Fridge failed"
    assert pickup(sim, "Juice")["success"], "S3 pickup Juice failed"
    r_s3_nav = navigate_to(sim, "KitchenCounter")
    assert r_s3_nav["success"], f"S3 nav KitchenCounter failed: {r_s3_nav}"
    r_s3_put = put_down(sim, "KitchenCounter")
    assert r_s3_put["success"], f"S3 put_down KitchenCounter failed: {r_s3_put}"
    assert sim.infer_object_receptacle("Juice") == "KitchenCounter" and sim.is_stable(), (sim.infer_object_receptacle("Juice"), sim.is_stable())

    # S4: PLACE_FAILED honesty check (vision mode must NOT mark_placed and must mark_dropped/stale)
    sim.reset(init_held="Juice", perception_mode="vision")
    sim.set_container_state("Fridge", True)
    sim.vision_map.mark_held("Juice", "Kitchen")
    sim.d.qpos[0], sim.d.qpos[1], sim.d.qpos[2] = 2.43, 1.58, 0.785
    sim.d.qpos[3:7] = [np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)]
    import mujoco as _mj_s
    _mj_s.mj_forward(sim.m, sim.d)
    with patch.object(sim, "execute_put_down", return_value=(False, "PLACE_FAILED", "dropped")):
        r_s4 = put_down(sim, "Fridge")
    assert (not r_s4["success"]) and r_s4["error"] == "PLACE_FAILED", r_s4
    ent_s4 = sim.vision_map.get_entry("Juice", allow_stale=True)
    assert ent_s4 is not None and ent_s4.get("stale") is True and ent_s4.get("est_receptacle") == "Floor", ent_s4
    print("  [PASS] V5.3 S: Fridge left/right deep placement, C2 KitchenCounter nav+put, PLACE_FAILED honesty")


def main() -> None:
    print("=== V5 Vision Agent Offline Verification ===")
    # 1. Test OpenAILLMClient tool_result image extraction format
    sample_msgs = [
        {"role": "user", "content": "找出红水壶"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tc1", "name": "scan_view", "input": {"mode": "pan"}}]},
        {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "tc1",
                "content": [
                    {"type": "text", "text": "{\"success\": true}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}},
                ],
            }],
        },
    ]
    oai_msgs = OpenAILLMClient._to_openai_messages("sys", sample_msgs)
    assert oai_msgs[3]["role"] == "tool" and isinstance(oai_msgs[3]["content"], str), oai_msgs[3]
    assert oai_msgs[4]["role"] == "user" and any(p.get("type") == "image_url" for p in oai_msgs[4]["content"]), oai_msgs[4]
    print("  [PASS] OpenAILLMClient splits tool_result image -> follow-up user(image_url)")

    # 2. Test RollingContextCompactor sliding image window pruning (max_recent_images=2)
    comp = RollingContextCompactor(mode="layered", trigger_turns=20, keep_recent=4, max_recent_images=2)
    msgs_img = [{"role": "user", "content": "init"}]
    for k in range(4):
        msgs_img.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{k}", "name": "inspect_view", "input": {}}]})
        msgs_img.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": f"t{k}",
                "content": [
                    {"type": "text", "text": "{\"ok\": true}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f"IMG{k}"}},
                ],
            }],
        })
    pruned = comp.maybe_compact(msgs_img)
    kept_imgs = sum(1 for m in pruned if RollingContextCompactor._msg_has_image(m))
    assert kept_imgs == 2 and comp.images_pruned_count == 2, (kept_imgs, comp.images_pruned_count)
    print("  [PASS] RollingContextCompactor keeps only 2 recent images and folds older ones")

    # 3. End-to-end vision mode agent run with mock detector & mock VLM
    sim = G1HomeSim(perception_mode="vision")
    try:
        # Ensure zero GT object leakage in initial prompt & NOT_OBSERVED_YET before scanning Fridge Juice
        client = MockLLMClient([
            {"tool_calls": [{"name": "get_object_info", "input": {"object_name": "Juice"}}]},
            {"tool_calls": [{"name": "scan_view", "input": {"mode": "pan"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "GlassCup"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "DiningTable"}}]},
            {"text": "已通过视觉扫视定位 GlassCup 并放到餐桌。"},
        ], supports_vision=True)

        run_log = run_agent(
            sim,
            "帮我把玻璃杯放到餐桌上",
            max_steps=10,
            llm_client=client,
            perception_mode="vision",
            vision_backend="mock",
            predicates=[{"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"}, {"type": "not_holding"}],
            verbose=True,
        )
        # Check no Juice GT leaked in first prompt
        first_txt = client.call_history[0]["first_user_text"]
        assert "Juice" not in first_txt and "HoneyBottle" not in first_txt, f"GT leaked: {first_txt}"
        # Check step 1 returned NOT_OBSERVED_YET for hidden Juice
        assert run_log["log"][0]["tool_result"]["error"] == "NOT_OBSERVED_YET", run_log["log"][0]
        # Check images reached the VLM
        assert any(h["has_images"] for h in client.call_history), "No SoM image delivered to VLM!"
        # Check physical ground truth passed using vision-estimated 3D coords!
        assert run_log["ground_truth"]["all_passed"], run_log["ground_truth"]
        print("  [PASS] End-to-end vision loop (no GT leak + NOT_OBSERVED_YET + SoM VLM + physical pick/place)")
        print("  Vision metrics:", json.dumps(run_log["vision_metrics"], ensure_ascii=False))

        # 4. V5.1 dynamic VisionMap + 4D state unit assertions
        _verify_v51_dynamic_map_and_state(sim.meta)

        # 5. V5.1 HomeScheduler autonomous_tidy_patrol offline mock verification
        # Verify open Fridge + fallen Kettle + misplaced Juice setup & full autonomous vision routine
        sched = HomeScheduler(sim)
        mock_patrol = MockLLMClient([
            {"tool_calls": [{"name": "scan_view", "input": {"mode": "full"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "Kettle"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "Kettle"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "KitchenCounter"}}]},
            {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "KitchenCounter"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "DiningTable"}}]},
            {"tool_calls": [{"name": "scan_view", "input": {"mode": "pan"}}]},
            {"tool_calls": [{"name": "pickup", "input": {"object_name": "Juice"}}]},
            {"tool_calls": [{"name": "navigate_to", "input": {"target_name": "Fridge"}}]},
            {"tool_calls": [{"name": "put_down", "input": {"receptacle_name": "Fridge"}}]},
            {"tool_calls": [{"name": "close_container", "input": {"container_name": "Fridge"}}]},
            {"text": "已完成自主巡检整理：捡回水壶、归位果汁并关闭冰箱门。"},
        ], supports_vision=True)
        sched_res = sched.run_routine(
            "autonomous_tidy_patrol",
            llm_client=mock_patrol,
            perception_mode="vision",
            vision_backend="mock",
            verbose=False,
        )
        assert sched_res["passed"], f"autonomous_tidy_patrol failed: {sched_res['run_log']['ground_truth']}"
        step0_anoms = sched_res["run_log"]["log"][0]["tool_result"].get("detected_anomalies") or []
        assert any(a["object"] == "Kettle" and a["priority"] == "P1_FLOOR_DROP" for a in step0_anoms), step0_anoms
        print("  [PASS] V5.1 HomeScheduler autonomous_tidy_patrol (vision+mock, P1/P2 anomalies, Kettle+Juice+Fridge)")

        # 6. V5.2 Fast-Slow Dual-System unit & VideoRecorder live callback checks
        _verify_v52_fast_slow_dual_system(sim)

        # 7. V5.3 Regression Gate (Tests K–P)
        _verify_v53_regressions(sim)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
