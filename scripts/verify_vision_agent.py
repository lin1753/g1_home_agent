#!/usr/bin/env python
"""scripts/verify_vision_agent.py — V5 视觉闭环端到端离线 Mock 验证（含无 GT 泄露 & 图像窗口裁剪断言）。"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import MockLLMClient, OpenAILLMClient  # noqa: E402
from agent.memory import RollingContextCompactor  # noqa: E402
from agent.scheduler import HomeScheduler  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from vision.vision_map import VisionMap  # noqa: E402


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
    finally:
        sim.close()


if __name__ == "__main__":
    main()
