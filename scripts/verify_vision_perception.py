#!/usr/bin/env python
"""scripts/verify_vision_perception.py — V5 离线 RGB-D + GroundingDINO-Tiny 3D 感知精度与召回审计脚本。

在全屋 6 个区 12+ 典型机位（含打开容器与地面掉落水壶 look_down）运行真实 RTX 4060 检测与 3D 反投影，
输出 2D Recall/Precision、全局及近距 (<1.0m) 3D 质心误差 (cm) 和单帧推理时延 (ms)，
并保存 SoM 标注图至 outputs/v5_vision_audit/ 供目视复核。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from sim.common import OUT  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.nav_planner import get_room_name  # noqa: E402
from vision.detector_client import OpenVocabDetectorClient  # noqa: E402
from vision.grounding_3d import backproject_frame_detections  # noqa: E402
from vision.som_annotator import annotate_som_image  # noqa: E402


def _teleport_robot(sim: G1HomeSim, x: float, y: float, yaw: float, waist_yaw: float = 0.0, waist_pitch: float = 0.0) -> None:
    sim.d.qpos[0] = float(x)
    sim.d.qpos[1] = float(y)
    sim.d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    for jn, val in (("waist_yaw_joint", waist_yaw), ("waist_pitch_joint", waist_pitch), ("waist_roll_joint", 0.0)):
        jid = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            sim.d.qpos[int(sim.m.jnt_qposadr[jid])] = float(val)
    mujoco.mj_forward(sim.m, sim.d)


def _gt_in_fov_objects(sim: G1HomeSim, frame: Dict[str, Any], max_dist_m: float = 3.8) -> Dict[str, np.ndarray]:
    cam_pos = np.asarray(frame["cam_pos"], dtype=float)
    R_cam = np.asarray(frame["R_cam"], dtype=float)
    fx, fy = float(frame["fx"]), float(frame["fy"])
    cx, cy = float(frame["cx"]), float(frame["cy"])
    w, h = int(frame["width"]), int(frame["height"])
    cur_room = get_room_name(sim.meta, float(sim.d.qpos[0]), float(sim.d.qpos[1]))
    bd_open = sim.is_container_open("BedroomDoor")
    occluded = (
        (["Bedroom"] if cur_room != "Bedroom" else [r for r in sim.meta.get("rooms", {}) if r != "Bedroom"])
        if not bd_open
        else []
    )
    out: Dict[str, np.ndarray] = {}
    for oname in sim.meta["objects"]:
        rec = sim.infer_object_receptacle(oname)
        if rec in sim.meta["receptacles"] and sim.meta["receptacles"][rec].get("openable"):
            if not sim.is_container_open(rec):
                continue
        pos = sim.object_pos(oname)
        rm = get_room_name(sim.meta, float(pos[0]), float(pos[1]))
        if rm in occluded:
            continue
        rel = pos - cam_pos
        xc = float(np.dot(rel, R_cam[:, 0]))
        yc = float(np.dot(rel, R_cam[:, 1]))
        zc = float(-np.dot(rel, R_cam[:, 2]))
        if zc < 0.25 or zc > max_dist_m:
            continue
        u = cx + fx * (xc / zc)
        v = cy - fy * (yc / zc)
        if 20 <= u <= w - 20 and 20 <= v <= h - 20:
            out[oname] = pos.copy()
    return out


def _build_viewpoints(sim: G1HomeSim) -> List[Dict[str, Any]]:
    r = sim.meta["receptacles"]
    return [
        {"name": "01_spawn_kitchen", "pose": [0.0, 0.50, math.pi * 0.5], "wy": 0.0, "wp": 0.0},
        {"name": "02_kitchen_counter_center", "pose": list(r["KitchenCounter"]["dock_pose"]), "wy": 0.0, "wp": 0.0},
        {"name": "03_kitchen_counter_left", "pose": list(r["KitchenCounter"]["dock_pose"]), "wy": 0.56, "wp": 0.0},
        {"name": "04_kitchen_counter_right", "pose": list(r["KitchenCounter"]["dock_pose"]), "wy": -0.56, "wp": 0.0},
        {"name": "05_stove_sink_mid", "pose": [-2.35, 1.32, math.pi * 0.5], "wy": 0.0, "wp": 0.0},
        {"name": "06_sink_counter", "pose": list(r["SinkCounter"]["dock_pose"]), "wy": 0.0, "wp": 0.0},
        {"name": "07_fridge_open", "pose": [2.25, 1.15, math.pi * 0.5], "open": ["Fridge"], "wy": 0.0, "wp": 0.0},
        {"name": "08_microwave_open", "pose": [1.05, 1.25, math.pi * 0.5], "open": ["Microwave"], "wy": 0.0, "wp": 0.0},
        {"name": "09_dining_table_mid", "pose": [0.10, -1.45, math.pi * 0.5], "wy": 0.0, "wp": 0.0},
        {"name": "10_coffee_table_living", "pose": [2.35, -3.55, math.pi * 0.5], "wy": 0.0, "wp": 0.0},
        {"name": "11_tv_stand_living", "pose": [0.10, -3.80, -math.pi * 0.5], "wy": 0.0, "wp": 0.0},
        {"name": "12_floor_kettle_lookdown", "pose": [-0.65, 1.35, math.pi * 0.5], "drop_floor": ("Kettle", [-0.65, 1.85]), "wy": 0.0, "wp": 0.42},
        {"name": "13_dining_table_close", "pose": list(r["DiningTable"]["dock_pose"]), "wy": 0.0, "wp": 0.0},
    ]


def _run_audit_for_backend(
    sim: G1HomeSim,
    backend: str,
    box_thr: Optional[float],
    text_thr: float,
    out_dir: str,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    det = OpenVocabDetectorClient(
        backend=backend,
        box_threshold=box_thr,
        text_threshold=text_thr,
    )
    viewpoints = _build_viewpoints(sim)
    total_gt = 0
    total_tp = 0
    total_fp = 0
    err_all: List[float] = []
    err_near: List[float] = []
    latencies: List[float] = []
    mask_hits = 0
    det_total = 0
    per_obj_stats: Dict[str, Dict[str, Any]] = {}
    view_reports: List[Dict[str, Any]] = []

    print(f"\n=== V5.1 Vision Perception Audit (backend={backend}, box_thr={det.box_threshold}) ===")
    try:
        from vision.vision_map import VisionMap
        for vp in viewpoints:
            sim.reset()
            for cname in vp.get("open", []):
                sim.set_container_state(cname, True)
            if "drop_floor" in vp:
                onm, xy = vp["drop_floor"]
                sim.drop_object_to_floor(onm, xy_pos=xy, sideways=True)
            px, py, pyaw = vp["pose"]
            _teleport_robot(sim, px, py, pyaw, waist_yaw=vp["wy"], waist_pitch=vp["wp"])
            frame = sim.render_head_cam_rgbd(width=640, height=480)
            frame["view_tag"] = vp["name"]

            gt_map = _gt_in_fov_objects(sim, frame)
            dets_2d, lat_ms = det.detect_rgb(
                frame["rgb"],
                sim_for_mock=sim,
                frame_for_mock=frame,
                high_recall=(backend == "hybrid"),
            )
            dets_3d_all = backproject_frame_detections(dets_2d, frame)
            closed_c = set(frame.get("closed_containers") or [])
            _vmap_tmp = VisionMap(sim.meta)
            dets_3d = [
                d for d in dets_3d_all
                if _vmap_tmp.infer_receptacle_from_pos(np.asarray(d["pos_3d"], dtype=float)) not in closed_c
            ]
            latencies.append(lat_ms)
            det_total += len(dets_3d)
            mask_hits += sum(1 for d in dets_3d if d.get("used_mask"))

            pred_best: Dict[str, Dict[str, Any]] = {}
            for d in dets_3d:
                cn = d["canon_name"]
                if cn not in pred_best or d["score"] > pred_best[cn]["score"]:
                    pred_best[cn] = d

            tp_names = sorted(set(pred_best.keys()) & set(gt_map.keys()))
            fn_names = sorted(set(gt_map.keys()) - set(pred_best.keys()))
            fp_names = sorted(set(pred_best.keys()) - set(gt_map.keys()))
            total_gt += len(gt_map)
            total_tp += len(tp_names)
            total_fp += len(fp_names)

            vp_errs = []
            for nm in gt_map:
                st = per_obj_stats.setdefault(nm, {"gt": 0, "tp": 0, "errs": [], "near_errs": []})
                st["gt"] += 1
            for nm in tp_names:
                p_est = np.asarray(pred_best[nm]["pos_3d"], dtype=float)
                p_gt = gt_map[nm]
                err_cm = float(np.linalg.norm(p_est - p_gt)) * 100.0
                d_m = float(pred_best[nm]["dist_m"])
                err_all.append(err_cm)
                vp_errs.append((nm, round(d_m, 2), round(err_cm, 2), round(float(pred_best[nm]["score"]), 3)))
                per_obj_stats[nm]["tp"] += 1
                per_obj_stats[nm]["errs"].append(err_cm)
                if d_m < 1.1:
                    err_near.append(err_cm)
                    per_obj_stats[nm]["near_errs"].append(err_cm)

            som_rgb, _ = annotate_som_image(frame["rgb"], dets_3d, title_tag=f"{backend}:{vp['name']}")
            Image.fromarray(som_rgb).save(os.path.join(out_dir, f"{vp['name']}.png"))

            print(
                f"  [{vp['name']:26s}] lat={lat_ms:5.1f}ms | GT={len(gt_map)} TP={len(tp_names)} FP={len(fp_names)} "
                f"| FN={fn_names} FP_list={fp_names}"
            )
            if vp_errs:
                print("     3D err:", ", ".join(f"{nm}(d={dm}m, sc={sc})={ec}cm" for nm, dm, ec, sc in vp_errs))

            view_reports.append({
                "view": vp["name"],
                "latency_ms": lat_ms,
                "gt": sorted(gt_map.keys()),
                "tp": tp_names,
                "fn": fn_names,
                "fp": fp_names,
                "errors_cm": vp_errs,
            })

        rec = (total_tp / total_gt) if total_gt > 0 else 0.0
        prec = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
        summary = {
            "backend": backend,
            "worker_info": det.worker_info,
            "box_thr": det.box_threshold,
            "text_thr": text_thr,
            "total_gt": total_gt,
            "total_tp": total_tp,
            "total_fp": total_fp,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "avg_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
            "median_latency_ms": round(float(np.median(latencies)), 1) if latencies else None,
            "mask_ratio": round(mask_hits / max(det_total, 1), 3),
            "mean_3d_err_cm": round(float(np.mean(err_all)), 2) if err_all else None,
            "median_3d_err_cm": round(float(np.median(err_all)), 2) if err_all else None,
            "near_1m_mean_3d_err_cm": round(float(np.mean(err_near)), 2) if err_near else None,
            "near_1m_median_3d_err_cm": round(float(np.median(err_near)), 2) if err_near else None,
            "per_object": {
                k: {
                    "gt": v["gt"],
                    "tp": v["tp"],
                    "recall": round(v["tp"] / v["gt"], 3) if v["gt"] else 0.0,
                    "mean_err_cm": round(float(np.mean(v["errs"])), 2) if v["errs"] else None,
                }
                for k, v in sorted(per_obj_stats.items())
            },
            "views": view_reports,
        }
        rep_path = os.path.join(out_dir, "audit_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n=== SUMMARY ({backend}) ===")
        print(f"  Recall: {rec*100:.1f}% ({total_tp}/{total_gt}) | Precision: {prec*100:.1f}% (FP={total_fp})")
        print(f"  Latency: avg={summary['avg_latency_ms']}ms median={summary['median_latency_ms']}ms | mask_ratio={summary['mask_ratio']} | Worker: {det.worker_info}")
        print(f"  3D Err (all): mean={summary['mean_3d_err_cm']}cm, median={summary['median_3d_err_cm']}cm")
        print(f"  3D Err (<1.1m): mean={summary['near_1m_mean_3d_err_cm']}cm, median={summary['near_1m_median_3d_err_cm']}cm")
        print(f"  Saved -> {out_dir}")
        return summary
    finally:
        det.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="yoloe_seg", choices=["grounding_dino", "yoloe_seg", "hybrid", "mock"])
    ap.add_argument("--compare", action="store_true", help="依次对比 GroundingDINO-Tiny、YOLOE-11s-seg 与 Hybrid 双检测器路由")
    ap.add_argument("--box-thr", type=float, default=None)
    ap.add_argument("--text-thr", type=float, default=0.20)
    ap.add_argument("--out-dir", default=os.path.join(OUT, "v5_vision_audit"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sim = G1HomeSim()
    try:
        if args.compare:
            gd = _run_audit_for_backend(sim, "grounding_dino", 0.25, args.text_thr, os.path.join(args.out_dir, "grounding_dino"))
            ye = _run_audit_for_backend(sim, "yoloe_seg", 0.14, args.text_thr, os.path.join(args.out_dir, "yoloe_seg"))
            hy = _run_audit_for_backend(sim, "hybrid", 0.14, args.text_thr, os.path.join(args.out_dir, "hybrid"))
            _keep_keys = ("recall", "precision", "avg_latency_ms", "median_latency_ms", "mean_3d_err_cm", "median_3d_err_cm", "near_1m_mean_3d_err_cm", "near_1m_median_3d_err_cm", "mask_ratio", "worker_info")
            comp = {
                "grounding_dino": {k: gd[k] for k in _keep_keys},
                "yoloe_seg": {k: ye[k] for k in _keep_keys},
                "hybrid": {k: hy[k] for k in _keep_keys},
            }
            comp_path = os.path.join(args.out_dir, "backend_comparison.json")
            with open(comp_path, "w", encoding="utf-8") as f:
                json.dump(comp, f, ensure_ascii=False, indent=2)
            print(f"\n=== BACKEND COMPARISON SAVED -> {comp_path} ===")
            print(json.dumps(comp, ensure_ascii=False, indent=2))
        else:
            _run_audit_for_backend(sim, args.backend, args.box_thr, args.text_thr, args.out_dir)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
