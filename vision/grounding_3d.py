#!/usr/bin/env python
"""vision/grounding_3d.py — 2D 开放词汇框 + MuJoCo 米制深度图前景 IQR 滤波与表面半厚补偿 3D 反投影。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from vision.lexicon import OBJECT_RADIUS_HINT


def backproject_detection_3d(
    det: Dict[str, Any],
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_pos: np.ndarray,
    R_cam: np.ndarray,
    min_depth_m: float = 0.15,
    max_depth_m: float = 5.50,
) -> Optional[Dict[str, Any]]:
    """从单个 2D 检测框与米制深度图中稳健反投影世界系 3D 质心估计。"""
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(x1 + 1.0, min(float(w), x2))
    y2 = max(y1 + 1.0, min(float(h), y2))

    # 取中心 50% 核心区域提取前景物体深度，抵抗台面/墙体背景边缘污染
    bw = x2 - x1
    bh = y2 - y1
    ix1 = max(0, int(round(x1 + 0.25 * bw)))
    ix2 = min(w, int(round(x2 - 0.25 * bw)))
    iy1 = max(0, int(round(y1 + 0.25 * bh)))
    iy2 = min(h, int(round(y2 - 0.25 * bh)))
    if ix2 <= ix1:
        ix1 = max(0, min(w - 1, int(round(0.5 * (x1 + x2)))))
        ix2 = min(w, ix1 + 1)
    if iy2 <= iy1:
        iy1 = max(0, min(h - 1, int(round(0.5 * (y1 + y2)))))
        iy2 = min(h, iy1 + 1)

    patch = np.asarray(depth[iy1:iy2, ix1:ix2], dtype=np.float32)
    valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size == 0:
        # 回退到整个 bbox 区域
        full_patch = np.asarray(depth[int(y1):int(y2), int(x1):int(x2)], dtype=np.float32)
        valid = full_patch[np.isfinite(full_patch) & (full_patch >= min_depth_m) & (full_patch <= max_depth_m)]
    if valid.size == 0:
        return None

    # 前景聚类：对存在背景穿透的框（如透明玻璃杯/水果碗/把手空隙）优先取 Q15-Q55 近景簇中值
    q15 = float(np.percentile(valid, 15))
    q55 = float(np.percentile(valid, 55))
    q85 = float(np.percentile(valid, 85))
    spread = q85 - q15
    if spread > 0.14:
        fg = valid[(valid >= q15) & (valid <= q55)]
        d_front = float(np.median(fg)) if fg.size > 0 else float(np.median(valid))
        depth_spread = float(spread)
    else:
        fg = valid[(valid >= q15) & (valid <= q85)]
        d_front = float(np.median(fg)) if fg.size > 0 else float(np.median(valid))
        depth_spread = float(spread)

    u_c = 0.5 * (x1 + x2)
    v_c = 0.5 * (y1 + y2)
    cam_pt = np.array([
        (u_c - cx) * d_front / fx,
        -(v_c - cy) * d_front / fy,
        -d_front,
    ], dtype=float)
    cam_pos = np.asarray(cam_pos, dtype=float)
    R_cam = np.asarray(R_cam, dtype=float)
    p_surf = cam_pos + R_cam @ cam_pt

    # 沿视线方向叠加表面半厚补偿（用 2D 框物理估计宽度的 0.45 与常识半径先验联合约束）
    canon = det.get("canon_name")
    est_width_m = bw * d_front / max(fx, 1e-6)
    hint_r = float(OBJECT_RADIUS_HINT.get(str(canon or ""), 0.055))
    delta = min(0.45 * est_width_m, hint_r, 0.075)
    ray = p_surf - cam_pos
    rn = float(np.linalg.norm(ray))
    p_est = p_surf + (ray / rn) * delta if rn > 1e-6 else p_surf

    nx = (u_c - cx) / max(cx, 1.0)
    cam_side = "left" if nx < -0.18 else ("right" if nx > 0.18 else "center")

    out = dict(det)
    out.update({
        "pos_3d": [round(float(v), 4) for v in p_est],
        "surf_3d": [round(float(v), 4) for v in p_surf],
        "dist_m": round(float(d_front), 3),
        "depth_spread_m": round(depth_spread, 3),
        "est_width_m": round(float(est_width_m), 3),
        "cam_side": cam_side,
    })
    return out


def _containment_ratio(inner: List[float], outer: List[float]) -> float:
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_in = max(1e-6, max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1]))
    return inter / area_in


def backproject_frame_detections(
    dets: List[Dict[str, Any]],
    frame: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """批量将单帧所有 2D 检测框反投影至世界坐标系，执行物理 3D 尺寸合理性校验与容器嵌套抑制。"""
    cand: List[Dict[str, Any]] = []
    for d in dets:
        bp = backproject_detection_3d(
            d,
            depth=frame["depth"],
            fx=float(frame["fx"]),
            fy=float(frame["fy"]),
            cx=float(frame["cx"]),
            cy=float(frame["cy"]),
            cam_pos=frame["cam_pos"],
            R_cam=frame["R_cam"],
        )
        if bp is None:
            continue
        # 1. 物理 3D 尺寸合理性校验（零 GT 作弊，仅基于常识家用物体尺度）
        canon = str(bp.get("canon_name") or "")
        hint_r = float(OBJECT_RADIUS_HINT.get(canon, 0.06))
        est_w = float(bp.get("est_width_m", 0.0))
        expected_w = 2.0 * hint_r
        max_w = max(0.55, 3.6 * expected_w)
        min_w = 0.25 * expected_w
        if est_w > max_w or est_w < min_w:
            continue
        # 水平托盘形态约束：过滤竖长的黑色微波炉门/冰箱门框误检
        if canon == "Tray":
            bx1, by1, bx2, by2 = [float(v) for v in bp["box_xyxy"]]
            if (by2 - by1) > 1.25 * max(bx2 - bx1, 1.0):
                continue
        cand.append(bp)

    # 2. 容器嵌套抑制：若低分小框 >75% 面积被更高分 FruitBowl 框包含，则剔除误检子框（如碗中红苹果被判 Kettle）
    suppressed = set()
    for i, di in enumerate(cand):
        if di.get("canon_name") != "FruitBowl":
            continue
        for j, dj in enumerate(cand):
            if i == j or dj.get("canon_name") == "FruitBowl":
                continue
            if float(dj.get("score", 0.0)) < float(di.get("score", 0.0)) + 0.15:
                if _containment_ratio(dj["box_xyxy"], di["box_xyxy"]) > 0.75:
                    suppressed.add(j)

    out = [d for i, d in enumerate(cand) if i not in suppressed]
    out.sort(key=lambda x: float(x["dist_m"]))
    for idx, it in enumerate(out, start=1):
        it["som_id"] = idx
    return out
