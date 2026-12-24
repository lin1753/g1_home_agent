#!/usr/bin/env python
"""vision/grounding_3d.py — 2D 开放词汇框 + MuJoCo 米制深度图前景 IQR 滤波与表面半厚补偿 3D 反投影。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from vision.lexicon import OBJECT_RADIUS_HINT, OBJECT_UPRIGHT_HEIGHT_HINT


def _erode_bool_1px(mask: np.ndarray) -> np.ndarray:
    """轻量纯 NumPy 4-邻域十字腐蚀 1 像素，剔除掩码边缘背景台面/地板深度渗漏。"""
    if mask.shape[0] < 5 or mask.shape[1] < 5:
        return mask
    eroded = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    out = np.zeros_like(mask, dtype=bool)
    out[1:-1, 1:-1] = eroded
    return out if int(out.sum()) >= 16 else mask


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
    """从单个检测框（及可选像素级分割掩码 mask_crop）与米制深度图稳健反投影世界系 3D 质心与物理高度。"""
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(x1 + 1.0, min(float(w), x2))
    y2 = max(y1 + 1.0, min(float(h), y2))
    bw = x2 - x1
    bh = y2 - y1

    cam_pos = np.asarray(cam_pos, dtype=float)
    R_cam = np.asarray(R_cam, dtype=float)
    canon = det.get("canon_name")
    hint_r = float(OBJECT_RADIUS_HINT.get(str(canon or ""), 0.055))

    used_mask = False
    est_height_m: Optional[float] = None
    est_span_m: Optional[float] = None
    p_surf: Optional[np.ndarray] = None
    d_front: float = 0.0
    depth_spread: float = 0.0
    u_c = 0.5 * (x1 + x2)
    v_c = 0.5 * (y1 + y2)

    mask_crop = det.get("mask_crop")
    if isinstance(mask_crop, np.ndarray) and mask_crop.dtype == bool and mask_crop.size > 0:
        ox, oy = [int(v) for v in (det.get("mask_crop_origin") or [int(x1), int(y1)])]
        mh, mw = mask_crop.shape[:2]
        ox0 = max(0, min(w - 1, ox))
        oy0 = max(0, min(h - 1, oy))
        mx1 = min(w, ox0 + mw)
        my1 = min(h, oy0 + mh)
        m_slice = _erode_bool_1px(mask_crop[: my1 - oy0, : mx1 - ox0])
        d_slice = np.asarray(depth[oy0:my1, ox0:mx1], dtype=np.float32)
        if m_slice.shape == d_slice.shape:
            ys_m, xs_m = np.where(m_slice & np.isfinite(d_slice) & (d_slice >= min_depth_m) & (d_slice <= max_depth_m))
            if xs_m.size >= 12:
                ds = d_slice[ys_m, xs_m]
                q15 = float(np.percentile(ds, 15))
                q65 = float(np.percentile(ds, 65))
                q85 = float(np.percentile(ds, 85))
                fg_sel = (ds >= q15) & (ds <= (q65 if (q85 - q15) > 0.12 else q85))
                if int(fg_sel.sum()) < 8:
                    fg_sel = np.ones_like(ds, dtype=bool)
                us = (xs_m[fg_sel] + ox0).astype(float)
                vs = (ys_m[fg_sel] + oy0).astype(float)
                dfs = ds[fg_sel].astype(float)
                # 降采样控制矩阵规模，保证反投影 < 0.3ms
                if us.size > 600:
                    step = max(1, us.size // 400)
                    us, vs, dfs = us[::step], vs[::step], dfs[::step]
                pts_cam = np.stack([
                    (us - cx) * dfs / fx,
                    -(vs - cy) * dfs / fy,
                    -dfs,
                ], axis=1)
                pts_world = cam_pos[None, :] + (pts_cam @ R_cam.T)
                p_surf = np.median(pts_world, axis=0)
                d_front = float(np.median(dfs))
                depth_spread = float(q85 - q15)
                est_height_m = float(np.percentile(pts_world[:, 2], 92) - np.percentile(pts_world[:, 2], 8))
                span_x = float(np.percentile(pts_world[:, 0], 92) - np.percentile(pts_world[:, 0], 8))
                span_y = float(np.percentile(pts_world[:, 1], 92) - np.percentile(pts_world[:, 1], 8))
                est_span_m = max(span_x, span_y)
                u_c = float(np.median(us))
                v_c = float(np.median(vs))
                used_mask = True

    h_hint = float(OBJECT_UPRIGHT_HEIGHT_HINT.get(str(canon or ""), 0.12))
    if not used_mask or p_surf is None:
        # 回退至中心 50% 核心区域 IQR 前景滤波（GroundingDINO / Mock 无掩码后端）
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
            full_patch = np.asarray(depth[int(y1):int(y2), int(x1):int(x2)], dtype=np.float32)
            valid = full_patch[np.isfinite(full_patch) & (full_patch >= min_depth_m) & (full_patch <= max_depth_m)]
        if valid.size == 0:
            return None

        q15 = float(np.percentile(valid, 15))
        q55 = float(np.percentile(valid, 55))
        q85 = float(np.percentile(valid, 85))
        spread = q85 - q15
        if spread > 0.14:
            if h_hint <= 0.05 and q15 < 0.48 and q85 < 1.80:
                q45 = float(np.percentile(valid, 45))
                fg = valid[(valid >= q45) & (valid <= q85)]
            else:
                fg = valid[(valid >= q15) & (valid <= q55)]
            d_front = float(np.median(fg)) if fg.size > 0 else float(np.median(valid))
        else:
            fg = valid[(valid >= q15) & (valid <= q85)]
            d_front = float(np.median(fg)) if fg.size > 0 else float(np.median(valid))
        depth_spread = float(spread)

        cam_pt = np.array([
            (u_c - cx) * d_front / fx,
            -(v_c - cy) * d_front / fy,
            -d_front,
        ], dtype=float)
        p_surf = cam_pos + R_cam @ cam_pt
        est_height_m = float(bh * d_front / max(fy, 1e-6))

    est_width_m = bw * d_front / max(fx, 1e-6)
    if est_span_m is None:
        est_span_m = est_width_m
    if h_hint <= 0.05:
        # 薄平物体（托盘/三明治面包）相机斜俯视直击上表面中心，仅做极小竖直半厚回落，禁止沿斜向下视线深推穿台
        p_est = p_surf.copy()
        p_est[2] = float(p_surf[2]) - min(0.30 * h_hint, 0.010)
    else:
        # 沿视线方向叠加表面半厚补偿（用 2D 框物理宽度 0.45 与常识半径先验联合约束）
        delta = min(0.45 * est_width_m, hint_r, 0.075)
        ray = p_surf - cam_pos
        rn = float(np.linalg.norm(ray))
        p_est = p_surf + (ray / rn) * delta if rn > 1e-6 else p_surf.copy()

    # 贴地/侧翻物体质心补偿：按常识物体高度先验动态设置离地下界，防止对薄平物(如面包/托盘)产生 +5cm 上偏
    if float(p_surf[2]) < 0.16:
        horiz = np.array([p_surf[0] - cam_pos[0], p_surf[1] - cam_pos[1], 0.0], dtype=float)
        hn = float(np.linalg.norm(horiz))
        if hn > 1e-6:
            p_est[:2] = p_surf[:2] + (horiz[:2] / hn) * min(hint_r * 0.72, 0.065)
        min_z = min(0.062, max(0.018, 0.5 * h_hint))
        p_est[2] = max(float(p_est[2]), min_z)

    nx = (u_c - cx) / max(cx, 1.0)
    cam_side = "left" if nx < -0.18 else ("right" if nx > 0.18 else "center")

    # 剥离大体积原始掩码数组，防止写入评估 JSON / LLM 日志时膨胀
    out = {k: v for k, v in det.items() if k not in ("mask_crop", "mask_crop_origin")}
    out.update({
        "pos_3d": [round(float(v), 4) for v in p_est],
        "surf_3d": [round(float(v), 4) for v in p_surf],
        "dist_m": round(float(d_front), 3),
        "depth_spread_m": round(depth_spread, 3),
        "est_width_m": round(float(est_width_m), 3),
        "est_height_m": round(float(est_height_m or 0.0), 3),
        "est_span_m": round(float(est_span_m), 3),
        "used_mask": bool(used_mask),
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
