#!/usr/bin/env python
"""sim/ik_arm.py — 宇树 G1 右臂+腰部零空间 DLS-IK 与 Inspire 五指手姿态常量。"""
from __future__ import annotations

from typing import Dict

import mujoco
import numpy as np

IK_JOINTS = [
    "waist_yaw_joint",
    "waist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

Q_NATURAL = np.array([0.0, 0.10, -0.35, -0.15, 0.0, 0.90, 0.0, 0.0, 0.0], dtype=float)

ARM_STAND: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.28,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

ARM_CARRY: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": -0.35,
    "right_shoulder_roll_joint": -0.12,
    "right_shoulder_yaw_joint": 0.05,
    "right_elbow_joint": 1.05,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

HAND_OPEN: Dict[str, float] = {
    "R_thumb_proximal_yaw_joint": 0.0,
    "R_thumb_proximal_pitch_joint": 0.0,
    "R_index_proximal_joint": 0.0,
    "R_middle_proximal_joint": 0.0,
    "R_ring_proximal_joint": 0.0,
    "R_pinky_proximal_joint": 0.0,
}

HAND_GRASP: Dict[str, float] = {
    "R_thumb_proximal_yaw_joint": 1.0,
    "R_thumb_proximal_pitch_joint": 0.45,
    "R_index_proximal_joint": 1.25,
    "R_middle_proximal_joint": 1.25,
    "R_ring_proximal_joint": 1.25,
    "R_pinky_proximal_joint": 1.25,
}


def solve_right_arm_ik(
    m: mujoco.MjModel,
    d_ref: mujoco.MjData,
    target_pos: np.ndarray,
    max_iters: int = 120,
    tol: float = 0.015,
    damping: float = 0.08,
    null_weight: float = 0.15,
) -> Dict:
    """对 right_grasp_site 求解 9-DoF 位置逆运动学 (零 mutation, 使用独立 MjData)。"""
    target = np.asarray(target_pos, dtype=float)
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d_ref.qpos[:]

    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")
    assert site_id >= 0, "缺少 right_grasp_site"

    q_adrs = []
    v_adrs = []
    lo = np.zeros(len(IK_JOINTS), dtype=float)
    hi = np.zeros(len(IK_JOINTS), dtype=float)
    for k, jn in enumerate(IK_JOINTS):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        assert jid >= 0, f"缺少关节 {jn}"
        q_adrs.append(int(m.jnt_qposadr[jid]))
        v_adrs.append(int(m.jnt_dofadr[jid]))
        j_lo, j_hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        if jn == "waist_yaw_joint":
            j_lo, j_hi = max(j_lo, -0.55), min(j_hi, 0.55)
        elif jn == "waist_pitch_joint":
            j_lo, j_hi = max(j_lo, -0.05), min(j_hi, 0.35)
        lo[k], hi[k] = j_lo, j_hi

    jacp = np.zeros((3, m.nv), dtype=float)
    err_norm = 1e9
    n_j = len(IK_JOINTS)

    # 先从偏自然前伸的初值出发以避开肘下垂局部极小
    for k, qa in enumerate(q_adrs):
        d_ik.qpos[qa] = float(np.clip(0.5 * (d_ik.qpos[qa] + Q_NATURAL[k]), lo[k], hi[k]))

    for _ in range(max_iters):
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        cur = d_ik.site_xpos[site_id]
        err = target - cur
        err_norm = float(np.linalg.norm(err))
        if err_norm < tol:
            break

        mujoco.mj_jacSite(m, d_ik, jacp, None, site_id)
        J = jacp[:, v_adrs]  # (3, 9)
        JJt = J @ J.T + (damping ** 2) * np.eye(3)
        J_pinv = J.T @ np.linalg.inv(JJt)  # (9, 3)

        q_cur = np.array([d_ik.qpos[qa] for qa in q_adrs], dtype=float)
        dq_task = J_pinv @ err
        null_proj = np.eye(n_j) - J_pinv @ J
        dq_null = null_weight * (null_proj @ (Q_NATURAL - q_cur))
        dq = dq_task + dq_null

        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.15:
            dq *= 0.15 / step_norm

        q_next = np.clip(q_cur + dq, lo, hi)
        for k, qa in enumerate(q_adrs):
            d_ik.qpos[qa] = float(q_next[k])

    mujoco.mj_kinematics(m, d_ik)
    err_norm = float(np.linalg.norm(target - d_ik.site_xpos[site_id]))
    q_targets = {jn: float(d_ik.qpos[qa]) for jn, qa in zip(IK_JOINTS, q_adrs)}
    return {
        "ok": bool(err_norm < 0.14),
        "err_m": err_norm,
        "q_targets": q_targets,
    }
