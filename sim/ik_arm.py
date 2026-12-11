#!/usr/bin/env python
"""sim/ik_arm.py — 宇树 G1 双臂 5-DoF 物体坐标系零空间 DLS-IK 与 Inspire 五指灵巧手姿态常量。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import mujoco
import numpy as np

IK_JOINTS_RIGHT: List[str] = [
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

IK_JOINTS_LEFT: List[str] = [
    "waist_yaw_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

# 向后兼容 V1 符号
IK_JOINTS = IK_JOINTS_RIGHT

Q_NATURAL = np.array([0.0, 0.06, -0.45, -0.18, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=float)
Q_NATURAL_LEFT = np.array([0.0, 0.06, -0.45, 0.18, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=float)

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

# 阶段1侧举离台位：保持 fwd <= 0.07m 同时将手腕抬至 z=1.01m，绝不触碰 0.75m 台沿
ARM_SIDE_LIFT: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.15,
    "right_shoulder_roll_joint": -1.35,
    "right_shoulder_yaw_joint": -0.30,
    "right_elbow_joint": 1.28,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

# 阶段2高位越台预备位：从 ARM_SIDE_LIFT 过渡全程保持 z >= 0.89m，无撞台越过台面边沿
ARM_HIGH_READY: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": -0.85,
    "right_shoulder_roll_joint": -0.55,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.35,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

# 自然水平胸前携带位：保持所携物体直立且高于 0.75m 台面
ARM_CARRY_HIGH: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": -0.55,
    "right_shoulder_roll_joint": -0.22,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.55,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

ARM_CARRY = ARM_CARRY_HIGH

# 紧凑离台撤臂位：肘屈 1.28 rad 将前臂与手掌完全收离台面边缘 (fwd_gs ≈ 0.08 m)
ARM_WITHDRAW: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.05,
    "right_shoulder_roll_joint": -0.42,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.28,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

LEFT_ARM_STAND: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.28,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_COUNTERBALANCE: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.05,
    "left_shoulder_roll_joint": 0.24,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.22,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_SIDE_LIFT: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.15,
    "left_shoulder_roll_joint": 1.35,
    "left_shoulder_yaw_joint": 0.30,
    "left_elbow_joint": 1.28,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_HIGH_READY: Dict[str, float] = {
    "left_shoulder_pitch_joint": -0.85,
    "left_shoulder_roll_joint": 0.55,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.35,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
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

HAND_OPEN_LEFT: Dict[str, float] = {
    "L_thumb_proximal_yaw_joint": 0.0,
    "L_thumb_proximal_pitch_joint": 0.0,
    "L_index_proximal_joint": 0.0,
    "L_middle_proximal_joint": 0.0,
    "L_ring_proximal_joint": 0.0,
    "L_pinky_proximal_joint": 0.0,
}

HAND_GRASP_LEFT: Dict[str, float] = {
    "L_thumb_proximal_yaw_joint": 1.0,
    "L_thumb_proximal_pitch_joint": 0.45,
    "L_index_proximal_joint": 1.25,
    "L_middle_proximal_joint": 1.25,
    "L_ring_proximal_joint": 1.25,
    "L_pinky_proximal_joint": 1.25,
}


def solve_arm_ik(
    m: mujoco.MjModel,
    d_ref: mujoco.MjData,
    target_pos: np.ndarray,
    side: str = "right",
    p_local_in_hand: Optional[np.ndarray] = None,
    q_local_in_hand: Optional[np.ndarray] = None,
    upright_weight: float = 0.0,
    target_z_axis: Optional[np.ndarray] = None,
    q_seed: Optional[Dict[str, float]] = None,
    max_iters: int = 140,
    tol: float = 0.012,
    damping: float = 0.08,
    null_weight: float = 0.12,
) -> Dict:
    """求解左/右臂+腰部 9-DoF 位置(+可选物体+Z轴直立约束)逆运动学，零 mutation。"""
    if side not in ("right", "left"):
        raise ValueError(f"side 必须为 'right' 或 'left', 实际: {side}")

    ik_joints = IK_JOINTS_RIGHT if side == "right" else IK_JOINTS_LEFT
    q_nat = Q_NATURAL if side == "right" else Q_NATURAL_LEFT
    hand_body_name = "R_hand_base_link" if side == "right" else "L_hand_base_link"
    site_name = "right_grasp_site" if side == "right" else "left_grasp_site"

    target = np.asarray(target_pos, dtype=float)
    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d_ref.qpos[:]

    hand_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_body_name)
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site_name)
    assert hand_bid >= 0 and site_id >= 0, f"缺少 {hand_body_name} 或 {site_name}"

    q_adrs: List[int] = []
    v_adrs: List[int] = []
    lo = np.zeros(len(ik_joints), dtype=float)
    hi = np.zeros(len(ik_joints), dtype=float)
    for k, jn in enumerate(ik_joints):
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

    if q_seed is not None:
        for k, (jn, qa) in enumerate(zip(ik_joints, q_adrs)):
            val = float(q_seed.get(jn, d_ik.qpos[qa]))
            d_ik.qpos[qa] = float(np.clip(val, lo[k], hi[k]))
    else:
        for k, qa in enumerate(q_adrs):
            d_ik.qpos[qa] = float(np.clip(0.5 * (d_ik.qpos[qa] + q_nat[k]), lo[k], hi[k]))

    if p_local_in_hand is None:
        mujoco.mj_kinematics(m, d_ref)
        R0 = d_ref.xmat[hand_bid].reshape(3, 3)
        p_loc = R0.T @ (d_ref.site_xpos[site_id] - d_ref.xpos[hand_bid])
    else:
        p_loc = np.asarray(p_local_in_hand, dtype=float)

    R_loc = np.eye(3, dtype=float)
    if q_local_in_hand is not None:
        rm = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(rm, np.asarray(q_local_in_hand, dtype=float))
        R_loc = rm.reshape(3, 3)

    des_z = np.array([0.0, 0.0, 1.0], dtype=float) if target_z_axis is None else np.asarray(target_z_axis, dtype=float)
    z_norm = float(np.linalg.norm(des_z))
    if z_norm > 1e-6:
        des_z = des_z / z_norm

    jacp = np.zeros((3, m.nv), dtype=float)
    jacr = np.zeros((3, m.nv), dtype=float)
    n_j = len(ik_joints)

    for _ in range(max_iters):
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        Rh = d_ik.xmat[hand_bid].reshape(3, 3)
        cur_p = d_ik.xpos[hand_bid] + Rh @ p_loc
        err_p = target - cur_p
        z_cur = (Rh @ R_loc)[:, 2]
        cos_th = float(np.clip(float(np.dot(z_cur, des_z)), -1.0, 1.0))
        th = math.acos(cos_th)
        ax = np.cross(z_cur, des_z)
        ax_norm = float(np.linalg.norm(ax))
        if ax_norm > 1e-6:
            err_r = (th / ax_norm) * ax
        elif cos_th < 0.0:
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            perp = np.cross(z_cur, ref)
            err_r = math.pi * (perp / max(float(np.linalg.norm(perp)), 1e-9))
        else:
            err_r = np.zeros(3, dtype=float)

        if float(np.linalg.norm(err_p)) < tol and (upright_weight <= 0.0 or th < 0.05):
            break

        mujoco.mj_jac(m, d_ik, jacp, jacr, cur_p, hand_bid)
        Jp = jacp[:, v_adrs]
        Jr = jacr[:, v_adrs]
        if upright_weight > 0.0:
            ref = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u1 = np.cross(z_cur, ref)
            u1 = u1 / max(float(np.linalg.norm(u1)), 1e-9)
            u2 = np.cross(z_cur, u1)
            basis = np.vstack([u1, u2])  # 2x3 tangent plane orthogonal to z_cur (free vertical spin)
            J = np.vstack([Jp, float(upright_weight) * (basis @ Jr)])
            e = np.concatenate([err_p, float(upright_weight) * (basis @ err_r)])
        else:
            J = Jp
            e = err_p

        JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        J_pinv = J.T @ np.linalg.inv(JJt)

        q_cur = np.array([d_ik.qpos[qa] for qa in q_adrs], dtype=float)
        dq_task = J_pinv @ e
        null_proj = np.eye(n_j) - J_pinv @ J
        dq_null = null_weight * (null_proj @ (q_nat - q_cur))
        dq = dq_task + dq_null

        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.15:
            dq *= 0.15 / step_norm

        q_next = np.clip(q_cur + dq, lo, hi)
        for k, qa in enumerate(q_adrs):
            d_ik.qpos[qa] = float(q_next[k])

    mujoco.mj_kinematics(m, d_ik)
    Rh = d_ik.xmat[hand_bid].reshape(3, 3)
    cur_p = d_ik.xpos[hand_bid] + Rh @ p_loc
    z_cur = (Rh @ R_loc)[:, 2]
    err_norm = float(np.linalg.norm(target - cur_p))
    tilt_deg = float(math.degrees(math.acos(np.clip(float(np.dot(z_cur, des_z)), -1.0, 1.0))))
    q_targets = {jn: float(d_ik.qpos[qa]) for jn, qa in zip(ik_joints, q_adrs)}
    return {
        "ok": bool(err_norm < 0.14),
        "err_m": err_norm,
        "tilt_deg": tilt_deg,
        "q_targets": q_targets,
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
    """向后兼容 V1 的右臂 3-DoF 位置逆运动学封装。"""
    return solve_arm_ik(
        m,
        d_ref,
        target_pos,
        side="right",
        upright_weight=0.0,
        max_iters=max_iters,
        tol=tol,
        damping=damping,
        null_weight=null_weight,
    )
