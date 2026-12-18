#!/usr/bin/env python
"""sim/ik_arm.py — 宇树 G1 双臂 5-DoF 物体坐标系零空间 DLS-IK 与 Inspire 五指灵巧手姿态常量。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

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

IK_JOINTS_BIMANUAL: List[str] = (
    ["waist_yaw_joint", "waist_pitch_joint"]
    + IK_JOINTS_RIGHT[2:]
    + IK_JOINTS_LEFT[2:]
)

# 向后兼容 V1 符号
IK_JOINTS = IK_JOINTS_RIGHT

Q_NATURAL = np.array([0.0, 0.06, -0.45, -0.18, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=float)
Q_NATURAL_LEFT = np.array([0.0, 0.06, -0.45, 0.18, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=float)
Q_NATURAL_BIMANUAL = np.array(
    [0.0, 0.06, -0.45, -0.20, 0.0, 0.85, 0.0, 0.0, 0.0, -0.45, 0.20, 0.0, 0.85, 0.0, 0.0, 0.0],
    dtype=float,
)
Q_NATURAL_SINGLE_CARRY_RIGHT = np.array([0.0, 0.0, -0.26, -0.22, 0.06, 0.08, 0.0, 0.0, 0.0], dtype=float)
Q_NATURAL_SINGLE_CARRY_LEFT = np.array([0.0, 0.0, -0.26, 0.22, -0.06, 0.08, 0.0, 0.0, 0.0], dtype=float)
Q_NATURAL_BIMANUAL_CARRY = np.array(
    [0.0, -0.06, -0.26, -0.20, 0.06, 0.08, 0.0, 0.0, 0.0, -0.26, 0.20, -0.06, 0.08, 0.0, 0.0, 0.0],
    dtype=float,
)

NULL_WEIGHTS_SINGLE = np.array([0.45, 0.55, 0.55, 1.00, 1.00, 0.85, 0.70, 0.70, 0.70], dtype=float)
NULL_WEIGHTS_BIMANUAL = np.array(
    [0.45, 0.55, 0.55, 1.00, 1.00, 0.85, 0.70, 0.70, 0.70, 0.55, 1.00, 1.00, 0.85, 0.70, 0.70, 0.70],
    dtype=float,
)


def sample_catmull_rom_spline(waypoints: List[np.ndarray], samples_per_seg: int = 4) -> List[np.ndarray]:
    """生成严格穿过所有航点的平滑 Catmull-Rom 连续样条点序列（消除段间急停机械感）。"""
    pts = [np.asarray(w, dtype=float) for w in waypoints]
    if len(pts) <= 1:
        return pts
    n_sub = max(2, int(samples_per_seg))
    if len(pts) == 2:
        p0, p1 = pts[0], pts[1]
        return [p0 + (k / float(n_sub)) * (p1 - p0) for k in range(1, n_sub + 1)]

    ext = [pts[0]] + pts + [pts[-1]]
    out: List[np.ndarray] = []
    for seg in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[seg - 1], ext[seg], ext[seg + 1], ext[seg + 2]
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            t2 = t * t
            t3 = t2 * t
            val = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(val)
    return out


def counterbalance_arm_goals(free_side: str, reach_fwd: float = 0.45, reach_lat: float = 0.0) -> Dict[str, float]:
    """根据伸手方向生成对侧空闲臂的自然放松重心平衡姿态（含微弯五指）。"""
    f_fac = float(np.clip(reach_fwd / 0.65, 0.0, 1.0))
    l_fac = float(np.clip(abs(reach_lat) / 0.35, 0.0, 1.0))
    sgn = -1.0 if free_side == "right" else 1.0
    roll = sgn * (0.18 + 0.06 * l_fac)
    pitch = 0.08 + 0.14 * f_fac
    yaw = -sgn * 0.05
    elbow = 1.04 - 0.08 * f_fac
    wrist_roll = sgn * 0.10
    relaxed_hand = HAND_RELAXED if free_side == "right" else HAND_RELAXED_LEFT
    return {
        f"{free_side}_shoulder_pitch_joint": float(pitch),
        f"{free_side}_shoulder_roll_joint": float(roll),
        f"{free_side}_shoulder_yaw_joint": float(yaw),
        f"{free_side}_elbow_joint": float(elbow),
        f"{free_side}_wrist_roll_joint": float(wrist_roll),
        f"{free_side}_wrist_pitch_joint": 0.0,
        f"{free_side}_wrist_yaw_joint": 0.0,
        **relaxed_hand,
    }


def min_jerk(u: float) -> float:
    """五次多项式最小急动度时间缩放因子 s(u) in [0, 1]。"""
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def strip_waist(goals: Dict[str, float]) -> Dict[str, float]:
    """过滤腰部关节，仅保留机械臂与手部目标用于叠加另一侧手臂。"""
    return {k: v for k, v in goals.items() if not k.startswith("waist_")}

ARM_STAND: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.15,
    "right_shoulder_roll_joint": -0.16,
    "right_shoulder_yaw_joint": 0.06,
    "right_elbow_joint": 1.05,
    "right_wrist_roll_joint": -0.12,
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

# 自然屈肘胸前携带位：几何肘弯 ~69° (elbow=0.08 rad, z≈0.93m)，降低前倾力矩并保持物体直立高于 0.75-0.85m 台面
ARM_CARRY_HIGH: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": -0.26,
    "right_shoulder_roll_joint": -0.20,
    "right_shoulder_yaw_joint": 0.06,
    "right_elbow_joint": 0.08,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

# 收肘贴身抬高预备位：B 方案高净空收臂，全程前探 <= 0.24m、末端全包络 Z>=0.99m，绝不擦挂桌沿
ARM_TUCK_RAISE: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.60,
    "right_shoulder_roll_joint": -0.75,
    "right_shoulder_yaw_joint": -0.45,
    "right_elbow_joint": -0.65,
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
    "left_shoulder_pitch_joint": 0.15,
    "left_shoulder_roll_joint": 0.16,
    "left_shoulder_yaw_joint": -0.06,
    "left_elbow_joint": 1.05,
    "left_wrist_roll_joint": 0.12,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_COUNTERBALANCE: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.08,
    "left_shoulder_roll_joint": 0.18,
    "left_shoulder_yaw_joint": -0.05,
    "left_elbow_joint": 1.04,
    "left_wrist_roll_joint": 0.10,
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

LEFT_ARM_CARRY_HIGH: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": -0.26,
    "left_shoulder_roll_joint": 0.20,
    "left_shoulder_yaw_joint": -0.06,
    "left_elbow_joint": 0.08,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_TUCK_RAISE: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.60,
    "left_shoulder_roll_joint": 0.75,
    "left_shoulder_yaw_joint": 0.45,
    "left_elbow_joint": -0.65,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

LEFT_ARM_WITHDRAW: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.05,
    "left_shoulder_roll_joint": 0.42,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.28,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

RIGHT_ARM_COUNTERBALANCE: Dict[str, float] = {
    "right_shoulder_pitch_joint": 0.08,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.05,
    "right_elbow_joint": 1.04,
    "right_wrist_roll_joint": -0.10,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

ARM_HANDOVER_RIGHT: Dict[str, float] = {
    "right_shoulder_pitch_joint": -0.48,
    "right_shoulder_roll_joint": 0.12,
    "right_shoulder_yaw_joint": 0.28,
    "right_elbow_joint": 0.62,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

ARM_HANDOVER_LEFT: Dict[str, float] = {
    "left_shoulder_pitch_joint": -0.48,
    "left_shoulder_roll_joint": -0.12,
    "left_shoulder_yaw_joint": -0.28,
    "left_elbow_joint": 0.62,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

# 双臂协同高位端持姿态：轻度后倾配平 0.5-0.6kg 重物重心，双掌保持 z >= 0.98m 越过所有台面边缘
BI_CARRY_HIGH: Dict[str, float] = {
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": -0.14,
    "right_shoulder_pitch_joint": -0.68,
    "right_shoulder_roll_joint": -0.44,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.55,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": -0.68,
    "left_shoulder_roll_joint": 0.44,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.55,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}

_GRASP_TAXONOMY: Dict[str, Dict[str, float]] = {
    "cylindrical_side": {
        "thumb_yaw": 1.00, "thumb_pitch": 0.45,
        "index": 1.25, "middle": 1.25, "ring": 1.25, "pinky": 1.25,
    },
    "handle_pinch": {
        "thumb_yaw": 0.85, "thumb_pitch": 0.50,
        "index": 1.35, "middle": 1.35, "ring": 0.95, "pinky": 0.95,
    },
    "top_pinch": {
        "thumb_yaw": 0.75, "thumb_pitch": 0.38,
        "index": 0.95, "middle": 0.95, "ring": 0.65, "pinky": 0.65,
    },
    "bimanual_handles": {
        "thumb_yaw": 0.65, "thumb_pitch": 0.35,
        "index": 1.10, "middle": 1.10, "ring": 1.10, "pinky": 1.10,
    },
    "tray_rim": {
        "thumb_yaw": 0.60, "thumb_pitch": 0.28,
        "index": 0.68, "middle": 0.68, "ring": 0.68, "pinky": 0.68,
    },
    "bimanual_or_rim": {
        "thumb_yaw": 0.65, "thumb_pitch": 0.35,
        "index": 1.10, "middle": 1.10, "ring": 1.10, "pinky": 1.10,
    },
    "press_button": {
        "thumb_yaw": 0.50, "thumb_pitch": 0.30,
        "index": 0.05, "middle": 1.35, "ring": 1.35, "pinky": 1.35,
    },
}


def grasp_hand_pose(grasp_type: str = "cylindrical_side", side: str = "right") -> Dict[str, float]:
    """按物体几何类别返回 Inspire 五指语义预抓/按键指型。"""
    p = "R_" if side == "right" else "L_"
    spec = _GRASP_TAXONOMY.get(grasp_type, _GRASP_TAXONOMY["cylindrical_side"])
    return {
        f"{p}thumb_proximal_yaw_joint": spec["thumb_yaw"],
        f"{p}thumb_proximal_pitch_joint": spec["thumb_pitch"],
        f"{p}index_proximal_joint": spec["index"],
        f"{p}middle_proximal_joint": spec["middle"],
        f"{p}ring_proximal_joint": spec["ring"],
        f"{p}pinky_proximal_joint": spec["pinky"],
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

HAND_RELAXED: Dict[str, float] = {
    "R_thumb_proximal_yaw_joint": 0.45,
    "R_thumb_proximal_pitch_joint": 0.18,
    "R_index_proximal_joint": 0.32,
    "R_middle_proximal_joint": 0.38,
    "R_ring_proximal_joint": 0.46,
    "R_pinky_proximal_joint": 0.55,
}

HAND_RELAXED_LEFT: Dict[str, float] = {
    "L_thumb_proximal_yaw_joint": 0.45,
    "L_thumb_proximal_pitch_joint": 0.18,
    "L_index_proximal_joint": 0.32,
    "L_middle_proximal_joint": 0.38,
    "L_ring_proximal_joint": 0.46,
    "L_pinky_proximal_joint": 0.55,
}


def blend_hand_pose(pose_a: Dict[str, float], pose_b: Dict[str, float], alpha: float) -> Dict[str, float]:
    """在两种五指关节目标之间线性插值，用于距物体渐进预成形抓放。"""
    t = float(np.clip(alpha, 0.0, 1.0))
    keys = set(pose_a.keys()) | set(pose_b.keys())
    return {
        k: (1.0 - t) * float(pose_a.get(k, 0.0)) + t * float(pose_b.get(k, 0.0))
        for k in keys
    }

HAND_GRASP_LEFT: Dict[str, float] = {
    "L_thumb_proximal_yaw_joint": 1.0,
    "L_thumb_proximal_pitch_joint": 0.45,
    "L_index_proximal_joint": 1.25,
    "L_middle_proximal_joint": 1.25,
    "L_ring_proximal_joint": 1.25,
    "L_pinky_proximal_joint": 1.25,
}


def _so3_rot_error(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """计算将当前世界姿态 R_cur 旋至 R_des 的三维世界系轴角误差向量。"""
    R_err = R_des @ R_cur.T
    cos_th = float(np.clip(0.5 * (float(np.trace(R_err)) - 1.0), -1.0, 1.0))
    th = math.acos(cos_th)
    skew = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=float)
    sn = float(np.linalg.norm(skew))
    if sn > 1e-6:
        return (th / sn) * skew
    if cos_th < 0.0:
        diag = np.diag(R_err)
        idx = int(np.argmax(diag))
        v = np.zeros(3, dtype=float)
        v[idx] = 1.0
        axis = R_err[:, idx] + v
        an = float(np.linalg.norm(axis))
        if an > 1e-6:
            return math.pi * (axis / an)
        return np.array([math.pi, 0.0, 0.0], dtype=float)
    return 0.5 * skew


def bimanual_grasp_frames(
    u_fwd: np.ndarray,
    u_right: np.ndarray,
    cradle_rad: float = 0.22,
):
    """生成左右手对称夹持托盘/锅耳的 SO(3) 世界旋转矩阵 (-X 掌心朝内, -Y 指尖朝前, 拇指朝上微内托)。"""
    uf = np.asarray(u_fwd[:3], dtype=float)
    uf = uf / max(float(np.linalg.norm(uf)), 1e-9)
    ur = np.asarray(u_right[:3], dtype=float)
    ur = ur / max(float(np.linalg.norm(ur)), 1e-9)
    uu = np.cross(uf, -ur)
    uu = uu / max(float(np.linalg.norm(uu)), 1e-9)
    c, sn = math.cos(float(cradle_rad)), math.sin(float(cradle_rad))

    x_R = c * ur - sn * uu
    y_R = -uf
    z_R = -sn * ur - c * uu
    R_R = np.column_stack([x_R, y_R, z_R])

    x_L = -c * ur - sn * uu
    y_L = -uf
    z_L = -sn * ur + c * uu
    R_L = np.column_stack([x_L, y_L, z_L])
    return R_R, R_L


def _tangent_rot_error(z_cur: np.ndarray, des_z: np.ndarray):
    """计算将当前 Z 轴转向目标 des_z 的轴角误差，并投影至正交于 z_cur 的 2D 切平面。"""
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
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(z_cur, ref)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-9)
    u2 = np.cross(z_cur, u1)
    basis = np.vstack([u1, u2])
    return err_r, th, basis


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
    target_R: Optional[np.ndarray] = None,
    ori_weight: float = 0.0,
    q_nat_override: Optional[np.ndarray] = None,
    lock_waist: bool = False,
) -> Dict:
    """求解左/右臂+腰部 9-DoF 位置(+可选 Z轴直立或全 3-DoF SO(3) 姿态)逆运动学，零 mutation。"""
    if side not in ("right", "left"):
        raise ValueError(f"side 必须为 'right' 或 'left', 实际: {side}")

    ik_joints = IK_JOINTS_RIGHT if side == "right" else IK_JOINTS_LEFT
    q_nat = np.asarray(q_nat_override, dtype=float) if q_nat_override is not None else (Q_NATURAL if side == "right" else Q_NATURAL_LEFT)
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
            j_lo, j_hi = (0.0, 0.0) if lock_waist else (max(j_lo, -0.55), min(j_hi, 0.55))
        elif jn == "waist_pitch_joint":
            j_lo, j_hi = (0.0, 0.0) if lock_waist else (max(j_lo, -0.05), min(j_hi, 0.45))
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
        err_r, th, basis = _tangent_rot_error(z_cur, des_z)
        err_o = _so3_rot_error(Rh @ R_loc, target_R) if (target_R is not None and ori_weight > 0.0) else None

        ori_ok = True
        if err_o is not None:
            ori_ok = float(np.linalg.norm(err_o)) < 0.06
        elif upright_weight > 0.0:
            ori_ok = th < 0.05
        if float(np.linalg.norm(err_p)) < tol and ori_ok:
            break

        mujoco.mj_jac(m, d_ik, jacp, jacr, cur_p, hand_bid)
        Jp = jacp[:, v_adrs]
        Jr = jacr[:, v_adrs]
        if lock_waist:
            Jp = Jp.copy()
            Jr = Jr.copy()
            Jp[:, :2] = 0.0
            Jr[:, :2] = 0.0
        if err_o is not None:
            w_o = float(ori_weight)
            J = np.vstack([Jp, w_o * Jr])
            e = np.concatenate([err_p, w_o * err_o])
        elif upright_weight > 0.0:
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
        dq_null = null_weight * (null_proj @ (NULL_WEIGHTS_SINGLE * (q_nat - q_cur)))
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


def solve_bimanual_ik(
    m: mujoco.MjModel,
    d_ref: mujoco.MjData,
    target_pos_R: np.ndarray,
    target_pos_L: np.ndarray,
    p_local_R: Optional[np.ndarray] = None,
    q_local_R: Optional[np.ndarray] = None,
    p_local_L: Optional[np.ndarray] = None,
    q_local_L: Optional[np.ndarray] = None,
    upright_weight: float = 0.0,
    target_z_R: Optional[np.ndarray] = None,
    target_z_L: Optional[np.ndarray] = None,
    q_seed: Optional[Dict[str, float]] = None,
    max_iters: int = 160,
    tol: float = 0.015,
    damping: float = 0.08,
    null_weight: float = 0.12,
    target_R_R: Optional[np.ndarray] = None,
    target_R_L: Optional[np.ndarray] = None,
    ori_weight: float = 0.0,
    q_nat_override: Optional[np.ndarray] = None,
    waist_pitch_limits: Optional[Tuple[float, float]] = None,
) -> Dict:
    """求解腰部共享 2 轴 + 左右臂各 7 轴的 16-DoF 双臂耦合零空间 DLS-IK，零 mutation。"""
    ik_joints = IK_JOINTS_BIMANUAL
    n_j = len(ik_joints)
    q_nat_bi = np.asarray(q_nat_override, dtype=float) if q_nat_override is not None else Q_NATURAL_BIMANUAL
    tgt_R = np.asarray(target_pos_R, dtype=float)
    tgt_L = np.asarray(target_pos_L, dtype=float)

    d_ik = mujoco.MjData(m)
    d_ik.qpos[:] = d_ref.qpos[:]

    bid_R = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_hand_base_link")
    sid_R = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")
    bid_L = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_hand_base_link")
    sid_L = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site")
    assert bid_R >= 0 and sid_R >= 0 and bid_L >= 0 and sid_L >= 0

    q_adrs: List[int] = []
    v_adrs: List[int] = []
    lo = np.zeros(n_j, dtype=float)
    hi = np.zeros(n_j, dtype=float)
    for k, jn in enumerate(ik_joints):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        assert jid >= 0, f"缺少关节 {jn}"
        q_adrs.append(int(m.jnt_qposadr[jid]))
        v_adrs.append(int(m.jnt_dofadr[jid]))
        j_lo, j_hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        if jn == "waist_yaw_joint":
            j_lo, j_hi = max(j_lo, -0.45), min(j_hi, 0.45)
        elif jn == "waist_pitch_joint":
            wp_lo, wp_hi = (-0.28, 0.45) if waist_pitch_limits is None else (float(waist_pitch_limits[0]), float(waist_pitch_limits[1]))
            j_lo, j_hi = max(j_lo, wp_lo), min(j_hi, wp_hi)
        lo[k], hi[k] = j_lo, j_hi

    if q_seed is not None:
        for k, (jn, qa) in enumerate(zip(ik_joints, q_adrs)):
            val = float(q_seed.get(jn, d_ik.qpos[qa]))
            d_ik.qpos[qa] = float(np.clip(val, lo[k], hi[k]))
    else:
        for k, qa in enumerate(q_adrs):
            d_ik.qpos[qa] = float(np.clip(0.5 * (d_ik.qpos[qa] + q_nat_bi[k]), lo[k], hi[k]))

    mujoco.mj_kinematics(m, d_ref)
    if p_local_R is None:
        p_loc_R = d_ref.xmat[bid_R].reshape(3, 3).T @ (d_ref.site_xpos[sid_R] - d_ref.xpos[bid_R])
    else:
        p_loc_R = np.asarray(p_local_R, dtype=float)

    if p_local_L is None:
        p_loc_L = d_ref.xmat[bid_L].reshape(3, 3).T @ (d_ref.site_xpos[sid_L] - d_ref.xpos[bid_L])
    else:
        p_loc_L = np.asarray(p_local_L, dtype=float)

    def _quat_mat(q):
        if q is None:
            return np.eye(3, dtype=float)
        rm = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(rm, np.asarray(q, dtype=float))
        return rm.reshape(3, 3)

    R_loc_R = _quat_mat(q_local_R)
    R_loc_L = _quat_mat(q_local_L)

    if target_z_R is None:
        des_z_R = np.array([0.0, 0.0, 1.0 if q_local_R is not None else -1.0], dtype=float)
    else:
        des_z_R = np.asarray(target_z_R, dtype=float)
        des_z_R = des_z_R / max(float(np.linalg.norm(des_z_R)), 1e-6)

    if target_z_L is None:
        des_z_L = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        des_z_L = np.asarray(target_z_L, dtype=float)
        des_z_L = des_z_L / max(float(np.linalg.norm(des_z_L)), 1e-6)

    jacp_R = np.zeros((3, m.nv), dtype=float)
    jacr_R = np.zeros((3, m.nv), dtype=float)
    jacp_L = np.zeros((3, m.nv), dtype=float)
    jacr_L = np.zeros((3, m.nv), dtype=float)

    for _ in range(max_iters):
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        Rh_R = d_ik.xmat[bid_R].reshape(3, 3)
        Rh_L = d_ik.xmat[bid_L].reshape(3, 3)
        cur_p_R = d_ik.xpos[bid_R] + Rh_R @ p_loc_R
        cur_p_L = d_ik.xpos[bid_L] + Rh_L @ p_loc_L
        err_p_R = tgt_R - cur_p_R
        err_p_L = tgt_L - cur_p_L

        z_cur_R = (Rh_R @ R_loc_R)[:, 2]
        z_cur_L = (Rh_L @ R_loc_L)[:, 2]
        err_r_R, th_R, basis_R = _tangent_rot_error(z_cur_R, des_z_R)
        err_r_L, th_L, basis_L = _tangent_rot_error(z_cur_L, des_z_L)
        use_so3 = (ori_weight > 0.0) and (target_R_R is not None or target_R_L is not None)
        err_o_R = _so3_rot_error(Rh_R @ R_loc_R, target_R_R) if (use_so3 and target_R_R is not None) else None
        err_o_L = _so3_rot_error(Rh_L @ R_loc_L, target_R_L) if (use_so3 and target_R_L is not None) else None

        ori_ok_bi = True
        if use_so3:
            if err_o_R is not None and float(np.linalg.norm(err_o_R)) >= 0.015:
                ori_ok_bi = False
            if err_o_L is not None and float(np.linalg.norm(err_o_L)) >= 0.015:
                ori_ok_bi = False
        elif upright_weight > 0.0:
            ori_ok_bi = (th_R < 0.06 and th_L < 0.06)

        if (
            float(np.linalg.norm(err_p_R)) < tol
            and float(np.linalg.norm(err_p_L)) < tol
            and ori_ok_bi
        ):
            break

        mujoco.mj_jac(m, d_ik, jacp_R, jacr_R, cur_p_R, bid_R)
        mujoco.mj_jac(m, d_ik, jacp_L, jacr_L, cur_p_L, bid_L)
        Jp_R, Jr_R = jacp_R[:, v_adrs], jacr_R[:, v_adrs]
        Jp_L, Jr_L = jacp_L[:, v_adrs], jacr_L[:, v_adrs]

        j_rows = [Jp_R, Jp_L]
        e_parts = [err_p_R, err_p_L]
        if use_so3:
            wo = float(ori_weight)
            if err_o_R is not None:
                j_rows.append(wo * Jr_R)
                e_parts.append(wo * err_o_R)
            elif upright_weight > 0.0:
                wu = float(upright_weight)
                j_rows.append(wu * (basis_R @ Jr_R))
                e_parts.append(wu * (basis_R @ err_r_R))
            if err_o_L is not None:
                j_rows.append(wo * Jr_L)
                e_parts.append(wo * err_o_L)
            elif upright_weight > 0.0:
                wu = float(upright_weight)
                j_rows.append(wu * (basis_L @ Jr_L))
                e_parts.append(wu * (basis_L @ err_r_L))
        elif upright_weight > 0.0:
            w = float(upright_weight)
            j_rows.extend([w * (basis_R @ Jr_R), w * (basis_L @ Jr_L)])
            e_parts.extend([w * (basis_R @ err_r_R), w * (basis_L @ err_r_L)])
        J = np.vstack(j_rows)
        e = np.concatenate(e_parts)

        JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        J_pinv = J.T @ np.linalg.inv(JJt)

        q_cur = np.array([d_ik.qpos[qa] for qa in q_adrs], dtype=float)
        dq_task = J_pinv @ e
        null_proj = np.eye(n_j) - J_pinv @ J
        eff_null = (0.20 * null_weight) if ori_weight >= 0.80 else null_weight
        dq_null = eff_null * (null_proj @ (NULL_WEIGHTS_BIMANUAL * (q_nat_bi - q_cur)))
        dq = dq_task + dq_null

        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.15:
            dq *= 0.15 / step_norm

        q_next = np.clip(q_cur + dq, lo, hi)
        for k, qa in enumerate(q_adrs):
            d_ik.qpos[qa] = float(q_next[k])

    mujoco.mj_kinematics(m, d_ik)
    Rh_R = d_ik.xmat[bid_R].reshape(3, 3)
    Rh_L = d_ik.xmat[bid_L].reshape(3, 3)
    cur_p_R = d_ik.xpos[bid_R] + Rh_R @ p_loc_R
    cur_p_L = d_ik.xpos[bid_L] + Rh_L @ p_loc_L
    err_R = float(np.linalg.norm(tgt_R - cur_p_R))
    err_L = float(np.linalg.norm(tgt_L - cur_p_L))
    z_cur_R = (Rh_R @ R_loc_R)[:, 2]
    tilt_deg_R = float(math.degrees(math.acos(np.clip(float(np.dot(z_cur_R, des_z_R)), -1.0, 1.0))))
    q_targets = {jn: float(d_ik.qpos[qa]) for jn, qa in zip(ik_joints, q_adrs)}
    return {
        "ok": bool(err_R < 0.15 and err_L < 0.15),
        "err_R": err_R,
        "err_L": err_L,
        "err_m": max(err_R, err_L),
        "tilt_deg": tilt_deg_R,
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
