#!/usr/bin/env python
"""sim/g1_sim.py — V2 宇树 G1 居家物理仿真器 (稳态步态 + 无撞臂零瞬移抓放 + 纯被动物理拉门)。"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import yaml

from sim.common import ASSETS, MODELS, assert_layout
from sim.ik_arm import (
    ARM_CARRY_HIGH,
    ARM_HIGH_READY,
    ARM_SIDE_LIFT,
    ARM_STAND,
    ARM_WITHDRAW,
    HAND_GRASP,
    HAND_GRASP_LEFT,
    HAND_OPEN,
    HAND_OPEN_LEFT,
    IK_JOINTS_RIGHT,
    LEFT_ARM_COUNTERBALANCE,
    LEFT_ARM_HIGH_READY,
    LEFT_ARM_SIDE_LIFT,
    LEFT_ARM_STAND,
    solve_arm_ik,
)
from sim.nav_planner import GridPlanner
from sim.video_recorder import VideoRecorder

SCENE_XML = os.path.join(MODELS, "home_kitchen.xml")
SCENE_META = os.path.join(MODELS, "home_kitchen_meta.json")
POLICY_PT = os.path.join(ASSETS, "policy/motion.pt")
POLICY_CFG = os.path.join(ASSETS, "policy/g1.yaml")
LEG_ORDER_JSON = os.path.join(ASSETS, "policy/g1_12dof_joint_order.json")


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _gravity_orientation(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat
    return np.array([
        2.0 * (-qz * qx + qw * qy),
        -2.0 * (qz * qy + qw * qx),
        1.0 - 2.0 * (qw * qw + qz * qz),
    ], dtype=np.float32)


def _yaw_from_quat(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class G1HomeSim:
    """宇树 G1 三区居家纯物理仿真控制器 (V2: 稳态步态 / 零瞬移抓放 / 被动铰链拉门)。"""

    def __init__(self, recorder: Optional[VideoRecorder] = None, torch_threads: int = 4):
        torch.set_num_threads(int(torch_threads))
        self.m = mujoco.MjModel.from_xml_path(SCENE_XML)
        self.d = mujoco.MjData(self.m)
        with open(SCENE_META, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(POLICY_CFG, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        self.cfg = {
            k: (np.array(v, dtype=np.float32) if isinstance(v, list) else v)
            for k, v in raw_cfg.items()
        }
        with open(LEG_ORDER_JSON, "r", encoding="utf-8") as f:
            self.leg_names: List[str] = json.load(f)

        self.policy = torch.jit.load(POLICY_PT)
        self.policy.eval()

        self.dt = float(self.cfg["simulation_dt"])
        self.dec = int(self.cfg["control_decimation"])
        self.m.opt.timestep = self.dt

        self.planner = GridPlanner(self.meta)
        self.recorder = recorder

        self.leg_aid: Dict[str, int] = {}
        self.leg_jadr: Dict[str, Tuple[int, int]] = {}
        for k, n in enumerate(self.leg_names):
            j = self.m.joint(n)
            self.leg_jadr[n] = (int(j.qposadr[0]), int(j.dofadr[0]))
            aid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            assert aid >= 0, f"缺少腿部执行器 {n}"
            kp, kd = float(self.cfg["kps"][k]), float(self.cfg["kds"][k])
            self.m.actuator_gainprm[aid][0] = kp
            self.m.actuator_biasprm[aid][1] = -kp
            self.m.actuator_biasprm[aid][2] = -kd
            self.leg_aid[n] = aid

        self.act_ids: Dict[str, int] = {
            mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self.m.nu)
        }

        # 缓存所有可抓物体与被动门/抽屉 body 及其子树(如 mw_door_Clear) 的 group=3 碰撞 geom 原属性
        self.body_geom_orig: Dict[str, List[Tuple[int, int, int]]] = {}
        tracked_bodies = [o["body"] for o in self.meta["objects"].values()]
        for rec in self.meta["receptacles"].values():
            if rec.get("door_body"):
                tracked_bodies.append(rec["door_body"])
        for bname in sorted(set(tracked_bodies)):
            bid = self.m.body(bname).id
            subtree_bids = {bid}
            for b in range(self.m.nbody):
                cur = b
                while cur > 0:
                    if cur == bid:
                        subtree_bids.add(b)
                        break
                    cur = int(self.m.body_parentid[cur])
            geoms = []
            for g in range(self.m.ngeom):
                if int(self.m.geom_bodyid[g]) in subtree_bids and int(self.m.geom_group[g]) == 3:
                    geoms.append((g, int(self.m.geom_contype[g]), int(self.m.geom_conaffinity[g])))
            self.body_geom_orig[bname] = geoms

        self.obs_mocap_id = int(self.m.body(self.meta["obstacle_box"]["body"]).mocapid[0])
        self.r_hand_bid = self.m.body("R_hand_base_link").id
        self.l_hand_bid = self.m.body("L_hand_base_link").id
        self.r_grasp_sid = self.m.site("right_grasp_site").id
        self.l_grasp_sid = self.m.site("left_grasp_site").id

        self.held_object: Optional[str] = None
        self.held_rel_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.sim_t: float = 0.0
        self.step_idx: int = 0
        self.action = np.zeros(12, dtype=np.float32)
        with torch.no_grad():
            if hasattr(self.policy, "hidden_state"):
                self.policy.hidden_state.zero_()
            if hasattr(self.policy, "cell_state"):
                self.policy.cell_state.zero_()
        self.cmd_smooth = np.zeros(3, dtype=np.float32)
        self.leg_tgt: Dict[str, float] = {}
        self.ctrl_state: np.ndarray = np.zeros(self.m.nu, dtype=float)

        eq_names = [o["weld"] for o in self.meta["objects"].values()]
        for rec in self.meta["receptacles"].values():
            if rec.get("openable"):
                eq_names.extend([rec["connect_R"], rec["connect_L"]])

        assert_layout(
            self.m,
            joint_names=self.leg_names + IK_JOINTS_RIGHT + [o["joint"] for o in self.meta["objects"].values()],
            body_names=["pelvis", "R_hand_base_link", "L_hand_base_link", "ObstacleBox"]
            + [o["body"] for o in self.meta["objects"].values()],
            weld_names=eq_names,
            site_names=["right_grasp_site", "right_palm_site", "left_grasp_site", "left_palm_site"],
            label="G1HomeSimV2",
        )
        self.reset()

    def attach_recorder(self, recorder: Optional[VideoRecorder]):
        self.recorder = recorder

    def _set_body_collision(self, body_name: str, enabled: bool, ignore_hand: bool = False):
        for g, ct, ca in self.body_geom_orig.get(body_name, []):
            if not enabled:
                self.m.geom_contype[g] = 0
                self.m.geom_conaffinity[g] = 0
            elif ignore_hand:
                # 仅与环境/地面/台面(c=1,a=3)碰撞，屏蔽 Inspire 手指(c=2,a=1)防卡滞
                self.m.geom_contype[g] = 4
                self.m.geom_conaffinity[g] = 1
            else:
                self.m.geom_contype[g] = ct
                self.m.geom_conaffinity[g] = ca

    def _set_obj_collision(self, obj_name: str, enabled: bool, ignore_hand: bool = False):
        self._set_body_collision(self.meta["objects"][obj_name]["body"], enabled=enabled, ignore_hand=ignore_hand)

    def _hand_body_id(self, side: str) -> int:
        return self.r_hand_bid if side == "right" else self.l_hand_bid

    def _grasp_site_id(self, side: str) -> int:
        return self.r_grasp_sid if side == "right" else self.l_grasp_sid

    def reset(self, obstacle_pos: Optional[List[float]] = None, init_held: Optional[str] = None):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        self.d.eq_active[:] = 0
        for i in range(self.m.neq):
            en = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or ""
            if not en.startswith("weld_obj_") and not en.startswith("conn_"):
                self.d.eq_active[i] = 1

        for bname in self.body_geom_orig:
            self._set_body_collision(bname, enabled=True)

        self.held_object = None
        self.held_rel_pose = None
        self.sim_t = 0.0
        self.step_idx = 0
        self.action = np.zeros(12, dtype=np.float32)
        with torch.no_grad():
            if hasattr(self.policy, "hidden_state"):
                self.policy.hidden_state.zero_()
            if hasattr(self.policy, "cell_state"):
                self.policy.cell_state.zero_()
        self.cmd_smooth = np.zeros(3, dtype=np.float32)
        self.leg_tgt = {n: float(self.cfg["default_angles"][k]) for k, n in enumerate(self.leg_names)}
        self.ctrl_state = self.d.ctrl.copy()
        self.set_obstacle(obstacle_pos)
        mujoco.mj_forward(self.m, self.d)
        px, py, _, pyaw = self.robot_pose()
        self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw)

        if init_held is not None:
            if init_held not in self.meta["objects"]:
                raise ValueError(f"未知 init_held 物体: {init_held}")
            if not self.hold_station(
                0.5, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**ARM_CARRY_HIGH, **LEFT_ARM_COUNTERBALANCE, **HAND_GRASP},
                precise=True,
            ):
                raise RuntimeError(f"init_held={init_held} 举臂姿态稳态失败")
            gpos = self.d.site_xpos[self.r_grasp_sid].copy()
            j = self.m.joint(self.meta["objects"][init_held]["joint"])
            qa, va = int(j.qposadr[0]), int(j.dofadr[0])
            self.d.qpos[qa:qa + 3] = gpos
            self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            self.d.qvel[va:va + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
            self._attach_object_weld(init_held)
            self.hold_station(0.3, hold_xy=(px, py), hold_yaw=pyaw)

    def _attach_object_weld(self, obj_name: str):
        """按手掌与物体当前真实相对位姿激活 <weld>，零瞬间吸附位移。"""
        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        obj_bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        R_h = self.d.xmat[self.r_hand_bid].reshape(3, 3)
        p_rel = R_h.T @ (self.d.xpos[obj_bid] - self.d.xpos[self.r_hand_bid])
        q_hand_neg = np.zeros(4, dtype=float)
        q_rel = np.zeros(4, dtype=float)
        mujoco.mju_negQuat(q_hand_neg, self.d.xquat[self.r_hand_bid])
        mujoco.mju_mulQuat(q_rel, q_hand_neg, self.d.xquat[obj_bid])

        self.m.eq_data[eq_id, 0:3] = np.array([0.0, 0.0, 0.0])
        self.m.eq_data[eq_id, 3:6] = p_rel
        self.m.eq_data[eq_id, 6:10] = q_rel
        self.m.eq_data[eq_id, 10] = 1.0
        self._set_obj_collision(obj_name, enabled=False)
        self.d.eq_active[eq_id] = 1
        self.held_object = obj_name
        self.held_rel_pose = (p_rel.copy(), q_rel.copy())

    def set_obstacle(self, pos: Optional[List[float]] = None):
        p = pos if pos is not None else self.meta["obstacle_box"]["default_pos"]
        self.d.mocap_pos[self.obs_mocap_id] = np.array(p, dtype=float)
        self.d.mocap_quat[self.obs_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        mujoco.mj_forward(self.m, self.d)

    def obstacle_pos(self) -> np.ndarray:
        return self.d.mocap_pos[self.obs_mocap_id].copy()

    # ------------------------------------------------------------------ 查询接口
    def robot_pose(self) -> Tuple[float, float, float, float]:
        return (
            float(self.d.qpos[0]),
            float(self.d.qpos[1]),
            float(self.d.qpos[2]),
            _yaw_from_quat(self.d.qpos[3:7]),
        )

    def is_stable(self) -> bool:
        h = float(self.d.qpos[2])
        w, x, y, z = self.d.qpos[3:7]
        roll = float(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = float(math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        return h > 0.55 and abs(roll) < 0.50 and abs(pitch) < 0.50

    def object_pos(self, obj_name: str) -> np.ndarray:
        bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        return self.d.xpos[bid].copy()

    def is_container_open(self, rec_name: str) -> Optional[bool]:
        rec = self.meta["receptacles"][rec_name]
        if not rec["openable"]:
            return None
        q = float(self.d.qpos[int(self.m.joint(rec["container_joint"]).qposadr[0])])
        open_v = float(rec["open_val"])
        closed_v = float(rec["closed_val"])
        return bool(abs(q - open_v) < 0.35 * abs(open_v - closed_v))

    def infer_object_receptacle(self, obj_name: str) -> Optional[str]:
        if self.held_object == obj_name:
            return "HeldByRobot"
        p = self.object_pos(obj_name)
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if z < 0.35:
            return "Floor"
        order = [
            "Microwave", "Fridge", "Drawer",
            "KitchenCounter", "DiningTable", "SideCabinet", "CoffeeTable", "TVStand",
        ]
        for rname in order:
            ax0, ax1, ay0, ay1, az0, az1 = self.meta["receptacles"][rname]["aabb"]
            # V2 Drawer 在东墙沿 -x 滑出，打开时下限扩展至 2.60；且 z<=0.70 避免与上方 SideCabinet 混淆
            if rname == "Drawer" and self.is_container_open("Drawer"):
                ax0 = 2.60
            z_hi = 0.70 if rname == "Drawer" else (az1 + 0.15)
            if (ax0 - 0.05) <= x <= (ax1 + 0.05) and (ay0 - 0.05) <= y <= (ay1 + 0.05) and (az0 - 0.05) <= z <= z_hi:
                return rname
        return "Floor"

    def find_free_slot(self, rec_name: str) -> Optional[List[float]]:
        slots = self.meta["receptacles"][rec_name]["placement_slots"]
        others = [
            self.object_pos(oname)[:2]
            for oname in self.meta["objects"]
            if oname != self.held_object
        ]
        px, py, _, pyaw = self.robot_pose()
        sh_xy = np.array([px + 0.10 * math.sin(pyaw), py - 0.10 * math.cos(pyaw)], dtype=float)
        free = [
            list(slot)
            for slot in slots
            if all(float(np.linalg.norm(np.array(slot[:2], dtype=float) - oxy)) > 0.15 for oxy in others)
        ]
        if not free:
            return None
        free.sort(key=lambda s: float(np.linalg.norm(np.array(s[:2], dtype=float) - sh_xy)))
        return free[0]

    # ------------------------------------------------------------------ A: 稳态步态控制
    def step_tick(self, cmd_vx: float, cmd_vy: float, cmd_vyaw: float, smooth_alpha: float = 0.38):
        """执行 1 个 50Hz (0.02s) 控制拍，速度指令经一阶低通滤波以抑制步态晃动。"""
        target = np.array([cmd_vx, cmd_vy, cmd_vyaw], dtype=np.float32)
        a = float(np.clip(smooth_alpha, 0.10, 1.0))
        self.cmd_smooth = (1.0 - a) * self.cmd_smooth + a * target

        da12 = self.cfg["default_angles"]
        for _ in range(self.dec):
            ctrl = self.ctrl_state.copy()
            for n in self.leg_names:
                ctrl[self.leg_aid[n]] = self.leg_tgt[n]
            self.d.ctrl[:] = ctrl
            mujoco.mj_step(self.m, self.d)
            self.step_idx += 1

        self.sim_t = self.step_idx * self.dt
        qj = np.array([self.d.qpos[self.leg_jadr[n][0]] for n in self.leg_names], dtype=np.float32)
        dqj = np.array([self.d.qvel[self.leg_jadr[n][1]] for n in self.leg_names], dtype=np.float32)
        obs = np.zeros(47, dtype=np.float32)
        obs[:3] = self.d.qvel[3:6] * self.cfg["ang_vel_scale"]
        obs[3:6] = _gravity_orientation(self.d.qpos[3:7])
        obs[6:9] = self.cmd_smooth * self.cfg["cmd_scale"]
        obs[9:21] = (qj - da12) * self.cfg["dof_pos_scale"]
        obs[21:33] = dqj * self.cfg["dof_vel_scale"]
        obs[33:45] = self.action
        phase = (self.sim_t % 0.8) / 0.8
        obs[45:47] = np.array([math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)], dtype=np.float32)

        with torch.no_grad():
            a = self.policy(torch.from_numpy(obs).unsqueeze(0))
        self.action = a.detach().numpy().squeeze()
        for k, n in enumerate(self.leg_names):
            self.leg_tgt[n] = float(self.action[k] * self.cfg["action_scale"] + da12[k])

        if self.recorder is not None:
            self.recorder.maybe_capture(self.d, self.sim_t)

    def hold_station(
        self,
        duration: float,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        act_goals: Optional[Dict[str, float]] = None,
        precise: bool = False,
    ) -> bool:
        """原地/协调微步保持平衡并过渡关节执行器目标；默认带死区低增益防振，precise=True 供拉门跟踪。"""
        px0, py0, _, pyaw0 = self.robot_pose()
        tx, ty = (px0, py0) if hold_xy is None else hold_xy
        tyaw = pyaw0 if hold_yaw is None else float(hold_yaw)

        start_vals: Dict[int, float] = {}
        goal_vals: Dict[int, float] = {}
        if act_goals:
            for aname, val in act_goals.items():
                aid = self.act_ids[aname]
                start_vals[aid] = float(self.ctrl_state[aid])
                goal_vals[aid] = float(val)

        n_ticks = max(1, int(round(duration / (self.dec * self.dt))))
        for i in range(n_ticks):
            alpha = (i + 1) / float(n_ticks)
            for aid, gval in goal_vals.items():
                self.ctrl_state[aid] = (1.0 - alpha) * start_vals[aid] + alpha * gval

            px, py, _, pyaw = self.robot_pose()
            dx_w, dy_w = tx - px, ty - py
            c, s = math.cos(pyaw), math.sin(pyaw)
            ex = c * dx_w + s * dy_w
            ey = -s * dx_w + c * dy_w
            eyaw = _wrap_pi(tyaw - pyaw)

            if precise:
                vx = float(np.clip(1.20 * ex, -0.30, 0.30))
                vy = float(np.clip(1.20 * ey, -0.24, 0.24))
                vyaw = float(np.clip(1.20 * eyaw, -0.50, 0.50))
            else:
                ex_eff = 0.0 if abs(ex) < 0.035 else ex
                ey_eff = 0.0 if abs(ey) < 0.035 else ey
                eyaw_eff = 0.0 if abs(eyaw) < 0.07 else eyaw
                vx = float(np.clip(0.65 * ex_eff, -0.18, 0.18))
                vy = float(np.clip(0.65 * ey_eff, -0.18, 0.18))
                vyaw = float(np.clip(0.85 * eyaw_eff, -0.35, 0.35))

            self.step_tick(vx, vy, vyaw, smooth_alpha=(0.70 if precise else 0.35))
            if not self.is_stable():
                return False
        return True

    # ------------------------------------------------------------------ 导航控制
    def walk_to_pose(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float,
        waypoints: List[Tuple[float, float]],
        timeout_s: float = 30.0,
    ) -> Tuple[bool, Optional[str], str]:
        """沿 A* 航点走至停靠位 (target_xy, target_yaw)，含退让、卡死与摔倒监测。"""
        if not waypoints:
            waypoints = [target_xy]

        px0, py0, _, pyaw0 = self.robot_pose()
        gx_f, gy_f = waypoints[-1]
        dist0 = math.hypot(gx_f - px0, gy_f - py0)
        eyaw0 = _wrap_pi(math.atan2(gy_f - py0, gx_f - px0) - pyaw0)
        if dist0 > 0.55 and abs(eyaw0) > 0.85:
            n_back = 85 if self.held_object is not None else 50
            v_back = -0.30 if self.held_object is not None else -0.28
            for _ in range(n_back):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "离开停靠位退让时摔倒"
                self.step_tick(v_back, 0.0, 0.0, smooth_alpha=0.55)
            # 退让后丢弃紧邻旧起点 (px0, py0) 的过时首航点，避免走回紧贴家具/门框的停靠位
            waypoints = list(waypoints)
            while len(waypoints) > 1 and math.hypot(waypoints[0][0] - px0, waypoints[0][1] - py0) < 0.45:
                waypoints.pop(0)

        tick_dt = self.dec * self.dt
        max_ticks = int(round(timeout_s / tick_dt))
        wp_idx = 0
        stuck_win: List[Tuple[float, float, float]] = []
        last_wp_idx = -1

        for _ in range(max_ticks):
            if not self.is_stable():
                return False, "ROBOT_FALLEN", "行进中人形机器人失稳摔倒"

            px, py, _, pyaw = self.robot_pose()
            is_final = (wp_idx == len(waypoints) - 1)
            wx, wy = waypoints[wp_idx]
            dx_w, dy_w = wx - px, wy - py
            dist = math.hypot(dx_w, dy_w)

            if not is_final and dist < 0.24:
                wp_idx += 1
                continue

            if wp_idx != last_wp_idx:
                stuck_win = []
                last_wp_idx = wp_idx

            c, s = math.cos(pyaw), math.sin(pyaw)
            ex = c * dx_w + s * dy_w
            ey = -s * dx_w + c * dy_w

            if is_final and dist <= 0.45:
                eyaw = _wrap_pi(target_yaw - pyaw)
                if dist < 0.055 and abs(eyaw) < 0.14:
                    ok = self.hold_station(0.45, hold_xy=target_xy, hold_yaw=target_yaw)
                    if not ok:
                        return False, "ROBOT_FALLEN", "停靠稳态调节时摔倒"
                    return True, None, ""
                if abs(eyaw) > 0.45:
                    vx, vy, vyaw = 0.0, 0.0, float(np.clip(1.20 * eyaw, -0.60, 0.60))
                else:
                    vx = float(np.clip(1.05 * ex, -0.28, 0.30))
                    vy = float(np.clip(1.05 * ey, -0.22, 0.22))
                    vyaw = float(np.clip(1.15 * eyaw, -0.55, 0.55))
            else:
                des_yaw = math.atan2(dy_w, dx_w) if dist > 0.25 else target_yaw
                eyaw = _wrap_pi(des_yaw - pyaw)
                if abs(eyaw) > 1.05:
                    vx = -0.10
                    vy = 0.0
                    vyaw = float(np.clip(1.25 * eyaw, -0.75, 0.75))
                else:
                    vx = float(np.clip(0.85 * ex * max(0.0, math.cos(eyaw)), -0.18, 0.40))
                    vy = float(np.clip(0.45 * ey, -0.18, 0.18))
                    vyaw = float(np.clip(1.05 * eyaw, -0.60, 0.60))

            stuck_win.append((self.sim_t, dist, abs(eyaw)))
            while stuck_win and (self.sim_t - stuck_win[0][0]) > 5.0:
                stuck_win.pop(0)

            if len(stuck_win) >= 10 and (self.sim_t - stuck_win[0][0]) >= 4.8:
                dist_progress = stuck_win[0][1] - dist
                yaw_progress = stuck_win[0][2] - abs(eyaw)
                if dist_progress < 0.08 and yaw_progress < 0.35 and dist > 0.15:
                    if self.held_object:
                        return False, "NAV_STUCK_HOLDING", f"手持 {self.held_object} 行走受阻卡死"
                    return False, "BLOCKED", "行走路径受阻卡死"

            self.step_tick(vx, vy, vyaw, smooth_alpha=0.38)

        return False, "NAV_TIMEOUT", f"导航超时 ({timeout_s:.1f}s)"

    # ------------------------------------------------------------------ 笛卡尔分段轨迹辅助
    def _move_arm_cartesian(
        self,
        waypoints: List[np.ndarray],
        step_dur: float = 0.28,
        side: str = "right",
        p_local: Optional[np.ndarray] = None,
        q_local: Optional[np.ndarray] = None,
        upright_weight: float = 0.0,
        target_z_axis: Optional[np.ndarray] = None,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        extra_goals: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, Optional[Dict], Optional[str], str]:
        """在实时物理状态上逐段求解 IK 并执行无碰避障笛卡尔轨迹。"""
        q_seed = None
        last_ik = None
        for wp in waypoints:
            ik = solve_arm_ik(
                self.m,
                self.d,
                wp,
                side=side,
                p_local_in_hand=p_local,
                q_local_in_hand=q_local,
                upright_weight=upright_weight,
                target_z_axis=target_z_axis,
                q_seed=q_seed,
            )
            last_ik = ik
            if not ik["ok"]:
                return False, ik, "OUT_OF_REACH", f"手臂分段轨迹 IK 不可达 (err={ik['err_m']:.3f}m)"
            q_seed = ik["q_targets"]
            goals = dict(ik["q_targets"])
            if extra_goals:
                goals.update(extra_goals)
            if not self.hold_station(step_dur, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=goals, precise=True):
                return False, ik, "ROBOT_FALLEN", "执行机械臂笛卡尔轨迹时失稳"
        return True, last_ik, None, ""

    def _safe_retract_to_stand(self, px: float, py: float, pyaw: float):
        self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ARM_WITHDRAW, **HAND_OPEN})
        self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ARM_STAND, **LEFT_ARM_STAND})

    def _detach_object_weld(self, obj_name: str):
        """解焊并恢复物体与手掌之间的全部物理碰撞。"""
        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        self.d.eq_active[eq_id] = 0
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        self.held_object = None
        self.held_rel_pose = None

    # ------------------------------------------------------------------ B: 无撞臂零瞬移抓放
    def execute_pickup(self, obj_name: str) -> Tuple[bool, Optional[str], str]:
        px, py, _, pyaw = self.robot_pose()
        rec_name = self.infer_object_receptacle(obj_name)
        obj_pos = self.object_pos(obj_name)
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])

        grasp_pos = obj_pos.copy()
        if bottom_off < 0.02:
            grasp_pos[2] += 0.09

        # 1. 原地张开五指 + 左臂配平；从 Microwave 深腔取物时微步对齐至 (1.04, 1.63, π/2) 确保可达并避开左侧门扇
        in_cavity = rec_name in ("Microwave", "Fridge")
        if rec_name == "Microwave":
            px, py, pyaw = 1.04, 1.63, math.pi / 2.0
        prep_dur = 0.45 if rec_name == "Microwave" else 0.25
        if not self.hold_station(
            prep_dur, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**HAND_OPEN, **LEFT_ARM_COUNTERBALANCE},
            precise=True,
        ):
            return False, "ROBOT_FALLEN", "抓取准备张指时失稳"

        if rec_name == "Microwave":
            pre_entry = grasp_pos + np.array([0.0, -0.35, 0.08], dtype=float)
            entry_pos = grasp_pos + np.array([0.0, -0.22, 0.025], dtype=float)
            traj = [pre_entry, entry_pos, grasp_pos]
        elif rec_name == "Fridge":
            entry_pos = grasp_pos + np.array([0.0, -0.24, 0.025], dtype=float)
            traj = [entry_pos, grasp_pos]
        else:
            vec_rob = np.array([px - grasp_pos[0], py - grasp_pos[1], 0.0], dtype=float)
            nv = float(np.linalg.norm(vec_rob[:2]))
            u_rob = vec_rob / nv if nv > 1e-4 else np.array([0.0, -1.0, 0.0])
            pre_over = grasp_pos + 0.28 * u_rob + np.array([0.0, 0.0, 0.22], dtype=float)
            approach_high = grasp_pos + 0.16 * u_rob + np.array([0.0, 0.0, 0.13], dtype=float)
            pre_grasp = grasp_pos + 0.14 * u_rob + np.array([0.0, 0.0, 0.01], dtype=float)
            traj = [pre_over, approach_high, pre_grasp, grasp_pos]

        # 抓取包络阶段屏蔽 Inspire 刚性手指碰撞，防 0.25kg 物体被指尖弹飞（保留物体-台面重力及手臂-家具碰撞）
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        ok, _, err_c, det = self._move_arm_cartesian(
            traj, step_dur=0.40, side="right",
            upright_weight=0.35, target_z_axis=np.array([0.0, 0.0, -1.0], dtype=float),
            hold_xy=(px, py), hold_yaw=pyaw, extra_goals=LEFT_ARM_COUNTERBALANCE,
        )
        if not ok:
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            self._safe_retract_to_stand(px, py, pyaw)
            return False, err_c, det

        # 2. 真实物理距离核验：按物体当前实时位姿核对，手掌未真实接近物体则拒绝，绝不隔空瞬吸
        live_pos = self.object_pos(obj_name).copy()
        if bottom_off < 0.02:
            live_pos[2] += 0.09
        dist_real = float(np.linalg.norm(self.d.site_xpos[self.r_grasp_sid] - live_pos))
        if dist_real > 0.155:
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            self._safe_retract_to_stand(px, py, pyaw)
            return False, "OUT_OF_REACH", f"物理手臂受阻未到达 {obj_name} (dist={dist_real:.3f}m > 0.155m)"

        # 3. 五指包络并按当前真实相对位姿激活 <weld> (零瞬移)
        if not self.hold_station(0.42, hold_xy=(px, py), hold_yaw=pyaw, act_goals=HAND_GRASP, precise=True):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            self._safe_retract_to_stand(px, py, pyaw)
            return False, "ROBOT_FALLEN", "五指合拢时失稳"

        self._attach_object_weld(obj_name)

        # 4. 逆序高位安全撤出后再收至 ARM_CARRY_HIGH（微波炉拔出阶段同步后撤至 (1.08, 1.45) 避让左侧门扇）
        ret_xy = (1.08, 1.45) if rec_name == "Microwave" else (px, py)
        if in_cavity:
            pull_out = [
                grasp_pos + np.array([0.0, -0.14, 0.02], dtype=float),
                grasp_pos + np.array([0.0, -0.25, 0.04], dtype=float),
            ]
        else:
            pull_out = [grasp_pos + np.array([0.0, 0.0, 0.16], dtype=float)]
        ok, _, err_c, det = self._move_arm_cartesian(
            pull_out, step_dur=0.30, side="right",
            p_local=self.held_rel_pose[0], q_local=self.held_rel_pose[1], upright_weight=0.35,
            hold_xy=ret_xy, hold_yaw=pyaw,
        )
        if not ok:
            self._detach_object_weld(obj_name)
            self._safe_retract_to_stand(ret_xy[0], ret_xy[1], pyaw)
            return False, err_c, det

        if not self.hold_station(
            0.55 if rec_name == "Microwave" else 0.50,
            hold_xy=ret_xy, hold_yaw=pyaw,
            act_goals={**ARM_CARRY_HIGH, **LEFT_ARM_COUNTERBALANCE},
            precise=(rec_name == "Microwave"),
        ):
            self._detach_object_weld(obj_name)
            self._safe_retract_to_stand(ret_xy[0], ret_xy[1], pyaw)
            return False, "ROBOT_FALLEN", "收回高位携带姿态时失稳"
        return True, None, ""

    def execute_put_down(
        self,
        slot_pos: List[float],
        obj_name: str,
        rec_name: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        px, py, _, pyaw = self.robot_pose()
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])
        place_center = np.array([slot_pos[0], slot_pos[1], slot_pos[2] + bottom_off], dtype=float)
        surface_z = (
            float(self.meta["receptacles"][rec_name]["surface_z"])
            if (rec_name and rec_name in self.meta["receptacles"])
            else (float(slot_pos[2]) - 0.002)
        )

        if self.held_rel_pose is not None:
            p_rel, q_rel = self.held_rel_pose
        else:
            p_rel = np.array([-0.045, -0.125, 0.0], dtype=float)
            q_rel = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        # 1. 直接从高位携带姿 ARM_CARRY_HIGH 经 5-DoF 物体坐标系竖直轨迹送达槽位上方 1.5cm（避免外展摆甩）
        in_cavity = rec_name in ("Microwave", "Fridge")
        is_low_drawer = (rec_name == "Drawer") or (surface_z < 0.60)
        vec_to_rob = np.array([px - place_center[0], py - place_center[1], 0.0], dtype=float)
        nv = float(np.linalg.norm(vec_to_rob[:2]))
        u_rob = vec_to_rob / nv if nv > 1e-4 else np.array([0.0, -1.0, 0.0])

        if in_cavity:
            entry_pos = place_center + np.array([0.0, -0.24, 0.035], dtype=float)
            place_pos = place_center + np.array([0.0, 0.0, 0.016], dtype=float)
            traj = [entry_pos, place_pos]
            retract_wp = [entry_pos]
            upright_w = 0.55
        elif is_low_drawer:
            hover_pos = place_center + np.array([0.0, 0.0, 0.12], dtype=float)
            place_pos = place_center + np.array([0.0, 0.0, 0.030], dtype=float)
            traj = [hover_pos, place_pos]
            retract_wp = [place_center + np.array([0.0, 0.0, 0.14], dtype=float)]
            upright_w = 0.05
        else:
            hover_pos = place_center + np.array([0.0, 0.0, 0.14], dtype=float)
            mid_1 = place_center + np.array([0.0, 0.0, 0.06], dtype=float)
            place_pos = place_center + np.array([0.0, 0.0, 0.015], dtype=float)
            traj = [hover_pos, mid_1, place_pos]
            retract_wp = [place_pos + 0.15 * u_rob + np.array([0.0, 0.0, 0.07], dtype=float)]
            upright_w = 0.55

        ok, _, err_c, det = self._move_arm_cartesian(
            traj, step_dur=0.45, side="right",
            p_local=p_rel, q_local=q_rel, upright_weight=upright_w,
            hold_xy=(px, py), hold_yaw=pyaw, extra_goals=LEFT_ARM_COUNTERBALANCE,
        )
        if not ok:
            self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ARM_CARRY_HIGH)
            return False, err_c, det

        # 释放前短暂停稳消除横向残余惯性，再核验离地净空 (>= 6mm)
        self.hold_station(0.22, hold_xy=(px, py), hold_yaw=pyaw, precise=True)
        obj_bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        cur_p = self.d.xpos[obj_bid].copy()
        clr = float(cur_p[2] - bottom_off - surface_z)
        if clr < 0.006:
            fix_pos = np.array([cur_p[0], cur_p[1], surface_z + bottom_off + 0.016], dtype=float)
            self._move_arm_cartesian(
                [fix_pos], step_dur=0.28, side="right",
                p_local=p_rel, q_local=q_rel, upright_weight=upright_w,
                hold_xy=(px, py), hold_yaw=pyaw,
            )

        # 3. 彻底零瞬移释放：严禁写 d.qpos，仅解焊并清零残余约束数值速度，完全靠重力自然落地
        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        j = self.m.joint(self.meta["objects"][obj_name]["joint"])
        va = int(j.dofadr[0])
        self.d.eq_active[eq_id] = 0
        self.d.qvel[va:va + 6] = 0.0
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        self.held_object = None
        self.held_rel_pose = None

        if not self.hold_station(0.45, hold_xy=(px, py), hold_yaw=pyaw, act_goals=HAND_OPEN, precise=True):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "松手张指时失稳"

        # 4. 先向机器人方向安全撤回并折叠离台 (ARM_WITHDRAW)，收至默认站姿后再恢复手-物全碰撞
        self._move_arm_cartesian(
            retract_wp, step_dur=0.35, side="right",
            hold_xy=(px, py), hold_yaw=pyaw,
        )
        if not self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ARM_WITHDRAW):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "撤臂离台折叠时失稳"
        if not self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ARM_STAND, **LEFT_ARM_STAND}):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "收回默认站姿时失稳"
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        self.hold_station(0.25, hold_xy=(px, py), hold_yaw=pyaw)
        return True, None, ""

    def execute_drop(self) -> Tuple[bool, Optional[str], str]:
        """先退离台面边缘 ~20cm 再降低手臂靠重力自然放落地面 (同样零 qpos 瞬移)。"""
        obj_name = self.held_object
        assert obj_name is not None
        for _ in range(45):
            if not self.is_stable():
                return False, "ROBOT_FALLEN", "原地放下前退离台面时失稳"
            self.step_tick(-0.28, 0.0, 0.0, smooth_alpha=0.55)

        px, py, _, pyaw = self.robot_pose()
        p_rel, q_rel = self.held_rel_pose or (np.array([-0.045, -0.125, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
        fx, fy = math.cos(pyaw), math.sin(pyaw)
        rx, ry = math.sin(pyaw), -math.cos(pyaw)
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])
        drop_tgt = np.array([px + 0.25 * fx + 0.16 * rx, py + 0.25 * fy + 0.16 * ry, max(0.56, bottom_off + 0.45)])
        self._move_arm_cartesian(
            [drop_tgt], step_dur=0.40, side="right",
            p_local=p_rel, q_local=q_rel, upright_weight=0.35,
            hold_xy=(px, py), hold_yaw=pyaw,
        )

        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        j = self.m.joint(self.meta["objects"][obj_name]["joint"])
        va = int(j.dofadr[0])
        self.d.eq_active[eq_id] = 0
        self.d.qvel[va:va + 6] = 0.0
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        self.held_object = None
        self.held_rel_pose = None

        if not self.hold_station(0.55, hold_xy=(px, py), hold_yaw=pyaw, act_goals=HAND_OPEN, precise=True):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "原地放下松手时失稳"
        if not self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ARM_WITHDRAW):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "原地放下撤臂时失稳"
        if not self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ARM_STAND, **LEFT_ARM_STAND}):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "原地放下收臂时失稳"
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        self.hold_station(0.25, hold_xy=(px, py), hold_yaw=pyaw)
        return True, None, ""

    # ------------------------------------------------------------------ C: 纯被动物理拉门 / 拉抽屉
    def _hand_anchor_local(self, side: str) -> np.ndarray:
        """动态读取 grasp_site 在对应手掌连杆局部坐标系下的位置。"""
        hb = self._hand_body_id(side)
        gs = self._grasp_site_id(side)
        Rm = self.d.xmat[hb].reshape(3, 3)
        return Rm.T @ (self.d.site_xpos[gs] - self.d.xpos[hb])

    def _attach_handle_connect(self, conn_name: str, door_body: str, side: str) -> int:
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, conn_name)
        b2 = self.m.body(door_body).id
        p_grasp = self.d.site_xpos[self._grasp_site_id(side)].copy()
        R2 = self.d.xmat[b2].reshape(3, 3)
        p2_loc = R2.T @ (p_grasp - self.d.xpos[b2])
        self.m.eq_data[cid, 0:3] = self._hand_anchor_local(side)
        self.m.eq_data[cid, 3:6] = p2_loc
        self.d.eq_active[cid] = 1
        return cid

    def _set_door_pull_collision(self, rec_name: str, door_body: str, restore: bool):
        """物理拉推门/抽屉期间清除手腕/肘部与门扇自身的卡滞碰撞，同时保留抽屉内胆承载物理碰撞。"""
        if restore:
            self._set_body_collision(door_body, enabled=True, ignore_hand=False)
            return
        if rec_name == "Drawer":
            for gname in ("drw_front_col", "drw_handle_col"):
                gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self.m.geom_contype[gid] = 0
                    self.m.geom_conaffinity[gid] = 0
        else:
            self._set_body_collision(door_body, enabled=False)

    def execute_container(self, rec_name: str, open_it: bool = True) -> Tuple[bool, Optional[str], str]:
        """用物理五指抓住被动门/抽屉把手，全身协同拉动开启或推回闭合（无门电机）。"""
        rec = self.meta["receptacles"][rec_name]
        j_id = self.m.joint(rec["container_joint"]).id
        q_adr = int(self.m.jnt_qposadr[j_id])
        door_body = rec["door_body"]
        h_gid = self.m.geom(rec["handle_geom"]).id

        # 右手空则用右手，右手已持物则保持右手 ARM_CARRY_HIGH 并用左手物理抓门！
        side = "left" if self.held_object is not None else "right"
        hand_open = HAND_OPEN if side == "right" else HAND_OPEN_LEFT
        hand_grasp = HAND_GRASP if side == "right" else HAND_GRASP_LEFT
        arm_high = ARM_HIGH_READY if side == "right" else LEFT_ARM_HIGH_READY
        arm_stand = ARM_STAND if side == "right" else LEFT_ARM_STAND
        conn_name = rec["connect_R"] if side == "right" else rec["connect_L"]

        # 关门前若处于大角度外摆态（如 Fridge 门开到 2.1 rad），先走近东侧门扇起始位便于抓把手；
        # 若右手正持物，经南侧清障航点绕至门东侧 (2.94, 1.20, yaw=1.40) 使左手直接抓把手且右手持物远离门扫掠区
        if rec_name == "Fridge" and not open_it:
            q_now = float(self.d.qpos[q_adr])
            if q_now > 0.8:
                if self.held_object is not None:
                    ok_pre, err_c, det = self.walk_to_pose(
                        (2.94, 1.20), 1.40,
                        [(2.45, 1.05), (2.94, 1.05), (2.94, 1.20)],
                        timeout_s=12.0,
                    )
                else:
                    ok_pre, err_c, det = self.walk_to_pose((2.74, 1.28), 0.78, [(2.74, 1.28)], timeout_s=8.0)
                if not ok_pre:
                    return False, err_c, det
        elif rec_name == "Drawer" and open_it:
            cx0, cy0, _, _ = self.robot_pose()
            dx0, dy0 = float(rec["dock_pose"][0]), float(rec["dock_pose"][1])
            if math.hypot(cx0 - dx0, cy0 - dy0) > 0.15:
                ok_pre, err_c, det = self.walk_to_pose((dx0, dy0), float(rec["dock_pose"][2]), [(dx0, dy0)], timeout_s=6.0)
                if not ok_pre:
                    return False, err_c, det
        elif rec_name == "Microwave" and not open_it:
            q_now = float(self.d.qpos[q_adr])
            if q_now < -0.5:
                ok_pre, err_c, det = self.walk_to_pose((0.78, 1.32), math.pi / 2.0, [(0.78, 1.32)], timeout_s=6.0)
                if not ok_pre:
                    return False, err_c, det

        px, py, _, pyaw = self.robot_pose()
        # 仅锁定非操作臂关节，过滤 waist_* 避免覆盖活动臂 IK 解算出的腰部姿态
        raw_other = ARM_CARRY_HIGH if self.held_object else LEFT_ARM_COUNTERBALANCE
        other_arm = {k: v for k, v in raw_other.items() if not k.startswith("waist_")}

        # 1. 计算把手坐标；Microwave 先在前上方 pre_h 抬手越过 KitchenCounter 边沿，再平伸至把手
        h_pos = self.d.geom_xpos[h_gid].copy()
        if rec_name == "Fridge":
            h_pos[2] = 1.00
        elif rec_name == "Microwave":
            h_pos[2] = max(0.88, float(h_pos[2]))

        if rec_name == "Microwave":
            pre_h = h_pos + np.array([0.0, -0.18, 0.08], dtype=float)
            reach_traj = [pre_h, h_pos]
        else:
            reach_traj = [h_pos]
        self._set_door_pull_collision(rec_name, door_body, restore=False)
        ok, _, err_c, det = self._move_arm_cartesian(
            reach_traj, step_dur=0.45, side=side,
            hold_xy=(px, py), hold_yaw=pyaw, extra_goals={**other_arm, **hand_open},
        )
        if not ok:
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_arm, **arm_stand, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0})
            return False, err_c, det

        dist_h = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(side)] - h_pos))
        if dist_h > 0.145:
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_arm, **arm_stand, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0})
            return False, "OUT_OF_REACH", f"物理手臂未触及 {rec_name} 把手 (dist={dist_h:.3f}m)"

        if not self.hold_station(0.26, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_arm, **hand_grasp}, precise=True):
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            return False, "ROBOT_FALLEN", "握住容器把手时失稳"

        # 2. 激活把手局部 <connect> 并沿纯被动铰链/滑轨轨迹全身协调拉动
        cid = self._attach_handle_connect(conn_name, door_body, side)
        q_cur = float(self.d.qpos[q_adr])
        q_seed = None

        try:
            if rec_name == "Drawer":
                q_goal = 0.32 if open_it else -0.01
                n_sub = 16
                gs0 = self.d.site_xpos[self._grasp_site_id(side)].copy()
                bx0 = px - (0.12 if open_it else -0.06)
                bx1 = 2.08 if open_it else 2.75
                for k in range(1, n_sub + 1):
                    frac = k / float(n_sub)
                    qk = (1.0 - frac) * q_cur + frac * q_goal
                    dq = qk - q_cur
                    tgt = gs0 + np.array([-dq, 0.0, 0.0], dtype=float)
                    bx = (1.0 - frac) * bx0 + frac * bx1
                    ik_k = solve_arm_ik(self.m, self.d, tgt, side=side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.25, hold_xy=(bx, py), hold_yaw=0.0, act_goals=goals, precise=True):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推抽屉时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live >= 0.27) or ((not open_it) and q_live <= 0.04):
                        break

            elif rec_name == "Microwave":
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(side)].copy()
                r_vec = gs0[:2] - anc[:2]
                th_goal = -1.48 if open_it else 0.05
                n_sub = 20
                rx0, ry0, _, _ = self.robot_pose()
                for k in range(1, n_sub + 1):
                    frac = k / float(n_sub)
                    th_k = (1.0 - frac) * q_cur + frac * th_goal
                    dth = th_k - q_cur
                    ct, st = math.cos(dth), math.sin(dth)
                    hx = anc[0] + ct * r_vec[0] - st * r_vec[1]
                    hy = anc[1] + st * r_vec[0] + ct * r_vec[1]
                    if open_it:
                        bx = rx0 - 0.15 * frac
                        by = ry0 - 0.28 * frac
                        byaw = math.pi / 2.0 - 0.35 * frac
                    else:
                        bx = (1.0 - frac) * rx0 + frac * 1.05
                        by = (1.0 - frac) * ry0 + frac * 1.58
                        byaw = math.pi / 2.0
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.25, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推微波炉门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live <= -1.20) or ((not open_it) and q_live >= -0.10):
                        break

            else:  # Fridge: 全身协调大角度弧线拉/推被动门
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(side)].copy()
                r_vec = gs0[:2] - anc[:2]
                th_goal = 2.18 if open_it else -0.02
                n_sub = 20
                rx0, ry0, _, ryaw0 = self.robot_pose()
                for k in range(1, n_sub + 1):
                    frac = k / float(n_sub)
                    th_k = (1.0 - frac) * q_cur + frac * th_goal
                    dth = th_k - q_cur
                    ct, st = math.cos(dth), math.sin(dth)
                    hx = anc[0] + ct * r_vec[0] - st * r_vec[1]
                    hy = anc[1] + st * r_vec[0] + ct * r_vec[1]
                    if open_it:
                        bx = 2.28 + 0.56 * (frac ** 1.15)
                        by = 1.45 - 0.37 * math.sin(math.pi * 0.72 * frac)
                        byaw = math.pi / 2.0 - 0.55 * frac
                    else:
                        bx = (1.0 - frac) * rx0 + frac * 2.28
                        by = (1.0 - frac) * ry0 + frac * 1.45 - 0.10 * math.sin(math.pi * frac)
                        byaw = (1.0 - frac) * ryaw0 + frac * (math.pi / 2.0)
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.26, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推冰箱门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live >= 1.95) or ((not open_it) and q_live <= 0.12):
                        break
        finally:
            self.d.eq_active[cid] = 0

        # 3. 松开把手后直接收回站姿 (不外展撞门), 再恢复门碰撞并 A* 避门归位
        cx, cy, _, cyaw = self.robot_pose()
        self.hold_station(0.28, hold_xy=(cx, cy), hold_yaw=cyaw, act_goals={**other_arm, **hand_open}, precise=True)
        retract_final = {**other_arm, **arm_stand, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0}
        self.hold_station(0.38, hold_xy=(cx, cy), hold_yaw=cyaw, act_goals=retract_final)
        self._set_door_pull_collision(rec_name, door_body, restore=True)

        if open_it or self.held_object is None:
            target_dock = rec["open_dock_pose"] if open_it else rec["dock_pose"]
            dx_d, dy_d, dyaw_d = float(target_dock[0]), float(target_dock[1]), float(target_dock[2])
            if math.hypot(cx - dx_d, cy - dy_d) > 0.12 or abs(_wrap_pi(cyaw - dyaw_d)) > 0.25:
                wps = self.planner.plan(
                    (cx, cy),
                    (dx_d, dy_d),
                    obstacle_pos=self.obstacle_pos(),
                    fridge_open=bool(self.is_container_open("Fridge")),
                    mw_open=bool(self.is_container_open("Microwave")),
                    drawer_open=bool(self.is_container_open("Drawer")),
                ) or [(dx_d, dy_d)]
                ok_back, err_c, det = self.walk_to_pose((dx_d, dy_d), dyaw_d, wps, timeout_s=10.0)
                if not ok_back:
                    return False, err_c, det

        if self.is_container_open(rec_name) != open_it:
            return False, "DOOR_NOT_REACHED", f"物理拉推后 '{rec_name}' 门角未达到{'开启' if open_it else '关闭'}阈值"
        return True, None, ""
