#!/usr/bin/env python
"""sim/g1_sim.py — 宇树 G1 Inspire 五指人形仿真器封装 (真实 motion.pt 步态 + IK + weld 附着)。"""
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
from sim.ik_arm import ARM_CARRY, ARM_STAND, HAND_GRASP, HAND_OPEN, IK_JOINTS, solve_right_arm_ik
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
    """宇树 G1 居家厨房纯仿真环境控制器。"""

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

        # 校验关键元素并建立按名索引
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
        self.obj_geom_orig: Dict[str, List[Tuple[int, int, int]]] = {}
        for oname, oinfo in self.meta["objects"].items():
            bid = self.m.body(oinfo["body"]).id
            geoms = []
            for g in range(self.m.ngeom):
                if int(self.m.geom_bodyid[g]) == bid and int(self.m.geom_group[g]) == 3:
                    geoms.append((g, int(self.m.geom_contype[g]), int(self.m.geom_conaffinity[g])))
            self.obj_geom_orig[oname] = geoms

        self.obs_mocap_id = int(self.m.body(self.meta["obstacle_box"]["body"]).mocapid[0])
        self.r_hand_bid = self.m.body("R_hand_base_link").id

        self.held_object: Optional[str] = None
        self.sim_t: float = 0.0
        self.step_idx: int = 0
        self.action = np.zeros(12, dtype=np.float32)
        self.leg_tgt: Dict[str, float] = {}
        self.ctrl_state: np.ndarray = np.zeros(self.m.nu, dtype=float)

        assert_layout(
            self.m,
            joint_names=self.leg_names + IK_JOINTS + [o["joint"] for o in self.meta["objects"].values()],
            body_names=["pelvis", "R_hand_base_link", "ObstacleBox"] + [o["body"] for o in self.meta["objects"].values()],
            weld_names=[o["weld"] for o in self.meta["objects"].values()],
            site_names=["right_grasp_site", "right_palm_site"],
            label="G1HomeSim",
        )
        self.reset()

    def attach_recorder(self, recorder: Optional[VideoRecorder]):
        self.recorder = recorder

    def reset(self, obstacle_pos: Optional[List[float]] = None, init_held: Optional[str] = None):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        self.d.eq_active[:] = 0
        # 保留 12 个 Inspire mimic 约束 (在 scene XML 中位于前面; weld_obj_* 保持 0)
        for i in range(self.m.neq):
            en = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or ""
            if not en.startswith("weld_obj_"):
                self.d.eq_active[i] = 1

        for oname in self.meta["objects"]:
            self._set_obj_collision(oname, enabled=True)

        self.held_object = None
        self.sim_t = 0.0
        self.step_idx = 0
        self.action = np.zeros(12, dtype=np.float32)
        self.leg_tgt = {n: float(self.cfg["default_angles"][k]) for k, n in enumerate(self.leg_names)}
        self.ctrl_state = self.d.ctrl.copy()
        self.set_obstacle(obstacle_pos)
        mujoco.mj_forward(self.m, self.d)
        px, py, _, pyaw = self.robot_pose()
        self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw)

        if init_held is not None:
            if init_held not in self.meta["objects"]:
                raise ValueError(f"未知 init_held 物体: {init_held}")
            if not self.hold_station(0.5, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ARM_CARRY, **HAND_GRASP}):
                raise RuntimeError(f"init_held={init_held} 举臂姿态稳态失败")
            grasp_sid = self.m.site("right_grasp_site").id
            gpos = self.d.site_xpos[grasp_sid].copy()
            j = self.m.joint(self.meta["objects"][init_held]["joint"])
            qa, va = int(j.qposadr[0]), int(j.dofadr[0])
            self.d.qpos[qa:qa + 3] = gpos
            self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            self.d.qvel[va:va + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)

            eq_name = self.meta["objects"][init_held]["weld"]
            eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
            obj_bid = self.m.body(self.meta["objects"][init_held]["body"]).id
            q_hand_neg = np.zeros(4, dtype=float)
            q_rel = np.zeros(4, dtype=float)
            mujoco.mju_negQuat(q_hand_neg, self.d.xquat[self.r_hand_bid])
            mujoco.mju_mulQuat(q_rel, q_hand_neg, self.d.xquat[obj_bid])

            self.m.eq_data[eq_id, 0:3] = np.array([0.0, 0.0, 0.0])
            self.m.eq_data[eq_id, 3:6] = np.array([-0.045, -0.125, 0.0])
            self.m.eq_data[eq_id, 6:10] = q_rel
            self.m.eq_data[eq_id, 10] = 1.0
            self._set_obj_collision(init_held, enabled=False)
            self.d.eq_active[eq_id] = 1
            self.held_object = init_held
            self.hold_station(0.3, hold_xy=(px, py), hold_yaw=pyaw)

    def set_obstacle(self, pos: Optional[List[float]] = None):
        p = pos if pos is not None else self.meta["obstacle_box"]["default_pos"]
        self.d.mocap_pos[self.obs_mocap_id] = np.array(p, dtype=float)
        self.d.mocap_quat[self.obs_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        mujoco.mj_forward(self.m, self.d)

    def obstacle_pos(self) -> np.ndarray:
        return self.d.mocap_pos[self.obs_mocap_id].copy()

    def _set_obj_collision(self, obj_name: str, enabled: bool, ignore_hand: bool = False):
        for g, ct, ca in self.obj_geom_orig[obj_name]:
            if not enabled:
                self.m.geom_contype[g] = 0
                self.m.geom_conaffinity[g] = 0
            elif ignore_hand:
                # 仅与家具/地面(c=1,a=3)碰撞，忽略 Inspire 手指(c=2,a=1)
                self.m.geom_contype[g] = 4
                self.m.geom_conaffinity[g] = 1
            else:
                self.m.geom_contype[g] = ct
                self.m.geom_conaffinity[g] = ca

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
        # 先查带门/抽屉的内部容器，再查外框台面
        order = ["Microwave", "Fridge", "Drawer", "KitchenCounter", "DiningTable", "SideCabinet"]
        for rname in order:
            ax0, ax1, ay0, ay1, az0, az1 = self.meta["receptacles"][rname]["aabb"]
            # Drawer 滑出时 x 上限扩展到 -1.25；且 Drawer 位于 SideCabinet 台面(z=0.75)之下，严禁 z 上界越过 0.70 误判台面物品
            if rname == "Drawer" and self.is_container_open("Drawer"):
                ax1 = -1.25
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

    # ------------------------------------------------------------------ 底层步态执行
    def step_tick(self, cmd_vx: float, cmd_vy: float, cmd_vyaw: float):
        """执行 1 个 50Hz (dec=10 * 0.002s = 0.02s) 控制拍。"""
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
        obs[6:9] = np.array([cmd_vx, cmd_vy, cmd_vyaw], dtype=np.float32) * self.cfg["cmd_scale"]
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
    ) -> bool:
        """站立原地微调平衡，同时在 duration 秒内线性平滑过渡指定的执行器目标。"""
        px0, py0, _, pyaw0 = self.robot_pose()
        tx, ty = (px0, py0) if hold_xy is None else hold_xy
        tyaw = pyaw0 if hold_yaw is None else float(hold_yaw)

        start_vals = {}
        goal_vals = {}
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
            vx = float(np.clip(1.4 * ex, -0.28, 0.28))
            vy = float(np.clip(1.4 * ey, -0.28, 0.28))
            vyaw = float(np.clip(1.4 * eyaw, -0.55, 0.55))
            self.step_tick(vx, vy, vyaw)
            if not self.is_stable():
                return False
        return True

    # ------------------------------------------------------------------ 导航原语
    def walk_to_pose(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float,
        waypoints: List[Tuple[float, float]],
        timeout_s: float = 22.0,
    ) -> Tuple[bool, Optional[str], str]:
        """沿 A* 航点走至停靠位 (target_xy, target_yaw)，含卡死与摔倒监测。"""
        if not waypoints:
            waypoints = [target_xy]

        px0, py0, _, pyaw0 = self.robot_pose()
        gx_f, gy_f = waypoints[-1]
        dist0 = math.hypot(gx_f - px0, gy_f - py0)
        eyaw0 = _wrap_pi(math.atan2(gy_f - py0, gx_f - px0) - pyaw0)
        if dist0 > 0.55 and abs(eyaw0) > 0.85:
            # 大角度转向离开家具前先直退 ~20cm，确保 ARM_CARRY 手臂不刮擦柜门/台面
            for _ in range(40):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "离开停靠位退让时摔倒"
                self.step_tick(-0.25, 0.0, 0.0)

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

            if not is_final and dist < 0.22:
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
                    ok = self.hold_station(0.5, hold_xy=target_xy, hold_yaw=target_yaw)
                    if not ok:
                        return False, "ROBOT_FALLEN", "停靠稳态调节时摔倒"
                    return True, None, ""
                vx = float(np.clip(1.10 * ex, -0.30, 0.35))
                vy = float(np.clip(1.10 * ey, -0.25, 0.25))
                vyaw = float(np.clip(1.25 * eyaw, -0.60, 0.60))
            else:
                des_yaw = math.atan2(dy_w, dx_w) if dist > 0.25 else target_yaw
                eyaw = _wrap_pi(des_yaw - pyaw)
                if abs(eyaw) > 0.65:
                    vx = -0.14
                    vy = 0.0
                    vyaw = float(np.clip(1.4 * eyaw, -0.85, 0.85))
                else:
                    vx = float(np.clip(0.65 * ex, -0.25, 0.42))
                    vy = float(np.clip(0.55 * ey, -0.22, 0.22))
                    vyaw = float(np.clip(1.0 * eyaw, -0.55, 0.55))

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

            self.step_tick(vx, vy, vyaw)

        return False, "NAV_TIMEOUT", f"导航超时 ({timeout_s:.1f}s)"

    # ------------------------------------------------------------------ 抓取 / 放置 / 丢弃 / 开关容器
    def execute_pickup(self, obj_name: str) -> Tuple[bool, Optional[str], str]:
        px, py, _, pyaw = self.robot_pose()
        obj_pos = self.object_pos(obj_name)
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])

        # 局部原点在底部的物体 (如 Kettle bottom_offset=0.001) 将抓取点抬至壶体中部
        grasp_pos = obj_pos.copy()
        if bottom_off < 0.02:
            grasp_pos[2] += 0.09

        vec_xy = np.array([px - grasp_pos[0], py - grasp_pos[1], 0.0], dtype=float)
        nxy = float(np.linalg.norm(vec_xy[:2]))
        u_xy = vec_xy / nxy if nxy > 1e-4 else np.array([0.0, -1.0, 0.0])
        pre_pos = grasp_pos + 0.12 * u_xy + np.array([0.0, 0.0, 0.08])

        ik_pre = solve_right_arm_ik(self.m, self.d, pre_pos)
        ik_grasp = solve_right_arm_ik(self.m, self.d, grasp_pos)
        if not ik_grasp["ok"]:
            return False, "OUT_OF_REACH", f"右臂 IK 够取 {obj_name} 不可达 (err={ik_grasp['err_m']:.3f}m)"

        # 1. 张开五指伸至预备点 -> 2. 贴近物体 -> 3. 五指合拢包络
        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**ik_pre["q_targets"], **HAND_OPEN}):
            return False, "ROBOT_FALLEN", "伸臂接近物体时失稳"
        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ik_grasp["q_targets"]):
            return False, "ROBOT_FALLEN", "抓取对准时失稳"
        if not self.hold_station(0.5, hold_xy=(px, py), hold_yaw=pyaw, act_goals=HAND_GRASP):
            return False, "ROBOT_FALLEN", "五指合拢时失稳"

        # 4. 激活 weld 附着 (设置物体于 R_hand_base_link 掌笼内位姿并禁用物体碰撞防振)
        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        obj_bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        q_hand_neg = np.zeros(4, dtype=float)
        q_rel = np.zeros(4, dtype=float)
        mujoco.mju_negQuat(q_hand_neg, self.d.xquat[self.r_hand_bid])
        mujoco.mju_mulQuat(q_rel, q_hand_neg, self.d.xquat[obj_bid])

        self.m.eq_data[eq_id, 0:3] = np.array([0.0, 0.0, 0.0])
        self.m.eq_data[eq_id, 3:6] = np.array([-0.045, -0.125, 0.0])
        self.m.eq_data[eq_id, 6:10] = q_rel
        self.m.eq_data[eq_id, 10] = 1.0
        self._set_obj_collision(obj_name, enabled=False)
        self.d.eq_active[eq_id] = 1
        self.held_object = obj_name

        # 5. 垂直抬升后收回自然携带位 ARM_CARRY (腰回中位以利稳定行走)
        lift_pos = pre_pos + np.array([0.0, 0.0, 0.10])
        ik_lift = solve_right_arm_ik(self.m, self.d, lift_pos)
        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ik_lift["q_targets"]):
            return False, "ROBOT_FALLEN", "抬起物体时失稳"
        if not self.hold_station(0.7, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ARM_CARRY):
            return False, "ROBOT_FALLEN", "收回携带姿态时失稳"
        return True, None, ""

    def execute_put_down(self, slot_pos: List[float], obj_name: str) -> Tuple[bool, Optional[str], str]:
        px, py, _, pyaw = self.robot_pose()
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])
        place_center = np.array([slot_pos[0], slot_pos[1], slot_pos[2] + bottom_off], dtype=float)
        hover_pos = place_center + np.array([0.0, 0.0, 0.11])
        place_pos = place_center + np.array([0.0, 0.0, 0.015])

        ik_hover = solve_right_arm_ik(self.m, self.d, hover_pos)
        ik_place = solve_right_arm_ik(self.m, self.d, place_pos)
        if not ik_place["ok"]:
            return False, "OUT_OF_REACH", f"右臂 IK 放置到槽位不可达 (err={ik_place['err_m']:.3f}m)"

        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ik_hover["q_targets"]):
            return False, "ROBOT_FALLEN", "移向放置上方时失稳"
        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ik_place["q_targets"]):
            return False, "ROBOT_FALLEN", "下降放置时失稳"

        # 解焊、直立放置到槽位、恢复碰撞、张开五指
        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        self.d.eq_active[eq_id] = 0

        j = self.m.joint(self.meta["objects"][obj_name]["joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        self.d.qpos[qa:qa + 3] = np.array([place_center[0], place_center[1], place_center[2] + 0.004])
        self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        self.held_object = None

        if not self.hold_station(0.4, hold_xy=(px, py), hold_yaw=pyaw, act_goals=HAND_OPEN):
            self._set_obj_collision(obj_name, enabled=True)
            return False, "ROBOT_FALLEN", "松手张指时失稳"

        vec_xy = np.array([px - place_pos[0], py - place_pos[1], 0.0], dtype=float)
        nxy = float(np.linalg.norm(vec_xy[:2]))
        u_xy = vec_xy / nxy if nxy > 1e-4 else np.array([0.0, -1.0, 0.0])
        pullback_pos = place_pos + 0.15 * u_xy + np.array([0.0, 0.0, 0.04])
        ik_pull = solve_right_arm_ik(self.m, self.d, pullback_pos)
        pull_targets = ik_pull["q_targets"] if ik_pull["ok"] else ik_hover["q_targets"]
        if not self.hold_station(0.5, hold_xy=(px, py), hold_yaw=pyaw, act_goals=pull_targets):
            self._set_obj_collision(obj_name, enabled=True)
            return False, "ROBOT_FALLEN", "放置后水平撤臂时失稳"
        self._set_obj_collision(obj_name, enabled=True)
        if not self.hold_station(0.6, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ARM_STAND):
            return False, "ROBOT_FALLEN", "收回默认站姿时失稳"
        return True, None, ""

    def execute_drop(self) -> Tuple[bool, Optional[str], str]:
        obj_name = self.held_object
        assert obj_name is not None
        px, py, _, pyaw = self.robot_pose()
        bottom_off = float(self.meta["objects"][obj_name]["bottom_offset"])

        # 放到机器人右前方 0.42m 地面上
        fx, fy = math.cos(pyaw), math.sin(pyaw)
        rx, ry = math.sin(pyaw), -math.cos(pyaw)
        drop_x = float(np.clip(px + 0.42 * fx + 0.12 * rx, -2.1, 2.7))
        drop_y = float(np.clip(py + 0.42 * fy + 0.12 * ry, -2.1, 1.9))
        drop_z = bottom_off + 0.005

        eq_name = self.meta["objects"][obj_name]["weld"]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        self.d.eq_active[eq_id] = 0

        j = self.m.joint(self.meta["objects"][obj_name]["joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        self.d.qpos[qa:qa + 3] = np.array([drop_x, drop_y, drop_z])
        self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self._set_obj_collision(obj_name, enabled=True)
        self.held_object = None

        if not self.hold_station(0.4, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**HAND_OPEN, **ARM_STAND}):
            return False, "ROBOT_FALLEN", "原地放下恢复时失稳"
        return True, None, ""

    def execute_container(self, rec_name: str, open_it: bool = True) -> Tuple[bool, Optional[str], str]:
        rec = self.meta["receptacles"][rec_name]
        px, py, _, pyaw = self.robot_pose()
        act_name = rec["container_actuator"]
        target_val = float(rec["open_val"] if open_it else rec["closed_val"])

        if rec_name == "Microwave":
            reach_pt = np.array([0.84, 1.44, 0.92])
        elif rec_name == "Fridge":
            reach_pt = np.array([1.98, 1.32, 1.02])
        else:  # Drawer
            reach_pt = np.array([-1.46 if open_it else -1.32, 0.0, 0.68])

        ik_reach = solve_right_arm_ik(self.m, self.d, reach_pt)
        if ik_reach["ok"]:
            if not self.hold_station(0.4, hold_xy=(px, py), hold_yaw=pyaw, act_goals=ik_reach["q_targets"]):
                return False, "ROBOT_FALLEN", "伸手接触容器门把手时失稳"

        # 先收回手臂再开关门，彻底避免外摆门扫撞手臂或推偏机身
        retract = ARM_CARRY if self.held_object else ARM_STAND
        if not self.hold_station(0.4, hold_xy=(px, py), hold_yaw=pyaw, act_goals=retract):
            return False, "ROBOT_FALLEN", "开关前收臂时失稳"

        # 冰箱外摆门与抽屉前推行程期间退让一步避免扫撞或阻挡，到位后走回对应停靠位
        if rec_name == "Fridge" and open_it:
            swing_xy = (1.90, 0.92)
        elif rec_name == "Drawer" and open_it:
            swing_xy = (-0.95, 0.10)
        else:
            swing_xy = (px, py)
        if not self.hold_station(1.0, hold_xy=swing_xy, hold_yaw=pyaw, act_goals={act_name: target_val}):
            return False, "ROBOT_FALLEN", "开关容器门时失稳"
        if not self.hold_station(0.6, hold_xy=swing_xy, hold_yaw=pyaw, act_goals={act_name: target_val}):
            return False, "ROBOT_FALLEN", "等待容器门到位时失稳"
        if rec_name == "Fridge" and open_it:
            ok, err_code, detail = self.walk_to_pose((px, py), pyaw, [(px, py)], timeout_s=6.0)
            if not ok:
                return False, err_code, detail
        elif rec_name == "Drawer" and open_it:
            ok, err_code, detail = self.walk_to_pose((-1.08, 0.10), math.pi, [(-1.08, 0.10)], timeout_s=6.0)
            if not ok:
                return False, err_code, detail
        return True, None, ""
