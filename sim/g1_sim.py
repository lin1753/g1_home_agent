#!/usr/bin/env python
"""sim/g1_sim.py — V4 宇树 G1 六区居家物理仿真器 (样条连续自然动作 / 人体工学双臂与门向 / 交接与托盘 / 7 纯被动门与 8 电器)。"""
from __future__ import annotations

import base64
import io
import json
import math
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np
from PIL import Image
import torch
import yaml

from sim.common import ASSETS, MODELS, assert_layout, render_offscreen
from sim.ik_arm import (
    ARM_CARRY_HIGH,
    ARM_HIGH_READY,
    ARM_SIDE_LIFT,
    ARM_STAND,
    ARM_TUCK_RAISE,
    ARM_WITHDRAW,
    BI_CARRY_HIGH,
    HAND_GRASP,
    HAND_GRASP_LEFT,
    HAND_OPEN,
    HAND_OPEN_LEFT,
    HAND_RELAXED,
    HAND_RELAXED_LEFT,
    IK_JOINTS_BIMANUAL,
    IK_JOINTS_RIGHT,
    LEFT_ARM_CARRY_HIGH,
    LEFT_ARM_COUNTERBALANCE,
    LEFT_ARM_HIGH_READY,
    LEFT_ARM_SIDE_LIFT,
    LEFT_ARM_STAND,
    LEFT_ARM_TUCK_RAISE,
    LEFT_ARM_WITHDRAW,
    Q_NATURAL_BIMANUAL_CARRY,
    Q_NATURAL_SINGLE_CARRY_LEFT,
    Q_NATURAL_SINGLE_CARRY_RIGHT,
    RIGHT_ARM_COUNTERBALANCE,
    bimanual_grasp_frames,
    blend_hand_pose,
    counterbalance_arm_goals,
    grasp_hand_pose,
    min_jerk,
    sample_catmull_rom_spline,
    solve_arm_ik,
    solve_bimanual_ik,
    strip_waist,
)
from sim.nav_planner import GridPlanner, get_room_name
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

    def __init__(
        self,
        recorder: Optional[VideoRecorder] = None,
        torch_threads: int = 4,
        perception_mode: str = "oracle",
    ):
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

        self.obj_geom_sets: Dict[str, Set[int]] = {
            oname: {g for g, _, _ in self.body_geom_orig.get(ometa["body"], [])}
            for oname, ometa in self.meta["objects"].items()
        }
        self.finger_geom_groups: Dict[str, Dict[str, Set[int]]] = {}
        self.finger_act_groups: Dict[str, Dict[str, List[str]]] = {}
        for _side in ("right", "left"):
            _p = "R_" if _side == "right" else "L_"
            _body_map = {
                "thumb": [f"{_p}thumb_proximal_base", f"{_p}thumb_proximal", f"{_p}thumb_intermediate", f"{_p}thumb_distal"],
                "index": [f"{_p}index_proximal", f"{_p}index_intermediate"],
                "middle": [f"{_p}middle_proximal", f"{_p}middle_intermediate"],
                "ring": [f"{_p}ring_proximal", f"{_p}ring_intermediate"],
                "pinky": [f"{_p}pinky_proximal", f"{_p}pinky_intermediate"],
            }
            self.finger_geom_groups[_side] = {}
            for _fg, _bnames in _body_map.items():
                _bids = {self.m.body(_bn).id for _bn in _bnames}
                self.finger_geom_groups[_side][_fg] = {
                    g for g in range(self.m.ngeom)
                    if int(self.m.geom_bodyid[g]) in _bids and int(self.m.geom_group[g]) == 3
                }
            self.finger_act_groups[_side] = {
                "thumb": [f"{_p}thumb_proximal_yaw_joint", f"{_p}thumb_proximal_pitch_joint"],
                "index": [f"{_p}index_proximal_joint"],
                "middle": [f"{_p}middle_proximal_joint"],
                "ring": [f"{_p}ring_proximal_joint"],
                "pinky": [f"{_p}pinky_proximal_joint"],
            }

        self.obs_mocap_id = int(self.m.body(self.meta["obstacle_box"]["body"]).mocapid[0])
        self.r_hand_bid = self.m.body("R_hand_base_link").id
        self.l_hand_bid = self.m.body("L_hand_base_link").id
        self.r_grasp_sid = self.m.site("right_grasp_site").id
        self.l_grasp_sid = self.m.site("left_grasp_site").id
        self.l_foot_bid = self.m.body("left_ankle_roll_link").id
        self.r_foot_bid = self.m.body("right_ankle_roll_link").id
        self.pelvis_bid = self.m.body("pelvis").id
        self._kp_stance = np.array([220.0, 180.0, 140.0, 280.0, 100.0, 80.0, 220.0, 180.0, 140.0, 280.0, 100.0, 80.0], dtype=float)
        self._kd_stance = np.array([15.0, 12.0, 10.0, 20.0, 9.0, 8.0, 15.0, 12.0, 10.0, 20.0, 9.0, 8.0], dtype=float)
        self._leg_mode: str = "rl"
        self._stance_blend: float = 0.0
        self._squat_depth: float = 0.0
        self._squat_pitch_target: float = 0.0
        self._stance_com_x_bias: float = 0.032
        self._breathing_active: bool = False

        self.held: Dict[str, Optional[str]] = {"right": None, "left": None}
        self.held_rel_pose: Dict[str, Optional[Tuple[np.ndarray, np.ndarray]]] = {"right": None, "left": None}
        self.single_carry_goals: Dict[str, Optional[Dict[str, float]]] = {"right": None, "left": None}
        self.held_bimanual: Optional[str] = None
        self.held_bimanual_info: Optional[Dict[str, Any]] = None
        self.bimanual_carry_goals: Optional[Dict[str, float]] = None
        self.tray_passengers: List[Tuple[str, np.ndarray, np.ndarray]] = []
        self.appliance_state: Dict[str, bool] = {}
        self.partial_obs: bool = False
        self.perception_mode: str = str(perception_mode or "oracle")
        self.vision_pipeline: Optional[Any] = None
        self.vision_map: Optional[Any] = None
        self._rgbd_renderer: Optional[mujoco.Renderer] = None
        self._last_vision_overlay: List[Dict[str, Any]] = []
        self._last_vision_src_size: Tuple[int, int] = (640, 480)
        self.discovered_containers: Set[str] = set()
        self.force_fixed_right: bool = False
        self.last_used_hand: Optional[str] = None
        self._hud_cache: Dict[str, str] = {
            "step": "",
            "tool": "",
            "status": "",
            "room": "",
            "hand_note": "",
            "plan": "",
            "thought": "",
        }

        # 动作自然度与人体工学遥测统计 (供 M4 对比评测)
        self._tracking_motion_side: Optional[str] = None
        self._active_hand_trace: List[np.ndarray] = []
        self._hand_jerk_samples: List[float] = []
        self._waist_yaw_samples: List[float] = []
        self._torso_tilt_samples: List[float] = []
        self._turn_stop_count: int = 0
        self._cross_body_count: int = 0
        self._total_single_hand_count: int = 0
        self._hand_usage_counts: Dict[str, int] = {"right": 0, "left": 0, "both": 0}
        self._squat_pickup_count: int = 0
        self._stand_roll_samples: List[float] = []
        self._stand_pitch_samples: List[float] = []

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

        eq_names = []
        for o in self.meta["objects"].values():
            eq_names.extend([o["weld"], o["weld_L"], o["connect_L"]])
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
            label="G1HomeSimV3",
        )
        # 将双侧手腕连杆归入与 Inspire 手掌/五指一致的 contype=2 碰撞组，保留与台面/墙体/非屏蔽物的真实碰撞，
        # 同时在 ignore_hand=True / held_env=True 期间避免手腕误碰扫落紧邻台面物品
        wrist_bodies = {
            "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
            "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
        }
        for gid in range(self.m.ngeom):
            if int(self.m.geom_group[gid]) == 3:
                bname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[gid])) or ""
                if bname in wrist_bodies:
                    self.m.geom_contype[gid] = 2
                    self.m.geom_conaffinity[gid] = 1
        self.reset()

    @property
    def held_object(self) -> Optional[str]:
        """向后兼容 V1/V2：优先返回双臂持物、右手持物或左手持物名称。"""
        return self.held_bimanual or self.held["right"] or self.held["left"]

    def held_objects(self) -> List[str]:
        if self.held_bimanual is not None:
            return [self.held_bimanual]
        out = []
        if self.held["right"] is not None:
            out.append(self.held["right"])
        if self.held["left"] is not None:
            out.append(self.held["left"])
        return out

    def is_holding(self, obj_name: Optional[str] = None) -> bool:
        if obj_name is None:
            return bool(self.held_bimanual or self.held["right"] or self.held["left"])
        return obj_name == self.held_bimanual or obj_name == self.held["right"] or obj_name == self.held["left"]

    def hand_holding(self, obj_name: str) -> Optional[str]:
        if self.held_bimanual == obj_name:
            return "both"
        if self.held["right"] == obj_name:
            return "right"
        if self.held["left"] == obj_name:
            return "left"
        return None

    def free_hand(self, prefer: str = "right") -> Optional[str]:
        if self.held_bimanual is not None:
            return None
        order = ("right", "left") if prefer != "left" else ("left", "right")
        for s in order:
            if self.held[s] is None:
                return s
        return None

    def both_hands_free(self) -> bool:
        return (self.held_bimanual is None) and (self.held["right"] is None) and (self.held["left"] is None)

    def other_arm_hold_goals(self, active_side: str) -> Dict[str, float]:
        """返回与 active_side 对侧手臂应维持的目标（持物高位或静立自然放松配平，不含 waist_*）。"""
        other = "left" if active_side == "right" else "right"
        if self.held[other] is not None:
            saved = self.single_carry_goals.get(other)
            if saved is not None:
                return strip_waist(saved)
            carry = ARM_CARRY_HIGH if other == "right" else LEFT_ARM_CARRY_HIGH
            gtype = self.meta["objects"][self.held[other]].get("grasp_type", "cylindrical_side")
            return {**strip_waist(carry), **grasp_hand_pose(gtype, other)}
        cb = RIGHT_ARM_COUNTERBALANCE if other == "right" else LEFT_ARM_COUNTERBALANCE
        return {**strip_waist(cb), **self._hand_relaxed(other)}

    def is_appliance_on(self, app_name: str) -> Optional[bool]:
        if app_name not in self.meta.get("appliances", {}):
            return None
        return bool(self.appliance_state.get(app_name, False))

    def is_object_visible(self, obj_name: str) -> bool:
        """局部可观测模式下，关闭且尚未探索开启的容器内部物体对感知隐藏。"""
        if not self.partial_obs or self.is_holding(obj_name):
            return True
        rec = self.infer_object_receptacle(obj_name)
        if (
            rec in self.meta["receptacles"]
            and self.meta["receptacles"][rec].get("openable")
            and not self.is_container_open(rec)
            and rec not in self.discovered_containers
        ):
            return False
        return True

    def _sync_hud(
        self,
        step: Optional[str] = None,
        tool: Optional[str] = None,
        status: Optional[str] = None,
        room: Optional[str] = None,
        hand_note: Optional[str] = None,
        plan: Optional[str] = None,
        thought: Optional[str] = None,
    ):
        updates = {
            "step": step,
            "tool": tool,
            "status": status,
            "hand_note": hand_note,
            "plan": plan,
            "thought": thought,
        }
        for k, v in updates.items():
            if v is not None:
                self._hud_cache[k] = str(v)
        self._hud_cache["room"] = str(room if room is not None else self.current_room())
        if self.recorder is not None and hasattr(self.recorder, "set_hud"):
            self.recorder.set_hud(
                step=self._hud_cache["step"],
                tool=self._hud_cache["tool"],
                status=self._hud_cache["status"],
                held_r=self.held["right"],
                held_l=self.held["left"],
                bimanual=self.held_bimanual,
                room=self._hud_cache["room"],
                hand_note=self._hud_cache["hand_note"],
                plan=self._hud_cache["plan"],
                thought=self._hud_cache["thought"],
            )

    def _sync_recorder_live_vision(self):
        if self.recorder is not None and hasattr(self.recorder, "set_live_vision_callback"):
            pipe = self.vision_pipeline
            if (
                self.perception_mode != "oracle"
                and pipe is not None
                and getattr(pipe, "continuous_monitor", False)
            ):
                self.recorder.set_live_vision_callback(pipe.on_live_head_rgb, render_size=(640, 480))
            else:
                self.recorder.set_live_vision_callback(None)

    def attach_recorder(self, recorder: Optional[VideoRecorder]):
        self.recorder = recorder
        self._sync_hud()
        self._sync_recorder_live_vision()
        if self.recorder is not None and hasattr(self.recorder, "set_vision_overlay"):
            badge = self._vision_badge()
            self.recorder.set_vision_overlay(
                self._last_vision_overlay,
                src_size=self._last_vision_src_size,
                vision_badge=badge,
            )

    def _vision_badge(self) -> str:
        pipe = self.vision_pipeline
        if pipe is not None and getattr(pipe, "continuous_monitor", False):
            backend = getattr(getattr(pipe, "detector", None), "backend", "")
            if self.perception_mode == "vision":
                if backend == "hybrid":
                    return "HYBRID-LIVE+VLM"
                return "YOLOE-LIVE+VLM" if backend == "yoloe_seg" else "SYS1-LIVE+VLM"
            if self.perception_mode == "vision_no_vlm":
                return "HYBRID-LIVE" if backend == "hybrid" else "SYS1-LIVE"
        if self.perception_mode == "vision":
            return "RGB-D+VLM"
        if self.perception_mode == "vision_no_vlm":
            return "RGB-D"
        return ""

    def set_vision_overlay(
        self,
        detections: List[Dict[str, Any]],
        src_size: Tuple[int, int] = (640, 480),
        alert_banner: str = "",
    ):
        self._last_vision_overlay = list(detections or [])
        self._last_vision_src_size = (int(src_size[0]), int(src_size[1]))
        if self.recorder is not None and hasattr(self.recorder, "set_vision_overlay"):
            self.recorder.set_vision_overlay(
                self._last_vision_overlay,
                src_size=self._last_vision_src_size,
                vision_badge=self._vision_badge(),
                alert_banner=str(alert_banner or ""),
            )

    def close(self):
        if self._rgbd_renderer is not None:
            try:
                self._rgbd_renderer.close()
            except Exception:
                pass
            self._rgbd_renderer = None
        if self.vision_pipeline is not None and hasattr(self.vision_pipeline, "close"):
            try:
                self.vision_pipeline.close()
            except Exception:
                pass

    @staticmethod
    def _arm_stand(side: str) -> Dict[str, float]:
        return ARM_STAND if side == "right" else LEFT_ARM_STAND

    @staticmethod
    def _arm_carry(side: str) -> Dict[str, float]:
        return ARM_CARRY_HIGH if side == "right" else LEFT_ARM_CARRY_HIGH

    @staticmethod
    def _arm_withdraw(side: str) -> Dict[str, float]:
        return ARM_WITHDRAW if side == "right" else LEFT_ARM_WITHDRAW

    @staticmethod
    def _hand_open(side: str) -> Dict[str, float]:
        return HAND_OPEN if side == "right" else HAND_OPEN_LEFT

    @staticmethod
    def _hand_relaxed(side: str) -> Dict[str, float]:
        return HAND_RELAXED if side == "right" else HAND_RELAXED_LEFT

    def _set_body_collision(
        self, body_name: str, enabled: bool,
        ignore_hand: bool = False, held_env: bool = False,
        ignore_held: bool = False, ignore_other_objs: bool = False,
    ):
        for g, ct, ca in self.body_geom_orig.get(body_name, []):
            if not enabled:
                self.m.geom_contype[g] = 0
                self.m.geom_conaffinity[g] = 0
            elif held_env:
                # 持握物体保持与桌面/柜体(1)的真实碰撞，隔离机器人本体(1)与手指(2)；单手步行时可选隔离桌面静物(4)
                self.m.geom_contype[g] = 8
                self.m.geom_conaffinity[g] = 8 if ignore_other_objs else 12
            elif ignore_hand:
                # 仅与环境/地面/台面(1)及物体(4/8)碰撞，屏蔽 Inspire 手指(2)防扫落与切穿
                self.m.geom_contype[g] = 4
                self.m.geom_conaffinity[g] = 5 if ignore_held else 13
            else:
                self.m.geom_contype[g] = ct
                self.m.geom_conaffinity[g] = ca

    def _set_obj_collision(
        self, obj_name: str, enabled: bool,
        ignore_hand: bool = False, held_env: bool = False,
        ignore_held: bool = False, ignore_other_objs: bool = False,
    ):
        self._set_body_collision(
            self.meta["objects"][obj_name]["body"],
            enabled=enabled, ignore_hand=ignore_hand, held_env=held_env,
            ignore_held=ignore_held, ignore_other_objs=ignore_other_objs,
        )

    def _hand_body_id(self, side: str) -> int:
        return self.r_hand_bid if side == "right" else self.l_hand_bid

    def _grasp_site_id(self, side: str) -> int:
        return self.r_grasp_sid if side == "right" else self.l_grasp_sid

    def reset(
        self,
        obstacle_pos: Optional[List[float]] = None,
        init_held: Optional[str] = None,
        init_held_left: Optional[str] = None,
        partial_obs: bool = False,
        perception_mode: Optional[str] = None,
    ):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        self.d.eq_active[:] = 0
        for i in range(self.m.neq):
            en = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or ""
            if not en.startswith("weld_") and not en.startswith("conn_"):
                self.d.eq_active[i] = 1

        for bname in self.body_geom_orig:
            self._set_body_collision(bname, enabled=True)

        self.held = {"right": None, "left": None}
        self.held_rel_pose = {"right": None, "left": None}
        self.single_carry_goals = {"right": None, "left": None}
        self.held_bimanual = None
        self.held_bimanual_info = None
        self.bimanual_carry_goals = None
        self.tray_passengers = []
        self.partial_obs = bool(partial_obs)
        if perception_mode is not None:
            self.perception_mode = str(perception_mode or "oracle")
        self._last_vision_overlay = []
        self._last_sys1_warn_t = -1e9
        if self.vision_map is not None and hasattr(self.vision_map, "reset"):
            self.vision_map.reset()
        if self.vision_pipeline is not None and hasattr(self.vision_pipeline, "reset_monitor"):
            self.vision_pipeline.reset_monitor()
        if self.recorder is not None and hasattr(self.recorder, "set_vision_overlay"):
            self.recorder.set_vision_overlay([], src_size=self._last_vision_src_size, vision_badge=self._vision_badge())
        self.discovered_containers = set()
        self.last_used_hand = None
        for k in self._hud_cache:
            self._hud_cache[k] = ""
        self._tracking_motion_side = None
        self._active_hand_trace = []
        self._hand_jerk_samples = []
        self._waist_yaw_samples = []
        self._torso_tilt_samples = []
        self._turn_stop_count = 0
        self._cross_body_count = 0
        self._total_single_hand_count = 0
        self._hand_usage_counts = {"right": 0, "left": 0, "both": 0}
        self._squat_pickup_count = 0
        self._stand_roll_samples = []
        self._stand_pitch_samples = []
        self._leg_mode = "rl"
        self._stance_blend = 0.0
        self._squat_depth = 0.0
        self._squat_pitch_target = 0.0
        self._breathing_active = False
        self._set_leg_pd_scale(0.0)

        self.appliance_state = {}
        for aname, app in self.meta.get("appliances", {}).items():
            self.appliance_state[aname] = False
            if app.get("joint"):
                qa = int(self.m.joint(app["joint"]).qposadr[0])
                va = int(self.m.joint(app["joint"]).dofadr[0])
                self.d.qpos[qa] = float(app["off_val"])
                self.d.qvel[va] = 0.0
            gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, app["indicator_geom"])
            if gid >= 0:
                self.m.geom_rgba[gid] = np.array(app["off_rgba"], dtype=float)
            if app.get("light_name"):
                lid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_LIGHT, app["light_name"])
                if lid >= 0:
                    self.m.light_diffuse[lid] = np.array(app["off_diffuse"], dtype=float)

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
        self.hold_station(0.45, hold_xy=(px, py), hold_yaw=pyaw, quiet_stance=False)
        self.hold_station(
            0.40,
            hold_xy=(px, py),
            hold_yaw=pyaw,
            act_goals={**ARM_STAND, **LEFT_ARM_STAND, **HAND_RELAXED, **HAND_RELAXED_LEFT},
            quiet_stance=True,
            idle_breathe=True,
        )

        if init_held is not None or init_held_left is not None:
            goals: Dict[str, float] = {}
            if init_held is not None:
                if init_held not in self.meta["objects"]:
                    raise ValueError(f"未知 init_held 物体: {init_held}")
                goals.update(ARM_CARRY_HIGH)
                goals.update(grasp_hand_pose(self.meta["objects"][init_held].get("grasp_type", "cylindrical_side"), "right"))
            else:
                goals.update(RIGHT_ARM_COUNTERBALANCE)
            if init_held_left is not None:
                if init_held_left not in self.meta["objects"]:
                    raise ValueError(f"未知 init_held_left 物体: {init_held_left}")
                goals.update(strip_waist(LEFT_ARM_CARRY_HIGH))
                goals.update(grasp_hand_pose(self.meta["objects"][init_held_left].get("grasp_type", "cylindrical_side"), "left"))
            else:
                goals.update(LEFT_ARM_COUNTERBALANCE)
            if not self.hold_station(0.5, hold_xy=(px, py), hold_yaw=pyaw, act_goals=goals, precise=True):
                raise RuntimeError("init_held 举臂姿态稳态失败")
            for side, oname, sid in [("right", init_held, self.r_grasp_sid), ("left", init_held_left, self.l_grasp_sid)]:
                if oname is not None:
                    gpos = self.d.site_xpos[sid].copy()
                    j = self.m.joint(self.meta["objects"][oname]["joint"])
                    qa, va = int(j.qposadr[0]), int(j.dofadr[0])
                    self.d.qpos[qa:qa + 3] = gpos
                    self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                    self.d.qvel[va:va + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
            if init_held is not None:
                self._attach_object_weld(init_held, side="right")
            if init_held_left is not None:
                self._attach_object_weld(init_held_left, side="left")
            self.hold_station(0.3, hold_xy=(px, py), hold_yaw=pyaw)
        self._sync_hud()

    def _attach_object_weld(self, obj_name: str, side: str = "right"):
        """按手掌与物体当前真实相对位姿激活 <weld>，零瞬间吸附位移。"""
        weld_key = "weld_R" if side == "right" else "weld_L"
        eq_name = self.meta["objects"][obj_name][weld_key]
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        hbid = self._hand_body_id(side)
        obj_bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        R_h = self.d.xmat[hbid].reshape(3, 3)
        p_rel = R_h.T @ (self.d.xpos[obj_bid] - self.d.xpos[hbid])
        q_hand_neg = np.zeros(4, dtype=float)
        q_rel = np.zeros(4, dtype=float)
        mujoco.mju_negQuat(q_hand_neg, self.d.xquat[hbid])
        mujoco.mju_mulQuat(q_rel, q_hand_neg, self.d.xquat[obj_bid])

        self.m.eq_data[eq_id, 0:3] = np.array([0.0, 0.0, 0.0])
        self.m.eq_data[eq_id, 3:6] = p_rel
        self.m.eq_data[eq_id, 6:10] = q_rel
        self.m.eq_data[eq_id, 10] = 1.0
        self._set_obj_collision(obj_name, enabled=True, held_env=True)
        self.d.eq_active[eq_id] = 1
        self.held[side] = obj_name
        self.held_rel_pose[side] = (p_rel.copy(), q_rel.copy())
        self._sync_hud()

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
        if self._leg_mode == "squat" or self._squat_depth > 0.05:
            return h > 0.34 and abs(roll) < 0.45 and -0.35 < pitch < 0.72
        return h > 0.55 and abs(roll) < 0.50 and abs(pitch) < 0.50

    def object_pos(self, obj_name: str) -> np.ndarray:
        bid = self.m.body(self.meta["objects"][obj_name]["body"]).id
        return self.d.xpos[bid].copy()

    def current_room(self) -> str:
        px, py, _, _ = self.robot_pose()
        return get_room_name(self.meta, px, py)

    def open_states(self) -> Dict[str, bool]:
        return {
            rname: bool(self.is_container_open(rname))
            for rname, rinfo in self.meta.get("receptacles", {}).items()
            if rinfo.get("openable")
        }

    def egocentric_point_info(self, world_pos: np.ndarray) -> Dict[str, Any]:
        """将世界坐标转换至机器人本体坐标系，给出相对左右方位与双肩距离。"""
        px, py, _, pyaw = self.robot_pose()
        p = np.asarray(world_pos, dtype=float)
        dx, dy = float(p[0]) - px, float(p[1]) - py
        c, s = math.cos(pyaw), math.sin(pyaw)
        dx_fwd = c * dx + s * dy
        dy_left = -s * dx + c * dy

        # 估算左右肩中心（robot frame y=∓0.18m, z=1.06m）
        r_sh = np.array([px + 0.18 * math.sin(pyaw), py - 0.18 * math.cos(pyaw), 1.06], dtype=float)
        l_sh = np.array([px - 0.18 * math.sin(pyaw), py + 0.18 * math.cos(pyaw), 1.06], dtype=float)
        d_r = float(np.linalg.norm(p - r_sh))
        d_l = float(np.linalg.norm(p - l_sh))

        if dy_left > 0.05:
            rel_side = "left"
        elif dy_left < -0.05:
            rel_side = "right"
        else:
            rel_side = "front"
        nearest = "left" if (dy_left > 0.02 or d_l + 0.015 < d_r) else "right"
        return {
            "dx_fwd_m": round(dx_fwd, 3),
            "dy_left_m": round(dy_left, 3),
            "relative_side": rel_side,
            "left_hand_dist_m": round(d_l, 3),
            "right_hand_dist_m": round(d_r, 3),
            "nearest_hand": nearest,
        }

    def choose_ergonomic_hand(
        self,
        target_pos: Optional[np.ndarray] = None,
        prefer_side: Optional[str] = None,
    ) -> Optional[str]:
        """根据强迫基线标志、人体工学偏好及本体左右位置选择最自然的空闲手臂。"""
        if self.held_bimanual is not None:
            return None
        if self.force_fixed_right:
            return self.free_hand(prefer="right")
        if prefer_side in ("right", "left") and self.held[prefer_side] is None:
            return prefer_side
        if self.held["right"] is None and self.held["left"] is None and target_pos is not None:
            info = self.egocentric_point_info(target_pos)
            return info["nearest_hand"]
        return self.free_hand(prefer="right")

    def _record_hand_choice(self, used_side: str, target_pos: Optional[np.ndarray], both_were_free: bool):
        if used_side in self._hand_usage_counts:
            self._hand_usage_counts[used_side] += 1
        if used_side in ("right", "left") and target_pos is not None:
            self._total_single_hand_count += 1
            if both_were_free:
                info = self.egocentric_point_info(target_pos)
                # 仅在明显偏左 (>0.08m) 却强行用右手，或明显偏右 (<-0.08m) 却用左手时计为跨体动作
                if (info["dy_left_m"] > 0.08 and used_side == "right") or (info["dy_left_m"] < -0.08 and used_side == "left"):
                    self._cross_body_count += 1

    def get_motion_metrics(self) -> Dict[str, Any]:
        """返回动作平滑度、跨体率与躯干协调定量指标。"""
        jerks = self._hand_jerk_samples
        mean_j = float(np.mean(jerks)) if jerks else 0.0
        p95_j = float(np.percentile(jerks, 95)) if jerks else 0.0
        max_wy = float(np.max(self._waist_yaw_samples)) if self._waist_yaw_samples else 0.0
        max_tilt = float(np.max(self._torso_tilt_samples)) if self._torso_tilt_samples else 0.0
        cb_rate = (self._cross_body_count / float(self._total_single_hand_count)) if self._total_single_hand_count > 0 else 0.0
        sr_std = float(np.std(self._stand_roll_samples)) if len(self._stand_roll_samples) >= 2 else 0.0
        sp_std = float(np.std(self._stand_pitch_samples)) if len(self._stand_pitch_samples) >= 2 else 0.0
        return {
            "mean_hand_jerk": round(mean_j, 3),
            "p95_hand_jerk": round(p95_j, 3),
            "cross_body_actions": int(self._cross_body_count),
            "total_single_hand_actions": int(self._total_single_hand_count),
            "cross_body_rate": round(cb_rate, 4),
            "max_waist_yaw_deg": round(max_wy, 2),
            "max_torso_tilt_deg": round(max_tilt, 2),
            "turn_stop_count": int(self._turn_stop_count),
            "squat_pickup_count": int(self._squat_pickup_count),
            "stand_roll_std_deg": round(sr_std, 3),
            "stand_pitch_std_deg": round(sp_std, 3),
            "hand_usage_counts": dict(self._hand_usage_counts),
        }

    def is_container_open(self, rec_name: str) -> Optional[bool]:
        rec = self.meta["receptacles"][rec_name]
        if not rec["openable"]:
            return None
        q = float(self.d.qpos[int(self.m.joint(rec["container_joint"]).qposadr[0])])
        open_v = float(rec["open_val"])
        closed_v = float(rec["closed_val"])
        span = open_v - closed_v
        progress = (q - closed_v) / span if abs(span) > 1e-6 else 0.0
        thr = 0.45 if rec.get("hinge_side") == "slide" else 0.62
        return bool(progress >= thr)

    def _is_point_on_tray(self, x: float, y: float, z: float) -> bool:
        if "Tray" not in self.meta["objects"]:
            return False
        tbid = self.m.body(self.meta["objects"]["Tray"]["body"]).id
        tp = self.d.xpos[tbid]
        R_t = self.d.xmat[tbid].reshape(3, 3)
        loc = R_t.T @ (np.array([x, y, z], dtype=float) - tp)
        return abs(float(loc[0])) <= 0.21 and abs(float(loc[1])) <= 0.13 and -0.01 <= float(loc[2]) <= 0.18

    def objects_on_tray(self) -> List[str]:
        """返回当前承载在托盘 Tray 上的非持握物体名称列表。"""
        if self.held_bimanual == "Tray" and self.tray_passengers:
            return [name for name, _, _ in self.tray_passengers]
        held_set = set(self.held_objects())
        out: List[str] = []
        for oname in self.meta["objects"]:
            if oname == "Tray" or oname in held_set:
                continue
            p = self.object_pos(oname)
            if self._is_point_on_tray(float(p[0]), float(p[1]), float(p[2])):
                out.append(oname)
        return out

    def infer_object_receptacle(self, obj_name: str) -> Optional[str]:
        if self.is_holding(obj_name):
            return "HeldByRobot"
        if self.held_bimanual == "Tray" and any(n == obj_name for n, _, _ in self.tray_passengers):
            return "Tray"
        p = self.object_pos(obj_name)
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if obj_name != "Tray" and self._is_point_on_tray(x, y, z):
            return "Tray"
        if z < 0.22:
            return "Floor"
        order = [
            "Microwave", "Fridge", "Oven", "Drawer", "NightstandDrawer", "Wardrobe",
            "Stove", "SinkCounter", "Dishwasher", "KitchenCounter", "DiningTable",
            "SideCabinet", "CoffeeTable", "TVStand", "Nightstand", "StudyDesk", "EntryConsole",
        ]
        for rname in order:
            if rname not in self.meta["receptacles"]:
                continue
            rec = self.meta["receptacles"][rname]
            if rec.get("is_room_door"):
                continue
            ax0, ax1, ay0, ay1, az0, az1 = rec["aabb"]
            if rname in ("Drawer", "NightstandDrawer"):
                drw_q = max(0.0, float(self.d.qpos[int(self.m.joint(rec["container_joint"]).qposadr[0])]))
                ax0 = float(ax0) - drw_q - 0.05
            if rname == "Drawer":
                z_hi = 0.70
            elif rname == "Oven":
                z_hi = 0.70
            elif rname == "NightstandDrawer":
                z_hi = 0.70
            elif rname == "Wardrobe":
                z_hi = 1.35
            else:
                z_hi = az1 + 0.15
            if (ax0 - 0.05) <= x <= (ax1 + 0.05) and (ay0 - 0.05) <= y <= (ay1 + 0.05) and (az0 - 0.05) <= z <= z_hi:
                return rname
        return "Floor"

    def find_free_slot(self, rec_name: str, hand: str = "right", min_clear: float = 0.15) -> Optional[List[float]]:
        if rec_name == "Tray":
            if "Tray" not in self.meta["objects"] or self.is_holding("Tray"):
                return None
            tbid = self.m.body(self.meta["objects"]["Tray"]["body"]).id
            tp = self.d.xpos[tbid]
            ux = self.d.xmat[tbid].reshape(3, 3)[:, 0]
            p_m = tp - 0.105 * ux
            p_p = tp + 0.105 * ux
            slots = [
                [float(p_m[0]), float(p_m[1]), float(tp[2]) + 0.028],
                [float(p_p[0]), float(p_p[1]), float(tp[2]) + 0.028],
            ]
            thr = min(float(min_clear), 0.10)
        else:
            slots = self.meta["receptacles"][rec_name]["placement_slots"]
            thr = float(min_clear)
        held_set = set(self.held_objects())
        if self.held_bimanual == "Tray":
            held_set.update(n for n, _, _ in self.tray_passengers)
            held_set.update(self.objects_on_tray())
        others = [
            self.object_pos(oname)[:2]
            for oname in self.meta["objects"]
            if oname not in held_set and not (rec_name == "Tray" and oname == "Tray")
        ]
        px, py, _, pyaw = self.robot_pose()
        lat = 0.10 if hand == "right" else (-0.10 if hand == "left" else 0.0)
        sh_xy = np.array([px + lat * math.sin(pyaw), py - lat * math.cos(pyaw)], dtype=float)
        free = [
            list(slot)
            for slot in slots
            if all(float(np.linalg.norm(np.array(slot[:2], dtype=float) - oxy)) > thr for oxy in others)
        ]
        if not free:
            return None
        if rec_name != "Tray":
            open_doors = [
                rc["door_sweep_open_aabb"]
                for rn, rc in self.meta["receptacles"].items()
                if rn != rec_name and rc.get("door_sweep_open_aabb") and self.is_container_open(rn)
            ]
            if open_doors:
                def _clear_of_open_doors(s: List[float]) -> bool:
                    sx, sy = float(s[0]), float(s[1])
                    for x0, x1, y0, y1 in open_doors:
                        dx = max(float(x0) - sx, 0.0, sx - float(x1))
                        dy = max(float(y0) - sy, 0.0, sy - float(y1))
                        if math.hypot(dx, dy) <= 0.24:
                            return False
                    return True
                clear_free = [s for s in free if _clear_of_open_doors(s)]
                if clear_free:
                    free = clear_free
            if rec_name in self.meta["receptacles"]:
                rec_surface_z = float(self.meta["receptacles"][rec_name]["surface_z"])
                tall_nested = [
                    rc["aabb"][:4]
                    for rn, rc in self.meta["receptacles"].items()
                    if rn != rec_name
                    and rc.get("nested_in_parent")
                    and float(rc["aabb"][5]) > rec_surface_z + 0.15
                ]
                if tall_nested:
                    rec_yaw_t = float(self.meta["receptacles"][rec_name]["dock_pose"][2])
                    u_right_t = np.array([math.sin(rec_yaw_t), -math.cos(rec_yaw_t)], dtype=float)
                    if hand == "right":
                        hand_offs = [0.22]
                    elif hand == "left":
                        hand_offs = [-0.22]
                    elif hand == "both":
                        hand_offs = [-0.22, 0.22]
                    else:
                        hand_offs = []

                    if hand_offs:
                        def _clear_of_tall_nested(s: List[float]) -> bool:
                            sx, sy = float(s[0]), float(s[1])
                            for off in hand_offs:
                                hx = sx + off * float(u_right_t[0])
                                hy = sy + off * float(u_right_t[1])
                                for x0, x1, y0, y1 in tall_nested:
                                    if (float(x0) - 0.08) <= hx <= (float(x1) + 0.08) and (float(y0) - 0.12) <= hy <= (float(y1) + 0.08):
                                        return False
                            return True

                        clear_tall = [s for s in free if _clear_of_tall_nested(s)]
                        if clear_tall:
                            free = clear_tall
        if hand == "both" and rec_name != "Tray":
            def _min_clr(s):
                return min((float(np.linalg.norm(np.array(s[:2], dtype=float) - oxy)) for oxy in others), default=9.9)
            free.sort(key=lambda s: (-round(_min_clr(s), 3), float(np.linalg.norm(np.array(s[:2], dtype=float) - sh_xy))))
        elif (
            rec_name in self.meta["receptacles"]
            and hand in ("right", "left")
            and self.held["right"] is not None
            and self.held["left"] is not None
            and len(free) >= 2
        ):
            rec_yaw = float(self.meta["receptacles"][rec_name]["dock_pose"][2])
            u_right_rec = np.array([math.sin(rec_yaw), -math.cos(rec_yaw)], dtype=float)
            sgn_r = -1.0 if hand == "right" else 1.0
            free.sort(key=lambda s: float(sgn_r * np.dot(np.array(s[:2], dtype=float), u_right_rec)))
        else:
            free.sort(key=lambda s: float(np.linalg.norm(np.array(s[:2], dtype=float) - sh_xy)))
        return free[0]

    def _sync_tray_passengers(self):
        """V4.2 采用纯物理重力和摩擦约束随托盘运载；仅保留空列表兼容接口，不再禁用碰撞或改写 qpos。"""
        return

    # ------------------------------------------------------------------ A: 稳态步态 & 双足质心平衡静止/深蹲控制
    def _set_leg_pd_scale(self, scale_stance: float):
        """在 RL 行走增益与高阻尼静止/深蹲平衡增益之间平滑插值。"""
        sc = float(np.clip(scale_stance, 0.0, 1.0))
        kp_rl = self.cfg["kps"]
        kd_rl = self.cfg["kds"]
        for k, n in enumerate(self.leg_names):
            aid = self.leg_aid[n]
            kp = (1.0 - sc) * float(kp_rl[k]) + sc * float(self._kp_stance[k])
            kd = (1.0 - sc) * float(kd_rl[k]) + sc * float(self._kd_stance[k])
            self.m.actuator_gainprm[aid][0] = kp
            self.m.actuator_biasprm[aid][1] = -kp
            self.m.actuator_biasprm[aid][2] = -kd

    def _compute_stance_leg_targets(self) -> Dict[str, float]:
        """基于双足中点实时质心投影与俯仰/横滚角速度反馈计算静止或深蹲下肢关节角。"""
        s = float(np.clip(self._squat_depth, 0.0, 1.0))
        kn = 0.28 + 1.77 * s
        ap = -0.16 - 0.66 * s
        dp = float(self._squat_pitch_target) * s
        hp = -dp - kn - ap

        _, _, _, pyaw = self.robot_pose()
        c, sn = math.cos(pyaw), math.sin(pyaw)
        com = self.d.subtree_com[self.pelvis_bid]
        fmid = 0.5 * (self.d.xpos[self.l_foot_bid] + self.d.xpos[self.r_foot_bid])
        dx_w = float(com[0] - fmid[0])
        dy_w = float(com[1] - fmid[1])
        com_bias = (-0.004 if self.held_bimanual == "Tray" else 0.006) if (self.held_bimanual is not None and self._squat_depth < 0.02) else self._stance_com_x_bias
        com_x = c * dx_w + sn * dy_w - com_bias
        com_y = -sn * dx_w + c * dy_w
        v_fwd = c * float(self.d.qvel[0]) + sn * float(self.d.qvel[1])
        v_lat = -sn * float(self.d.qvel[0]) + c * float(self.d.qvel[1])

        w, x, y, z = self.d.qpos[3:7]
        roll = float(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = float(math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        wx, wy = float(self.d.qvel[3]), float(self.d.qvel[4])

        e_pitch = pitch - dp
        d_ap = float(np.clip((2.6 + 0.9 * s) * com_x + 0.55 * v_fwd + (0.35 + 0.25 * s) * e_pitch + (0.12 + 0.04 * s) * wy, -0.32, 0.30 + 0.14 * s))
        d_hp = float(np.clip(-0.4 * com_x + (0.65 + 0.25 * s) * e_pitch + (0.12 + 0.04 * s) * wy, -0.35, 0.35))
        d_ar = float(np.clip(-2.0 * com_y - 0.40 * v_lat + 0.55 * roll + 0.12 * wx, -0.22, 0.22))
        d_hr = float(np.clip(2.4 * com_y + 0.35 * v_lat + 0.12 * roll + 0.04 * wx, -0.18, 0.18))

        hr_w = 0.02 * s
        return {
            "left_hip_pitch_joint": float(np.clip(hp + d_hp, -2.45, 2.50)),
            "left_hip_roll_joint": hr_w + d_hr,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": kn,
            "left_ankle_pitch_joint": float(np.clip(ap + d_ap, -0.86, 0.50)),
            "left_ankle_roll_joint": -hr_w + d_ar,
            "right_hip_pitch_joint": float(np.clip(hp + d_hp, -2.45, 2.50)),
            "right_hip_roll_joint": -hr_w + d_hr,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": kn,
            "right_ankle_pitch_joint": float(np.clip(ap + d_ap, -0.86, 0.50)),
            "right_ankle_roll_joint": hr_w + d_ar,
        }

    def enter_quiet_stance(self, settle_timeout_s: float = 0.80, blend_s: float = 0.32) -> bool:
        """等待双足着地后平滑切换为静止踩实平衡控制，彻底消除操作期间的原地碎步抖动。"""
        if self._leg_mode in ("stance", "squat") and self._stance_blend >= 0.999:
            return self.is_stable()

        tick_dt = float(self.dec * self.dt)
        eff_to = 1.25 if self.held_bimanual is not None else float(settle_timeout_s)
        n_wait = max(1, int(round(eff_to / tick_dt)))
        for st_w in range(n_wait):
            _, _, _, pyaw = self.robot_pose()
            c, sn = math.cos(pyaw), math.sin(pyaw)
            lf = self.d.xpos[self.l_foot_bid]
            rf = self.d.xpos[self.r_foot_bid]
            foot_fwd_diff = abs(c * float(lf[0] - rf[0]) + sn * float(lf[1] - rf[1]))
            v_fwd = c * float(self.d.qvel[0]) + sn * float(self.d.qvel[1])
            v_lat = -sn * float(self.d.qvel[0]) + c * float(self.d.qvel[1])
            wz = float(self.d.qvel[5])
            spd = math.hypot(v_fwd, v_lat)
            fmid = 0.5 * (lf + rf)
            com = self.d.subtree_com[self.pelvis_bid]
            com_rel_x = c * float(com[0] - fmid[0]) + sn * float(com[1] - fmid[1])
            com_ok = (com_rel_x < (0.048 if self.held_bimanual == "Tray" else 0.068)) if self.held_bimanual is not None else True
            if max(float(lf[2]), float(rf[2])) < 0.044 and spd < 0.10 and foot_fwd_diff < 0.14 and com_ok:
                break
            vx_b = float(np.clip(-0.75 * v_fwd, -0.16, 0.10)) if self.held_bimanual == "Tray" else float(np.clip(-1.0 * v_fwd, -0.22, 0.22))
            vy_b = float(np.clip(-1.0 * v_lat, -0.18, 0.18))
            vyaw_b = float(np.clip(-0.8 * wz, -0.30, 0.30))
            if self.held_bimanual is not None:
                self._update_walking_arm_control(st_w)
            self.step_tick(vx_b, vy_b, vyaw_b, smooth_alpha=0.45)
            if not self.is_stable():
                return False

        self._leg_mode = "stance"
        self._squat_depth = 0.0
        self._squat_pitch_target = 0.0
        b0 = float(self._stance_blend)
        n_blend = max(1, int(round(blend_s / tick_dt)))
        for k in range(n_blend):
            u = min_jerk((k + 1) / float(n_blend))
            b = (1.0 - u) * b0 + u
            self._stance_blend = b
            self._set_leg_pd_scale(b)
            if self.held_bimanual is not None:
                self._update_walking_arm_control(k)
            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.38)
            if not self.is_stable():
                return False
        self._stance_blend = 1.0
        self._set_leg_pd_scale(1.0)
        return self.is_stable()

    def exit_stance_to_rl(self, warmup_s: float = 0.16) -> bool:
        """从静止或深蹲姿态平滑起身并无缝交还 RL 步态策略控制。"""
        if self._squat_depth > 0.01:
            if not self._squat_to(0.0, target_pitch=0.0, duration=0.90):
                return False
        if self._leg_mode == "rl" and self._stance_blend <= 1e-4:
            return self.is_stable()

        with torch.no_grad():
            if hasattr(self.policy, "hidden_state"):
                self.policy.hidden_state.zero_()
            if hasattr(self.policy, "cell_state"):
                self.policy.cell_state.zero_()
        self.action[:] = 0.0
        self.cmd_smooth[:] = 0.0
        for n in self.leg_names:
            self.leg_tgt[n] = float(self.d.qpos[self.leg_jadr[n][0]])

        self._squat_depth = 0.0
        self._squat_pitch_target = 0.0
        self._breathing_active = False

        if self.held_bimanual == "Tray":
            self._leg_mode = "stance"
            for pre_i in range(6):
                self._stance_blend = 0.94
                self._set_leg_pd_scale(0.94)
                self._update_walking_arm_control(pre_i)
                self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.30)
                if not self.is_stable():
                    return False
            for ub_i in range(32):
                b = 0.94 * (1.0 - min_jerk((ub_i + 1) / 32.0))
                self._stance_blend = b
                self._set_leg_pd_scale(b)
                self._update_walking_arm_control(6 + ub_i)
                self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.30)
                if not self.is_stable():
                    return False

        self._leg_mode = "rl"
        self._stance_blend = 0.0
        self._set_leg_pd_scale(0.0)

        eff_warm = 0.24 if self.held_bimanual == "Tray" else float(warmup_s)
        n_warm = max(4 if self.held_bimanual == "Tray" else 6, int(round(eff_warm / float(self.dec * self.dt))))
        warm_alpha = 0.30 if self.held_bimanual == "Tray" else 0.35
        for w_i in range(n_warm):
            if self.held_bimanual is not None or any(self.held.values()):
                self._update_walking_arm_control(w_i)
            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=warm_alpha)
            if not self.is_stable():
                return False
        return self.is_stable()

    def _squat_to(
        self,
        target_depth: float,
        target_pitch: float = 0.38,
        duration: float = 1.10,
        act_goals: Optional[Dict[str, float]] = None,
    ) -> bool:
        """双足质心平衡深蹲或起身（可同步平滑插值腰/臂/指目标）。"""
        if not self.enter_quiet_stance():
            return False
        self._breathing_active = False
        tgt_d = float(np.clip(target_depth, 0.0, 1.0))
        d0 = float(self._squat_depth)
        p0 = float(self._squat_pitch_target)
        tgt_p = float(target_pitch)
        if tgt_d > 0.01 or d0 > 0.01:
            self._leg_mode = "squat"

        start_vals: Dict[int, float] = {}
        goal_vals: Dict[int, float] = {}
        if act_goals:
            for aname, val in act_goals.items():
                aid = self.act_ids[aname]
                start_vals[aid] = float(self.ctrl_state[aid])
                goal_vals[aid] = float(val)

        n_ticks = max(1, int(round(duration / float(self.dec * self.dt))))
        for i in range(n_ticks):
            u = min_jerk((i + 1) / float(n_ticks))
            self._squat_depth = (1.0 - u) * d0 + u * tgt_d
            self._squat_pitch_target = (1.0 - u) * p0 + u * tgt_p
            for aid, gval in goal_vals.items():
                self.ctrl_state[aid] = (1.0 - u) * start_vals[aid] + u * gval
            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
            if not self.is_stable():
                return False

        self._squat_depth = tgt_d
        self._squat_pitch_target = tgt_p
        if tgt_d <= 0.01:
            self._squat_depth = 0.0
            self._squat_pitch_target = 0.0
            self._leg_mode = "stance"
        return self.is_stable()

    def step_tick(self, cmd_vx: float, cmd_vy: float, cmd_vyaw: float, smooth_alpha: float = 0.38):
        """执行 1 个 50Hz (0.02s) 控制拍，支持 RL 步态与双足质心平衡静止/深蹲双模态平滑运行。"""
        target = np.array([cmd_vx, cmd_vy, cmd_vyaw], dtype=np.float32)
        a = float(np.clip(smooth_alpha, 0.10, 1.0))
        self.cmd_smooth = (1.0 - a) * self.cmd_smooth + a * target

        b = float(np.clip(self._stance_blend, 0.0, 1.0)) if self._leg_mode in ("stance", "squat") else 0.0
        st_tgt = self._compute_stance_leg_targets() if b > 1e-4 else None

        breath_delta: Dict[int, float] = {}
        if self._breathing_active and b >= 0.95 and self._squat_depth < 0.02:
            br = math.sin(2.0 * math.pi * 0.28 * self.sim_t)
            if "waist_pitch_joint" in self.act_ids:
                breath_delta[self.act_ids["waist_pitch_joint"]] = 0.008 * br
            if self.held_bimanual is None:
                for s_arm in ("right", "left"):
                    if self.held[s_arm] is None:
                        sgn = -1.0 if s_arm == "right" else 1.0
                        breath_delta[self.act_ids[f"{s_arm}_shoulder_roll_joint"]] = 0.010 * sgn * br
                        breath_delta[self.act_ids[f"{s_arm}_elbow_joint"]] = 0.012 * br

        da12 = self.cfg["default_angles"]
        for _ in range(self.dec):
            ctrl = self.ctrl_state.copy()
            for aid_b, dval in breath_delta.items():
                ctrl[aid_b] += dval
            for n in self.leg_names:
                aid = self.leg_aid[n]
                if st_tgt is not None:
                    ctrl[aid] = (1.0 - b) * self.leg_tgt[n] + b * st_tgt[n]
                else:
                    ctrl[aid] = self.leg_tgt[n]
            self.d.ctrl[:] = ctrl
            mujoco.mj_step(self.m, self.d)
            self._sync_tray_passengers()
            self.step_idx += 1
        if self.held_bimanual == "Tray" and self.tray_passengers:
            mujoco.mj_forward(self.m, self.d)

        self.sim_t = self.step_idx * self.dt
        if b < 0.999:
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
                a_pi = self.policy(torch.from_numpy(obs).unsqueeze(0))
            self.action = a_pi.detach().numpy().squeeze()
            for k, n in enumerate(self.leg_names):
                self.leg_tgt[n] = float(self.action[k] * self.cfg["action_scale"] + da12[k])

        # 记录末端轨迹与躯干姿态遥测
        if self._tracking_motion_side in ("right", "left"):
            self._active_hand_trace.append(self.d.site_xpos[self._grasp_site_id(self._tracking_motion_side)].copy())
        wy_aid = self.act_ids.get("waist_yaw_joint")
        if wy_aid is not None:
            wy_jid = int(self.m.actuator_trnid[wy_aid, 0])
            self._waist_yaw_samples.append(abs(math.degrees(float(self.d.qpos[int(self.m.jnt_qposadr[wy_jid])]))))
        w, x, y, z = self.d.qpos[3:7]
        roll = float(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = float(math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        pitch_rel = pitch - float(self._squat_pitch_target) * float(self._squat_depth)
        self._torso_tilt_samples.append(math.degrees(max(abs(roll), abs(pitch_rel))))
        if b >= 0.95 and self._squat_depth < 0.02:
            self._stand_roll_samples.append(math.degrees(roll))
            self._stand_pitch_samples.append(math.degrees(pitch))

        if (
            self.recorder is None
            and self.perception_mode != "oracle"
            and self.vision_pipeline is not None
            and getattr(self.vision_pipeline, "continuous_monitor", False)
        ):
            try:
                self.vision_pipeline.on_sim_tick_headless(float(self.sim_t))
            except Exception as e:
                if self.vision_map is not None:
                    self.vision_map._eval_sys1_errors = int(getattr(self.vision_map, "_eval_sys1_errors", 0)) + 1
                last_warn = float(getattr(self, "_last_sys1_warn_t", -1e9))
                if (float(self.sim_t) - last_warn) >= 5.0:
                    self._last_sys1_warn_t = float(self.sim_t)
                    import sys as _sys
                    print(f"[WARN][System1 headless @ t={self.sim_t:.1f}s] {type(e).__name__}: {e}", file=_sys.stderr, flush=True)
        if self.recorder is not None:
            self.recorder.maybe_capture(self.d, self.sim_t)

    def hold_station(
        self,
        duration: float,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        act_goals: Optional[Dict[str, float]] = None,
        precise: bool = False,
        interp_mode: str = "min_jerk",
        quiet_stance: Optional[bool] = None,
        idle_breathe: bool = False,
        level_bimanual: bool = False,
    ) -> bool:
        """双足踩实静止或踏步过渡关节执行器目标；支持 min_jerk 单段或 linear 连续样条衔接。"""
        px0, py0, _, pyaw0 = self.robot_pose()
        tx, ty = (px0, py0) if hold_xy is None else hold_xy
        tyaw = pyaw0 if hold_yaw is None else float(hold_yaw)

        d_xy = math.hypot(tx - px0, ty - py0)
        d_yaw = abs(_wrap_pi(tyaw - pyaw0))
        if self._leg_mode == "squat" or self._squat_depth > 0.01:
            use_quiet = True
        elif quiet_stance is not None:
            use_quiet = bool(quiet_stance)
        else:
            use_quiet = bool(d_xy < 0.045 and d_yaw < 0.12 and (duration >= 0.12 or self._leg_mode == "stance"))

        if use_quiet:
            if self._leg_mode not in ("stance", "squat") and not self.enter_quiet_stance():
                return False
        else:
            if not self.exit_stance_to_rl():
                return False

        start_vals: Dict[int, float] = {}
        goal_vals: Dict[int, float] = {}
        if act_goals:
            for aname, val in act_goals.items():
                aid = self.act_ids[aname]
                start_vals[aid] = float(self.ctrl_state[aid])
                goal_vals[aid] = float(val)

        n_ticks = max(1, int(round(duration / (self.dec * self.dt))))
        prev_breathe = self._breathing_active
        self._breathing_active = bool(
            idle_breathe and use_quiet and self._leg_mode == "stance"
            and self._squat_depth < 0.02 and self.held_bimanual is None
        )
        try:
            for i in range(n_ticks):
                u = (i + 1) / float(n_ticks)
                alpha = u if interp_mode == "linear" else min_jerk(u)
                for aid, gval in goal_vals.items():
                    self.ctrl_state[aid] = (1.0 - alpha) * start_vals[aid] + alpha * gval
                if level_bimanual and (not goal_vals) and self.held_bimanual is not None and self.held_bimanual_info is not None:
                    self._update_walking_arm_control(i)

                if use_quiet:
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                else:
                    px, py, _, pyaw = self.robot_pose()
                    dx_w, dy_w = tx - px, ty - py
                    c, s = math.cos(pyaw), math.sin(pyaw)
                    ex = c * dx_w + s * dy_w
                    ey = -s * dx_w + c * dy_w
                    eyaw = _wrap_pi(tyaw - pyaw)

                    if level_bimanual:
                        vx = float(np.clip(0.85 * ex, -0.28, 0.18))
                        vy = float(np.clip(0.85 * ey, -0.14, 0.14))
                        vyaw = float(np.clip(0.95 * eyaw, -0.35, 0.35))
                        step_a = 0.25
                    elif precise:
                        vx = float(np.clip(1.20 * ex, -0.30, 0.30))
                        vy = float(np.clip(1.20 * ey, -0.24, 0.24))
                        vyaw = float(np.clip(1.20 * eyaw, -0.50, 0.50))
                        step_a = 0.70
                    else:
                        ex_eff = 0.0 if abs(ex) < 0.035 else ex
                        ey_eff = 0.0 if abs(ey) < 0.035 else ey
                        eyaw_eff = 0.0 if abs(eyaw) < 0.07 else eyaw
                        vx = float(np.clip(0.65 * ex_eff, -0.18, 0.18))
                        vy = float(np.clip(0.65 * ey_eff, -0.18, 0.18))
                        vyaw = float(np.clip(0.85 * eyaw_eff, -0.35, 0.35))
                        step_a = 0.35

                    self.step_tick(vx, vy, vyaw, smooth_alpha=step_a)
                if not self.is_stable():
                    return False
            return True
        finally:
            self._breathing_active = prev_breathe

    # ------------------------------------------------------------------ 导航控制
    def walk_to_pose(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float,
        waypoints: List[Tuple[float, float]],
        timeout_s: float = 30.0,
    ) -> Tuple[bool, Optional[str], str]:
        """沿 A* 航点走至停靠位 (target_xy, target_yaw)，行走期间屏蔽未持握物体防手指误碰移位。"""
        live_sys1 = self.vision_pipeline is not None and getattr(self.vision_pipeline, "continuous_monitor", False)
        if self.perception_mode != "oracle" and not live_sys1:
            self.set_vision_overlay([])
        held_all = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        single_held = [oname for oname in self.held_objects()] if self.held_bimanual is None else []
        walk_shield_objs = [oname for oname in self.meta["objects"] if oname not in held_all]
        iso_single = bool(single_held)
        for oname in walk_shield_objs:
            self._set_obj_collision(oname, enabled=True, ignore_hand=True, ignore_held=iso_single)
        for oname in single_held:
            self._set_obj_collision(oname, enabled=True, held_env=True, ignore_other_objs=True)
        try:
            return self._walk_to_pose_impl(target_xy, target_yaw, waypoints, timeout_s=timeout_s)
        finally:
            carry_tray_phys = set(self.objects_on_tray()) if self.held_bimanual == "Tray" else set()
            for oname in walk_shield_objs:
                if oname not in carry_tray_phys:
                    self._set_obj_collision(oname, enabled=True, ignore_hand=False)
            for oname in single_held:
                if self.is_holding(oname):
                    self._set_obj_collision(oname, enabled=True, held_env=True, ignore_other_objs=False)

    def _walk_to_pose_impl(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float,
        waypoints: List[Tuple[float, float]],
        timeout_s: float = 30.0,
    ) -> Tuple[bool, Optional[str], str]:
        """沿 A* 航点走至停靠位 (target_xy, target_yaw)，含退让、卡死与摔倒监测。"""
        if not waypoints:
            waypoints = [target_xy]

        if not self.exit_stance_to_rl():
            return False, "ROBOT_FALLEN", "切换行走步态时失稳"

        px0, py0, _, pyaw0 = self.robot_pose()
        gx_f, gy_f = waypoints[-1]
        dist0 = math.hypot(gx_f - px0, gy_f - py0)
        eyaw0 = _wrap_pi(math.atan2(gy_f - py0, gx_f - px0) - pyaw0)
        if dist0 > 0.55 and abs(eyaw0) > 0.85:
            n_back = 85 if self.held_object is not None else 50
            v_back_base = -0.11 if self.held_bimanual == "Tray" else (-0.30 if self.held_object is not None else -0.28)
            bk_alpha = 0.24 if self.held_bimanual == "Tray" else 0.55
            for bk_i in range(n_back):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "离开停靠位退让时摔倒"
                if self.held_bimanual is not None or any(self.held.values()):
                    self._update_walking_arm_control(bk_i)
                v_bk = min_jerk(min(1.0, (bk_i + 1) / 35.0)) * v_back_base if self.held_bimanual == "Tray" else v_back_base
                self.step_tick(v_bk, 0.0, 0.0, smooth_alpha=bk_alpha)
            # 退让后丢弃紧邻旧起点 (px0, py0) 的过时首航点，避免走回紧贴家具/门框的停靠位
            waypoints = list(waypoints)
            while len(waypoints) > 1 and math.hypot(waypoints[0][0] - px0, waypoints[0][1] - py0) < 0.45:
                waypoints.pop(0)

        est_len = 0.0
        prev_pt = (px0, py0)
        for wp in waypoints:
            est_len += math.hypot(wp[0] - prev_pt[0], wp[1] - prev_pt[1])
            prev_pt = wp
        eff_timeout = max(float(timeout_s), 18.0 + est_len * 4.5)

        tick_dt = self.dec * self.dt
        max_ticks = int(round(eff_timeout / tick_dt))
        ramp_ticks = max(1, int(round(0.35 / tick_dt)))
        wp_idx = 0
        stuck_win: List[Tuple[float, float, float]] = []
        last_wp_idx = -1
        int_ex = 0.0
        int_ey = 0.0
        int_eyaw = 0.0
        turning_stop_active = False

        for tick_i in range(max_ticks):
            if not self.is_stable():
                return False, "ROBOT_FALLEN", "行进中人形机器人失稳摔倒"

            px, py, _, pyaw = self.robot_pose()
            is_final = (wp_idx == len(waypoints) - 1)
            wx, wy = waypoints[wp_idx]
            dx_w, dy_w = wx - px, wy - py
            dist = math.hypot(dx_w, dy_w)

            if not is_final and dist < 0.30:
                wp_idx += 1
                continue

            if wp_idx != last_wp_idx:
                stuck_win = []
                last_wp_idx = wp_idx

            c, s = math.cos(pyaw), math.sin(pyaw)
            ex = c * dx_w + s * dy_w
            ey = -s * dx_w + c * dy_w

            if is_final and dist <= 1.05:
                path_yaw = math.atan2(dy_w, dx_w) if dist > 0.20 else target_yaw
                alpha_yaw = min_jerk((1.05 - dist) / 0.80)
                blended_yaw = _wrap_pi(path_yaw + alpha_yaw * _wrap_pi(target_yaw - path_yaw))
                eyaw = _wrap_pi((target_yaw if dist <= 0.30 else blended_yaw) - pyaw)
                if dist < 0.055 and abs(_wrap_pi(target_yaw - pyaw)) < 0.14:
                    arrive_goals: Dict[str, float] = {}
                    if self.held_bimanual is None:
                        arrive_goals["waist_yaw_joint"] = 0.0
                        for s_arm in ("right", "left"):
                            if self.held[s_arm] is None:
                                arrive_goals.update(strip_waist(self._arm_stand(s_arm)))
                                arrive_goals.update(self._hand_relaxed(s_arm))
                    ok = self.hold_station(
                        0.36, hold_xy=target_xy, hold_yaw=target_yaw,
                        act_goals=arrive_goals, quiet_stance=True, idle_breathe=True,
                        level_bimanual=(self.held_bimanual is not None),
                    )
                    if not ok:
                        return False, "ROBOT_FALLEN", "停靠稳态调节时摔倒"
                    return True, None, ""
                if dist <= 0.34 and abs(_wrap_pi(target_yaw - pyaw)) > 0.92:
                    if not turning_stop_active:
                        self._turn_stop_count += 1
                        turning_stop_active = True
                    int_ex = 0.0
                    int_ey = 0.0
                    int_eyaw = 0.0
                    vx, vy, vyaw = 0.0, 0.0, float(np.clip(1.20 * _wrap_pi(target_yaw - pyaw), -0.60, 0.60))
                elif (
                    (self.held_bimanual is not None and dist <= 0.45)
                    or (self.held_bimanual is None and self.held_object is not None and dist <= 0.45)
                ):
                    turning_stop_active = False
                    if ex * int_ex < 0.0:
                        int_ex = 0.0
                    if ey * int_ey < 0.0:
                        int_ey = 0.0
                    if eyaw * int_eyaw < 0.0:
                        int_eyaw = 0.0
                    int_ex = float(np.clip(int_ex + ex * tick_dt, -0.35, 0.35))
                    int_ey_lim = 0.25 if self.held_bimanual is not None else 0.32
                    int_ey = float(np.clip(int_ey + ey * tick_dt, -int_ey_lim, int_ey_lim))
                    int_eyaw = float(np.clip(int_eyaw + eyaw * tick_dt, -0.35, 0.35))
                    vx = float(np.clip(1.05 * ex + 0.85 * int_ex, -0.38, 0.30))
                    vy_lim = 0.24 if self.held_bimanual is not None else 0.28
                    vy = float(np.clip(1.05 * ey + 0.85 * int_ey, -vy_lim, vy_lim))
                    vyaw = float(np.clip(1.35 * eyaw + 1.05 * int_eyaw, -0.75, 0.75))
                else:
                    turning_stop_active = False
                    vmax_dock = float(np.clip(0.20 + 0.16 * (dist - 0.12) / 0.85, 0.18, 0.36))
                    vx = float(np.clip(0.95 * ex * max(0.25, math.cos(eyaw)), -0.22, vmax_dock))
                    vy = float(np.clip(1.05 * ey, -0.22, 0.22))
                    vyaw = float(np.clip(1.18 * eyaw, -0.58, 0.58))
            else:
                turning_stop_active = False
                int_ex = 0.0
                int_ey = 0.0
                int_eyaw = 0.0
                des_yaw = math.atan2(dy_w, dx_w) if dist > 0.25 else target_yaw
                if (not is_final) and dist < 0.55 and (wp_idx + 1) < len(waypoints):
                    nx_w, ny_w = waypoints[wp_idx + 1]
                    next_yaw = math.atan2(ny_w - wy, nx_w - wx)
                    la_alpha = min_jerk((0.55 - dist) / 0.25)
                    des_yaw = _wrap_pi(des_yaw + la_alpha * _wrap_pi(next_yaw - des_yaw))
                eyaw = _wrap_pi(des_yaw - pyaw)
                turn_thr = 0.72 if (self.held_object is not None and self.held_bimanual is None) else 1.08
                if abs(eyaw) > turn_thr:
                    self._turn_stop_count += 1 if tick_i == 0 else 0
                    vx = -0.10
                    vy = 0.0
                    vyaw = float(np.clip(1.25 * eyaw, -0.75, 0.75))
                else:
                    vmax_f = float(np.clip(0.26 + 0.14 * (dist - 0.65) / 0.50, 0.26, 0.40)) if (is_final and dist <= 1.15) else 0.40
                    vx = float(np.clip(0.85 * ex * max(0.0, math.cos(eyaw)), -0.18, vmax_f))
                    vy = float(np.clip(0.45 * ey, -0.18, 0.18))
                    vyaw = float(np.clip(1.05 * eyaw, -0.60, 0.60))

            if self.held_bimanual == "Tray":
                vx = float(np.clip(vx, -0.34, 0.28))
                vy = float(np.clip(vy, -0.18, 0.18))
                vyaw = float(np.clip(vyaw, -0.42, 0.42))

            if tick_i < ramp_ticks:
                ramp = min_jerk((tick_i + 1) / float(ramp_ticks))
                vx *= ramp
                vy *= ramp
                vyaw *= ramp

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

            self._update_walking_arm_control(tick_i)
            step_alpha = 0.28 if self.held_bimanual == "Tray" else 0.38
            self.step_tick(vx, vy, vyaw, smooth_alpha=step_alpha)

        return False, "NAV_TIMEOUT", f"导航超时 ({eff_timeout:.1f}s)"

    def _update_walking_arm_control(self, tick_i: int) -> None:
        """行走期间协同控制双臂水平托举 (50Hz IK)、单手手腕水平微调与空闲手臂自然摆动。"""
        if self.held_bimanual is not None and self.held_bimanual_info is not None:
            info = self.held_bimanual_info
            _, _, _, cyaw = self.robot_pose()
            pelvis_p = self.d.xpos[self.pelvis_bid]
            p_cp = info["p_carry_in_pelvis"]
            c_y, s_y = math.cos(cyaw), math.sin(cyaw)
            tgt_c = np.array([
                float(pelvis_p[0]) + c_y * float(p_cp[0]) - s_y * float(p_cp[1]),
                float(pelvis_p[1]) + s_y * float(p_cp[0]) + c_y * float(p_cp[1]),
                float(pelvis_p[2]) + float(p_cp[2]),
            ], dtype=float)
            yaw_obj = cyaw + float(info.get("yaw_rel_obj", 0.0))
            co, so = math.cos(yaw_obj), math.sin(yaw_obj)
            R_lvl = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            tgt_L = tgt_c + R_lvl @ info["p_L_in_obj"]
            seed_bi = {jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL}
            ik_lvl = solve_bimanual_ik(
                self.m, self.d, tgt_c, tgt_L,
                p_local_R=info["p_rel_R"], q_local_R=info["q_rel_R"],
                p_local_L=self._hand_anchor_local("left"), q_local_L=info["q_rel_L"],
                target_R_R=R_lvl, target_R_L=R_lvl,
                ori_weight=1.05, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                q_seed=seed_bi, max_iters=14,
            )
            if ik_lvl["ok"] or ik_lvl["err_m"] < 0.08:
                nom = self.bimanual_carry_goals or {}
                sb = float(np.clip(self._stance_blend, 0.0, 1.0)) if self._leg_mode == "stance" else 0.0
                ff_gain = 0.66 - 0.36 * sb
                ff_lim = 0.055 - 0.025 * sb
                alpha_c = 0.56 - 0.31 * sb
                for jn, v_ik in ik_lvl["q_targets"].items():
                    aid = self.act_ids[jn]
                    q_cur = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                    droop_ff = float(np.clip(ff_gain * (float(self.ctrl_state[aid]) - q_cur), -ff_lim, ff_lim))
                    v_ref = float(nom.get(jn, v_ik))
                    v_cmd = float(np.clip(float(v_ik) + droop_ff, v_ref - 0.55, v_ref + 0.55))
                    self.ctrl_state[aid] = (1.0 - alpha_c) * float(self.ctrl_state[aid]) + alpha_c * v_cmd
            return

        spd = min(1.0, math.hypot(float(self.cmd_smooth[0]), float(self.cmd_smooth[1])) / 0.35)
        phi = 2.0 * math.pi * ((self.sim_t % 0.8) / 0.8)
        both_single = (self.held["right"] is not None and self.held["left"] is not None)
        if not both_single:
            self.ctrl_state[self.act_ids["waist_yaw_joint"]] = (0.04 if any(self.held.values()) else 0.055) * spd * math.sin(phi)
        q_pel = self.d.qpos[3:7]
        w, x, y, z = float(q_pel[0]), float(q_pel[1]), float(q_pel[2]), float(q_pel[3])
        torso_roll = math.asin(float(np.clip(2.0 * (w * x + y * z), -1.0, 1.0)))
        torso_pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        for s_arm in ("right", "left"):
            if self.held[s_arm] is None:
                sgn = 1.0 if s_arm == "right" else -1.0
                self.ctrl_state[self.act_ids[f"{s_arm}_shoulder_pitch_joint"]] = 0.14 + 0.28 * spd * math.sin(phi) * sgn
                self.ctrl_state[self.act_ids[f"{s_arm}_shoulder_roll_joint"]] = -0.16 * sgn
                self.ctrl_state[self.act_ids[f"{s_arm}_shoulder_yaw_joint"]] = 0.06 * sgn
                self.ctrl_state[self.act_ids[f"{s_arm}_elbow_joint"]] = 1.04 - 0.22 * spd * max(0.0, -math.sin(phi) * sgn)
                self.ctrl_state[self.act_ids[f"{s_arm}_wrist_roll_joint"]] = -0.12 * sgn
                for jh, vh in self._hand_relaxed(s_arm).items():
                    self.ctrl_state[self.act_ids[jh]] = vh
            else:
                nom_s = self.single_carry_goals.get(s_arm) or strip_waist(self._arm_carry(s_arm))
                for jn, v_nom in nom_s.items():
                    self.ctrl_state[self.act_ids[jn]] = float(v_nom)
                wp_j = f"{s_arm}_wrist_pitch_joint"
                wr_j = f"{s_arm}_wrist_roll_joint"
                self.ctrl_state[self.act_ids[wp_j]] = float(nom_s.get(wp_j, 0.0)) + float(np.clip(-0.55 * torso_pitch, -0.18, 0.18))
                self.ctrl_state[self.act_ids[wr_j]] = float(nom_s.get(wr_j, 0.0)) + float(np.clip(-0.55 * torso_roll, -0.18, 0.18))

    def _solve_single_carry_arm(self, side: str, p_rel: np.ndarray, q_rel: np.ndarray) -> Dict[str, float]:
        """求解单手胸前自然屈肘(~60°-70°)直立携带姿，超限时退回屈肘携行姿态。"""
        _, _, _, pyaw = self.robot_pose()
        pelvis_p = self.d.xpos[self.pelvis_bid]
        c, s = math.cos(pyaw), math.sin(pyaw)
        lat_y = -0.25 if side == "right" else 0.25
        carry_pt = np.array([
            float(pelvis_p[0]) + c * 0.36 - s * lat_y,
            float(pelvis_p[1]) + s * 0.36 + c * lat_y,
            float(pelvis_p[2]) + 0.20,
        ], dtype=float)
        q_nat_carry = Q_NATURAL_SINGLE_CARRY_RIGHT if side == "right" else Q_NATURAL_SINGLE_CARRY_LEFT
        ik_c = solve_arm_ik(
            self.m, self.d, carry_pt, side=side,
            p_local_in_hand=p_rel, q_local_in_hand=q_rel,
            upright_weight=0.35,
            target_z_axis=np.array([0.0, 0.0, 1.0], dtype=float),
            q_seed=self._arm_carry(side),
            q_nat_override=q_nat_carry,
            lock_waist=True,
        )
        if ik_c["ok"]:
            arm_q = strip_waist(ik_c["q_targets"])
            if -0.35 <= arm_q.get(f"{side}_elbow_joint", 1.5) <= 0.65:
                return arm_q
        return {k: float(v) for k, v in strip_waist(self._arm_carry(side)).items()}

    def _flush_hand_jerk_trace(self):
        """从 50Hz 末端轨迹样本计算三维急动度均值并归档。"""
        pts = self._active_hand_trace
        self._active_hand_trace = []
        self._tracking_motion_side = None
        if len(pts) < 5:
            return
        dt_50 = float(self.dec * self.dt)
        arr = np.asarray(pts, dtype=float)
        jrk = np.diff(arr, n=3, axis=0) / (dt_50 ** 3)
        norms = np.linalg.norm(jrk, axis=1)
        if norms.size > 0:
            self._hand_jerk_samples.extend(float(v) for v in norms)

    def _interp_spline_point(self, pts: List[np.ndarray], s: float) -> np.ndarray:
        """按归一化弧长因子 s in [0, 1] 从密集样条序列中插值空间目标点。"""
        if len(pts) == 1:
            return pts[0]
        idx_f = float(np.clip(s, 0.0, 1.0)) * (len(pts) - 1)
        i0 = min(int(math.floor(idx_f)), len(pts) - 2)
        f = idx_f - i0
        return (1.0 - f) * pts[i0] + f * pts[i0 + 1]

    # ------------------------------------------------------------------ 笛卡尔连续样条轨迹辅助
    def _move_arm_cartesian(
        self,
        waypoints: List[np.ndarray],
        step_dur: float = 0.28,
        side: str = "right",
        p_local: Optional[np.ndarray] = None,
        q_local: Optional[np.ndarray] = None,
        upright_weight: float = 0.0,
        target_z_axis: Optional[np.ndarray] = None,
        target_R: Optional[np.ndarray] = None,
        ori_weight: float = 0.0,
        q_nat_override: Optional[np.ndarray] = None,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        extra_goals: Optional[Dict[str, float]] = None,
        continuous: bool = True,
        coarticulate_goals: Optional[Dict[str, float]] = None,
        progressive_hand: Optional[Tuple[Dict[str, float], Dict[str, float], np.ndarray]] = None,
        gaze_anticipate: bool = True,
        quiet_stance: Optional[bool] = None,
    ) -> Tuple[bool, Optional[Dict], Optional[str], str]:
        """在实时物理状态上生成 Catmull-Rom 连续样条 + 全局 min_jerk 速度曲线与先看后伸/渐进指型协同。"""
        if not waypoints:
            return True, None, None, ""
        cur_p = self.d.site_xpos[self._grasp_site_id(side)].copy() if p_local is None else (
            self.d.xpos[self._hand_body_id(side)] + self.d.xmat[self._hand_body_id(side)].reshape(3, 3) @ p_local
        )

        self._active_hand_trace = [self.d.site_xpos[self._grasp_site_id(side)].copy()]
        self._tracking_motion_side = side

        other = "left" if side == "right" else "right"

        def _compensate_other_held(goal_dict: Dict[str, float]) -> None:
            if self.held[other] is None:
                return
            wp_v = max(0.0, float(goal_dict.get("waist_pitch_joint", 0.0)))
            other_sp = f"{other}_shoulder_pitch_joint"
            if wp_v > 1e-4 and other_sp in goal_dict:
                jid_sp = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, other_sp)
                lo_sp, hi_sp = float(self.m.jnt_range[jid_sp, 0]), float(self.m.jnt_range[jid_sp, 1])
                goal_dict[other_sp] = float(np.clip(float(goal_dict[other_sp]) - 0.90 * wp_v, lo_sp, hi_sp))
        dynamic_cb = (
            self.held[other] is None
            and self.held_bimanual is None
            and self._squat_depth < 0.05
            and self._leg_mode != "squat"
        )
        rx0, ry0, _, ryaw0 = self.robot_pose()

        def _prog_hand_for_pt(pt: np.ndarray) -> Optional[Dict[str, float]]:
            if progressive_hand is None:
                return None
            h_open, h_grasp, tgt_pt = progressive_hand
            d_obj = float(np.linalg.norm(np.asarray(pt, dtype=float) - tgt_pt))
            if d_obj >= 0.26:
                return h_open
            frac = min_jerk((0.26 - d_obj) / 0.20) * 0.42
            return blend_hand_pose(h_open, h_grasp, frac)

        q_seed = None
        last_ik = None
        try:
            if continuous and len(waypoints) >= 2:
                pts = [np.asarray(w, dtype=float) for w in waypoints]
                if gaze_anticipate and self._squat_depth < 0.05 and self._leg_mode != "squat":
                    aim_pt = pts[-1]
                    ang_aim = math.atan2(float(aim_pt[1]) - ry0, float(aim_pt[0]) - rx0)
                    bearing = _wrap_pi(ang_aim - ryaw0)
                    lead_yaw = float(np.clip(0.45 * bearing, -0.26, 0.26))
                    lead_pitch = 0.05 if float(aim_pt[2]) < 0.85 else 0.015
                    if abs(lead_yaw) > 0.04:
                        self.hold_station(
                            0.14, hold_xy=hold_xy, hold_yaw=hold_yaw,
                            act_goals={"waist_yaw_joint": lead_yaw, "waist_pitch_joint": lead_pitch},
                            precise=True, quiet_stance=(False if quiet_stance is False else True),
                        )
                # 1) 先用实时状态求解首点（避免 ARM_STAND 胯部姿态强行约束在直线插值中），平滑抬臂至首点
                ik0 = solve_arm_ik(
                    self.m, self.d, pts[0], side=side,
                    p_local_in_hand=p_local, q_local_in_hand=q_local,
                    upright_weight=upright_weight, target_z_axis=target_z_axis,
                    target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=None,
                )
                if not ik0["ok"]:
                    q_live_seed = {
                        jn: float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                        for jn in ik0["q_targets"]
                    }
                    ik0_alt = solve_arm_ik(
                        self.m, self.d, pts[0], side=side,
                        p_local_in_hand=p_local, q_local_in_hand=q_local,
                        upright_weight=upright_weight, target_z_axis=target_z_axis,
                        target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=q_live_seed,
                    )
                    if ik0_alt["ok"] or ik0_alt["err_m"] < ik0["err_m"]:
                        ik0 = ik0_alt
                if not ik0["ok"]:
                    return False, ik0, "OUT_OF_REACH", f"手臂首点 IK 不可达 (err={ik0['err_m']:.3f}m)"
                q_seed = ik0["q_targets"]
                g0 = dict(ik0["q_targets"])
                if extra_goals:
                    g0.update(extra_goals)
                _compensate_other_held(g0)
                if dynamic_cb:
                    dx, dy = float(pts[0][0]) - rx0, float(pts[0][1]) - ry0
                    g0.update(counterbalance_arm_goals(other, math.cos(ryaw0) * dx + math.sin(ryaw0) * dy, -math.sin(ryaw0) * dx + math.cos(ryaw0) * dy))
                ph0 = _prog_hand_for_pt(pts[0])
                if ph0:
                    g0.update(ph0)
                elif coarticulate_goals:
                    g0.update(coarticulate_goals)
                if not self.hold_station(max(0.42, float(step_dur)), hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=g0, precise=True, quiet_stance=quiet_stance):
                    return False, ik0, "ROBOT_FALLEN", "抬臂至轨迹起点时失稳"

                # 2) 再以 Catmull-Rom 连续样条 + 全局 min_jerk 平滑贯穿后续所有关键点（段间不停顿）
                dense = [pts[0]] + sample_catmull_rom_spline(pts, samples_per_seg=4)
                total_dur = max(0.40, float(step_dur) * (len(waypoints) - 1))
                n_knots = max((len(waypoints) - 1) * 4, int(round(total_dur / 0.08)))
                knot_dur = total_dur / float(n_knots)

                for k in range(1, n_knots + 1):
                    s = min_jerk(k / float(n_knots))
                    wp = self._interp_spline_point(dense, s)
                    ik = solve_arm_ik(
                        self.m, self.d, wp, side=side,
                        p_local_in_hand=p_local, q_local_in_hand=q_local,
                        upright_weight=upright_weight, target_z_axis=target_z_axis,
                        target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=q_seed,
                    )
                    if (not ik["ok"]) and (q_seed is not None):
                        ik = solve_arm_ik(
                            self.m, self.d, wp, side=side,
                            p_local_in_hand=p_local, q_local_in_hand=q_local,
                            upright_weight=upright_weight, target_z_axis=target_z_axis,
                            target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=None,
                        )
                    last_ik = ik
                    is_last = (k == n_knots)
                    if (is_last and not ik["ok"]) or (not is_last and ik["err_m"] > 0.22):
                        return False, ik, "OUT_OF_REACH", f"手臂连续样条轨迹 IK 不可达 (err={ik['err_m']:.3f}m)"
                    q_seed = ik["q_targets"]
                    goals = dict(ik["q_targets"])
                    if extra_goals:
                        goals.update(extra_goals)
                    _compensate_other_held(goals)
                    if dynamic_cb:
                        dx, dy = float(wp[0]) - rx0, float(wp[1]) - ry0
                        r_fwd = math.cos(ryaw0) * dx + math.sin(ryaw0) * dy
                        r_lat = -math.sin(ryaw0) * dx + math.cos(ryaw0) * dy
                        goals.update(counterbalance_arm_goals(other, r_fwd, r_lat))
                    ph_k = _prog_hand_for_pt(wp)
                    if ph_k:
                        goals.update(ph_k)
                    elif coarticulate_goals:
                        goals.update(coarticulate_goals)
                    if not self.hold_station(knot_dur, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=quiet_stance):
                        return False, ik, "ROBOT_FALLEN", "执行机械臂连续样条轨迹时失稳"
                return True, last_ik, None, ""

            for idx_w, wp in enumerate(waypoints):
                ik = solve_arm_ik(
                    self.m, self.d, wp, side=side,
                    p_local_in_hand=p_local, q_local_in_hand=q_local,
                    upright_weight=upright_weight, target_z_axis=target_z_axis,
                    target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=q_seed,
                )
                if (not ik["ok"]) and (q_seed is not None):
                    ik = solve_arm_ik(
                        self.m, self.d, wp, side=side,
                        p_local_in_hand=p_local, q_local_in_hand=q_local,
                        upright_weight=upright_weight, target_z_axis=target_z_axis,
                        target_R=target_R, ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=None,
                    )
                last_ik = ik
                if not ik["ok"]:
                    return False, ik, "OUT_OF_REACH", f"手臂分段轨迹 IK 不可达 (err={ik['err_m']:.3f}m)"
                q_seed = ik["q_targets"]
                goals = dict(ik["q_targets"])
                if extra_goals:
                    goals.update(extra_goals)
                _compensate_other_held(goals)
                if idx_w == 0 and coarticulate_goals:
                    goals.update(coarticulate_goals)
                if not self.hold_station(max(float(step_dur), 0.56 if len(waypoints) == 1 else float(step_dur)), hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=goals, precise=True, quiet_stance=quiet_stance):
                    return False, ik, "ROBOT_FALLEN", "执行机械臂笛卡尔轨迹时失稳"
            return True, last_ik, None, ""
        finally:
            self._flush_hand_jerk_trace()

    def _move_bimanual_cartesian(
        self,
        waypoints_rl: List[Tuple[np.ndarray, np.ndarray]],
        step_dur: float = 0.38,
        p_local_R: Optional[np.ndarray] = None,
        q_local_R: Optional[np.ndarray] = None,
        p_local_L: Optional[np.ndarray] = None,
        q_local_L: Optional[np.ndarray] = None,
        upright_weight: float = 0.25,
        target_z_R: Optional[np.ndarray] = None,
        target_z_L: Optional[np.ndarray] = None,
        target_R_R: Optional[np.ndarray] = None,
        target_R_L: Optional[np.ndarray] = None,
        ori_weight: float = 0.0,
        q_nat_override: Optional[np.ndarray] = None,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        extra_goals: Optional[Dict[str, float]] = None,
        continuous: bool = True,
        quiet_stance: Optional[bool] = None,
    ) -> Tuple[bool, Optional[Dict], Optional[str], str]:
        """在实时物理状态上生成双臂 16-DoF 连续样条轨迹并以全局 min_jerk 平滑执行。"""
        if not waypoints_rl:
            return True, None, None, ""
        self._active_hand_trace = [self.d.site_xpos[self.r_grasp_sid].copy()]
        self._tracking_motion_side = "right"
        q_seed = None
        last_ik = None
        try:
            if continuous and len(waypoints_rl) >= 2:
                pts_r = [np.asarray(w[0], dtype=float) for w in waypoints_rl]
                pts_l = [np.asarray(w[1], dtype=float) for w in waypoints_rl]
                ik0 = solve_bimanual_ik(
                    self.m, self.d, pts_r[0], pts_l[0],
                    p_local_R=p_local_R, q_local_R=q_local_R,
                    p_local_L=p_local_L, q_local_L=q_local_L,
                    upright_weight=upright_weight,
                    target_z_R=target_z_R, target_z_L=target_z_L,
                    target_R_R=target_R_R, target_R_L=target_R_L,
                    ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=None,
                )
                if not ik0["ok"]:
                    return False, ik0, "OUT_OF_REACH", f"双臂首点 IK 不可达 (errR={ik0['err_R']:.3f}, errL={ik0['err_L']:.3f})"
                q_seed = ik0["q_targets"]
                g0 = dict(ik0["q_targets"])
                if extra_goals:
                    g0.update(extra_goals)
                if not self.hold_station(max(0.48, float(step_dur)), hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=g0, precise=True, quiet_stance=quiet_stance):
                    return False, ik0, "ROBOT_FALLEN", "抬臂至双臂轨迹起点时失稳"

                dense_r = [pts_r[0]] + sample_catmull_rom_spline(pts_r, samples_per_seg=4)
                dense_l = [pts_l[0]] + sample_catmull_rom_spline(pts_l, samples_per_seg=4)
                total_dur = max(0.42, float(step_dur) * (len(waypoints_rl) - 1))
                n_knots = max((len(waypoints_rl) - 1) * 4, int(round(total_dur / 0.08)))
                knot_dur = total_dur / float(n_knots)

                for k in range(1, n_knots + 1):
                    s = min_jerk(k / float(n_knots))
                    tgt_r = self._interp_spline_point(dense_r, s)
                    tgt_l = self._interp_spline_point(dense_l, s)
                    ik = solve_bimanual_ik(
                        self.m, self.d, tgt_r, tgt_l,
                        p_local_R=p_local_R, q_local_R=q_local_R,
                        p_local_L=p_local_L, q_local_L=q_local_L,
                        upright_weight=upright_weight,
                        target_z_R=target_z_R, target_z_L=target_z_L,
                        target_R_R=target_R_R, target_R_L=target_R_L,
                        ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=q_seed,
                    )
                    if (not ik["ok"]) and (q_seed is not None):
                        ik = solve_bimanual_ik(
                            self.m, self.d, tgt_r, tgt_l,
                            p_local_R=p_local_R, q_local_R=q_local_R,
                            p_local_L=p_local_L, q_local_L=q_local_L,
                            upright_weight=upright_weight,
                            target_z_R=target_z_R, target_z_L=target_z_L,
                            target_R_R=target_R_R, target_R_L=target_R_L,
                            ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=None,
                        )
                    last_ik = ik
                    if not ik["ok"]:
                        return False, ik, "OUT_OF_REACH", f"双臂耦合样条 IK 不可达 (errR={ik['err_R']:.3f}, errL={ik['err_L']:.3f})"
                    q_seed = ik["q_targets"]
                    goals = dict(ik["q_targets"])
                    if extra_goals:
                        goals.update(extra_goals)
                    if not self.hold_station(knot_dur, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=quiet_stance):
                        return False, ik, "ROBOT_FALLEN", "执行双臂连续协同轨迹时失稳"
                return True, last_ik, None, ""

            for tgt_r, tgt_l in waypoints_rl:
                ik = solve_bimanual_ik(
                    self.m, self.d, tgt_r, tgt_l,
                    p_local_R=p_local_R, q_local_R=q_local_R,
                    p_local_L=p_local_L, q_local_L=q_local_L,
                    upright_weight=upright_weight,
                    target_z_R=target_z_R, target_z_L=target_z_L,
                    target_R_R=target_R_R, target_R_L=target_R_L,
                    ori_weight=ori_weight, q_nat_override=q_nat_override, q_seed=q_seed,
                )
                last_ik = ik
                if not ik["ok"]:
                    return False, ik, "OUT_OF_REACH", f"双臂耦合 IK 不可达 (errR={ik['err_R']:.3f}, errL={ik['err_L']:.3f})"
                q_seed = ik["q_targets"]
                goals = dict(ik["q_targets"])
                if extra_goals:
                    goals.update(extra_goals)
                if not self.hold_station(step_dur, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=goals, precise=True, quiet_stance=quiet_stance):
                    return False, ik, "ROBOT_FALLEN", "执行双臂协同轨迹时失稳"
            return True, last_ik, None, ""
        finally:
            self._flush_hand_jerk_trace()

    def _safe_retract_to_stand(self, px: float, py: float, pyaw: float, side: str = "right"):
        if side == "both":
            goals_w = {**ARM_WITHDRAW, **strip_waist(LEFT_ARM_WITHDRAW), **HAND_RELAXED, **HAND_RELAXED_LEFT,
                       "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
            goals_s = {**ARM_STAND, **LEFT_ARM_STAND, **HAND_RELAXED, **HAND_RELAXED_LEFT,
                       "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
        else:
            other = self.other_arm_hold_goals(side)
            goals_w = {**other, **strip_waist(self._arm_withdraw(side)), **self._hand_relaxed(side),
                       "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
            goals_s = {**other, **strip_waist(self._arm_stand(side)), **self._hand_relaxed(side),
                       "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
        self.hold_station(0.35, hold_xy=(px, py), hold_yaw=pyaw, act_goals=goals_w, quiet_stance=True)
        self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals=goals_s, quiet_stance=True, idle_breathe=True)

    def _step_compliant_finger_groups(
        self,
        side: str,
        obj_geoms: Set[int],
        start_pose: Dict[str, float],
        target_pose: Dict[str, float],
        locked: Dict[str, float],
        alpha: float,
    ) -> None:
        """单步检测五指与物体真实几何接触，触物即软锁关节目标防止穿模。"""
        fg_map = self.finger_geom_groups[side]
        act_map = self.finger_act_groups[side]
        for fg, act_joints in act_map.items():
            if all(jn in locked for jn in act_joints):
                continue
            fg_geoms = fg_map[fg]
            hit = False
            for ci in range(int(self.d.ncon)):
                con = self.d.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if ((g1 in fg_geoms and g2 in obj_geoms) or (g2 in fg_geoms and g1 in obj_geoms)) and float(con.dist) <= 0.0025:
                    hit = True
                    break
            if hit:
                for jn in act_joints:
                    if jn not in target_pose:
                        continue
                    q_cur = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                    tgt = float(target_pose[jn])
                    s0 = float(start_pose[jn])
                    if tgt >= s0:
                        locked[jn] = min(tgt, max(s0, q_cur + 0.045))
                    else:
                        locked[jn] = max(tgt, min(s0, q_cur - 0.045))
        for jn, tgt in target_pose.items():
            aid = self.act_ids[jn]
            if jn in locked:
                self.ctrl_state[aid] = locked[jn]
            else:
                self.ctrl_state[aid] = (1.0 - alpha) * start_pose[jn] + alpha * float(tgt)

    def _close_hand_compliant(
        self,
        side: str,
        obj_name: str,
        target_pose: Dict[str, float],
        duration: float = 0.38,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        extra_goals: Optional[Dict[str, float]] = None,
        quiet_stance: bool = True,
    ) -> bool:
        """接触感知柔顺五指闭合：打开目标物手-物碰撞，单指触物即止防压碎/穿模。"""
        if extra_goals:
            if not self.hold_station(0.04, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=extra_goals, precise=True, quiet_stance=quiet_stance):
                return False
        elif quiet_stance and self._leg_mode not in ("stance", "squat"):
            if not self.enter_quiet_stance():
                return False
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        obj_geoms = self.obj_geom_sets[obj_name]
        hand_bid = self.r_hand_bid if side == "right" else self.l_hand_bid
        hand_all: Set[int] = {g for gset in self.finger_geom_groups[side].values() for g in gset}
        hand_all.update(
            g for g in range(self.m.ngeom)
            if int(self.m.geom_bodyid[g]) == hand_bid and int(self.m.geom_group[g]) == 3
        )
        mujoco.mj_collision(self.m, self.d)
        init_min_dist = 1.0
        for ci in range(int(self.d.ncon)):
            con = self.d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in hand_all and g2 in obj_geoms) or (g2 in hand_all and g1 in obj_geoms):
                init_min_dist = min(init_min_dist, float(con.dist))
        if init_min_dist < -0.004:
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        start_pose = {jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in target_pose}
        locked: Dict[str, float] = {}
        n_ticks = max(2, int(round(duration / (self.dec * self.dt))))
        for i in range(n_ticks):
            alpha = min_jerk((i + 1) / float(n_ticks))
            self._step_compliant_finger_groups(side, obj_geoms, start_pose, target_pose, locked, alpha)
            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
            if not self.is_stable():
                return False
        return True

    def _close_hands_compliant_bimanual(
        self,
        obj_name: str,
        pose_r: Dict[str, float],
        pose_l: Dict[str, float],
        duration: float = 0.42,
        hold_xy: Optional[Tuple[float, float]] = None,
        hold_yaw: Optional[float] = None,
        extra_goals: Optional[Dict[str, float]] = None,
        quiet_stance: bool = True,
    ) -> bool:
        """双手同步接触感知柔顺五指闭合（专用于托盘盘缘/双耳锅/提篮）。"""
        if extra_goals:
            if not self.hold_station(0.04, hold_xy=hold_xy, hold_yaw=hold_yaw, act_goals=extra_goals, precise=True, quiet_stance=quiet_stance):
                return False
        elif quiet_stance and self._leg_mode not in ("stance", "squat"):
            if not self.enter_quiet_stance():
                return False
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        obj_geoms = self.obj_geom_sets[obj_name]
        start_r = {jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in pose_r}
        start_l = {jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in pose_l}
        lock_r: Dict[str, float] = {}
        lock_l: Dict[str, float] = {}
        n_ticks = max(2, int(round(duration / (self.dec * self.dt))))
        for i in range(n_ticks):
            alpha = min_jerk((i + 1) / float(n_ticks))
            self._step_compliant_finger_groups("right", obj_geoms, start_r, pose_r, lock_r, alpha)
            self._step_compliant_finger_groups("left", obj_geoms, start_l, pose_l, lock_l, alpha)
            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
            if not self.is_stable():
                return False
        return True

    def _detach_object_weld(self, obj_name: str, side: Optional[str] = None):
        """解焊并恢复物体与手掌之间的全部物理碰撞。"""
        ometa = self.meta["objects"][obj_name]
        s = side or self.hand_holding(obj_name) or "right"
        if s == "both":
            for key in ("weld_R", "connect_L"):
                eid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[key])
                if eid >= 0:
                    self.d.eq_active[eid] = 0
            self.held_bimanual = None
            self.held_bimanual_info = None
            self.bimanual_carry_goals = None
            self.held = {"right": None, "left": None}
            self.held_rel_pose = {"right": None, "left": None}
            self.single_carry_goals = {"right": None, "left": None}
        else:
            weld_key = "weld_R" if s == "right" else "weld_L"
            eid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[weld_key])
            if eid >= 0:
                self.d.eq_active[eid] = 0
            self.held[s] = None
            self.held_rel_pose[s] = None
            self.single_carry_goals[s] = None
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
        self._sync_hud()

    # ------------------------------------------------------------------ B: 无撞臂零瞬移抓放 (双臂独立 + 双手协同端持)
    def execute_pickup(
        self,
        obj_name: str,
        side: str = "auto",
        target_pos_override: Optional[np.ndarray] = None,
        target_rec_override: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        ometa = self.meta["objects"][obj_name]
        if ometa.get("requires_bimanual") or side == "both":
            return self.execute_pickup_bimanual(
                obj_name,
                target_pos_override=target_pos_override,
                target_rec_override=target_rec_override,
            )

        if self.held_bimanual is not None:
            return False, "ALREADY_HOLDING", f"正双手端持 '{self.held_bimanual}'，请先放下"
        both_were_free = self.both_hands_free()
        obj_pos_probe = (
            np.asarray(target_pos_override, dtype=float).copy()
            if target_pos_override is not None
            else self.object_pos(obj_name)
        )
        rec_name = (
            str(target_rec_override)
            if target_rec_override is not None
            else self.infer_object_receptacle(obj_name)
        )
        if side == "auto":
            # 微波炉左铰链门打开后遮挡左侧，腔内取物自动优先无遮挡右手（若右手占则用左手）
            use_side = self.free_hand(prefer="right") if rec_name == "Microwave" else self.choose_ergonomic_hand(obj_pos_probe)
            if use_side is None:
                return False, "ALREADY_HOLDING", f"双手均已持物 (右={self.held['right']}, 左={self.held['left']})，请先放下至少一件"
        elif side in ("right", "left"):
            if self.held[side] is not None:
                return False, "ALREADY_HOLDING", f"{'右' if side == 'right' else '左'}手已持有 '{self.held[side]}'"
            use_side = side
        else:
            return False, "BAD_ARGS", f"未知手臂侧 '{side}'"

        px, py, _, pyaw = self.robot_pose()
        obj_pos = (
            np.asarray(target_pos_override, dtype=float).copy()
            if target_pos_override is not None
            else self.object_pos(obj_name)
        )
        if rec_name == "Floor" or float(obj_pos[2]) < 0.26:
            return self._execute_squat_pickup(
                obj_name, use_side, both_were_free,
                target_pos_override=target_pos_override,
            )

        bottom_off = float(ometa["bottom_offset"])
        gtype = ometa.get("grasp_type", "cylindrical_side")

        grasp_pos = obj_pos.copy()
        if bottom_off < 0.02:
            grasp_pos[2] += 0.09

        self._record_hand_choice(use_side, grasp_pos, both_were_free=both_were_free)
        self.last_used_hand = use_side

        hand_open = self._hand_open(use_side)
        hand_grasp = grasp_hand_pose(gtype, use_side)
        other_goals = self.other_arm_hold_goals(use_side)
        des_z = np.array([0.0, 0.0, -1.0 if use_side == "right" else 1.0], dtype=float)

        # 1. Microwave 深腔对齐；其余场景通过样条运动协同渐进预成形张指 (Co-articulation) 消除停顿机械感
        in_cavity = rec_name in ("Microwave", "Fridge", "Oven")
        if rec_name == "Microwave":
            px, py, pyaw = 0.93, 1.62, math.pi / 2.0
            if not self.hold_station(
                0.65, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**hand_open, **other_goals},
                precise=True, quiet_stance=False,
            ):
                return False, "ROBOT_FALLEN", "抓取准备张指时失稳"
            if not self.hold_station(
                0.35, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**hand_open, **other_goals},
                precise=True, quiet_stance=True,
            ):
                return False, "ROBOT_FALLEN", "微波炉取物切入静止站姿时失稳"
        elif rec_name == "Fridge":
            odx, ody, odyaw = (float(v) for v in self.meta["receptacles"]["Fridge"]["open_dock_pose"])
            if math.hypot(px - odx, py - ody) > 0.035 or abs(_wrap_pi(pyaw - odyaw)) > 0.12:
                if not self.hold_station(
                    0.70, hold_xy=(odx, ody), hold_yaw=odyaw,
                    act_goals={**hand_open, **other_goals},
                    precise=True, quiet_stance=False,
                ):
                    return False, "ROBOT_FALLEN", "冰箱取物对正站位时失稳"
                px, py, _, pyaw = self.robot_pose()
            if not self.hold_station(
                0.30, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**hand_open, **other_goals},
                precise=True, quiet_stance=True,
            ):
                return False, "ROBOT_FALLEN", "冰箱取物切入静止站姿时失稳"

        if rec_name == "Microwave":
            pre_entry = grasp_pos + np.array([0.0, -0.38, 0.08], dtype=float)
            entry_pos = grasp_pos + np.array([0.0, -0.22, 0.045], dtype=float)
            grasp_mw = grasp_pos + np.array([0.0, 0.0, 0.03], dtype=float)
            traj = [pre_entry, entry_pos, grasp_mw]
        elif rec_name in ("Fridge", "Oven"):
            entry_pos = grasp_pos + np.array([0.0, -0.24, 0.025], dtype=float)
            traj = [entry_pos, grasp_pos]
        else:
            vec_rob = np.array([px - grasp_pos[0], py - grasp_pos[1], 0.0], dtype=float)
            nv = float(np.linalg.norm(vec_rob[:2]))
            u_rob = vec_rob / nv if nv > 1e-4 else np.array([0.0, -1.0, 0.0])
            pre_over = grasp_pos + 0.28 * u_rob + np.array([0.0, 0.0, 0.22], dtype=float)
            approach_high = grasp_pos + 0.16 * u_rob + np.array([0.0, 0.0, 0.12], dtype=float)
            pre_grasp = grasp_pos + 0.12 * u_rob + np.array([0.0, 0.0, 0.015], dtype=float)
            traj = [pre_over, approach_high, pre_grasp, grasp_pos]

        # 抓取接近阶段屏蔽所有未持握物体与手掌间的误碰（防扫落紧邻台面物品，保留物体重力与手臂-家具碰撞）
        held_now = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        shield_objs = [oname for oname in self.meta["objects"] if oname not in held_now]
        other_held = [oname for oname in self.held_objects() if oname != obj_name]
        iso_other = bool(other_held)
        for nm in shield_objs:
            self._set_obj_collision(nm, enabled=True, ignore_hand=True, ignore_held=iso_other)
        for oh in other_held:
            self._set_obj_collision(oh, enabled=True, held_env=True, ignore_other_objs=True)
        try:
            ok, _, err_c, det = self._move_arm_cartesian(
                traj, step_dur=0.32, side=use_side,
                upright_weight=0.35, target_z_axis=des_z,
                hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                continuous=True, coarticulate_goals=hand_open,
                progressive_hand=(hand_open, hand_grasp, grasp_pos),
                quiet_stance=True,
            )
            if not ok:
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                return False, err_c, det

            # 2. 真实物理距离核验：按物体当前实时位姿核对，手掌未真实接近物体则拒绝
            live_pos = self.object_pos(obj_name).copy()
            if bottom_off < 0.02:
                live_pos[2] += 0.09
            dist_real = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(use_side)] - live_pos))
            if dist_real > 0.155:
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                if self.perception_mode != "oracle":
                    return False, "OUT_OF_REACH", f"物理手臂到达估计目标位但未接触到 {obj_name}，可能存在 3D 定位偏差或误检，请重新扫视确认"
                return False, "OUT_OF_REACH", f"物理手臂受阻未到达 {obj_name} (dist={dist_real:.3f}m > 0.155m)"

            # 3. 接触感知五指柔顺包络并激活 <weld> (零瞬移、不穿模)
            if not self._close_hand_compliant(
                use_side, obj_name, hand_grasp,
                duration=0.38, hold_xy=(px, py), hold_yaw=pyaw,
                extra_goals=other_goals, quiet_stance=True,
            ):
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                return False, "ROBOT_FALLEN", "五指合拢时失稳"

            self._attach_object_weld(obj_name, side=use_side)
            p_rel, q_rel = self.held_rel_pose[use_side]

            # 4. 逆序高位安全撤出后再收至胸前自然屈肘携带姿
            pull_xy = (1.08, 1.45) if rec_name == "Microwave" else (px, py)
            carry_xy = (1.08, 1.45) if rec_name == "Microwave" else ((2.28, 1.38) if rec_name == "Fridge" else (px, py))
            if in_cavity:
                pull_out = [
                    grasp_pos + np.array([0.0, -0.14, 0.02], dtype=float),
                    grasp_pos + np.array([0.0, -0.25, 0.04], dtype=float),
                ]
            else:
                pull_out = [grasp_pos + np.array([0.0, 0.0, 0.16], dtype=float)]
            ok, _, err_c, det = self._move_arm_cartesian(
                pull_out, step_dur=0.30, side=use_side,
                p_local=p_rel, q_local=q_rel, upright_weight=0.35,
                hold_xy=pull_xy, hold_yaw=pyaw, extra_goals=other_goals,
                gaze_anticipate=False,
                quiet_stance=True,
            )
            if not ok:
                self._detach_object_weld(obj_name, side=use_side)
                self._safe_retract_to_stand(pull_xy[0], pull_xy[1], pyaw, side=use_side)
                return False, err_c, det

            arm_carry_q = self._solve_single_carry_arm(use_side, p_rel, q_rel)
            self.single_carry_goals[use_side] = dict(arm_carry_q)
            wp_carry = -0.06 if (self.held["right"] is not None and self.held["left"] is not None) else 0.0
            carry_goals = {**arm_carry_q, **other_goals, "waist_yaw_joint": 0.0, "waist_pitch_joint": wp_carry}
            carry_dur = 0.65 if rec_name == "Fridge" else (0.55 if rec_name == "Microwave" else 0.48)
            if not self.hold_station(
                carry_dur,
                hold_xy=carry_xy, hold_yaw=pyaw,
                act_goals=carry_goals,
                precise=True, quiet_stance=(rec_name not in ("Microwave", "Fridge")),
            ):
                self._detach_object_weld(obj_name, side=use_side)
                self._safe_retract_to_stand(carry_xy[0], carry_xy[1], pyaw, side=use_side)
                return False, "ROBOT_FALLEN", "收回高位携带姿态时失稳"
            if rec_name == "Fridge":
                self.hold_station(0.22, hold_xy=carry_xy, hold_yaw=pyaw, quiet_stance=True, idle_breathe=True)
            return True, None, ""
        finally:
            for nm in shield_objs:
                if not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)
            for oh in other_held:
                if self.is_holding(oh):
                    self._set_obj_collision(oh, enabled=True, held_env=True, ignore_other_objs=False)

    def _execute_squat_pickup(
        self,
        obj_name: str,
        use_side: str,
        both_were_free: bool,
        target_pos_override: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[str], str]:
        """双足质心平衡深蹲拾取地面物体（squat -> reach & 5-finger grasp -> lift & stand up）。"""
        ometa = self.meta["objects"][obj_name]
        bottom_off = float(ometa["bottom_offset"])
        gtype = ometa.get("grasp_type", "cylindrical_side")

        px, py, _, pyaw = self.robot_pose()
        obj_pos = (
            np.asarray(target_pos_override, dtype=float).copy()
            if target_pos_override is not None
            else self.object_pos(obj_name).copy()
        )
        ego = self.egocentric_point_info(obj_pos)
        dx_fwd, dy_left = float(ego["dx_fwd_m"]), float(ego["dy_left_m"])
        dy_tgt = 0.11 if use_side == "left" else -0.11
        if dx_fwd < 0.18 or dx_fwd > 0.42 or abs(dy_left - dy_tgt) > 0.20:
            from sim.nav_planner import compute_dock_pose
            ax, ay, ayaw = compute_dock_pose(
                self.meta, obj_name,
                live_obj_pos=obj_pos, live_obj_receptacle="Floor",
                robot_xy=(px, py), hand=use_side,
            )
            if abs(_wrap_pi(ayaw - pyaw)) > 0.65 or math.hypot(ax - px, ay - py) > 0.22:
                ok_w, err_w, det_w = self.walk_to_pose((ax, ay), ayaw, [(ax, ay)], timeout_s=10.0)
                if not ok_w:
                    return False, err_w or "ROBOT_FALLEN", det_w or "深蹲拾取前对齐地面物体站位时失稳"
            else:
                if not self.hold_station(0.75, hold_xy=(ax, ay), hold_yaw=ayaw, precise=True, quiet_stance=False):
                    return False, "ROBOT_FALLEN", "深蹲拾取前对齐地面物体站位时失稳"

        px, py, _, pyaw = self.robot_pose()
        obj_pos = (
            np.asarray(target_pos_override, dtype=float).copy()
            if target_pos_override is not None
            else self.object_pos(obj_name).copy()
        )
        grasp_pos = obj_pos.copy()
        grasp_pos[2] = max(0.055, float(obj_pos[2]) + (0.04 if bottom_off < 0.02 else 0.02))

        self._record_hand_choice(use_side, grasp_pos, both_were_free=both_were_free)
        self.last_used_hand = use_side

        hand_open = self._hand_open(use_side)
        hand_grasp = grasp_hand_pose(gtype, use_side)
        other_goals = self.other_arm_hold_goals(use_side)
        other_side = "left" if use_side == "right" else "right"
        squat_other_goals = dict(other_goals)
        squat_other_goals[f"{other_side}_shoulder_pitch_joint"] = 0.12
        squat_other_goals[f"{other_side}_shoulder_roll_joint"] = -0.22 if other_side == "right" else 0.22
        squat_other_goals[f"{other_side}_elbow_joint"] = 1.18

        held_now = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        shield_objs = [oname for oname in self.meta["objects"] if oname not in held_now]
        other_held = [oname for oname in self.held_objects() if oname != obj_name]
        iso_other = bool(other_held)
        for nm in shield_objs:
            self._set_obj_collision(nm, enabled=True, ignore_hand=True, ignore_held=iso_other)
        for oh in other_held:
            self._set_obj_collision(oh, enabled=True, held_env=True, ignore_other_objs=True)

        try:
            # 1. 双足质心平衡下蹲，同时拾取臂抬至高位外侧避让膝盖 (ARM_HIGH_READY / LEFT_ARM_HIGH_READY)
            hi_squat = ARM_HIGH_READY if use_side == "right" else LEFT_ARM_HIGH_READY
            if not self._squat_to(
                1.0,
                target_pitch=0.38,
                duration=1.15,
                act_goals={
                    **squat_other_goals,
                    **strip_waist(hi_squat),
                    **hand_open,
                    "waist_pitch_joint": 0.42,
                    "waist_yaw_joint": 0.0,
                    "waist_roll_joint": 0.0,
                },
            ):
                self._squat_to(0.0, target_pitch=0.0, duration=0.95)
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                return False, "ROBOT_FALLEN", "深蹲下探准备时失稳"

            live_pos = (
                np.asarray(target_pos_override, dtype=float).copy()
                if target_pos_override is not None
                else self.object_pos(obj_name).copy()
            )
            grasp_pos = live_pos.copy()
            grasp_pos[2] = max(0.055, float(live_pos[2]) + (0.04 if bottom_off < 0.02 else 0.02))
            vec_rob = np.array([px - float(grasp_pos[0]), py - float(grasp_pos[1]), 0.0], dtype=float)
            nv = float(np.linalg.norm(vec_rob[:2]))
            u_rob = vec_rob / nv if nv > 1e-4 else np.array([-math.cos(pyaw), -math.sin(pyaw), 0.0], dtype=float)
            u_side_out = np.array([math.sin(pyaw), -math.cos(pyaw), 0.0], dtype=float) * (1.0 if use_side == "right" else -1.0)

            traj = [
                grasp_pos + 0.12 * u_rob + 0.14 * u_side_out + np.array([0.0, 0.0, 0.24], dtype=float),
                grasp_pos + 0.05 * u_rob + 0.06 * u_side_out + np.array([0.0, 0.0, 0.11], dtype=float),
                grasp_pos,
            ]
            ok, _, err_c, det = self._move_arm_cartesian(
                traj,
                step_dur=0.30,
                side=use_side,
                upright_weight=0.0,
                hold_xy=(px, py),
                hold_yaw=pyaw,
                extra_goals=squat_other_goals,
                continuous=True,
                progressive_hand=(hand_open, hand_grasp, grasp_pos),
                gaze_anticipate=False,
            )
            if not ok:
                self._squat_to(0.0, target_pitch=0.0, duration=1.05, act_goals={**other_goals, **strip_waist(self._arm_stand(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0})
                return False, err_c, det

            live_pos = self.object_pos(obj_name).copy()
            live_tgt = live_pos.copy()
            live_tgt[2] = max(0.055, float(live_pos[2]) + (0.04 if bottom_off < 0.02 else 0.02))
            dist_real = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(use_side)] - live_tgt))
            if dist_real > 0.165:
                self._squat_to(0.0, target_pitch=0.0, duration=1.05, act_goals={**other_goals, **strip_waist(self._arm_stand(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0})
                if self.perception_mode != "oracle":
                    return False, "OUT_OF_REACH", f"深蹲伸臂后未接触到地面物体 {obj_name}，可能存在 3D 定位偏差或误检，请重新低头扫视确认"
                return False, "OUT_OF_REACH", f"深蹲后手臂仍未触及地面物体 {obj_name} (dist={dist_real:.3f}m > 0.165m)"

            # 2. 接触感知五指柔顺包络抓牢并激活 <weld>
            if not self._close_hand_compliant(
                use_side, obj_name, hand_grasp,
                duration=0.38, hold_xy=(px, py), hold_yaw=pyaw,
                extra_goals=squat_other_goals, quiet_stance=True,
            ):
                self._squat_to(0.0, target_pitch=0.0, duration=1.05, act_goals={**other_goals, **strip_waist(self._arm_stand(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0})
                return False, "ROBOT_FALLEN", "蹲姿五指合拢握持时失稳"

            self._attach_object_weld(obj_name, side=use_side)
            p_rel, q_rel = self.held_rel_pose[use_side]

            # 3. 轻抬离地并绕开膝盖外侧，伴随双腿平稳蹬直起身至胸前携带位（保留接触锁定指角）
            self._move_arm_cartesian(
                [grasp_pos + 0.09 * u_rob + 0.05 * u_side_out + np.array([0.0, 0.0, 0.12], dtype=float)],
                step_dur=0.26,
                side=use_side,
                p_local=p_rel,
                q_local=q_rel,
                upright_weight=0.20,
                hold_xy=(px, py),
                hold_yaw=pyaw,
                extra_goals=squat_other_goals,
                gaze_anticipate=False,
            )
            wp_carry = -0.06 if (self.held["right"] is not None and self.held["left"] is not None) else 0.0
            carry_goals = {
                **strip_waist(self._arm_carry(use_side)),
                **other_goals,
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": wp_carry,
            }
            if not self._squat_to(0.0, target_pitch=0.0, duration=1.20, act_goals=carry_goals):
                self._detach_object_weld(obj_name, side=use_side)
                self._squat_to(0.0, target_pitch=0.0, duration=0.80)
                return False, "ROBOT_FALLEN", "拾起地面物体站起时失稳"

            # 4. 站稳后在 0.42s 内通过五指微调将侧倒拾起的物体平滑扶正（零瞬间跳变，确保后续台面直立轻放 IK 满行程可达）
            weld_key = "weld_R" if use_side == "right" else "weld_L"
            eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[weld_key])
            if eq_id >= 0 and self.d.eq_active[eq_id]:
                hbid = self._hand_body_id(use_side)
                _, _, _, pyaw_now = self.robot_pose()
                q_obj_des = np.array([math.cos(0.5 * pyaw_now), 0.0, 0.0, math.sin(0.5 * pyaw_now)], dtype=float)
                q_h_neg = np.zeros(4, dtype=float)
                q_rel_tgt = np.zeros(4, dtype=float)
                mujoco.mju_negQuat(q_h_neg, self.d.xquat[hbid])
                mujoco.mju_mulQuat(q_rel_tgt, q_h_neg, q_obj_des)
                p_rel_0 = np.array(self.m.eq_data[eq_id, 3:6], dtype=float)
                q_rel_0 = np.array(self.m.eq_data[eq_id, 6:10], dtype=float)
                if float(np.dot(q_rel_0, q_rel_tgt)) < 0.0:
                    q_rel_tgt = -q_rel_tgt
                p_rel_tgt = self._hand_anchor_local(use_side).copy()
                n_right = max(1, int(round(0.42 / float(self.dec * self.dt))))
                for kr in range(1, n_right + 1):
                    u_r = min_jerk(kr / float(n_right))
                    p_cur = (1.0 - u_r) * p_rel_0 + u_r * p_rel_tgt
                    q_cur = (1.0 - u_r) * q_rel_0 + u_r * q_rel_tgt
                    qn = float(np.linalg.norm(q_cur))
                    if qn > 1e-8:
                        q_cur = q_cur / qn
                    self.m.eq_data[eq_id, 3:6] = p_cur
                    self.m.eq_data[eq_id, 6:10] = q_cur
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                    if not self.is_stable():
                        self._detach_object_weld(obj_name, side=use_side)
                        return False, "ROBOT_FALLEN", "站起扶正地面物体时失稳"
                self.held_rel_pose[use_side] = (p_rel_tgt.copy(), q_rel_tgt.copy())

            p_f, q_f = self.held_rel_pose[use_side]
            arm_carry_q = self._solve_single_carry_arm(use_side, p_f, q_f)
            self.single_carry_goals[use_side] = dict(arm_carry_q)
            self.hold_station(
                0.25, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**arm_carry_q, **other_goals, "waist_yaw_joint": 0.0, "waist_pitch_joint": wp_carry},
                precise=True, quiet_stance=True,
            )
            self._squat_pickup_count += 1
            return True, None, ""
        finally:
            for nm in shield_objs:
                if not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)
            for oh in other_held:
                if self.is_holding(oh):
                    self._set_obj_collision(oh, enabled=True, held_env=True, ignore_other_objs=False)

    def _safe_forward_step(
        self,
        px: float,
        py: float,
        pyaw: float,
        desired_step: float,
        host_rec: Optional[str],
        max_step: float = 0.14,
        min_margin: float = 0.22,
    ) -> float:
        """在保证距家具边缘至少 min_margin 安全余量的前提下，计算允许的前进步幅。"""
        u_fwd_x, u_fwd_y = math.cos(pyaw), math.sin(pyaw)
        step = float(np.clip(desired_step, -0.04, max_step))
        if step > 0.0 and host_rec in self.meta["receptacles"]:
            ax0, ax1, ay0, ay1, _, _ = self.meta["receptacles"][host_rec]["aabb"]
            if u_fwd_y > 0.7:
                max_clr = max(0.0, (ay0 - min_margin) - py)
            elif u_fwd_y < -0.7:
                max_clr = max(0.0, py - (ay1 + min_margin))
            elif u_fwd_x > 0.7:
                max_clr = max(0.0, (ax0 - min_margin) - px)
            elif u_fwd_x < -0.7:
                max_clr = max(0.0, px - (ax1 + min_margin))
            else:
                max_clr = 0.06
            step = min(step, max_clr)
        return float(step)

    def execute_pickup_bimanual(
        self,
        obj_name: str,
        target_pos_override: Optional[np.ndarray] = None,
        target_rec_override: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        """双臂 16-DoF 协同端起大件/重物：对称靠近双侧抓点、五指同步包络、weld_R + conn_L 共同受力托举。"""
        if not self.both_hands_free():
            return False, "HANDS_BUSY", f"双手均需空闲才能双手端持 '{obj_name}' (当前右={self.held['right']}, 左={self.held['left']})"

        ometa = self.meta["objects"][obj_name]
        obj_pos = (
            np.asarray(target_pos_override, dtype=float).copy()
            if target_pos_override is not None
            else self.object_pos(obj_name)
        )
        hw = float(ometa.get("bimanual_half_width", 0.185))
        dz = float(ometa.get("bimanual_grasp_dz", 0.065))

        px, py, _, yaw0 = self.robot_pose()
        pyaw = yaw0
        host_rec = (
            str(target_rec_override)
            if target_rec_override is not None
            else self.infer_object_receptacle(obj_name)
        )
        is_floor = (host_rec == "Floor") or (float(obj_pos[2]) < 0.26)
        if (not is_floor) and host_rec in self.meta["receptacles"]:
            min_obj_z = float(self.meta["receptacles"][host_rec]["surface_z"]) + float(ometa.get("bottom_offset", 0.0))
            if bool(ometa.get("is_tray", False)):
                # 托盘平贴已知静态台面，防止盘上已装载乘客抬高深度中位数导致抓偏
                obj_pos[2] = min_obj_z
            elif float(obj_pos[2]) < min_obj_z:
                obj_pos[2] = min_obj_z
        if host_rec in self.meta["receptacles"]:
            rec_yaw = float(self.meta["receptacles"][host_rec]["dock_pose"][2])
            if abs(_wrap_pi(rec_yaw - pyaw)) < 0.65:
                pyaw = rec_yaw
        u_fwd = np.array([math.cos(pyaw), math.sin(pyaw), 0.0], dtype=float)
        u_right = np.array([math.sin(pyaw), -math.cos(pyaw), 0.0], dtype=float)
        u_rob = -u_fwd

        is_tray = bool(ometa.get("is_tray", False))
        hw_eff = hw + (0.012 if is_tray else 0.0)
        dz_eff = 0.050 if is_tray else dz
        R_gR, R_gL = bimanual_grasp_frames(u_fwd, u_right, cradle_rad=0.10 if is_tray else 0.06)

        fwd_dist = float(np.dot(obj_pos[:2] - np.array([px, py]), u_fwd[:2]))
        shield_objs = [oname for oname in self.meta["objects"] if not self.is_holding(oname)]
        tray_phys: set = set()
        for nm in shield_objs:
            self._set_obj_collision(nm, enabled=True, ignore_hand=True)
        try:
            if is_floor:
                step_f = 0.0
                rx, ry = px, py
                if not self._squat_to(
                    0.92,
                    target_pitch=0.34,
                    duration=1.10,
                    act_goals={**HAND_OPEN, **HAND_OPEN_LEFT, "waist_pitch_joint": 0.40, "waist_yaw_joint": 0.0},
                ):
                    self._squat_to(0.0, target_pitch=0.0, duration=0.90)
                    return False, "ROBOT_FALLEN", "双手深蹲拾取准备时失稳"
                p_c = (
                    (np.asarray(target_pos_override, dtype=float).copy() if target_pos_override is not None else self.object_pos(obj_name))
                    + np.array([0.0, 0.0, max(0.04, dz_eff)], dtype=float)
                )
                gR = p_c + hw_eff * u_right
                gL = p_c - hw_eff * u_right
                traj_rl = [
                    (gR + 0.08 * u_rob + np.array([0.0, 0.0, 0.08]), gL + 0.08 * u_rob + np.array([0.0, 0.0, 0.08])),
                    (gR, gL),
                ]
            else:
                step_f = self._safe_forward_step(
                    px, py, pyaw,
                    desired_step=fwd_dist - 0.52,
                    host_rec=host_rec,
                    max_step=0.14,
                    min_margin=(0.22 if is_tray else 0.19),
                )
                lat_err = float(np.dot(obj_pos[:2] - np.array([px, py]), u_right[:2]))
                step_r = float(np.clip(lat_err, -0.15, 0.15))
                rx = px + step_f * u_fwd[0] + step_r * u_right[0]
                ry = py + step_f * u_fwd[1] + step_r * u_right[1]

                p_c = obj_pos + np.array([0.0, 0.0, dz_eff], dtype=float)
                gR = p_c + hw_eff * u_right
                gL = p_c - hw_eff * u_right

                if is_tray:
                    yaw_err = abs(_wrap_pi(pyaw - yaw0))
                    need_step = (abs(step_f) > 0.035 or abs(step_r) > 0.06 or yaw_err > 0.09)
                    tuck_goals = {**ARM_TUCK_RAISE, **strip_waist(LEFT_ARM_TUCK_RAISE), **HAND_RELAXED, **HAND_RELAXED_LEFT}
                    if need_step:
                        clear_goals = {
                            "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0,
                            "right_shoulder_pitch_joint": 0.35, "right_shoulder_roll_joint": -0.35,
                            "right_shoulder_yaw_joint": -0.20, "right_elbow_joint": 0.0,
                            "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0, "right_wrist_yaw_joint": 0.0,
                            "left_shoulder_pitch_joint": 0.35, "left_shoulder_roll_joint": 0.35,
                            "left_shoulder_yaw_joint": 0.20, "left_elbow_joint": 0.0,
                            "left_wrist_roll_joint": 0.0, "left_wrist_pitch_joint": 0.0, "left_wrist_yaw_joint": 0.0,
                            **HAND_RELAXED, **HAND_RELAXED_LEFT,
                        }
                        if not self.hold_station(0.38, hold_xy=(px, py), hold_yaw=yaw0, act_goals=clear_goals, precise=True, quiet_stance=True):
                            return False, "ROBOT_FALLEN", "双手抬臂越台避让时失稳"
                        step_dur = 0.75 if (abs(step_f) > 0.05 or abs(step_r) > 0.08 or yaw_err > 0.12) else 0.45
                        if not self.hold_station(step_dur, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals=clear_goals, precise=True, quiet_stance=False):
                            return False, "ROBOT_FALLEN", "双手靠近托盘微调站位时失稳"
                        if not self.hold_station(0.25, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals=clear_goals, precise=True, quiet_stance=True):
                            return False, "ROBOT_FALLEN", "双手微调站稳时失稳"
                        rx, ry, _, _ = self.robot_pose()
                        if not self.hold_station(0.38, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals=tuck_goals, precise=True, quiet_stance=True):
                            return False, "ROBOT_FALLEN", "双手收肘越台预备时失稳"
                    else:
                        rx, ry = px, py
                        if not self.hold_station(0.42, hold_xy=(px, py), hold_yaw=pyaw, act_goals=tuck_goals, precise=True, quiet_stance=True):
                            return False, "ROBOT_FALLEN", "双手收肘越台预备时失稳"
                    traj_rl = [
                        (gR + 0.10 * u_rob + 0.06 * u_right + np.array([0.0, 0.0, 0.14]), gL + 0.10 * u_rob - 0.06 * u_right + np.array([0.0, 0.0, 0.14])),
                        (gR + 0.04 * u_rob + 0.025 * u_right + np.array([0.0, 0.0, 0.06]), gL + 0.04 * u_rob - 0.025 * u_right + np.array([0.0, 0.0, 0.06])),
                        (gR, gL),
                    ]
                else:
                    need_step = (abs(step_f) > 0.025 or abs(step_r) > 0.025)
                    lift_dur = 0.55 if (abs(step_f) > 0.04 or abs(step_r) > 0.04) else 0.35
                    if not self.hold_station(
                        lift_dur, hold_xy=(rx, ry), hold_yaw=pyaw,
                        act_goals={**ARM_SIDE_LIFT, **strip_waist(LEFT_ARM_SIDE_LIFT), **HAND_OPEN, **HAND_OPEN_LEFT},
                        precise=True, quiet_stance=(not need_step),
                    ):
                        return False, "ROBOT_FALLEN", "双手侧举准备时失稳"
                    if not self.hold_station(
                        0.35, hold_xy=(rx, ry), hold_yaw=pyaw,
                        act_goals={**ARM_HIGH_READY, **strip_waist(LEFT_ARM_HIGH_READY)},
                        precise=True, quiet_stance=True,
                    ):
                        return False, "ROBOT_FALLEN", "双手高位越台预备时失稳"
                    traj_rl = [
                        (gR + 0.06 * u_rob + np.array([0.0, 0.0, 0.08]), gL + 0.06 * u_rob + np.array([0.0, 0.0, 0.08])),
                        (gR, gL),
                    ]

            if is_tray and (not is_floor):
                if not self._squat_to(0.20, target_pitch=0.05, duration=0.45):
                    self._squat_to(0.0, target_pitch=0.0, duration=0.55)
                    self._safe_retract_to_stand(px, py, pyaw, side="both")
                    return False, "ROBOT_FALLEN", "双手微屈膝预备抓取托盘时失稳"

            ok, _, err_c, det = self._move_bimanual_cartesian(
                traj_rl, step_dur=0.38, upright_weight=(0.25 if is_tray else 0.20),
                target_z_R=(None if is_tray else np.array([0.0, 0.0, -1.0])),
                target_z_L=(None if is_tray else np.array([0.0, 0.0, 1.0])),
                target_R_R=(R_gR if is_tray else None),
                target_R_L=(R_gL if is_tray else None),
                ori_weight=(0.22 if is_tray else 0.0),
                hold_xy=(rx, ry), hold_yaw=pyaw,
                extra_goals={**HAND_OPEN, **HAND_OPEN_LEFT},
                quiet_stance=True,
            )
            if not ok:
                if is_floor or self._squat_depth > 0.01:
                    self._squat_to(0.0, target_pitch=0.0, duration=(0.95 if is_floor else 0.55))
                self._safe_retract_to_stand(px, py, pyaw, side="both")
                return False, err_c, det

            live_c = self.object_pos(obj_name) + np.array([0.0, 0.0, max(0.04, dz_eff) if is_floor else dz_eff], dtype=float)
            dR = float(np.linalg.norm(self.d.site_xpos[self.r_grasp_sid] - (live_c + hw_eff * u_right)))
            dL = float(np.linalg.norm(self.d.site_xpos[self.l_grasp_sid] - (live_c - hw_eff * u_right)))
            if dR > 0.175 or dL > 0.175:
                if is_floor or self._squat_depth > 0.01:
                    self._squat_to(0.0, target_pitch=0.0, duration=(0.95 if is_floor else 0.55))
                self._safe_retract_to_stand(px, py, pyaw, side="both")
                if self.perception_mode != "oracle":
                    return False, "OUT_OF_REACH", f"双手到达估计目标位但未同时触及 {obj_name} 两侧把手，可能存在 3D 定位偏差或误检，请重新扫视确认"
                return False, "OUT_OF_REACH", f"双手未能同时触及 {obj_name} 两侧把手 (dR={dR:.3f}m, dL={dL:.3f}m)"

            gtype_bi = "tray_rim" if is_tray else "bimanual_handles"
            if not self._close_hands_compliant_bimanual(
                obj_name,
                grasp_hand_pose(gtype_bi, "right"),
                grasp_hand_pose(gtype_bi, "left"),
                duration=0.40, hold_xy=(rx, ry), hold_yaw=pyaw, quiet_stance=True,
            ):
                if is_floor or self._squat_depth > 0.01:
                    self._squat_to(0.0, target_pitch=0.0, duration=(0.95 if is_floor else 0.55))
                self._safe_retract_to_stand(px, py, pyaw, side="both")
                return False, "ROBOT_FALLEN", "双手同步包络握持时失稳"

            # 恢复其余物体全碰撞（Tray 乘客保持全物理重力/摩擦支撑，仅在托盘握持期间维持 ignore_hand=True 防止握缘手指误擦碰）
            tray_phys = set(self.objects_on_tray()) if is_tray else set()
            for nm in shield_objs:
                if nm != obj_name and nm not in tray_phys and not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)

            obj_bid = self.m.body(ometa["body"]).id
            R_hR = self.d.xmat[self.r_hand_bid].reshape(3, 3)
            p_rel_R = R_hR.T @ (self.d.xpos[obj_bid] - self.d.xpos[self.r_hand_bid])
            q_hand_neg = np.zeros(4, dtype=float)
            q_rel_R = np.zeros(4, dtype=float)
            mujoco.mju_negQuat(q_hand_neg, self.d.xquat[self.r_hand_bid])
            mujoco.mju_mulQuat(q_rel_R, q_hand_neg, self.d.xquat[obj_bid])

            eq_R = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa["weld_R"])
            self.m.eq_data[eq_R, 0:3] = np.array([0.0, 0.0, 0.0])
            self.m.eq_data[eq_R, 3:6] = p_rel_R
            self.m.eq_data[eq_R, 6:10] = q_rel_R
            self.m.eq_data[eq_R, 10] = 1.0

            cid_L = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa["connect_L"])
            R_obj = self.d.xmat[obj_bid].reshape(3, 3)
            p_L_in_obj = R_obj.T @ (self.d.site_xpos[self.l_grasp_sid] - self.d.xpos[obj_bid])
            q_hL_neg = np.zeros(4, dtype=float)
            q_rel_L = np.zeros(4, dtype=float)
            mujoco.mju_negQuat(q_hL_neg, self.d.xquat[self.l_hand_bid])
            mujoco.mju_mulQuat(q_rel_L, q_hL_neg, self.d.xquat[obj_bid])
            self.m.eq_data[cid_L, 0:3] = self._hand_anchor_local("left")
            self.m.eq_data[cid_L, 3:6] = p_L_in_obj

            obj_yaw = math.atan2(float(R_obj[1, 0]), float(R_obj[0, 0]))
            yaw_rel_obj = _wrap_pi(obj_yaw - pyaw)
            co, so = math.cos(pyaw + yaw_rel_obj), math.sin(pyaw + yaw_rel_obj)
            R_level = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]], dtype=float)

            self._set_obj_collision(obj_name, enabled=True, held_env=True)
            self.d.eq_active[eq_R] = 1
            self.d.eq_active[cid_L] = 1
            self.held_bimanual = obj_name
            self.tray_passengers = []
            self.held = {"right": obj_name, "left": obj_name}
            self.last_used_hand = "both"
            self._hand_usage_counts["both"] += 1
            self.held_rel_pose = {"right": (p_rel_R.copy(), q_rel_R.copy()), "left": None}
            p_carry_pelvis = np.array([0.43, 0.0, 0.10 if is_tray else 0.12], dtype=float)
            self.held_bimanual_info = {
                "p_rel_R": p_rel_R.copy(),
                "q_rel_R": q_rel_R.copy(),
                "p_L_in_obj": p_L_in_obj.copy(),
                "q_rel_L": q_rel_L.copy(),
                "yaw_rel_obj": float(yaw_rel_obj),
                "p_carry_in_pelvis": p_carry_pelvis.copy(),
            }
            self._sync_hud()

            # 闭链 SO(3) 水平竖直抬起，再收回胸前自然屈肘水平端持姿
            live_obj = self.object_pos(obj_name).copy()
            lift_obj = live_obj + np.array([0.0, 0.0, 0.15], dtype=float)
            lift_L = lift_obj + R_level @ p_L_in_obj
            ik_lift = None
            if is_tray and not is_floor:
                for lf_i in range(55):
                    u_lf = min_jerk((lf_i + 1) / 55.0)
                    t_c_lf = live_obj + np.array([0.0, 0.0, 0.15 * u_lf], dtype=float)
                    t_l_lf = t_c_lf + R_level @ p_L_in_obj
                    ik_lf = solve_bimanual_ik(
                        self.m, self.d, t_c_lf, t_l_lf,
                        p_local_R=p_rel_R, q_local_R=q_rel_R,
                        p_local_L=self._hand_anchor_local("left"), q_local_L=q_rel_L,
                        target_R_R=R_level, target_R_L=R_level,
                        ori_weight=1.10, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                        q_seed={jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL},
                        max_iters=25,
                    )
                    if ik_lf["ok"] or ik_lf["err_m"] < 0.08:
                        ik_lift = ik_lf
                        for jn, v_lf in ik_lf["q_targets"].items():
                            aid_lf = self.act_ids[jn]
                            q_cur_lf = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                            droop_ff = float(np.clip(0.40 * (float(self.ctrl_state[aid_lf]) - q_cur_lf), -0.035, 0.035))
                            v_cmd = float(v_lf) + droop_ff
                            step_dq = float(np.clip(0.25 * (v_cmd - float(self.ctrl_state[aid_lf])), -0.018, 0.018))
                            self.ctrl_state[aid_lf] = float(self.ctrl_state[aid_lf]) + step_dq
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                    if not self.is_stable():
                        self._detach_object_weld(obj_name, side="both")
                        if self._squat_depth > 0.01:
                            self._squat_to(0.0, target_pitch=0.0, duration=0.55)
                        self._safe_retract_to_stand(px, py, pyaw, side="both")
                        return False, "ROBOT_FALLEN", "双手水平抬起托盘时失稳"
            else:
                ok, ik_lift, err_c, det = self._move_bimanual_cartesian(
                    [(lift_obj, lift_L)], step_dur=0.75,
                    p_local_R=p_rel_R, q_local_R=q_rel_R,
                    p_local_L=self._hand_anchor_local("left"), q_local_L=q_rel_L,
                    target_R_R=R_level, target_R_L=R_level, ori_weight=0.55,
                    q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                    hold_xy=(rx, ry), hold_yaw=pyaw, quiet_stance=True,
                )
                if not ok:
                    self._detach_object_weld(obj_name, side="both")
                    if is_floor:
                        self._squat_to(0.0, target_pitch=0.0, duration=0.85)
                    self._safe_retract_to_stand(px, py, pyaw, side="both")
                    return False, err_c, det

            if is_floor:
                stand_pre = {
                    **strip_waist(ARM_CARRY_HIGH), **strip_waist(LEFT_ARM_CARRY_HIGH),
                    "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": -0.06,
                }
                if not self._squat_to(0.0, target_pitch=0.0, duration=1.10, act_goals=stand_pre):
                    self._detach_object_weld(obj_name, side="both")
                    self._squat_to(0.0, target_pitch=0.0, duration=0.80)
                    return False, "ROBOT_FALLEN", "双手蹲起恢复端持时失稳"
                self._squat_pickup_count += 1

            pelvis_p = self.d.xpos[self.pelvis_bid].copy()
            carry_c = np.array([
                float(pelvis_p[0]) + float(p_carry_pelvis[0]) * u_fwd[0],
                float(pelvis_p[1]) + float(p_carry_pelvis[0]) * u_fwd[1],
                float(pelvis_p[2]) + float(p_carry_pelvis[2]),
            ], dtype=float)
            carry_L = carry_c + R_level @ p_L_in_obj
            ik_carry = solve_bimanual_ik(
                self.m, self.d, carry_c, carry_L,
                p_local_R=p_rel_R, q_local_R=q_rel_R,
                p_local_L=self._hand_anchor_local("left"), q_local_L=q_rel_L,
                target_R_R=R_level, target_R_L=R_level,
                ori_weight=0.65, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                q_seed=(ik_lift["q_targets"] if (ik_lift and not is_floor) else None),
            )
            if not ik_carry["ok"]:
                p_carry_pelvis = np.array([0.45, 0.0, 0.12], dtype=float)
                carry_c = np.array([
                    float(pelvis_p[0]) + float(p_carry_pelvis[0]) * u_fwd[0],
                    float(pelvis_p[1]) + float(p_carry_pelvis[0]) * u_fwd[1],
                    float(pelvis_p[2]) + float(p_carry_pelvis[2]),
                ], dtype=float)
                carry_L = carry_c + R_level @ p_L_in_obj
                ik_carry = solve_bimanual_ik(
                    self.m, self.d, carry_c, carry_L,
                    p_local_R=p_rel_R, q_local_R=q_rel_R,
                    p_local_L=self._hand_anchor_local("left"), q_local_L=q_rel_L,
                    target_R_R=R_level, target_R_L=R_level,
                    ori_weight=0.50, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                )
            if ik_carry["ok"]:
                self.held_bimanual_info["p_carry_in_pelvis"] = p_carry_pelvis.copy()
                self.bimanual_carry_goals = dict(ik_carry["q_targets"])
                # 闭链 50Hz SO(3) 全程水平收回 (0.70s 平滑迁移 + 0.80s 有界下垂前馈稳姿，对齐实时躯干朝向)
                start_obj_p = self.object_pos(obj_name).copy()
                sq_start = float(self._squat_depth)
                sqp_start = float(self._squat_pitch_target)
                for st_i in range(85):
                    u_mv = min_jerk(min(1.0, (st_i + 1) / 45.0))
                    if sq_start > 0.01:
                        if st_i < 44:
                            self._leg_mode = "squat"
                            self._squat_depth = sq_start * (1.0 - u_mv)
                            self._squat_pitch_target = sqp_start * (1.0 - u_mv)
                        else:
                            self._squat_depth = 0.0
                            self._squat_pitch_target = 0.0
                            self._leg_mode = "stance"
                    plv_live = self.d.xpos[self.pelvis_bid]
                    _, _, _, cyaw_st = self.robot_pose()
                    c_cy, s_cy = math.cos(cyaw_st), math.sin(cyaw_st)
                    end_c = np.array([
                        float(plv_live[0]) + c_cy * float(p_carry_pelvis[0]),
                        float(plv_live[1]) + s_cy * float(p_carry_pelvis[0]),
                        float(plv_live[2]) + float(p_carry_pelvis[2]),
                    ], dtype=float)
                    t_c = (1.0 - u_mv) * start_obj_p + u_mv * end_c
                    yaw_obj_st = cyaw_st + float(yaw_rel_obj)
                    co_st, so_st = math.cos(yaw_obj_st), math.sin(yaw_obj_st)
                    R_lvl_st = np.array([[co_st, -so_st, 0.0], [so_st, co_st, 0.0], [0.0, 0.0, 1.0]], dtype=float)
                    t_l = t_c + R_lvl_st @ p_L_in_obj
                    ik_st = solve_bimanual_ik(
                        self.m, self.d, t_c, t_l,
                        p_local_R=p_rel_R, q_local_R=q_rel_R,
                        p_local_L=self._hand_anchor_local("left"), q_local_L=q_rel_L,
                        target_R_R=R_lvl_st, target_R_L=R_lvl_st,
                        ori_weight=1.10, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                        q_seed={jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL},
                        max_iters=25,
                    )
                    if ik_st["ok"] or ik_st["err_m"] < 0.08:
                        for jn, v_st in ik_st["q_targets"].items():
                            aid_st = self.act_ids[jn]
                            q_cur_st = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                            droop_ff = float(np.clip(0.40 * (float(self.ctrl_state[aid_st]) - q_cur_st), -0.035, 0.035))
                            v_cmd = float(v_st) + droop_ff
                            step_dq = float(np.clip(0.25 * (v_cmd - float(self.ctrl_state[aid_st])), -0.018, 0.018))
                            self.ctrl_state[aid_st] = float(self.ctrl_state[aid_st]) + step_dq
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                    if not self.is_stable():
                        self._detach_object_weld(obj_name, side="both")
                        self._safe_retract_to_stand(rx, ry, pyaw, side="both")
                        return False, "ROBOT_FALLEN", "双手水平闭环收回稳姿时失稳"
                self.bimanual_carry_goals = {jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL}
            else:
                if self._squat_depth > 0.01:
                    self._squat_to(0.0, target_pitch=0.0, duration=0.55)
                self.bimanual_carry_goals = dict(BI_CARRY_HIGH)
                if not self.hold_station(0.50, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals=self.bimanual_carry_goals, precise=True, quiet_stance=True):
                    self._detach_object_weld(obj_name, side="both")
                    self._safe_retract_to_stand(rx, ry, pyaw, side="both")
                    return False, "ROBOT_FALLEN", "收回双手高位携带姿态时失稳"
            return True, None, ""
        finally:
            keep_tray_phys = tray_phys if self.held_bimanual == "Tray" else set()
            for nm in shield_objs:
                if (nm != obj_name or self.held_bimanual != obj_name) and nm not in keep_tray_phys and not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)

    def execute_put_down(
        self,
        slot_pos: List[float],
        obj_name: str,
        rec_name: Optional[str] = None,
        side: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        if self.held_bimanual == obj_name or side == "both":
            return self.execute_put_down_bimanual(slot_pos, obj_name, rec_name)

        use_side = side or self.hand_holding(obj_name) or "right"
        px, py, _, pyaw = self.robot_pose()
        ometa = self.meta["objects"][obj_name]
        bottom_off = float(ometa["bottom_offset"])
        place_center = np.array([slot_pos[0], slot_pos[1], slot_pos[2] + bottom_off], dtype=float)
        surface_z = (
            float(self.meta["receptacles"][rec_name]["surface_z"])
            if (rec_name and rec_name in self.meta["receptacles"])
            else (float(slot_pos[2]) - 0.002)
        )

        rel = self.held_rel_pose.get(use_side)
        if rel is not None:
            p_rel, q_rel = rel
        else:
            p_rel = np.array([-0.045, -0.125, 0.0], dtype=float)
            q_rel = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        other_goals = self.other_arm_hold_goals(use_side)
        hand_open = self._hand_open(use_side)

        self.last_used_hand = use_side

        # 1. 直接从高位携带姿经 5-DoF 物体坐标系竖直轨迹送达槽位上方 1.5cm（避免外展摆甩）
        if rec_name == "Tray":
            tray_host = self.infer_object_receptacle("Tray")
            if tray_host in self.meta["receptacles"]:
                rec_yaw = float(self.meta["receptacles"][tray_host]["dock_pose"][2])
                if abs(_wrap_pi(rec_yaw - pyaw)) < 0.65:
                    pyaw = rec_yaw
            u_fwd_xy = np.array([math.cos(pyaw), math.sin(pyaw)], dtype=float)
            fwd_dist = float(np.dot(place_center[:2] - np.array([px, py]), u_fwd_xy))
            if fwd_dist > 0.58:
                step_f = self._safe_forward_step(
                    px, py, pyaw,
                    desired_step=fwd_dist - 0.54,
                    host_rec=tray_host,
                    max_step=0.08,
                    min_margin=0.27,
                )
                if step_f > 0.015:
                    px += step_f * float(u_fwd_xy[0])
                    py += step_f * float(u_fwd_xy[1])
                    if not self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, precise=True, quiet_stance=False):
                        return False, "ROBOT_FALLEN", "靠近托盘前移时失稳"
            elif fwd_dist < 0.48:
                step_f = max(-0.08, fwd_dist - 0.52)
                if step_f < -0.015:
                    px += step_f * float(u_fwd_xy[0])
                    py += step_f * float(u_fwd_xy[1])
                    if not self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, precise=True, quiet_stance=False):
                        return False, "ROBOT_FALLEN", "调整托盘站位后退时失稳"

        in_cavity = rec_name in ("Microwave", "Fridge", "Oven")
        if rec_name == "Fridge":
            if use_side == "left":
                odx, ody, odyaw = 2.46, 1.56, math.pi / 2.0
            else:
                odx, ody, odyaw = 2.43, 1.58, math.pi / 2.0
            carry_hold = strip_waist(self.single_carry_goals.get(use_side) or self._arm_carry(use_side))
            dist_od = math.hypot(px - odx, py - ody)
            if dist_od > 0.25:
                wps_fr = None
                if px < 2.28 or py < 1.32:
                    pre_fr = (odx, 1.25)
                    wps_pre = self.planner.plan(
                        (px, py), pre_fr,
                        obstacle_pos=self.obstacle_pos(),
                        open_states=self.open_states(),
                    )
                    wps_tail = self.planner.plan(
                        pre_fr, (odx, ody),
                        obstacle_pos=self.obstacle_pos(),
                        open_states=self.open_states(),
                    )
                    if wps_pre is not None and wps_tail is not None:
                        wps_fr = list(wps_pre)
                        for pt_t in wps_tail:
                            if not wps_fr or math.hypot(pt_t[0] - wps_fr[-1][0], pt_t[1] - wps_fr[-1][1]) >= 0.08:
                                wps_fr.append(pt_t)
                if wps_fr is None:
                    wps_fr = self.planner.plan(
                        (px, py), (odx, ody),
                        obstacle_pos=self.obstacle_pos(),
                        open_states=self.open_states(),
                    )
                if wps_fr is None:
                    return False, "PATH_BLOCKED", f"A* 无法规划至冰箱前站位 ({odx:.2f}, {ody:.2f})"
                ok_w, err_w, det_w = self.walk_to_pose((odx, ody), odyaw, wps_fr, timeout_s=10.0)
                if not ok_w:
                    return False, err_w, det_w
                px, py, _, pyaw = self.robot_pose()
            elif dist_od > 0.035 or abs(_wrap_pi(pyaw - odyaw)) > 0.12:
                if not self.hold_station(
                    0.70, hold_xy=(odx, ody), hold_yaw=odyaw,
                    act_goals={**carry_hold, **other_goals},
                    precise=True, quiet_stance=False,
                ):
                    return False, "ROBOT_FALLEN", "冰箱放物对正站位时失稳"
                px, py, _, pyaw = self.robot_pose()
            if not self.hold_station(
                0.30, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**carry_hold, **other_goals},
                precise=True, quiet_stance=True,
            ):
                return False, "ROBOT_FALLEN", "冰箱放物切入静止站姿时失稳"
        is_low_drawer = rec_name in ("Drawer", "NightstandDrawer", "Oven") or (surface_z < 0.60)
        vec_to_rob = np.array([px - place_center[0], py - place_center[1], 0.0], dtype=float)
        nv = float(np.linalg.norm(vec_to_rob[:2]))
        u_rob = vec_to_rob / nv if nv > 1e-4 else np.array([0.0, -1.0, 0.0])

        if in_cavity and rec_name != "Oven":
            if rec_name == "Fridge":
                place_center_fr = place_center + np.array([0.0, 0.06, 0.0], dtype=float)
                entry_pos = place_center_fr + np.array([0.0, -0.30, 0.038], dtype=float)
                hover_in = place_center_fr + np.array([0.0, 0.0, 0.036], dtype=float)
                place_pos = place_center_fr + np.array([0.0, 0.0, 0.015], dtype=float)
                traj = [entry_pos, hover_in, place_pos]
                retract_wp = [entry_pos]
            else:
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
        elif rec_name == "Tray":
            hover_pos = place_center + np.array([0.0, 0.0, 0.16], dtype=float)
            mid_1 = place_center + np.array([0.0, 0.0, 0.09], dtype=float)
            place_pos = place_center + np.array([0.0, 0.0, 0.055], dtype=float)
            traj = [hover_pos, mid_1, place_pos]
            retract_wp = [
                place_pos + np.array([0.0, 0.0, 0.14], dtype=float),
                place_pos + 0.14 * u_rob + np.array([0.0, 0.0, 0.16], dtype=float),
            ]
            upright_w = 0.65
        else:
            cur_obj_p = self.object_pos(obj_name)
            z_pre = min(surface_z + 0.28, float(place_center[2]) + 0.25)
            pre_hover = np.array([
                float(place_center[0]) + 0.15 * float(u_rob[0]),
                float(place_center[1]) + 0.15 * float(u_rob[1]),
                z_pre,
            ], dtype=float)
            hover_pos = place_center + np.array([0.0, 0.0, 0.18], dtype=float)
            mid_1 = place_center + np.array([0.0, 0.0, 0.07], dtype=float)
            place_pos = place_center + np.array([0.0, 0.0, 0.015], dtype=float)
            u_lat_rob = np.array([-float(u_rob[1]), float(u_rob[0])], dtype=float)
            lat_shift = abs(float(np.dot(place_center[:2] - cur_obj_p[:2], u_lat_rob)))
            if lat_shift > 0.14:
                clear_pt = np.array([
                    float(cur_obj_p[0]) + 0.12 * float(u_rob[0]),
                    float(cur_obj_p[1]) + 0.12 * float(u_rob[1]),
                    min(surface_z + 0.29, max(float(cur_obj_p[2]) + 0.03, surface_z + 0.25)),
                ], dtype=float)
                traj = [clear_pt, pre_hover, hover_pos, mid_1, place_pos]
            else:
                traj = [pre_hover, hover_pos, mid_1, place_pos]
            retract_wp = [place_pos + 0.15 * u_rob + np.array([0.0, 0.0, 0.07], dtype=float)]
            upright_w = 0.55

        held_now = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        tray_shield_objs = [oname for oname in self.meta["objects"] if oname not in held_now]
        iso_transit = (rec_name != "Tray")
        for nm in tray_shield_objs:
            self._set_obj_collision(nm, enabled=True, ignore_hand=True, ignore_held=iso_transit)
        if iso_transit:
            self._set_obj_collision(obj_name, enabled=True, held_env=True, ignore_other_objs=True)

        try:
            ok, _, err_c, det = self._move_arm_cartesian(
                traj, step_dur=0.42, side=use_side,
                p_local=p_rel, q_local=q_rel, upright_weight=upright_w,
                hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                continuous=(not in_cavity), quiet_stance=True,
            )
            if not ok:
                self.hold_station(
                    0.40, hold_xy=(px, py), hold_yaw=pyaw,
                    act_goals={**strip_waist(self._arm_carry(use_side)), **other_goals, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0},
                    quiet_stance=True,
                )
                return False, err_c, det

            # 释放前短暂停稳消除横向残余惯性，再核验冰箱纵深与离地净空 (>= 6mm)
            self.hold_station(0.20, hold_xy=(px, py), hold_yaw=pyaw, precise=True, quiet_stance=True)
            obj_bid = self.m.body(ometa["body"]).id
            cur_p = self.d.xpos[obj_bid].copy()
            if rec_name == "Fridge" and float(cur_p[1]) < 2.10:
                corr_wps = [
                    np.array([float(place_pos[0]), float(cur_p[1]), surface_z + bottom_off + 0.038], dtype=float),
                    np.array([float(place_pos[0]), float(place_pos[1]), surface_z + bottom_off + 0.036], dtype=float),
                    np.array([float(place_pos[0]), float(place_pos[1]), surface_z + bottom_off + 0.015], dtype=float),
                ]
                self._move_arm_cartesian(
                    corr_wps, step_dur=0.30, side=use_side,
                    p_local=p_rel, q_local=q_rel, upright_weight=upright_w,
                    hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                    continuous=False, gaze_anticipate=False, quiet_stance=True,
                )
                self.hold_station(0.18, hold_xy=(px, py), hold_yaw=pyaw, precise=True, quiet_stance=True)
                cur_p = self.d.xpos[obj_bid].copy()
            clr = float(cur_p[2] - bottom_off - surface_z)
            if clr < 0.006:
                fx, fy = (place_center[0], place_center[1]) if rec_name == "Tray" else (cur_p[0], cur_p[1])
                fz_off = 0.036 if rec_name == "Tray" else 0.016
                fix_pos = np.array([fx, fy, surface_z + bottom_off + fz_off], dtype=float)
                self._move_arm_cartesian(
                    [fix_pos], step_dur=0.28, side=use_side,
                    p_local=p_rel, q_local=q_rel, upright_weight=upright_w,
                    hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                    gaze_anticipate=False, quiet_stance=True,
                )

            # 3. 彻底零瞬移解焊并渐进柔顺张指，靠重力自然落地
            hand_grasp = grasp_hand_pose(ometa.get("grasp_type", "cylindrical_side"), use_side)
            hand_mid = blend_hand_pose(hand_grasp, hand_open, 0.55)
            weld_key = "weld_R" if use_side == "right" else "weld_L"
            eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[weld_key])
            j = self.m.joint(ometa["joint"])
            va = int(j.dofadr[0])
            self.d.eq_active[eq_id] = 0
            self.d.qvel[va:va + 6] = 0.0
            if rec_name == "Tray":
                t_va = int(self.m.joint(self.meta["objects"]["Tray"]["joint"]).dofadr[0])
                self.d.qvel[t_va:t_va + 6] = 0.0
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
            self.held[use_side] = None
            self.held_rel_pose[use_side] = None
            self.single_carry_goals[use_side] = None
            self._sync_hud()

            if not self.hold_station(0.22, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_goals, **hand_mid}, precise=True, quiet_stance=True):
                self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
                return False, "ROBOT_FALLEN", "渐进松手时失稳"
            if not self.hold_station(0.24, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_goals, **hand_open}, precise=True, quiet_stance=True):
                self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
                return False, "ROBOT_FALLEN", "松手张指时失稳"

            # 4. 安全撤回并折叠离台，恢复自然放松站姿后再恢复手-物全碰撞
            self._move_arm_cartesian(
                retract_wp, step_dur=0.35, side=use_side,
                hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                gaze_anticipate=False, quiet_stance=True,
            )
            if not self.hold_station(
                0.35, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**other_goals, **strip_waist(self._arm_withdraw(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0},
                quiet_stance=True,
            ):
                self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
                return False, "ROBOT_FALLEN", "撤臂离台折叠时失稳"
            if not self.hold_station(
                0.38, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**other_goals, **strip_waist(self._arm_stand(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
                quiet_stance=True, idle_breathe=True,
            ):
                self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
                return False, "ROBOT_FALLEN", "收回默认站姿时失稳"
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            self.hold_station(0.26, hold_xy=(px, py), hold_yaw=pyaw, quiet_stance=True, idle_breathe=True)
            final_p = self.d.xpos[obj_bid]
            if rec_name in self.meta["receptacles"] and rec_name != "Tray":
                dropped_z = (float(final_p[2]) - bottom_off) < (surface_z - 0.10)
                dropped_fridge_lip = (rec_name == "Fridge" and float(final_p[1]) < 1.98)
                if dropped_z or dropped_fridge_lip:
                    self.hold_station(0.25, hold_xy=(px, py), hold_yaw=pyaw, quiet_stance=True, idle_breathe=True)
                    return False, "PLACE_FAILED", f"'{obj_name}' 释放后未能稳妥停留在 '{rec_name}' 上（已滑落），请重新观测确认后再拾取"
            return True, None, ""
        finally:
            for nm in tray_shield_objs:
                if not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)
            if iso_transit and self.is_holding(obj_name):
                self._set_obj_collision(obj_name, enabled=True, held_env=True, ignore_other_objs=False)

    def execute_transfer_hand(self, from_side: str, to_side: str) -> Tuple[bool, Optional[str], str]:
        """身前双手空中交接：利用 16-DoF 共享腰部耦合 IK 在胸前安全区从一只手物理换握至另一只手。"""
        if from_side not in ("right", "left") or to_side not in ("right", "left") or from_side == to_side:
            return False, "BAD_ARGS", f"无效交接方向 {from_side} -> {to_side}"
        if self.held_bimanual is not None:
            return False, "HANDS_BUSY", f"正双手端持 '{self.held_bimanual}'，无法单手换握"
        obj_name = self.held.get(from_side)
        if obj_name is None:
            return False, "NOT_HOLDING", f"{from_side} 手当前未持有任何物体"
        if self.held.get(to_side) is not None:
            return False, "HANDS_BUSY", f"目标手 {to_side} 已持有 '{self.held[to_side]}'"

        if not self.exit_stance_to_rl():
            return False, "ROBOT_FALLEN", "交接前切换步态时失稳"
        for _ in range(30):
            if not self.is_stable():
                return False, "ROBOT_FALLEN", "交接退离台面时失稳"
            self.step_tick(-0.28, 0.0, 0.0, smooth_alpha=0.55)

        px, py, pz, pyaw = self.robot_pose()
        u_fwd = np.array([math.cos(pyaw), math.sin(pyaw), 0.0], dtype=float)
        u_right = np.array([math.sin(pyaw), -math.cos(pyaw), 0.0], dtype=float)
        ometa = self.meta["objects"][obj_name]
        gtype = ometa.get("grasp_type", "cylindrical_side")
        p_rel_from, q_rel_from = self.held_rel_pose.get(from_side) or (
            np.array([-0.045, -0.125, 0.0], dtype=float),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
        )

        # 交接点定在胸前舒适区 (fwd=0.30m, z=pz+0.24 ≈ 1.03m)，先预抬接物手再双臂耦合解算
        p_mid = np.array([px, py, pz + 0.24], dtype=float) + 0.30 * u_fwd
        recv_sgn = 1.0 if to_side == "right" else -1.0
        p_recv_pre = p_mid + recv_sgn * 0.14 * u_right + np.array([0.0, 0.0, 0.02], dtype=float)

        def _solve_bi_transfer(p_from: np.ndarray, p_to: np.ndarray, q_seed: Optional[Dict[str, float]] = None) -> Dict:
            if from_side == "right":
                return solve_bimanual_ik(
                    self.m, self.d, p_from, p_to,
                    p_local_R=p_rel_from, q_local_R=q_rel_from,
                    p_local_L=None, q_local_L=None, upright_weight=0.25,
                    target_z_R=np.array([0.0, 0.0, 1.0]),
                    target_z_L=np.array([0.0, 0.0, 1.0]),
                    q_seed=q_seed,
                )
            return solve_bimanual_ik(
                self.m, self.d, p_to, p_from,
                p_local_R=None, q_local_R=None,
                p_local_L=p_rel_from, q_local_L=q_rel_from, upright_weight=0.25,
                target_z_R=np.array([0.0, 0.0, -1.0]),
                target_z_L=np.array([0.0, 0.0, 1.0]),
                q_seed=q_seed,
            )

        def _restore_transfer_carry():
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            self.hold_station(
                0.45, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**self._arm_carry(from_side), **strip_waist(self._arm_stand(to_side))},
            )

        # 1. 接物手直接弯曲至胸前携带预备姿并双臂耦合移至胸前交接预备位（同步张指，消除高位抬手晃动）
        recv_open = self._hand_open(to_side)
        if not self.hold_station(
            0.35, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**strip_waist(self._arm_carry(from_side)), **strip_waist(self._arm_carry(to_side)), **recv_open},
            precise=True,
        ):
            return False, "ROBOT_FALLEN", "交接预抬接手时失稳"
        ik1 = _solve_bi_transfer(p_mid, p_recv_pre, q_seed=None)
        if not ik1["ok"]:
            return False, "OUT_OF_REACH", f"双臂无法协同移至胸前交接预备位 (err={ik1['err_m']:.3f}m)"
        if not self.hold_station(
            0.50, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**ik1["q_targets"], **recv_open}, precise=True,
        ):
            return False, "ROBOT_FALLEN", "交接送至胸前时失稳"

        # 2. 基于实时物体位姿让接物手平稳靠拢，再打开手-物碰撞做五指柔顺闭合
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        live_obj = self.object_pos(obj_name).copy()
        p_touch = live_obj + recv_sgn * 0.01 * u_right
        ik2 = _solve_bi_transfer(live_obj, p_touch, q_seed=ik1["q_targets"])
        if not ik2["ok"]:
            ik2 = _solve_bi_transfer(live_obj, p_touch, q_seed=None)
        if not ik2["ok"]:
            _restore_transfer_carry()
            return False, "OUT_OF_REACH", f"接物手无法贴近交接物体 (err={ik2['err_m']:.3f}m)"
        if not self.hold_station(
            0.42, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**ik2["q_targets"], **recv_open}, precise=True,
        ):
            _restore_transfer_carry()
            return False, "ROBOT_FALLEN", "交接贴近合拢前失稳"

        dist_recv = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(to_side)] - self.object_pos(obj_name)))
        if dist_recv > 0.14:
            _restore_transfer_carry()
            return False, "OUT_OF_REACH", f"接物手未有效靠近交接物体 (dist={dist_recv:.3f}m > 0.14m)"

        recv_grasp = grasp_hand_pose(gtype, to_side)
        if not self._close_hand_compliant(
            to_side, obj_name, recv_grasp,
            duration=0.36, hold_xy=(px, py), hold_yaw=pyaw, quiet_stance=True,
        ):
            _restore_transfer_carry()
            return False, "ROBOT_FALLEN", "交接接手闭合时失稳"

        # 3. 切换 <weld>: 绑定至接物手并松开原手五指
        self._attach_object_weld(obj_name, side=to_side)
        old_weld_key = "weld_R" if from_side == "right" else "weld_L"
        old_eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[old_weld_key])
        if old_eq_id >= 0:
            self.d.eq_active[old_eq_id] = 0
        self.held[from_side] = None
        self.held_rel_pose[from_side] = None
        self.single_carry_goals[from_side] = None
        self.last_used_hand = to_side
        self._sync_hud()

        if not self.hold_station(0.30, hold_xy=(px, py), hold_yaw=pyaw, act_goals=self._hand_open(from_side), precise=True):
            return False, "ROBOT_FALLEN", "交接原手松开时失稳"

        # 4. 接物手收至胸前屈肘携带姿，原手平滑收回自然放松站姿（不覆盖接触锁定指角）
        p_to, q_to = self.held_rel_pose[to_side]
        arm_carry_to = self._solve_single_carry_arm(to_side, p_to, q_to)
        self.single_carry_goals[to_side] = dict(arm_carry_to)
        final_goals = {
            **arm_carry_to,
            **strip_waist(self._arm_stand(from_side)),
            **self._hand_relaxed(from_side),
            "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0,
        }
        if not self.hold_station(0.50, hold_xy=(px, py), hold_yaw=pyaw, act_goals=final_goals, precise=True, quiet_stance=True, idle_breathe=True):
            return False, "ROBOT_FALLEN", "交接完成收臂时失稳"
        return True, None, ""

    def execute_put_down_bimanual(
        self,
        slot_pos: List[float],
        obj_name: str,
        rec_name: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        """双臂协同零瞬移放回目标槽位并重力落台。"""
        px, py, _, yaw0 = self.robot_pose()
        pyaw = yaw0
        ometa = self.meta["objects"][obj_name]
        bottom_off = float(ometa["bottom_offset"])
        hw = float(ometa.get("bimanual_half_width", 0.185))
        dz = float(ometa.get("bimanual_grasp_dz", 0.065))
        place_center = np.array([slot_pos[0], slot_pos[1], slot_pos[2] + bottom_off], dtype=float)
        surface_z = (
            float(self.meta["receptacles"][rec_name]["surface_z"])
            if (rec_name and rec_name in self.meta["receptacles"])
            else (float(slot_pos[2]) - 0.002)
        )

        info = self.held_bimanual_info or {}
        p_rel_R = info.get("p_rel_R", np.array([-0.045, -0.125, 0.0], dtype=float))
        q_rel_R = info.get("q_rel_R", np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
        p_L_in_obj = info.get("p_L_in_obj")
        q_rel_L = info.get("q_rel_L")
        yaw_rel_obj = float(info.get("yaw_rel_obj", 0.0))

        if rec_name and rec_name in self.meta["receptacles"]:
            rec_yaw = float(self.meta["receptacles"][rec_name]["dock_pose"][2])
            if abs(_wrap_pi(rec_yaw - pyaw)) < 0.65:
                pyaw = rec_yaw
        u_fwd = np.array([math.cos(pyaw), math.sin(pyaw), 0.0], dtype=float)
        u_right = np.array([math.sin(pyaw), -math.cos(pyaw), 0.0], dtype=float)
        u_rob = -u_fwd

        co, so = math.cos(pyaw + yaw_rel_obj), math.sin(pyaw + yaw_rel_obj)
        R_place = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        p_local_L_arg = self._hand_anchor_local("left") if (p_L_in_obj is not None and q_rel_L is not None) else None
        target_R_arg = R_place if (p_L_in_obj is not None and q_rel_L is not None) else None

        # 若停靠刹车惯性导致躯干距放置中心过近，先平滑退步拉开至安全作业距，防止托盘下放时躯干抵撞桌沿倾斜
        is_tray = bool(ometa.get("is_tray", False))
        phys_passengers = self.objects_on_tray() if is_tray else []
        for pname in phys_passengers:
            self._set_obj_collision(pname, enabled=True, ignore_hand=True)
        is_low_tray = is_tray and (surface_z < 0.72)
        fwd_dist = float(np.dot(place_center[:2] - np.array([px, py]), u_fwd[:2]))
        too_close_thr = 0.45 if is_low_tray else (0.40 if is_tray else 0.39)
        bk_target = 0.50 if is_low_tray else (0.46 if is_tray else 0.48)
        if fwd_dist < too_close_thr:
            if not self.exit_stance_to_rl():
                return False, "ROBOT_FALLEN", "双手放置前退步切回步态时失稳"
            n_bk = 180 if is_tray else 45
            bk_alpha = 0.24 if is_tray else 0.55
            for bk_p in range(n_bk):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "双手放置前退步拉开距离时失稳"
                if is_tray:
                    self._update_walking_arm_control(bk_p)
                    v_bk = -0.12 * min_jerk(min(1.0, (bk_p + 1) / 35.0))
                else:
                    v_bk = -0.30
                self.step_tick(v_bk, 0.0, 0.0, smooth_alpha=bk_alpha)
                px, py, _, _ = self.robot_pose()
                fwd_dist = float(np.dot(place_center[:2] - np.array([px, py]), u_fwd[:2]))
                if fwd_dist >= bk_target:
                    if is_tray:
                        for dec_i in range(16):
                            self._update_walking_arm_control(bk_p + 1 + dec_i)
                            self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.22)
                    break
            px, py, _, _ = self.robot_pose()
            fwd_dist = float(np.dot(place_center[:2] - np.array([px, py]), u_fwd[:2]))

        hw_eff = hw + (0.012 if is_tray else 0.010)
        # 保持躯干距放置中心约 0.50m (低桌托盘) / 0.46m (托盘) / 0.48m，在安全边沿内协调前后与横向对正后再下放
        step_f = self._safe_forward_step(
            px, py, pyaw,
            desired_step=fwd_dist - (0.49 if is_low_tray else (0.46 if is_tray else 0.48)),
            host_rec=rec_name,
            max_step=0.16,
            min_margin=0.24 if is_low_tray else (0.20 if is_tray else 0.25),
        )
        lat_err = float(np.dot(place_center[:2] - np.array([px, py]), u_right[:2]))
        step_r = float(np.clip(lat_err, -0.15, 0.15))
        rx = px + step_f * u_fwd[0] + step_r * u_right[0]
        ry = py + step_f * u_fwd[1] + step_r * u_right[1]
        yaw_err = abs(_wrap_pi(pyaw - float(self.robot_pose()[3])))
        step_thr = 0.06 if is_tray else 0.02
        if abs(step_f) > step_thr or abs(step_r) > step_thr or yaw_err > 0.18:
            align_dur = 0.90 if is_tray else 0.65
            if not self.hold_station(
                align_dur, hold_xy=(rx, ry), hold_yaw=pyaw,
                act_goals=(None if is_tray else {"waist_pitch_joint": -0.12}),
                precise=True, quiet_stance=False,
                level_bimanual=is_tray,
            ):
                if self.bimanual_carry_goals:
                    self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals=self.bimanual_carry_goals)
                return False, "ROBOT_FALLEN", "双手放置前调整站位时失稳"

        if not self.enter_quiet_stance():
            if self.bimanual_carry_goals:
                self.hold_station(0.40, hold_xy=(px, py), hold_yaw=pyaw, act_goals=self.bimanual_carry_goals, quiet_stance=True)
            return False, "ROBOT_FALLEN", "双手放置切入静止站姿时失稳"
        rx_live, ry_live, _, yaw_live = self.robot_pose()
        rx, ry = rx_live, ry_live
        place_yaw = yaw_live if abs(_wrap_pi(pyaw - yaw_live)) > 0.16 else pyaw
        if place_yaw != pyaw:
            co, so = math.cos(place_yaw + yaw_rel_obj), math.sin(place_yaw + yaw_rel_obj)
            R_place = np.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            target_R_arg = R_place if (p_L_in_obj is not None and q_rel_L is not None) else None

        def _pair(z_off: float) -> Tuple[np.ndarray, np.ndarray]:
            c_pt = place_center + np.array([0.0, 0.0, z_off], dtype=float)
            if p_L_in_obj is not None:
                l_pt = c_pt + R_place @ p_L_in_obj
            else:
                l_pt = c_pt + np.array([0.0, 0.0, dz], dtype=float) - hw * u_right
            return c_pt, l_pt

        traj_rl = [_pair(0.16), _pair(0.06), _pair(0.009 if is_tray else 0.016)]
        phys_passengers = sorted(set(phys_passengers) | (set(self.objects_on_tray()) if is_tray else set()))
        for pname in phys_passengers:
            self._set_obj_collision(pname, enabled=True, ignore_hand=True)
        if is_tray and p_L_in_obj is not None and q_rel_L is not None:
            ok, err_c, det = True, None, ""
            cur_c = self.object_pos(obj_name).copy()
            squat_need = float(np.clip((0.76 - surface_z) / 0.13, 0.0, 0.62))
            over_c = np.array([place_center[0], place_center[1], max(float(cur_c[2]) - 0.02, surface_z + bottom_off + 0.14)], dtype=float)
            touch_c = np.array([place_center[0], place_center[1], surface_z + bottom_off + 0.007], dtype=float)
            lower_segs = [(cur_c, over_c, 42, False), (over_c, touch_c, 65, True)]
            for p0_l, p1_l, n_lt, do_sq in lower_segs:
                for lt_i in range(n_lt):
                    u_lt = min_jerk((lt_i + 1) / float(n_lt))
                    if do_sq and squat_need > 0.05:
                        self._leg_mode = "squat"
                        self._squat_depth = squat_need * u_lt
                        self._squat_pitch_target = 0.14
                    t_c_lt = (1.0 - u_lt) * p0_l + u_lt * p1_l
                    t_l_lt = t_c_lt + R_place @ p_L_in_obj
                    ik_lt = solve_bimanual_ik(
                        self.m, self.d, t_c_lt, t_l_lt,
                        p_local_R=p_rel_R, q_local_R=q_rel_R,
                        p_local_L=p_local_L_arg, q_local_L=q_rel_L,
                        target_R_R=R_place, target_R_L=R_place,
                        ori_weight=1.10, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                        waist_pitch_limits=(-0.22, 0.26),
                        q_seed={jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL},
                        max_iters=25,
                    )
                    if ik_lt["ok"] or ik_lt["err_m"] < 0.08:
                        for jn, v_lt in ik_lt["q_targets"].items():
                            aid_lt = self.act_ids[jn]
                            q_cur_lt = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                            droop_ff = float(np.clip(0.40 * (float(self.ctrl_state[aid_lt]) - q_cur_lt), -0.035, 0.035))
                            v_cmd = float(v_lt) + droop_ff
                            step_dq = float(np.clip(0.24 * (v_cmd - float(self.ctrl_state[aid_lt])), -0.016, 0.016))
                            self.ctrl_state[aid_lt] = float(self.ctrl_state[aid_lt]) + step_dq
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                    if not self.is_stable():
                        ok, err_c, det = False, "ROBOT_FALLEN", "双手闭环平稳下放托盘时失稳"
                        break
                if not ok:
                    break
        else:
            ok, _, err_c, det = self._move_bimanual_cartesian(
                traj_rl, step_dur=(0.62 if is_tray else 0.45),
                p_local_R=p_rel_R, q_local_R=q_rel_R,
                p_local_L=p_local_L_arg, q_local_L=q_rel_L,
                target_R_R=target_R_arg, target_R_L=target_R_arg,
                ori_weight=((0.85 if is_tray else 0.40) if target_R_arg is not None else 0.0),
                upright_weight=0.45,
                q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                hold_xy=(rx, ry), hold_yaw=pyaw, quiet_stance=True,
            )
        if not ok:
            for pname in phys_passengers:
                self._set_obj_collision(pname, enabled=True, ignore_hand=False)
            if self._squat_depth > 0.01:
                self._squat_to(0.0, target_pitch=0.0, duration=0.75)
            if self.bimanual_carry_goals:
                self.hold_station(0.40, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals=self.bimanual_carry_goals)
            return False, err_c, det

        self.hold_station(0.30 if is_tray else 0.20, hold_xy=(rx, ry), hold_yaw=pyaw, precise=True, quiet_stance=True)
        obj_bid = self.m.body(ometa["body"]).id
        cur_p = self.d.xpos[obj_bid].copy()
        clr = float(cur_p[2] - bottom_off - surface_z)
        clr_lo = 0.003 if is_tray else 0.006
        clr_hi = 0.020 if is_tray else 0.040
        if clr < clr_lo or clr > clr_hi:
            fix_c = np.array([cur_p[0], cur_p[1], surface_z + bottom_off + (0.008 if is_tray else 0.018)], dtype=float)
            fix_l = (fix_c + R_place @ p_L_in_obj) if p_L_in_obj is not None else (fix_c + np.array([0.0, 0.0, dz], dtype=float) - hw * u_right)
            if is_tray and p_L_in_obj is not None and q_rel_L is not None:
                for fx_i in range(30):
                    u_fx = min_jerk((fx_i + 1) / 30.0)
                    t_c_fx = (1.0 - u_fx) * cur_p + u_fx * fix_c
                    t_l_fx = t_c_fx + R_place @ p_L_in_obj
                    ik_fx = solve_bimanual_ik(
                        self.m, self.d, t_c_fx, t_l_fx,
                        p_local_R=p_rel_R, q_local_R=q_rel_R,
                        p_local_L=p_local_L_arg, q_local_L=q_rel_L,
                        target_R_R=R_place, target_R_L=R_place,
                        ori_weight=1.10, q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                        waist_pitch_limits=(-0.22, 0.26),
                        q_seed={jn: float(self.ctrl_state[self.act_ids[jn]]) for jn in IK_JOINTS_BIMANUAL},
                        max_iters=25,
                    )
                    if ik_fx["ok"] or ik_fx["err_m"] < 0.08:
                        for jn, v_fx in ik_fx["q_targets"].items():
                            aid_fx = self.act_ids[jn]
                            q_cur_fx = float(self.d.qpos[int(self.m.joint(jn).qposadr[0])])
                            droop_ff = float(np.clip(0.40 * (float(self.ctrl_state[aid_fx]) - q_cur_fx), -0.035, 0.035))
                            v_cmd = float(v_fx) + droop_ff
                            step_dq = float(np.clip(0.22 * (v_cmd - float(self.ctrl_state[aid_fx])), -0.014, 0.014))
                            self.ctrl_state[aid_fx] = float(self.ctrl_state[aid_fx]) + step_dq
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
                for _ in range(8):
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.35)
            else:
                self._move_bimanual_cartesian(
                    [(fix_c, fix_l)], step_dur=0.32,
                    p_local_R=p_rel_R, q_local_R=q_rel_R,
                    p_local_L=p_local_L_arg, q_local_L=q_rel_L,
                    target_R_R=target_R_arg, target_R_L=target_R_arg,
                    ori_weight=(0.55 if target_R_arg is not None else 0.0),
                    upright_weight=0.35,
                    q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
                    hold_xy=(rx, ry), hold_yaw=pyaw, quiet_stance=True,
                )

        # 彻底零瞬移解开双侧约束，靠重力自然落台（托盘与乘客保持全物理交互）
        for key in ("weld_R", "connect_L"):
            eid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[key])
            if eid >= 0:
                self.d.eq_active[eid] = 0
        j = self.m.joint(ometa["joint"])
        va = int(j.dofadr[0])
        self.d.qvel[va:va + 6] = 0.0
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        released_passengers = list(self.tray_passengers)
        self.tray_passengers = []
        for pname, _, _ in released_passengers:
            pj = self.m.joint(self.meta["objects"][pname]["joint"])
            pva = int(pj.dofadr[0])
            self.d.qvel[pva:pva + 6] = 0.0
            self._set_obj_collision(pname, enabled=True, ignore_hand=True)

        def _restore_released_collisions():
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            for pname, _, _ in released_passengers:
                self._set_obj_collision(pname, enabled=True, ignore_hand=False)
            for pname in phys_passengers:
                self._set_obj_collision(pname, enabled=True, ignore_hand=False)

        self.held_bimanual = None
        self.held_bimanual_info = None
        self.bimanual_carry_goals = None
        self.held = {"right": None, "left": None}
        self.held_rel_pose = {"right": None, "left": None}
        self.single_carry_goals = {"right": None, "left": None}
        self._sync_hud()

        if not self.hold_station(0.45, hold_xy=(rx, ry), hold_yaw=pyaw, act_goals={**HAND_OPEN, **HAND_OPEN_LEFT}, precise=True, quiet_stance=True):
            _restore_released_collisions()
            return False, "ROBOT_FALLEN", "双手松开大件时失稳"

        # 掌心内向同步轻外扩+上抬脱离盘缘，再退离台面后经 WITHDRAW -> STAND 自然收臂（不举高摆臂）
        R_gR_ret, R_gL_ret = bimanual_grasp_frames(u_fwd, u_right, cradle_rad=0.16 if is_tray else 0.08)
        live_c = self.object_pos(obj_name) + np.array([0.0, 0.0, 0.050 if is_tray else dz], dtype=float)
        retract_dz = 0.16 if is_tray else 0.10
        out_r = live_c + (hw_eff + 0.12) * u_right + np.array([0.0, 0.0, retract_dz], dtype=float)
        out_l = live_c - (hw_eff + 0.12) * u_right + np.array([0.0, 0.0, retract_dz], dtype=float)
        self._move_bimanual_cartesian(
            [(out_r, out_l)], step_dur=0.32,
            target_R_R=R_gR_ret, target_R_L=R_gL_ret, ori_weight=0.45,
            q_nat_override=Q_NATURAL_BIMANUAL_CARRY,
            hold_xy=(rx, ry), hold_yaw=pyaw, quiet_stance=True,
        )
        if not self.hold_station(
            0.45, hold_xy=(rx, ry), hold_yaw=pyaw,
            act_goals={**ARM_WITHDRAW, **strip_waist(LEFT_ARM_WITHDRAW)}, quiet_stance=True,
        ):
            _restore_released_collisions()
            return False, "ROBOT_FALLEN", "双手离台撤臂时失稳"
        if self._squat_depth > 0.01:
            stand_up_goals = {
                **ARM_WITHDRAW, **strip_waist(LEFT_ARM_WITHDRAW),
                "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0,
            }
            if not self._squat_to(0.0, target_pitch=0.0, duration=0.75, act_goals=stand_up_goals):
                _restore_released_collisions()
                return False, "ROBOT_FALLEN", "双手放稳托盘后起身时失稳"
        if not self.exit_stance_to_rl():
            _restore_released_collisions()
            return False, "ROBOT_FALLEN", "双手放稳后切回步态时失稳"
        rec_aabb = (
            self.meta["receptacles"][rec_name]["aabb"]
            if (rec_name and rec_name in self.meta["receptacles"])
            else None
        )
        for k_bk in range(90):
            if not self.is_stable():
                _restore_released_collisions()
                return False, "ROBOT_FALLEN", "双手放稳后退离台面时失稳"
            cur_x, cur_y, _, _ = self.robot_pose()
            bk_dist = float((rx - cur_x) * u_fwd[0] + (ry - cur_y) * u_fwd[1])
            clear_rec = True
            if rec_aabb is not None:
                clear_rec = not (
                    rec_aabb[0] - 0.36 <= cur_x <= rec_aabb[1] + 0.36
                    and rec_aabb[2] - 0.36 <= cur_y <= rec_aabb[3] + 0.36
                )
            if k_bk >= 28 and bk_dist >= 0.28 and clear_rec:
                break
            v_bk_post = -0.24 * min_jerk(min(1.0, (k_bk + 1) / 20.0))
            self.step_tick(v_bk_post, 0.0, 0.0, smooth_alpha=0.35)
        bx, by, _, _ = self.robot_pose()
        back_xy = (bx, by)
        if not self.hold_station(
            0.40, hold_xy=back_xy, hold_yaw=pyaw,
            act_goals={**ARM_STAND, **LEFT_ARM_STAND, **HAND_RELAXED, **HAND_RELAXED_LEFT},
            quiet_stance=True, idle_breathe=True,
        ):
            _restore_released_collisions()
            return False, "ROBOT_FALLEN", "双手回站姿时失稳"
        _restore_released_collisions()
        self.hold_station(0.22, hold_xy=back_xy, hold_yaw=pyaw, quiet_stance=True, idle_breathe=True)
        return True, None, ""

    def execute_drop(self, side: str = "auto") -> Tuple[bool, Optional[str], str]:
        """先退离台面边缘 ~20cm 再降低手臂靠重力自然放落地面 (支持单/双手，零 qpos 瞬移)。"""
        if self.held_bimanual is not None:
            obj_name = self.held_bimanual
            ometa = self.meta["objects"][obj_name]
            if not self.exit_stance_to_rl():
                return False, "ROBOT_FALLEN", "双手放下前切回步态时失稳"
            px0_d, py0_d, _, _ = self.robot_pose()
            for _ in range(95):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "双手放下前退离台面时失稳"
                self.step_tick(-0.30, 0.0, 0.0, smooth_alpha=0.55)
                px_c, py_c, _, _ = self.robot_pose()
                oxy = self.object_pos(obj_name)
                over_rec = any(
                    r["aabb"][0] - 0.04 <= float(oxy[0]) <= r["aabb"][1] + 0.04
                    and r["aabb"][2] - 0.04 <= float(oxy[1]) <= r["aabb"][3] + 0.04
                    for r in self.meta["receptacles"].values()
                    if not r.get("is_room_door")
                )
                if math.hypot(px_c - px0_d, py_c - py0_d) >= 0.22 and (not over_rec):
                    break
            px, py, _, pyaw = self.robot_pose()
            fx, fy = math.cos(pyaw), math.sin(pyaw)
            u_right = np.array([math.sin(pyaw), -math.cos(pyaw), 0.0], dtype=float)
            hw = float(ometa.get("bimanual_half_width", 0.185))
            bottom_off = float(ometa["bottom_offset"])
            info = self.held_bimanual_info or {}
            p_rel_R = info.get("p_rel_R", np.array([-0.045, -0.125, 0.0]))
            q_rel_R = info.get("q_rel_R", np.array([1.0, 0.0, 0.0, 0.0]))
            tgt_c = np.array([px + 0.30 * fx, py + 0.30 * fy, max(0.58, bottom_off + 0.45)])
            self._move_bimanual_cartesian(
                [(tgt_c, tgt_c - hw * u_right)], step_dur=0.40,
                p_local_R=p_rel_R, q_local_R=q_rel_R, upright_weight=0.30,
                target_z_R=np.array([0.0, 0.0, 1.0]), target_z_L=np.array([0.0, 0.0, 1.0]),
                hold_xy=(px, py), hold_yaw=pyaw,
            )
            phys_drop = self.objects_on_tray() if obj_name == "Tray" else []
            for key in ("weld_R", "connect_L"):
                eid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[key])
                if eid >= 0:
                    self.d.eq_active[eid] = 0
            j = self.m.joint(ometa["joint"])
            self.d.qvel[int(j.dofadr[0]):int(j.dofadr[0]) + 6] = 0.0
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
            released_passengers = list(self.tray_passengers)
            self.tray_passengers = []
            for pname, _, _ in released_passengers:
                pj = self.m.joint(self.meta["objects"][pname]["joint"])
                self.d.qvel[int(pj.dofadr[0]):int(pj.dofadr[0]) + 6] = 0.0
                self._set_obj_collision(pname, enabled=True, ignore_hand=True)
            self.held_bimanual = None
            self.held_bimanual_info = None
            self.bimanual_carry_goals = None
            self.held = {"right": None, "left": None}
            self.held_rel_pose = {"right": None, "left": None}
            self.single_carry_goals = {"right": None, "left": None}
            self._sync_hud()
            self.hold_station(0.55, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**HAND_OPEN, **HAND_OPEN_LEFT}, precise=True)
            self._safe_retract_to_stand(px, py, pyaw, side="both")
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            for pname, _, _ in released_passengers:
                self._set_obj_collision(pname, enabled=True, ignore_hand=False)
            for pname in phys_drop:
                self._set_obj_collision(pname, enabled=True, ignore_hand=False)
            return True, None, ""

        use_side = side if side in ("right", "left") else ("right" if self.held["right"] else "left")
        obj_name = self.held.get(use_side)
        assert obj_name is not None, f"{use_side} 手未持物"
        if not self.exit_stance_to_rl():
            return False, "ROBOT_FALLEN", "原地放下前切回步态时失稳"
        px0_d, py0_d, _, _ = self.robot_pose()
        for _ in range(95):
            if not self.is_stable():
                return False, "ROBOT_FALLEN", "原地放下前退离台面时失稳"
            self.step_tick(-0.30, 0.0, 0.0, smooth_alpha=0.55)
            px_c, py_c, _, _ = self.robot_pose()
            oxy = self.object_pos(obj_name)
            over_rec = any(
                r["aabb"][0] - 0.04 <= float(oxy[0]) <= r["aabb"][1] + 0.04
                and r["aabb"][2] - 0.04 <= float(oxy[1]) <= r["aabb"][3] + 0.04
                for r in self.meta["receptacles"].values()
                if not r.get("is_room_door")
            )
            if math.hypot(px_c - px0_d, py_c - py0_d) >= 0.22 and (not over_rec):
                break

        px, py, _, pyaw = self.robot_pose()
        p_rel, q_rel = self.held_rel_pose[use_side] or (np.array([-0.045, -0.125, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
        fx, fy = math.cos(pyaw), math.sin(pyaw)
        lat_sign = 1.0 if use_side == "right" else -1.0
        rx, ry = math.sin(pyaw) * lat_sign, -math.cos(pyaw) * lat_sign
        ometa = self.meta["objects"][obj_name]
        bottom_off = float(ometa["bottom_offset"])
        other_goals = self.other_arm_hold_goals(use_side)
        drop_tgt = np.array([px + 0.25 * fx + 0.16 * rx, py + 0.25 * fy + 0.16 * ry, max(0.56, bottom_off + 0.45)])
        self._move_arm_cartesian(
            [drop_tgt], step_dur=0.40, side=use_side,
            p_local=p_rel, q_local=q_rel, upright_weight=0.35,
            hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
        )

        weld_key = "weld_R" if use_side == "right" else "weld_L"
        eq_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, ometa[weld_key])
        j = self.m.joint(ometa["joint"])
        va = int(j.dofadr[0])
        self.d.eq_active[eq_id] = 0
        self.d.qvel[va:va + 6] = 0.0
        self._set_obj_collision(obj_name, enabled=True, ignore_hand=True)
        self.held[use_side] = None
        self.held_rel_pose[use_side] = None
        self.single_carry_goals[use_side] = None
        self._sync_hud()

        if not self.hold_station(0.55, hold_xy=(px, py), hold_yaw=pyaw, act_goals={**other_goals, **self._hand_open(use_side)}, precise=True):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "原地放下松手时失稳"
        if not self.hold_station(
            0.35, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**other_goals, **strip_waist(self._arm_withdraw(use_side)), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0},
        ):
            self._set_obj_collision(obj_name, enabled=True, ignore_hand=False)
            return False, "ROBOT_FALLEN", "原地放下撤臂时失稳"
        if not self.hold_station(
            0.40, hold_xy=(px, py), hold_yaw=pyaw,
            act_goals={**other_goals, **strip_waist(self._arm_stand(use_side)), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
            quiet_stance=True, idle_breathe=True,
        ):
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
            for gname in ("drw_front_col", "drw_handle_col", "drw_l_col", "drw_r_col"):
                gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self.m.geom_contype[gid] = 0
                    self.m.geom_conaffinity[gid] = 0
        elif rec_name == "NightstandDrawer":
            for gname in ("nsd_front_col", "nsd_handle_col", "nsd_l_col", "nsd_r_col"):
                gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, gname)
                if gid >= 0:
                    self.m.geom_contype[gid] = 0
                    self.m.geom_conaffinity[gid] = 0
        else:
            self._set_body_collision(door_body, enabled=False)

    def _choose_container_hand(
        self, rec_name: str, open_it: bool, h_pos: np.ndarray, from_east: bool, req_side: str = "auto",
    ) -> Optional[str]:
        if req_side in ("right", "left"):
            return req_side if (self.held_bimanual is None and self.held[req_side] is None) else None
        if self.force_fixed_right:
            return self.free_hand(prefer="right")
        rec = self.meta["receptacles"][rec_name]
        ergo = rec.get("ergonomic_open_hand" if open_it else "ergonomic_close_hand", "right")
        if rec_name == "BedroomDoor" and from_east and open_it:
            ergo = "left" if ergo == "right" else ("right" if ergo == "left" else ergo)
        if ergo == "nearest":
            return self.choose_ergonomic_hand(h_pos)
        return self.free_hand(prefer=ergo)

    def execute_container(self, rec_name: str, open_it: bool = True, side: str = "auto") -> Tuple[bool, Optional[str], str]:
        """用物理五指按人体工学选抓住被动门/抽屉/房门把手，操作期间屏蔽未持握物体防手指/腕部误碰扫落。"""
        live_sys1 = self.vision_pipeline is not None and getattr(self.vision_pipeline, "continuous_monitor", False)
        if self.perception_mode != "oracle" and not live_sys1:
            self.set_vision_overlay([])
        held_all = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        shield_objs = [oname for oname in self.meta["objects"] if oname not in held_all]
        for oname in shield_objs:
            self._set_obj_collision(oname, enabled=True, ignore_hand=True)
        try:
            return self._execute_container_impl(rec_name, open_it=open_it, side=side)
        finally:
            for oname in shield_objs:
                if not self.is_holding(oname):
                    self._set_obj_collision(oname, enabled=True, ignore_hand=False)

    def _execute_container_impl(self, rec_name: str, open_it: bool = True, side: str = "auto") -> Tuple[bool, Optional[str], str]:
        """用物理五指按人体工学选抓住被动门/抽屉/房门把手，全身协同拉动开启或推回闭合（无门电机）。"""
        rec = self.meta["receptacles"][rec_name]
        j_id = self.m.joint(rec["container_joint"]).id
        q_adr = int(self.m.jnt_qposadr[j_id])
        door_body = rec["door_body"]
        px0_cur, _, _, _ = self.robot_pose()
        from_east = (rec_name == "BedroomDoor" and px0_cur >= 3.55)
        h_name = rec["handle_geom_alt"] if (rec_name == "BedroomDoor" and from_east and rec.get("handle_geom_alt")) else rec["handle_geom"]
        h_gid = self.m.geom(h_name).id
        h_probe = self.d.geom_xpos[h_gid].copy()

        both_were_free = self.both_hands_free()
        use_side = self._choose_container_hand(rec_name, open_it, h_probe, from_east, req_side=side)
        if use_side is None:
            return False, "HANDS_BUSY", f"所需手臂侧 '{side}' 或双手均被占用，请先放下物体再操作 '{rec_name}'"
        self.last_used_hand = use_side
        hand_open = self._hand_open(use_side)
        hand_grasp = HAND_GRASP if use_side == "right" else HAND_GRASP_LEFT
        arm_stand = self._arm_stand(use_side)
        conn_name = rec["connect_R"] if use_side == "right" else rec["connect_L"]

        # 预处理起手停靠位（含关大角度外摆门、Drawer、Oven 与双侧穿行 BedroomDoor）
        q_now = float(self.d.qpos[q_adr])
        if rec_name == "Fridge" and open_it and q_now < 0.3:
            cx0, cy0, _, cyaw0 = self.robot_pose()
            dx0, dy0, dyaw0 = float(rec["dock_pose"][0]), float(rec["dock_pose"][1]), float(rec["dock_pose"][2])
            if math.hypot(cx0 - dx0, cy0 - dy0) > 0.14 or abs(_wrap_pi(cyaw0 - dyaw0)) > 0.25:
                if not self.hold_station(0.65, hold_xy=(dx0, dy0), hold_yaw=dyaw0, precise=True, quiet_stance=False):
                    return False, "ROBOT_FALLEN", "打开冰箱前对正站位时失稳"
        if rec_name == "Fridge" and not open_it and q_now > 0.8:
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
        elif rec_name in ("Drawer", "NightstandDrawer"):
            cx0, cy0, _, cyaw0 = self.robot_pose()
            target_pre = rec["dock_pose"] if open_it else rec["open_dock_pose"]
            dx0, dy0, dyaw0 = float(target_pre[0]), float(target_pre[1]), float(target_pre[2])
            if rec_name == "Drawer":
                # 按抽屉实时把手 X 与选用手侧动态对齐，近距采用 hold_station 精对位防转向绕行
                off = 0.30 if open_it else 0.27
                dx0 = float(np.clip(float(h_probe[0]) - off, 2.30, 2.58))
                dy0 = -0.18 if use_side == "left" else -0.06
            dist_pre = math.hypot(cx0 - dx0, cy0 - dy0)
            if dist_pre > 0.06 or abs(_wrap_pi(cyaw0 - dyaw0)) > 0.10:
                if rec_name == "Drawer" and (not open_it) and dist_pre <= 0.38:
                    if not self.hold_station(0.80, hold_xy=(dx0, dy0), hold_yaw=dyaw0, precise=True, quiet_stance=False):
                        return False, "ROBOT_FALLEN", "抽屉近距精对位时失稳"
                else:
                    ok_pre, err_c, det = self.walk_to_pose((dx0, dy0), dyaw0, [(dx0, dy0)], timeout_s=6.0)
                    if not ok_pre:
                        return False, err_c, det
        elif rec_name == "Microwave" and not open_it and q_now < -0.5:
            ok_pre, err_c, det = self.walk_to_pose((0.78, 1.32), math.pi / 2.0, [(0.78, 1.32)], timeout_s=6.0)
            if not ok_pre:
                return False, err_c, det
        elif rec_name == "Oven" and not open_it and q_now > 0.35:
            cx0, cy0, _, cyaw0 = self.robot_pose()
            dx0, dy0, dyaw0 = float(rec["open_dock_pose"][0]), float(rec["open_dock_pose"][1]), float(rec["open_dock_pose"][2])
            if math.hypot(cx0 - dx0, cy0 - dy0) > 0.16 or abs(_wrap_pi(cyaw0 - dyaw0)) > 0.25:
                ok_pre, err_c, det = self.walk_to_pose((dx0, dy0), dyaw0, [(dx0, dy0)], timeout_s=6.0)
                if not ok_pre:
                    return False, err_c, det
            self.hold_station(0.45, hold_xy=(-0.42, 1.48), hold_yaw=math.pi / 2.0, precise=True, quiet_stance=False)
        elif rec_name == "Wardrobe" and not open_it and q_now < -0.5:
            cx0, cy0, _, cyaw0 = self.robot_pose()
            dx0, dy0, dyaw0 = float(rec["open_dock_pose"][0]), float(rec["open_dock_pose"][1]), float(rec["open_dock_pose"][2])
            if math.hypot(cx0 - dx0, cy0 - dy0) > 0.14 or abs(_wrap_pi(cyaw0 - dyaw0)) > 0.22:
                wps_w = self.planner.plan(
                    (cx0, cy0), (dx0, dy0),
                    obstacle_pos=self.obstacle_pos(), open_states=self.open_states(),
                ) or [(dx0, dy0)]
                ok_pre, err_c, det = self.walk_to_pose((dx0, dy0), dyaw0, wps_w, timeout_s=8.0)
                if not ok_pre:
                    return False, err_c, det
        elif rec_name == "BedroomDoor":
            cx0, cy0, _, cyaw0 = self.robot_pose()
            if open_it:
                td = rec["dock_pose_east"] if from_east else rec["dock_pose_west"]
                dx0, dy0, dyaw0 = float(td[0]), float(td[1]), float(td[2])
                if math.hypot(cx0 - dx0, cy0 - dy0) > 0.14 or abs(_wrap_pi(cyaw0 - dyaw0)) > 0.22:
                    ok_pre, err_c, det = self.walk_to_pose((dx0, dy0), dyaw0, [(dx0, dy0)], timeout_s=8.0)
                    if not ok_pre:
                        return False, err_c, det
            elif q_now < -0.5:
                # 关南铰链卧室门前先路径规划走至西南角门外侧安全停靠位 (4.60, -1.62, yaw=-1.95)
                wps_bd = self.planner.plan(
                    (cx0, cy0), (4.60, -1.62),
                    obstacle_pos=self.obstacle_pos(), open_states=self.open_states(),
                ) or [(4.60, -1.62)]
                ok_pre, err_c, det = self.walk_to_pose((4.60, -1.62), -1.95, wps_bd, timeout_s=12.0)
                if not ok_pre:
                    return False, err_c, det

        px, py, _, pyaw = self.robot_pose()
        other_arm = self.other_arm_hold_goals(use_side)

        # 1. 计算把手坐标与连续接近轨迹
        h_pos = self.d.geom_xpos[h_gid].copy()
        if rec_name == "Fridge":
            h_pos[2] = 1.00
        elif rec_name == "Microwave":
            h_pos[2] = max(0.88, float(h_pos[2]))
        elif rec_name == "Oven":
            h_pos[2] = max(0.46, float(h_pos[2]))
            if not open_it:
                h_pos[1] = float(h_pos[1]) - 0.025
        self._record_hand_choice(use_side, h_pos, both_were_free=both_were_free)

        if rec_name == "Microwave":
            pre_h = h_pos + np.array([0.0, -0.18, 0.08], dtype=float)
            reach_traj = [pre_h, h_pos]
        elif rec_name == "Oven":
            pre_h = h_pos + np.array([0.0, -0.18, 0.12], dtype=float)
            reach_traj = [pre_h, h_pos]
        else:
            u_fwd_xy = np.array([math.cos(pyaw), math.sin(pyaw), 0.0], dtype=float)
            pre_h = h_pos - 0.14 * u_fwd_xy + np.array([0.0, 0.0, 0.04], dtype=float)
            reach_traj = [pre_h, h_pos]
        if rec_name == "Oven":
            hold_c_xy = (px, py) if ((not open_it) and q_now > 0.35) else (-0.42, 1.65)
            hold_c_yaw = math.pi / 2.0
        else:
            hold_c_xy = (px, py)
            hold_c_yaw = pyaw
        self._set_door_pull_collision(rec_name, door_body, restore=False)
        use_q_reach = rec_name not in ("Drawer", "NightstandDrawer")
        if rec_name in ("Fridge", "Microwave", "BedroomDoor", "Wardrobe") or (
            rec_name == "Drawer" and open_it and use_side == "left" and not both_were_free
        ):
            hi_c = ARM_HIGH_READY if use_side == "right" else LEFT_ARM_HIGH_READY
            self.hold_station(
                0.32, hold_xy=hold_c_xy, hold_yaw=hold_c_yaw,
                act_goals={**other_arm, **strip_waist(hi_c), **hand_open}, precise=True, quiet_stance=use_q_reach,
            )
        ok, _, err_c, det = self._move_arm_cartesian(
            reach_traj, step_dur=(0.34 if rec_name == "Oven" else 0.40), side=use_side,
            hold_xy=hold_c_xy, hold_yaw=hold_c_yaw, extra_goals={**other_arm, **hand_open},
            continuous=True, coarticulate_goals=hand_open, quiet_stance=use_q_reach,
        )
        if not ok:
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            self.hold_station(0.35, hold_xy=hold_c_xy, hold_yaw=hold_c_yaw, act_goals={**other_arm, **arm_stand, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0}, quiet_stance=use_q_reach)
            return False, err_c, det

        dist_h = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(use_side)] - h_pos))
        if dist_h > 0.16:
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            self.hold_station(0.35, hold_xy=hold_c_xy, hold_yaw=hold_c_yaw, act_goals={**other_arm, **arm_stand, "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0}, quiet_stance=use_q_reach)
            msg_h = (
                f"物理手臂未触及 {rec_name} 把手"
                if self.perception_mode != "oracle"
                else f"物理手臂未触及 {rec_name} 把手 (dist={dist_h:.3f}m)"
            )
            return False, "OUT_OF_REACH", msg_h

        if not self.hold_station(0.26, hold_xy=hold_c_xy, hold_yaw=hold_c_yaw, act_goals={**other_arm, **hand_grasp}, precise=True, quiet_stance=use_q_reach):
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            return False, "ROBOT_FALLEN", "握住容器把手时失稳"

        if use_q_reach and not self.exit_stance_to_rl():
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            return False, "ROBOT_FALLEN", "拉推容器门切换步态时失稳"

        # 2. 激活把手局部 <connect> 并沿纯被动铰链/滑轨轨迹全身协调拉动
        cid = self._attach_handle_connect(conn_name, door_body, use_side)
        q_cur = float(self.d.qpos[q_adr])
        q_seed = None

        try:
            if rec_name in ("Drawer", "NightstandDrawer"):
                is_ns = (rec_name == "NightstandDrawer")
                q_goal = (0.26 if open_it else -0.01) if is_ns else (0.32 if open_it else -0.01)
                n_sub = 16
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
                bx0 = px - (0.10 if open_it else -0.05)
                bx1 = (4.86 if open_it else 5.20) if is_ns else (2.03 if open_it else 2.70)
                for k in range(1, n_sub + 1):
                    frac = min_jerk(k / float(n_sub))
                    qk = (1.0 - frac) * q_cur + frac * q_goal
                    dq = qk - q_cur
                    tgt = gs0 + np.array([-dq, 0.0, 0.0], dtype=float)
                    bx = (1.0 - frac) * bx0 + frac * bx1
                    ik_k = solve_arm_ik(self.m, self.d, tgt, side=use_side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.22, hold_xy=(bx, py), hold_yaw=0.0, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", f"拉推 {rec_name} 时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live >= (0.20 if is_ns else 0.27)) or ((not open_it) and q_live <= 0.04):
                        break

            elif rec_name == "Oven":
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
                ry_v, rz_v = float(gs0[1] - anc[1]), float(gs0[2] - anc[2])
                th_goal = 0.62 if open_it else -0.06
                n_sub = 18
                rx0, ry0, _, _ = self.robot_pose()
                for k in range(1, n_sub + 1):
                    frac = min_jerk(k / float(n_sub))
                    th_k = (1.0 - frac) * q_cur + frac * th_goal
                    dth = th_k - q_cur
                    ct, st = math.cos(dth), math.sin(dth)
                    hy = min(2.04, anc[1] + ct * ry_v - st * rz_v)
                    hz = max(0.46, anc[2] + st * ry_v + ct * rz_v)
                    by = ((1.0 - frac) * ry0 + frac * 1.48) if open_it else ((1.0 - frac) * ry0 + frac * 1.58)
                    ik_k = solve_arm_ik(self.m, self.d, np.array([gs0[0], hy, hz]), side=use_side, q_seed=q_seed)
                    if not ik_k["ok"]:
                        ik_k = solve_arm_ik(self.m, self.d, np.array([gs0[0], hy, hz]), side=use_side, q_seed=None)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.24, hold_xy=(-0.42, by), hold_yaw=math.pi / 2.0, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推烤箱门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live >= 0.52) or ((not open_it) and q_live <= 0.08):
                        break

            elif rec_name == "Microwave":
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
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
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=use_side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.24, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推微波炉门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live <= -1.20) or ((not open_it) and q_live >= -0.10):
                        break

            elif rec_name == "Wardrobe":
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
                r_vec = gs0[:2] - anc[:2]
                th_goal = -1.48 if open_it else 0.04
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
                        bx = rx0 - 0.22 * frac
                        by = ry0 - 0.32 * frac
                        byaw = math.pi / 2.0 + 0.18 * frac
                    else:
                        bx = (1.0 - frac) * rx0 + frac * 4.14
                        by = (1.0 - frac) * ry0 + frac * 1.66
                        byaw = math.pi / 2.0
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=use_side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.24, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推衣柜门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live <= -1.00) or ((not open_it) and q_live >= -0.15):
                        break

            elif rec_name == "BedroomDoor":
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
                r_vec = gs0[:2] - anc[:2]
                th_goal = -1.55 if open_it else 0.04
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
                        if from_east:
                            bx = rx0 + 0.55 * frac
                            by = ry0 + 0.25 * frac
                            byaw = _wrap_pi(math.pi - 0.35 * frac)
                        else:
                            bx = rx0 + 0.95 * (frac ** 0.85)
                            by = ry0 - 0.04 * frac
                            byaw = -0.48 * frac
                    else:
                        bx = (1.0 - frac) * rx0 + frac * 4.08 + 0.25 * math.sin(math.pi * frac)
                        by = (1.0 - frac) * ry0 + frac * (-1.18)
                        byaw = _wrap_pi(-1.95 - 1.19 * frac)
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=use_side, q_seed=q_seed)
                    if not ik_k["ok"]:
                        ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=use_side, q_seed=None)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.24, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "开关卧室门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live <= -1.30) or ((not open_it) and q_live >= -0.14):
                        break

            else:  # Fridge: 左手拉开 / 右手推闭 全身协调大角度弧线
                anc = self.d.xanchor[j_id].copy()
                gs0 = self.d.site_xpos[self._grasp_site_id(use_side)].copy()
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
                    ik_k = solve_arm_ik(self.m, self.d, np.array([hx, hy, gs0[2]]), side=use_side, q_seed=q_seed)
                    q_seed = ik_k["q_targets"]
                    goals = {**other_arm, **ik_k["q_targets"]}
                    if not self.hold_station(0.26, hold_xy=(bx, by), hold_yaw=byaw, act_goals=goals, precise=True, interp_mode="linear", quiet_stance=False):
                        self._set_door_pull_collision(rec_name, door_body, restore=True)
                        return False, "ROBOT_FALLEN", "拉推冰箱门时失稳"
                    q_live = float(self.d.qpos[q_adr])
                    if (open_it and q_live >= 1.95) or ((not open_it) and q_live <= 0.12):
                        break
        finally:
            self.d.eq_active[cid] = 0

        # 3. 松开把手后保持步态直接收回站姿 (不外展撞门), 再恢复门碰撞并 A* 避门归位
        cx, cy, _, cyaw = self.robot_pose()
        rel_xy = (
            (min(cx - 0.08, float(rec["open_dock_pose"][0]) - 0.06), cy)
            if (rec_name in ("Drawer", "NightstandDrawer") and open_it)
            else (cx, cy)
        )
        self.hold_station(0.28, hold_xy=rel_xy, hold_yaw=cyaw, act_goals={**other_arm, **hand_open}, precise=True, quiet_stance=False)
        retract_final = {**other_arm, **strip_waist(arm_stand), **self._hand_relaxed(use_side), "waist_yaw_joint": 0.0, "waist_pitch_joint": 0.0}
        self.hold_station(0.38, hold_xy=rel_xy, hold_yaw=cyaw, act_goals=retract_final, quiet_stance=False)
        if rec_name == "BedroomDoor" and open_it:
            cx, cy, _, cyaw = self.robot_pose()
            if cy < -1.55 or cx < 3.95:
                tgt_yaw_bd = math.pi if from_east else 0.0
                self.walk_to_pose((4.08, -1.38), tgt_yaw_bd, [(4.08, -1.38)], timeout_s=6.0)
                cx, cy, _, cyaw = self.robot_pose()
        if rec_name == "Oven" and open_it:
            if not self.exit_stance_to_rl():
                self._set_door_pull_collision(rec_name, door_body, restore=True)
                return False, "ROBOT_FALLEN", "打开烤箱后切回步态时失稳"
            for _ in range(70):
                if not self.is_stable():
                    self._set_door_pull_collision(rec_name, door_body, restore=True)
                    return False, "ROBOT_FALLEN", "打开烤箱后直退时失稳"
                if self.robot_pose()[1] <= 1.48:
                    break
                self.step_tick(-0.28, 0.0, 0.0, smooth_alpha=0.55)
            cx, cy, _, cyaw = self.robot_pose()
            self.hold_station(0.25, hold_xy=(cx, cy), hold_yaw=math.pi / 2.0, quiet_stance=True)
        if rec_name in ("Drawer", "NightstandDrawer") and open_it:
            cx, cy, _, cyaw = self.robot_pose()
            target_dock = rec["open_dock_pose"]
            dx_d, dy_d, dyaw_d = float(target_dock[0]), float(target_dock[1]), float(target_dock[2])
            tgt_x = min(cx, dx_d - (0.08 if self.held_object is not None else 0.02))
            if not self.hold_station(0.60, hold_xy=(tgt_x, dy_d), hold_yaw=dyaw_d, precise=True, quiet_stance=False):
                self._set_door_pull_collision(rec_name, door_body, restore=True)
                return False, "ROBOT_FALLEN", f"打开 {rec_name} 后直退归位时失稳"
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            self.hold_station(0.25, hold_xy=(tgt_x, dy_d), hold_yaw=dyaw_d, quiet_stance=True, idle_breathe=True)
        else:
            self._set_door_pull_collision(rec_name, door_body, restore=True)
            if rec_name == "Oven" and (not open_it):
                self.hold_station(0.35, hold_xy=(cx, cy), hold_yaw=cyaw, quiet_stance=False)

            if rec_name not in ("BedroomDoor", "Oven") and (open_it or self.held_object is None):
                target_dock = rec["open_dock_pose"] if open_it else rec["dock_pose"]
                dx_d, dy_d, dyaw_d = float(target_dock[0]), float(target_dock[1]), float(target_dock[2])
                if math.hypot(cx - dx_d, cy - dy_d) > 0.12 or abs(_wrap_pi(cyaw - dyaw_d)) > 0.25:
                    wps = self.planner.plan(
                        (cx, cy), (dx_d, dy_d),
                        obstacle_pos=self.obstacle_pos(),
                        open_states=self.open_states(),
                    )
                    if wps is None:
                        wps = [(2.70, 1.12), (2.32, 1.26), (dx_d, dy_d)] if (rec_name == "Fridge" and open_it and cx > 2.55) else [(dx_d, dy_d)]
                    t_back = 14.0 if (rec_name == "Fridge" and open_it) else 10.0
                    ok_back, err_c, det = self.walk_to_pose((dx_d, dy_d), dyaw_d, wps, timeout_s=t_back)
                    if not ok_back:
                        return False, err_c, det

        if self.is_container_open(rec_name) != open_it or (
            rec_name == "Oven" and (not open_it) and float(self.d.qpos[q_adr]) > 0.28
        ):
            return False, "DOOR_NOT_REACHED", f"物理拉推后 '{rec_name}' 门角未达到{'开启' if open_it else '关闭'}阈值"
        if open_it:
            self.discovered_containers.add(rec_name)
        return True, None, ""

    # ------------------------------------------------------------------ 电器开关按钮交互
    def execute_toggle_appliance(self, app_name: str, turn_on: bool = True, side: str = "auto") -> Tuple[bool, Optional[str], str]:
        """用空闲手（按人体工学近手或指定侧）伸出食指按压/拨动电器开关，实时驱动开关关节与灯光/指示状态。"""
        app = self.meta["appliances"][app_name]
        sw = np.array(app["switch_pos"], dtype=float)
        if app_name == "BedroomLamp":
            # 触碰灯座西侧正面开关盒 (x=5.71)，避免前探过深导致脚尖顶撞床头柜底座 ns_bot_col
            sw[0] = min(float(sw[0]), 5.71)
        both_were_free = self.both_hands_free()
        if side in ("right", "left"):
            if self.held_bimanual is not None or self.held[side] is not None:
                return False, "HANDS_BUSY", f"{side} 手被占用，请先放下物体再操作 '{app_name}'"
            use_side = side
        else:
            use_side = self.choose_ergonomic_hand(sw)
            if use_side is None:
                return False, "HANDS_BUSY", f"双手均被占用，请先放下至少一件物体再操作 '{app_name}'"

        self.last_used_hand = use_side
        self._record_hand_choice(use_side, sw, both_were_free=both_were_free)

        px, py, _, pyaw = self.robot_pose()
        vec_rob = np.array([px - sw[0], py - sw[1], 0.0], dtype=float)
        nv = float(np.linalg.norm(vec_rob[:2]))
        u_rob = vec_rob / nv if nv > 1e-4 else np.array([0.0, -1.0, 0.0])

        other_goals = self.other_arm_hold_goals(use_side)
        press_pose = grasp_hand_pose("press_button", use_side)
        des_z = np.array([0.0, 0.0, -1.0 if use_side == "right" else 1.0], dtype=float)
        pre_over = sw + 0.18 * u_rob + np.array([0.0, 0.0, 0.18], dtype=float)
        pre_over[2] = min(float(pre_over[2]), 1.12)
        pre_sw = sw + 0.09 * u_rob + np.array([0.0, 0.0, 0.08], dtype=float)

        self._sync_hud()
        held_now = set(self.held_objects()) | {n for n, _, _ in self.tray_passengers}
        shield_objs = [oname for oname in self.meta["objects"] if oname not in held_now]
        for nm in shield_objs:
            self._set_obj_collision(nm, enabled=True, ignore_hand=True)
        try:
            hi_app = ARM_HIGH_READY if use_side == "right" else LEFT_ARM_HIGH_READY
            if not self.hold_station(
                0.32, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**other_goals, **strip_waist(hi_app), **press_pose}, precise=True, quiet_stance=True,
            ):
                return False, "ROBOT_FALLEN", "准备按压电器开关时失稳"
            uw_app = 0.0 if app_name == "Faucet" else 0.05
            ok, _, err_c, det = self._move_arm_cartesian(
                [pre_over, pre_sw, sw], step_dur=0.34, side=use_side,
                upright_weight=uw_app, target_z_axis=des_z,
                hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                continuous=True, coarticulate_goals=press_pose,
            )
            if not ok:
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                return False, err_c, det

            dist_sw = float(np.linalg.norm(self.d.site_xpos[self._grasp_site_id(use_side)] - sw))
            if dist_sw > 0.18:
                self._safe_retract_to_stand(px, py, pyaw, side=use_side)
                if self.perception_mode != "oracle":
                    return False, "OUT_OF_REACH", f"机械手未能触及 {app_name} 开关，请微调站位后重试"
                return False, "OUT_OF_REACH", f"机械手未触及 {app_name} 开关 (dist={dist_sw:.3f}m > 0.18m)"

            # 物理接触下平滑拨动开关关节并同步切换灯效/指示灯
            if app.get("joint"):
                j = self.m.joint(app["joint"])
                qa, va = int(j.qposadr[0]), int(j.dofadr[0])
                q0 = float(self.d.qpos[qa])
                q1 = float(app["on_val"] if turn_on else app["off_val"])
                for k in range(1, 11):
                    frac = min_jerk(k / 10.0)
                    self.d.qpos[qa] = (1.0 - frac) * q0 + frac * q1
                    self.d.qvel[va] = 0.0
                    self.step_tick(0.0, 0.0, 0.0, smooth_alpha=0.5)
            else:
                self.hold_station(0.22, hold_xy=(px, py), hold_yaw=pyaw, precise=True, quiet_stance=True)

            gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, app["indicator_geom"])
            if gid >= 0:
                self.m.geom_rgba[gid] = np.array(app["on_rgba"] if turn_on else app["off_rgba"], dtype=float)
            if app.get("light_name"):
                lid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_LIGHT, app["light_name"])
                if lid >= 0:
                    self.m.light_diffuse[lid] = np.array(app["on_diffuse"] if turn_on else app["off_diffuse"], dtype=float)
            mujoco.mj_forward(self.m, self.d)
            self.appliance_state[app_name] = bool(turn_on)
            self._sync_hud()

            self._move_arm_cartesian(
                [pre_sw, pre_over], step_dur=0.24, side=use_side,
                upright_weight=0.35, target_z_axis=des_z,
                hold_xy=(px, py), hold_yaw=pyaw, extra_goals=other_goals,
                continuous=True, gaze_anticipate=False,
            )
            # 维持高位手臂后退 25 拍远离相邻台面物体，再直接收回自然放松站姿
            if not self.exit_stance_to_rl():
                return False, "ROBOT_FALLEN", "电器开关后退切回步态时失稳"
            for _ in range(25):
                if not self.is_stable():
                    return False, "ROBOT_FALLEN", "电器开关后退时失稳"
                self.step_tick(-0.26, 0.0, 0.0, smooth_alpha=0.50)
            cx, cy, _, cyaw = self.robot_pose()
            st_arm = self._arm_stand(use_side)
            self.hold_station(
                0.42, hold_xy=(cx, cy), hold_yaw=cyaw,
                act_goals={**other_goals, **strip_waist(st_arm), **self._hand_relaxed(use_side),
                           "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
                quiet_stance=True, idle_breathe=True,
            )
            return True, None, ""
        finally:
            for nm in shield_objs:
                if not self.is_holding(nm):
                    self._set_obj_collision(nm, enabled=True, ignore_hand=False)

    # ------------------------------------------------------------------ V4 第一人称视野感知 & 动态世界扰动接口
    def get_head_cam_fov_items(self, max_dist_m: float = 5.5) -> Dict[str, Any]:
        """根据 head_cam 几何位姿与视场角过滤当前视野内的物体、容器/门及电器。"""
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        cam_pos = self.d.cam_xpos[cid].copy()
        R_cam = self.d.cam_xmat[cid].reshape(3, 3)
        fovy_deg = float(self.m.cam_fovy[cid])
        tan_y = math.tan(math.radians(fovy_deg * 0.5))
        tan_x = tan_y * (4.0 / 3.0)

        cur_room = self.current_room()
        bd_open = bool(self.is_container_open("BedroomDoor"))
        occluded_rooms: List[str] = []
        if not bd_open:
            occluded_rooms = ["Bedroom"] if cur_room != "Bedroom" else [
                r for r in self.meta.get("rooms", {}) if r != "Bedroom"
            ]

        def _project(pt: np.ndarray) -> Optional[Tuple[float, str]]:
            rel = pt - cam_pos
            xc = float(np.dot(rel, R_cam[:, 0]))
            yc = float(np.dot(rel, R_cam[:, 1]))
            zc = float(-np.dot(rel, R_cam[:, 2]))
            if zc <= 0.15 or zc > float(max_dist_m):
                return None
            if abs(xc) > zc * tan_x or abs(yc) > zc * tan_y:
                return None
            nx = xc / max(zc * tan_x, 1e-6)
            cam_side = "left" if nx < -0.18 else ("right" if nx > 0.18 else "center")
            return round(zc, 3), cam_side

        in_view_objects: List[Dict[str, Any]] = []
        for oname in self.meta["objects"]:
            if not self.is_object_visible(oname):
                continue
            pos = self.object_pos(oname)
            rm = get_room_name(self.meta, float(pos[0]), float(pos[1]))
            if rm in occluded_rooms and not self.is_holding(oname):
                continue
            proj = _project(pos)
            if proj is not None:
                in_view_objects.append({
                    "name": oname,
                    "room": rm,
                    "location": self.infer_object_receptacle(oname),
                    "distance_m": proj[0],
                    "cam_side": proj[1],
                })

        in_view_containers: List[Dict[str, Any]] = []
        for rname, rec in self.meta["receptacles"].items():
            rm = rec.get("room") or get_room_name(self.meta, 0.5 * (rec["aabb"][0] + rec["aabb"][1]), 0.5 * (rec["aabb"][2] + rec["aabb"][3]))
            if (not rec.get("is_room_door")) and (rm in occluded_rooms):
                continue
            if rec.get("handle_geom") and mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, rec["handle_geom"]) >= 0:
                pt = self.d.geom_xpos[self.m.geom(rec["handle_geom"]).id].copy()
            else:
                ax0, ax1, ay0, ay1, az0, az1 = rec["aabb"]
                pt = np.array([0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1), 0.5 * (az0 + az1)], dtype=float)
            proj = _project(pt)
            if proj is not None:
                entry: Dict[str, Any] = {
                    "name": rname,
                    "room": rm,
                    "openable": bool(rec.get("openable")),
                    "distance_m": proj[0],
                    "cam_side": proj[1],
                }
                if rec.get("openable"):
                    entry["is_open"] = self.is_container_open(rname)
                in_view_containers.append(entry)

        in_view_appliances: List[Dict[str, Any]] = []
        for aname, app in self.meta.get("appliances", {}).items():
            rm = app.get("room", "Unknown")
            if rm in occluded_rooms:
                continue
            sw = np.array(app["switch_pos"], dtype=float)
            proj = _project(sw)
            if proj is not None:
                in_view_appliances.append({
                    "name": aname,
                    "room": rm,
                    "is_on": self.is_appliance_on(aname),
                    "distance_m": proj[0],
                    "cam_side": proj[1],
                })

        in_view_objects.sort(key=lambda x: x["distance_m"])
        in_view_containers.sort(key=lambda x: x["distance_m"])
        in_view_appliances.sort(key=lambda x: x["distance_m"])
        return {
            "current_room": cur_room,
            "robot_pose": [round(v, 3) for v in self.robot_pose()],
            "in_view_objects": in_view_objects,
            "in_view_containers": in_view_containers,
            "in_view_appliances": in_view_appliances,
            "occluded_rooms": occluded_rooms,
        }

    def render_head_cam_jpeg_b64(self, width: int = 320, height: int = 240, quality: int = 75) -> str:
        """渲染当前 head_cam 第一人称图像并编码为 JPEG Base64 字符串。"""
        rgb = render_offscreen(self.m, self.d, cam="head_cam", height=int(height), width=int(width))
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def render_head_cam_rgb_only(self, width: int = 640, height: int = 480) -> np.ndarray:
        """复用持久化渲染器仅渲染 head_cam RGB（供无头 System 1 双阶段按需深度渲染）。"""
        w, h = int(width), int(height)
        if (
            self._rgbd_renderer is None
            or int(self._rgbd_renderer.width) != w
            or int(self._rgbd_renderer.height) != h
        ):
            if self._rgbd_renderer is not None:
                try:
                    self._rgbd_renderer.close()
                except Exception:
                    pass
            self._rgbd_renderer = mujoco.Renderer(self.m, height=h, width=w)
        r = self._rgbd_renderer
        mujoco.mj_forward(self.m, self.d)
        r.update_scene(self.d, camera="head_cam")
        return r.render().copy()

    def render_head_cam_rgbd(self, width: int = 640, height: int = 480) -> Dict[str, Any]:
        """复用持久化渲染器同步输出 head_cam RGB + 米制 Float32 Depth + 实时内外参（严禁用 segmentation）。"""
        w, h = int(width), int(height)
        if (
            self._rgbd_renderer is None
            or int(self._rgbd_renderer.width) != w
            or int(self._rgbd_renderer.height) != h
        ):
            if self._rgbd_renderer is not None:
                try:
                    self._rgbd_renderer.close()
                except Exception:
                    pass
            self._rgbd_renderer = mujoco.Renderer(self.m, height=h, width=w)
        r = self._rgbd_renderer
        mujoco.mj_forward(self.m, self.d)
        r.update_scene(self.d, camera="head_cam")
        rgb = r.render().copy()
        r.enable_depth_rendering()
        try:
            r.update_scene(self.d, camera="head_cam")
            depth = np.asarray(r.render(), dtype=np.float32).copy()
        finally:
            r.disable_depth_rendering()

        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        cam_pos = self.d.cam_xpos[cid].copy()
        R_cam = self.d.cam_xmat[cid].reshape(3, 3).copy()
        fovy_deg = float(self.m.cam_fovy[cid])
        fy = 0.5 * h / math.tan(math.radians(fovy_deg) * 0.5)
        fx = fy
        return {
            "rgb": rgb,
            "depth": depth,
            "width": w,
            "height": h,
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(w * 0.5),
            "cy": float(h * 0.5),
            "fovy_deg": fovy_deg,
            "cam_pos": cam_pos,
            "R_cam": R_cam,
            "room": self.current_room(),
            "robot_pose": list(self.robot_pose()),
            "held_objects": self.held_objects(),
            "closed_containers": [
                rname for rname, rec in self.meta.get("receptacles", {}).items()
                if rec.get("openable") and not rec.get("is_room_door") and not self.is_container_open(rname)
            ],
            "sim_t": float(self.sim_t),
        }

    def render_head_cam_depth_only(
        self,
        width: int = 640,
        height: int = 480,
        rgb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """复用持久化渲染器仅执行一次 Depth 渲染（复用外部已渲染 RGB，避免双倍 EGL 开销）。"""
        w, h = int(width), int(height)
        if (
            self._rgbd_renderer is None
            or int(self._rgbd_renderer.width) != w
            or int(self._rgbd_renderer.height) != h
        ):
            if self._rgbd_renderer is not None:
                try:
                    self._rgbd_renderer.close()
                except Exception:
                    pass
            self._rgbd_renderer = mujoco.Renderer(self.m, height=h, width=w)
        r = self._rgbd_renderer
        mujoco.mj_forward(self.m, self.d)
        r.enable_depth_rendering()
        try:
            r.update_scene(self.d, camera="head_cam")
            depth = np.asarray(r.render(), dtype=np.float32).copy()
        finally:
            r.disable_depth_rendering()

        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        cam_pos = self.d.cam_xpos[cid].copy()
        R_cam = self.d.cam_xmat[cid].reshape(3, 3).copy()
        fovy_deg = float(self.m.cam_fovy[cid])
        fy = 0.5 * h / math.tan(math.radians(fovy_deg) * 0.5)
        fx = fy
        return {
            "rgb": rgb if rgb is not None else np.zeros((h, w, 3), dtype=np.uint8),
            "depth": depth,
            "width": w,
            "height": h,
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(w * 0.5),
            "cy": float(h * 0.5),
            "fovy_deg": fovy_deg,
            "cam_pos": cam_pos,
            "R_cam": R_cam,
            "room": self.current_room(),
            "robot_pose": list(self.robot_pose()),
            "held_objects": self.held_objects(),
            "closed_containers": [
                rname for rname, rec in self.meta.get("receptacles", {}).items()
                if rec.get("openable") and not rec.get("is_room_door") and not self.is_container_open(rname)
            ],
            "sim_t": float(self.sim_t),
        }

    def execute_scan_view(
        self,
        mode: str = "pan",
        width: int = 640,
        height: int = 480,
    ) -> Tuple[bool, Optional[str], str, List[Dict[str, Any]]]:
        """利用 G1 真实 3-DoF 腰部关节执行主动扫视（pan / look_down / full / front），采集多视角 RGB-D。"""
        m_low = str(mode or "pan").strip().lower()
        if m_low not in ("front", "pan", "look_down", "full"):
            return False, "BAD_ARGS", f"未知扫视模式 '{mode}'，可选 front / pan / look_down / full", []

        frames: List[Dict[str, Any]] = []
        if m_low == "front":
            frames.append({**self.render_head_cam_rgbd(width=width, height=height), "view_tag": "front"})
            return True, None, "", frames

        px, py, _, pyaw = self.robot_pose()
        # 保留双手已持物的携带位姿，防止扫视时松手或抖动掉落
        carry_keep: Dict[str, float] = {}
        if self.held_bimanual is not None and self.bimanual_carry_goals:
            carry_keep.update(strip_waist(self.bimanual_carry_goals))
        else:
            for side in ("right", "left"):
                if self.held[side] is not None:
                    cg = self.single_carry_goals.get(side)
                    if cg:
                        carry_keep.update(strip_waist(cg))
                    else:
                        carry_keep.update(strip_waist(self._arm_carry(side)))
                else:
                    carry_keep.update(strip_waist(self._arm_stand(side)))
                    carry_keep.update(self._hand_relaxed(side))

        # 端持大件/托盘时降低扫视幅值保证平稳不洒物
        has_bi = self.held_bimanual is not None
        yaw_lim = 0.28 if has_bi else 0.56
        down_yaw_lim = 0.24 if has_bi else 0.48
        pitch_down = 0.16 if has_bi else 0.18
        seq: List[Tuple[str, float, float]] = []
        if m_low in ("pan", "full"):
            seq.extend([
                ("pan_left", yaw_lim, 0.0),
                ("pan_center", 0.0, 0.0),
                ("pan_right", -yaw_lim, 0.0),
            ])
        if m_low in ("look_down", "full"):
            seq.extend([
                ("look_down_left", down_yaw_lim, pitch_down),
                ("look_down_center", 0.0, pitch_down),
                ("look_down_right", -down_yaw_lim, pitch_down),
            ])

        try:
            for tag, wy, wp in seq:
                goals = {
                    **carry_keep,
                    "waist_yaw_joint": float(wy),
                    "waist_roll_joint": 0.0,
                    "waist_pitch_joint": float(wp),
                }
                if not self.hold_station(
                    0.52, hold_xy=(px, py), hold_yaw=pyaw,
                    act_goals=goals, precise=True, quiet_stance=True,
                ):
                    return False, "ROBOT_FALLEN", f"主动扫视 {tag} 时失稳", frames
                if not self.hold_station(
                    0.18, hold_xy=(px, py), hold_yaw=pyaw,
                    act_goals=goals, precise=True, quiet_stance=True,
                ):
                    return False, "ROBOT_FALLEN", f"主动扫视 {tag} 稳拍时失稳", frames
                frames.append({**self.render_head_cam_rgbd(width=width, height=height), "view_tag": tag})

            # 平滑回正腰部姿态
            self.hold_station(
                0.42, hold_xy=(px, py), hold_yaw=pyaw,
                act_goals={**carry_keep, "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0},
                precise=True, quiet_stance=True, idle_breathe=True,
            )
            return True, None, "", frames
        except Exception as e:
            return False, "SCAN_ERROR", f"{type(e).__name__}: {e}", frames

    def relocate_object(self, obj_name: str, rec_name: str, slot_idx: int = 0) -> bool:
        """动态环境扰动接口：在任务中途将未持握物体转移到另一承载体指定槽位。"""
        if obj_name not in self.meta["objects"] or self.is_holding(obj_name):
            return False
        if rec_name not in self.meta["receptacles"]:
            return False
        slots = self.meta["receptacles"][rec_name]["placement_slots"]
        if not slots:
            return False
        slot = self.find_free_slot(rec_name) or slots[min(int(slot_idx), len(slots) - 1)]
        ometa = self.meta["objects"][obj_name]
        j = self.m.joint(ometa["joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        self.d.qpos[qa:qa + 3] = np.array([float(slot[0]), float(slot[1]), float(slot[2]) + float(ometa["bottom_offset"])], dtype=float)
        self.d.qpos[qa + 3:qa + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.d.qvel[va:va + 6] = 0.0
        if self.meta["receptacles"][rec_name].get("openable") and not self.is_container_open(rec_name):
            self.discovered_containers.discard(rec_name)
        mujoco.mj_forward(self.m, self.d)
        return True

    def set_container_state(self, rec_name: str, is_open: bool) -> bool:
        """动态环境扰动接口：直接将可开关容器/房门切换为打开或关闭态。"""
        rec = self.meta["receptacles"].get(rec_name)
        if not rec or not rec.get("openable"):
            return False
        j = self.m.joint(rec["container_joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        self.d.qpos[qa] = float(rec["open_val"] if is_open else rec["closed_val"])
        self.d.qvel[va] = 0.0
        if is_open:
            self.discovered_containers.add(rec_name)
        mujoco.mj_forward(self.m, self.d)
        return True

    def set_appliance_state(self, app_name: str, is_on: bool) -> bool:
        """动态环境扰动接口：直接将可交互电器设定为开或关状态并同步灯光指示。"""
        app = self.meta.get("appliances", {}).get(app_name)
        if not app:
            return False
        self.appliance_state[app_name] = bool(is_on)
        if app.get("joint"):
            j = self.m.joint(app["joint"])
            qa, va = int(j.qposadr[0]), int(j.dofadr[0])
            self.d.qpos[qa] = float(app["on_val"] if is_on else app["off_val"])
            self.d.qvel[va] = 0.0
        gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, app["indicator_geom"])
        if gid >= 0:
            self.m.geom_rgba[gid] = np.array(app["on_rgba"] if is_on else app["off_rgba"], dtype=float)
        if app.get("light_name"):
            lid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_LIGHT, app["light_name"])
            if lid >= 0:
                self.m.light_diffuse[lid] = np.array(app["on_diffuse"] if is_on else app["off_diffuse"], dtype=float)
        mujoco.mj_forward(self.m, self.d)
        self._sync_hud()
        return True

    def drop_object_to_floor(
        self,
        obj_name: str,
        xy_pos: Optional[List[float]] = None,
        sideways: bool = True,
    ) -> bool:
        """动态环境扰动接口：模拟物体意外滑落/碰落至地板（可选侧翻），供自主巡检与深蹲拾回评测。"""
        if obj_name not in self.meta["objects"] or self.is_holding(obj_name):
            return False
        ometa = self.meta["objects"][obj_name]
        if xy_pos is not None:
            fx, fy = float(xy_pos[0]), float(xy_pos[1])
        else:
            rec = self.infer_object_receptacle(obj_name)
            if rec in self.meta["receptacles"] and "dock_pose" in self.meta["receptacles"][rec]:
                dp = self.meta["receptacles"][rec]["dock_pose"]
                p_cur = self.object_pos(obj_name)
                dx_w, dy_w = float(dp[0]) - float(p_cur[0]), float(dp[1]) - float(p_cur[1])
                nrm = math.hypot(dx_w, dy_w)
                if nrm > 1e-4:
                    fx = float(dp[0]) - 0.15 * (dx_w / nrm)
                    fy = float(dp[1]) - 0.15 * (dy_w / nrm)
                else:
                    fx, fy = float(dp[0]), float(dp[1])
            else:
                fx, fy = -0.85, 1.50
        fz = 0.08 if sideways else max(0.05, float(ometa["bottom_offset"]) + 0.02)
        quat = [0.707, 0.707, 0.0, 0.0] if sideways else [1.0, 0.0, 0.0, 0.0]
        j = self.m.joint(ometa["joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        self.d.qpos[qa:qa + 3] = np.array([fx, fy, fz], dtype=float)
        self.d.qpos[qa + 3:qa + 7] = np.array(quat, dtype=float)
        self.d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        return True
