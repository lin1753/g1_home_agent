#!/usr/bin/env python
"""verify_home_scene.py — 居家厨房场景编译、物理稳定、容器开合与视觉渲染验证。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import ASSETS, MODELS, OUT, assert_layout, render_offscreen, save_png  # noqa: E402
from sim.nav_planner import GridPlanner, compute_dock_pose, get_room_name  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

SCENE_XML = os.path.join(MODELS, "home_kitchen.xml")
SCENE_META = os.path.join(MODELS, "home_kitchen_meta.json")
POLICY_PT = os.path.join(ASSETS, "policy/motion.pt")
POLICY_CFG = os.path.join(ASSETS, "policy/g1.yaml")
LEG_ORDER_JSON = os.path.join(ASSETS, "policy/g1_12dof_joint_order.json")
VERIFY_OUT = os.path.join(OUT, "scene_verify")


def load_policy_cfg():
    with open(POLICY_CFG, "r", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    return {
        k: (np.array(v, dtype=np.float32) if isinstance(v, list) else v)
        for k, v in c.items()
    }


def get_gravity_orientation(quat):
    qw, qx, qy, qz = quat
    return np.array([
        2 * (-qz * qx + qw * qy),
        -2 * (qz * qy + qw * qx),
        1 - 2 * (qw * qw + qz * qz),
    ], dtype=np.float32)


def g1_pose_stats(d):
    h = float(d.qpos[2])
    w, x, y, z = d.qpos[3:7]
    roll = float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = float(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)))
    return h, roll, pitch, (h > 0.55 and abs(roll) < 0.5 and abs(pitch) < 0.5)


def test_layout_and_groups():
    m = mujoco.MjModel.from_xml_path(SCENE_XML)
    with open(SCENE_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(LEG_ORDER_JSON, "r", encoding="utf-8") as f:
        leg_names = json.load(f)

    body_names = ["pelvis", "R_hand_base_link", "L_hand_base_link"]
    joint_names = list(leg_names) + ["floating_base_joint"]
    act_names = list(leg_names)
    weld_names = []

    for rec in meta["receptacles"].values():
        body_names.append(rec["body"])
        if rec["openable"]:
            joint_names.append(rec["container_joint"])
            assert rec["container_actuator"] is None, f"V2 要求纯被动容器，不应存在执行器: {rec}"
            for cname in (rec["connect_R"], rec["connect_L"]):
                cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, cname)
                assert cid >= 0, f"缺少把手连接约束 {cname}"
    for forbidden_act in (
        "act_side_drawer",
        "act_mw_door",
        "act_fridge_door",
        "act_oven_door",
        "act_bedroom_door",
        "act_ns_drawer",
        "act_wardrobe_door",
    ):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, forbidden_act) < 0, (
            f"V4 禁止保留门/抽屉电动马达 {forbidden_act}"
        )

    for obj in meta["objects"].values():
        body_names.append(obj["body"])
        joint_names.append(obj["joint"])
        weld_names.extend([obj["weld"], obj["weld_L"], obj["connect_L"]])

    for app_name, app in meta.get("appliances", {}).items():
        body_names.append(app["body"])
        if app.get("joint"):
            joint_names.append(app["joint"])
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, app["indicator_geom"])
        assert gid >= 0, f"缺少电器指示几何体 {app['indicator_geom']} ({app_name})"
        if app.get("light_name"):
            lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, app["light_name"])
            assert lid >= 0, f"缺少光源 {app['light_name']}"

    head_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    assert head_cam_id >= 0, "缺少第一人称相机 head_cam"

    assert_layout(
        m,
        joint_names=joint_names,
        body_names=body_names,
        actuator_names=act_names,
        site_names=["left_palm_site", "left_grasp_site", "right_palm_site", "right_grasp_site"],
        weld_names=weld_names,
        label="home_kitchen",
    )

    bad_vis = []
    bad_col = []
    for g in range(m.ngeom):
        grp = int(m.geom_group[g])
        ct = int(m.geom_contype[g])
        ca = int(m.geom_conaffinity[g])
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
        if ct == 0 and ca == 0:
            if grp != 2:
                bad_vis.append((gname, grp, ct, ca))
        else:
            if grp != 3:
                bad_col.append((gname, grp, ct, ca))
    assert not bad_vis, f"存在非 group=2 的视觉/零碰撞 geom: {bad_vis[:5]}"
    assert not bad_col, f"存在非 group=3 的碰撞 geom: {bad_col[:5]}"

    out = {"nq": int(m.nq), "nv": int(m.nv), "nu": int(m.nu), "ngeom": int(m.ngeom), "group_check": "PASS"}
    print(f"[T1] layout & geom groups OK: {out}")
    return m, meta, leg_names, out


def _setup_controller(m, leg_names, cfg):
    leg_aid = {}
    jadr = {}
    for k, n in enumerate(leg_names):
        j = m.joint(n)
        jadr[n] = (int(j.qposadr[0]), int(j.dofadr[0]))
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        kp, kd = float(cfg["kps"][k]), float(cfg["kds"][k])
        m.actuator_gainprm[aid][0] = kp
        m.actuator_biasprm[aid][1] = -kp
        m.actuator_biasprm[aid][2] = -kd
        leg_aid[n] = aid
    return leg_aid, jadr


def _step_sim(m, d, policy, cfg, leg_names, leg_aid, jadr, state, duration, ctrl_override_fn=None):
    dt = float(cfg["simulation_dt"])
    dec = int(cfg["control_decimation"])
    da12 = cfg["default_angles"]
    n_steps = int(round(duration / dt))

    min_h = float(d.qpos[2])
    max_tilt = 0.0
    stable_all = True

    for step in range(n_steps):
        t = step * dt
        ctrl = state["base_ctrl"].copy()
        for n in leg_names:
            ctrl[leg_aid[n]] = state["leg_tgt"][n]
        if ctrl_override_fn is not None:
            for aid, val in ctrl_override_fn(t).items():
                ctrl[aid] = val
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)

        h, roll, pitch, ok = g1_pose_stats(d)
        min_h = min(min_h, h)
        max_tilt = max(max_tilt, abs(roll), abs(pitch))
        if not ok:
            stable_all = False

        state["step_idx"] += 1
        if state["step_idx"] % dec == 0:
            qj = np.array([d.qpos[jadr[n][0]] for n in leg_names], dtype=np.float32)
            dqj = np.array([d.qvel[jadr[n][1]] for n in leg_names], dtype=np.float32)
            obs = np.zeros(47, dtype=np.float32)
            obs[:3] = d.qvel[3:6] * cfg["ang_vel_scale"]
            obs[3:6] = get_gravity_orientation(d.qpos[3:7])
            obs[6:9] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            obs[9:21] = (qj - da12) * cfg["dof_pos_scale"]
            obs[21:33] = dqj * cfg["dof_vel_scale"]
            obs[33:45] = state["action"]
            phase = (state["step_idx"] * dt) % 0.8 / 0.8
            obs[45:47] = np.array([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)],
                                  dtype=np.float32)
            with torch.no_grad():
                a = policy(torch.from_numpy(obs).unsqueeze(0))
            state["action"] = a.detach().numpy().squeeze()
            for k, n in enumerate(leg_names):
                state["leg_tgt"][n] = float(state["action"][k] * cfg["action_scale"] + da12[k])

    return {"stable": stable_all, "min_h": round(min_h, 4), "max_tilt_rad": round(max_tilt, 4)}


def main():
    os.makedirs(VERIFY_OUT, exist_ok=True)
    torch.set_num_threads(4)

    m, meta, leg_names, t1 = test_layout_and_groups()
    cfg = load_policy_cfg()
    m.opt.timestep = float(cfg["simulation_dt"])
    d = mujoco.MjData(m)
    policy = torch.jit.load(POLICY_PT)
    policy.eval()

    leg_aid, jadr = _setup_controller(m, leg_names, cfg)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    state = {
        "base_ctrl": d.ctrl.copy(),
        "action": np.zeros(12, dtype=np.float32),
        "leg_tgt": {n: float(cfg["default_angles"][k]) for k, n in enumerate(leg_names)},
        "step_idx": 0,
    }

    # 记录物体初始位姿
    obj_init = {}
    for oname, oinfo in meta["objects"].items():
        qa = int(m.joint(oinfo["joint"]).qposadr[0])
        obj_init[oname] = d.qpos[qa:qa + 3].copy()

    # T2: 3.0s 闭门物理沉降 + G1 站立
    t2_g1 = _step_sim(m, d, policy, cfg, leg_names, leg_aid, jadr, state, 3.0)
    assert t2_g1["stable"], f"T2 G1 站立失稳: {t2_g1}"

    t2_objs = {}
    for oname, oinfo in meta["objects"].items():
        j = m.joint(oinfo["joint"])
        qa, va = int(j.qposadr[0]), int(j.dofadr[0])
        pos = d.qpos[qa:qa + 3].copy()
        vel = float(np.linalg.norm(d.qvel[va:va + 3]))
        assert not np.isnan(pos).any(), f"{oname} pos NaN"
        dxy = float(np.linalg.norm(pos[:2] - obj_init[oname][:2]))
        dz = float(abs(pos[2] - obj_init[oname][2]))
        t2_objs[oname] = {"dxy": round(dxy, 5), "dz": round(dz, 5), "vel": round(vel, 5)}
        assert dz < 0.03 and dxy < 0.05 and vel < 0.2, f"T2 物体未停稳 {oname}: {t2_objs[oname]}"

    p_ov_closed = save_png(
        render_offscreen(
            m, d,
            cam={"lookat": [-0.10, -1.15, 0.65], "distance": 11.4, "azimuth": 90, "elevation": -42},
            height=720, width=960,
        ),
        os.path.join(VERIFY_OUT, "v4_overview_full.png"),
    )
    p_cnt_closed = save_png(
        render_offscreen(
            m, d,
            cam={"lookat": [-0.65, 2.25, 0.96], "distance": 5.3, "azimuth": 90, "elevation": -20},
            height=720, width=960,
        ),
        os.path.join(VERIFY_OUT, "v4_kitchen_closeup.png"),
    )
    p_liv_closed = save_png(
        render_offscreen(
            m, d,
            cam={"lookat": [-4.85, -1.55, 0.75], "distance": 6.4, "azimuth": 118, "elevation": -36},
            height=720, width=960,
        ),
        os.path.join(VERIFY_OUT, "v4_living_study.png"),
    )
    p_bed_closed = save_png(
        render_offscreen(
            m, d,
            cam={"lookat": [4.90, 0.65, 0.80], "distance": 4.8, "azimuth": 108, "elevation": -38},
            height=720, width=960,
        ),
        os.path.join(VERIFY_OUT, "v4_bedroom.png"),
    )
    p_ent_closed = save_png(
        render_offscreen(
            m, d,
            cam={"lookat": [2.20, -3.50, 0.75], "distance": 6.6, "azimuth": 92, "elevation": -38},
            height=720, width=960,
        ),
        os.path.join(VERIFY_OUT, "v4_entryway_dining.png"),
    )
    p_head = save_png(
        render_offscreen(m, d, cam="head_cam", height=720, width=960),
        os.path.join(VERIFY_OUT, "v4_head_cam.png"),
    )
    print(f"[T2] 3.0s closed settle OK ({len(t2_objs)} objects): G1={t2_g1}, objs={t2_objs}")

    # T3: 验证 7 个纯被动容器/房门/衣柜关节与电器关节在无马达静置下自然保持闭合/初始状态
    passive_rest = {}
    for rec_name, rec in meta["receptacles"].items():
        if rec.get("openable"):
            jn = rec["container_joint"]
            qv = float(d.qpos[int(m.joint(jn).qposadr[0])])
            assert abs(qv) < 0.05, f"被动 {rec_name} 关节 {jn} 无外力应保持闭合: {qv:.4f}"
            passive_rest[jn] = round(qv, 4)

    app_rest = {}
    for app_name, app in meta.get("appliances", {}).items():
        if app.get("joint"):
            qa = float(d.qpos[int(m.joint(app["joint"]).qposadr[0])])
            assert abs(qa) < 0.05, f"电器 {app_name} 关节 {app['joint']} 应静止于 0: {qa:.4f}"
            app_rest[app["joint"]] = round(qa, 4)

    # T4: 多房间 & 穿门检测规划器校验
    planner = GridPlanner(meta)
    spawn_xy = (0.0, 0.35)
    assert get_room_name(meta, 0.0, 2.0) == "Kitchen"
    assert get_room_name(meta, -5.0, -0.5) == "LivingRoom"
    assert get_room_name(meta, 5.0, 0.5) == "Bedroom"
    assert get_room_name(meta, -4.5, -4.0) == "Study"
    assert get_room_name(meta, 2.0, -4.0) == "Entryway"

    open_routes = {}
    for tgt in ("CoffeeTable", "StudyDesk", "EntryConsole", "SinkCounter", "Oven", "BedroomDoor"):
        gx, gy, _ = compute_dock_pose(meta, tgt, robot_xy=spawn_xy)
        p_found, blockers = planner.plan_with_door_check(spawn_xy, (gx, gy))
        assert p_found is not None and not blockers, f"预期可达目标 {tgt} 被阻断: path={p_found}, blockers={blockers}"
        open_routes[tgt] = len(p_found)

    ns_x, ns_y, _ = compute_dock_pose(meta, "Nightstand")
    p_closed, blockers_closed = planner.plan_with_door_check(spawn_xy, (ns_x, ns_y), open_states={"BedroomDoor": False})
    assert p_closed is None and blockers_closed == ["BedroomDoor"], (
        f"BedroomDoor 关闭时赴 Nightstand 应返回 ['BedroomDoor'], 实得 path={p_closed}, blockers={blockers_closed}"
    )
    p_opened, blockers_opened = planner.plan_with_door_check(spawn_xy, (ns_x, ns_y), open_states={"BedroomDoor": True})
    assert p_opened is not None and not blockers_opened, (
        f"BedroomDoor 打开后应成功穿过门洞赴 Nightstand: path={p_opened}, blockers={blockers_opened}"
    )
    print(f"[T4] multi-room & door-aware planner OK: routes={open_routes}, door_closed_blockers={blockers_closed}, door_open_wps={len(p_opened)}")

    results = {
        "test1_layout": t1,
        "test2_closed_settle": {"g1": t2_g1, "objects": t2_objs},
        "test3_passive_joints_at_rest": {**passive_rest, **app_rest},
        "test4_multi_room_planner": {
            "open_routes_wps": open_routes,
            "bedroom_closed_blockers": blockers_closed,
            "bedroom_open_wps": len(p_opened),
        },
        "renders": [p_ov_closed, p_cnt_closed, p_liv_closed, p_bed_closed, p_ent_closed, p_head],
    }
    res_path = os.path.join(VERIFY_OUT, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[T3] passive joints at rest OK: {results['test3_passive_joints_at_rest']}")
    print(f"ALL V4 SCENE VERIFICATION PASSED -> {res_path}")


if __name__ == "__main__":
    main()
