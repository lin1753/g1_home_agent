#!/usr/bin/env python
"""sim/common.py — 公共路径、版本断言、离屏渲染与布局守卫。"""
import os

# 必须在 import mujoco 之前设置离屏 EGL 后端
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

assert mujoco.__version__.startswith("3.15"), (
    f"需要 mujoco 3.15.x (constraints.txt 固定 3.15.0), 当前 {mujoco.__version__}"
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS = os.path.join(REPO, "assets")
MODELS = os.path.join(REPO, "models")
OUT = os.path.join(REPO, "outputs")


def render_offscreen(m, d, cam=None, height=480, width=640, scene_option=None):
    """离屏渲染一帧 → RGB array (h, w, 3)。"""
    from mujoco import Renderer

    r = Renderer(m, height=height, width=width)
    try:
        if isinstance(cam, dict):
            camobj = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(m, camobj)
            camobj.lookat[:] = cam.get("lookat", [0.0, 0.0, 0.6])
            camobj.distance = float(cam.get("distance", 3.0))
            camobj.azimuth = float(cam.get("azimuth", 90.0))
            camobj.elevation = float(cam.get("elevation", -15.0))
            r.update_scene(d, camera=camobj, scene_option=scene_option)
        else:
            r.update_scene(d, camera=cam, scene_option=scene_option)
        return r.render()
    finally:
        r.close()


def save_png(img, path):
    """保存 RGB 图像到 PNG。"""
    from PIL import Image

    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img).save(path)
    return path


def assert_layout(
    m,
    joint_names=(),
    body_names=(),
    actuator_names=(),
    site_names=(),
    weld_names=(),
    nq=None,
    nv=None,
    nu=None,
    label="model",
):
    """按名断言模型元素与维度，返回 {joint_name: qposadr}。"""
    qadr = {}
    missing_j = []
    for n in joint_names:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if i < 0:
            missing_j.append(n)
        else:
            qadr[n] = int(m.jnt_qposadr[i])
    assert not missing_j, f"[{label}] 缺关节: {missing_j}"

    for obj_type, names, tag in (
        (mujoco.mjtObj.mjOBJ_BODY, body_names, "body"),
        (mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_names, "actuator"),
        (mujoco.mjtObj.mjOBJ_SITE, site_names, "site"),
        (mujoco.mjtObj.mjOBJ_EQUALITY, weld_names, "equality"),
    ):
        missing = [n for n in names if mujoco.mj_name2id(m, obj_type, n) < 0]
        assert not missing, f"[{label}] 缺 {tag}: {missing}"

    if nq is not None:
        assert m.nq == nq, f"[{label}] nq={m.nq}, 预期 {nq}"
    if nv is not None:
        assert m.nv == nv, f"[{label}] nv={m.nv}, 预期 {nv}"
    if nu is not None:
        assert m.nu == nu, f"[{label}] nu={m.nu}, 预期 {nu}"
    return qadr
