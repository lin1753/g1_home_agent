#!/usr/bin/env python
"""sim/video_recorder.py — 持久化离屏渲染器与 MP4 视频导出工具。"""
from __future__ import annotations

import os
from typing import List, Optional

import imageio.v2 as imageio
import mujoco
import numpy as np


class VideoRecorder:
    """按固定帧率抓取仿真画面并导出 MP4。"""

    def __init__(
        self,
        m: mujoco.MjModel,
        fps: int = 20,
        width: int = 640,
        height: int = 480,
        cam_mode: str = "overview",
    ):
        self.m = m
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.cam_mode = cam_mode
        self._dt_frame = 1.0 / float(self.fps)
        self._last_t: Optional[float] = None
        self._frames: List[np.ndarray] = []
        self._renderer: Optional[mujoco.Renderer] = None
        self._cam = mujoco.MjvCamera()

    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.height, width=self.width)

    def _update_camera(self, d: mujoco.MjData):
        mujoco.mjv_defaultFreeCamera(self.m, self._cam)
        if self.cam_mode == "follow":
            px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
            w, x, y, z = d.qpos[3:7]
            yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            # 在机器人右后上方跟踪 (MuJoCo azimuth=0 在 -x 方向, +90 在 -y 方向)
            az_deg = float(np.degrees(yaw)) - 25.0
            self._cam.lookat[:] = [px, py, max(0.75, pz)]
            self._cam.distance = 2.3
            self._cam.azimuth = az_deg
            self._cam.elevation = -22.0
        else:
            self._cam.lookat[:] = [0.25, 0.35, 0.80]
            self._cam.distance = 4.1
            self._cam.azimuth = 65.0
            self._cam.elevation = -25.0

    def maybe_capture(self, d: mujoco.MjData, sim_t: float, force: bool = False):
        if not force and self._last_t is not None and (sim_t - self._last_t) < self._dt_frame - 1e-6:
            return
        self._ensure_renderer()
        self._update_camera(d)
        self._renderer.update_scene(d, camera=self._cam)
        self._frames.append(self._renderer.render().copy())
        self._last_t = float(sim_t)

    def save(self, mp4_path: str) -> str:
        os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
        try:
            writer = imageio.get_writer(
                mp4_path,
                fps=self.fps,
                codec="libx264",
                quality=7,
                macro_block_size=1,
            )
        except Exception:
            writer = imageio.get_writer(mp4_path, fps=self.fps)
        try:
            for fr in self._frames:
                writer.append_data(fr)
        finally:
            writer.close()
            self.close()
        return mp4_path

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
