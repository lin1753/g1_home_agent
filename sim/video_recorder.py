#!/usr/bin/env python
"""sim/video_recorder.py — 持久化离屏渲染器，支持总览/平滑跟随/头部相机/画中画 PiP 与 HUD 叠加。"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class VideoRecorder:
    """按固定帧率抓取仿真画面并导出 MP4（支持 overview / follow / head / pip 四种视角）。"""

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
        self._head_renderer: Optional[mujoco.Renderer] = None
        self._cam = mujoco.MjvCamera()
        self._smooth_lookat: Optional[np.ndarray] = None
        self._smooth_az: Optional[float] = None
        self._hud: Dict[str, str] = {
            "step": "",
            "tool": "",
            "status": "",
            "held_r": "-",
            "held_l": "-",
            "bimanual": "",
        }

    def set_hud(
        self,
        step: str = "",
        tool: str = "",
        status: str = "",
        held_r: Optional[str] = None,
        held_l: Optional[str] = None,
        bimanual: Optional[str] = None,
    ):
        """设置画中画 HUD 叠加状态信息。"""
        self._hud["step"] = str(step or "")
        self._hud["tool"] = str(tool or "")
        self._hud["status"] = str(status or "")
        self._hud["held_r"] = str(held_r or "-")
        self._hud["held_l"] = str(held_l or "-")
        self._hud["bimanual"] = str(bimanual or "")

    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.height, width=self.width)
        if self.cam_mode == "pip" and self._head_renderer is None:
            hw = max(160, int(round(self.width * 0.28)))
            hh = max(120, int(round(self.height * 0.28)))
            self._head_renderer = mujoco.Renderer(self.m, height=hh, width=hw)

    def _update_camera(self, d: mujoco.MjData):
        mujoco.mjv_defaultFreeCamera(self.m, self._cam)
        if self.cam_mode in ("follow", "pip"):
            px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
            w, x, y, z = d.qpos[3:7]
            yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            target_lookat = np.array([px, py, max(0.78, pz + 0.05)], dtype=float)
            target_az = float(np.degrees(yaw)) - 26.0
            alpha = 0.14
            if self._smooth_lookat is None:
                self._smooth_lookat = target_lookat
                self._smooth_az = target_az
            else:
                self._smooth_lookat = (1.0 - alpha) * self._smooth_lookat + alpha * target_lookat
                diff = ((target_az - self._smooth_az + 180.0) % 360.0) - 180.0
                self._smooth_az += alpha * diff
            self._cam.lookat[:] = self._smooth_lookat
            self._cam.distance = 2.15
            self._cam.azimuth = float(self._smooth_az)
            self._cam.elevation = -18.0
        else:
            self._cam.lookat[:] = [-0.55, 0.10, 0.75]
            self._cam.distance = 7.0
            self._cam.azimuth = 78.0
            self._cam.elevation = -30.0

    def _compose_pip(self, main_rgb: np.ndarray, head_rgb: np.ndarray, sim_t: float) -> np.ndarray:
        img = Image.fromarray(main_rgb).convert("RGBA")
        hh, hw = head_rgb.shape[:2]
        inset = Image.fromarray(head_rgb).convert("RGBA")
        margin = 10
        x0 = self.width - hw - margin
        y0 = margin

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = ImageFont.load_default()

        # 右上角头部第一视角小窗 + 标签
        draw.rectangle([x0 - 2, y0 - 2, x0 + hw + 2, y0 + hh + 2], fill=(18, 22, 28, 220), outline=(235, 240, 248, 230), width=2)
        overlay.paste(inset, (x0, y0))
        draw.rectangle([x0, y0, x0 + 92, y0 + 16], fill=(18, 22, 28, 190))
        draw.text((x0 + 5, y0 + 3), "G1 HEAD CAM", fill=(245, 248, 255, 255), font=font)

        # 底部半透明状态栏
        bar_h = 34
        draw.rectangle([0, self.height - bar_h, self.width, self.height], fill=(15, 20, 26, 195))
        hands_txt = (
            f"BIMANUAL: {self._hud['bimanual']}"
            if self._hud["bimanual"]
            else f"R:{self._hud['held_r']}  L:{self._hud['held_l']}"
        )
        parts = [f"t={sim_t:5.1f}s"]
        if self._hud["step"]:
            parts.append(self._hud["step"])
        if self._hud["tool"]:
            parts.append(self._hud["tool"])
        parts.append(hands_txt)
        if self._hud["status"]:
            parts.append(self._hud["status"])
        line = " | ".join(parts)
        draw.text((10, self.height - bar_h + 10), line, fill=(240, 245, 250, 255), font=font)

        comp = Image.alpha_composite(img, overlay).convert("RGB")
        return np.asarray(comp)

    def maybe_capture(self, d: mujoco.MjData, sim_t: float, force: bool = False):
        if not force and self._last_t is not None and (sim_t - self._last_t) < self._dt_frame - 1e-6:
            return
        self._ensure_renderer()
        if self.cam_mode == "head":
            self._renderer.update_scene(d, camera="head_cam")
            self._frames.append(self._renderer.render().copy())
        elif self.cam_mode == "pip":
            self._update_camera(d)
            self._renderer.update_scene(d, camera=self._cam)
            main_rgb = self._renderer.render().copy()
            self._head_renderer.update_scene(d, camera="head_cam")
            head_rgb = self._head_renderer.render().copy()
            self._frames.append(self._compose_pip(main_rgb, head_rgb, float(sim_t)))
        else:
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
        if self._head_renderer is not None:
            self._head_renderer.close()
            self._head_renderer = None
