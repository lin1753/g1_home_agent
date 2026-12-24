#!/usr/bin/env python
"""sim/video_recorder.py — V4 持久化离屏渲染器，支持总览/平滑跟随/头部相机/画中画 PiP 与推理字幕 HUD 叠加。"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_DEJAVU_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_UNSET = object()


def _load_font(size: int):
    if os.path.exists(_DEJAVU_MONO):
        try:
            return ImageFont.truetype(_DEJAVU_MONO, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _ascii_safe(text: str, max_len: int = 88) -> str:
    """将 HUD 文本清洗为安全 ASCII（Linux 沙盒无 CJK 字体，避免 PIL 渲染豆腐块 □）。"""
    if not text:
        return ""
    s = " ".join(str(text).strip().split())
    cleaned = []
    for ch in s:
        if 32 <= ord(ch) <= 126:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    out = " ".join("".join(cleaned).split())
    if len(out) > max_len:
        out = out[: max_len - 3].rstrip() + "..."
    return out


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
        self._font_md = _load_font(12)
        self._font_sm = _load_font(11)
        self._hud: Dict[str, str] = {
            "step": "",
            "tool": "",
            "status": "",
            "held_r": "-",
            "held_l": "-",
            "bimanual": "",
            "room": "",
            "hand_note": "",
            "plan": "",
            "thought": "",
        }
        self._vision_detections: List[Dict[str, Any]] = []
        self._vision_src_size = (640, 480)
        self._vision_badge: str = ""
        self._vision_alert_banner: str = ""
        self._live_vision_cb: Optional[Any] = None
        self._live_render_size = (640, 480)

    def set_live_vision_callback(self, cb: Optional[Any], render_size=(640, 480)):
        """绑定/解绑 System 1 实时视觉回调；按实际 _head_renderer 尺寸与目标期望尺寸比对重建，避免低分辨率退化。"""
        self._live_vision_cb = cb
        new_size = (max(160, int(render_size[0])), max(120, int(render_size[1])))
        self._live_render_size = new_size
        if cb is not None:
            tw, th = new_size
        else:
            tw = max(160, int(round(self.width * 0.28)))
            th = max(120, int(round(self.height * 0.28)))
        if self._head_renderer is not None and (
            int(self._head_renderer.width) != tw or int(self._head_renderer.height) != th
        ):
            try:
                self._head_renderer.close()
            except Exception:
                pass
            self._head_renderer = None

    def set_vision_overlay(
        self,
        detections: List[Dict[str, Any]],
        src_size=(640, 480),
        vision_badge: str = "",
        alert_banner: str = "",
    ):
        """设置右上角 HEAD CAM PiP 实时视觉检测框叠画信息。"""
        self._vision_detections = list(detections or [])
        self._vision_src_size = (max(1, int(src_size[0])), max(1, int(src_size[1])))
        self._vision_badge = str(vision_badge or "")
        self._vision_alert_banner = str(alert_banner or "")

    def set_hud(
        self,
        step: Optional[str] = None,
        tool: Optional[str] = None,
        status: Optional[str] = None,
        held_r: Any = _UNSET,
        held_l: Any = _UNSET,
        bimanual: Any = _UNSET,
        room: Optional[str] = None,
        hand_note: Optional[str] = None,
        plan: Optional[str] = None,
        thought: Optional[str] = None,
    ):
        """设置画中画 HUD 叠加状态信息（未传入字段保持既有状态）。"""
        if step is not None:
            self._hud["step"] = str(step)
        if tool is not None:
            self._hud["tool"] = str(tool)
        if status is not None:
            self._hud["status"] = str(status)
        if held_r is not _UNSET:
            self._hud["held_r"] = str(held_r or "-")
        if held_l is not _UNSET:
            self._hud["held_l"] = str(held_l or "-")
        if bimanual is not _UNSET:
            self._hud["bimanual"] = str(bimanual or "")
        if room is not None:
            self._hud["room"] = str(room)
        if hand_note is not None:
            self._hud["hand_note"] = str(hand_note)
        if plan is not None:
            self._hud["plan"] = str(plan)
        if thought is not None:
            self._hud["thought"] = str(thought)

    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.height, width=self.width)
        if self.cam_mode == "pip" and self._head_renderer is None:
            if self._live_vision_cb is not None:
                rw, rh = self._live_render_size
                self._head_renderer = mujoco.Renderer(self.m, height=rh, width=rw)
            else:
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
            self._cam.lookat[:] = [-0.10, -1.15, 0.65]
            self._cam.distance = 11.4
            self._cam.azimuth = 90.0
            self._cam.elevation = -42.0

    def _compose_pip(self, main_rgb: np.ndarray, head_rgb: np.ndarray, sim_t: float) -> np.ndarray:
        img = Image.fromarray(main_rgb).convert("RGBA")
        hh, hw = head_rgb.shape[:2]
        inset = Image.fromarray(head_rgb).convert("RGBA")
        margin = 10
        x0 = self.width - hw - margin
        y0 = margin

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 左上角房间与选臂徽章
        room_txt = _ascii_safe(self._hud["room"], 24)
        hand_note_txt = _ascii_safe(self._hud["hand_note"], 40)
        badge_parts = []
        if room_txt:
            badge_parts.append(f"ROOM: {room_txt}")
        if hand_note_txt:
            badge_parts.append(f"HAND: {hand_note_txt}")
        if badge_parts:
            badge_str = " | ".join(badge_parts)
            bw = min(x0 - 20, 14 + len(badge_str) * 7)
            draw.rectangle([margin, margin, margin + bw, margin + 22], fill=(15, 20, 28, 205), outline=(90, 140, 210, 210), width=1)
            draw.text((margin + 6, margin + 4), _ascii_safe(badge_str, max(12, (bw - 12) // 7)), fill=(225, 240, 255, 255), font=self._font_sm)

        # 右上角头部第一视角小窗 + 实时视觉检测框 + 标签
        draw.rectangle([x0 - 2, y0 - 2, x0 + hw + 2, y0 + hh + 2], fill=(18, 22, 28, 220), outline=(235, 240, 248, 230), width=2)
        overlay.paste(inset, (x0, y0))
        if self._vision_badge and self._vision_detections:
            sw, sh = self._vision_src_size
            sx = float(hw) / float(sw)
            sy = float(hh) / float(sh)
            palette = [
                (0, 230, 140, 235),
                (255, 196, 46, 235),
                (82, 190, 255, 235),
                (255, 110, 150, 235),
                (175, 140, 255, 235),
            ]
            for idx, det in enumerate(self._vision_detections[:8]):
                box = det.get("box_xyxy")
                if not box or len(box) != 4:
                    continue
                bx1 = x0 + max(0, min(hw - 1, int(round(float(box[0]) * sx))))
                by1 = y0 + max(0, min(hh - 1, int(round(float(box[1]) * sy))))
                bx2 = x0 + max(0, min(hw - 1, int(round(float(box[2]) * sx))))
                by2 = y0 + max(0, min(hh - 1, int(round(float(box[3]) * sy))))
                if bx2 <= bx1 + 2 or by2 <= by1 + 2:
                    continue
                col = (255, 65, 54, 245) if det.get("is_anomaly") else palette[idx % len(palette)]
                box_w = 3 if det.get("is_anomaly") else 2
                draw.rectangle([bx1, by1, bx2, by2], outline=col, width=box_w)
                raw_name = str(det.get("canon_name") or det.get("label", "?"))
                if det.get("is_anomaly"):
                    raw_name = f"! {raw_name}"
                lbl = _ascii_safe(
                    f"{raw_name} {float(det.get('dist_m', 0.0)):.1f}m"
                    if det.get("dist_m") is not None
                    else raw_name,
                    20,
                )
                ty = max(y0 + 18, by1 - 12)
                lw = min(hw - (bx1 - x0), max(28, len(lbl) * 6 + 4))
                draw.rectangle([bx1, ty, bx1 + lw, ty + 12], fill=(12, 18, 24, 195))
                draw.text((bx1 + 2, ty + 1), lbl, fill=col, font=self._font_sm)
        cam_label = f"HEAD CAM [{_ascii_safe(self._vision_badge, 16)}]" if self._vision_badge else "G1 HEAD CAM"
        lbl_w = max(96, len(cam_label) * 7 + 10)
        draw.rectangle([x0, y0, min(x0 + hw, x0 + lbl_w), y0 + 18], fill=(18, 22, 28, 205))
        lbl_col = (120, 245, 190, 255) if self._vision_badge else (245, 248, 255, 255)
        draw.text((x0 + 5, y0 + 2), cam_label, fill=lbl_col, font=self._font_sm)
        if self._vision_alert_banner:
            ab_txt = _ascii_safe(self._vision_alert_banner, 18)
            ab_w = max(64, len(ab_txt) * 7 + 10)
            ax0 = max(x0, x0 + hw - ab_w - 2)
            ay0 = y0 + hh - 18
            draw.rectangle([ax0, ay0, ax0 + ab_w, ay0 + 16], fill=(210, 42, 36, 230))
            draw.text((ax0 + 5, ay0 + 2), ab_txt, fill=(255, 255, 255, 255), font=self._font_sm)

        # 底部半透明状态与推理字幕栏
        plan_txt = _ascii_safe(self._hud["plan"], 58)
        thought_txt = _ascii_safe(self._hud["thought"], 88)
        extra_rows = (1 if (plan_txt or hand_note_txt) else 0) + (1 if thought_txt else 0)
        bar_h = 34 if extra_rows == 0 else (50 if extra_rows == 1 else 66)
        y_bar = self.height - bar_h
        draw.rectangle([0, y_bar, self.width, self.height], fill=(15, 20, 26, 205))

        hands_txt = (
            f"BIMANUAL: {_ascii_safe(self._hud['bimanual'], 24)}"
            if self._hud["bimanual"]
            else f"R:{_ascii_safe(self._hud['held_r'], 16)} L:{_ascii_safe(self._hud['held_l'], 16)}"
        )
        parts = [f"t={sim_t:5.1f}s"]
        if self._hud["step"]:
            parts.append(_ascii_safe(self._hud["step"], 12))
        if self._hud["tool"]:
            parts.append(_ascii_safe(self._hud["tool"], 30))
        parts.append(hands_txt)
        if self._hud["status"]:
            parts.append(_ascii_safe(self._hud["status"], 18))
        max_chars = max(48, (self.width - 20) // 7)
        line1 = _ascii_safe(" | ".join(parts), max_chars)
        draw.text((10, y_bar + 7), line1, fill=(240, 245, 250, 255), font=self._font_md)

        cur_y = y_bar + 25
        if plan_txt or hand_note_txt:
            p_items = []
            if plan_txt:
                p_items.append(f"PLAN: {plan_txt}")
            if hand_note_txt:
                p_items.append(f"HAND: {hand_note_txt}")
            line2 = _ascii_safe("  |  ".join(p_items), max_chars + 10)
            draw.text((10, cur_y), line2, fill=(145, 225, 195, 255), font=self._font_sm)
            cur_y += 17
        if thought_txt:
            line3 = _ascii_safe(f"REASON: {thought_txt}", max_chars + 10)
            draw.text((10, cur_y), line3, fill=(255, 225, 145, 255), font=self._font_sm)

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
            head_rgb_raw = self._head_renderer.render().copy()
            if self._live_vision_cb is not None:
                try:
                    self._live_vision_cb(head_rgb_raw, float(sim_t))
                except Exception as e:
                    cb_self = getattr(self._live_vision_cb, "__self__", None)
                    vmap = getattr(cb_self, "vision_map", None)
                    if vmap is not None:
                        vmap._eval_sys1_errors = int(getattr(vmap, "_eval_sys1_errors", 0)) + 1
                    last_warn = float(getattr(self, "_last_sys1_warn_t", -1e9))
                    if (float(sim_t) - last_warn) >= 5.0:
                        self._last_sys1_warn_t = float(sim_t)
                        import sys as _sys
                        print(f"[WARN][VideoRecorder live_vision_cb @ t={sim_t:.1f}s] {type(e).__name__}: {e}", file=_sys.stderr, flush=True)
            hw = max(160, int(round(self.width * 0.28)))
            hh = max(120, int(round(self.height * 0.28)))
            if head_rgb_raw.shape[0] != hh or head_rgb_raw.shape[1] != hw:
                head_rgb = np.asarray(Image.fromarray(head_rgb_raw).resize((hw, hh), Image.BILINEAR))
            else:
                head_rgb = head_rgb_raw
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
