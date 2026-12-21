#!/usr/bin/env python
"""vision/detector_client.py — 主进程 (.venv-g1) 对独立 CUDA 视觉子进程的客户端封装与离线 Mock 后端。"""
from __future__ import annotations

import atexit
import base64
import io
import json
import math
import os
import subprocess
import threading
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from vision.lexicon import (
    OBJECT_RADIUS_HINT,
    PER_CLASS_MIN_SCORE,
    PROMPT_BATCHES,
    YOLOE_CLASSES,
    YOLOE_PER_CLASS_MIN_SCORE,
    build_gdino_prompt,
    map_label_to_canon,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_VENV_PY = os.path.join(_REPO_ROOT, ".venv-vision", "bin", "python")
_GDINO_WORKER_SCRIPT = os.path.join(_REPO_ROOT, "vision", "detector_worker.py")
_YOLOE_WORKER_SCRIPT = os.path.join(_REPO_ROOT, "vision", "yoloe_worker.py")


def _decode_mask_crop(b64: str, shape: List[int]) -> Optional[np.ndarray]:
    try:
        mh, mw = int(shape[0]), int(shape[1])
        if mh <= 0 or mw <= 0:
            return None
        raw = zlib.decompress(base64.b64decode(b64))
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: mh * mw]
        if bits.size != mh * mw:
            return None
        return bits.reshape(mh, mw).astype(bool)
    except Exception:
        return None


def _iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-6)


def class_wise_nms(dets: List[Dict[str, Any]], iou_thr: float = 0.45) -> List[Dict[str, Any]]:
    """先执行类内 NMS，再做高重叠跨类别抑制（保留最高置信度标签，避免同一物体挂两个标签）。"""
    ranked = sorted(dets, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for d in ranked:
        cname = d.get("canon_name")
        box = d.get("box_xyxy") or [0, 0, 0, 0]
        if any(k.get("canon_name") == cname and _iou(k["box_xyxy"], box) > iou_thr for k in kept):
            continue
        if any(_iou(k["box_xyxy"], box) > 0.72 for k in kept):
            continue
        kept.append(d)
    return kept


class OpenVocabDetectorClient:
    """开放词汇目标检测/分割客户端 (backend='yoloe_seg' | 'grounding_dino' | 'mock')。"""

    def __init__(
        self,
        backend: str = "grounding_dino",
        venv_python: Optional[str] = None,
        box_threshold: Optional[float] = None,
        text_threshold: float = 0.20,
        prompt: Optional[str] = None,
        classes: Optional[List[str]] = None,
        local_only: bool = True,
        mock_noise_px: float = 2.0,
    ):
        self.backend = str(backend or "grounding_dino")
        self.venv_python = venv_python or _DEFAULT_VENV_PY
        if box_threshold is None:
            self.box_threshold = 0.14 if self.backend == "yoloe_seg" else 0.22
        else:
            self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.prompt = prompt or build_gdino_prompt()
        self.classes = list(classes) if classes else list(YOLOE_CLASSES)
        self.local_only = bool(local_only)
        self.mock_noise_px = float(mock_noise_px)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._worker_info: Dict[str, Any] = {}
        self._rng = np.random.default_rng(2026)
        if self.backend in ("grounding_dino", "yoloe_seg"):
            atexit.register(self.close)

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not os.path.exists(self.venv_python):
            raise FileNotFoundError(f"未找到独立视觉 Python 环境: {self.venv_python}")
        env = os.environ.copy()
        if self.backend == "yoloe_seg":
            script = _YOLOE_WORKER_SCRIPT
            env["YOLOE_INIT_CLASSES_JSON"] = json.dumps(self.classes, ensure_ascii=False)
        else:
            script = _GDINO_WORKER_SCRIPT
            env["GDINO_LOCAL_ONLY"] = "1" if self.local_only else "0"
        self._proc = subprocess.Popen(
            [self.venv_python, script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            raise RuntimeError(f"{self.backend} 子进程启动无输出")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"{self.backend} 子进程加载失败: {info.get('error')}")
        self._worker_info = info

    @property
    def worker_info(self) -> Dict[str, Any]:
        return dict(self._worker_info)

    def detect_rgb(
        self,
        rgb: np.ndarray,
        prompt: Optional[str] = None,
        sim_for_mock: Optional[Any] = None,
        frame_for_mock: Optional[Dict[str, Any]] = None,
        nms_iou: float = 0.50,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """对单帧 RGB 图像执行开放词汇检测，返回 (映射并 NMS 后的检测列表, 耗时 ms)。"""
        if self.backend == "mock":
            return self._detect_mock(sim_for_mock, frame_for_mock)

        with self._lock:
            self._ensure_worker()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            raw_dets: List[Dict[str, Any]] = []
            latency_ms = 0.0
            if self.backend == "yoloe_seg":
                req = {
                    "image_b64": b64,
                    "classes": self.classes,
                    "box_threshold": self.box_threshold,
                }
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()
                resp_line = self._proc.stdout.readline().strip()
                if not resp_line:
                    raise RuntimeError("YOLOE 子进程意外退出")
                resp = json.loads(resp_line)
                if not resp.get("ok"):
                    raise RuntimeError(f"YOLOE 推理失败: {resp.get('error')}")
                raw_dets.extend(resp.get("detections") or [])
                latency_ms = float(resp.get("latency_ms", 0.0))
            else:
                prompts = [prompt] if prompt else [self.prompt]
                for pr in prompts:
                    req = {
                        "image_b64": b64,
                        "prompt": pr,
                        "box_threshold": self.box_threshold,
                        "text_threshold": self.text_threshold,
                    }
                    self._proc.stdin.write(json.dumps(req) + "\n")
                    self._proc.stdin.flush()
                    resp_line = self._proc.stdout.readline().strip()
                    if not resp_line:
                        raise RuntimeError("GroundingDINO 子进程意外退出")
                    resp = json.loads(resp_line)
                    if not resp.get("ok"):
                        raise RuntimeError(f"GroundingDINO 推理失败: {resp.get('error')}")
                    raw_dets.extend(resp.get("detections") or [])
                    latency_ms += float(resp.get("latency_ms", 0.0))

        h, w = rgb.shape[:2]
        score_table = YOLOE_PER_CLASS_MIN_SCORE if self.backend == "yoloe_seg" else PER_CLASS_MIN_SCORE
        mapped: List[Dict[str, Any]] = []
        for d in raw_dets:
            canon = map_label_to_canon(d.get("label", ""))
            if canon is None:
                continue
            sc = float(d.get("score", 0.0))
            min_sc = max(self.box_threshold, float(score_table.get(canon, self.box_threshold)))
            if sc < min_sc:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in d["box_xyxy"]]
            bx1 = max(0.0, min(float(w - 1), bx1))
            by1 = max(0.0, min(float(h - 1), by1))
            bx2 = max(0.0, min(float(w - 1), bx2))
            by2 = max(0.0, min(float(h - 1), by2))
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 10.0 or bh < 10.0:
                continue
            # 过滤几乎覆盖大半帧的背景误检大框
            if (bw * bh) > 0.38 * float(w * h):
                continue
            item: Dict[str, Any] = {
                "canon_name": canon,
                "label": d.get("label", canon),
                "score": round(sc, 4),
                "box_xyxy": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
            }
            if d.get("mask_crop_b64") and d.get("mask_crop_shape"):
                mc = _decode_mask_crop(d["mask_crop_b64"], d["mask_crop_shape"])
                if mc is not None:
                    item["mask_crop"] = mc
                    item["mask_crop_origin"] = list(d.get("mask_crop_origin") or [int(bx1), int(by1)])
            mapped.append(item)
        return class_wise_nms(mapped, iou_thr=nms_iou), round(latency_ms, 1)

    def _detect_mock(
        self,
        sim: Optional[Any],
        frame: Optional[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], float]:
        """离线确定性 Mock 检测器：仅用于无网/无 GPU 单测验证管线数据流。"""
        if sim is None or frame is None:
            return [], 1.0
        w = int(frame["width"])
        h = int(frame["height"])
        fx = float(frame["fx"])
        fy = float(frame["fy"])
        cx = float(frame["cx"])
        cy = float(frame["cy"])
        cam_pos = np.asarray(frame["cam_pos"], dtype=float)
        R_cam = np.asarray(frame["R_cam"], dtype=float)
        depth = np.asarray(frame["depth"], dtype=np.float32)

        cur_room = sim.current_room()
        bd_open = bool(sim.is_container_open("BedroomDoor"))
        occluded = (
            (["Bedroom"] if cur_room != "Bedroom" else [r for r in sim.meta.get("rooms", {}) if r != "Bedroom"])
            if not bd_open
            else []
        )
        from sim.nav_planner import get_room_name
        from vision.lexicon import OBJECT_RADIUS_HINT

        dets: List[Dict[str, Any]] = []
        for oname in sim.meta["objects"]:
            if sim.is_holding(oname):
                continue
            rec = sim.infer_object_receptacle(oname)
            if rec in sim.meta["receptacles"] and sim.meta["receptacles"][rec].get("openable"):
                if not sim.is_container_open(rec):
                    continue
            pos = sim.object_pos(oname)
            rm = get_room_name(sim.meta, float(pos[0]), float(pos[1]))
            if rm in occluded:
                continue
            rel = pos - cam_pos
            xc = float(np.dot(rel, R_cam[:, 0]))
            yc = float(np.dot(rel, R_cam[:, 1]))
            zc = float(-np.dot(rel, R_cam[:, 2]))
            if zc <= 0.22 or zc > 4.2:
                continue
            u = cx + fx * (xc / zc)
            v = cy - fy * (yc / zc)
            if u < 18 or u > w - 18 or v < 18 or v > h - 18:
                continue
            # 简单深度遮挡判定：若中心点被前景大幅遮挡则跳过
            ui, vi = int(round(u)), int(round(v))
            d_pix = float(depth[vi, ui])
            if d_pix + 0.18 < zc:
                continue
            rad = float(OBJECT_RADIUS_HINT.get(oname, 0.06))
            half_px = max(12.0, fx * rad / zc)
            nx, ny = float(self._rng.normal(0.0, self.mock_noise_px)), float(self._rng.normal(0.0, self.mock_noise_px))
            bx1 = max(0.0, u + nx - half_px)
            by1 = max(0.0, v + ny - half_px * 1.1)
            bx2 = min(float(w - 1), u + nx + half_px)
            by2 = min(float(h - 1), v + ny + half_px * 1.1)
            dets.append({
                "canon_name": oname,
                "label": oname.lower(),
                "score": round(float(max(0.55, min(0.95, 0.90 - 0.08 * zc))), 4),
                "box_xyxy": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
            })
        return dets, 2.0

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
