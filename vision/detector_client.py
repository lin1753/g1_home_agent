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
import sys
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
    """开放词汇目标检测/分割客户端 (backend='yoloe_seg' | 'grounding_dino' | 'hybrid' | 'mock')。"""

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
            self.box_threshold = 0.14 if self.backend in ("yoloe_seg", "hybrid") else 0.22
        else:
            self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.prompt = prompt or build_gdino_prompt()
        self.classes = list(classes) if classes else list(YOLOE_CLASSES)
        self.local_only = bool(local_only)
        self.mock_noise_px = float(mock_noise_px)
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_tail: List[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._fast_client: Optional["OpenVocabDetectorClient"] = None
        self._recall_client: Optional["OpenVocabDetectorClient"] = None
        self._lock = threading.Lock()
        self._worker_info: Dict[str, Any] = {}
        self._rng = np.random.default_rng(2026)
        self._atexit_registered = False
        if self.backend in ("grounding_dino", "yoloe_seg", "hybrid"):
            atexit.register(self.close)
            self._atexit_registered = True

    def _drain_stderr(self, pipe) -> None:
        try:
            for line in pipe:
                s = line.strip()
                if s:
                    self._stderr_tail.append(s)
                    if len(self._stderr_tail) > 20:
                        self._stderr_tail = self._stderr_tail[-20:]
        except Exception:
            pass

    def _stderr_snippet(self) -> str:
        if not self._stderr_tail:
            return ""
        return " | stderr=" + " ;; ".join(self._stderr_tail[-4:])

    def _ensure_hybrid_clients(self) -> Tuple["OpenVocabDetectorClient", "OpenVocabDetectorClient"]:
        with self._lock:
            if self._fast_client is None:
                self._fast_client = OpenVocabDetectorClient(
                    backend="yoloe_seg",
                    venv_python=self.venv_python,
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    classes=self.classes,
                    local_only=self.local_only,
                )
            if self._recall_client is None:
                self._recall_client = OpenVocabDetectorClient(
                    backend="grounding_dino",
                    venv_python=self.venv_python,
                    box_threshold=0.25,
                    text_threshold=self.text_threshold,
                    prompt=self.prompt,
                    local_only=self.local_only,
                )
            return self._fast_client, self._recall_client

    @staticmethod
    def fuse_hybrid_detections(
        fast_dets: List[Dict[str, Any]],
        recall_dets: List[Dict[str, Any]],
        iou_thr: float = 0.50,
    ) -> List[Dict[str, Any]]:
        """方案四混合路由融合：保留 YOLOE 掩码优势，叠加 GroundingDINO 高召回候选与强置信度纠偏。"""
        fused: List[Dict[str, Any]] = [dict(d) for d in fast_dets]
        for gd in recall_dets:
            gbox = gd.get("box_xyxy") or [0, 0, 0, 0]
            best_i = -1
            best_iou = 0.0
            for idx, ye in enumerate(fused):
                ov = _iou(ye.get("box_xyxy") or [0, 0, 0, 0], gbox)
                if ov > best_iou:
                    best_iou = ov
                    best_i = idx
            if best_i >= 0 and best_iou > iou_thr:
                ye = fused[best_i]
                if ye.get("canon_name") == gd.get("canon_name"):
                    ye["score"] = round(max(float(ye.get("score", 0.0)), float(gd.get("score", 0.0))), 4)
                    ye["detector_src"] = "hybrid_agree"
                elif float(gd.get("score", 0.0)) > float(ye.get("score", 0.0)) + 0.08:
                    # 采纳更高置信度的 GroundingDINO 类别，同时迁移 YOLOE 像素级实例掩码！
                    merged = dict(gd)
                    if "mask_crop" in ye:
                        merged["mask_crop"] = ye["mask_crop"]
                        merged["mask_crop_origin"] = ye.get("mask_crop_origin")
                    merged["detector_src"] = "gdino_override_with_mask"
                    fused[best_i] = merged
            else:
                add_d = dict(gd)
                add_d["detector_src"] = "gdino_recall"
                fused.append(add_d)
        return class_wise_nms(fused, iou_thr=iou_thr)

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
        self._stderr_tail = []
        self._proc = subprocess.Popen(
            [self.venv_python, script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(self._proc.stderr,), daemon=True)
            self._stderr_thread.start()
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            snip = self._stderr_snippet()
            self.close()
            raise RuntimeError(f"{self.backend} 子进程启动无输出{snip}")
        info = json.loads(ready_line)
        if not info.get("ready"):
            snip = self._stderr_snippet()
            self.close()
            raise RuntimeError(f"{self.backend} 子进程加载失败: {info.get('error')}{snip}")
        self._worker_info = info

    @property
    def worker_info(self) -> Dict[str, Any]:
        if self.backend == "hybrid":
            return {
                "mode": "hybrid",
                "fast": (self._fast_client.worker_info if self._fast_client is not None else None),
                "recall": (self._recall_client.worker_info if self._recall_client is not None else None),
            }
        return dict(self._worker_info)

    def detect_rgb(
        self,
        rgb: np.ndarray,
        prompt: Optional[str] = None,
        sim_for_mock: Optional[Any] = None,
        frame_for_mock: Optional[Dict[str, Any]] = None,
        nms_iou: float = 0.50,
        high_recall: bool = False,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """对单帧 RGB 图像执行开放词汇检测，返回 (映射并 NMS 后的检测列表, 耗时 ms)。"""
        if self.backend == "mock":
            return self._detect_mock(sim_for_mock, frame_for_mock)
        if self.backend == "hybrid":
            fast_c, recall_c = self._ensure_hybrid_clients()
            fast_dets, lat_f = fast_c.detect_rgb(rgb, nms_iou=nms_iou)
            if not high_recall:
                return fast_dets, lat_f
            try:
                rec_dets, lat_r = recall_c.detect_rgb(rgb, prompt=prompt, nms_iou=nms_iou)
            except Exception as e:
                print(
                    f"[WARN][OpenVocabDetectorClient] hybrid recall worker failed, falling back to fast_dets: {type(e).__name__}: {e}",
                    file=sys.stderr,
                    flush=True,
                )
                return fast_dets, lat_f
            fused = self.fuse_hybrid_detections(fast_dets, rec_dets, iou_thr=nms_iou)
            return fused, round(float(lat_f + lat_r), 1)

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
                    snip = self._stderr_snippet()
                    self._close_locked()
                    raise RuntimeError(f"YOLOE 子进程意外退出{snip}")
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
                        snip = self._stderr_snippet()
                        self._close_locked()
                        raise RuntimeError(f"GroundingDINO 子进程意外退出{snip}")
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
            rad = float(OBJECT_RADIUS_HINT.get(oname, 0.06))
            half_px = max(12.0, fx * rad / zc)
            # 5 点采样深度遮挡判定：避免宽物体（如托盘）仅正中心被手持杯/手腕局部遮挡时整体漏检，同时仍能挡住门/墙后物体
            sample_pts = [
                (u, v),
                (u - 0.45 * half_px, v),
                (u + 0.45 * half_px, v),
                (u, v - 0.35 * half_px),
                (u, v + 0.35 * half_px),
            ]
            visible_any = False
            for su, sv in sample_pts:
                sui = int(np.clip(round(su), 0, w - 1))
                svi = int(np.clip(round(sv), 0, h - 1))
                if float(depth[svi, sui]) + 0.18 >= zc:
                    visible_any = True
                    break
            if not visible_any:
                continue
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

    def _close_locked(self) -> None:
        if self._proc is not None:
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
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()
            fc, rc = self._fast_client, self._recall_client
            self._fast_client = None
            self._recall_client = None
        if fc is not None:
            fc.close()
        if rc is not None:
            rc.close()
        if self._atexit_registered:
            try:
                atexit.unregister(self.close)
            except Exception:
                pass
            self._atexit_registered = False
