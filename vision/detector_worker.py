#!/usr/bin/env python
"""vision/detector_worker.py — 运行在 .venv-vision (RTX 4060 CUDA) 中的 GroundingDINO-Tiny 常驻推理服务。

协议 (JSON-Lines over stdin/stdout):
  启动就绪后首先输出: {"ready": true, "device": "cuda", "dtype": "float16", "model_id": "...", "load_s": ...}
  请求: {"image_b64": "...", "prompt": "...", "box_threshold": 0.25, "text_threshold": 0.22}
  响应: {"ok": true, "detections": [{"label": "...", "score": 0.72, "box_xyxy": [x1,y1,x2,y2]}], "latency_ms": 42.1}
  退出: {"cmd": "quit"}
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

# 强制将 HF/Transformers 日志导向 stderr 并禁用进度条，确保 stdout 仅包含纯 JSON 行
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    model_id = os.environ.get("GDINO_MODEL_ID", "IDEA-Research/grounding-dino-tiny")
    local_only = os.environ.get("GDINO_LOCAL_ONLY", "0") == "1"
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)
        # 禁止默认上采样至 800x1333（2.78x 像素），保持原生 480x640 兼顾速度与显存
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
            processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 640}
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id,
            local_files_only=local_only,
        ).to(device=device, dtype=dtype)
        model.eval()
    except Exception as e:
        _emit({"ready": False, "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)

    # CUDA 预热一帧空图，消除首帧 Kernel 编译抖动
    if device == "cuda":
        try:
            dummy = Image.new("RGB", (640, 480), (128, 128, 128))
            inps = processor(images=dummy, text="cup.", return_tensors="pt")
            inps = {k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in inps.items()}
            with torch.inference_mode():
                _ = model(**inps)
            torch.cuda.synchronize()
        except Exception:
            pass

    vram_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if device == "cuda" else 0.0
    _emit({
        "ready": True,
        "device": device,
        "dtype": str(dtype),
        "model_id": model_id,
        "vram_mb": vram_mb,
        "load_s": round(time.time() - t0, 2),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            _emit({"ok": False, "error": f"BadJSON: {e}"})
            continue
        if req.get("cmd") == "quit":
            _emit({"ok": True, "bye": True})
            break
        if req.get("cmd") == "ping":
            _emit({"ok": True, "device": device, "vram_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if device == "cuda" else 0.0})
            continue

        t1 = time.time()
        try:
            img_bytes = base64.b64decode(req["image_b64"])
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            prompt = str(req.get("prompt") or "cup. bottle. bowl.")
            box_thr = float(req.get("box_threshold", 0.23))
            text_thr = float(req.get("text_threshold", 0.20))

            inputs = processor(images=image, text=prompt, return_tensors="pt")
            inputs = {
                k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                outputs = model(**inputs)

            # 兼容 transformers 4.x 与 5.x 参数命名
            target_sizes = torch.tensor([[image.height, image.width]], device=device)
            try:
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    threshold=box_thr,
                    text_threshold=text_thr,
                    target_sizes=target_sizes,
                )
            except TypeError:
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    box_threshold=box_thr,
                    text_threshold=text_thr,
                    target_sizes=target_sizes,
                )

            res = results[0]
            boxes = res["boxes"].detach().float().cpu().tolist()
            scores = res["scores"].detach().float().cpu().tolist()
            labels = res.get("text_labels") or res.get("labels") or []
            dets = []
            for box, sc, lb in zip(boxes, scores, labels):
                dets.append({
                    "label": str(lb),
                    "score": round(float(sc), 4),
                    "box_xyxy": [round(float(v), 1) for v in box],
                })
            if device == "cuda":
                torch.cuda.synchronize()
            _emit({
                "ok": True,
                "detections": dets,
                "latency_ms": round((time.time() - t1) * 1000.0, 1),
            })
        except Exception as e:
            _emit({
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "latency_ms": round((time.time() - t1) * 1000.0, 1),
            })


if __name__ == "__main__":
    main()
