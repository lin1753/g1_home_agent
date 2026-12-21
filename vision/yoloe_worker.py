#!/usr/bin/env python
"""vision/yoloe_worker.py — 运行在 .venv-vision (RTX 4060 CUDA) 中的 YOLOE-11s-seg 极速开放词汇实例分割服务。

协议 (JSON-Lines over stdin/stdout，与 detector_worker.py 保持一致并扩展局部二值掩码):
  启动就绪: {"ready": true, "device": "cuda", "dtype": "float16", "model_id": "...", "vram_mb": ..., "load_s": ...}
  请求: {"image_b64": "...", "classes": [...], "box_threshold": 0.16}
  响应: {"ok": true, "detections": [{"label": ..., "score": ..., "box_xyxy": [x1,y1,x2,y2],
         "mask_crop_b64": ..., "mask_crop_shape": [mh, mw]}], "latency_ms": ...}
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
import zlib

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("YOLO_VERBOSE", "false")

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLOE


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _encode_mask_crop(mask_bool: np.ndarray) -> tuple[str, list[int]]:
    packed = np.packbits(mask_bool.astype(np.uint8), axis=None)
    comp = zlib.compress(packed.tobytes(), level=1)
    return base64.b64encode(comp).decode("ascii"), [int(mask_bool.shape[0]), int(mask_bool.shape[1])]


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_wt = os.path.join(repo_root, ".venv-vision", "weights", "yoloe-11s-seg.pt")
    weights_path = os.environ.get("YOLOE_WEIGHTS", default_wt)
    # 切换工作目录到 weights 目录，避免 mobileclip 等辅助权重散落到仓库根目录
    weights_dir = os.path.dirname(weights_path)
    os.makedirs(weights_dir, exist_ok=True)
    os.chdir(weights_dir)

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_half = (device == "cuda")

    init_classes = None
    env_cls = os.environ.get("YOLOE_INIT_CLASSES_JSON", "")
    if env_cls:
        try:
            init_classes = json.loads(env_cls)
        except Exception:
            init_classes = None

    try:
        model = YOLOE(weights_path)
        current_classes = list(init_classes) if init_classes else ["red kettle", "cup", "bottle", "bowl"]
        # 一次性预计算并绑定文本特征 Embedding，后续每帧零文本编码开销
        tpe = model.get_text_pe(current_classes)
        model.set_classes(current_classes, tpe)
        if device == "cuda":
            model.to("cuda")
    except Exception as e:
        _emit({"ready": False, "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)

    # 预热一帧空图消除 CUDA Kernel 首次编译抖动
    try:
        dummy = np.full((480, 640, 3), 128, dtype=np.uint8)
        _ = model.predict(dummy, imgsz=640, conf=0.15, device=device, half=use_half, retina_masks=True, verbose=False)
        if device == "cuda":
            torch.cuda.synchronize()
    except Exception:
        pass

    vram_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if device == "cuda" else 0.0
    _emit({
        "ready": True,
        "device": device,
        "dtype": "float16" if use_half else "float32",
        "model_id": os.path.basename(weights_path),
        "num_classes": len(current_classes),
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
            _emit({
                "ok": True,
                "device": device,
                "vram_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if device == "cuda" else 0.0,
            })
            continue

        t1 = time.time()
        try:
            req_classes = req.get("classes")
            if isinstance(req_classes, list) and req_classes and list(req_classes) != current_classes:
                current_classes = [str(c) for c in req_classes]
                tpe = model.get_text_pe(current_classes)
                model.set_classes(current_classes, tpe)

            img_bytes = base64.b64decode(req["image_b64"])
            rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
            h, w = rgb.shape[:2]
            conf_thr = float(req.get("box_threshold", 0.14))
            # OpenCV/Ultralytics 对 numpy 输入默认视作 BGR，转成 BGR 避免红蓝通道颠倒影响 red kettle 等颜色词
            bgr = rgb[:, :, ::-1].copy()

            results = model.predict(
                bgr,
                imgsz=640,
                conf=conf_thr,
                iou=0.55,
                device=device,
                half=use_half,
                retina_masks=True,
                verbose=False,
            )
            res = results[0]
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.detach().float().cpu().numpy()
                scores = res.boxes.conf.detach().float().cpu().numpy()
                cls_ids = res.boxes.cls.detach().int().cpu().tolist()
                names_map = res.names or {}
                masks_np = (
                    res.masks.data.detach().float().cpu().numpy()
                    if (res.masks is not None and res.masks.data is not None)
                    else None
                )
                for idx, (box, sc, cid) in enumerate(zip(boxes, scores, cls_ids)):
                    x1 = max(0, min(w - 1, int(round(float(box[0])))))
                    y1 = max(0, min(h - 1, int(round(float(box[1])))))
                    x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
                    y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
                    entry = {
                        "label": str(names_map.get(cid, cid)),
                        "score": round(float(sc), 4),
                        "box_xyxy": [round(float(box[0]), 1), round(float(box[1]), 1), round(float(box[2]), 1), round(float(box[3]), 1)],
                    }
                    if masks_np is not None and idx < masks_np.shape[0]:
                        full_m = masks_np[idx]
                        if full_m.shape[0] == h and full_m.shape[1] == w:
                            crop = full_m[y1:y2, x1:x2] > 0.5
                            if crop.size > 0 and int(crop.sum()) >= 12:
                                mb64, mshape = _encode_mask_crop(crop)
                                entry["mask_crop_b64"] = mb64
                                entry["mask_crop_shape"] = mshape
                                entry["mask_crop_origin"] = [x1, y1]
                    dets.append(entry)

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
