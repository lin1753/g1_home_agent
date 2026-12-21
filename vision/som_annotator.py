#!/usr/bin/env python
"""vision/som_annotator.py — Set-of-Mark (SoM) 标注图渲染器，为 Agnes VLM 生成紧凑彩色编号图。"""
from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_DEJAVU_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_PALETTE = [
    (0, 225, 130),
    (255, 195, 45),
    (75, 190, 255),
    (255, 105, 145),
    (180, 140, 255),
    (255, 145, 70),
]


def _load_font(size: int):
    if os.path.exists(_DEJAVU_MONO):
        try:
            return ImageFont.truetype(_DEJAVU_MONO, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def annotate_som_image(
    rgb: np.ndarray,
    detections_3d: List[Dict[str, Any]],
    max_width: int = 480,
    max_height: int = 360,
    jpeg_quality: int = 78,
    title_tag: str = "",
) -> Tuple[np.ndarray, str]:
    """在 head_cam RGB 上叠画彩色边框与 [id] 类别 测距 标签，返回 (标注后 RGB ndarray, JPEG Base64)。"""
    h, w = rgb.shape[:2]
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(13)

    for idx, det in enumerate(detections_3d, start=1):
        box = det.get("box_xyxy")
        if not box or len(box) != 4:
            continue
        som_id = int(det.get("som_id") or idx)
        col = _PALETTE[(som_id - 1) % len(_PALETTE)]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 2, min(w - 1, x2))
        y2 = max(y1 + 2, min(h - 1, y2))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)

        name = str(det.get("canon_name") or det.get("label") or "?")
        dist_m = det.get("dist_m")
        txt = f"[{som_id}] {name} {float(dist_m):.2f}m" if dist_m is not None else f"[{som_id}] {name}"
        tw = max(48, len(txt) * 8 + 8)
        ty = max(0, y1 - 18) if y1 >= 18 else min(h - 18, y1 + 2)
        tx = max(0, min(w - tw, x1))
        draw.rectangle([tx, ty, tx + tw, ty + 17], fill=(15, 20, 26))
        draw.text((tx + 4, ty + 1), txt, fill=col, font=font)

    if title_tag:
        lbl = f"HEAD CAM | {title_tag}"
        draw.rectangle([0, 0, min(w, len(lbl) * 8 + 12), 20], fill=(15, 20, 26))
        draw.text((6, 2), lbl, fill=(240, 248, 255), font=font)

    if w > max_width or h > max_height:
        scale = min(float(max_width) / float(w), float(max_height) / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        out_img = img.resize((nw, nh), Image.BILINEAR)
    else:
        out_img = img

    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=int(jpeg_quality))
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return np.asarray(img), b64
