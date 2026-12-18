#!/usr/bin/env python
"""scripts/generate_v4_showcase.py — 将 6 张真实 V4 场景与真机推理截图合成为 3x2 展示图廊。"""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.common import OUT  # noqa: E402

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PANELS: List[Tuple[str, str]] = [
    (
        os.path.join(OUT, "scene_verify", "v4_overview_full.png"),
        "1. 100.8m^2 6-Zone Apartment (6 Rooms / 14 Objects / 8 Appliances)",
    ),
    (
        os.path.join(OUT, "v4_verify", "v4_m2_fridge_left.png"),
        "2. Ergonomic Door Swing: Left-Hand Passive Fridge Door Pull",
    ),
    (
        os.path.join(OUT, "v4_verify", "v4_m2_handover.png"),
        "3. 16-DoF Chest-Space In-Hand Transfer (Right <-> Left Handover)",
    ),
    (
        os.path.join(OUT, "agent_verify", "v4_1_final.png"),
        "4. Room Door Recovery (DOOR_CLOSED -> BedroomLamp -> Close Door)",
    ),
    (
        os.path.join(OUT, "v4_verify", "v4_2_tray_level_carry.png"),
        "5. V4.2 Level Bimanual Tray Carry (SO(3) IK + 50Hz Stabilization)",
    ),
    (
        os.path.join(OUT, "v4_verify", "v4_1_deep_squat_grasp.png"),
        "6. V4.1 Balanced Physical Deep Squat Floor Pickup (Kettle)",
    ),
]


def main() -> None:
    out_path = os.path.join(OUT, "v4_verify", "v4_showcase_grid.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    f_title = ImageFont.truetype(FONT_BOLD, 28)
    f_cap = ImageFont.truetype(FONT_BOLD, 13)

    cols, rows = 3, 2
    cw, ch = 640, 480
    cap_h = 36
    pad_x, pad_y = 22, 22
    header_h = 74

    W = pad_x + cols * (cw + pad_x)
    H = header_h + rows * (ch + cap_h + pad_y)
    canvas = Image.new("RGB", (W, H), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    title = "Unitree G1 + Inspire DFQ 5-Finger Home Agent (V4.2 Architecture Showcase)"
    tbox = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tbox[2] - tbox[0])) / 2.0, 20), title, font=f_title, fill=(238, 242, 248))

    for idx, (img_path, caption) in enumerate(PANELS):
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"缺少展示截图: {img_path}")
        r = idx // cols
        c = idx % cols
        x0 = pad_x + c * (cw + pad_x)
        y0 = header_h + r * (ch + cap_h + pad_y)

        tile = Image.open(img_path).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + cw, y0 + ch], outline=(70, 82, 102), width=2)
        draw.rectangle([x0, y0 + ch, x0 + cw, y0 + ch + cap_h], fill=(30, 36, 48), outline=(70, 82, 102), width=1)
        draw.text((x0 + 10, y0 + ch + 9), caption, font=f_cap, fill=(215, 228, 245))

    canvas.save(out_path, optimize=True)
    print(f"V4 SHOWCASE SAVED -> {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()
