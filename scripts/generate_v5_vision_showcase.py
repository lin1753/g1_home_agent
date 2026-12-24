#!/usr/bin/env python
"""scripts/generate_v5_vision_showcase.py — 生成 V5 真视觉闭环 (RGB-D + YOLOE / GroundingDINO / Hybrid RTX 4060 + Agnes VLM) 高清演示视频。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import OpenAILLMClient  # noqa: E402
from agent.scheduler import AUTONOMOUS_TIDY_ROUTINE  # noqa: E402
from sim.common import OUT  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402


def _save_keyframes(mp4_path: str, out_dir: str, stem: str, n: int = 3) -> List[str]:
    import imageio.v2 as imageio
    saved = []
    reader = imageio.get_reader(mp4_path)
    try:
        total = reader.count_frames()
        if total <= 0:
            return saved
        idxs = [int(round((total - 1) * f)) for f in (0.18, 0.56, 0.88)[:n]]
        for k, idx in enumerate(idxs, start=1):
            fr = reader.get_data(max(0, min(total - 1, idx)))
            p = os.path.join(out_dir, f"{stem}_k{k}.png")
            Image.fromarray(fr).save(p)
            saved.append(p)
    finally:
        reader.close()
    return saved


def _make_scenarios() -> List[Dict[str, Any]]:
    return [
        {
            "id": "v5_1_vision_kitchen_pick_place",
            "instruction": "请先用头部相机观察厨房台面找出玻璃杯 GlassCup，然后把它平稳放到餐桌 DiningTable 上，完成后简短汇报。",
            "max_steps": 14,
            "mode": "goal",
            "predicates": [
                {"type": "on_receptacle", "object": "GlassCup", "receptacle": "DiningTable"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "perturbation_hooks": [],
        },
        {
            "id": "v5_2_vision_fridge_search_verify",
            "instruction": "我不知道橙汁 Juice 在哪里，请先去打开冰箱 Fridge 用视觉确认里面有没有果汁，如果有就取出来放到餐桌 DiningTable 上，最后务必把冰箱门关好。",
            "max_steps": 16,
            "mode": "goal",
            "predicates": [
                {"type": "on_receptacle", "object": "Juice", "receptacle": "DiningTable"},
                {"type": "container_state", "container": "Fridge", "is_open": False},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "perturbation_hooks": [],
        },
        {
            "id": "v5_3_vision_floor_drop_recover",
            "instruction": "请检查厨房过道地面是否有水壶 Kettle 掉落（若当前首帧画面已清楚检测到地面水壶可直接前往拾起，否则先调用 scan_view(mode='look_down') 低头查找）；找到后请走过去蹲下捡起并平稳放回厨房台面 KitchenCounter。",
            "max_steps": 16,
            "mode": "goal",
            "setup_drop": ("Kettle", [0.10, 1.28]),
            "predicates": [
                {"type": "on_receptacle", "object": "Kettle", "receptacle": "KitchenCounter"},
                {"type": "not_holding"},
                {"type": "robot_stable"},
            ],
            "perturbation_hooks": [],
        },
        {
            "id": "v5_4_autonomous_tidy_patrol",
            "instruction": AUTONOMOUS_TIDY_ROUTINE["instruction"],
            "max_steps": int(AUTONOMOUS_TIDY_ROUTINE["max_steps"]),
            "mode": "goal",
            "setup_perturbations": list(AUTONOMOUS_TIDY_ROUTINE["setup_perturbations"]),
            "predicates": list(AUTONOMOUS_TIDY_ROUTINE["predicates"]),
            "perturbation_hooks": [],
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="仅运行指定视频 ID")
    ap.add_argument("--model", default="agnes-2.5-flash")
    ap.add_argument("--backend", default="yoloe_seg", choices=["yoloe_seg", "grounding_dino", "hybrid", "mock"])
    ap.add_argument("--continuous", action="store_true", help="强制开启 V5.2 System 1 实时持续监控")
    ap.add_argument("--no-continuous", action="store_true", help="强制关闭 V5.2 System 1 实时持续监控")
    ap.add_argument("--out-dir", default=os.path.join(OUT, "v5_showcase"))
    args = ap.parse_args()
    cont_flag = True if args.continuous else (False if args.no_continuous else None)

    os.makedirs(args.out_dir, exist_ok=True)
    scenarios = _make_scenarios()
    if args.only.strip():
        scenarios = [s for s in scenarios if s["id"] == args.only.strip()]
        assert scenarios, f"未找到场景 {args.only}"

    sim = G1HomeSim(perception_mode="vision")
    client = OpenAILLMClient(model=args.model, supports_vision=True)
    results = []
    try:
        for sc in scenarios:
            sid = sc["id"]
            print(f"\n=== Recording {sid} (vision/{args.backend} + {args.model}) ===", flush=True)
            rec = VideoRecorder(sim.m, fps=20, width=720, height=540, cam_mode="pip")
            sim.reset(perception_mode="vision")
            if "setup_perturbations" in sc:
                from agent.scheduler import apply_world_perturbations
                apply_world_perturbations(sim, sc["setup_perturbations"])
            if "setup_drop" in sc:
                onm, xy = sc["setup_drop"]
                sim.drop_object_to_floor(onm, xy_pos=xy, sideways=True)
            sim.attach_recorder(rec)
            sim.hold_station(0.4, quiet_stance=True, idle_breathe=True)

            t0 = time.time()
            run_log = run_agent(
                sim,
                sc["instruction"],
                max_steps=sc["max_steps"],
                log_path=os.path.join(args.out_dir, f"{sid}.json"),
                verbose=True,
                llm_client=client,
                predicates=sc["predicates"],
                mode=sc["mode"],
                perception_mode="vision",
                vision_backend=args.backend,
                continuous_vision=cont_flag,
                perturbation_hooks=sc.get("perturbation_hooks"),
            )
            sim.hold_station(0.8, quiet_stance=True, idle_breathe=True)
            mp4_path = os.path.join(args.out_dir, f"{sid}.mp4")
            rec.save(mp4_path)
            sim.attach_recorder(None)
            kfs = _save_keyframes(mp4_path, args.out_dir, sid)
            wall = round(time.time() - t0, 1)
            row = {
                "id": sid,
                "vision_backend": args.backend,
                "continuous_vision": bool(run_log["config"].get("continuous_vision", False)),
                "mp4": mp4_path,
                "keyframes": kfs,
                "passed": bool(run_log["ground_truth"]["all_passed"]),
                "steps": run_log["steps"],
                "wall_s": wall,
                "vision_metrics": run_log["vision_metrics"],
                "token_usage": run_log["token_usage"],
                "final_text": run_log["final_text"],
            }
            results.append(row)
            print(
                f"  -> {sid}: passed={row['passed']} steps={row['steps']} wall={wall}s "
                f"vision={row['vision_metrics']} tokens={row['token_usage']}",
                flush=True,
            )

        sum_path = os.path.join(args.out_dir, "showcase_summary.json")
        merged: Dict[str, Dict[str, Any]] = {}
        if args.only.strip() and os.path.exists(sum_path):
            try:
                with open(sum_path, "r", encoding="utf-8") as f:
                    for old_row in json.load(f):
                        if isinstance(old_row, dict) and old_row.get("id"):
                            merged[old_row["id"]] = old_row
            except Exception:
                pass
        for r in results:
            merged[r["id"]] = r
        final_list = [merged[k] for k in sorted(merged.keys())] if args.only.strip() else results
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(final_list, f, ensure_ascii=False, indent=2)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
