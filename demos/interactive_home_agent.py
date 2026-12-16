#!/usr/bin/env python
"""demos/interactive_home_agent.py — 宇树 G1 Inspire 居家任务自然语言 Agent 交互与视频演示入口。"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import create_llm_client  # noqa: E402
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402
from skills.home_skills import (  # noqa: E402
    close_container,
    drop,
    get_object_info,
    list_objects,
    navigate_to,
    open_container,
    pickup,
    put_down,
    toggle_appliance,
)


def _parse_obstacle(spec: str):
    parts = [float(x.strip()) for x in spec.split(",")]
    assert len(parts) == 2, f"--obstacle 格式应为 x,y, 实得 {spec!r}"
    return [parts[0], parts[1], 0.275]


def _default_mock_script(instruction: str):
    return [
        {"text": "先确认物体状态。", "tool_calls": [{"name": "list_objects", "input": {}}]},
        {"text": f"离线 Mock 演示完成: 已检查场景状态，暂不执行物理动作（指令: {instruction}）。", "tool_calls": []},
    ]


def _handle_slash(sim: G1HomeSim, line: str) -> bool:
    """处理 '/' 前缀直连调试命令；返回 False 表示退出 REPL。"""
    parts = line.strip().split()
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit", "/q"):
        return False
    if cmd == "/list":
        res = list_objects(sim)
    elif cmd == "/info":
        res = get_object_info(sim, arg)
    elif cmd == "/nav":
        res = navigate_to(sim, arg)
    elif cmd == "/open":
        res = open_container(sim, arg)
    elif cmd == "/close":
        res = close_container(sim, arg)
    elif cmd == "/pickup":
        res = pickup(sim, arg)
    elif cmd == "/put":
        res = put_down(sim, arg)
    elif cmd == "/toggle":
        st = parts[2] if len(parts) > 2 else "on"
        res = toggle_appliance(sim, arg, state=st)
    elif cmd == "/drop":
        res = drop(sim)
    elif cmd == "/reset":
        sim.reset()
        res = {"success": True, "note": "scene reset"}
    elif cmd == "/obstacle":
        if arg.lower() == "clear":
            sim.set_obstacle(None)
            res = {"success": True, "obstacle": "cleared"}
        elif len(parts) >= 3:
            pos = [float(parts[1]), float(parts[2]), 0.275]
            sim.set_obstacle(pos)
            res = {"success": True, "obstacle_pos": pos}
        else:
            res = {"success": False, "error": "BAD_ARGS", "usage": "/obstacle <x> <y> | clear"}
    elif cmd == "/snap":
        out_p = arg or os.path.join(OUT, "demo_snap.png")
        if not os.path.isabs(out_p):
            out_p = os.path.join(OUT, out_p)
        cam = {"lookat": [-0.55, 0.10, 0.75], "distance": 7.0, "azimuth": 78.0, "elevation": -30.0}
        saved = save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), out_p)
        res = {"success": True, "saved": saved}
    else:
        res = {
            "commands": [
                "/list", "/info <name>", "/nav <name>", "/open <name>", "/close <name>",
                "/pickup <name>", "/put <name>", "/toggle <app> [on|off]", "/drop",
                "/obstacle <x> <y>|clear", "/reset", "/snap [file.png]", "/quit",
            ]
        }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description="G1 Inspire 居家任务自然语言 Agent 演示")
    ap.add_argument("--instruction", default=None, help="单条自然语言指令（省略则进入交互 REPL）")
    ap.add_argument("--record", default=None, help="录制全过程 MP4 视频输出路径")
    ap.add_argument("--camera", choices=["overview", "follow", "head", "pip"], default="pip")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--obstacle", default=None, help="放置 ObstacleBox 坐标 x,y")
    ap.add_argument("--partial-obs", action="store_true", help="启用局部可观测模式（关闭容器内部物体初始隐藏）")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--error-detail", type=int, choices=[0, 1], default=1)
    ap.add_argument("--max-tool-retries", type=int, default=0)
    ap.add_argument("--log", default=None, help="保存运行日志 JSON 路径")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mock", action="store_true", help="使用离线 MockLLMClient（不联网）")
    args = ap.parse_args()

    obs_pos = _parse_obstacle(args.obstacle) if args.obstacle else None
    sim = G1HomeSim()
    sim.reset(obstacle_pos=obs_pos, partial_obs=bool(args.partial_obs))

    rec = None
    if args.record:
        w, h = (800, 600) if args.camera == "pip" else (640, 480)
        rec = VideoRecorder(sim.m, fps=args.fps, width=w, height=h, cam_mode=args.camera)
        sim.attach_recorder(rec)
        rec.maybe_capture(sim.d, sim.sim_t, force=True)

    try:
        if args.instruction is not None:
            client = (
                create_llm_client(provider="mock", mock_responses=_default_mock_script(args.instruction))
                if args.mock
                else create_llm_client(provider=args.provider, model=args.model)
            )
            run_log = run_agent(
                sim,
                args.instruction,
                max_steps=args.max_steps,
                log_path=args.log,
                verbose=True,
                error_detail=bool(args.error_detail),
                max_tool_retries=args.max_tool_retries,
                llm_client=client,
            )
            print(f"\n[Final] steps={run_log['steps']} stable={run_log['robot_stable']} text={run_log['final_text']}")
        else:
            print("进入 G1 居家任务交互模式：直接输入自然语言指令，或输入 '/' 前缀调试指令（/help 查看，/quit 退出）。")
            while True:
                try:
                    line = input("\nG1> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line.startswith("/"):
                    if not _handle_slash(sim, line):
                        break
                    continue
                client = (
                    create_llm_client(provider="mock", mock_responses=_default_mock_script(line))
                    if args.mock
                    else create_llm_client(provider=args.provider, model=args.model)
                )
                run_log = run_agent(
                    sim,
                    line,
                    max_steps=args.max_steps,
                    verbose=True,
                    error_detail=bool(args.error_detail),
                    max_tool_retries=args.max_tool_retries,
                    llm_client=client,
                )
                print(f"[Agent] {run_log['final_text']}")
    finally:
        if rec is not None:
            sim.attach_recorder(None)
            saved = rec.save(args.record)
            print(f"[Video] saved -> {saved}")


if __name__ == "__main__":
    main()
