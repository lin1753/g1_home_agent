#!/usr/bin/env python
"""demos/interactive_home_agent.py — V4 宇树 G1 Inspire 六区居家 Agent（/goal 自主 / /schedule 日程 / 交接 / 视野 / PiP 演示）。"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.agent_loop import run_agent  # noqa: E402
from agent.llm_client import create_llm_client  # noqa: E402
from agent.memory import PersistentHomeMemory  # noqa: E402
from agent.scheduler import HomeScheduler, VISION_DAILY_SCHEDULE  # noqa: E402
from sim.common import OUT, render_offscreen, save_png  # noqa: E402
from sim.g1_sim import G1HomeSim  # noqa: E402
from sim.video_recorder import VideoRecorder  # noqa: E402
from skills.home_skills import (  # noqa: E402
    close_container,
    drop,
    get_object_info,
    inspect_view,
    list_objects,
    navigate_to,
    open_container,
    pickup,
    put_down,
    scan_view,
    toggle_appliance,
    transfer_hand,
)


def _parse_obstacle(spec: str):
    parts = [float(x.strip()) for x in spec.split(",")]
    assert len(parts) == 2, f"--obstacle 格式应为 x,y, 实得 {spec!r}"
    return [parts[0], parts[1], 0.275]


def _default_mock_script(instruction: str):
    return [
        {"text": "先确认场景物体与房间位置。", "tool_calls": [{"name": "list_objects", "input": {}}]},
        {"text": f"离线 Mock 演示完成: 已检查全屋状态，暂不执行物理动作（指令: {instruction}）。", "tool_calls": []},
    ]


def _handle_slash(sim: G1HomeSim, line: str, ctx: dict) -> bool:
    """处理 '/' 前缀直连调试与自主模式命令；返回 False 表示退出 REPL。"""
    parts = line.strip().split()
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    rest = line.strip()[len(parts[0]):].strip()

    if cmd in ("/quit", "/exit", "/q"):
        return False
    if cmd == "/list":
        res = list_objects(sim, room_filter=(arg or None))
    elif cmd == "/info":
        res = get_object_info(sim, arg)
    elif cmd == "/inspect":
        res = inspect_view(sim, include_image=(arg.lower() == "image"))
        res.pop("_image_b64", None)
    elif cmd == "/scan":
        res = scan_view(sim, mode=(arg or "pan"))
        res.pop("_image_b64", None)
    elif cmd == "/nav":
        res = navigate_to(sim, arg, hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/open":
        res = open_container(sim, arg, hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/close":
        res = close_container(sim, arg, hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/pickup":
        res = pickup(sim, arg, hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/put":
        res = put_down(sim, arg, hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/transfer":
        res = transfer_hand(sim, from_hand=(parts[1] if len(parts) > 1 else "auto"), to_hand=(parts[2] if len(parts) > 2 else "auto"))
    elif cmd == "/toggle":
        st = parts[2] if len(parts) > 2 else "on"
        res = toggle_appliance(sim, arg, state=st)
    elif cmd == "/drop":
        res = drop(sim)
    elif cmd == "/memory":
        mem = PersistentHomeMemory(store_path=ctx.get("memory_store"))
        res = mem.data
    elif cmd == "/goal":
        if not rest:
            res = {"success": False, "error": "BAD_ARGS", "usage": "/goal <长任务自然语言描述>"}
        else:
            client = (
                create_llm_client(provider="mock", mock_responses=_default_mock_script(rest))
                if ctx.get("mock")
                else create_llm_client(provider=ctx.get("provider", "anthropic"), model=ctx.get("model"))
            )
            pmem = None if ctx.get("no_memory") else PersistentHomeMemory(store_path=ctx.get("memory_store"))
            res = run_agent(
                sim, rest, max_steps=max(20, int(ctx.get("max_steps", 20))),
                llm_client=client, mode="goal",
                memory_enabled=(not ctx.get("no_memory")),
                persistent_memory=pmem, verbose=True,
                perception_mode=ctx.get("perception_mode", "oracle"),
                vision_backend=ctx.get("vision_backend", "yoloe_seg"),
                continuous_vision=ctx.get("continuous_vision"),
            )
            print(f"[Goal] steps={res['steps']} text={res['final_text']}", flush=True)
            return True
    elif cmd == "/schedule":
        sched = HomeScheduler(sim, memory_store_path=ctx.get("memory_store"))
        ids = [arg] if arg else None
        rt_pool = VISION_DAILY_SCHEDULE if ctx.get("perception_mode", "oracle") != "oracle" else sched.routines
        mock_map = (
            {rt["id"]: _default_mock_script(rt["instruction"]) for rt in rt_pool}
            if ctx.get("mock") else None
        )
        res = sched.run_schedule(
            routine_ids=ids, provider=ctx.get("provider", "anthropic"),
            model=ctx.get("model"), mock_map=mock_map, verbose=True,
            perception_mode=ctx.get("perception_mode", "oracle"),
            vision_backend=ctx.get("vision_backend", "yoloe_seg"),
            continuous_vision=ctx.get("continuous_vision"),
        )
    elif cmd == "/patrol":
        sched = HomeScheduler(sim, memory_store_path=ctx.get("memory_store"))
        rid = "autonomous_tidy_patrol" if ctx.get("perception_mode", "oracle") != "oracle" else "bedtime_patrol"
        client = (
            create_llm_client(provider="mock", mock_responses=_default_mock_script(rid))
            if ctx.get("mock") else None
        )
        res = sched.run_routine(
            rid,
            llm_client=client,
            provider=ctx.get("provider", "anthropic"),
            model=ctx.get("model"),
            verbose=True,
            perception_mode=ctx.get("perception_mode", "oracle"),
            vision_backend=ctx.get("vision_backend", "yoloe_seg"),
            continuous_vision=ctx.get("continuous_vision"),
        )
    elif cmd == "/reset":
        sim.reset(perception_mode=ctx.get("perception_mode", "oracle"))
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
        cam = {"lookat": [-0.10, -1.15, 0.65], "distance": 11.4, "azimuth": 90.0, "elevation": -42.0}
        saved = save_png(render_offscreen(sim.m, sim.d, cam=cam, height=720, width=960), out_p)
        res = {"success": True, "saved": saved}
    else:
        res = {
            "commands": [
                "/goal <task>", "/schedule [routine_id]", "/patrol", "/memory",
                "/list [room]", "/info <name>", "/inspect [image]", "/scan [front|pan|look_down|full]",
                "/nav <name> [hand]", "/open <name> [hand]", "/close <name> [hand]", "/pickup <name> [hand]",
                "/put <name> [hand]", "/transfer [from] [to]", "/toggle <app> [on|off]",
                "/drop", "/obstacle <x> <y>|clear", "/reset", "/snap [file.png]", "/quit",
            ]
        }
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str), flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description="V4 G1 Inspire 六区居家任务自然语言 Agent 演示")
    ap.add_argument("--instruction", default=None, help="单条自然语言指令（省略则进入交互 REPL）")
    ap.add_argument("--mode", choices=["react", "goal"], default="react", help="Agent 执行模式（react / goal 自主长任务）")
    ap.add_argument("--schedule", nargs="?", const="all", default=None, help="运行每日家庭例程（可传逗号分隔 routine_id）")
    ap.add_argument("--memory-store", default=None, help="PersistentHomeMemory JSON 存储路径")
    ap.add_argument("--no-memory", action="store_true", help="关闭三层记忆与上下文压缩（仅消融对比用）")
    ap.add_argument("--record", default=None, help="录制全过程 MP4 视频输出路径")
    ap.add_argument("--camera", choices=["overview", "follow", "head", "pip"], default="pip")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--obstacle", default=None, help="放置 ObstacleBox 坐标 x,y")
    ap.add_argument("--partial-obs", action="store_true", help="启用局部可观测模式")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--error-detail", type=int, choices=[0, 1], default=1)
    ap.add_argument("--max-tool-retries", type=int, default=0)
    ap.add_argument("--log", default=None, help="保存运行日志 JSON 路径")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--perception-mode", choices=["oracle", "vision", "vision_no_vlm"], default="oracle")
    ap.add_argument("--vision-backend", choices=["yoloe_seg", "grounding_dino", "hybrid", "mock"], default="yoloe_seg")
    ap.add_argument("--continuous-vision", action="store_true", help="开启 V5.2/V5.3 System 1 持续视觉监控")
    ap.add_argument("--no-continuous-vision", action="store_true", help="关闭 System 1 持续视觉监控")
    ap.add_argument("--mock", action="store_true", help="使用离线 MockLLMClient（不联网）")
    args = ap.parse_args()
    cont_flag = True if args.continuous_vision else (False if args.no_continuous_vision else None)

    obs_pos = _parse_obstacle(args.obstacle) if args.obstacle else None
    sim = G1HomeSim(perception_mode=args.perception_mode)
    sim.reset(obstacle_pos=obs_pos, partial_obs=bool(args.partial_obs), perception_mode=args.perception_mode)

    rec = None
    if args.record:
        w, h = (800, 600) if args.camera == "pip" else (640, 480)
        rec = VideoRecorder(sim.m, fps=args.fps, width=w, height=h, cam_mode=args.camera)
        sim.attach_recorder(rec)
        rec.maybe_capture(sim.d, sim.sim_t, force=True)

    pmem = None if args.no_memory else PersistentHomeMemory(store_path=args.memory_store)
    ctx = {
        "mock": args.mock,
        "provider": args.provider,
        "model": args.model,
        "max_steps": args.max_steps,
        "memory_store": args.memory_store,
        "no_memory": args.no_memory,
        "perception_mode": args.perception_mode,
        "vision_backend": args.vision_backend,
        "continuous_vision": cont_flag,
    }

    try:
        if args.schedule is not None:
            sched = HomeScheduler(sim, memory_store_path=args.memory_store)
            rids = None if args.schedule == "all" else [s.strip() for s in args.schedule.split(",") if s.strip()]
            rt_pool = VISION_DAILY_SCHEDULE if args.perception_mode != "oracle" else sched.routines
            mock_map = (
                {rt["id"]: _default_mock_script(rt["instruction"]) for rt in rt_pool}
                if args.mock else None
            )
            results = sched.run_schedule(
                routine_ids=rids, provider=args.provider, model=args.model, mock_map=mock_map, verbose=True,
                perception_mode=args.perception_mode, vision_backend=args.vision_backend, continuous_vision=cont_flag,
            )
            for row in results:
                print(f"[Schedule {row['sim_clock']} {row['routine_id']}] passed={row['passed']}")
        elif args.instruction is not None:
            client = (
                create_llm_client(provider="mock", mock_responses=_default_mock_script(args.instruction), supports_vision=(args.perception_mode == "vision"))
                if args.mock
                else (create_llm_client(provider=args.provider, model=args.model) if args.perception_mode == "oracle" else None)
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
                provider=args.provider,
                model=args.model,
                mode=args.mode,
                memory_enabled=(not args.no_memory),
                persistent_memory=pmem,
                perception_mode=args.perception_mode,
                vision_backend=args.vision_backend,
                continuous_vision=cont_flag,
            )
            print(f"\n[Final] steps={run_log['steps']} stable={run_log['robot_stable']} text={run_log['final_text']}")
        else:
            print("进入 V5.3 G1 居家任务交互模式：输入自然语言指令，或 '/' 前缀命令（/goal /schedule /patrol /scan /help /quit）。")
            while True:
                try:
                    line = input("\nG1> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line.startswith("/"):
                    if not _handle_slash(sim, line, ctx):
                        break
                    continue
                client = (
                    create_llm_client(provider="mock", mock_responses=_default_mock_script(line), supports_vision=(args.perception_mode == "vision"))
                    if args.mock
                    else (create_llm_client(provider=args.provider, model=args.model) if args.perception_mode == "oracle" else None)
                )
                run_log = run_agent(
                    sim,
                    line,
                    max_steps=args.max_steps,
                    verbose=True,
                    error_detail=bool(args.error_detail),
                    max_tool_retries=args.max_tool_retries,
                    llm_client=client,
                    provider=args.provider,
                    model=args.model,
                    mode=args.mode,
                    memory_enabled=(not args.no_memory),
                    persistent_memory=pmem,
                    perception_mode=args.perception_mode,
                    vision_backend=args.vision_backend,
                    continuous_vision=cont_flag,
                )
                print(f"[Agent] {run_log['final_text']}")
    finally:
        if rec is not None:
            sim.attach_recorder(None)
            saved = rec.save(args.record)
            print(f"[Video] saved -> {saved}")


if __name__ == "__main__":
    main()
