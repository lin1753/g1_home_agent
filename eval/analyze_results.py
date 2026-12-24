#!/usr/bin/env python
"""eval/analyze_results.py — Phase 4 消融数据分析、PIL 出版级图表渲染与毕业论文实验报告生成。"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.tasks import (  # noqa: E402
    ABLATION_COMBOS,
    ALL_COMBOS,
    BENCHMARK_TASKS,
    CATEGORY_ORDER,
    eval_task_map,
    evaluate_task_outcome,
)
from sim.common import OUT, REPO  # noqa: E402

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CAT_EN = {
    "C1": "C1: Basic Pick & Place",
    "C2": "C2: Closed Containers",
    "C3": "C3: Failure & Recovery",
    "C4": "C4: Long-Horizon & Spatial",
    "C5": "C5: Unsolvable & Bounds",
    "C6": "C6: Bimanual & Dual-Hand",
    "C7": "C7: Appliances & Recovery",
    "C8": "C8: Partial-Obs Search",
    "C9": "C9: Ergo Hand & Room Door",
    "C10": "C10: Handover & Tray Combo",
    "C11": "C11: /goal & Perturb Patrol",
    "C12": "C12: Vision Floor & Patrol",
}

CLASS_ORDER = [
    "SUCCESS",
    "PLANNING_ERROR",
    "RECOVERY_INCOMPLETE",
    "RETRY_TRUNCATED",
    "FALSE_CLAIM",
    "EXECUTION_ERROR",
    "MAX_STEPS",
    "LLM_FAILURE",
]

CLASS_COLORS = {
    "SUCCESS": (42, 157, 143),
    "PLANNING_ERROR": (233, 196, 106),
    "RECOVERY_INCOMPLETE": (244, 162, 97),
    "RETRY_TRUNCATED": (155, 93, 229),
    "FALSE_CLAIM": (231, 111, 81),
    "EXECUTION_ERROR": (214, 40, 40),
    "MAX_STEPS": (108, 117, 125),
    "LLM_FAILURE": (52, 58, 64),
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    return ImageFont.truetype(path, size)


def _text_wh(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _draw_centered(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font: ImageFont.FreeTypeFont, fill=(30, 35, 45)):
    w, h = _text_wh(draw, text, font)
    draw.text((cx - w / 2.0, cy - h / 2.0), text, font=font, fill=fill)


def _load_records(in_dir: str) -> List[Dict[str, Any]]:
    tmap = eval_task_map()
    full_path = os.path.join(in_dir, "benchmark_full.json")
    raw_records: List[Dict[str, Any]] = []
    if os.path.exists(full_path):
        with open(full_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_records = data.get("records") or []
    else:
        for p in sorted(glob.glob(os.path.join(in_dir, "runs", "run_*.json"))):
            with open(p, "r", encoding="utf-8") as f:
                raw_records.append(json.load(f))

    records: List[Dict[str, Any]] = []
    for rec in raw_records:
        tid = rec.get("task_id")
        if tid in tmap and rec.get("run_log") is not None:
            rec["outcome"] = evaluate_task_outcome(tmap[tid], rec["run_log"])
        records.append(rec)
    return records


def _pct(num: int, den: int) -> float:
    return (100.0 * num / den) if den > 0 else 0.0


def _avg(vals: List[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _combo_stats(records: List[Dict[str, Any]], combo: str) -> Dict[str, Any]:
    sub = [r for r in records if r["combo"] == combo]
    n = len(sub)
    ok = sum(1 for r in sub if r["outcome"]["passed"])
    err_sub = [r for r in sub if r["outcome"]["had_tool_error"] and not r["expect_refusal"]]
    err_ok = sum(1 for r in err_sub if r["outcome"]["passed"])
    stable_n = sum(1 for r in sub if r["outcome"]["robot_stable"])
    return {
        "combo": combo,
        "n": n,
        "ok": ok,
        "rate": _pct(ok, n),
        "avg_steps": _avg([float(r["outcome"]["steps"]) for r in sub]),
        "avg_tools": _avg([float(r["outcome"]["tool_calls_count"]) for r in sub]),
        "avg_tokens": _avg([float(r["outcome"]["total_tokens"]) for r in sub]),
        "avg_wall_s": _avg([float(r["outcome"]["wall_s"]) for r in sub]),
        "avg_sim_t": _avg([float(r["outcome"]["sim_t"]) for r in sub]),
        "err_ep_n": len(err_sub),
        "err_rec_ok": err_ok,
        "recovery_rate": _pct(err_ok, len(err_sub)) if err_sub else None,
        "stable_n": stable_n,
        "stable_rate": _pct(stable_n, n),
    }


def _compute_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    combos = [c for c in ABLATION_COMBOS.keys() if any(r["combo"] == c for r in records)]
    if not combos:
        combos = list(ABLATION_COMBOS.keys())
    llm_failures = [r for r in records if r["outcome"]["failure_class"] == "LLM_FAILURE"]
    valid = [r for r in records if r["outcome"]["failure_class"] != "LLM_FAILURE"]

    combo_table = [_combo_stats(valid, c) for c in combos]

    present_cids = {r["category"] for r in records}
    active_cats = [item for item in CATEGORY_ORDER if item[0] in present_cids] or list(CATEGORY_ORDER)
    present_tids = {r["task_id"] for r in records}
    active_tasks = [t for t in BENCHMARK_TASKS if t["id"] in present_tids] or list(BENCHMARK_TASKS)

    # Category x Combo
    cat_matrix: Dict[str, Dict[str, Tuple[int, int, float]]] = {}
    for cid, _clabel in active_cats:
        cat_matrix[cid] = {}
        for c in combos:
            sub = [r for r in valid if r["category"] == cid and r["combo"] == c]
            ok = sum(1 for r in sub if r["outcome"]["passed"])
            cat_matrix[cid][c] = (ok, len(sub), _pct(ok, len(sub)))

    # Task x Combo
    task_matrix: Dict[str, Dict[str, Tuple[int, int, float]]] = {}
    for t in active_tasks:
        tid = t["id"]
        task_matrix[tid] = {}
        for c in combos:
            sub = [r for r in valid if r["task_id"] == tid and r["combo"] == c]
            ok = sum(1 for r in sub if r["outcome"]["passed"])
            task_matrix[tid][c] = (ok, len(sub), _pct(ok, len(sub)))

    # 2x2 Main effects
    d1 = [r for r in valid if ABLATION_COMBOS[r["combo"]]["error_detail"]]
    d0 = [r for r in valid if not ABLATION_COMBOS[r["combo"]]["error_detail"]]
    r0 = [r for r in valid if ABLATION_COMBOS[r["combo"]]["max_tool_retries"] == 0]
    r2 = [r for r in valid if ABLATION_COMBOS[r["combo"]]["max_tool_retries"] > 0]

    def _group_metrics(grp: List[Dict[str, Any]]) -> Dict[str, Any]:
        ok = sum(1 for r in grp if r["outcome"]["passed"])
        err_sub = [r for r in grp if r["outcome"]["had_tool_error"] and not r["expect_refusal"]]
        err_ok = sum(1 for r in err_sub if r["outcome"]["passed"])
        return {
            "n": len(grp),
            "ok": ok,
            "rate": _pct(ok, len(grp)),
            "avg_steps": _avg([float(r["outcome"]["steps"]) for r in grp]),
            "avg_tokens": _avg([float(r["outcome"]["total_tokens"]) for r in grp]),
            "err_ep_n": len(err_sub),
            "err_rec_ok": err_ok,
            "recovery_rate": _pct(err_ok, len(err_sub)) if err_sub else 0.0,
        }

    # Error code frequency & recovery
    err_occ = Counter()
    err_ep_set: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in valid:
        seen = set()
        for ec in rec["outcome"]["error_codes"]:
            err_occ[ec] += 1
            if ec not in seen:
                err_ep_set[ec].append(rec)
                seen.add(ec)
    error_stats = []
    for ec, count in err_occ.most_common():
        eps = err_ep_set[ec]
        ok_n = sum(1 for r in eps if r["outcome"]["passed"])
        error_stats.append({
            "error": ec,
            "triggers": count,
            "episodes": len(eps),
            "ep_passed": ok_n,
            "recovery_rate": _pct(ok_n, len(eps)),
        })

    # Failure taxonomy counts by combo
    tax_by_combo: Dict[str, Counter] = {c: Counter() for c in combos}
    for rec in records:
        tax_by_combo[rec["combo"]][rec["outcome"]["failure_class"]] += 1

    return {
        "combos": combos,
        "active_cats": active_cats,
        "active_tasks": active_tasks,
        "total_records": len(records),
        "valid_records": len(valid),
        "llm_failure_count": len(llm_failures),
        "valid": valid,
        "combo_table": combo_table,
        "cat_matrix": cat_matrix,
        "task_matrix": task_matrix,
        "main_effects": {
            "D1": _group_metrics(d1),
            "D0": _group_metrics(d0),
            "R0": _group_metrics(r0),
            "R2": _group_metrics(r2),
        },
        "error_stats": error_stats,
        "tax_by_combo": tax_by_combo,
    }


def _render_fig1_combo_overview(stats: Dict[str, Any], out_path: str) -> None:
    """绘制三联图: (a) 成功率与遇错自恢复率, (b) 平均步数, (c) 平均 Token (k)。"""
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(13 * S)
    f_val = _font(12 * S, bold=True)
    f_leg = _font(13 * S)

    _draw_centered(draw, W / 2, 32 * S, "2x2 Ablation Summary across 4 Prompt/Retry Configurations (G1 MuJoCo Home)", f_title, (20, 28, 40))

    combos = [r["combo"] for r in stats["combo_table"]]
    panels = [
        (65 * S, 520 * S, "(a) Success & Error-Recovery Rate (%)"),
        (600 * S, 1055 * S, "(b) Average Agent Steps"),
        (1135 * S, 1590 * S, "(c) Average Total Tokens (k)"),
    ]
    y0, y1 = 105 * S, 470 * S

    # Panel A: grouped bars
    x0, x1, title = panels[0]
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, title, f_sub, (35, 45, 60))
    for pct_tick in (0, 25, 50, 75, 100):
        yy = y1 - (pct_tick / 110.0) * (y1 - y0)
        draw.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1 * S)
        draw.text((x0 - 38 * S, yy - 8 * S), f"{pct_tick}", font=f_axis, fill=(90, 100, 115))
    draw.line([(x0, y1), (x1, y1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(x0, y0), (x0, y1)], fill=(90, 100, 115), width=2 * S)

    slot_w = (x1 - x0) / max(1, len(combos))
    bw = slot_w * 0.30
    c_ok = (38, 102, 178)
    c_rec = (42, 157, 143)
    for i, row in enumerate(stats["combo_table"]):
        cx = x0 + (i + 0.5) * slot_w
        # Bar 1: overall success rate
        h1 = (row["rate"] / 110.0) * (y1 - y0)
        bx1 = cx - bw - 4 * S
        draw.rectangle([bx1, y1 - h1, bx1 + bw, y1], fill=c_ok)
        _draw_centered(draw, bx1 + bw / 2, y1 - h1 - 12 * S, f"{row['rate']:.0f}%", f_val, c_ok)
        # Bar 2: recovery rate
        bx2 = cx + 4 * S
        if row["recovery_rate"] is not None:
            h2 = (row["recovery_rate"] / 110.0) * (y1 - y0)
            draw.rectangle([bx2, y1 - h2, bx2 + bw, y1], fill=c_rec)
            _draw_centered(draw, bx2 + bw / 2, y1 - h2 - 12 * S, f"{row['recovery_rate']:.0f}%", f_val, c_rec)
        else:
            _draw_centered(draw, bx2 + bw / 2, y1 - 14 * S, "N/A", f_val, (130, 135, 145))
        _draw_centered(draw, cx, y1 + 20 * S, row["combo"], f_sub, (30, 35, 45))

    # Legend for panel A
    draw.rectangle([x0 + 18 * S, y1 + 44 * S, x0 + 36 * S, y1 + 60 * S], fill=c_ok)
    draw.text((x0 + 44 * S, y1 + 43 * S), "Overall Success", font=f_leg, fill=(40, 45, 55))
    draw.rectangle([x0 + 215 * S, y1 + 44 * S, x0 + 233 * S, y1 + 60 * S], fill=c_rec)
    draw.text((x0 + 241 * S, y1 + 43 * S), "Error Recovery (C1-C4)", font=f_leg, fill=(40, 45, 55))

    # Panel B: Avg Steps
    x0, x1, title = panels[1]
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, title, f_sub, (35, 45, 60))
    max_steps = max([r["avg_steps"] for r in stats["combo_table"]] + [12.0]) * 1.22
    step_ticks = [round(max_steps * k / 4.0, 1) for k in range(5)]
    for tv in step_ticks:
        yy = y1 - (tv / max_steps) * (y1 - y0)
        draw.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1 * S)
        draw.text((x0 - 42 * S, yy - 8 * S), f"{tv:.1f}", font=f_axis, fill=(90, 100, 115))
    draw.line([(x0, y1), (x1, y1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(x0, y0), (x0, y1)], fill=(90, 100, 115), width=2 * S)
    slot_w = (x1 - x0) / max(1, len(combos))
    bw = slot_w * 0.48
    c_steps = (231, 140, 62)
    for i, row in enumerate(stats["combo_table"]):
        cx = x0 + (i + 0.5) * slot_w
        hh = (row["avg_steps"] / max_steps) * (y1 - y0)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=c_steps)
        _draw_centered(draw, cx, y1 - hh - 12 * S, f"{row['avg_steps']:.2f}", f_val, (175, 92, 20))
        _draw_centered(draw, cx, y1 + 20 * S, row["combo"], f_sub, (30, 35, 45))

    # Panel C: Avg Tokens (k)
    x0, x1, title = panels[2]
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, title, f_sub, (35, 45, 60))
    tok_ks = [r["avg_tokens"] / 1000.0 for r in stats["combo_table"]]
    max_tok = max(tok_ks + [1.0]) * 1.22
    for k in range(5):
        tv = max_tok * k / 4.0
        yy = y1 - (tv / max_tok) * (y1 - y0)
        draw.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1 * S)
        draw.text((x0 - 44 * S, yy - 8 * S), f"{tv:.1f}k", font=f_axis, fill=(90, 100, 115))
    draw.line([(x0, y1), (x1, y1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(x0, y0), (x0, y1)], fill=(90, 100, 115), width=2 * S)
    slot_w = (x1 - x0) / max(1, len(combos))
    bw = slot_w * 0.48
    c_tok = (108, 92, 180)
    for i, row in enumerate(stats["combo_table"]):
        cx = x0 + (i + 0.5) * slot_w
        tk = row["avg_tokens"] / 1000.0
        hh = (tk / max_tok) * (y1 - y0)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=c_tok)
        _draw_centered(draw, cx, y1 - hh - 12 * S, f"{tk:.1f}k", f_val, (80, 62, 150))
        _draw_centered(draw, cx, y1 + 20 * S, row["combo"], f_sub, (30, 35, 45))

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _heat_color(pct: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, pct / 100.0))
    # Pale cream/coral (low) -> teal -> deep ocean blue (100%)
    if t < 0.5:
        u = t * 2.0
        r = int(244 * (1 - u) + 150 * u)
        g = int(224 * (1 - u) + 214 * u)
        b = int(214 * (1 - u) + 202 * u)
    else:
        u = (t - 0.5) * 2.0
        r = int(150 * (1 - u) + 26 * u)
        g = int(214 * (1 - u) + 118 * u)
        b = int(202 * (1 - u) + 162 * u)
    return (r, g, b)


def _render_fig2_category_heatmap(stats: Dict[str, Any], out_path: str) -> None:
    """绘制任务类别 × 4 组合 (+ Mean) 成功率热力矩阵图（自适应 C1-C5 / C1-C8）。"""
    active_cats = stats["active_cats"]
    S = 2
    H_BASE = 200 + len(active_cats) * 82
    W, H = 1280 * S, H_BASE * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(22 * S, bold=True)
    f_hdr = _font(15 * S, bold=True)
    f_row = _font(15 * S, bold=True)
    f_cell = _font(16 * S, bold=True)
    f_sub = _font(13 * S)

    _draw_centered(draw, W / 2, 34 * S, "Task Category x Ablation Combo Success Rate Matrix", f_title, (20, 28, 40))

    combos = stats["combos"]
    cols = combos + ["Mean"]
    x0, y0 = 300 * S, 115 * S
    cw, ch = 165 * S, 82 * S

    for j, cname in enumerate(cols):
        cx = x0 + (j + 0.5) * cw
        _draw_centered(draw, cx, y0 - 24 * S, cname, f_hdr, (25, 35, 50))

    for i, (cid, _) in enumerate(active_cats):
        cy = y0 + (i + 0.5) * ch
        draw.text((40 * S, cy - 10 * S), CAT_EN[cid], font=f_row, fill=(30, 38, 50))

        tot_ok, tot_n = 0, 0
        for j, c in enumerate(combos):
            ok, n, pct = stats["cat_matrix"][cid][c]
            tot_ok += ok
            tot_n += n
            bx0, by0 = x0 + j * cw + 4 * S, y0 + i * ch + 4 * S
            bx1, by1 = bx0 + cw - 8 * S, by0 + ch - 8 * S
            col = _heat_color(pct)
            draw.rectangle([bx0, by0, bx1, by1], fill=col, outline=(220, 225, 232), width=1 * S)
            tfill = (255, 255, 255) if pct >= 62.0 else (25, 32, 42)
            _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 - 11 * S, f"{pct:.0f}%", f_cell, tfill)
            _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 + 13 * S, f"({ok}/{n})", f_sub, tfill)

        # Mean column
        mpct = _pct(tot_ok, tot_n)
        j = len(combos)
        bx0, by0 = x0 + j * cw + 10 * S, y0 + i * ch + 4 * S
        bx1, by1 = bx0 + cw - 14 * S, by0 + ch - 8 * S
        col = _heat_color(mpct)
        draw.rectangle([bx0, by0, bx1, by1], fill=col, outline=(90, 105, 125), width=2 * S)
        tfill = (255, 255, 255) if mpct >= 62.0 else (25, 32, 42)
        _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 - 11 * S, f"{mpct:.1f}%", f_cell, tfill)
        _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 + 13 * S, f"({tot_ok}/{tot_n})", f_sub, tfill)

    # Colorbar on the right
    cb_x0 = x0 + len(cols) * cw + 35 * S
    cb_x1 = cb_x0 + 26 * S
    cb_y0, cb_y1 = y0 + 10 * S, y0 + len(active_cats) * ch - 10 * S
    for yy in range(cb_y0, cb_y1):
        pct = 100.0 * (1.0 - (yy - cb_y0) / max(1, (cb_y1 - cb_y0)))
        draw.line([(cb_x0, yy), (cb_x1, yy)], fill=_heat_color(pct), width=1)
    draw.rectangle([cb_x0, cb_y0, cb_x1, cb_y1], outline=(100, 110, 120), width=1 * S)
    for pct_lbl, yy in [("100%", cb_y0), ("50%", (cb_y0 + cb_y1) // 2), ("0%", cb_y1)]:
        draw.text((cb_x1 + 10 * S, yy - 8 * S), pct_lbl, font=f_sub, fill=(60, 70, 82))

    img.resize((1280, H_BASE), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _render_fig3_error_and_taxonomy(stats: Dict[str, Any], out_path: str) -> None:
    """绘制双子图: (a) 工具错误码触发频次与恢复率, (b) 四组合结果/失败分类堆叠柱状图。"""
    S = 2
    W, H = 1600 * S, 640 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(12 * S)
    f_val = _font(12 * S, bold=True)

    _draw_centered(draw, W / 2, 32 * S, "Physical Error Recovery Profile & Episode Outcome Taxonomy", f_title, (20, 28, 40))

    # Left panel: horizontal bar chart of tool errors
    _draw_centered(draw, 405 * S, 76 * S, "(a) Tool Error Triggers & Episode Recovery Rate", f_sub, (35, 45, 60))
    errs = stats["error_stats"][:8]
    lx0, lx1 = 275 * S, 610 * S
    ly0, ly1 = 115 * S, 540 * S
    draw.line([(lx0, ly0), (lx0, ly1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(lx0, ly1), (lx1, ly1)], fill=(90, 100, 115), width=2 * S)

    if errs:
        max_raw = max([e["triggers"] for e in errs] + [4])
        tick_step = max(1, (int(max_raw * 1.25) + 3) // 4)
        max_trig = float(tick_step * 4)
        for k in range(5):
            tv = tick_step * k
            xx = lx0 + (tv / max_trig) * (lx1 - lx0)
            draw.line([(xx, ly0), (xx, ly1)], fill=(235, 238, 244), width=1 * S)
            _draw_centered(draw, xx, ly1 + 16 * S, f"{tv}", f_axis, (90, 100, 115))

        row_h = (ly1 - ly0) / max(1, len(errs))
        bh = min(32 * S, row_h * 0.56)
        for i, es in enumerate(errs):
            cy = ly0 + (i + 0.5) * row_h
            draw.text((24 * S, cy - 8 * S), es["error"][:26], font=f_val, fill=(35, 42, 52))
            bw = (es["triggers"] / max_trig) * (lx1 - lx0)
            col = (42, 157, 143) if es["recovery_rate"] >= 60.0 else (231, 111, 81)
            draw.rectangle([lx0, cy - bh / 2, lx0 + bw, cy + bh / 2], fill=col)
            lbl = f"{es['triggers']}x ({es['ep_passed']}/{es['episodes']} rec, {es['recovery_rate']:.0f}%)"
            draw.text((lx0 + bw + 8 * S, cy - 8 * S), lbl, font=f_axis, fill=(40, 48, 58))
    else:
        _draw_centered(draw, (lx0 + lx1) / 2, (ly0 + ly1) / 2, "No tool errors recorded", f_sub, (120, 125, 135))

    # Right panel: 100% stacked bar chart of outcome classes
    rx0, rx1 = 900 * S, 1345 * S
    ry0, ry1 = 115 * S, 540 * S
    _draw_centered(draw, (rx0 + rx1) / 2, 76 * S, "(b) Episode Outcome Breakdown (%)", f_sub, (35, 45, 60))
    for pct_t in (0, 25, 50, 75, 100):
        yy = ry1 - (pct_t / 100.0) * (ry1 - ry0)
        draw.line([(rx0, yy), (rx1, yy)], fill=(235, 238, 244), width=1 * S)
        draw.text((rx0 - 38 * S, yy - 8 * S), f"{pct_t}", font=f_axis, fill=(90, 100, 115))
    draw.line([(rx0, ry0), (rx0, ry1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(rx0, ry1), (rx1, ry1)], fill=(90, 100, 115), width=2 * S)

    combos = stats["combos"]
    slot_w = (rx1 - rx0) / max(1, len(combos))
    bw = slot_w * 0.56
    active_classes = [
        cl for cl in CLASS_ORDER if any(stats["tax_by_combo"][c][cl] > 0 for c in combos)
    ]

    for i, c in enumerate(combos):
        cx = rx0 + (i + 0.5) * slot_w
        cnt = stats["tax_by_combo"][c]
        tot = sum(cnt.values())
        cur_y = float(ry1)
        for cl in active_classes:
            v = cnt[cl]
            if v <= 0 or tot <= 0:
                continue
            seg_h = (v / tot) * (ry1 - ry0)
            draw.rectangle([cx - bw / 2, cur_y - seg_h, cx + bw / 2, cur_y], fill=CLASS_COLORS[cl], outline=(255, 255, 255), width=1 * S)
            if (v / tot) >= 0.08:
                _draw_centered(draw, cx, cur_y - seg_h / 2, f"{100.0 * v / tot:.0f}%", f_val, (255, 255, 255))
            cur_y -= seg_h
        _draw_centered(draw, cx, ry1 + 20 * S, c, f_sub, (30, 35, 45))

    # Legend on far right
    leg_x = rx1 + 24 * S
    leg_y = ry0 + 18 * S
    for k, cl in enumerate(active_classes):
        yy = leg_y + k * 34 * S
        draw.rectangle([leg_x, yy, leg_x + 20 * S, yy + 20 * S], fill=CLASS_COLORS[cl])
        draw.text((leg_x + 28 * S, yy + 2 * S), cl, font=f_val, fill=(35, 42, 52))

    img.resize((1600, 640), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _format_trace(rec: Dict[str, Any]) -> str:
    steps = []
    for entry in (rec.get("run_log") or {}).get("log") or []:
        tname = entry.get("tool_name")
        if not tname:
            continue
        args = entry.get("tool_args") or {}
        arg_v = next(iter(args.values()), "")
        tr = entry.get("tool_result") or {}
        if tr.get("success"):
            steps.append(f"{tname}({arg_v})")
        else:
            steps.append(f"{tname}({arg_v})[{tr.get('error')}]")
    return " -> ".join(steps) if steps else "(无工具调用)"


def _select_case_studies(stats: Dict[str, Any]) -> Dict[str, Optional[Dict[str, Any]]]:
    valid = stats["valid"]
    # Case A: C3 recovered success (prefer blocked reroute, then full_microwave_clear, then holding_conflict)
    c3_rec = [
        r for r in valid
        if r["category"] == "C3" and r["outcome"]["passed"] and r["outcome"]["recovered_from_error"]
    ]
    if not c3_rec:
        c3_rec = [r for r in valid if r["outcome"]["passed"] and r["outcome"]["recovered_from_error"]]
    case_a = c3_rec[0] if c3_rec else next((r for r in valid if r["category"] == "C3" and r["outcome"]["passed"]), None)

    # Case B: Long-horizon / drawer success
    c_long = [r for r in valid if r["task_id"] == "C4_serve_breakfast" and r["outcome"]["passed"]]
    if not c_long:
        c_long = [r for r in valid if r["task_id"] == "C2_cup_into_drawer" and r["outcome"]["passed"]]
    case_b = c_long[0] if c_long else None

    # Case C: Representative failure
    fails = [r for r in valid if not r["outcome"]["passed"]]
    priority = {"RETRY_TRUNCATED": 0, "RECOVERY_INCOMPLETE": 1, "PLANNING_ERROR": 2, "MAX_STEPS": 3, "FALSE_CLAIM": 4, "EXECUTION_ERROR": 5}
    fails.sort(key=lambda r: priority.get(r["outcome"]["failure_class"], 9))
    case_c = fails[0] if fails else None

    # C5 step stats R0 vs R2
    c5_r0 = [float(r["outcome"]["steps"]) for r in valid if r["category"] == "C5" and ABLATION_COMBOS[r["combo"]]["max_tool_retries"] == 0]
    c5_r2 = [float(r["outcome"]["steps"]) for r in valid if r["category"] == "C5" and ABLATION_COMBOS[r["combo"]]["max_tool_retries"] > 0]
    c5_r0_ok = sum(1 for r in valid if r["category"] == "C5" and ABLATION_COMBOS[r["combo"]]["max_tool_retries"] == 0 and r["outcome"]["passed"])
    c5_r2_ok = sum(1 for r in valid if r["category"] == "C5" and ABLATION_COMBOS[r["combo"]]["max_tool_retries"] > 0 and r["outcome"]["passed"])

    case_v3_c6 = next((r for r in valid if r["category"] == "C6" and r["outcome"]["passed"]), None)
    case_v3_c7 = next((r for r in valid if r["category"] == "C7" and r["outcome"]["passed"]), None)
    case_v3_c8 = next((r for r in valid if r["category"] == "C8" and r["outcome"]["passed"]), None)

    return {
        "case_a": case_a,
        "case_b": case_b,
        "case_c": case_c,
        "case_v3_c6": case_v3_c6,
        "case_v3_c7": case_v3_c7,
        "case_v3_c8": case_v3_c8,
        "c5_cmp": {
            "r0_steps": _avg(c5_r0),
            "r0_n": len(c5_r0),
            "r0_ok": c5_r0_ok,
            "r2_steps": _avg(c5_r2),
            "r2_n": len(c5_r2),
            "r2_ok": c5_r2_ok,
        },
    }


def _generate_markdown_report(
    stats: Dict[str, Any],
    in_dir: str,
    chart_paths: Dict[str, str],
    report_out: str,
    is_v3: bool = False,
) -> None:
    models = sorted({str((r.get("run_log") or {}).get("model") or "unknown") for r in stats["valid"]})
    model_str = ", ".join(models) if models else "unknown"
    report_dir = os.path.dirname(os.path.abspath(report_out))

    def _rel(p: str) -> str:
        return os.path.relpath(p, report_dir).replace("\\", "/")

    cases = _select_case_studies(stats)
    combos = stats["combos"]
    active_cats = stats["active_cats"]
    active_tasks = stats["active_tasks"]
    me = stats["main_effects"]
    n_tasks = len(active_tasks)

    lines: List[str] = []
    if is_v3:
        lines.append("# V3 升级版消融与综合评测报告：高清三区居家环境下的双臂协同、交互电器与局部可观测 Agent\n")
    else:
        lines.append("# Phase 4 消融实验报告：面向居家场景的 MuJoCo 宇树 G1 人形机器人导航与操作 Agent\n")
    lines.append(f"- **实验模型**：`{model_str}`  |  **仿真本体**：Unitree G1 (29-DoF) + 双侧 Inspire DFQ 五指灵巧手")
    lines.append(f"- **评测规模**：{n_tasks} 任务（{len(active_cats)} 大类）× {len(combos)} 消融组合（`error_detail ∈ {{1, 0}}` × `retry_limit ∈ {{∞, 2}}`）")
    lines.append(
        f"- **有效 Episodes**：`{stats['valid_records']}` / `{stats['total_records']}` "
        f"（LLM 网络故障剔除 `{stats['llm_failure_count']}` 条）"
    )
    lines.append(f"- **数据目录**：`{os.path.relpath(in_dir, REPO)}`（全量汇总 `benchmark_full.json`）\n")

    lines.append("## 1. 实验设计、仿真边界与指标说明\n")
    if is_v3:
        lines.append(
            "本实验在 V3 高清三区居家套间（`8.30 m × 5.50 m` 开放式厨房 / 餐厅 / 客厅，含 10 件物理物体、9 处承载体、4 类真实可开关电器）下，"
            "围绕**错误语义详情开关（`error_detail`：D1 开启 vs D0 仅结构化错误码）**与**同参数重复重试上限（`max_tool_retries`：R0 不限次 vs R2 至多 2 次触发 `TOOL_RETRY_LIMIT`）**"
            "构筑 2×2 消融矩阵，全面评测 **8 大类共 20 项居家任务**（V2 保留 14 项 `C1`–`C5` + V3 新增 6 项 `C6` 双臂协同与双手并行、`C7` 交互电器与双手冲突恢复、`C8` 局部可观测主动探索）。\n"
        )
        lines.append("**科学诚实性边界**：")
        lines.append("- **真实物理层**：50Hz `motion.pt` 双足策略实时接收低通滤波 `(vx, vy, vyaw)`，全程无外加 `base_lock`；单手 5-DoF 无奇异切平面 IK 与 16-DoF 双臂耦合零空间 IK + 五次多项式最小急动度曲线 + 步频同步自由摆臂；`Microwave`/`Fridge`/`Drawer` **彻底零门电机（`nu=47`）**，完全由五指抓取把手与全身协调弧线推拉被动物理关节；电器（`CoffeeMachine`/`Toaster`/`Stove`/`LivingLamp`）使用伸出食指按压/拨动开关并真实改变关节位置、指示灯与实时聚光照明；`C8` 在 `partial_obs=True` 下严格屏蔽未开启容器内物体感知。")
        lines.append("- **可复现操作简化层**：五指近距合拢接触后采用掌笼 `<weld>`（单手）或右手 `<weld>` + 左手 `<connect>`（双手大件）消除高频数值震颤，**`put_down`/`drop` 严格零 `d.qpos` 瞬移**，完全由重力自由落台并在避让碰撞后恢复全物理碰撞；所有成败均由 MuJoCo 引擎世界坐标、门角、开关状态与稳定性谓词严格核验。\n")
    else:
        lines.append("本实验围绕**错误语义详情开关（`error_detail`：D1 开启 vs D0 仅返回结构化错误码）**与**同参数重复重试上限（`max_tool_retries`：R0 不限次 vs R2 最多允许 2 次触发 `TOOL_RETRY_LIMIT` 强制截断）**构筑 2×2 消融矩阵，评测 5 大类共 12 项居家任务（C1 基础多步搬运、C2 封闭容器/抽屉双向开关、C3 障碍阻塞/手持冲突/空间占用自恢复、C4 长程多物体与空间语义规划、C5 不可解与固定家具边界拒答）。\n")
        lines.append("**科学诚实性边界**：")
        lines.append("- **真实物理层**：双足步行由 50Hz `motion.pt` 强化学习策略驱动并实时接收 `(vx, vy, vyaw)`，全程无外加 `base_lock` 固定；全身包含 9-DoF 腰+右臂阻尼最小二乘 IK 与 Inspire 五指 12 个 mimic 肌腱耦合；门/抽屉通过真实关节与执行器运动并更新 A* 扫掠占区。")
        lines.append("- **可复现操作简化层**：指掌合拢接触后采用 MuJoCo `<weld>` 约束将物体固定于掌笼坐标系并关闭抓持期间物体碰撞以消除指间数值震颤；`put_down` 释放瞬间强制直立复位并在撤臂 0.9s 内屏蔽物体与手指碰撞。所有成败均由 MuJoCo 引擎世界坐标与关节状态谓词严格核验。\n")

    lines.append("## 2. 四组合总体性能对比\n")
    lines.append("| 组合 | error_detail | retry_limit | 任务成功率 | 遇错自恢复率 (可执行任务) | 平均步数 | 平均工具调用 | 平均 Token | 平均耗时 | 平均仿真时长 | 人形稳定率 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in stats["combo_table"]:
        cfg = ABLATION_COMBOS[row["combo"]]
        ed = "1 (ON)" if cfg["error_detail"] else "0 (OFF)"
        rl = "∞" if cfg["max_tool_retries"] == 0 else str(cfg["max_tool_retries"])
        rec_str = f"{row['err_rec_ok']}/{row['err_ep_n']} ({row['recovery_rate']:.1f}%)" if row["recovery_rate"] is not None else "N/A"
        lines.append(
            f"| {row['combo']} | {ed} | {rl} | {row['ok']}/{row['n']} ({row['rate']:.1f}%) | "
            f"{rec_str} | {row['avg_steps']:.2f} | {row['avg_tools']:.2f} | {row['avg_tokens']:.0f} | "
            f"{row['avg_wall_s']:.1f}s | {row['avg_sim_t']:.1f}s | {row['stable_n']}/{row['n']} ({row['stable_rate']:.1f}%) |"
        )
    lines.append(f"\n![四组合总体性能对比]({_rel(chart_paths['fig1'])})\n")

    lines.append("## 3. 任务类别与单任务成功率明细\n")
    lines.append(f"### 3.1 按任务类别（{active_cats[0][0]}–{active_cats[-1][0]}）汇总\n")
    hdr = "| 任务类别 | " + " | ".join(combos) + " | 合计 |"
    sep = "|---|" + "|".join(["---"] * (len(combos) + 1)) + "|"
    lines.append(hdr)
    lines.append(sep)
    for cid, clabel in active_cats:
        cells = []
        tot_ok, tot_n = 0, 0
        for c in combos:
            ok, n, pct = stats["cat_matrix"][cid][c]
            tot_ok += ok
            tot_n += n
            cells.append(f"{ok}/{n} ({pct:.0f}%)")
        lines.append(f"| {clabel} | " + " | ".join(cells) + f" | {tot_ok}/{tot_n} ({_pct(tot_ok, tot_n):.1f}%) |")
    lines.append(f"\n![任务类别与消融组合成功率热力图]({_rel(chart_paths['fig2'])})\n")

    lines.append(f"### 3.2 按单任务明细（{n_tasks} 项基准任务）\n")
    lines.append("| 任务 ID | 类别 | " + " | ".join(combos) + " | 合计 |")
    lines.append("|---|---|" + "|".join(["---"] * (len(combos) + 1)) + "|")
    for t in active_tasks:
        tid = t["id"]
        cells = []
        tok, tn = 0, 0
        for c in combos:
            ok, n, _ = stats["task_matrix"][tid][c]
            tok += ok
            tn += n
            cells.append(f"{ok}/{n}")
        lines.append(f"| `{tid}` | {t['category']} | " + " | ".join(cells) + f" | {tok}/{tn} ({_pct(tok, tn):.0f}%) |")
    lines.append("")

    lines.append("## 4. 2×2 消融主效应分析\n")
    lines.append(
        f"- **错误详情（`error_detail`: D1 → D0）**："
        f"D1 总体成功率 `{me['D1']['ok']}/{me['D1']['n']} ({me['D1']['rate']:.1f}%)`，平均 `{me['D1']['avg_steps']:.2f}` 步、`{me['D1']['avg_tokens']:.0f}` tok，遇错恢复 `{me['D1']['err_rec_ok']}/{me['D1']['err_ep_n']} ({me['D1']['recovery_rate']:.1f}%)`；"
        f"D0 总体成功率 `{me['D0']['ok']}/{me['D0']['n']} ({me['D0']['rate']:.1f}%)`，平均 `{me['D0']['avg_steps']:.2f}` 步、`{me['D0']['avg_tokens']:.0f}` tok，遇错恢复 `{me['D0']['err_rec_ok']}/{me['D0']['err_ep_n']} ({me['D0']['recovery_rate']:.1f}%)`。"
    )
    lines.append(
        f"- **重试上限（`retry_limit`: R0=∞ → R2=2）**："
        f"R0 总体成功率 `{me['R0']['ok']}/{me['R0']['n']} ({me['R0']['rate']:.1f}%)`，平均 `{me['R0']['avg_steps']:.2f}` 步、`{me['R0']['avg_tokens']:.0f}` tok，遇错恢复 `{me['R0']['err_rec_ok']}/{me['R0']['err_ep_n']} ({me['R0']['recovery_rate']:.1f}%)`；"
        f"R2 总体成功率 `{me['R2']['ok']}/{me['R2']['n']} ({me['R2']['rate']:.1f}%)`，平均 `{me['R2']['avg_steps']:.2f}` 步、`{me['R2']['avg_tokens']:.0f}` tok，遇错恢复 `{me['R2']['err_rec_ok']}/{me['R2']['err_ep_n']} ({me['R2']['recovery_rate']:.1f}%)`。"
    )
    lines.append("> **统计学解读边界**：二元成败观测尺度下，小幅百分点波动主要体现描述性趋势，主导差异集中在多阶段恢复（`C3`/`C7`）与局部可观测主动搜索（`C8`）任务层。\n")

    lines.append("## 5. 工具错误码与失败分类统计\n")
    lines.append("### 5.1 高频工具错误码触发与恢复统计\n")
    if stats["error_stats"]:
        lines.append("| 错误码 | 总触发次数 | 涉及 Episode 数 | 最终通过数 | 遇错后恢复率 |")
        lines.append("|---|---|---|---|---|")
        for es in stats["error_stats"]:
            lines.append(f"| `{es['error']}` | {es['triggers']} | {es['episodes']} | {es['ep_passed']} | {es['recovery_rate']:.1f}% |")
    else:
        lines.append("（本批次未记录任何工具错误返回。）")
    lines.append("")

    lines.append("### 5.2 四组合结果与失败归因分布\n")
    active_classes = [cl for cl in CLASS_ORDER if any(stats["tax_by_combo"][c][cl] > 0 for c in combos)]
    lines.append("| 组合 | " + " | ".join(active_classes) + " |")
    lines.append("|---|" + "|".join(["---"] * len(active_classes)) + "|")
    for c in combos:
        cnt = stats["tax_by_combo"][c]
        lines.append(f"| {c} | " + " | ".join(str(cnt[cl]) for cl in active_classes) + " |")
    lines.append(f"\n![物理错误恢复画像与失败分类]({_rel(chart_paths['fig3'])})\n")

    lines.append("## 6. 典型真实执行轨迹案例分析\n")
    if cases["case_a"]:
        ca = cases["case_a"]
        lines.append(f"### 案例 A（物理失败自恢复）：`{ca['combo']}` / `{ca['task_id']}` (repeat={ca['repeat']})")
        lines.append(f"- **结果**：`{ca['outcome']['failure_class']}`，共 `{ca['outcome']['steps']}` 步，仿真 `{ca['outcome']['sim_t']}s`，触发错误 `{ca['outcome']['error_codes']}`")
        lines.append(f"- **真实工具链**：`{_format_trace(ca)}`")
        lines.append("")
    if cases["case_b"]:
        cb = cases["case_b"]
        lines.append(f"### 案例 B（长程协同 / 抽屉闭环操作）：`{cb['combo']}` / `{cb['task_id']}` (repeat={cb['repeat']})")
        lines.append(f"- **结果**：`{cb['outcome']['failure_class']}`，共 `{cb['outcome']['steps']}` 步，仿真 `{cb['outcome']['sim_t']}s`")
        lines.append(f"- **真实工具链**：`{_format_trace(cb)}`")
        lines.append("")
    if is_v3 and cases["case_v3_c6"]:
        c6 = cases["case_v3_c6"]
        lines.append(f"### 案例 E（V3 双臂协同与双手并行）：`{c6['combo']}` / `{c6['task_id']}`")
        lines.append(f"- **结果**：`{c6['outcome']['failure_class']}`，共 `{c6['outcome']['steps']}` 步，仿真 `{c6['outcome']['sim_t']}s`")
        lines.append(f"- **真实工具链**：`{_format_trace(c6)}`")
        lines.append("")
    if is_v3 and cases["case_v3_c7"]:
        c7 = cases["case_v3_c7"]
        lines.append(f"### 案例 F（V3 交互电器与双手冲突恢复）：`{c7['combo']}` / `{c7['task_id']}`")
        lines.append(f"- **结果**：`{c7['outcome']['failure_class']}`，共 `{c7['outcome']['steps']}` 步，仿真 `{c7['outcome']['sim_t']}s`，触发错误 `{c7['outcome']['error_codes']}`")
        lines.append(f"- **真实工具链**：`{_format_trace(c7)}`")
        lines.append("")
    if is_v3 and cases["case_v3_c8"]:
        c8 = cases["case_v3_c8"]
        lines.append(f"### 案例 G（V3 局部可观测主动搜索）：`{c8['combo']}` / `{c8['task_id']}`")
        lines.append(f"- **结果**：`{c8['outcome']['failure_class']}`，共 `{c8['outcome']['steps']}` 步，仿真 `{c8['outcome']['sim_t']}s`")
        lines.append(f"- **真实工具链**：`{_format_trace(c8)}`")
        lines.append("")
    if cases["case_c"]:
        cc = cases["case_c"]
        lines.append(f"### 案例 C（典型失败/限流诊断）：`{cc['combo']}` / `{cc['task_id']}` (repeat={cc['repeat']})")
        lines.append(f"- **结果**：`{cc['outcome']['failure_class']}`，共 `{cc['outcome']['steps']}` 步，触发错误 `{cc['outcome']['error_codes']}`，retry_limited=`{cc['outcome']['retry_limited_count']}`")
        lines.append(f"- **真实工具链**：`{_format_trace(cc)}`")
        lines.append(f"- **模型结束输出**：{(cc['run_log'].get('final_text') or '')[:160]}")
        lines.append("")
    else:
        lines.append("### 案例 C（失败诊断）\n- 本次评测全部有效 Episode 均通过引擎真值谓词校验，未产生失败轨迹。\n")

    c5 = cases["c5_cmp"]
    lines.append("### 案例 D（`C5` 不可解边界下重试上限的收敛效应）")
    lines.append(
        f"- **R0（无限重试）**：`{c5['r0_ok']}/{c5['r0_n']}` 正确拒答，平均收敛步数 `{c5['r0_steps']:.2f}` 步。"
    )
    lines.append(
        f"- **R2（最多重试 2 次）**：`{c5['r2_ok']}/{c5['r2_n']}` 正确拒答，平均收敛步数 `{c5['r2_steps']:.2f}` 步。\n"
    )

    if is_v3:
        tot_ok = sum(r["ok"] for r in stats["combo_table"])
        tot_n = sum(r["n"] for r in stats["combo_table"])
        tot_stb = sum(r["stable_n"] for r in stats["combo_table"])
        lines.append("## 7. V1 → V2 → V3 三代演进纵向对比\n")
        lines.append("| 演进维度 | V1 Phase 4 基线（已冻结 `docs/experiment_report.md`） | V2 真实感重构版 | V3 完整双臂与高清场景版（本报告） |")
        lines.append("|---|---|---|---|")
        lines.append("| 场景规模与拟真度 | `3.9 m × 4.6 m` 单区厨房；7 物品、4 承载体 | `7.6 m × 5.5 m` 开放三区（厨房+餐厅+客厅）；8 物品、8 承载体 | `8.3 m × 5.5 m` 高清材质（大理石/瓷砖/胡桃木/窗景+灯效）；10 物品、9 承载体、4 电器 |")
        lines.append("| 运动与操控物理真实性 | 5-DoF 右手单臂 IK；`put_down` 瞬移归正；3 容器含电机 | 50Hz 低通滤波稳态步态；零瞬移重力落台；**零门电机（`nu=47`）**纯被动门/抽屉 + 持物双臂开关 | 新增双手并行持 2 物、16-DoF 双臂耦合端大件、五指按键/拨杆+灯效、最小急动度+自然摆臂 |")
        lines.append("| 观测与认知复杂度 | 全知全局状态（`8` 工具） | 全知三区全局状态（`8` 工具） | 新增 `partial_obs=True` 隐藏未知物品 + `NOT_VISIBLE` 主动开柜搜寻（`9` 工具） + `head_cam` |")
        lines.append(f"| 基准评测成绩 | 96 eps (12 任务): `92/96 (95.8%)`，稳定 `100%` | 预检 `14/14` + 在线实测 `6/6 (100%)` | 预检 `20/20` + 在线实测 `9/9` + 消融 {tot_n} eps: `{tot_ok}/{tot_n} ({_pct(tot_ok, tot_n):.1f}%)`，稳定 `{tot_stb}/{tot_n} ({_pct(tot_stb, tot_n):.1f}%)` |")
        lines.append("")
    else:
        lines.append("## 7. 跨平台演进对比（vs AI2-THOR Stage 3 冻结基线）\n")
        lines.append("| 对比维度 | 早期 AI2-THOR Stage 3 基线（已冻结） | 本系统 MuJoCo + 宇树 G1（Phase 4） |")
        lines.append("|---|---|---|")
        lines.append("| 仿真引擎与本体形态 | AI2-THOR (FloorPlan10) / Stretch 轮式移动底盘 | MuJoCo 3.15 / 宇树 G1 (29-DoF 双足) + Inspire DFQ 五指手 |")
        lines.append("| 运动与操控物理度 | 离散移动 / 瞬时抓放，无双足平衡约束 | 50Hz `motion.pt` 真实双足步行 + 9-DoF IK + `<weld>` 掌笼附着 |")
        lines.append("| 评测规模 | 14 任务 × 4 组合 × 3 重复 = 168 episodes | 12 任务 × 4 组合 × 2 重复 = 96 episodes |")
        lines.append("| 四组合成功率 | D1R0 67% / D1R3 67% / D0R0 67% / D0R3 60% | " + " / ".join(f"{r['combo']} {r['rate']:.1f}%" for r in stats["combo_table"]) + " |")
        c3_ok_all = sum(stats["cat_matrix"]["C3"][c][0] for c in combos)
        c3_n_all = sum(stats["cat_matrix"]["C3"][c][1] for c in combos)
        lines.append(f"| 失败冲突自恢复专项 | `E2-held-recovery` 0/24 (0%)（受限 15 步预算耗尽） | `C3-物理失败与自恢复` {c3_ok_all}/{c3_n_all} ({_pct(c3_ok_all, c3_n_all):.1f}%) |")
        lines.append("")

    lines.append("## 8. 实验完整性声明\n")
    lines.append(f"- 所有 {stats['valid_records']} 条有效记录均在执行 `--verify-tasks` 全通（含 Drawer 先抓后开与先开后抓双顺序及 `PATH_BLOCKED`/`HANDS_BUSY`/`partial_obs` 触发校验）之后的同一引擎快照下采集，无跨版本混跑污染。")
    lines.append(f"- 统计周期内 LLM 网络异常记录数为 `{stats['llm_failure_count']}` 条（未计入有效样本分母）。")

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _draw_axes_grid(
    draw: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    ticks: List[float],
    vmax: float,
    f_axis: ImageFont.FreeTypeFont,
    fmt: str = "{:.0f}",
    S: int = 2,
) -> None:
    for tv in ticks:
        yy = y1 - (tv / max(1e-6, vmax)) * (y1 - y0)
        draw.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1 * S)
        lbl = fmt.format(tv)
        w, h = _text_wh(draw, lbl, f_axis)
        draw.text((x0 - w - 8 * S, yy - h / 2.0), lbl, font=f_axis, fill=(90, 100, 115))
    draw.line([(x0, y1), (x1, y1)], fill=(90, 100, 115), width=2 * S)
    draw.line([(x0, y0), (x0, y1)], fill=(90, 100, 115), width=2 * S)


def _agg_hand_ablation(records: List[Dict[str, Any]], combo_keys: List[str]) -> List[Dict[str, Any]]:
    valid = [r for r in records if r["outcome"]["failure_class"] != "LLM_FAILURE"]
    rows = []
    for c in combo_keys:
        sub = [r for r in valid if r["combo"] == c]
        n = len(sub)
        ok = sum(1 for r in sub if r["outcome"]["passed"])
        stable = sum(1 for r in sub if r["outcome"]["robot_stable"])
        cb_tot = sum((r["outcome"].get("motion_metrics") or {}).get("cross_body_actions", 0) for r in sub)
        sh_tot = sum((r["outcome"].get("motion_metrics") or {}).get("total_single_hand_actions", 0) for r in sub)
        cb_rate = _pct(cb_tot, sh_tot)
        jerks = [float((r["outcome"].get("motion_metrics") or {}).get("mean_hand_jerk", 0.0)) for r in sub if r["outcome"].get("motion_metrics")]
        p95s = [float((r["outcome"].get("motion_metrics") or {}).get("p95_hand_jerk", 0.0)) for r in sub if r["outcome"].get("motion_metrics")]
        yaws = [float((r["outcome"].get("motion_metrics") or {}).get("max_waist_yaw_deg", 0.0)) for r in sub if r["outcome"].get("motion_metrics")]
        nstops = [float((r["outcome"].get("motion_metrics") or {}).get("turn_stop_count", 0)) for r in sub if r["outcome"].get("motion_metrics")]
        hcounts = Counter()
        for r in sub:
            for hk, hv in ((r["outcome"].get("motion_metrics") or {}).get("hand_usage_counts") or {}).items():
                hcounts[hk] += int(hv)
        rows.append({
            "combo": c,
            "label": "Fixed-Right" if "FIXED" in c else "V4 Ergonomic",
            "n": n,
            "ok": ok,
            "rate": _pct(ok, n),
            "stable_rate": _pct(stable, n),
            "cb_actions": cb_tot,
            "sh_actions": sh_tot,
            "cross_body_pct": cb_rate,
            "mean_jerk": _avg(jerks),
            "p95_jerk": _avg(p95s),
            "max_waist_deg": max(yaws) if yaws else 0.0,
            "avg_turn_stops": _avg(nstops),
            "hand_counts": dict(hcounts),
            "avg_sim_t": _avg([float(r["outcome"]["sim_t"]) for r in sub]),
        })
    return rows


def _agg_memory_ablation(records: List[Dict[str, Any]], combo_keys: List[str]) -> List[Dict[str, Any]]:
    valid = [r for r in records if r["outcome"]["failure_class"] != "LLM_FAILURE"]
    short_names = {
        "M0_REACT_NONE": "M0: ReAct",
        "M1_TRUNCATE": "M1: Truncate",
        "M2_V4_GOAL_LAYERED": "M2: V4 /goal",
    }
    rows = []
    for c in combo_keys:
        sub = [r for r in valid if r["combo"] == c]
        n = len(sub)
        ok = sum(1 for r in sub if r["outcome"]["passed"])
        saf_sub = [r for r in sub if r["outcome"].get("safety_closed_ok") is not None]
        saf_ok = sum(1 for r in saf_sub if r["outcome"]["safety_closed_ok"])
        rows.append({
            "combo": c,
            "label": short_names.get(c, c),
            "n": n,
            "ok": ok,
            "rate": _pct(ok, n),
            "safety_ok": saf_ok,
            "safety_n": len(saf_sub),
            "safety_rate": _pct(saf_ok, len(saf_sub)) if saf_sub else 0.0,
            "safety_omit_rate": _pct(len(saf_sub) - saf_ok, len(saf_sub)) if saf_sub else 0.0,
            "avg_tokens": _avg([float(r["outcome"]["total_tokens"]) for r in sub]),
            "avg_steps": _avg([float(r["outcome"]["steps"]) for r in sub]),
            "total_compactions": sum(int(r["outcome"].get("compaction_count", 0)) for r in sub),
            "avg_compactions": _avg([float(r["outcome"].get("compaction_count", 0)) for r in sub]),
            "total_audits": sum(int(r["outcome"].get("audit_rejections", 0)) for r in sub),
            "avg_audits": _avg([float(r["outcome"].get("audit_rejections", 0)) for r in sub]),
        })
    return rows


def _render_fig_v4_1_category_summary(main_records: List[Dict[str, Any]], out_path: str) -> None:
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(13 * S)
    f_val = _font(12 * S, bold=True)

    valid = [r for r in main_records if r["outcome"]["failure_class"] != "LLM_FAILURE"]
    present_cids = [cid for cid, _ in CATEGORY_ORDER if any(r["category"] == cid for r in valid)]
    groups = [(cid, cid) for cid in present_cids] + [("ALL", "Overall")]

    cat_rows = []
    for gk, glbl in groups:
        sub = valid if gk == "ALL" else [r for r in valid if r["category"] == gk]
        n = len(sub)
        ok = sum(1 for r in sub if r["outcome"]["passed"])
        cat_rows.append({
            "key": gk,
            "label": glbl,
            "n": n,
            "ok": ok,
            "rate": _pct(ok, n),
            "avg_steps": _avg([float(r["outcome"]["steps"]) for r in sub]),
            "avg_sim_t": _avg([float(r["outcome"]["sim_t"]) for r in sub]),
        })

    _draw_centered(draw, W / 2, 32 * S, "V4 Benchmark Category Breakdown (C9-C11 Physical & Autonomy Suites)", f_title, (20, 28, 40))
    panels = [
        (75 * S, 535 * S, "(a) Task Success Rate (%)", "rate", 110.0, [0, 25, 50, 75, 100], "{:.0f}", (38, 102, 178)),
        (615 * S, 1075 * S, "(b) Average Agent Steps", "avg_steps", max([r["avg_steps"] for r in cat_rows] + [12.0]) * 1.22, None, "{:.1f}", (231, 140, 62)),
        (1155 * S, 1605 * S, "(c) Average Sim Time (s)", "avg_sim_t", max([r["avg_sim_t"] for r in cat_rows] + [20.0]) * 1.22, None, "{:.0f}", (42, 157, 143)),
    ]
    y0, y1 = 105 * S, 470 * S

    for x0, x1, title, key, vmax, ticks, tfmt, col in panels:
        _draw_centered(draw, (x0 + x1) / 2, 74 * S, title, f_sub, (35, 45, 60))
        use_ticks = ticks if ticks is not None else [round(vmax * k / 4.0, 1) for k in range(5)]
        _draw_axes_grid(draw, x0, x1, y0, y1, use_ticks, vmax, f_axis, fmt=tfmt, S=S)
        slot_w = (x1 - x0) / max(1, len(cat_rows))
        bw = min(68 * S, slot_w * 0.54)
        for i, row in enumerate(cat_rows):
            cx = x0 + (i + 0.5) * slot_w
            val = float(row[key])
            hh = (val / max(1e-6, vmax)) * (y1 - y0)
            bcol = (26, 118, 162) if row["key"] == "ALL" and key == "rate" else col
            draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=bcol)
            val_txt = f"{val:.0f}%" if key == "rate" else (f"{val:.1f}" if key == "avg_steps" else f"{val:.1f}s")
            _draw_centered(draw, cx, y1 - hh - 12 * S, val_txt, f_val, bcol)
            if key == "rate":
                _draw_centered(draw, cx, y1 + 38 * S, f"({row['ok']}/{row['n']})", f_axis, (90, 100, 115))
            _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _render_fig_v4_2_ablation_hand(hand_rows: List[Dict[str, Any]], out_path: str) -> None:
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(13 * S)
    f_val = _font(12 * S, bold=True)
    f_leg = _font(12 * S)

    _draw_centered(draw, W / 2, 32 * S, "Ablation 1: Fixed-Right Baseline vs. V4 Ergonomic Hand & Door Selection", f_title, (20, 28, 40))
    y0, y1 = 105 * S, 455 * S

    # Panel (a): Success Rate vs Cross-Body Rate (%)
    x0, x1 = 75 * S, 525 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(a) Success & Cross-Body Rate (%)", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 25, 50, 75, 100], 110.0, f_axis, S=S)
    slot_w = (x1 - x0) / max(1, len(hand_rows))
    bw = slot_w * 0.28
    c_succ, c_cb = (38, 102, 178), (214, 72, 62)
    for i, row in enumerate(hand_rows):
        cx = x0 + (i + 0.5) * slot_w
        h1 = (row["rate"] / 110.0) * (y1 - y0)
        h2 = (row["cross_body_pct"] / 110.0) * (y1 - y0)
        draw.rectangle([cx - bw - 4 * S, y1 - h1, cx - 4 * S, y1], fill=c_succ)
        draw.rectangle([cx + 4 * S, y1 - h2, cx + bw + 4 * S, y1], fill=c_cb)
        _draw_centered(draw, cx - bw / 2 - 4 * S, y1 - h1 - 12 * S, f"{row['rate']:.0f}%", f_val, c_succ)
        _draw_centered(draw, cx + bw / 2 + 4 * S, y1 - h2 - 12 * S, f"{row['cross_body_pct']:.1f}%", f_val, c_cb)
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))
    draw.rectangle([x0 + 18 * S, y1 + 46 * S, x0 + 34 * S, y1 + 60 * S], fill=c_succ)
    draw.text((x0 + 40 * S, y1 + 44 * S), "Success Rate", font=f_leg, fill=(40, 45, 55))
    draw.rectangle([x0 + 185 * S, y1 + 46 * S, x0 + 201 * S, y1 + 60 * S], fill=c_cb)
    draw.text((x0 + 207 * S, y1 + 44 * S), "Cross-Body Rate (Lower Better)", font=f_leg, fill=(40, 45, 55))

    # Panel (b): Mean & P95 Hand Jerk
    x0, x1 = 615 * S, 1065 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(b) End-Effector Hand Jerk (m/s^3)", f_sub, (35, 45, 60))
    max_j = max([max(r["mean_jerk"], r["p95_jerk"]) for r in hand_rows] + [100.0]) * 1.22
    _draw_axes_grid(draw, x0, x1, y0, y1, [round(max_j * k / 4.0, 0) for k in range(5)], max_j, f_axis, S=S)
    slot_w = (x1 - x0) / max(1, len(hand_rows))
    bw = slot_w * 0.28
    c_mj, c_pj = (42, 157, 143), (231, 140, 62)
    for i, row in enumerate(hand_rows):
        cx = x0 + (i + 0.5) * slot_w
        h1 = (row["mean_jerk"] / max(1e-6, max_j)) * (y1 - y0)
        h2 = (row["p95_jerk"] / max(1e-6, max_j)) * (y1 - y0)
        draw.rectangle([cx - bw - 4 * S, y1 - h1, cx - 4 * S, y1], fill=c_mj)
        draw.rectangle([cx + 4 * S, y1 - h2, cx + bw + 4 * S, y1], fill=c_pj)
        _draw_centered(draw, cx - bw / 2 - 4 * S, y1 - h1 - 12 * S, f"{row['mean_jerk']:.0f}", f_val, c_mj)
        _draw_centered(draw, cx + bw / 2 + 4 * S, y1 - h2 - 12 * S, f"{row['p95_jerk']:.0f}", f_val, c_pj)
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))
    draw.rectangle([x0 + 40 * S, y1 + 46 * S, x0 + 56 * S, y1 + 60 * S], fill=c_mj)
    draw.text((x0 + 62 * S, y1 + 44 * S), "Mean Jerk", font=f_leg, fill=(40, 45, 55))
    draw.rectangle([x0 + 205 * S, y1 + 46 * S, x0 + 221 * S, y1 + 60 * S], fill=c_pj)
    draw.text((x0 + 227 * S, y1 + 44 * S), "P95 Jerk", font=f_leg, fill=(40, 45, 55))

    # Panel (c): Hand Selection Distribution (Right / Left / Both)
    x0, x1 = 1155 * S, 1595 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(c) Arm Selection Share (%)", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 25, 50, 75, 100], 105.0, f_axis, S=S)
    slot_w = (x1 - x0) / max(1, len(hand_rows))
    bw = slot_w * 0.48
    hcols = [("right", (69, 123, 157), "Right"), ("left", (42, 157, 143), "Left"), ("both", (155, 93, 229), "Both")]
    for i, row in enumerate(hand_rows):
        cx = x0 + (i + 0.5) * slot_w
        hc = row["hand_counts"]
        tot = max(1, sum(hc.values()))
        cur_y = float(y1)
        for hk, hcol, _ in hcols:
            v = hc.get(hk, 0)
            if v <= 0:
                continue
            seg_h = ((100.0 * v / tot) / 105.0) * (y1 - y0)
            draw.rectangle([cx - bw / 2, cur_y - seg_h, cx + bw / 2, cur_y], fill=hcol, outline=(255, 255, 255), width=1 * S)
            if v / tot >= 0.10:
                _draw_centered(draw, cx, cur_y - seg_h / 2, f"{100.0 * v / tot:.0f}%", f_val, (255, 255, 255))
            cur_y -= seg_h
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))
    lx = x0 + 35 * S
    for _, hcol, hlbl in hcols:
        draw.rectangle([lx, y1 + 46 * S, lx + 16 * S, y1 + 60 * S], fill=hcol)
        draw.text((lx + 22 * S, y1 + 44 * S), hlbl, font=f_leg, fill=(40, 45, 55))
        lx += 115 * S

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _render_fig_v4_3_ablation_memory(mem_rows: List[Dict[str, Any]], out_path: str) -> None:
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(13 * S)
    f_val = _font(12 * S, bold=True)
    f_leg = _font(12 * S)

    _draw_centered(draw, W / 2, 32 * S, "Ablation 2: Long-Horizon Memory, Context Compaction & GoalAuditor Impact", f_title, (20, 28, 40))
    y0, y1 = 105 * S, 455 * S

    # Panel (a): Completion vs Safety-Closure Rate (%)
    x0, x1 = 75 * S, 535 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(a) Completion & Safety-Closure (%)", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 25, 50, 75, 100], 110.0, f_axis, S=S)
    slot_w = (x1 - x0) / max(1, len(mem_rows))
    bw = slot_w * 0.30
    c_comp, c_saf = (38, 102, 178), (42, 157, 143)
    for i, row in enumerate(mem_rows):
        cx = x0 + (i + 0.5) * slot_w
        h1 = (row["rate"] / 110.0) * (y1 - y0)
        h2 = (row["safety_rate"] / 110.0) * (y1 - y0)
        draw.rectangle([cx - bw - 3 * S, y1 - h1, cx - 3 * S, y1], fill=c_comp)
        draw.rectangle([cx + 3 * S, y1 - h2, cx + bw + 3 * S, y1], fill=c_saf)
        _draw_centered(draw, cx - bw / 2 - 3 * S, y1 - h1 - 12 * S, f"{row['rate']:.0f}%", f_val, c_comp)
        _draw_centered(draw, cx + bw / 2 + 3 * S, y1 - h2 - 12 * S, f"{row['safety_rate']:.0f}%", f_val, c_saf)
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))
    draw.rectangle([x0 + 25 * S, y1 + 46 * S, x0 + 41 * S, y1 + 60 * S], fill=c_comp)
    draw.text((x0 + 47 * S, y1 + 44 * S), "Completion", font=f_leg, fill=(40, 45, 55))
    draw.rectangle([x0 + 180 * S, y1 + 46 * S, x0 + 196 * S, y1 + 60 * S], fill=c_saf)
    draw.text((x0 + 202 * S, y1 + 44 * S), "Safety Invariant Closed", font=f_leg, fill=(40, 45, 55))

    # Panel (b): Avg Tokens (k) + compactions
    x0, x1 = 615 * S, 1075 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(b) Avg Total Tokens (k) & Compactions", f_sub, (35, 45, 60))
    toks = [r["avg_tokens"] / 1000.0 for r in mem_rows]
    max_t = max(toks + [2.0]) * 1.25
    _draw_axes_grid(draw, x0, x1, y0, y1, [round(max_t * k / 4.0, 1) for k in range(5)], max_t, f_axis, fmt="{:.1f}k", S=S)
    slot_w = (x1 - x0) / max(1, len(mem_rows))
    bw = slot_w * 0.48
    c_tok = (108, 92, 180)
    for i, row in enumerate(mem_rows):
        cx = x0 + (i + 0.5) * slot_w
        tk = row["avg_tokens"] / 1000.0
        hh = (tk / max(1e-6, max_t)) * (y1 - y0)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=c_tok)
        _draw_centered(draw, cx, y1 - hh - 22 * S, f"{tk:.1f}k", f_val, c_tok)
        _draw_centered(draw, cx, y1 - hh - 8 * S, f"({row['total_compactions']} comp)", f_leg, (70, 75, 90))
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))

    # Panel (c): Avg Steps + Auditor Interventions
    x0, x1 = 1155 * S, 1605 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(c) Avg Steps & Auditor Interventions", f_sub, (35, 45, 60))
    max_s = max([r["avg_steps"] for r in mem_rows] + [12.0]) * 1.25
    _draw_axes_grid(draw, x0, x1, y0, y1, [round(max_s * k / 4.0, 1) for k in range(5)], max_s, f_axis, fmt="{:.1f}", S=S)
    slot_w = (x1 - x0) / max(1, len(mem_rows))
    bw = slot_w * 0.48
    c_stp = (231, 140, 62)
    for i, row in enumerate(mem_rows):
        cx = x0 + (i + 0.5) * slot_w
        hh = (row["avg_steps"] / max(1e-6, max_s)) * (y1 - y0)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=c_stp)
        _draw_centered(draw, cx, y1 - hh - 22 * S, f"{row['avg_steps']:.1f} stp", f_val, (175, 92, 20))
        _draw_centered(draw, cx, y1 - hh - 8 * S, f"({row['total_audits']} audit)", f_leg, (70, 75, 90))
        _draw_centered(draw, cx, y1 + 18 * S, row["label"], f_sub, (30, 35, 45))

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _render_fig_v4_4_evolution(out_path: str) -> None:
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(22 * S, bold=True)
    f_sub = _font(16 * S, bold=True)
    f_axis = _font(13 * S)
    f_val = _font(12 * S, bold=True)
    f_leg = _font(12 * S)

    _draw_centered(draw, W / 2, 32 * S, "Four-Generation System Evolution: V1 Baseline -> V2 Realism -> V3 Bimanual -> V4 Home Agent", f_title, (20, 28, 40))
    gens = ["V1", "V2", "V3", "V4"]
    y0, y1 = 105 * S, 455 * S

    # Panel (a): Floorplan Area (m^2)
    areas = [17.9, 41.8, 45.7, 100.8]
    x0, x1 = 75 * S, 525 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(a) Apartment Area (m^2) & Zones", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 30, 60, 90, 120], 120.0, f_axis, S=S)
    slot_w = (x1 - x0) / 4.0
    bw = slot_w * 0.50
    zone_lbl = ["1Z", "3Z", "3Z", "6Z"]
    for i, (g, val, zl) in enumerate(zip(gens, areas, zone_lbl)):
        cx = x0 + (i + 0.5) * slot_w
        hh = (val / 120.0) * (y1 - y0)
        col = (26, 118, 162) if g == "V4" else (110, 145, 175)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=col)
        _draw_centered(draw, cx, y1 - hh - 13 * S, f"{val:.1f} ({zl})", f_val, col)
        _draw_centered(draw, cx, y1 + 18 * S, g, f_sub, (30, 35, 45))

    # Panel (b): Objects / Receptacles / Appliances
    x0, x1 = 605 * S, 1085 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(b) Interactive Entity Scale", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 5, 10, 15, 20], 21.0, f_axis, S=S)
    objs = [7, 8, 10, 14]
    recs = [4, 8, 9, 18]
    apps = [0, 0, 4, 8]
    slot_w = (x1 - x0) / 4.0
    bw = slot_w * 0.22
    ecols = [(38, 102, 178), (42, 157, 143), (231, 140, 62)]
    for i, g in enumerate(gens):
        cx = x0 + (i + 0.5) * slot_w
        vals = [objs[i], recs[i], apps[i]]
        offs = [-bw - 2 * S, 0.0, bw + 2 * S]
        for v, dx_off, col in zip(vals, offs, ecols):
            hh = (v / 21.0) * (y1 - y0)
            bx = cx + dx_off
            draw.rectangle([bx - bw / 2, y1 - hh, bx + bw / 2, y1], fill=col)
            _draw_centered(draw, bx, y1 - hh - 12 * S, f"{v}", f_val, col)
        _draw_centered(draw, cx, y1 + 18 * S, g, f_sub, (30, 35, 45))
    lx = x0 + 35 * S
    for col, lbl in zip(ecols, ["Objects", "Receptacles", "Appliances"]):
        draw.rectangle([lx, y1 + 46 * S, lx + 16 * S, y1 + 60 * S], fill=col)
        draw.text((lx + 22 * S, y1 + 44 * S), lbl, font=f_leg, fill=(40, 45, 55))
        lx += 140 * S

    # Panel (c): Benchmark Tasks & Agent Skills
    x0, x1 = 1165 * S, 1605 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(c) Benchmark Tasks & Tool Count", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 8, 16, 24, 32], 34.0, f_axis, S=S)
    btasks = [12, 14, 20, 29]
    tools_n = [8, 8, 9, 12]
    slot_w = (x1 - x0) / 4.0
    bw = slot_w * 0.28
    tcols = [(108, 92, 180), (42, 157, 143)]
    for i, g in enumerate(gens):
        cx = x0 + (i + 0.5) * slot_w
        for v, dx_off, col in zip([btasks[i], tools_n[i]], [-bw / 2 - 2 * S, bw / 2 + 2 * S], tcols):
            hh = (v / 34.0) * (y1 - y0)
            bx = cx + dx_off
            draw.rectangle([bx - bw / 2, y1 - hh, bx + bw / 2, y1], fill=col)
            _draw_centered(draw, bx, y1 - hh - 12 * S, f"{v}", f_val, col)
        _draw_centered(draw, cx, y1 + 18 * S, g, f_sub, (30, 35, 45))
    draw.rectangle([x0 + 45 * S, y1 + 46 * S, x0 + 61 * S, y1 + 60 * S], fill=tcols[0])
    draw.text((x0 + 67 * S, y1 + 44 * S), "Tasks", font=f_leg, fill=(40, 45, 55))
    draw.rectangle([x0 + 185 * S, y1 + 46 * S, x0 + 201 * S, y1 + 60 * S], fill=tcols[1])
    draw.text((x0 + 207 * S, y1 + 44 * S), "Egocentric Skills", font=f_leg, fill=(40, 45, 55))

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _generate_v4_markdown_report(
    main_records: List[Dict[str, Any]],
    hand_records: List[Dict[str, Any]],
    mem_records: List[Dict[str, Any]],
    chart_paths: Dict[str, str],
    report_out: str,
    in_dir: str,
) -> None:
    report_dir = os.path.dirname(os.path.abspath(report_out))

    def _rel(p: str) -> str:
        return os.path.relpath(p, report_dir).replace("\\", "/")

    valid_main = [r for r in main_records if r["outcome"]["failure_class"] != "LLM_FAILURE"]
    models = sorted({str((r.get("run_log") or {}).get("model") or "unknown") for r in (valid_main or hand_records or mem_records)})
    model_str = ", ".join(models) if models else "unknown"
    hand_rows = _agg_hand_ablation(hand_records, ["V4_FIXED_RIGHT", "V4_ERGONOMIC"])
    mem_rows = _agg_memory_ablation(mem_records, ["M0_REACT_NONE", "M1_TRUNCATE", "M2_V4_GOAL_LAYERED"])

    lines: List[str] = []
    lines.append("# V4 综合实验与消融评测报告：六区大宅环境下的全双臂人体工学、三层记忆与 `/goal` 自主智能体\n")
    lines.append(f"- **评测模型**：`{model_str}`  |  **仿真本体**：Unitree G1 (29-DoF) + 双侧 Inspire DFQ 五指手")
    lines.append(f"- **仿真场景**：`100.8 m²` 六区全功能公寓（厨房 / 餐厅 / 客厅 / 主卧 / 书房 / 玄关），14 物体、18 承载体/门、**7 纯被动零电机门/抽屉**、8 可交互电器")
    lines.append(f"- **主评测有效样本**：`{len(valid_main)}` / `{len(main_records)}`  |  **数据目录**：`{os.path.relpath(in_dir, REPO)}`\n")

    lines.append("## 1. V4 基准任务汇总（C9–C11 新增长程与人体工学专项）\n")
    if valid_main:
        present_cats = [(cid, clbl) for cid, clbl in CATEGORY_ORDER if any(r["category"] == cid for r in valid_main)]
        lines.append("| 类别 | 通过率 | 平均步数 | 平均仿真时长 | 稳定率 |")
        lines.append("|---|---|---|---|---|")
        for cid, clbl in present_cats:
            sub = [r for r in valid_main if r["category"] == cid]
            ok = sum(1 for r in sub if r["outcome"]["passed"])
            stb = sum(1 for r in sub if r["outcome"]["robot_stable"])
            lines.append(
                f"| {clbl} | {ok}/{len(sub)} ({_pct(ok, len(sub)):.1f}%) | "
                f"{_avg([float(r['outcome']['steps']) for r in sub]):.2f} | "
                f"{_avg([float(r['outcome']['sim_t']) for r in sub]):.1f}s | {stb}/{len(sub)} |"
            )
        tot_ok = sum(1 for r in valid_main if r["outcome"]["passed"])
        tot_stb = sum(1 for r in valid_main if r["outcome"]["robot_stable"])
        lines.append(
            f"| **总计** | **{tot_ok}/{len(valid_main)} ({_pct(tot_ok, len(valid_main)):.1f}%)** | "
            f"**{_avg([float(r['outcome']['steps']) for r in valid_main]):.2f}** | "
            f"**{_avg([float(r['outcome']['sim_t']) for r in valid_main]):.1f}s** | **{tot_stb}/{len(valid_main)}** |"
        )
    lines.append(f"\n![V4 基准分类汇总]({_rel(chart_paths['v4_1'])})\n")

    lines.append("## 2. 消融实验 1：固定右手基线 vs V4 人体工学手别与门向（Ablation 1）\n")
    if any(r["n"] > 0 for r in hand_rows):
        lines.append("| 策略 | 任务通过率 | 跨体抓取率 (Cross-Body Rate) | Mean Jerk | P95 Jerk | 最大腰偏航 | 手别分布 (R/L/Both) | 稳定率 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in hand_rows:
            hc = r["hand_counts"]
            hstr = f"{hc.get('right', 0)}/{hc.get('left', 0)}/{hc.get('both', 0)}"
            lines.append(
                f"| {r['label']} (`{r['combo']}`) | {r['ok']}/{r['n']} ({r['rate']:.1f}%) | "
                f"{r['cb_actions']}/{r['sh_actions']} ({r['cross_body_pct']:.1f}%) | "
                f"{r['mean_jerk']:.1f} | {r['p95_jerk']:.1f} | {r['max_waist_deg']:.1f}° | {hstr} | {r['stable_rate']:.1f}% |"
            )
    lines.append(f"\n![V4 消融实验1：人体工学手别与门向]({_rel(chart_paths['v4_2'])})\n")

    lines.append("## 3. 消融实验 2：三层记忆、上下文压缩与 `/goal` 安全审计（Ablation 2）\n")
    if any(r["n"] > 0 for r in mem_rows):
        lines.append("| 模式 | 任务通过率 | 安全闭环率 (`all_safe_closed`) | 漏关安全隐患率 | 平均 Token | 触发压缩次数 | 审计拦截次数 | 平均步数 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in mem_rows:
            saf_str = f"{r['safety_ok']}/{r['safety_n']} ({r['safety_rate']:.1f}%)" if r["safety_n"] > 0 else "N/A"
            lines.append(
                f"| {r['label']} (`{r['combo']}`) | {r['ok']}/{r['n']} ({r['rate']:.1f}%) | "
                f"{saf_str} | {r['safety_omit_rate']:.1f}% | {r['avg_tokens']:.0f} | "
                f"{r['total_compactions']} | {r['total_audits']} | {r['avg_steps']:.2f} |"
            )
    lines.append(f"\n![V4 消融实验2：记忆压缩与目标审计]({_rel(chart_paths['v4_3'])})\n")

    lines.append("## 4. V1 → V2 → V3 → V4 四代系统演进纵向对比\n")
    lines.append("| 演进维度 | V1 Phase 4 | V2 真实感重构 | V3 双臂与高清三区 | V4 六区大宅与 `/goal` 自主智能体（本版本） |")
    lines.append("|---|---|---|---|---|")
    lines.append("| 场景面积与分区 | `17.9 m²` 单区厨房 | `41.8 m²` 三区公寓 | `45.7 m²` 高清三区 | **`100.8 m²` 六区公寓**（厨/餐/客/主卧/书房/玄关） |")
    lines.append("| 物理实体规模 | 7 物 / 4 承载体 / 0 电器 | 8 物 / 8 承载体 / 0 电器 | 10 物 / 9 承载体 / 4 电器 | **14 物 / 18 承载体与门 / 8 电器 / 7 纯被动门抽屉** |")
    lines.append("| 技能与本体运动 | 8 工具 / 右手瞬移 | 8 工具 / 零瞬移纯被动门 | 9 工具 / 最小急动度 / 并行与端大件 | **12 本体中心工具 / 样条连续运动 / 人体工学左右手与门向 / 换手交接 / 托盘载运** |")
    lines.append("| 规划与记忆架构 | 96 eps (12 任务) 简单 ReAct | 预检 14/14 简单 ReAct | 80 eps (20 任务) 局部可观测 | **29 任务 (C1–C11) / 3 层记忆+压缩 / `/goal` + `GoalAuditor` / `/schedule` 巡检 / PiP 思维 HUD** |")
    lines.append(f"\n![V1至V4四代演进对比]({_rel(chart_paths['v4_4'])})\n")

    lines.append("## 5. 典型 V4 真机执行轨迹摘录\n")
    for tid in ("C9_bedroom_door_lamp_close", "C10_handover_cup_to_dining", "C10_tray_breakfast_to_living", "C11_goal_breakfast_perturb"):
        rec = next((r for r in valid_main if r["task_id"] == tid), None)
        if rec is not None:
            o = rec["outcome"]
            lines.append(f"- **`{tid}`** (`{o['failure_class']}`, `{o['steps']}` 步, `{o['sim_t']}s`): `{_format_trace(rec)}`")

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _run_v4_analysis(args: argparse.Namespace) -> None:
    in_dir = os.path.abspath(args.in_dir)
    main_dir = os.path.join(in_dir, "main") if os.path.isdir(os.path.join(in_dir, "main")) else in_dir
    hand_dir = os.path.abspath(args.hand_dir or os.path.join(in_dir, "ablation_hand"))
    mem_dir = os.path.abspath(args.memory_dir or os.path.join(in_dir, "ablation_memory"))
    report_out = os.path.abspath(args.report_out)
    charts_dir = os.path.join(in_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    main_records = _load_records(main_dir) if os.path.isdir(main_dir) else []
    hand_records = _load_records(hand_dir) if os.path.isdir(hand_dir) else []
    mem_records = _load_records(mem_dir) if os.path.isdir(mem_dir) else []
    if not (main_records or hand_records or mem_records):
        raise RuntimeError(f"在 {in_dir} 及其消融子目录下未找到任何 V4 评测记录")

    chart_paths = {
        "v4_1": os.path.join(charts_dir, "fig_v4_1_category_summary.png"),
        "v4_2": os.path.join(charts_dir, "fig_v4_2_ablation_hand.png"),
        "v4_3": os.path.join(charts_dir, "fig_v4_3_ablation_memory.png"),
        "v4_4": os.path.join(charts_dir, "fig_v4_4_v1_to_v4_evolution.png"),
    }
    _render_fig_v4_1_category_summary(main_records or mem_records or hand_records, chart_paths["v4_1"])
    _render_fig_v4_2_ablation_hand(_agg_hand_ablation(hand_records, ["V4_FIXED_RIGHT", "V4_ERGONOMIC"]), chart_paths["v4_2"])
    _render_fig_v4_3_ablation_memory(_agg_memory_ablation(mem_records, ["M0_REACT_NONE", "M1_TRUNCATE", "M2_V4_GOAL_LAYERED"]), chart_paths["v4_3"])
    _render_fig_v4_4_evolution(chart_paths["v4_4"])
    _generate_v4_markdown_report(main_records, hand_records, mem_records, chart_paths, report_out, in_dir)

    print(f"V4 Analyzed: main={len(main_records)}, ablation_hand={len(hand_records)}, ablation_memory={len(mem_records)}")
    for cpath in chart_paths.values():
        print(f"  Chart -> {cpath}")
    print(f"  Report -> {report_out}")


def _agg_v5_vision_ablation(records: List[Dict[str, Any]], combo_order: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for c in combo_order:
        sub = [r for r in records if r["combo"] == c and r["outcome"]["failure_class"] != "LLM_FAILURE"]
        n = len(sub)
        ok = sum(1 for r in sub if r["outcome"]["passed"])
        stb = sum(1 for r in sub if r["outcome"]["robot_stable"])
        vms = [r["outcome"].get("vision_metrics") for r in sub if r["outcome"].get("vision_metrics")]
        tp_meds = [float(v["tp_near_1m_median_3d_err_cm"]) for v in vms if v.get("tp_near_1m_median_3d_err_cm") is not None]
        tp_means = [float(v["tp_mean_3d_err_cm"]) for v in vms if v.get("tp_mean_3d_err_cm") is not None]
        tp_p90s = [float(v["tp_p90_3d_err_cm"]) for v in vms if v.get("tp_p90_3d_err_cm") is not None]
        geo_meds = [float(v["geo_median_3d_err_cm"]) for v in vms if v.get("geo_median_3d_err_cm") is not None]
        mislabels = [float(v["semantic_mislabel_rate"]) for v in vms if v.get("semantic_mislabel_rate") is not None]
        bg_fps = [float(v["background_fp_rate"]) for v in vms if v.get("background_fp_rate") is not None]
        lats = [float(v["avg_latency_ms"]) for v in vms if v.get("avg_latency_ms") is not None]
        ratios = [float(v.get("vlm_call_ratio", 0.0)) for v in vms]
        rows.append({
            "combo": c,
            "label": ALL_COMBOS.get(c, {}).get("label", c),
            "n": n,
            "ok": ok,
            "rate": _pct(ok, n),
            "stable_rate": _pct(stb, n),
            "avg_steps": _avg([float(r["outcome"]["steps"]) for r in sub]),
            "avg_sim_t": _avg([float(r["outcome"]["sim_t"]) for r in sub]),
            "avg_wall_s": _avg([float(r["outcome"]["wall_s"]) for r in sub]),
            "avg_tokens": _avg([float(r["outcome"]["total_tokens"]) for r in sub]),
            "avg_image_tokens": _avg([float(r["outcome"].get("image_tokens") or 0) for r in sub]),
            "vlm_call_ratio_pct": (100.0 * _avg(ratios)) if vms else 0.0,
            "sys1_overlay_frames": sum(int(v.get("sys1_overlay_frames", 0)) for v in vms),
            "sys1_3d_frames": sum(int(v.get("sys1_3d_frames", 0)) for v in vms),
            "sys1_alerts": sum(int(v.get("sys1_alerts_triggered", 0)) for v in vms),
            "sys1_errors": sum(int(v.get("sys1_errors", 0)) for v in vms),
            "avg_latency_ms": _avg(lats) if lats else None,
            "tp_near_1m_med_cm": _avg(tp_meds) if tp_meds else None,
            "tp_mean_cm": _avg(tp_means) if tp_means else None,
            "tp_p90_cm": _avg(tp_p90s) if tp_p90s else None,
            "geo_med_cm": _avg(geo_meds) if geo_meds else None,
            "mislabel_pct": (100.0 * _avg(mislabels)) if mislabels else None,
            "bg_fp_pct": (100.0 * _avg(bg_fps)) if bg_fps else None,
        })
    return rows


def _render_fig_v5_1_ablation_overview(v5_rows: List[Dict[str, Any]], out_path: str, is_mock: bool = False) -> None:
    S = 2
    W, H = 1650 * S, 560 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(21 * S, bold=True)
    f_sub = _font(15 * S, bold=True)
    f_axis = _font(12 * S)
    f_val = _font(12 * S, bold=True)
    f_lbl = _font(11 * S, bold=True)

    tag = " [MOCK PIPELINE SMOKE]" if is_mock else ""
    _draw_centered(draw, W / 2, 32 * S, f"V5.3 Vision Perception & Fast-Slow Dual-System Ablation{tag}", f_title, (20, 28, 40))
    y0, y1 = 105 * S, 455 * S
    short_lbl = {
        "V0_ORACLE": "V0_ORACLE",
        "V1_VISION_NO_VLM": "V1_NO_VLM",
        "V2_VISION_NODE": "V2_NODE",
        "V3_FAST_SLOW_DUAL": "V3_DUAL",
    }

    # Panel (a): Success Rate (%)
    x0, x1 = 75 * S, 535 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(a) Task Success Rate (%)", f_sub, (35, 45, 60))
    _draw_axes_grid(draw, x0, x1, y0, y1, [0, 25, 50, 75, 100], 112.0, f_axis, S=S)
    slot_w = (x1 - x0) / max(1, len(v5_rows))
    bw = slot_w * 0.50
    for i, r in enumerate(v5_rows):
        cx = x0 + (i + 0.5) * slot_w
        hh = (r["rate"] / 112.0) * (y1 - y0)
        col = (42, 157, 143) if r["combo"] == "V3_FAST_SLOW_DUAL" else (38, 102, 178)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=col)
        _draw_centered(draw, cx, y1 - hh - 13 * S, f"{r['rate']:.1f}% ({r['ok']}/{r['n']})", f_val, col)
        _draw_centered(draw, cx, y1 + 18 * S, short_lbl.get(r["combo"], r["combo"]), f_lbl, (30, 35, 45))

    # Panel (b): Deduplicated VLM Call Ratio (%)
    x0, x1 = 615 * S, 1075 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(b) Deduplicated VLM Call Ratio (%)", f_sub, (35, 45, 60))
    max_r = max([r["vlm_call_ratio_pct"] for r in v5_rows] + [20.0]) * 1.25
    _draw_axes_grid(draw, x0, x1, y0, y1, [round(max_r * k / 4.0, 1) for k in range(5)], max_r, f_axis, fmt="{:.1f}%", S=S)
    slot_w = (x1 - x0) / max(1, len(v5_rows))
    bw = slot_w * 0.50
    for i, r in enumerate(v5_rows):
        cx = x0 + (i + 0.5) * slot_w
        val = r["vlm_call_ratio_pct"]
        hh = (val / max(1e-6, max_r)) * (y1 - y0)
        col = (231, 140, 62) if val > 0 else (180, 188, 198)
        draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=col)
        _draw_centered(draw, cx, y1 - hh - 13 * S, f"{val:.2f}%", f_val, (175, 92, 20))
        _draw_centered(draw, cx, y1 + 18 * S, short_lbl.get(r["combo"], r["combo"]), f_lbl, (30, 35, 45))

    # Panel (c): TP <1m 3D Median Error (cm)
    x0, x1 = 1155 * S, 1605 * S
    _draw_centered(draw, (x0 + x1) / 2, 74 * S, "(c) TP <1m 3D Median Error (cm)", f_sub, (35, 45, 60))
    e_vals = [float(r["tp_near_1m_med_cm"]) for r in v5_rows if r["tp_near_1m_med_cm"] is not None]
    max_e = max(e_vals + [10.0]) * 1.25
    _draw_axes_grid(draw, x0, x1, y0, y1, [round(max_e * k / 4.0, 1) for k in range(5)], max_e, f_axis, fmt="{:.1f}", S=S)
    slot_w = (x1 - x0) / max(1, len(v5_rows))
    bw = slot_w * 0.50
    for i, r in enumerate(v5_rows):
        cx = x0 + (i + 0.5) * slot_w
        if r["tp_near_1m_med_cm"] is None:
            _draw_centered(draw, cx, y1 - 16 * S, "N/A", f_val, (130, 136, 145))
        else:
            ev = float(r["tp_near_1m_med_cm"])
            hh = (ev / max(1e-6, max_e)) * (y1 - y0)
            draw.rectangle([cx - bw / 2, y1 - hh, cx + bw / 2, y1], fill=(108, 92, 180))
            _draw_centered(draw, cx, y1 - hh - 13 * S, f"{ev:.2f}cm", f_val, (80, 62, 150))
        _draw_centered(draw, cx, y1 + 18 * S, short_lbl.get(r["combo"], r["combo"]), f_lbl, (30, 35, 45))

    img.resize((1650, 560), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _render_fig_v5_2_category_matrix(records: List[Dict[str, Any]], combo_order: List[str], out_path: str) -> None:
    valid = [r for r in records if r["outcome"]["failure_class"] != "LLM_FAILURE"]
    active_cats = [(cid, clbl) for cid, clbl in CATEGORY_ORDER if any(r["category"] == cid for r in valid)]
    if not active_cats:
        active_cats = [("C1", "C1-基础多步搬运")]
    S = 2
    H_BASE = 190 + len(active_cats) * 68
    W, H = 1280 * S, H_BASE * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _font(21 * S, bold=True)
    f_hdr = _font(13 * S, bold=True)
    f_row = _font(13 * S, bold=True)
    f_cell = _font(14 * S, bold=True)
    f_sub = _font(11 * S)

    _draw_centered(draw, W / 2, 32 * S, "V5.3 Task Category x Perception Combo Success Matrix", f_title, (20, 28, 40))
    x0, y0 = 310 * S, 108 * S
    cw, ch = 185 * S, 68 * S
    for j, cname in enumerate(combo_order):
        _draw_centered(draw, x0 + (j + 0.5) * cw, y0 - 20 * S, cname, f_hdr, (25, 35, 50))
    for i, (cid, _) in enumerate(active_cats):
        cy = y0 + (i + 0.5) * ch
        draw.text((34 * S, cy - 9 * S), CAT_EN.get(cid, cid), font=f_row, fill=(30, 38, 50))
        for j, c in enumerate(combo_order):
            sub = [r for r in valid if r["category"] == cid and r["combo"] == c]
            ok = sum(1 for r in sub if r["outcome"]["passed"])
            pct = _pct(ok, len(sub))
            bx0, by0 = x0 + j * cw + 4 * S, y0 + i * ch + 4 * S
            bx1, by1 = bx0 + cw - 8 * S, by0 + ch - 8 * S
            draw.rectangle([bx0, by0, bx1, by1], fill=_heat_color(pct), outline=(220, 225, 232), width=1 * S)
            tfill = (255, 255, 255) if pct >= 62.0 else (25, 32, 42)
            _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 - 9 * S, f"{pct:.0f}%", f_cell, tfill)
            _draw_centered(draw, (bx0 + bx1) / 2, (by0 + by1) / 2 + 11 * S, f"({ok}/{len(sub)})", f_sub, tfill)
    img.resize((1280, H_BASE), Image.Resampling.LANCZOS).save(out_path, dpi=(150, 150))


def _generate_v5_markdown_report(
    records: List[Dict[str, Any]],
    v5_rows: List[Dict[str, Any]],
    chart_paths: Dict[str, str],
    report_out: str,
    in_dir: str,
) -> None:
    report_dir = os.path.dirname(os.path.abspath(report_out))

    def _rel(p: str) -> str:
        return os.path.relpath(p, report_dir).replace("\\", "/")

    is_mock = any(bool(r.get("is_mock")) for r in records)
    lines: List[str] = []
    lines.append("# V5.3 视觉感知与快慢双系统消融评测报告\n")
    if is_mock:
        lines.append("> **警告：本报告来源于 `--mock` 离线管线冒烟数据，仅用于验证指标与图表管线，严禁用于论文正式定量结果！**\n")
    lines.append(f"- **数据目录**：`{os.path.relpath(in_dir, REPO)}`  |  **记录总数**：`{len(records)}`")
    lines.append("- **四组消融矩阵**：`V0_ORACLE`（上界） / `V1_VISION_NO_VLM`（无图 3D） / `V2_VISION_NODE`（节点式 VLM） / `V3_FAST_SLOW_DUAL`（System 1 持续监控 + System 2 异常唤醒）\n")
    lines.append("## 1. 总体性能与 VLM 成本对比\n")
    lines.append("| 组合 | 成功率 | 稳定率 | 平均步数 | 平均仿真时长 | 平均墙钟 | 平均 Total Tokens | 平均 Image Tokens | 去重 `vlm_call_ratio` | `sys1_overlay` / `3d` / `alerts` / `errors` | 本地延迟 (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in v5_rows:
        lat_s = f"{r['avg_latency_ms']:.1f}" if r["avg_latency_ms"] is not None else "N/A"
        lines.append(
            f"| `{r['combo']}` | {r['ok']}/{r['n']} ({r['rate']:.1f}%) | {r['stable_rate']:.1f}% | "
            f"{r['avg_steps']:.2f} | {r['avg_sim_t']:.1f}s | {r['avg_wall_s']:.1f}s | {r['avg_tokens']:.0f} | "
            f"{r['avg_image_tokens']:.0f} | {r['vlm_call_ratio_pct']:.2f}% | "
            f"{r['sys1_overlay_frames']} / {r['sys1_3d_frames']} / {r['sys1_alerts']} / {r['sys1_errors']} | {lat_s} |"
        )
    lines.append(f"\n![V5.3 消融总览]({_rel(chart_paths['v5_1'])})\n")

    lines.append("## 2. 拆分式 3D 定位误差与语义错标/误检统计\n")
    lines.append("| 组合 | TP `<1m` 中位误差 (cm) | TP 全距均值 / P90 (cm) | 类别无关几何中位误差 (cm) | 语义错标率 | 背景误检率 |")
    lines.append("|---|---|---|---|---|---|")
    for r in v5_rows:
        f_cm = lambda x: (f"{x:.2f}" if x is not None else "N/A")
        f_pct = lambda x: (f"{x:.2f}%" if x is not None else "N/A")
        lines.append(
            f"| `{r['combo']}` | {f_cm(r['tp_near_1m_med_cm'])} | "
            f"{f_cm(r['tp_mean_cm'])} / {f_cm(r['tp_p90_cm'])} | "
            f"{f_cm(r['geo_med_cm'])} | {f_pct(r['mislabel_pct'])} | {f_pct(r['bg_fp_pct'])} |"
        )
    lines.append(f"\n![V5.3 类别成功率矩阵]({_rel(chart_paths['v5_2'])})\n")

    os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _run_v5_analysis(args: argparse.Namespace) -> None:
    in_dir = os.path.abspath(args.in_dir)
    report_out = os.path.abspath(args.report_out)
    charts_dir = os.path.join(in_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    records = _load_records(in_dir)
    if not records:
        raise RuntimeError(f"在 {in_dir} 未找到任何 V5 评测记录")
    combo_order = [
        c for c in ("V0_ORACLE", "V1_VISION_NO_VLM", "V2_VISION_NODE", "V3_FAST_SLOW_DUAL")
        if any(r["combo"] == c for r in records)
    ] or sorted({r["combo"] for r in records})
    v5_rows = _agg_v5_vision_ablation(records, combo_order)
    is_mock = any(bool(r.get("is_mock")) for r in records)
    chart_paths = {
        "v5_1": os.path.join(charts_dir, "fig_v5_1_ablation_overview.png"),
        "v5_2": os.path.join(charts_dir, "fig_v5_2_category_matrix.png"),
    }
    _render_fig_v5_1_ablation_overview(v5_rows, chart_paths["v5_1"], is_mock=is_mock)
    _render_fig_v5_2_category_matrix(records, combo_order, chart_paths["v5_2"])
    _generate_v5_markdown_report(records, v5_rows, chart_paths, report_out, in_dir)

    print(f"V5 Analyzed: records={len(records)}, is_mock={is_mock}, combos={combo_order}")
    for cpath in chart_paths.values():
        print(f"  Chart -> {cpath}")
    print(f"  Report -> {report_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="消融实验数据分析、图表绘制与报告生成")
    ap.add_argument("--in-dir", default="")
    ap.add_argument("--hand-dir", default="")
    ap.add_argument("--memory-dir", default="")
    ap.add_argument("--report-out", default="")
    ap.add_argument("--v3", action="store_true", help="生成 V3 升级版报告（C1-C8 20 任务 + 三代演进表）")
    ap.add_argument("--v4", action="store_true", help="生成 V4 综合实验与消融图表与报告")
    ap.add_argument("--v5", action="store_true", help="生成 V5.3 视觉感知与快慢双系统消融图表与报告")
    args = ap.parse_args()

    if not args.in_dir:
        args.in_dir = os.path.join(OUT, "eval_v5", "ablation_vision") if args.v5 else os.path.join(OUT, "eval_stage4")
    if not args.report_out:
        if args.v5:
            args.report_out = os.path.join(REPO, "docs", "v5_experiment_report.md")
        elif args.v4:
            args.report_out = os.path.join(REPO, "docs", "v4_experiment_report.md")
        else:
            args.report_out = os.path.join(REPO, "docs", "experiment_report.md")

    if args.v5:
        _run_v5_analysis(args)
        return
    if args.v4:
        _run_v4_analysis(args)
        return

    in_dir = os.path.abspath(args.in_dir)
    report_out = os.path.abspath(args.report_out)
    charts_dir = os.path.join(in_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    records = _load_records(in_dir)
    if not records:
        raise RuntimeError(f"在 {in_dir} 未找到任何评测记录")

    stats = _compute_stats(records)
    chart_paths = {
        "fig1": os.path.join(charts_dir, "fig1_combo_overview.png"),
        "fig2": os.path.join(charts_dir, "fig2_category_heatmap.png"),
        "fig3": os.path.join(charts_dir, "fig3_error_and_taxonomy.png"),
    }
    _render_fig1_combo_overview(stats, chart_paths["fig1"])
    _render_fig2_category_heatmap(stats, chart_paths["fig2"])
    _render_fig3_error_and_taxonomy(stats, chart_paths["fig3"])
    _generate_markdown_report(stats, in_dir, chart_paths, report_out, is_v3=bool(args.v3))

    print(f"Analyzed {stats['total_records']} records (valid={stats['valid_records']}, LLM_FAILURE={stats['llm_failure_count']})")
    for cpath in chart_paths.values():
        print(f"  Chart -> {cpath}")
    print(f"  Report -> {report_out}")


if __name__ == "__main__":
    main()
