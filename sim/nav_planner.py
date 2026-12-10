#!/usr/bin/env python
"""sim/nav_planner.py — 2D 栅格 A* 避障路径规划与停靠位姿计算。"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


class GridPlanner:
    """基于居家场景 AABB 与动态障碍物/开门扫掠区的 2D 栅格 A* 规划器。"""

    def __init__(self, meta: Dict, resolution: float = 0.08, robot_radius: float = 0.26):
        self.meta = meta
        self.res = float(resolution)
        self.r = float(robot_radius)
        xmin, xmax, ymin, ymax = meta["room_bounds"]
        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.nx = int(math.ceil((self.xmax - self.xmin) / self.res))
        self.ny = int(math.ceil((self.ymax - self.ymin) / self.res))

        xs = self.xmin + (np.arange(self.nx) + 0.5) * self.res
        ys = self.ymin + (np.arange(self.ny) + 0.5) * self.res
        self._gx, self._gy = np.meshgrid(xs, ys, indexing="ij")

    def _mark_box(self, grid: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float, pad: float):
        mask = (
            (self._gx >= xmin - pad)
            & (self._gx <= xmax + pad)
            & (self._gy >= ymin - pad)
            & (self._gy <= ymax + pad)
        )
        grid[mask] = True

    def build_occupancy(
        self,
        obstacle_pos: Optional[np.ndarray] = None,
        fridge_open: bool = False,
        mw_open: bool = False,
        drawer_open: bool = False,
    ) -> np.ndarray:
        grid = np.zeros((self.nx, self.ny), dtype=bool)
        # 墙体与边界安全边距
        grid[self._gx < self.xmin + self.r] = True
        grid[self._gx > self.xmax - self.r] = True
        grid[self._gy < self.ymin + self.r] = True
        grid[self._gy > self.ymax - self.r] = True

        # 静态家具 AABB
        for rec_name in ("KitchenCounter", "DiningTable", "SideCabinet", "Fridge"):
            ax0, ax1, ay0, ay1, _, _ = self.meta["receptacles"][rec_name]["aabb"]
            self._mark_box(grid, ax0, ax1, ay0, ay1, self.r)

        # 动态障碍箱 ObstacleBox
        if obstacle_pos is not None:
            ox, oy, oz = float(obstacle_pos[0]), float(obstacle_pos[1]), float(obstacle_pos[2])
            if oz > 0.0 and self.xmin <= ox <= self.xmax and self.ymin <= oy <= self.ymax:
                hx, hy, _ = self.meta["obstacle_box"]["half_size"]
                self._mark_box(grid, ox - hx, ox + hx, oy - hy, oy + hy, self.r)

        # 开启容器门的扫掠占区
        if fridge_open:
            self._mark_box(grid, 2.36, 2.85, 1.00, 1.55, self.r * 0.75)
        if mw_open:
            self._mark_box(grid, 0.35, 0.60, 1.22, 1.56, self.r * 0.65)
        if drawer_open:
            self._mark_box(grid, -1.62, -1.32, -0.24, 0.24, self.r * 0.65)

        return grid

    def _world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(math.floor((x - self.xmin) / self.res), 0, self.nx - 1))
        iy = int(np.clip(math.floor((y - self.ymin) / self.res), 0, self.ny - 1))
        return ix, iy

    def _cell_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return (self.xmin + (ix + 0.5) * self.res, self.ymin + (iy + 0.5) * self.res)

    def _nearest_free_cell(self, grid: np.ndarray, ix: int, iy: int, max_dist_m: float = 0.25) -> Optional[Tuple[int, int]]:
        if not grid[ix, iy]:
            return (ix, iy)
        r_cells = int(math.ceil(max_dist_m / self.res))
        best = None
        best_d2 = 1e9
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and not grid[nx, ny]:
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2 and d2 * (self.res ** 2) <= max_dist_m ** 2 + 1e-6:
                        best_d2 = d2
                        best = (nx, ny)
        return best

    def _line_of_sight(self, grid: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float]) -> bool:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(2, int(math.ceil(dist / (self.res * 0.4))))
        for k in range(steps + 1):
            t = k / steps
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            cx, cy = self._world_to_cell(x, y)
            if grid[cx, cy]:
                return False
        return True

    def plan(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        obstacle_pos: Optional[np.ndarray] = None,
        fridge_open: bool = False,
        mw_open: bool = False,
        drawer_open: bool = False,
    ) -> Optional[List[Tuple[float, float]]]:
        grid = self.build_occupancy(
            obstacle_pos=obstacle_pos,
            fridge_open=fridge_open,
            mw_open=mw_open,
            drawer_open=drawer_open,
        )
        sx, sy = self._world_to_cell(start_xy[0], start_xy[1])
        gx, gy = self._world_to_cell(goal_xy[0], goal_xy[1])

        if grid[gx, gy]:
            return None

        start_cell = self._nearest_free_cell(grid, sx, sy, max_dist_m=0.25)
        if start_cell is None:
            return None

        # 8-连通 A*
        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]
        open_heap = [(math.hypot(gx - start_cell[0], gy - start_cell[1]), 0.0, start_cell)]
        g_score = {start_cell: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = set()

        found = False
        while open_heap:
            _, g_cur, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == (gx, gy):
                found = True
                break
            closed.add(cur)
            cx, cy = cur
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.nx and 0 <= ny < self.ny):
                    continue
                if grid[nx, ny]:
                    continue
                if dx != 0 and dy != 0 and (grid[cx + dx, cy] or grid[cx, cy + dy]):
                    continue
                nxt = (nx, ny)
                ng = g_cur + step_cost
                if ng < g_score.get(nxt, 1e18):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(gx - nx, gy - ny)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))

        if not found:
            return None

        cell_path = []
        cur = (gx, gy)
        while cur != start_cell:
            cell_path.append(cur)
            cur = came_from[cur]
        cell_path.append(start_cell)
        cell_path.reverse()

        pts = [self._cell_to_world(ix, iy) for ix, iy in cell_path]
        pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))

        # 如果起点曾落在边缘，先加入逃逸点再连主路径
        pruned: List[Tuple[float, float]] = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if self._line_of_sight(grid, pts[i], pts[j]):
                    break
                j -= 1
            pruned.append(pts[j])
            i = j

        # 若起点本身空闲且接近 pruned[0] 且直线可达 pruned[1]，去掉冗余起点；
        # 若起点处于膨胀区内(grid[sx, sy] 为 True)，保留逃逸点让机器人先退回安全栅格
        if not grid[sx, sy] and len(pruned) >= 2 and math.hypot(pruned[0][0] - start_xy[0], pruned[0][1] - start_xy[1]) < 0.12:
            pruned = pruned[1:]
        return pruned


def compute_dock_pose(
    meta: Dict,
    target_name: str,
    live_obj_pos: Optional[np.ndarray] = None,
    live_obj_receptacle: Optional[str] = None,
    drawer_open: bool = False,
) -> Tuple[float, float, float]:
    """根据容器或物体当前位姿计算最佳停靠位 (x, y, yaw)，使右肩对准目标。"""
    recs = meta["receptacles"]
    if target_name in recs:
        if target_name == "Drawer" and drawer_open:
            return (-1.08, 0.10, math.pi)
        dx, dy, dyaw = recs[target_name]["dock_pose"]
        return (float(dx), float(dy), float(dyaw))

    obj = meta["objects"][target_name]
    rec_name = live_obj_receptacle or obj["initial_receptacle"]
    ox, oy = (
        (float(live_obj_pos[0]), float(live_obj_pos[1]))
        if live_obj_pos is not None
        else (float(obj["spawn_pos"][0]), float(obj["spawn_pos"][1]))
    )

    if rec_name == "KitchenCounter":
        return (float(np.clip(ox - 0.10, -1.25, 0.45)), 1.18, math.pi / 2.0)
    if rec_name == "DiningTable":
        return (float(np.clip(ox + 0.10, -0.65, 0.65)), -0.52, -math.pi / 2.0)
    if rec_name == "Microwave":
        dx, dy, dyaw = recs["Microwave"]["dock_pose"]
        return (float(dx), float(dy), float(dyaw))
    if rec_name == "Fridge":
        dx, dy, dyaw = recs["Fridge"]["dock_pose"]
        return (float(dx), float(dy), float(dyaw))
    if rec_name == "Drawer" and drawer_open:
        return (-1.08, float(np.clip(oy + 0.10, -0.20, 0.55)), math.pi)
    if rec_name in ("SideCabinet", "Drawer"):
        return (-1.28, float(np.clip(oy + 0.10, -0.20, 0.55)), math.pi)

    # 地面物体：朝向物体且从房间中心一侧退后 0.42m，右肩偏移补偿
    cx, cy = 0.0, 0.20
    vx, vy = cx - ox, cy - oy
    norm = math.hypot(vx, vy)
    if norm < 1e-4:
        vx, vy, norm = 0.0, -1.0, 1.0
    ux, uy = vx / norm, vy / norm
    yaw = math.atan2(-uy, -ux)
    # 右肩在机体 -y 方向 0.10m，故停靠点沿机体 +y 偏移 0.10m
    rx, ry = -math.sin(yaw), math.cos(yaw)
    dock_x = float(np.clip(ox + 0.42 * ux + 0.10 * rx, -2.0, 2.6))
    dock_y = float(np.clip(oy + 0.42 * uy + 0.10 * ry, -2.0, 1.9))
    return (dock_x, dock_y, yaw)
