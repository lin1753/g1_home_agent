#!/usr/bin/env python
"""sim/nav_planner.py — V4 六区多房间 2D 栅格 A* 避障规划、穿门检测与人体工学停靠位姿计算。"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def get_room_name(meta: Dict, x: float, y: float) -> str:
    """根据 (x, y) 坐标查询所在功能区/房间名称。"""
    for rname, rinfo in meta.get("rooms", {}).items():
        x0, x1, y0, y1 = rinfo["bounds"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return rname
    return "Hallway"


class GridPlanner:
    """基于六区公寓墙体、静态家具、可开合门扇/扫掠区与动态障碍的 2D 栅格 A* 规划器。"""

    def __init__(self, meta: Dict, resolution: float = 0.08, robot_radius: float = 0.25):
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

    def _merged_open_states(
        self,
        open_states: Optional[Dict[str, bool]],
        fridge_open: bool,
        mw_open: bool,
        drawer_open: bool,
    ) -> Dict[str, bool]:
        merged = dict(open_states) if open_states else {}
        if fridge_open:
            merged["Fridge"] = True
        if mw_open:
            merged["Microwave"] = True
        if drawer_open:
            merged["Drawer"] = True
        return merged

    def build_occupancy(
        self,
        obstacle_pos: Optional[np.ndarray] = None,
        fridge_open: bool = False,
        mw_open: bool = False,
        drawer_open: bool = False,
        open_states: Optional[Dict[str, bool]] = None,
    ) -> np.ndarray:
        grid = np.zeros((self.nx, self.ny), dtype=bool)
        grid[self._gx < self.xmin + self.r] = True
        grid[self._gx > self.xmax - self.r] = True
        grid[self._gy < self.ymin + self.r] = True
        grid[self._gy > self.ymax - self.r] = True

        ost = self._merged_open_states(open_states, fridge_open, mw_open, drawer_open)

        # 1. 外墙与室内隔断墙（开放走廊侧隔断墙增加防切角裕度，卧室门洞墙保持标准半径保证门洞宽敞）
        for wb in self.meta.get("walls", []):
            is_outer = (wb[0] <= self.xmin and wb[1] >= self.xmax) or (wb[2] <= self.ymin and wb[3] >= self.ymax)
            is_bdoor_wall = (3.45 <= wb[0] <= 3.65 and 3.45 <= wb[1] <= 3.65)
            pad = (self.r + 0.16) if (not is_outer and not is_bdoor_wall) else self.r
            self._mark_box(grid, wb[0], wb[1], wb[2], wb[3], pad)
        if "partition_wall" in self.meta and not self.meta.get("walls"):
            px0, px1, py0, py1 = self.meta["partition_wall"]
            self._mark_box(grid, px0, px1, py0, py1, self.r)

        # 2. 静态家具 / 障碍
        for so in self.meta.get("static_obstacles", []):
            ax0, ax1, ay0, ay1 = so["aabb"][:4]
            self._mark_box(grid, ax0, ax1, ay0, ay1, self.r)

        # 3. 落地承载体与可开关门/扫掠区
        for rec_name, rec in self.meta.get("receptacles", {}).items():
            is_door = bool(rec.get("is_room_door", False))
            nested = bool(rec.get("nested_in_parent", False))
            is_open = bool(ost.get(rec_name, False))

            if (not nested) and (not is_door):
                ax0, ax1, ay0, ay1 = rec["aabb"][:4]
                if rec_name == "Fridge" and is_open:
                    # 冰箱左半侧冷冻门常闭（把手在 x=2.255, y=1.848），仅右半侧冷藏室敞开
                    self._mark_box(grid, 2.27, ax1, 2.00, ay1, self.r)
                    mask_frz = (
                        (self._gx >= ax0 - self.r)
                        & (self._gx <= 2.27 + 0.10)
                        & (self._gy >= ay0 - self.r)
                        & (self._gy <= ay1 + self.r)
                    )
                    grid[mask_frz] = True
                else:
                    self._mark_box(grid, ax0, ax1, ay0, ay1, self.r)

            if is_door and (not is_open) and rec.get("door_closed_block_aabb"):
                bx0, bx1, by0, by1 = rec["door_closed_block_aabb"][:4]
                self._mark_box(grid, bx0, bx1, by0, by1, self.r)

            if is_open and rec.get("door_sweep_open_aabb"):
                sx0, sx1, sy0, sy1 = rec["door_sweep_open_aabb"][:4]
                self._mark_box(grid, sx0, sx1, sy0, sy1, self.r * 0.65)

        # 4. 动态障碍箱 ObstacleBox
        if obstacle_pos is not None:
            ox, oy, oz = float(obstacle_pos[0]), float(obstacle_pos[1]), float(obstacle_pos[2])
            if oz > 0.0 and self.xmin <= ox <= self.xmax and self.ymin <= oy <= self.ymax:
                hx, hy, _ = self.meta["obstacle_box"]["half_size"]
                self._mark_box(grid, ox - hx, ox + hx, oy - hy, oy + hy, self.r)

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
        open_states: Optional[Dict[str, bool]] = None,
    ) -> Optional[List[Tuple[float, float]]]:
        grid = self.build_occupancy(
            obstacle_pos=obstacle_pos,
            fridge_open=fridge_open,
            mw_open=mw_open,
            drawer_open=drawer_open,
            open_states=open_states,
        )
        sx, sy = self._world_to_cell(start_xy[0], start_xy[1])
        gx, gy = self._world_to_cell(goal_xy[0], goal_xy[1])

        if grid[gx, gy]:
            return None

        start_cell = self._nearest_free_cell(grid, sx, sy, max_dist_m=0.25)
        if start_cell is None:
            return None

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

        if not grid[sx, sy] and len(pruned) >= 2 and math.hypot(pruned[0][0] - start_xy[0], pruned[0][1] - start_xy[1]) < 0.12:
            pruned = pruned[1:]
        return pruned

    def plan_with_door_check(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        obstacle_pos: Optional[np.ndarray] = None,
        open_states: Optional[Dict[str, bool]] = None,
    ) -> Tuple[Optional[List[Tuple[float, float]]], List[str]]:
        """规划路径；若因关闭的室内房门被阻断，返回 (None, [blocking_door_names])。"""
        ost = dict(open_states) if open_states else {}
        path = self.plan(start_xy, goal_xy, obstacle_pos=obstacle_pos, open_states=ost)
        if path is not None:
            return path, []

        room_doors = [
            name for name, rec in self.meta.get("receptacles", {}).items()
            if rec.get("is_room_door", False) and not ost.get(name, False)
        ]
        if not room_doors:
            return None, []

        ost_open = dict(ost)
        for dn in room_doors:
            ost_open[dn] = True
        path_unlocked = self.plan(start_xy, goal_xy, obstacle_pos=obstacle_pos, open_states=ost_open)
        if path_unlocked is not None:
            return None, room_doors
        return None, []


def compute_dock_pose(
    meta: Dict,
    target_name: str,
    live_obj_pos: Optional[np.ndarray] = None,
    live_obj_receptacle: Optional[str] = None,
    drawer_open: bool = False,
    fridge_open: bool = False,
    hand: str = "right",
    open_states: Optional[Dict[str, bool]] = None,
    robot_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float]:
    """根据容器、电器、房间门或物体位姿及左右手侧偏计算最佳停靠位 (x, y, yaw)。"""
    recs = meta["receptacles"]
    apps = meta.get("appliances", {})
    ost = dict(open_states) if open_states else {}
    if drawer_open:
        ost["Drawer"] = True
    if fridge_open:
        ost["Fridge"] = True

    if target_name in recs:
        rec = recs[target_name]
        if rec.get("is_room_door") and robot_xy is not None:
            if float(robot_xy[0]) >= 3.55 and "dock_pose_east" in rec:
                dx, dy, dyaw = rec["dock_pose_east"]
                return (float(dx), float(dy), float(dyaw))
            if "dock_pose_west" in rec:
                dx, dy, dyaw = rec["dock_pose_west"]
                return (float(dx), float(dy), float(dyaw))
        if rec.get("openable") and ost.get(target_name, False) and "open_dock_pose" in rec:
            dx, dy, dyaw = rec["open_dock_pose"]
            return (float(dx), float(dy), float(dyaw))
        dx, dy, dyaw = rec["dock_pose"]
        return (float(dx), float(dy), float(dyaw))

    if target_name in apps:
        dx, dy, dyaw = apps[target_name]["dock_pose"]
        return (float(dx), float(dy), float(dyaw))

    obj = meta["objects"][target_name]
    rec_name = live_obj_receptacle or obj["initial_receptacle"]
    ox, oy = (
        (float(live_obj_pos[0]), float(live_obj_pos[1]))
        if live_obj_pos is not None
        else (float(obj["spawn_pos"][0]), float(obj["spawn_pos"][1]))
    )
    if obj.get("requires_bimanual") or hand == "both":
        lat = 0.0
    elif hand == "left":
        lat = -0.10
    else:
        lat = 0.10

    if rec_name in recs:
        rec = recs[rec_name]
        if rec.get("openable") and ost.get(rec_name, False) and "open_dock_pose" in rec:
            dx, dy, dyaw = rec["open_dock_pose"]
            return (float(dx), float(dy), float(dyaw))
        if rec_name in ("Microwave", "Fridge", "Oven", "Wardrobe"):
            dx, dy, dyaw = rec["dock_pose"]
            return (float(dx), float(dy), float(dyaw))
        if rec_name in ("SideCabinet", "Drawer"):
            base_rec = recs["SideCabinet"]
            dx = float(recs["Drawer"]["open_dock_pose"][0]) if ost.get("Drawer", False) else float(base_rec["dock_pose"][0])
            yr = base_rec.get("dock_y_range", [-0.50, 0.25])
            return (dx, float(np.clip(oy + lat, yr[0], yr[1])), float(base_rec["dock_pose"][2]))
        if rec_name in ("Nightstand", "NightstandDrawer"):
            base_rec = recs["Nightstand"]
            dx = float(recs["NightstandDrawer"]["open_dock_pose"][0]) if ost.get("NightstandDrawer", False) else float(base_rec["dock_pose"][0])
            yr = base_rec.get("dock_y_range", [-0.30, 0.10])
            return (dx, float(np.clip(oy + lat, yr[0], yr[1])), float(base_rec["dock_pose"][2]))

        bdx, bdy, bdyaw = rec["dock_pose"]
        bdx, bdy, bdyaw = float(bdx), float(bdy), float(bdyaw)
        # 机器人正前方 (cos yaw, sin yaw)，右肩平移 (-lat*sin(yaw), +lat*cos(yaw))
        sx = -lat * math.sin(bdyaw)
        sy = lat * math.cos(bdyaw)
        if "dock_x_range" in rec:
            xr = rec["dock_x_range"]
            return (float(np.clip(ox + sx, xr[0], xr[1])), bdy, bdyaw)
        if "dock_y_range" in rec:
            yr = rec["dock_y_range"]
            return (bdx, float(np.clip(oy + sy, yr[0], yr[1])), bdyaw)
        return (bdx, bdy, bdyaw)

    # 地面物体：避开家具/墙体障碍，从房间空旷侧退后 0.34m 站位并带肩偏补偿（适配深蹲拾取）
    xmin, xmax, ymin, ymax = meta["room_bounds"]
    obj_room = get_room_name(meta, ox, oy)
    rinfo = meta.get("rooms", {}).get(obj_room)
    if rinfo:
        rx0, rx1, ry0, ry1 = rinfo["bounds"]
        cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    else:
        rx0, rx1, ry0, ry1 = xmin, xmax, ymin, ymax
        cx, cy = 0.0, -0.50

    cand_angs: List[float] = []
    if robot_xy is not None and math.hypot(float(robot_xy[0]) - ox, float(robot_xy[1]) - oy) > 0.12:
        cand_angs.append(math.atan2(float(robot_xy[1]) - oy, float(robot_xy[0]) - ox))
    if math.hypot(cx - ox, cy - oy) > 1e-4:
        cand_angs.append(math.atan2(cy - oy, cx - ox))
    for k in range(8):
        cand_angs.append(k * (math.pi / 4.0))

    def _is_free_floor_dock(px_c: float, py_c: float, same_room_only: bool) -> bool:
        if not (xmin + 0.36 <= px_c <= xmax - 0.36 and ymin + 0.36 <= py_c <= ymax - 0.36):
            return False
        if same_room_only and rinfo and not (rx0 - 0.10 <= px_c <= rx1 + 0.10 and ry0 - 0.10 <= py_c <= ry1 + 0.10):
            return False
        pad = 0.25
        for wb in meta.get("walls", []):
            if (wb[0] - pad) <= px_c <= (wb[1] + pad) and (wb[2] - pad) <= py_c <= (wb[3] + pad):
                return False
        for so in meta.get("static_obstacles", []):
            sx0, sx1, sy0, sy1 = so["aabb"][:4]
            if (sx0 - pad) <= px_c <= (sx1 + pad) and (sy0 - pad) <= py_c <= (sy1 + pad):
                return False
        for rn, r_val in recs.items():
            if r_val.get("nested_in_parent") or r_val.get("is_room_door"):
                continue
            ax0, ax1, ay0, ay1 = r_val["aabb"][:4]
            if rn == "Fridge" and ost.get("Fridge", False):
                ay0 = 2.00
            if (ax0 - pad) <= px_c <= (ax1 + pad) and (ay0 - pad) <= py_c <= (ay1 + pad):
                return False
        return True

    for same_rm in (True, False):
        for ang in cand_angs:
            yaw = math.atan2(-math.sin(ang), -math.cos(ang))
            rx_u, ry_u = -math.sin(yaw), math.cos(yaw)
            dock_x = ox + 0.34 * math.cos(ang) + lat * rx_u
            dock_y = oy + 0.34 * math.sin(ang) + lat * ry_u
            if _is_free_floor_dock(dock_x, dock_y, same_room_only=same_rm):
                return (float(dock_x), float(dock_y), float(yaw))

    vx, vy = cx - ox, cy - oy
    norm = math.hypot(vx, vy)
    if norm < 1e-4:
        vx, vy, norm = 0.0, -1.0, 1.0
    ux, uy = vx / norm, vy / norm
    yaw = math.atan2(-uy, -ux)
    rx, ry = -math.sin(yaw), math.cos(yaw)
    dock_x = float(np.clip(ox + 0.34 * ux + lat * rx, xmin + 0.36, xmax - 0.36))
    dock_y = float(np.clip(oy + 0.34 * uy + lat * ry, ymin + 0.36, ymax - 0.36))
    return (dock_x, dock_y, yaw)
