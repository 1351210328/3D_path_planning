"""
谱系 B：通用工程 CSG 拓扑生成器（General Industrial CSG Topology Generator）。

面向汽车以外的广泛工业制造场景，基于 manifold3d 流形布尔与去烙印原语避让生成 4 类结构：
1. space_truss: 三维多层空间桁架、斜撑、节点法兰与局部蒙皮；
2. multi_bay_cabinet: 多舱室开窗机柜/装配工装框架与多层搁板；
3. ribbed_housing: 带密集加强筋、阶梯台与贯穿方窗的厚壁工业壳体；
4. pipe_rack: 多层工业管廊框架与纵横交错的工艺管道及阀门箱体。
"""

from __future__ import annotations

from typing import List, Tuple

import manifold3d as m3d
import numpy as np
import trimesh

from ..paths.guide_manifolds import GuideWorkspace
from ..witness.swept_volume import SweptVolumeIndex
from .anti_imprint import (
    generate_bottleneck_baffles,
    manifold_box,
    manifold_cylinder_between,
    manifold_to_hull_pair,
    manifold_to_trimesh,
    place_box_anti_imprint,
    place_strut_anti_imprint,
    union_manifolds,
)


def generate_industrial_csg_workpiece(
    guide: GuideWorkspace,
    swept: SweptVolumeIndex,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    """在扫掠禁入区补集内生成通用工业 CSG 流形网格及精确原语凸包碰撞代理。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot = max(0.04, cz - hz)
    z_top = cz + hz
    subtype = guide.topology_subtype

    parts: List[m3d.Manifold] = []

    def _add_box(bmin: np.ndarray, bmax: np.ndarray, allow_window: bool = True) -> None:
        for pmin, pmax in place_box_anti_imprint(
            bmin, bmax, swept, clearance, rng, allow_shift=True, allow_window_split=allow_window
        ):
            parts.append(manifold_box(pmin, pmax))

    def _add_strut(p0: np.ndarray, p1: np.ndarray, r: float) -> None:
        res = place_strut_anti_imprint(p0, p1, r, swept, clearance, allow_shift=True)
        if res is not None:
            parts.append(manifold_cylinder_between(res[0], res[1], res[2], circular_segments=14))

    if subtype == "space_truss":
        # 三维空间网格桁架（nx x ny x nz 节点，边杆 + 对角斜撑 + 局部蒙皮）
        nx = int(rng.integers(3, 5))
        ny = int(rng.integers(2, 4))
        nz = int(rng.integers(2, 4))
        xs = np.linspace(-hx, hx, nx)
        ys = np.linspace(-hy, hy, ny)
        zs = np.linspace(z_bot, z_top, nz)
        r_strut = float(rng.uniform(0.030, 0.048))

        nodes = np.zeros((nx, ny, nz, 3))
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                for k, z in enumerate(zs):
                    nodes[i, j, k] = [x, y, z]

        # 三轴正交主梁
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    p = nodes[i, j, k]
                    if i + 1 < nx:
                        _add_strut(p, nodes[i + 1, j, k], r_strut)
                    if j + 1 < ny:
                        _add_strut(p, nodes[i, j + 1, k], r_strut)
                    if k + 1 < nz:
                        _add_strut(p, nodes[i, j, k + 1], r_strut)
                    # 外立面斜撑（交替方向构成稳定三角形桁架）
                    if i + 1 < nx and k + 1 < nz and (j == 0 or j == ny - 1) and ((i + k) % 2 == 0):
                        _add_strut(p, nodes[i + 1, j, k + 1], r_strut * 0.82)
                    if j + 1 < ny and k + 1 < nz and (i == 0 or i == nx - 1) and ((j + k) % 2 == 1):
                        _add_strut(p, nodes[i, j + 1, k + 1], r_strut * 0.82)
        # 节点法兰连接块与落地支腿
        for i in (0, nx - 1):
            for j in (0, ny - 1):
                p_low = nodes[i, j, 0]
                _add_box(
                    np.array([p_low[0] - 0.06, p_low[1] - 0.06, 0.0]),
                    np.array([p_low[0] + 0.06, p_low[1] + 0.06, p_low[2] + 0.05]),
                    allow_window=False,
                )
        # 局部底板/侧板蒙皮
        _add_box(
            np.array([-hx * 0.90, -hy * 0.90, z_bot]),
            np.array([hx * 0.90, hy * 0.90, z_bot + 0.045]),
            allow_window=True,
        )

    elif subtype == "multi_bay_cabinet":
        # 多舱开窗机柜：底板、顶板、多层隔板、多道竖隔墙 + 带检修窗侧板
        t = float(rng.uniform(0.038, 0.058))
        n_bays_x = int(rng.integers(2, 5))
        n_levels_z = int(rng.integers(2, 4))

        # 水平搁板（含底板与顶板）
        for zl in np.linspace(z_bot, z_top, n_levels_z + 1):
            _add_box(
                np.array([-hx, -hy, zl - t * 0.5]),
                np.array([hx, hy, zl + t * 0.5]),
                allow_window=True,
            )
        # 竖直隔墙（沿 X 分舱）
        for xb in np.linspace(-hx, hx, n_bays_x + 1):
            _add_box(
                np.array([xb - t * 0.5, -hy, z_bot]),
                np.array([xb + t * 0.5, hy, z_top]),
                allow_window=True,
            )
        # 两侧外立板（自动按去烙印原则开规则矩形检修窗）
        for side in (-1.0, 1.0):
            y0 = side * (hy - t) if side > 0 else -hy
            y1 = hy if side > 0 else -hy + t
            _add_box(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]), allow_window=True)
        # 落地支撑脚
        for sx in (-hx * 0.82, hx * 0.82):
            for sy in (-hy * 0.82, hy * 0.82):
                _add_box(
                    np.array([sx - 0.055, sy - 0.055, 0.0]),
                    np.array([sx + 0.055, sy + 0.055, z_bot + 0.04]),
                    allow_window=False,
                )

    elif subtype == "ribbed_housing":
        # 带阶梯台与外加强筋的厚壁工业壳体
        t = float(rng.uniform(0.045, 0.070))
        # 核心阶梯底盘与上箱框
        _add_box(
            np.array([-hx, -hy, z_bot]),
            np.array([hx, hy, z_bot + 0.14]),
            allow_window=True,
        )
        # 四周立壁（带规则开窗）
        for side in (-1.0, 1.0):
            _add_box(
                np.array([-hx * 0.92, side * (hy - t) if side > 0 else -hy, z_bot + 0.10]),
                np.array([hx * 0.92, hy if side > 0 else -hy + t, z_top]),
                allow_window=True,
            )
            _add_box(
                np.array([side * (hx - t) if side > 0 else -hx, -hy * 0.92, z_bot + 0.10]),
                np.array([hx if side > 0 else -hx + t, hy * 0.92, z_top * 0.92]),
                allow_window=True,
            )
        # 密集外部横向与纵向加强肋（Ribs）
        n_ribs = int(rng.integers(4, 7))
        for xr in np.linspace(-hx * 0.82, hx * 0.82, n_ribs):
            _add_box(
                np.array([xr - 0.028, -hy - 0.06, z_bot + 0.08]),
                np.array([xr + 0.028, hy + 0.06, z_bot + (z_top - z_bot) * 0.68]),
                allow_window=True,
            )
        # 顶部法兰环与斜肋
        _add_box(
            np.array([-hx * 0.72, -hy * 0.72, z_top - t]),
            np.array([hx * 0.72, hy * 0.72, z_top + 0.02]),
            allow_window=True,
        )

    else:
        # pipe_rack: 工业管廊龙门支架 + 多层纵横管道与法兰阀门块
        r_frame = 0.042
        n_portals = int(rng.integers(3, 5))
        portal_xs = np.linspace(-hx * 0.92, hx * 0.92, n_portals)
        for xp in portal_xs:
            for side in (-1.0, 1.0):
                _add_strut(
                    np.array([xp, side * hy * 0.92, 0.0]),
                    np.array([xp, side * hy * 0.92, z_top]),
                    r_frame,
                )
            for zl in np.linspace(z_bot + 0.10, z_top, 3):
                _add_strut(
                    np.array([xp, -hy * 0.94, zl]),
                    np.array([xp, hy * 0.94, zl]),
                    r_frame * 0.9,
                )
        # 纵向多层工业主管道（半径各异）
        n_pipes_x = int(rng.integers(5, 9))
        for _ in range(n_pipes_x):
            yp = float(rng.uniform(-hy * 0.82, hy * 0.82))
            zp = float(rng.uniform(z_bot + 0.12, z_top - 0.08))
            rp = float(rng.uniform(0.040, 0.085))
            _add_strut(np.array([-hx * 1.02, yp, zp]), np.array([hx * 1.02, yp, zp]), rp)
            # 沿管道放 1~2 个规则法兰阀门盒
            xv = float(rng.uniform(-hx * 0.65, hx * 0.65))
            _add_box(
                np.array([xv - rp * 1.3, yp - rp * 1.4, zp - rp * 1.4]),
                np.array([xv + rp * 1.3, yp + rp * 1.4, zp + rp * 1.4]),
                allow_window=False,
            )
        # 竖向立管与横向支管
        n_pipes_y = int(rng.integers(3, 6))
        for _ in range(n_pipes_y):
            xp = float(rng.uniform(-hx * 0.80, hx * 0.80))
            zp = float(rng.uniform(z_bot + 0.15, z_top - 0.10))
            rp = float(rng.uniform(0.036, 0.068))
            _add_strut(np.array([xp, -hy * 0.96, zp]), np.array([xp, hy * 0.96, zp]), rp)

    parts.extend(generate_bottleneck_baffles(guide, swept, clearance, baffle_count, rng))

    if not parts:
        fallback = place_box_anti_imprint(
            np.array([-hx * 0.45, -hy * 0.45, 0.02]),
            np.array([hx * 0.45, hy * 0.45, max(0.22, z_bot + 0.12)]),
            swept,
            clearance,
            rng,
        )
        parts.extend(manifold_box(a, b) for a, b in fallback)

    combined = union_manifolds(parts)
    if combined is None:
        return trimesh.Trimesh(), []
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    return manifold_to_trimesh(combined), exact_hulls
