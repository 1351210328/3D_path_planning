"""
谱系 A：类汽车白模参数化拓扑生成器（Automotive BIW Parametric Topology Generator）。

基于 manifold3d 水密原语与去烙印避让算子，生成具备清晰工业白车身（Body-in-White）
拓扑特征的复杂非凸 3D 工件：
- 底盘双主纵梁、多道地板横梁与分区地板面板；
- 前/后防撞梁、轮罩护板、机舱/后备箱防火墙隔板；
- 成对倾斜 A/B/C/(D) 立柱与车顶边梁/横梁；
- 带规则门洞与车窗洞的侧围裙板与车门框；
- 按难度增广的内部加强梁与工艺夹具瓶颈挡板。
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


def generate_automotive_workpiece(
    guide: GuideWorkspace,
    swept: SweptVolumeIndex,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    """在扫掠禁入区补集内生成类汽车白模（BIW）流形三角网格及精确原语凸包碰撞代理。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_floor = max(0.08, cz - hz)
    z_belt = cz + hz * float(rng.uniform(-0.08, 0.14))  # 车门腰线高度
    z_roof = cz + hz

    subtype = guide.topology_subtype
    # 不同车型比例特征（轿车长尾低顶、SUV 方正高顶、两厢紧凑、厢式长车顶）
    if subtype == "sedan_biw":
        roof_x0, roof_x1 = -hx * 0.52, hx * 0.44
        roof_y_ratio = 0.78
        pillar_xs = [-hx * 0.56, -hx * 0.04, hx * 0.48]
    elif subtype == "suv_biw":
        roof_x0, roof_x1 = -hx * 0.74, hx * 0.54
        roof_y_ratio = 0.86
        pillar_xs = [-hx * 0.76, -hx * 0.24, hx * 0.18, hx * 0.58]
    elif subtype == "van_frame":
        roof_x0, roof_x1 = -hx * 0.82, hx * 0.72
        roof_y_ratio = 0.90
        pillar_xs = [-hx * 0.82, -hx * 0.30, hx * 0.22, hx * 0.74]
    else:
        # hatchback_biw
        roof_x0, roof_x1 = -hx * 0.64, hx * 0.48
        roof_y_ratio = 0.82
        pillar_xs = [-hx * 0.66, -hx * 0.08, hx * 0.50]

    beam_w = float(rng.uniform(0.055, 0.085))
    panel_t = float(rng.uniform(0.036, 0.055))
    pillar_r = float(rng.uniform(0.032, 0.048))

    parts: List[m3d.Manifold] = []

    def _add_box(bmin: np.ndarray, bmax: np.ndarray, allow_window: bool = True) -> None:
        placed = place_box_anti_imprint(
            bmin,
            bmax,
            swept,
            clearance=clearance,
            rng=rng,
            allow_shift=True,
            allow_window_split=allow_window,
            max_split_depth=2,
        )
        for pmin, pmax in placed:
            parts.append(manifold_box(pmin, pmax))

    def _add_strut(p0: np.ndarray, p1: np.ndarray, r: float) -> None:
        res = place_strut_anti_imprint(p0, p1, r, swept, clearance=clearance, allow_shift=True)
        if res is not None:
            parts.append(manifold_cylinder_between(res[0], res[1], res[2], circular_segments=14))

    # 1. 底盘主结构：左右双纵梁 + 多道地板横梁 + 地板分块面板
    for side in (-1.0, 1.0):
        y_rail = side * (hy * 0.84)
        _add_box(
            np.array([-hx * 0.96, y_rail - beam_w * 0.6, z_floor]),
            np.array([hx * 0.96, y_rail + beam_w * 0.6, z_floor + beam_w * 1.1]),
            allow_window=True,
        )
        # 落地支撑工装柱（把白车身稳稳支在地面 Z=0 上，防止视觉浮空）
        for x_leg in (-hx * 0.62, hx * 0.62):
            _add_box(
                np.array([x_leg - 0.05, y_rail - 0.05, 0.0]),
                np.array([x_leg + 0.05, y_rail + 0.05, z_floor + 0.04]),
                allow_window=False,
            )

    n_cross = int(rng.integers(4, 7))
    for xc in np.linspace(-hx * 0.92, hx * 0.92, n_cross):
        _add_box(
            np.array([xc - beam_w * 0.5, -hy * 0.88, z_floor]),
            np.array([xc + beam_w * 0.5, hy * 0.88, z_floor + beam_w * 0.95]),
            allow_window=True,
        )

    # 地板壳板（带中央传动通道凸筋）
    _add_box(
        np.array([-hx * 0.88, -hy * 0.80, z_floor + 0.01]),
        np.array([hx * 0.88, hy * 0.80, z_floor + panel_t + 0.02]),
        allow_window=True,
    )
    _add_box(
        np.array([-hx * 0.65, -0.09, z_floor + 0.02]),
        np.array([hx * 0.65, 0.09, z_floor + 0.14]),
        allow_window=True,
    )

    # 2. 前后机舱/后备箱防火墙、前后防撞横梁与侧围裙板（腰线以下）
    for x_end in (-hx * 0.94, hx * 0.94):
        _add_box(
            np.array([x_end - panel_t * 0.6, -hy * 0.86, z_floor + 0.02]),
            np.array([x_end + panel_t * 0.6, hy * 0.86, z_belt]),
            allow_window=True,
        )

    # 前后防火墙内部隔板（模拟前舱与后备箱分区）
    for x_wall in (-hx * 0.58, hx * 0.54):
        _add_box(
            np.array([x_wall - panel_t * 0.5, -hy * 0.82, z_floor + 0.03]),
            np.array([x_wall + panel_t * 0.5, hy * 0.82, z_belt * 0.98]),
            allow_window=True,
        )

    # 两侧腰线以下侧围板（带规则门洞与轮罩开窗）
    for side in (-1.0, 1.0):
        y0 = side * (hy - panel_t) if side > 0 else -hy
        y1 = hy if side > 0 else -hy + panel_t
        # 腰线纵梁
        _add_box(
            np.array([-hx * 0.92, y0 - 0.01, z_belt - beam_w * 0.6]),
            np.array([hx * 0.92, y1 + 0.01, z_belt + beam_w * 0.5]),
            allow_window=True,
        )
        # 门槛下部侧裙板（中间主动留出规则车门开洞）
        for x_s0, x_s1 in [(-hx * 0.92, -hx * 0.56), (hx * 0.52, hx * 0.92)]:
            _add_box(
                np.array([x_s0, y0, z_floor + 0.03]),
                np.array([x_s1, y1, z_belt]),
                allow_window=True,
            )

    # 3. 车顶边梁 + 车顶横梁（分段化拼装，确保局部避让时仍完整保留其余立体顶框）
    hy_roof = hy * roof_y_ratio
    roof_xs_grid = np.linspace(roof_x0, roof_x1, 4)
    for side in (-1.0, 1.0):
        for seg_i in range(len(roof_xs_grid) - 1):
            _add_strut(
                np.array([float(roof_xs_grid[seg_i]), side * hy_roof, z_roof]),
                np.array([float(roof_xs_grid[seg_i + 1]), side * hy_roof, z_roof]),
                pillar_r * 1.05,
            )
    for xr in np.linspace(roof_x0, roof_x1, int(rng.integers(3, 5))):
        _add_strut(
            np.array([xr, -hy_roof, z_roof]),
            np.array([xr, 0.0, z_roof]),
            pillar_r * 0.95,
        )
        _add_strut(
            np.array([xr, 0.0, z_roof]),
            np.array([xr, hy_roof, z_roof]),
            pillar_r * 0.95,
        )
    # 车顶中央纵梁与局部天窗顶盖板，增强顶部视觉体量与车厢内腔感
    _add_box(
        np.array([roof_x0 + 0.05, -hy_roof * 0.85, z_roof - 0.025]),
        np.array([roof_x1 - 0.05, hy_roof * 0.85, z_roof + 0.025]),
        allow_window=True,
    )

    # 4. 成对倾斜 A/B/C/(D) 立柱（将腰线与车顶边梁刚性连接）
    n_p = len(pillar_xs)
    roof_xs = np.linspace(roof_x0, roof_x1, n_p)
    for idx in range(n_p):
        xb = pillar_xs[idx]
        xt = float(roof_xs[idx])
        for side in (-1.0, 1.0):
            # 腰线到底板下立柱
            _add_strut(
                np.array([xb, side * hy * 0.92, z_floor + 0.05]),
                np.array([xb, side * hy * 0.94, z_belt]),
                pillar_r * 1.10,
            )
            # 腰线到车顶倾斜上立柱（窗柱）
            _add_strut(
                np.array([xb, side * hy * 0.94, z_belt]),
                np.array([xt, side * hy_roof, z_roof]),
                pillar_r,
            )

    # 5. 前机盖骨架（部分开窗）与可控瓶颈加强隔板
    _add_box(
        np.array([hx * 0.56, -hy * 0.80, z_belt - 0.03]),
        np.array([hx * 0.92, hy * 0.80, z_belt + 0.025]),
        allow_window=True,
    )
    parts.extend(generate_bottleneck_baffles(guide, swept, clearance, baffle_count, rng))

    # 若极端情况下全部零件被避让清空（极罕见），放置安全底座台作为保底主体
    if not parts:
        fallback = place_box_anti_imprint(
            np.array([-hx * 0.5, -hy * 0.5, 0.0]),
            np.array([hx * 0.5, hy * 0.5, max(0.18, z_floor)]),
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
