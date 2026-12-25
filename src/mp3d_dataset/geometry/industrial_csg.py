"""
谱系 B（v5）：多尺度 C2 工艺微细节封闭多腔紧致工业大件生成器（C2 Sculpted Multi-Chamber Industrial Structures）。

v5 核心升级：
1. 全面淘汰直角 90° 硬棱拼接与 10 边形锯齿圆孔：
   - Stage 1 统一经由 `C2VoxelSculptor` 采用三次多项式 `smin_c2` / `smax_c2` 隐式圆角融合
     （所有板件交界、斜肩、法兰喉颈与腔内角部加强肋均具 R ≈ 20~36mm 数学 C2 连续圆角；
     所有圆孔为 100% 光滑真圆柱隧道，所有方窗为大圆角超矩形隧道）；
   - 施加温和宏观压力壳鼓度与顶盖拱度（`MacroCrowningWarp`），打破死板平板；
2. 全面叠加铸造/冲压/机加工制造工艺微细节（F1~F5）：
   - F1：全部圆孔与方舱口外缘滚压包边突起 + 两端收尾光滑内凹过渡；
   - F2：舱内底板双导轨凹槽（带拉延微隆肩唇与水滴渐消收口）+ 顶盖/舱壁加强筋；
   - F3：外壁、隔框与端盖非结构化铸造安装凸台与同心/偏心螺栓定位压窝；
   - F4：外壳侧壁纵向雕塑加强腰线特征筋；
   - F5：洞口归零多频各向异性铸件微起伏场；
3. 严守 v4 弹性孔洞数量（2~10+）、弹性壁距（10~38cm）与单孔紧致口径（<= 0.60m），
   并内置 `enable_v5_micro_details=False` 消融开关供自动化对比！
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import manifold3d as m3d
import numpy as np
import trimesh

from scipy.spatial import cKDTree

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import InteriorCornerZone, PortalSpec
from .anti_imprint import manifold_box, manifold_to_hull_pair, manifold_to_trimesh, union_manifolds
from .micro_details import (
    C2VoxelSculptor,
    HemmingBeadSpec,
    HighFreqInteriorCorrugationSpec,
    MacroCrowningWarp,
    MicroDetailPlan,
    OrganicBossDimpleSpec,
    SharpInteriorCreaseSpec,
    StampedChannelSpec,
    UndulationSpec,
    apply_micro_details_to_mesh,
    build_coarse_box_hulls,
    compute_surface_detail_audit,
    make_line_polyline,
    sample_circular_arc_segments,
    sample_rect_perimeter_segments,
)
from .portal_shells import (
    build_panel_with_circular_hole,
    build_panel_with_rect_holes,
    convex_beam_between,
)


def _add_industrial_interior_corners(
    corners: List[InteriorCornerZone],
    hx: float,
    hy: float,
    z_bot: float,
    z_top: float,
    wt: float,
    bay_xs: np.ndarray,
    hy_top: float | None = None,
) -> None:
    """为任意封闭多腔工业大件注册全套贴壁内折角、隔框 L 型角、腔内长缝与外折槽。"""
    y_in = hy - wt
    y_t_in = (hy_top - wt) if hy_top is not None else y_in
    z_fl = z_bot + wt
    z_rf = z_top - wt

    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        for bi in range(len(bay_xs) - 1):
            x0, x1 = float(bay_xs[bi] + wt + 0.04), float(bay_xs[bi + 1] - wt - 0.04)
            if x1 - x0 < 0.24:
                continue
            corners.append(
                InteriorCornerZone(
                    name=f"ind_{stag}_bay{bi}_top_corner",
                    p0=[x0, float(side * y_t_in), float(z_rf)],
                    p1=[x1, float(side * y_t_in), float(z_rf)],
                    bisector_in=[0.0, float(-side * 0.707), -0.707],
                    wall_normal_a=[0.0, float(-side), 0.0],
                    wall_normal_b=[0.0, 0.0, -1.0],
                    corner_side=[0.0, float(side), 0.0],
                    is_interior=True,
                    prefer_cross_body=True,
                )
            )
            corners.append(
                InteriorCornerZone(
                    name=f"ind_{stag}_bay{bi}_bot_corner",
                    p0=[x0, float(side * y_in), float(z_fl)],
                    p1=[x1, float(side * y_in), float(z_fl)],
                    bisector_in=[0.0, float(-side * 0.707), 0.707],
                    wall_normal_a=[0.0, float(-side), 0.0],
                    wall_normal_b=[0.0, 0.0, 1.0],
                    corner_side=[0.0, float(side), 0.0],
                    is_interior=True,
                    prefer_cross_body=True,
                )
            )
            bis_L = np.array([0.55, -side * 0.65, -0.52], dtype=np.float64)
            bis_L /= np.linalg.norm(bis_L)
            corners.append(
                InteriorCornerZone(
                    name=f"ind_{stag}_bay{bi}_bulkhead_L",
                    p0=[x0, float(side * y_t_in * 0.40), float(z_rf)],
                    p1=[x0, float(side * y_in), float(0.5 * (z_fl + z_rf))],
                    l_bend_point=[x0, float(side * y_t_in), float(z_rf)],
                    bisector_in=bis_L.tolist(),
                    wall_normal_a=[1.0, 0.0, 0.0],
                    wall_normal_b=[0.0, float(-side), 0.0],
                    corner_side=[0.0, float(side), 0.0],
                    is_interior=True,
                    prefer_cross_body=True,
                )
            )
            if x1 - x0 >= 0.60:
                corners.append(
                    InteriorCornerZone(
                        name=f"ind_{stag}_bay{bi}_long_bot_rail",
                        p0=[x0, float(side * y_in), float(z_fl)],
                        p1=[x1, float(side * y_in), float(z_fl)],
                        bisector_in=[0.0, float(-side * 0.707), 0.707],
                        wall_normal_a=[0.0, float(-side), 0.0],
                        wall_normal_b=[0.0, 0.0, 1.0],
                        corner_side=[0.0, float(side), 0.0],
                        is_interior=True,
                        prefer_cross_body=False,
                    )
                )
        corners.append(
            InteriorCornerZone(
                name=f"ind_{stag}_center_floor_long_rail",
                p0=[float(-hx * 0.72), float(side * 0.16), float(z_fl)],
                p1=[float(hx * 0.72), float(side * 0.16), float(z_fl)],
                bisector_in=[0.0, float(-side * 0.30), 0.954],
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=False,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"ind_{stag}_ext_shoulder_crease",
                p0=[float(-hx + 0.25), float(side * (hy_top if hy_top is not None else hy)), float(z_top)],
                p1=[float(hx - 0.25), float(side * (hy_top if hy_top is not None else hy)), float(z_top)],
                bisector_in=[0.0, float(side * 0.707), 0.707],
                wall_normal_a=[0.0, float(side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=False,
                prefer_cross_body=False,
            )
        )


def _generate_industrial_shell_v4_legacy(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """保留用于定量消融对比的 v4.2 直角箱体 CSG 工业多腔体构造器。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot = max(0.18, cz - hz)
    z_top = cz + hz
    h_total = z_top - z_bot
    wt = float(rng.uniform(0.068, 0.088))
    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    inner_min = [float(-hx + wt + 0.04), float(-hy + wt + 0.04), float(z_bot + wt + 0.04)]
    inner_max = [float(hx - wt - 0.04), float(hy - wt - 0.04), float(z_top - wt - 0.04)]

    parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))
    parts.append(manifold_box(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top])))
    for sx in (-hx * 0.72, hx * 0.72):
        for sy in (-hy * 0.75, hy * 0.75):
            parts.append(manifold_box(np.array([sx - 0.10, sy - 0.10, 0.0]), np.array([sx + 0.10, sy + 0.10, z_bot + 0.02])))

    pid = 0
    for side in (-1.0, 1.0):
        y_wall = side * (hy - 0.5 * wt)
        s_holes = [(-0.75, -0.23, cz - 0.27, cz + 0.27), (0.23, 0.75, cz - 0.27, cz + 0.27)]
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([0.0, y_wall, 0.0]),
                u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([0.0, side, 0.0]),
                u_range=(-hx, hx), v_range=(z_bot + wt, z_top - wt), thickness=wt, holes=s_holes,
            )
        )
        for k, cx_w in enumerate((-0.49, 0.49)):
            portals.append(
                PortalSpec(
                    portal_id=pid, name=f"legacy_ind_{'r' if side > 0 else 'l'}_{k}", shape="rect",
                    center=[cx_w, float(y_wall), float(cz)], entry_normal=[0.0, float(side), 0.0],
                    tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                    width=0.52, height=0.54, wall_thickness=wt, cavity_depth=float(hy * 1.75),
                    cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                )
            )
            pid += 1
    for idx_w, xw in enumerate((-hx + 0.5 * wt, 0.0, hx - 0.5 * wt)):
        parts.extend(
            build_panel_with_circular_hole(
                center=np.array([float(xw), 0.0, cz]),
                u_axis=np.array([0.0, 1.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([1.0, 0.0, 0.0]),
                outer_w=2.0 * (hy - wt), outer_h=(h_total - 2.0 * wt), hole_radius=0.25, thickness=wt, num_sectors=10,
            )
        )
    _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, np.array([-hx, 0.0, hx]))
    combined = union_manifolds(parts)
    mesh = manifold_to_trimesh(combined) if combined is not None else trimesh.Trimesh()
    mesh.metadata["v5_detail_audit"] = compute_surface_detail_audit(mesh, None, 0)
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    return parts, mesh, exact_hulls, portals, corners, (0.54, 0.14)


def generate_industrial_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    enable_v5_micro_details: bool = True,
    detail_strength: float = 1.0,
) -> Tuple[Optional[List[m3d.Manifold]], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """生成 v5 多尺度 C2 工艺微细节封闭多腔紧致工业大件主壳体、轻量凸包群、孔洞与结构化内角清单。"""
    if not enable_v5_micro_details:
        return _generate_industrial_shell_v4_legacy(guide, rng)

    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot = max(0.36, cz - hz)
    z_top = cz + hz
    h_total = z_top - z_bot
    wt = float(rng.uniform(0.072, 0.088))
    subtype = guide.topology_subtype

    inner_min = [float(-hx + wt + 0.04), float(-hy + wt + 0.04), float(z_bot + wt + 0.04)]
    inner_max = [float(hx - wt - 0.04), float(hy - wt - 0.04), float(z_top - wt - 0.04)]

    collar_pad = 0.20 if subtype == "flanged_pressure_hull" else 0.14
    sculptor = C2VoxelSculptor(
        bbox_min=np.array([-hx - 0.14, -hy * 1.12 - collar_pad, 0.0]),
        bbox_max=np.array([hx + 0.14, hy * 1.12 + collar_pad, z_top + 0.14]),
        voxel_size=(0.040 if 2.0 * hx >= 4.6 else 0.036),
        max_voxels=(660_000 if 2.0 * hx >= 4.6 else 500_000),
    )

    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    coarse_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    pid = 0
    hy_top_eff: Optional[float] = None

    # 落地工业重型支撑墩（带圆角倒角坐实地面 z=0）
    for sx in (-hx * 0.70, hx * 0.70):
        for sy in (-hy * 0.72, hy * 0.72):
            b0 = np.array([sx - 0.105, sy - 0.105, 0.0])
            b1 = np.array([sx + 0.105, sy + 0.105, z_bot + 0.04])
            sculptor.add_round_box(b0, b1, r_edge=0.024, k_smooth=0.036)
            coarse_boxes.append((b0, b1))

    def _add_slab(bmin: np.ndarray, bmax: np.ndarray, r_edge: float = 0.022, k_s: float = 0.034) -> None:
        sculptor.add_round_box(bmin, bmax, r_edge=r_edge, k_smooth=k_s)
        coarse_boxes.append((bmin, bmax))

    # ========================================================================
    # Stage 1: 四大工业多腔体全 C2 圆角隐式融合 + 真圆孔/大圆角矩形孔精准凿穿
    # ========================================================================
    if subtype == "fuselage_bulkhead":
        # 航空机身八边形斜肩舱段：底板 + 两侧直壁 + 斜肩蒙皮 + 顶甲板 + 内部隔框
        hy_top = hy * 0.76
        hy_top_eff = hy_top
        z_sh = z_bot + h_total * 0.74
        _add_slab(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]))
        _add_slab(np.array([-hx, -hy_top, z_top - wt]), np.array([hx, hy_top, z_top]))
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            _add_slab(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_sh]))
            # 斜肩蒙皮（单一光滑定向圆角厚板，零拼接缝！）
            p_lo = np.array([0.0, side * (hy - 0.5 * wt), z_sh])
            p_hi = np.array([0.0, side * (hy_top - 0.5 * wt), z_top - 0.5 * wt])
            v_sl = p_hi - p_lo
            sl_len = float(np.linalg.norm(v_sl))
            v_sl /= max(1e-6, sl_len)
            u_sl = np.array([1.0, 0.0, 0.0])
            n_sl = np.cross(u_sl, v_sl)
            n_sl /= max(1e-6, float(np.linalg.norm(n_sl)))
            sculptor.add_oriented_round_box(
                center=0.5 * (p_lo + p_hi), u_axis=u_sl, v_axis=v_sl, n_axis=n_sl,
                half_u=hx, half_v=0.5 * sl_len + 0.02, half_n=0.5 * wt, r_edge=0.020, k_smooth=0.036,
            )

        if 2.0 * hx < 3.1:
            n_bays = 2
        elif 2.0 * hx >= 4.6:
            n_bays = int(rng.choice([3, 4], p=[0.40, 0.60]))
        else:
            n_bays = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)

        # 端板与内部隔框（先实心 C2 熔接，后精准凿通真圆轻量化穿孔！）
        for idx_f, xf in enumerate(bay_xs):
            x_place = float(xf + (0.5 * wt if idx_f == 0 else (-0.5 * wt if idx_f == len(bay_xs) - 1 else 0.0)))
            _add_slab(
                np.array([x_place - 0.5 * wt, -(hy - 0.03), z_bot + 0.02]),
                np.array([x_place + 0.5 * wt, (hy - 0.03), z_top - 0.02]),
                r_edge=0.018, k_s=0.034,
            )
            r_bulk = float(np.clip(min(hy * 0.44, h_total * 0.26), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(
                center=np.array([x_place, 0.0, 0.5 * (z_bot + z_top)]),
                n_axis=np.array([1.0, 0.0, 0.0]),
                radius=r_bulk, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            if idx_f in (0, len(bay_xs) - 1):
                n_sign = -1.0 if idx_f == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"fuselage_end_portal_{idx_f}", shape="circle",
                        center=[x_place, 0.0, float(0.5 * (z_bot + z_top))],
                        entry_normal=[n_sign, 0.0, 0.0], tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_bulk), height=float(2.0 * r_bulk), wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

        # 顶盖紧致圆角方舱口
        top_w = float(rng.uniform(0.46, 0.55))
        top_h = float(rng.uniform(0.46, 0.55))
        sculptor.subtract_rrect_tunnel(
            center=np.array([0.0, 0.0, z_top - 0.5 * wt]),
            u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 1.0, 0.0]), n_axis=np.array([0.0, 0.0, 1.0]),
            half_u=0.5 * top_w, half_v=0.5 * top_h, r_corner=0.065, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
        )
        portals.append(
            PortalSpec(
                portal_id=pid, name="fuselage_top_hatch", shape="rect",
                center=[0.0, 0.0, float(z_top - 0.5 * wt)],
                entry_normal=[0.0, 0.0, 1.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 1.0, 0.0],
                width=top_w, height=top_h, wall_thickness=wt, cavity_depth=float(h_total * 0.80),
                cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
            )
        )
        pid += 1

        # 两侧 2~4 个光滑真圆观察/检修舷窗（告别 10 边形棱角！）
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi in range(n_bays):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                bcz = 0.5 * (z_bot + wt + z_sh)
                r_max_bay = max(0.20, 0.5 * (bx1 - bx0) - 0.060)
                r_hole = float(np.clip(min(r_max_bay, (z_sh - z_bot - wt) * 0.34), 0.22, 0.295))
                sculptor.subtract_cylinder_tunnel(
                    center=np.array([bcx, y_wall, bcz]),
                    n_axis=np.array([0.0, side, 0.0]),
                    radius=r_hole, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"fuselage_{'r' if side > 0 else 'l'}_porthole_{bi}", shape="circle",
                        center=[bcx, float(y_wall), float(bcz)],
                        entry_normal=[0.0, float(side), 0.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_hole), height=float(2.0 * r_hole), wall_thickness=wt,
                        cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs, hy_top=hy_top)

    elif subtype == "multi_chamber_vault":
        if 2.0 * hx < 3.1:
            n_bays = 2
        elif 2.0 * hx >= 4.6:
            n_bays = int(rng.choice([3, 4], p=[0.35, 0.65]))
        else:
            n_bays = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)
        wall_gap_v = float(rng.choice([0.12, 0.16, 0.22, 0.28, 0.34]))

        _add_slab(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]))
        _add_slab(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top]))
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            _add_slab(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]))

        # 端板与内隔框（带真圆通道）
        for idx_w, xw in enumerate(bay_xs):
            xp = float(xw + (0.5 * wt if idx_w == 0 else (-0.5 * wt if idx_w == len(bay_xs) - 1 else 0.0)))
            _add_slab(np.array([xp - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([xp + 0.5 * wt, hy - 0.02, z_top - 0.02]))
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(
                center=np.array([xp, 0.0, cz]), n_axis=np.array([1.0, 0.0, 0.0]),
                radius=r_h, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            if idx_w in (0, len(bay_xs) - 1):
                ns = -1.0 if idx_w == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"vault_end_round_{idx_w}", shape="circle",
                        center=[xp, 0.0, float(cz)], entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_h), height=float(2.0 * r_h), wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

        # 顶舱圆角方孔
        n_top = int(rng.integers(1, min(3, n_bays) + 1))
        top_bays = sorted(rng.choice(n_bays, size=n_top, replace=False).tolist())
        for bi in top_bays:
            bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
            bcx = 0.5 * (bx0 + bx1)
            tw = float(np.clip((bx1 - bx0) * 0.52, 0.44, 0.55))
            th = float(np.clip(2.0 * hy * 0.36, 0.44, 0.55))
            sculptor.subtract_rrect_tunnel(
                center=np.array([bcx, 0.0, z_top - 0.5 * wt]),
                u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 1.0, 0.0]), n_axis=np.array([0.0, 0.0, 1.0]),
                half_u=0.5 * tw, half_v=0.5 * th, r_corner=0.065, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            portals.append(
                PortalSpec(
                    portal_id=pid, name=f"vault_top_hatch_{bi}", shape="rect",
                    center=[bcx, 0.0, float(z_top - 0.5 * wt)],
                    entry_normal=[0.0, 0.0, 1.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 1.0, 0.0],
                    width=tw, height=th, wall_thickness=wt, cavity_depth=float(h_total * 0.80),
                    cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                    cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                )
            )
            pid += 1

        # 两侧 2~4 个弹性壁距圆角检修方窗
        n_side_wins = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
        ww_base = float(min(0.58, max(0.44, (2.0 * hx - 0.32 - (n_side_wins - 1) * wall_gap_v) / n_side_wins)))
        total_span = n_side_wins * ww_base + (n_side_wins - 1) * wall_gap_v
        x_start_w = -0.5 * total_span + 0.5 * ww_base
        win_cxs = [x_start_w + k * (ww_base + wall_gap_v) for k in range(n_side_wins)]
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi, bcx in enumerate(win_cxs):
                wh = float(np.clip(h_total * 0.46, 0.48, 0.58))
                vz = cz + float(rng.uniform(-0.07, 0.07))
                sculptor.subtract_rrect_tunnel(
                    center=np.array([bcx, y_wall, vz]),
                    u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([0.0, side, 0.0]),
                    half_u=0.5 * ww_base, half_v=0.5 * wh, r_corner=0.068,
                    depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"vault_{'r' if side > 0 else 'l'}_win_{bi}", shape="rect",
                        center=[bcx, float(y_wall), float(vz)],
                        entry_normal=[0.0, float(side), 0.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=ww_base, height=wh, wall_thickness=wt, cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    elif subtype == "flanged_pressure_hull":
        _add_slab(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]))
        _add_slab(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top]))
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            _add_slab(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]))

        bay_xs = np.array([-hx, 0.0, hx], dtype=np.float64)
        for idx_e, xe in enumerate([-hx + 0.5 * wt, 0.0, hx - 0.5 * wt]):
            _add_slab(np.array([xe - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([xe + 0.5 * wt, hy - 0.02, z_top - 0.02]))
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(
                center=np.array([float(xe), 0.0, cz]), n_axis=np.array([1.0, 0.0, 0.0]),
                radius=r_h, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            if idx_e in (0, 2):
                ns = -1.0 if idx_e == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"hull_end_manhole_{idx_e}", shape="circle",
                        center=[float(xe), 0.0, float(cz)], entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_h), height=float(2.0 * r_h), wall_thickness=wt,
                        cavity_depth=float(hx * 0.95), cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

        # 两侧外凸圆角法兰喉颈（整体 C2 熔接，彻底告别 4 块尖棱方条拼接！）
        collar_len = float(rng.uniform(0.08, 0.13))
        n_noz = int(rng.choice([2, 3], p=[0.60, 0.40]))
        gap_noz = float(rng.choice([0.16, 0.22, 0.28, 0.34]))
        nw_noz = float(min(0.56, max(0.44, (2.0 * hx - 0.45 - (n_noz - 1) * gap_noz) / n_noz)))
        tot_n = n_noz * nw_noz + (n_noz - 1) * gap_noz
        xs_nozzle = [-0.5 * tot_n + 0.5 * nw_noz + k * (nw_noz + gap_noz) for k in range(n_noz)]
        ft = 0.068
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            y_in = side * (hy - wt * 0.4)
            y_out = side * (hy + collar_len)
            y0, y1 = min(y_in, y_out), max(y_in, y_out)
            for ni, xn in enumerate(xs_nozzle):
                nh = float(rng.uniform(0.50, 0.58))
                zc = cz + float(rng.uniform(-0.06, 0.06))
                # 先以 C2 圆角整体熔接厚实外凸法兰座，再凿穿圆角矩形内孔！
                sculptor.add_round_box(
                    np.array([xn - 0.5 * nw_noz - ft, y0, zc - 0.5 * nh - ft]),
                    np.array([xn + 0.5 * nw_noz + ft, y1, zc + 0.5 * nh + ft]),
                    r_edge=0.036, k_smooth=0.040,
                )
                sculptor.subtract_rrect_tunnel(
                    center=np.array([xn, 0.5 * (y_wall + y_out), zc]),
                    u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([0.0, side, 0.0]),
                    half_u=0.5 * nw_noz, half_v=0.5 * nh, r_corner=0.068,
                    depth_pos=0.5 * (wt + collar_len) + 0.10, depth_neg=0.5 * (wt + collar_len) + 0.10, k_smooth=0.022,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"hull_nozzle_{'r' if side > 0 else 'l'}_{ni}", shape="rect",
                        center=[float(xn), float(0.5 * (y_wall + y_out)), float(zc)],
                        entry_normal=[0.0, float(side), 0.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=nw_noz, height=nh, wall_thickness=float(wt + collar_len),
                        cavity_depth=float(hy * 1.75 + collar_len), cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    else:
        # cellular_box_girder（带外伸翼缘顶底板 + 两侧圆孔腹板 + 双顶检修圆孔）
        _add_slab(np.array([-hx, -hy * 1.08, z_bot]), np.array([hx, hy * 1.08, z_bot + wt]))
        _add_slab(np.array([-hx, -hy * 1.08, z_top - wt]), np.array([hx, hy * 1.08, z_top]))
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            _add_slab(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]))

        bay_xs = np.linspace(-hx, hx, 4)
        for idx_r, xr in enumerate([-hx + 0.5 * wt, bay_xs[1], bay_xs[2], hx - 0.5 * wt]):
            _add_slab(np.array([float(xr) - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([float(xr) + 0.5 * wt, hy - 0.02, z_top - 0.02]))
            r_rib = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(
                center=np.array([float(xr), 0.0, cz]), n_axis=np.array([1.0, 0.0, 0.0]),
                radius=r_rib, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            if idx_r in (0, 3):
                ns = -1.0 if idx_r == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"girder_end_hole_{idx_r}", shape="circle",
                        center=[float(xr), 0.0, float(cz)], entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_rib), height=float(2.0 * r_rib), wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

        for xi_i, xc in enumerate([-hx * 0.66, hx * 0.66]):
            r_top = float(np.clip(hy * 0.34, 0.25, 0.285))
            sculptor.subtract_cylinder_tunnel(
                center=np.array([xc, 0.0, z_top - 0.5 * wt]), n_axis=np.array([0.0, 0.0, 1.0]),
                radius=r_top, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
            )
            portals.append(
                PortalSpec(
                    portal_id=pid, name=f"girder_deck_hole_{xi_i}", shape="circle",
                    center=[float(xc), 0.0, float(z_top - 0.5 * wt)],
                    entry_normal=[0.0, 0.0, 1.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 1.0, 0.0],
                    width=float(2.0 * r_top), height=float(2.0 * r_top), wall_thickness=wt,
                    cavity_depth=float(h_total * 0.80), cavity_bbox_min=inner_min, cavity_bbox_max=inner_max,
                )
            )
            pid += 1

        for side in (-1.0, 1.0):
            y_web = side * (hy - 0.5 * wt)
            for bi in range(3):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                r_web = float(np.clip(min(bx1 - bx0, h_total - 2.0 * wt) * 0.31, 0.275, 0.295))
                sculptor.subtract_cylinder_tunnel(
                    center=np.array([bcx, y_web, cz]), n_axis=np.array([0.0, side, 0.0]),
                    radius=r_web, depth_pos=wt + 0.08, depth_neg=wt + 0.08, k_smooth=0.022,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"girder_{'r' if side > 0 else 'l'}_webhole_{bi}", shape="circle",
                        center=[bcx, float(y_web), float(cz)],
                        entry_normal=[0.0, float(side), 0.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_web), height=float(2.0 * r_web), wall_thickness=wt,
                        cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    # v5.1 规划前预熔接腔内斜角锐角角撑肋（与底板/顶板呈 ~55°~70° 真正锐角内口袋，外表面保持丝滑 C2！）
    for side in (-1.0, 1.0):
        for bi in range(len(bay_xs) - 1):
            xm = 0.5 * float(bay_xs[bi] + bay_xs[bi + 1])
            # 底部斜向角撑（与底板形成锐角沟槽）
            sculptor.add_capsule(
                np.array([xm, side * (hy - wt - 0.02), z_bot + wt + 0.12]),
                np.array([xm, side * (hy - wt - 0.22), z_bot + wt + 0.01]),
                radius=0.036, k_smooth=0.012,
            )
            # 顶部斜向加强角撑（形成顶角锐角内口袋）
            sculptor.add_capsule(
                np.array([xm, side * ((hy_top_eff if hy_top_eff else hy) - wt - 0.02), z_top - wt - 0.12]),
                np.array([xm, side * ((hy_top_eff if hy_top_eff else hy) - wt - 0.20), z_top - wt - 0.01]),
                radius=0.032, k_smooth=0.012,
            )

    # 提取 Stage 1 流形基壳 + 施加温和压力壳宏观拱度
    base_mesh = sculptor.extract_mesh(keep_min_ratio=0.02)
    if len(base_mesh.faces) < 200:
        return None, trimesh.Trimesh(), [], [], [], (0.0, 0.0)

    crown = MacroCrowningWarp(
        hx=hx, hy=hy, z_floor=z_bot, z_top=z_top,
        roof_crown_z=float(rng.uniform(0.016, 0.028)),
        side_barrel_y=float(rng.uniform(0.012, 0.022)),
        nose_taper_y=float(rng.uniform(0.012, 0.024)),
        hood_drop_z=0.0,
        asymmetric_twist_y=float(rng.uniform(0.004, 0.008)),
    )
    base_mesh.vertices = crown.warp_points(np.asarray(base_mesh.vertices, dtype=np.float64))
    base_mesh.fix_normals()
    portals = crown.warp_portals(portals)
    corners = crown.warp_corner_zones(corners)

    # ========================================================================
    # Stage 2: 编排工业多腔体专属 F1~F5 C2 制造工艺微细节
    # ========================================================================
    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []

    # F1: 所有圆形舷窗与圆角方舱口外缘滚压包边突起 + 两端收尾光滑内凹过渡！
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pu = np.asarray(p.tangent_u, dtype=np.float64)
        pv = np.asarray(p.tangent_v, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        if p.shape == "circle":
            segs = sample_circular_arc_segments(
                pc, pu, pv, radius=0.5 * p.width + 0.044, n_arcs=2, arc_span_rad=2.18,
                phase_offset=float(rng.uniform(0.2, 0.9)), n_pts=16,
            )
        else:
            segs = sample_rect_perimeter_segments(
                pc, pu, pv, 0.5 * p.width, 0.5 * p.height, offset_out=0.044, corner_trim=0.058, n_pts=14
            )
        for si, seg_pts in enumerate(segs):
            hemming_beads.append(
                HemmingBeadSpec(
                    name=f"ind_hem_{p.name}_{si}",
                    polyline=seg_pts,
                    preferred_normal=pn,
                    bead_amp_m=float(rng.uniform(0.013, 0.018)),
                    bead_half_width_m=float(rng.uniform(0.032, 0.042)),
                    recess_amp_m=float(rng.uniform(0.011, 0.016)),
                    recess_radius_m=float(rng.uniform(0.040, 0.052)),
                    ramp_len_m=0.062,
                    warp_amp_m=0.010,
                )
            )

    # F2: 舱内底板双导轨凹槽（带拉延肩唇与水滴收口）+ 顶甲板横向冲压加强筋
    z_fl = z_bot + wt
    for side in (-1.0, 1.0):
        ry = side * (hy * 0.44)
        p0_r = crown.warp_points(np.array([[-hx + 0.24, ry, z_fl]], dtype=np.float64))[0]
        p1_r = crown.warp_points(np.array([[hx - 0.24, ry, z_fl]], dtype=np.float64))[0]
        stamped_channels.append(
            StampedChannelSpec(
                name=f"ind_floor_guide_trough_{'r' if side > 0 else 'l'}",
                polyline=make_line_polyline(p0_r, p1_r, n_pts=24),
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                amp_m=-float(rng.uniform(0.018, 0.025)),
                shoulder_amp_m=float(rng.uniform(0.005, 0.008)),
                half_width_m=0.072,
                end_taper_m=0.120,
                warp_amp_m=0.014,
                emboss_backside=True,
            )
        )
    # 顶甲板加强筋条（严格收敛在顶甲板中央平坦区，绝不跨越斜肩折弯角产生捏痕！）
    hy_r = hy_top_eff if hy_top_eff is not None else hy
    for x_rib in np.linspace(-hx * 0.68, hx * 0.68, 4):
        p0_t = crown.warp_points(np.array([[float(x_rib), -hy_r * 0.54, z_top]], dtype=np.float64))[0]
        p1_t = crown.warp_points(np.array([[float(x_rib), hy_r * 0.54, z_top]], dtype=np.float64))[0]
        stamped_channels.append(
            StampedChannelSpec(
                name=f"ind_deck_rib_{x_rib:.2f}",
                polyline=make_line_polyline(p0_t, p1_t, n_pts=16),
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                amp_m=float(rng.uniform(0.012, 0.018)),
                shoulder_amp_m=-0.004,
                half_width_m=0.056,
                end_taper_m=0.095,
                warp_amp_m=0.011,
            )
        )

    # F4: 外壳两侧上下各一条纵向雕塑腰线加强筋（消除大平面单调！）
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for z_off, amp_s, tag_z in [(-h_total * 0.30, 0.016, "lower"), (h_total * 0.28, -0.015, "upper")]:
            zs_line = cz + z_off
            if z_bot + 0.12 < zs_line < z_top - 0.14:
                xs_l = np.linspace(-hx * 0.84, hx * 0.84, 24)
                pts_l = crown.warp_points(np.column_stack([xs_l, np.full_like(xs_l, side * hy), np.full_like(xs_l, zs_line)]))
                stamped_channels.append(
                    StampedChannelSpec(
                        name=f"ind_hull_swage_{stag}_{tag_z}",
                        polyline=pts_l,
                        preferred_normal=np.array([0.0, side, 0.0]),
                        amp_m=amp_s,
                        shoulder_amp_m=-0.30 * amp_s,
                        half_width_m=0.062,
                        end_taper_m=0.14,
                        warp_amp_m=0.013,
                    )
                )

    # F3: 端盖、外壁立柱与内部隔框上的非结构化铸造安装凸台与定位压窝
    for side in (-1.0, 1.0):
        for bx in np.linspace(-hx * 0.72, hx * 0.72, 3):
            for bz in (z_bot + 0.22, z_top - 0.22):
                c_b = crown.warp_points(np.array([[float(bx), side * hy, float(bz)]], dtype=np.float64))[0]
                if any(np.linalg.norm(c_b - np.asarray(p.center)) < 0.36 for p in portals):
                    continue
                boss_dimples.append(
                    OrganicBossDimpleSpec(
                        name=f"ind_wall_boss_{side:+.0f}_{bx:.2f}_{bz:.2f}",
                        center=c_b,
                        preferred_normal=np.array([0.0, side, 0.0]),
                        tangent_u=np.array([1.0, 0.0, 0.0]),
                        tangent_v=np.array([0.0, 0.0, 1.0]),
                        radius_u_m=float(rng.uniform(0.09, 0.13)),
                        radius_v_m=float(rng.uniform(0.075, 0.105)),
                        boss_amp_m=float(rng.uniform(0.013, 0.019)),
                        dimple_amp_m=float(rng.uniform(0.009, 0.013)),
                        dimple_radius_m=0.040,
                        dimple_offset_uv=(float(rng.uniform(-0.014, 0.014)), float(rng.uniform(-0.012, 0.012))),
                        warp_amp_m=0.015,
                    )
                )
    # 端板左右角部沉台凸台
    for x_end in (-hx, hx):
        ns = -1.0 if x_end < 0 else 1.0
        for sy in (-hy * 0.56, hy * 0.56):
            c_e = crown.warp_points(np.array([[x_end, sy, cz + 0.18]], dtype=np.float64))[0]
            boss_dimples.append(
                OrganicBossDimpleSpec(
                    name=f"ind_end_boss_{ns:+.0f}_{sy:+.2f}",
                    center=c_e,
                    preferred_normal=np.array([ns, 0.0, 0.0]),
                    tangent_u=np.array([0.0, 1.0, 0.0]),
                    tangent_v=np.array([0.0, 0.0, 1.0]),
                    radius_u_m=0.11, radius_v_m=0.095,
                    boss_amp_m=0.016, dimple_amp_m=0.011, dimple_radius_m=0.042,
                    warp_amp_m=0.014,
                )
            )

    # F7 (v5.1): 工业多腔内部底角/顶角/隔框锐角 V 型深接缝凹槽
    sharp_creases: List[SharpInteriorCreaseSpec] = []
    hy_t_use = hy_top_eff if hy_top_eff is not None else hy
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for z_pos, nz_s, y_w, tag_v in [
            (z_bot + wt, 0.707, hy - wt - 0.03, "floor_corner"),
            (z_top - wt, -0.707, hy_t_use - wt - 0.03, "ceil_corner"),
        ]:
            p0_v = crown.warp_points(np.array([[-hx + wt + 0.08, side * y_w, z_pos]], dtype=np.float64))[0]
            p1_v = crown.warp_points(np.array([[hx - wt - 0.08, side * y_w, z_pos]], dtype=np.float64))[0]
            sharp_creases.append(
                SharpInteriorCreaseSpec(
                    name=f"ind_sharp_{tag_v}_v_{stag}",
                    polyline=make_line_polyline(p0_v, p1_v, n_pts=24),
                    preferred_normal=np.array([0.0, -side * 0.707, nz_s]),
                    depth_m=0.020, half_width_m=0.032, shoulder_amp_m=0.005, eps=0.018,
                )
            )

    # 将全部 F1/F2/F3/F4/F7 特征控制点精确吸附至经拱度变换后的真实基壳表面
    V_base = np.asarray(base_mesh.vertices, dtype=np.float64)
    v_tree_base = cKDTree(V_base)

    def _snap_poly_ind(pts_raw: np.ndarray) -> np.ndarray:
        _, idx_nn = v_tree_base.query(pts_raw)
        sp = V_base[idx_nn]
        if len(sp) >= 5:
            sm = sp.copy()
            sm[1:-1] = 0.25 * sp[:-2] + 0.50 * sp[1:-1] + 0.25 * sp[2:]
            return sm
        return sp

    for hb in hemming_beads:
        hb.polyline = _snap_poly_ind(hb.polyline)
    for ch in stamped_channels:
        ch.polyline = _snap_poly_ind(ch.polyline)
    for sc in sharp_creases:
        sc.polyline = _snap_poly_ind(sc.polyline)
    for bd in boss_dimples:
        _, idx_b = v_tree_base.query(bd.center)
        bd.center = V_base[int(idx_b)].copy()

    detail_plan = MicroDetailPlan(
        hemming_beads=hemming_beads,
        stamped_channels=stamped_channels,
        boss_dimples=boss_dimples,
        sharp_interior_creases=sharp_creases,
        undulation=UndulationSpec(
            seed=int(rng.integers(0, 2**31 - 1)),
            amp_m=float(rng.uniform(0.0048, 0.0080)),
            wavelengths_m=(0.40, 0.25, 0.16),
            portal_clear_margin_m=0.055,
        ),
        interior_corrugation=HighFreqInteriorCorrugationSpec(
            seed=int(rng.integers(0, 2**31 - 1)),
            cavity_center=np.array([0.0, 0.0, cz], dtype=np.float64),
            amp_m=float(rng.uniform(0.010, 0.014)),
            wavelengths_m=(0.125, 0.085, 0.062),
            portal_clear_margin_m=0.058,
        ),
        wall_thickness_m=wt,
    )

    sculpted_mesh, detail_stats = apply_micro_details_to_mesh(
        base_mesh=base_mesh,
        plan=detail_plan,
        portals=portals,
        seed=int(rng.integers(0, 2**31 - 1)),
        detail_strength=float(detail_strength),
        subdivide_rounds=1,
        target_edge_m=0.018,
        max_faces=74000,
    )
    sculpted_mesh.metadata["v5_detail_audit"] = detail_stats
    exact_hulls = build_coarse_box_hulls(coarse_boxes)
    max_open = max((max(p.width, p.height) for p in portals), default=0.0)
    return None, sculpted_mesh, exact_hulls, portals, corners, (float(max_open), 0.14)


def generate_industrial_csg_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    _, mesh, hulls, _, _, _ = generate_industrial_shell(guide, rng)
    return mesh, hulls
