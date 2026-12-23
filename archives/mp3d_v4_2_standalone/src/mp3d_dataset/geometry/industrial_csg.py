"""
谱系 B（v3）：巨型封闭多腔紧致孔洞通用工业大件生成器（Tight-Portal & Deep-Corner Industrial Structures）。

v3 核心升级：
1. 全面收紧真圆孔口径至 0.44~0.53m、方窗至 0.44~0.55m，保证相邻孔洞间实心墙肋 >= 0.30m；
2. 4 种重型工业多腔体均增设内部角部纵肋/隔舱角撑，并显式导出 14+ 条真实二面角折缝 `InteriorCornerZone`
   （顶角纵缝、底角纵缝、隔框-蒙皮 L 型内角、长腔内顶梁换臂缝、外部法兰颈根部深槽），供贴面深角路径引擎直接采样！
"""

from __future__ import annotations

from typing import List, Tuple

import manifold3d as m3d
import numpy as np
import trimesh

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import InteriorCornerZone, PortalSpec
from .anti_imprint import manifold_box, manifold_to_hull_pair, manifold_to_trimesh, union_manifolds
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
        # 各舱内的顶角与底角深折缝（极适合对侧跨孔洞伸入加工！）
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
            # 隔框-侧壁 L 型立面深角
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

        # 贯穿单舱/邻舱内底角或顶角的无遮挡长焊缝（绕避实心隔框板，专供腔内换臂分段！）
        for bi in range(len(bay_xs) - 1):
            bx0, bx1 = float(bay_xs[bi] + wt + 0.06), float(bay_xs[bi + 1] - wt - 0.06)
            if bx1 - bx0 >= 0.60:
                corners.append(
                    InteriorCornerZone(
                        name=f"ind_{stag}_bay{bi}_long_bot_rail",
                        p0=[bx0, float(side * y_in), float(z_fl)],
                        p1=[bx1, float(side * y_in), float(z_fl)],
                        bisector_in=[0.0, float(-side * 0.707), 0.707],
                        wall_normal_a=[0.0, float(-side), 0.0],
                        wall_normal_b=[0.0, 0.0, 1.0],
                        corner_side=[0.0, float(side), 0.0],
                        is_interior=True,
                        prefer_cross_body=False,
                    )
                )
        # 贯穿中央通孔底面的纵长焊缝（跨越全部隔框圆孔底部，强制多臂经不同侧窗接力分段！）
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
        # 外部顶棱深折槽（tight_crease_exterior_seam）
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


def generate_industrial_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """生成 v3 封闭多腔紧致孔洞通用工业主壳体、精确凸包群、孔洞与结构化内角清单。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot = max(0.18, cz - hz)
    z_top = cz + hz
    h_total = z_top - z_bot
    wt = float(rng.uniform(0.068, 0.088))
    subtype = guide.topology_subtype

    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0

    inner_min = [float(-hx + wt + 0.04), float(-hy + wt + 0.04), float(z_bot + wt + 0.04)]
    inner_max = [float(hx - wt - 0.04), float(hy - wt - 0.04), float(z_top - wt - 0.04)]

    # 落地支撑墩
    for sx in (-hx * 0.72, hx * 0.72):
        for sy in (-hy * 0.75, hy * 0.75):
            parts.append(
                manifold_box(
                    np.array([sx - 0.10, sy - 0.10, 0.0]),
                    np.array([sx + 0.10, sy + 0.10, z_bot + 0.02]),
                )
            )

    if subtype == "fuselage_bulkhead":
        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))
        top_w = float(rng.uniform(0.45, 0.54))
        top_h = float(rng.uniform(0.45, 0.54))
        hy_top = hy * 0.76
        z_sh = z_bot + h_total * 0.78
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([0.0, 0.0, z_top - 0.5 * wt]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 1.0, 0.0]),
                n_axis=np.array([0.0, 0.0, 1.0]),
                u_range=(-hx, hx),
                v_range=(-hy_top, hy_top),
                thickness=wt,
                holes=[(-0.5 * top_w, 0.5 * top_w, -0.5 * top_h, 0.5 * top_h)],
            )
        )
        portals.append(
            PortalSpec(
                portal_id=pid,
                name="fuselage_top_hatch",
                shape="rect",
                center=[0.0, 0.0, float(z_top - 0.5 * wt)],
                entry_normal=[0.0, 0.0, 1.0],
                tangent_u=[1.0, 0.0, 0.0],
                tangent_v=[0.0, 1.0, 0.0],
                width=top_w,
                height=top_h,
                wall_thickness=wt,
                cavity_depth=float(h_total * 0.80),
                cavity_bbox_min=inner_min,
                cavity_bbox_max=inner_max,
            )
        )
        pid += 1

        # 流畅贴合八边形斜肩蒙皮
        for side in (-1.0, 1.0):
            for x0, x1 in [(-hx, -hx * 0.34), (-hx * 0.34, hx * 0.34), (hx * 0.34, hx)]:
                parts.append(
                    convex_beam_between(
                        np.array([0.5 * (x0 + x1), side * (hy - 0.5 * wt), z_sh]),
                        np.array([0.5 * (x0 + x1), side * (hy_top - 0.02), z_top - 0.5 * wt]),
                        width=wt,
                        depth=float(x1 - x0),
                        ref_up=np.array([1.0, 0.0, 0.0]),
                    )
                )

        # 两侧直壁：v4 弹性舱数/孔数（每侧 2~4 个紧致真圆孔）与弹性壁距（10~35cm，单孔直径严控 <= 0.59m！）
        n_bays = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi in range(n_bays):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                bcz = 0.5 * (z_bot + wt + z_sh)
                r_max_bay = max(0.20, 0.5 * (bx1 - bx0) - 0.055)
                r_hole = float(np.clip(min(r_max_bay, (z_sh - z_bot - wt) * 0.34), 0.22, 0.295))
                parts.extend(
                    build_panel_with_circular_hole(
                        center=np.array([bcx, y_wall, bcz]),
                        u_axis=np.array([1.0, 0.0, 0.0]),
                        v_axis=np.array([0.0, 0.0, 1.0]),
                        n_axis=np.array([0.0, side, 0.0]),
                        outer_w=(bx1 - bx0),
                        outer_h=(z_sh - z_bot - wt),
                        hole_radius=r_hole,
                        thickness=wt,
                        num_sectors=10,
                    )
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"fuselage_{'r' if side > 0 else 'l'}_porthole_{bi}",
                        shape="circle",
                        center=[bcx, float(y_wall), float(bcz)],
                        entry_normal=[0.0, float(side), 0.0],
                        tangent_u=[1.0, 0.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_hole),
                        height=float(2.0 * r_hole),
                        wall_thickness=wt,
                        cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1

        for idx_f, xf in enumerate(bay_xs):
            x_place = float(xf + (0.5 * wt if idx_f == 0 else (-0.5 * wt if idx_f == len(bay_xs) - 1 else 0.0)))
            r_bulk = float(np.clip(min(hy * 0.44, h_total * 0.26), 0.23, 0.27))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([x_place, 0.0, 0.5 * (z_bot + z_top)]),
                    u_axis=np.array([0.0, 1.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([1.0, 0.0, 0.0]),
                    outer_w=2.0 * (hy - wt),
                    outer_h=(z_top - z_bot - wt),
                    hole_radius=r_bulk,
                    thickness=wt,
                    num_sectors=10,
                )
            )
            if idx_f in (0, len(bay_xs) - 1):
                n_sign = -1.0 if idx_f == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"fuselage_end_portal_{idx_f}",
                        shape="circle",
                        center=[x_place, 0.0, float(0.5 * (z_bot + z_top))],
                        entry_normal=[n_sign, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_bulk),
                        height=float(2.0 * r_bulk),
                        wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs, hy_top=hy_top)

    elif subtype == "multi_chamber_vault":
        # v4 弹性舱数 1~4 + 弹性侧窗壁距（10~32cm），灵活覆盖 3~12 个紧致孔洞！
        n_bays = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.30, 0.35, 0.20]))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)
        wall_gap_v = float(rng.choice([0.10, 0.14, 0.20, 0.28, 0.35]))
        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))

        top_holes = []
        n_top = int(rng.integers(1, min(3, n_bays) + 1))
        top_bays = sorted(rng.choice(n_bays, size=n_top, replace=False).tolist())
        for bi in top_bays:
            bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
            bcx = 0.5 * (bx0 + bx1)
            tw = float(np.clip((bx1 - bx0) * 0.52, 0.42, 0.54))
            th = float(np.clip(2.0 * hy * 0.36, 0.42, 0.54))
            top_holes.append((bcx - 0.5 * tw, bcx + 0.5 * tw, -0.5 * th, 0.5 * th))
            portals.append(
                PortalSpec(
                    portal_id=pid,
                    name=f"vault_top_hatch_{bi}",
                    shape="rect",
                    center=[bcx, 0.0, float(z_top - 0.5 * wt)],
                    entry_normal=[0.0, 0.0, 1.0],
                    tangent_u=[1.0, 0.0, 0.0],
                    tangent_v=[0.0, 1.0, 0.0],
                    width=tw,
                    height=th,
                    wall_thickness=wt,
                    cavity_depth=float(h_total * 0.80),
                    cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                    cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                )
            )
            pid += 1
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([0.0, 0.0, z_top - 0.5 * wt]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 1.0, 0.0]),
                n_axis=np.array([0.0, 0.0, 1.0]),
                u_range=(-hx, hx),
                v_range=(-hy, hy),
                thickness=wt,
                holes=top_holes,
            )
        )

        # 按弹性壁距 wall_gap_v 在左右侧壁布设 2~4 个紧致方窗（单窗严控 <= 0.59m！）
        n_side_wins = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
        ww_base = float(min(0.58, max(0.42, (2.0 * hx - 0.32 - (n_side_wins - 1) * wall_gap_v) / n_side_wins)))
        total_span = n_side_wins * ww_base + (n_side_wins - 1) * wall_gap_v
        x_start_w = -0.5 * total_span + 0.5 * ww_base
        win_cxs = [x_start_w + k * (ww_base + wall_gap_v) for k in range(n_side_wins)]
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            s_holes = []
            for bi, bcx in enumerate(win_cxs):
                ww = ww_base
                wh = float(np.clip(h_total * 0.46, 0.48, 0.58))
                vz = cz + float(rng.uniform(-0.08, 0.08))
                s_holes.append((bcx - 0.5 * ww, bcx + 0.5 * ww, vz - 0.5 * wh, vz + 0.5 * wh))
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"vault_{'r' if side > 0 else 'l'}_win_{bi}",
                        shape="rect",
                        center=[bcx, float(y_wall), float(vz)],
                        entry_normal=[0.0, float(side), 0.0],
                        tangent_u=[1.0, 0.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=ww,
                        height=wh,
                        wall_thickness=wt,
                        cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
            parts.extend(
                build_panel_with_rect_holes(
                    origin=np.array([0.0, y_wall, 0.0]),
                    u_axis=np.array([1.0, 0.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([0.0, side, 0.0]),
                    u_range=(-hx, hx),
                    v_range=(z_bot + wt, z_top - wt),
                    thickness=wt,
                    holes=s_holes,
                )
            )

        for idx_w, xw in enumerate(bay_xs):
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.27))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([float(xw), 0.0, cz]),
                    u_axis=np.array([0.0, 1.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([1.0, 0.0, 0.0]),
                    outer_w=2.0 * (hy - wt),
                    outer_h=(h_total - 2.0 * wt),
                    hole_radius=r_h,
                    thickness=wt,
                    num_sectors=10,
                )
            )
            if idx_w in (0, len(bay_xs) - 1):
                ns = -1.0 if idx_w == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"vault_end_round_{idx_w}",
                        shape="circle",
                        center=[float(xw), 0.0, float(cz)],
                        entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_h),
                        height=float(2.0 * r_h),
                        wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    elif subtype == "flanged_pressure_hull":
        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))
        parts.append(manifold_box(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top])))

        collar_len = float(rng.uniform(0.07, 0.12))
        # v4 弹性喉颈孔数量（每侧 1~3 个）与弹性壁距（12~34cm！）
        n_noz = int(rng.choice([1, 2, 3], p=[0.20, 0.50, 0.30]))
        gap_noz = float(rng.choice([0.14, 0.20, 0.28, 0.36]))
        nw_noz = float(min(0.56, max(0.44, (2.0 * hx - 0.45 - (n_noz - 1) * gap_noz) / n_noz)))
        tot_n = n_noz * nw_noz + (n_noz - 1) * gap_noz
        xs_nozzle = [-0.5 * tot_n + 0.5 * nw_noz + k * (nw_noz + gap_noz) for k in range(n_noz)]
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            s_holes = []
            for ni, xn in enumerate(xs_nozzle):
                nw = nw_noz
                nh = float(rng.uniform(0.50, 0.58))
                zc = cz + float(rng.uniform(-0.07, 0.07))
                s_holes.append((xn - 0.5 * nw, xn + 0.5 * nw, zc - 0.5 * nh, zc + 0.5 * nh))

                y_in = side * hy
                y_out = side * (hy + collar_len)
                y0, y1 = min(y_in, y_out), max(y_in, y_out)
                ft = 0.055
                parts.append(manifold_box(np.array([xn - 0.5 * nw - ft, y0, zc + 0.5 * nh]), np.array([xn + 0.5 * nw + ft, y1, zc + 0.5 * nh + ft])))
                parts.append(manifold_box(np.array([xn - 0.5 * nw - ft, y0, zc - 0.5 * nh - ft]), np.array([xn + 0.5 * nw + ft, y1, zc - 0.5 * nh])))
                parts.append(manifold_box(np.array([xn - 0.5 * nw - ft, y0, zc - 0.5 * nh]), np.array([xn - 0.5 * nw, y1, zc + 0.5 * nh])))
                parts.append(manifold_box(np.array([xn + 0.5 * nw, y0, zc - 0.5 * nh]), np.array([xn + 0.5 * nw + ft, y1, zc + 0.5 * nh])))

                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"hull_nozzle_{'r' if side > 0 else 'l'}_{ni}",
                        shape="rect",
                        center=[float(xn), float(0.5 * (y_wall + y_out)), float(zc)],
                        entry_normal=[0.0, float(side), 0.0],
                        tangent_u=[1.0, 0.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=nw,
                        height=nh,
                        wall_thickness=float(wt + collar_len),
                        cavity_depth=float(hy * 1.75 + collar_len),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

            parts.extend(
                build_panel_with_rect_holes(
                    origin=np.array([0.0, y_wall, 0.0]),
                    u_axis=np.array([1.0, 0.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([0.0, side, 0.0]),
                    u_range=(-hx, hx),
                    v_range=(z_bot + wt, z_top - wt),
                    thickness=wt,
                    holes=s_holes,
                )
            )

        bay_xs = np.array([-hx, 0.0, hx], dtype=np.float64)
        for idx_e, xe in enumerate([-hx + 0.5 * wt, 0.0, hx - 0.5 * wt]):
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.27))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([float(xe), 0.0, cz]),
                    u_axis=np.array([0.0, 1.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([1.0, 0.0, 0.0]),
                    outer_w=2.0 * (hy - wt),
                    outer_h=(h_total - 2.0 * wt),
                    hole_radius=r_h,
                    thickness=wt,
                    num_sectors=10,
                )
            )
            if idx_e in (0, 2):
                ns = -1.0 if idx_e == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"hull_end_manhole_{idx_e}",
                        shape="circle",
                        center=[float(xe), 0.0, float(cz)],
                        entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_h),
                        height=float(2.0 * r_h),
                        wall_thickness=wt,
                        cavity_depth=float(hx * 0.95),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    else:
        # cellular_box_girder（顶孔对准前后两舱中心 ±0.66*hx，彻底避开 ±0.33*hx 处的内部隔框！）
        parts.append(manifold_box(np.array([-hx, -hy * 1.08, z_bot]), np.array([hx, hy * 1.08, z_bot + wt])))
        for xi_i, xc in enumerate([-hx * 0.66, hx * 0.66]):
            r_top = float(np.clip(hy * 0.34, 0.25, 0.285))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([xc, 0.0, z_top - 0.5 * wt]),
                    u_axis=np.array([1.0, 0.0, 0.0]),
                    v_axis=np.array([0.0, 1.0, 0.0]),
                    n_axis=np.array([0.0, 0.0, 1.0]),
                    outer_w=hx * 0.68,
                    outer_h=2.0 * hy * 1.08,
                    hole_radius=r_top,
                    thickness=wt,
                    num_sectors=10,
                )
            )
            portals.append(
                PortalSpec(
                    portal_id=pid,
                    name=f"girder_deck_hole_{xi_i}",
                    shape="circle",
                    center=[float(xc), 0.0, float(z_top - 0.5 * wt)],
                    entry_normal=[0.0, 0.0, 1.0],
                    tangent_u=[1.0, 0.0, 0.0],
                    tangent_v=[0.0, 1.0, 0.0],
                    width=float(2.0 * r_top),
                    height=float(2.0 * r_top),
                    wall_thickness=wt,
                    cavity_depth=float(h_total * 0.80),
                    cavity_bbox_min=inner_min,
                    cavity_bbox_max=inner_max,
                )
            )
            pid += 1
        # 顶盖中央实心段封口（严丝合缝连接前后两块顶板）
        parts.append(
            manifold_box(
                np.array([-hx * 0.32, -hy * 1.08, z_top - wt]),
                np.array([hx * 0.32, hy * 1.08, z_top]),
            )
        )

        bay_xs = np.linspace(-hx, hx, 4)
        for side in (-1.0, 1.0):
            y_web = side * (hy - 0.5 * wt)
            for bi in range(3):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                r_web = float(np.clip(min(bx1 - bx0, h_total - 2.0 * wt) * 0.31, 0.275, 0.295))
                parts.extend(
                    build_panel_with_circular_hole(
                        center=np.array([bcx, y_web, cz]),
                        u_axis=np.array([1.0, 0.0, 0.0]),
                        v_axis=np.array([0.0, 0.0, 1.0]),
                        n_axis=np.array([0.0, side, 0.0]),
                        outer_w=(bx1 - bx0),
                        outer_h=(h_total - 2.0 * wt),
                        hole_radius=r_web,
                        thickness=wt,
                        num_sectors=10,
                    )
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"girder_{'r' if side > 0 else 'l'}_webhole_{bi}",
                        shape="circle",
                        center=[bcx, float(y_web), float(cz)],
                        entry_normal=[0.0, float(side), 0.0],
                        tangent_u=[1.0, 0.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_web),
                        height=float(2.0 * r_web),
                        wall_thickness=wt,
                        cavity_depth=float(hy * 1.75),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1

        for idx_r, xr in enumerate([-hx + 0.5 * wt, bay_xs[1], bay_xs[2], hx - 0.5 * wt]):
            r_rib = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.27))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([float(xr), 0.0, cz]),
                    u_axis=np.array([0.0, 1.0, 0.0]),
                    v_axis=np.array([0.0, 0.0, 1.0]),
                    n_axis=np.array([1.0, 0.0, 0.0]),
                    outer_w=2.0 * (hy - wt),
                    outer_h=(h_total - 2.0 * wt),
                    hole_radius=r_rib,
                    thickness=wt,
                    num_sectors=10,
                )
            )
            if idx_r in (0, 3):
                ns = -1.0 if idx_r == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"girder_end_hole_{idx_r}",
                        shape="circle",
                        center=[float(xr), 0.0, float(cz)],
                        entry_normal=[ns, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_rib),
                        height=float(2.0 * r_rib),
                        wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 1.0),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    combined = union_manifolds(parts)
    if combined is None:
        return [], trimesh.Trimesh(), [], [], [], (0.0, 0.0)
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    max_open = max((max(p.width, p.height) for p in portals), default=0.0)
    return parts, manifold_to_trimesh(combined), exact_hulls, portals, corners, (float(max_open), 0.14)


def generate_industrial_csg_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    _, mesh, hulls, _, _, _ = generate_industrial_shell(guide, rng)
    return mesh, hulls
