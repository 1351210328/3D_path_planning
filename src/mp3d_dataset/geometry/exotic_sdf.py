"""
谱系 C（v5）：高分辨率多尺度 C2 微雕封闭奇异装甲外壳 + 紧致窄隧道生成器（Multi-Scale C2 Exotic Armor）。

v5 核心升级：
1. 全面保留 v3/v4 100% 封闭厚壁装甲壳、2~8 个弹性离散紧致隧道（壁距 >= 0.08m）与 3D 体素大开口硬门禁
   （`verify_no_huge_openings`：单口 <= 0.66m、总开口占比 <= 26%）；
2. 将基础体素网格分辨率默认升级至 `84~88`（彻底消除旧版 `grid_res=56` 的粗糙低频阶梯与气球平滑感）；
3. Stage 2 叠加 F6 奇异体多尺度 C2 微雕层：
   - F1 全部紧致隧道喉颈外缘圆润包边卷唇 + 两端收尾光滑内凹压窝（洞内净径零侵占！）；
   - F2 沿奇异雕塑内外曲面紧密贴合包裹的非结构化域扭曲冷却/排水凹槽（带微隆肩唇与水滴渐消收口）及仿生微肋；
   - F3 外装甲曲面散落非结构化铸造凸台与定位压窝；
   - F5 洞口归零多频各向异性高频低幅微起伏场！
"""

from __future__ import annotations

import heapq
from typing import List, Tuple

import coacd
import manifold3d as m3d
import numpy as np
import trimesh
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import InteriorCornerZone, PortalSpec
from .anti_imprint import manifold_box
from .micro_details import (
    HemmingBeadSpec,
    HighFreqInteriorCorrugationSpec,
    MicroDetailPlan,
    OrganicBossDimpleSpec,
    SharpInteriorCreaseSpec,
    StampedChannelSpec,
    UndulationSpec,
    apply_micro_details_to_mesh,
    compute_surface_detail_audit,
    sample_circular_arc_segments,
    smax_c2,
    smin_c2,
)

coacd.set_log_level("error")


def _sample_discrete_tight_portals(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    min_wall_gap_m: float | None = None,
    target_num_portals: int | None = None,
) -> Tuple[List[PortalSpec], float]:
    """
    v4/v5 弹性多孔位布局采样器（Flexible Portal Count 2~8 & Flexible Wall Spacing 0.10~0.38m）：
    严格保持单孔面积/口径上限不变（直径 0.54~0.61m，绝不合并成大豁口！），
    同时灵活取值孔数与相邻孔洞实心壁净距。
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    inner_min = [float(-hx + 0.08), float(-hy + 0.08), float(cz - hz + 0.08)]
    inner_max = [float(hx - 0.08), float(hy - 0.08), float(cz + hz - 0.08)]

    if min_wall_gap_m is None:
        min_wall_gap_m = float(rng.choice([0.12, 0.16, 0.20, 0.26, 0.32]))
    len_x = 2.0 * hx
    if target_num_portals is None:
        if len_x < 3.15:
            target_num_portals = int(rng.choice([4, 5], p=[0.55, 0.45]))
        elif len_x >= 4.55:
            target_num_portals = int(rng.choice([7, 8, 9], p=[0.35, 0.40, 0.25]))
        else:
            target_num_portals = int(rng.choice([5, 6, 7], p=[0.30, 0.45, 0.25]))

    diam_base = float(rng.uniform(0.55, 0.60))
    side_step = diam_base + min_wall_gap_m + float(rng.uniform(0.02, 0.06))
    max_per_side = max(1, min(4 if len_x >= 4.55 else 3, int(np.floor((len_x * 0.82 - diam_base) / max(0.35, side_step))) + 1))

    side_xs: List[float] = []
    if max_per_side == 1:
        side_xs = [float(rng.uniform(-0.18, 0.18) * hx)]
    elif max_per_side == 2:
        half_span = min(hx * 0.62, max(0.5 * side_step, float(rng.uniform(0.50, 0.68)) * side_step))
        side_xs = [-half_span, half_span]
    elif max_per_side == 3:
        span_step = min(hx * 0.58, side_step)
        side_xs = [-span_step, 0.0, span_step]
    else:
        side_xs = np.linspace(-hx * 0.68, hx * 0.68, 4).tolist()

    # v5.3: 保障前后半腔与左右两侧均有成对孔洞（从几何源头杜绝仅单侧或单半腔开孔导致路径不均匀！）
    must_have = [
        ("exotic_left_0", [side_xs[0], -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ("exotic_right_0", [side_xs[0], hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ]
    if len(side_xs) >= 2:
        must_have.extend([
            ("exotic_left_last", [side_xs[-1], -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ("exotic_right_last", [side_xs[-1], hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ])

    extra_pool = []
    # 优先补足前后端孔（便于前后站位机械臂从 +X/-X 端面直穿入腔！）
    end_portals = [
        ("exotic_front_portal", [hx * 0.94, float(rng.uniform(-0.10, 0.10)), cz + float(rng.uniform(-0.04, 0.04))], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ("exotic_rear_portal", [-hx * 0.94, float(rng.uniform(-0.10, 0.10)), cz + float(rng.uniform(-0.04, 0.04))], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ]
    rng.shuffle(end_portals)
    for idx_x in range(1, max(1, len(side_xs) - 1)):
        x_val = side_xs[idx_x]
        extra_pool.append(
            (f"exotic_left_{idx_x}", [x_val, -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        )
        extra_pool.append(
            (f"exotic_right_{idx_x}", [x_val, hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        )
    extra_pool.append(
        ("exotic_top_portal", [float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.08, 0.08)), cz + hz * 0.94], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    )
    rng.shuffle(extra_pool)
    chosen_raw = must_have + end_portals + extra_pool

    portals: List[PortalSpec] = []
    for name, center, n, tu, tv in chosen_raw:
        if len(portals) >= target_num_portals:
            break
        diam = float(np.clip(diam_base + rng.uniform(-0.02, 0.02), 0.54, 0.61))
        r_new = 0.5 * diam
        c_new = np.asarray(center, dtype=np.float64)

        too_close = False
        eff_gap = max(0.085, min_wall_gap_m * 0.92)
        for prev in portals:
            c_prev = np.asarray(prev.center, dtype=np.float64)
            r_prev = 0.5 * prev.width
            if float(np.linalg.norm(c_new - c_prev)) < (r_new + r_prev + eff_gap):
                too_close = True
                break
        if too_close:
            continue

        depth = float(hy * 1.45 if abs(n[1]) > 0.5 else (hz * 1.25 if abs(n[2]) > 0.5 else hx * 1.35))
        portals.append(
            PortalSpec(
                portal_id=len(portals),
                name=name,
                shape="circle",
                center=[float(v) for v in center],
                entry_normal=[float(v) for v in n],
                tangent_u=[float(v) for v in tu],
                tangent_v=[float(v) for v in tv],
                width=diam,
                height=diam,
                wall_thickness=0.20,
                cavity_depth=depth,
                cavity_bbox_min=inner_min,
                cavity_bbox_max=inner_max,
            )
        )
    return portals, float(min_wall_gap_m)


def _build_exotic_corner_zones(guide: GuideWorkspace) -> List[InteriorCornerZone]:
    """在奇异封闭洞窟的内腔四周深角落注册结构化角落锚区。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    ix, iy, iz = hx * 0.78, hy * 0.74, hz * 0.72
    zones: List[InteriorCornerZone] = []

    for y_sign, y_tag in [(-1.0, "left"), (1.0, "right")]:
        for z_sign, z_tag in [(1.0, "upper"), (-1.0, "lower")]:
            for x_seg, (x0, x1) in [("front", (0.05, ix * 0.88)), ("rear", (-ix * 0.88, -0.05))]:
                bis = np.array([0.0, -y_sign, -z_sign], dtype=np.float64)
                bis /= np.linalg.norm(bis)
                zones.append(
                    InteriorCornerZone(
                        name=f"exotic_{y_tag}_{z_tag}_{x_seg}_corner",
                        p0=[float(x0), float(y_sign * iy), float(cz + z_sign * iz)],
                        p1=[float(x1), float(y_sign * iy), float(cz + z_sign * iz)],
                        bisector_in=bis.tolist(),
                        wall_normal_a=[0.0, float(-y_sign), 0.0],
                        wall_normal_b=[0.0, 0.0, float(-z_sign)],
                        corner_side=[0.0, float(y_sign), 0.0],
                        is_interior=True,
                        prefer_cross_body=True,
                    )
                )
        bis_long = np.array([0.0, -y_sign, -1.0], dtype=np.float64)
        bis_long /= np.linalg.norm(bis_long)
        zones.append(
            InteriorCornerZone(
                name=f"exotic_{y_tag}_long_roof_crease",
                p0=[float(-ix * 0.78), float(y_sign * iy * 0.94), float(cz + iz * 0.92)],
                p1=[float(ix * 0.78), float(y_sign * iy * 0.94), float(cz + iz * 0.92)],
                bisector_in=bis_long.tolist(),
                wall_normal_a=[0.0, float(-y_sign), 0.0],
                wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(y_sign), 0.0],
                is_interior=True,
                prefer_cross_body=False,
            )
        )

    for x_sign, x_tag in [(1.0, "front"), (-1.0, "rear")]:
        for y_sign, y_tag in [(-1.0, "left"), (1.0, "right")]:
            bis = np.array([-x_sign, -y_sign, -0.5], dtype=np.float64)
            bis /= np.linalg.norm(bis)
            zones.append(
                InteriorCornerZone(
                    name=f"exotic_{x_tag}_{y_tag}_L_pocket",
                    p0=[float(x_sign * ix * 0.92), float(y_sign * iy * 0.25), float(cz + iz * 0.85)],
                    p1=[float(x_sign * ix * 0.92), float(y_sign * iy * 0.90), float(cz - iz * 0.10)],
                    l_bend_point=[float(x_sign * ix * 0.92), float(y_sign * iy * 0.88), float(cz + iz * 0.78)],
                    bisector_in=bis.tolist(),
                    wall_normal_a=[float(-x_sign), 0.0, 0.0],
                    wall_normal_b=[0.0, float(-y_sign), 0.0],
                    corner_side=[0.0, float(y_sign), 0.0],
                    is_interior=True,
                    prefer_cross_body=True,
                )
            )
    return zones


def verify_no_huge_openings(
    phi_final: np.ndarray,
    d_outer_skin: np.ndarray,
    wall_t: float,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    max_allowed_opening_m: float = 0.66,
    max_open_area_ratio: float = 0.26,
    min_openings: int = 2,
) -> Tuple[bool, float, float, int]:
    """3D 体素外装甲芯层大开口审计门禁（单口跨度 <= 0.66m 且开口面积占比 <= 26%）。"""
    Z_grid = zs[None, None, :]
    lo_band = -wall_t * 0.72
    hi_band = -wall_t * 0.28
    shell_band = (d_outer_skin >= lo_band) & (d_outer_skin <= hi_band) & (Z_grid >= zs[0] + 0.18)
    total_band = int(np.sum(shell_band))
    if total_band < 50:
        return False, 9.9, 1.0, 0

    air_in_band = shell_band & (phi_final > 0.0)
    open_ratio = float(np.sum(air_in_band)) / float(total_band)
    labeled, n_comp = cc_label(air_in_band)
    if n_comp < min_openings:
        return False, 0.0, open_ratio, int(n_comp)

    max_span = 0.0
    valid_openings = 0
    for cid in range(1, n_comp + 1):
        ix, iy, iz = np.nonzero(labeled == cid)
        if len(ix) < 6:
            continue
        valid_openings += 1
        span_x = float(xs[ix.max()] - xs[ix.min()])
        span_y = float(ys[iy.max()] - ys[iy.min()])
        span_z = float(zs[iz.max()] - zs[iz.min()])
        comp_span = max(span_x, span_y, span_z)
        if comp_span > max_span:
            max_span = comp_span

    passed = (
        (max_span <= max_allowed_opening_m)
        and (open_ratio <= max_open_area_ratio)
        and (valid_openings >= min_openings)
    )
    return passed, float(max_span), float(open_ratio), int(valid_openings)


def _apply_portal_collars_and_tunnels(
    phi_sealed: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    portals: List[PortalSpec],
    wall_t: float,
) -> np.ndarray:
    """用严格 C2 `smin_c2`/`smax_c2` 熔接外凸厚壁喉颈套环并精准凿通窄圆孔隧道。"""
    phi = phi_sealed.copy()

    for p in portals:
        c = np.asarray(p.center, dtype=np.float64)
        n = np.asarray(p.entry_normal, dtype=np.float64)
        # 厚实圆润外凸喉颈套环（径向壁厚 120mm + 大倒角 k=0.052，彻底消除薄唇锯齿！）
        p0 = c + 0.052 * n
        p1 = c - (wall_t * 0.68) * n
        ab = p1 - p0
        ab2 = max(1e-8, float(np.dot(ab, ab)))
        wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
        t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
        d_rad = np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2)
        d_collar = d_rad - (0.5 * p.width + 0.118)
        phi = smin_c2(phi, d_collar, k=0.052)

    for p in portals:
        c = np.asarray(p.center, dtype=np.float64)
        n = np.asarray(p.entry_normal, dtype=np.float64)
        p0 = c + 0.36 * n
        p1 = c - (wall_t + 0.30) * n
        ab = p1 - p0
        ab2 = max(1e-8, float(np.dot(ab, ab)))
        wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
        t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
        d_rad = np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2)
        depth_in = -((X - c[0]) * n[0] + (Y - c[1]) * n[1] + (Z - c[2]) * n[2])
        inner_flare = np.clip((depth_in - wall_t * 0.72) * 0.35, 0.0, 0.075)
        d_tun = d_rad - (0.5 * p.width + inner_flare)
        # 温和 C2 入口倒圆 k=0.034，使圆洞口唇如精密机加工般丝滑无毛刺！
        phi = smax_c2(phi, -d_tun, k=0.034)

    return phi


def _build_exotic_micro_detail_plan(
    mesh: trimesh.Trimesh,
    guide: GuideWorkspace,
    portals: List[PortalSpec],
    wall_t: float,
    rng: np.random.Generator,
) -> MicroDetailPlan:
    """
    F6 奇异雕塑多尺度微细节配方生成器：
    自动将冷却/排水凹槽曲线、仿生加强微肋与铸造凸台压窝紧贴投影至奇异曲面外装甲与内腔壁！
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    VN = np.asarray(mesh.vertex_normals, dtype=np.float64)
    v_tree = cKDTree(V)

    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    p_centers = np.array([p.center for p in portals], dtype=np.float64) if portals else np.zeros((0, 3))

    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []

    # 1. F1: 全部隧道喉颈外侧凸肩圆润滚边突起 + 两端收尾光滑内凹压窝
    # （严格位于喉颈外肩部 r = R + 122mm 处，并用 preferred_normal=pn 选通外端面，绝不拉扯洞内薄唇！）
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pu = np.asarray(p.tangent_u, dtype=np.float64)
        pv = np.asarray(p.tangent_v, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        r_lip = 0.5 * p.width + 0.118
        segs = sample_circular_arc_segments(
            pc + 0.010 * pn, pu, pv, radius=r_lip, n_arcs=2, arc_span_rad=2.12,
            phase_offset=float(rng.uniform(0.15, 1.15)), n_pts=18,
        )
        for si, raw_seg in enumerate(segs):
            _, nn_i = v_tree.query(raw_seg)
            snapped = V[nn_i]
            hemming_beads.append(
                HemmingBeadSpec(
                    name=f"exotic_collar_hem_{p.name}_{si}",
                    polyline=snapped,
                    preferred_normal=pn,
                    bead_amp_m=float(rng.uniform(0.013, 0.018)),
                    bead_half_width_m=float(rng.uniform(0.032, 0.042)),
                    recess_amp_m=float(rng.uniform(0.011, 0.015)),
                    recess_radius_m=float(rng.uniform(0.040, 0.052)),
                    ramp_len_m=0.062,
                    warp_amp_m=0.008,
                )
            )

    # 2. F2 / F4: 沿奇异曲面紧密贴合的 8 条非结构化工艺凹槽与仿生加强微肋（覆盖顶脊/侧翼/内底壁）
    def _snap_curve(raw_pts: np.ndarray) -> np.ndarray:
        _, idx = v_tree.query(raw_pts)
        snapped = V[idx]
        # 轻度沿折线平滑，保持贴面且连贯
        if len(snapped) >= 5:
            sm = snapped.copy()
            sm[1:-1] = 0.25 * snapped[:-2] + 0.50 * snapped[1:-1] + 0.25 * snapped[2:]
            return sm
        return snapped

    # (a) 顶部双侧纵向冷却凹槽 + 中央仿生脊肋（曲面全向生效，避免被倾斜法向截断！）
    xs_top = np.linspace(-hx * 0.74, hx * 0.74, 24)
    for y_fac, amp_val, tag_t in [(-0.46, -0.024, "groove_l"), (0.46, -0.024, "groove_r"), (0.0, 0.018, "spine_rib")]:
        raw_c = np.column_stack([
            xs_top,
            np.full_like(xs_top, hy * y_fac) + 0.08 * np.sin(2.4 * xs_top),
            np.full_like(xs_top, cz + hz + 0.08),
        ])
        stamped_channels.append(
            StampedChannelSpec(
                name=f"exotic_top_{tag_t}",
                polyline=_snap_curve(raw_c),
                preferred_normal=None,
                amp_m=amp_val,
                shoulder_amp_m=-0.30 * amp_val,
                half_width_m=float(rng.uniform(0.062, 0.082)),
                end_taper_m=0.13,
                warp_amp_m=0.016,
            )
        )

    # (b) 两侧曲壁斜向仿生加强筋与工艺导流槽（避开洞口中心区域）
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for z_off, amp_s, tag_s in [(hz * 0.44, 0.018, "upper_rib"), (-hz * 0.42, -0.022, "lower_channel")]:
            xs_s = np.linspace(-hx * 0.72, hx * 0.72, 22)
            zs_s = cz + z_off + 0.07 * np.cos(2.6 * xs_s + side)
            raw_s = np.column_stack([xs_s, np.full_like(xs_s, side * (hy + 0.08)), zs_s])
            stamped_channels.append(
                StampedChannelSpec(
                    name=f"exotic_side_{stag}_{tag_s}",
                    polyline=_snap_curve(raw_s),
                    preferred_normal=None,
                    amp_m=amp_s,
                    shoulder_amp_m=-0.30 * amp_s,
                    half_width_m=0.066,
                    end_taper_m=0.12,
                    warp_amp_m=0.016,
                )
            )

    # (c) 内腔底壁双条工艺导向凹槽（丰富内腔壁面非结构化几何！）
    xs_in = np.linspace(-hx * 0.62, hx * 0.62, 18)
    for side in (-1.0, 1.0):
        raw_in = np.column_stack([xs_in, np.full_like(xs_in, side * hy * 0.36), np.full_like(xs_in, cz - hz + wall_t + 0.02)])
        stamped_channels.append(
            StampedChannelSpec(
                name=f"exotic_inner_floor_groove_{'r' if side > 0 else 'l'}",
                polyline=_snap_curve(raw_in),
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                amp_m=-0.021,
                shoulder_amp_m=0.006,
                half_width_m=0.064,
                end_taper_m=0.10,
                warp_amp_m=0.014,
            )
        )

    # 3. F3: 外装甲清净区散落 14 个非结构化铸造安装凸台与同心/偏心定位压窝
    out_mask = V[:, 2] > (cz - hz + 0.16)
    cand_vids = np.nonzero(out_mask)[0]
    if len(cand_vids) > 200:
        rng.shuffle(cand_vids)
        placed_boss_pts: List[np.ndarray] = []
        for vid in cand_vids[:3200]:
            if len(boss_dimples) >= 14:
                break
            pt = V[vid]
            n_v = VN[vid]
            rad_dir = pt - np.array([0.0, 0.0, cz])
            if float(np.dot(rad_dir, n_v)) < 0.15:
                continue
            if len(p_centers) > 0 and float(np.min(np.linalg.norm(p_centers - pt[None, :], axis=1))) < 0.42:
                continue
            if any(float(np.linalg.norm(pt - prev)) < 0.40 for prev in placed_boss_pts):
                continue
            ref = np.array([0.0, 0.0, 1.0]) if abs(n_v[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            tu = np.cross(n_v, ref)
            tu /= max(1e-8, float(np.linalg.norm(tu)))
            tv = np.cross(n_v, tu)
            tv /= max(1e-8, float(np.linalg.norm(tv)))
            boss_dimples.append(
                OrganicBossDimpleSpec(
                    name=f"exotic_cast_boss_{len(boss_dimples)}",
                    center=pt.copy(),
                    preferred_normal=n_v.copy(),
                    tangent_u=tu,
                    tangent_v=tv,
                    radius_u_m=float(rng.uniform(0.095, 0.135)),
                    radius_v_m=float(rng.uniform(0.080, 0.115)),
                    boss_amp_m=float(rng.uniform(0.016, 0.022)),
                    dimple_amp_m=float(rng.uniform(0.011, 0.016)),
                    dimple_radius_m=float(rng.uniform(0.038, 0.052)),
                    dimple_offset_uv=(float(rng.uniform(-0.014, 0.014)), float(rng.uniform(-0.014, 0.014))),
                    warp_amp_m=0.015,
                )
            )
            placed_boss_pts.append(pt.copy())

    # 2.5 F7 (v5.1): 奇异体内部高复杂度锐角/直角 V 型深接缝凹槽（内底、内顶、两侧内壁与前后内端壁！）
    sharp_creases: List[SharpInteriorCreaseSpec] = []
    # 沿内腔上下左右 4 条主要内折角走廊刻出锋利 60°~88° V 型接缝深谷，供强制 Phase 0 路径深入锐角内部！
    xs_ic = np.linspace(-hx * 0.68, hx * 0.68, 20)
    for y_s in (-1.0, 1.0):
        for z_s, tag_z in [(-1.0, "floor"), (1.0, "ceil")]:
            raw_v = np.column_stack([
                xs_ic,
                np.full_like(xs_ic, y_s * hy * 0.72),
                np.full_like(xs_ic, cz + z_s * hz * 0.72),
            ])
            n_pref = np.array([0.0, -y_s * 0.707, -z_s * 0.707], dtype=np.float64)
            sharp_creases.append(
                SharpInteriorCreaseSpec(
                    name=f"exotic_inner_acute_v_{'r' if y_s > 0 else 'l'}_{tag_z}",
                    polyline=_snap_curve(raw_v),
                    preferred_normal=n_pref,
                    depth_m=float(rng.uniform(0.025, 0.032)),
                    half_width_m=float(rng.uniform(0.024, 0.030)),
                    shoulder_amp_m=0.006,
                    end_taper_m=0.055,
                    warp_amp_m=0.009,
                    eps=0.012,
                )
            )
    # 沿内腔前后中部两条环向内壁刻出竖向/斜向锐角折槽
    for x_s, xtag in [(-0.42, "rear_ring"), (0.42, "front_ring")]:
        angs_r = np.linspace(-0.78 * np.pi, 0.78 * np.pi, 18)
        raw_ring = np.column_stack([
            np.full_like(angs_r, x_s * hx),
            hy * 0.76 * np.sin(angs_r),
            cz + hz * 0.72 * np.cos(angs_r),
        ])
        sharp_creases.append(
            SharpInteriorCreaseSpec(
                name=f"exotic_inner_ring_v_{xtag}",
                polyline=_snap_curve(raw_ring),
                preferred_normal=None,
                depth_m=float(rng.uniform(0.024, 0.030)),
                half_width_m=0.026,
                shoulder_amp_m=0.006,
                end_taper_m=0.055,
                warp_amp_m=0.009,
                eps=0.012,
            )
        )

    return MicroDetailPlan(
        hemming_beads=hemming_beads,
        stamped_channels=stamped_channels,
        boss_dimples=boss_dimples,
        sharp_interior_creases=sharp_creases,
        undulation=UndulationSpec(
            seed=int(rng.integers(0, 2**31 - 1)),
            amp_m=float(rng.uniform(0.0085, 0.0125)),
            wavelengths_m=(0.35, 0.22, 0.14),
            portal_clear_margin_m=0.060,
        ),
        interior_corrugation=HighFreqInteriorCorrugationSpec(
            seed=int(rng.integers(0, 2**31 - 1)),
            cavity_center=np.array([0.0, 0.0, cz], dtype=np.float64),
            amp_m=float(rng.uniform(0.019, 0.024)),
            wavelengths_m=(0.110, 0.074, 0.052),
            portal_clear_margin_m=0.062,
        ),
        wall_thickness_m=wall_t,
    )


def generate_exotic_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    grid_res: int = 84,
    coacd_threshold: float = 0.068,
    max_convex_hull: int = 64,
    enable_v5_micro_details: bool = True,
    detail_strength: float = 1.0,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """
    生成 v5 高分辨率多尺度 C2 微雕封闭奇异装甲主壳体（严格过体素大开口审计门禁）、凸包群、孔洞与内角锚区。

    返回：(visual_mesh, exact_hulls, portals, corner_zones, (max_opening_m, open_area_ratio))
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    pad = 0.22
    xmin, xmax = -hx - pad, hx + pad
    ymin, ymax = -hy - pad, hy + pad
    zmin, zmax = 0.0, cz + hz + pad

    eff_res = max(int(grid_res), 76) if enable_v5_micro_details else int(grid_res)
    span = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float64)
    voxel_size = float(np.max(span) / max(44, eff_res - 1))
    nx = max(38, min(eff_res, int(np.ceil(span[0] / voxel_size)) + 1))
    ny = max(38, min(eff_res, int(np.ceil(span[1] / voxel_size)) + 1))
    nz = max(38, min(eff_res, int(np.ceil(span[2] / voxel_size)) + 1))

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(zmin, zmax, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    subtype = guide.topology_subtype
    portals, _ = _sample_discrete_tight_portals(guide, rng)
    corner_zones = _build_exotic_corner_zones(guide)

    enx = X / max(hx, 0.3)
    eny = Y / max(hy, 0.3)
    enz = (Z - cz) / max(hz, 0.3)
    p4 = (np.abs(enx) ** 4 + np.abs(eny) ** 4 + np.abs(enz) ** 4) ** 0.25
    d_outer_base = (p4 - 1.0) * ((hx + hy + hz) / 3.0)
    wall_t = float(rng.uniform(0.098, 0.118))

    if subtype == "gyroid_monolith":
        ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
        outer_ripple = 0.056 * (
            np.sin(2.5 * X + ph[0]) * np.cos(2.5 * Y + ph[1])
            + 0.65 * np.cos(2.4 * (Z - cz) + ph[2])
        )
        d_skin = d_outer_base + outer_ripple
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))

        k_g = float(rng.uniform(2.2, 2.7))
        tpms = (
            np.sin(k_g * X + ph[0]) * np.cos(k_g * Y + ph[1])
            + np.sin(k_g * Y + ph[1]) * np.cos(k_g * (Z - cz) + ph[2])
            + np.sin(k_g * (Z - cz) + ph[2]) * np.cos(k_g * X + ph[0])
        )
        d_tpms_ribs = (np.abs(tpms) - 0.30) / (k_g * 1.15)
        d_outer_gyroid = np.maximum(np.maximum(d_tpms_ribs, d_skin - 0.13), -(d_skin + wall_t * 0.45))
        d_core_clear = np.sqrt((X / (hx * 0.86)) ** 2 + (Y / (hy * 0.84)) ** 2 + ((Z - cz) / (hz * 0.82)) ** 2) - 1.0
        d_inner_gyroid = np.maximum(np.maximum(d_tpms_ribs, d_skin + wall_t - 0.03), -d_core_clear * 0.35)
        phi_sealed = smin_c2(smin_c2(phi_armor, d_outer_gyroid, k=0.055), d_inner_gyroid, k=0.045)

    elif subtype == "torus_knot_vault":
        d_skin = d_outer_base + 0.05
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))

        t = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        p_k, q_k = int(rng.choice([2, 3])), int(rng.choice([3, 5]))
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        kx = (hx * 0.86 + hx * 0.16 * np.cos(q_k * t)) * np.cos(p_k * t)
        ky = (hy * 0.86 + hy * 0.16 * np.cos(q_k * t)) * np.sin(p_k * t)
        kz = cz + hz * 0.84 * np.sin(q_k * t)
        kpts = np.column_stack([kx, ky, kz])
        d_knot = np.full(len(pts), 1e6, dtype=np.float64)
        for i0 in range(0, len(pts), 4096):
            i1 = min(len(pts), i0 + 4096)
            d_knot[i0:i1] = np.min(np.linalg.norm(pts[i0:i1, None, :] - kpts[None, :, :], axis=2), axis=1) - 0.19
        d_knot_ext = np.maximum(d_knot.reshape(X.shape), -(d_skin + wall_t * 0.65))
        phi_sealed = smin_c2(phi_armor, d_knot_ext, k=0.085)

    elif subtype == "swiss_cavern":
        d_skin = d_outer_base.copy()
        for _ in range(8):
            bx = float(rng.uniform(-hx * 0.72, hx * 0.72))
            by = float(rng.uniform(-hy * 0.62, hy * 0.62))
            bz = float(cz + rng.uniform(-hz * 0.62, hz * 0.62))
            rad = float(rng.uniform(0.24, 0.36))
            d_b = np.sqrt((X - bx) ** 2 + (Y - by) ** 2 + (Z - bz) ** 2) - rad
            d_skin = smin_c2(d_skin, d_b, k=0.16)

        phi_armor = np.maximum(d_skin, -(d_skin + wall_t + 0.015))
        for _ in range(10):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            z_d = float(cz + rng.uniform(-hz * 0.65, hz * 0.65))
            cx_d = float(hx * 1.02 * np.cos(ang))
            cy_d = float(hy * 1.02 * np.sin(ang))
            if any(np.linalg.norm(np.array([cx_d, cy_d, z_d]) - np.asarray(p.center)) < 0.48 for p in portals):
                continue
            r_dimp = float(rng.uniform(0.14, 0.21))
            d_sphere = np.sqrt((X - cx_d) ** 2 + (Y - cy_d) ** 2 + (Z - z_d) ** 2) - r_dimp
            d_shallow_cut = np.minimum(-d_sphere, d_skin + 0.030)
            phi_armor = smax_c2(phi_armor, d_shallow_cut, k=0.028)
        phi_sealed = phi_armor

    else:
        wave = 0.055 * (np.cos(3.4 * X) + np.cos(3.4 * Y) + np.cos(3.4 * (Z - cz)))
        d_skin = d_outer_base + wave
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))

        for _ in range(6):
            R = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
            dx, dy, dz = X, Y, Z - cz
            lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
            ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
            lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz
            R_maj = float(rng.uniform(0.85, 1.12) * min(hx, hy, hz))
            q_xy = np.sqrt(lx * lx + ly * ly) - R_maj
            d_ring = np.sqrt(q_xy * q_xy + lz * lz) - float(rng.uniform(0.11, 0.15))
            d_ring_shell = np.maximum(d_ring, -(d_skin + wall_t * 0.80))
            phi_armor = smin_c2(phi_armor, d_ring_shell, k=0.065)
        phi_sealed = phi_armor

    # v5.1 奇异体内部高复杂度锐角/折肋结构（打破内腔过于光滑的“空心蛋壳”，同时保留宽敞中央跨腔作业走廊！）：
    # 1) 内腔四周贴壁高频 V 型折肋/人字形尖角加强筋（k_in ≈ 9.2 rad/m，波长 ~95mm，内伸 45~58mm，
    #    采用极小倒角 k=0.010m 与内壁交汇，直接构造出大量 65°~95° 锐角/直角内凹接缝谷底！）；
    # 2) 内腔前后 2 道阶梯环向隔框肋（避开中央跨腔穿洞走廊，制造深直角内折口袋！）。
    d_core_open = (
        np.sqrt((X / (hx * 0.73)) ** 2 + (Y / (hy * 0.71)) ** 2 + ((Z - cz) / (hz * 0.70)) ** 2) - 1.0
    ) * (min(hx, hy, hz) * 0.72)
    ph_in = rng.uniform(0.0, 2.0 * np.pi, size=3)
    k_in = float(rng.uniform(8.8, 11.4))
    # 高频锐折波肋（严格限制在内壁内侧 0~56mm 浅带，绝不切穿外装甲、绝不堵塞中央跨腔走廊！）
    wave_in = (
        np.abs(np.sin(k_in * X + 0.45 * np.cos(k_in * 0.7 * Y) + ph_in[0]))
        + 0.75 * np.abs(np.sin(k_in * 0.9 * (Z - cz) + 0.40 * np.sin(k_in * 0.6 * X) + ph_in[1]))
    )
    d_inner_flutes = (0.50 - wave_in) / (k_in * 1.15)
    d_flute_shell = np.maximum(
        np.maximum(d_inner_flutes, -(d_skin + wall_t + 0.056)),
        np.maximum(d_skin + wall_t * 0.68, -d_core_open),
    )
    phi_sealed = smin_c2(phi_sealed, d_flute_shell, k=0.010)

    # 两道带锐角根部的内腔前后环向隔框肋（保留中央宽阔通道，确保双孔/三孔机械臂轻松突破 100+ 路径！）
    for x_rib in (-hx * 0.46, hx * 0.46):
        d_rib_x = np.maximum(
            np.abs(X - x_rib) - 0.052,
            np.maximum(d_skin + wall_t * 0.62, -d_core_open + 0.01),
        )
        phi_sealed = smin_c2(phi_sealed, d_rib_x, k=0.010)

    # 保持原有顶部中央加强筋
    d_inner_rib = np.maximum(
        np.maximum(np.abs(X) - 0.075, np.abs(Y) - hy * 0.85),
        np.maximum(Z - (cz + hz * 0.88), (cz + hz * 0.68) - Z),
    )
    phi_sealed = smin_c2(phi_sealed, np.maximum(d_inner_rib, d_skin + 0.04), k=0.014)

    phi_final = _apply_portal_collars_and_tunnels(phi_sealed, X, Y, Z, portals, wall_t=wall_t)

    d_base_pad = np.full_like(phi_final, 1e6)
    for sx in (-hx * 0.58, hx * 0.58):
        for sy in (-hy * 0.58, hy * 0.58):
            d_leg = np.maximum(
                np.maximum(np.abs(X - sx) - 0.14, np.abs(Y - sy) - 0.14),
                np.maximum(0.05 - Z, Z - (cz - hz + 0.14)),
            )
            d_base_pad = np.minimum(d_base_pad, d_leg)
    phi_final = smin_c2(phi_final, d_base_pad, k=0.055)

    phi_final[0, :, :] = np.maximum(phi_final[0, :, :], 0.06)
    phi_final[-1, :, :] = np.maximum(phi_final[-1, :, :], 0.06)
    phi_final[:, 0, :] = np.maximum(phi_final[:, 0, :], 0.06)
    phi_final[:, -1, :] = np.maximum(phi_final[:, -1, :], 0.06)
    phi_final[:, :, 0] = np.maximum(phi_final[:, :, 0], 0.06)
    phi_final[:, :, -1] = np.maximum(phi_final[:, :, -1], 0.06)

    if float(np.min(phi_final)) >= -1e-4:
        return trimesh.Trimesh(), [], [], [], (9.9, 1.0)

    ok_open, max_open_m, open_ratio, _ = verify_no_huge_openings(
        phi_final, d_skin, wall_t, xs, ys, zs,
        max_allowed_opening_m=0.66, max_open_area_ratio=0.26, min_openings=min(2, len(portals))
    )
    if not ok_open:
        return trimesh.Trimesh(), [], [], [], (max_open_m, open_ratio)

    spacing = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0]))
    verts, faces, _, _ = marching_cubes(phi_final, level=0.0, spacing=spacing)
    verts = verts + np.array([xmin, ymin, zmin], dtype=np.float64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        comps.sort(key=lambda c: -len(c.faces))
        max_f = len(comps[0].faces)
        kept = [c for c in comps if len(c.faces) >= max(300, int(max_f * 0.12))]
        mesh = trimesh.util.concatenate(kept)

    # 轻度外表面匀化，内腔顶点保留 70% 原始锐利折肋！
    v_mc_raw = np.asarray(mesh.vertices, dtype=np.float64).copy()
    vn_mc = np.asarray(mesh.vertex_normals, dtype=np.float64)
    to_c_mc = np.array([0.0, 0.0, cz], dtype=np.float64)[None, :] - v_mc_raw
    to_c_mc /= np.maximum(np.linalg.norm(to_c_mc, axis=1, keepdims=True), 1e-6)
    is_int_mc = np.sum(vn_mc * to_c_mc, axis=1) > 0.25
    trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.295, iterations=3)
    if np.any(is_int_mc):
        v_sm_mc = np.asarray(mesh.vertices, dtype=np.float64)
        v_sm_mc[is_int_mc] = 0.70 * v_mc_raw[is_int_mc] + 0.30 * v_sm_mc[is_int_mc]
        mesh.vertices = v_sm_mc
    mesh.fix_normals()

    # 先基于基础流形极速构建兼容凸包群（~0.7s；实际精确碰撞由 BVHModelOBBRSS 直接在 v5 终态网格上执行！）
    mesh_for_hulls = mesh
    hulls: List[Tuple[np.ndarray, np.ndarray]] = []
    octant_ok = False
    try:
        m_full = m3d.Manifold(
            m3d.Mesh(
                vert_properties=np.asarray(mesh_for_hulls.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh_for_hulls.faces, dtype=np.uint32),
            )
        )
        if not m_full.is_empty():
            bmin, bmax = mesh_for_hulls.bounds[0] - 0.05, mesh_for_hulls.bounds[1] + 0.05
            side_portals = [p for p in portals if abs(p.entry_normal[1]) > 0.7]
            side_xs = sorted([p.center[0] for p in side_portals])
            raw_x_cuts = [float(bmin[0]), float(-hx * 0.78), float(hx * 0.78), float(bmax[0])]
            if len(side_xs) >= 2:
                x_r = float(np.mean(side_xs[: len(side_xs) // 2]))
                x_f = float(np.mean(side_xs[len(side_xs) // 2 :]))
                if (x_f - x_r) > 0.30:
                    raw_x_cuts.extend([x_r, 0.5 * (x_r + x_f), x_f])
                else:
                    raw_x_cuts.append(0.0)
            else:
                raw_x_cuts.append(0.0)
            raw_x_cuts = sorted(set(raw_x_cuts))
            x_cuts = [raw_x_cuts[0]]
            for xv in raw_x_cuts[1:]:
                if xv - x_cuts[-1] >= 0.10:
                    x_cuts.append(xv)
            x_cuts[-1] = float(bmax[0])

            x_rngs = [(x_cuts[i], x_cuts[i + 1]) for i in range(len(x_cuts) - 1)]
            y_rngs = [(float(bmin[1]), 0.0), (0.0, float(bmax[1]))]
            z_rngs = [(float(bmin[2]), float(cz)), (float(cz), float(bmax[2]))]

            raw_pieces: List[m3d.Manifold] = []
            for x0, x1 in x_rngs:
                for y0, y1 in y_rngs:
                    for z0, z1 in z_rngs:
                        box_oct = manifold_box(np.array([x0, y0, z0]), np.array([x1, y1, z1]))
                        piece = m_full ^ box_oct
                        if not piece.is_empty():
                            raw_pieces.append(piece)

            target_hulls = max(64, int(max_convex_hull))
            heap = []
            uid = 0

            def _push_comp(comp: m3d.Manifold, depth: int) -> None:
                nonlocal uid
                p_vol = float(comp.volume())
                if p_vol < 1e-5:
                    return
                pm = comp.to_mesh()
                pv = np.asarray(pm.vert_properties, dtype=np.float64)[:, :3]
                if len(pv) < 4:
                    return
                try:
                    ch = trimesh.convex.convex_hull(pv)
                except Exception:
                    return
                excess = max(0.0, float(ch.volume) - p_vol)
                uid += 1
                heapq.heappush(heap, (-excess, uid, depth, comp, pv, ch))

            for rp in raw_pieces:
                for comp in rp.decompose():
                    _push_comp(comp, 0)

            while heap and len(heap) < target_hulls:
                neg_ex, _, depth, comp, pv, ch = heap[0]
                if (-neg_ex) < 0.0012 or depth >= 3:
                    break
                heapq.heappop(heap)
                cen = np.mean(pv, axis=0)
                cov = np.cov((pv - cen).T)
                _, eigvecs = np.linalg.eigh(cov)
                axis = eigvecs[:, -1]
                axis = axis / max(1e-8, float(np.linalg.norm(axis)))
                pa, pb = comp.split_by_plane(axis.tolist(), float(np.dot(axis, cen)))
                pushed_any = False
                for sub in (pa, pb):
                    if not sub.is_empty():
                        for c in sub.decompose():
                            if float(c.volume()) > 1e-5:
                                _push_comp(c, depth + 1)
                                pushed_any = True
                if not pushed_any:
                    uid += 1
                    heapq.heappush(heap, (0.0, uid, 99, comp, pv, ch))

            sub_hulls = [
                (np.asarray(ch.vertices, dtype=np.float64), np.asarray(ch.faces, dtype=np.int32))
                for _, _, _, _, _, ch in heap
                if len(ch.vertices) >= 4 and len(ch.faces) >= 4
            ]
            if len(sub_hulls) >= 8:
                hulls = sub_hulls
                octant_ok = True
    except Exception:
        octant_ok = False

    if not octant_ok:
        coacd_mesh = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
        raw_hulls = coacd.run_coacd(
            coacd_mesh,
            threshold=0.055,
            max_convex_hull=int(max(48, max_convex_hull)),
            preprocess_mode="off",
            resolution=420,
            mcts_iterations=18,
            mcts_max_depth=2,
            seed=int(rng.integers(0, 100000)),
        )
        hulls = [
            (np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int32))
            for v, f in raw_hulls
            if len(v) >= 4 and len(f) >= 4
        ]

    # Stage 2: 叠加 F6 奇异体多尺度 C2 工艺微雕（洞口卷唇+端凹 / 冷却沟槽 / 仿生微肋 / 铸造凸台压窝 / 多频起伏）
    if enable_v5_micro_details:
        ex_plan = _build_exotic_micro_detail_plan(mesh, guide, portals, wall_t=wall_t, rng=rng)
        mesh, detail_stats = apply_micro_details_to_mesh(
            base_mesh=mesh,
            plan=ex_plan,
            portals=portals,
            seed=int(rng.integers(0, 2**31 - 1)),
            detail_strength=float(detail_strength),
            subdivide_rounds=1,
            target_edge_m=0.015,
            max_faces=76000,
        )
        mesh.metadata["v5_detail_audit"] = detail_stats
    else:
        mesh.metadata["v5_detail_audit"] = compute_surface_detail_audit(mesh, None, 0)

    return mesh, hulls, portals, corner_zones, (max_open_m, open_ratio)


def generate_exotic_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    grid_res: int,
    rng: np.random.Generator,
) -> trimesh.Trimesh:
    mesh, _, _, _, _ = generate_exotic_shell(guide, rng, grid_res=grid_res)
    return mesh
