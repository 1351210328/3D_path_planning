"""
谱系 A（v5）：真实一体化冲压类汽车白车身生成器（Monocoque C2 Sculpted Automotive BIW Generator）。

v5 核心突破：
1. 彻底根治旧版程序化车型的“平盒假翻斗 + 邮票微型方洞 + 火柴棍斜梁”失真：
   - 以连续一体化 C2 隐式流线壳体构型（真实收腰侧围 Tumblehome + 斜鼻引擎盖 + 溜背/三厢/两厢轮廓
     + 前后弧形轮拱切口与立体弧形内轮罩鼓包 + 一体式 A/B/C/D 柱 + 中央冲压车顶弓梁双天窗）；
   - 取消旧版封闭引擎盖/后备箱平顶板硬挖 45cm 方洞的不合现实设计，改为**真实白车身开放式前机舱框架**
     （带立体减震器塔包、水箱上横梁、中置锁扣立柱与塔顶加强拉杆）以及**比例协调的溜背/三厢尾箱/两厢尾门框**；
2. 全面叠加 v5 多尺度 C1/C2 数学可导制造工艺微细节（F1~F5）：
   - Stage 1：三次多项式 `smin_c2`/`smax_c2` 隐式圆角融合 + 全局 C∞ 冲压拱度与侧围鼓腹扭曲；
   - Stage 2：局部细节区红绿自适应细分 + F1 门窗/轮拱/尾门圆润包边突起与收尾内凹过渡 + F2 驾驶舱四条
     带拉延肩唇与水滴渐消收口的座椅滑轨凹槽及地板/顶棚加强筋 + F3 减震器塔包/防火墙非结构化安装凸台与
     定位压窝 + F4 车身侧围雕塑腰线特征筋 + F5 洞口归零高频低幅薄板微起伏；
3. 保留 `enable_v5_micro_details=False` 消融回退开关，便于自动化定量对比 v4.2 直角拼接 vs v5 C2 工艺细节！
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
    sdf_ellipsoid_dome,
    sdf_rrect_tunnel,
    smax_c2,
    smin_c2,
    smoothstep_c2,
)
from .portal_shells import (
    build_panel_with_circular_hole,
    build_panel_with_rect_holes,
    convex_beam_between,
)


def _generate_automotive_shell_v4_legacy(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """保留用于定量消融对比的 v4.2 直角箱体 CSG 程序化白车身构造器。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_floor = max(0.20, cz - hz)
    z_roof = cz + hz
    body_h = z_roof - z_floor
    z_belt = z_floor + body_h * float(rng.uniform(0.46, 0.54))
    z_hood = z_floor + body_h * float(rng.uniform(0.50, 0.58))

    subtype = guide.topology_subtype
    if subtype == "sports_coupe_biw":
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.30, hx * 0.06, -hx * 0.44, -hx * 0.72, 0.74, True
    elif subtype == "sedan_biw":
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.40, hx * 0.20, -hx * 0.44, -hx * 0.64, 0.80, True
    elif subtype == "suv_biw":
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.44, hx * 0.26, -hx * 0.88, -hx * 0.96, 0.86, False
    elif subtype == "van_frame":
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.58, hx * 0.44, -hx * 0.92, -hx * 0.98, 0.90, False
    else:
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.42, hx * 0.24, -hx * 0.78, -hx * 0.94, 0.84, False

    wt = float(rng.uniform(0.068, 0.088))
    hy_roof = hy * roof_y_ratio
    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0
    cabin_min = [float(x_trunk + wt + 0.03), float(-hy + wt + 0.03), float(z_floor + wt + 0.03)]
    cabin_max = [float(x_firewall - wt - 0.03), float(hy - wt - 0.03), float(z_roof - wt - 0.03)]

    parts.append(manifold_box(np.array([-hx, -hy, z_floor]), np.array([hx, hy, z_floor + wt])))
    parts.append(manifold_box(np.array([x_trunk, -0.14, z_floor + wt]), np.array([x_firewall, 0.14, z_floor + wt + 0.14])))
    for sx in (-hx * 0.68, hx * 0.68):
        for sy in (-hy * 0.78, hy * 0.78):
            parts.append(manifold_box(np.array([sx - 0.09, sy - 0.09, 0.0]), np.array([sx + 0.09, sy + 0.09, z_floor + 0.02])))

    x_b_pillar = 0.5 * (x_trunk + x_firewall)
    parts.append(manifold_box(np.array([x_b_pillar - 0.06, -hy_roof + 0.04, z_roof - wt - 0.09]), np.array([x_b_pillar + 0.06, hy_roof - 0.04, z_roof - wt])))
    parts.extend(
        build_panel_with_circular_hole(
            center=np.array([x_firewall, 0.0, 0.5 * (z_floor + z_hood)]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([1.0, 0.0, 0.0]),
            outer_w=2.0 * (hy - 0.02),
            outer_h=(z_hood - z_floor),
            hole_radius=0.22,
            thickness=wt,
            num_sectors=10,
        )
    )
    roof_len = x_roof_f - x_roof_r
    roof_cx = 0.5 * (x_roof_f + x_roof_r)
    parts.extend(
        build_panel_with_rect_holes(
            origin=np.array([roof_cx, 0.0, z_roof - 0.5 * wt]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            n_axis=np.array([0.0, 0.0, 1.0]),
            u_range=(-0.5 * roof_len, 0.5 * roof_len),
            v_range=(-hy_roof, hy_roof),
            thickness=wt,
            holes=[(-0.25, 0.25, -0.25, 0.25)],
        )
    )
    portals.append(
        PortalSpec(
            portal_id=pid, name="roof_sunroof", shape="rect",
            center=[float(roof_cx), 0.0, float(z_roof - 0.5 * wt)],
            entry_normal=[0.0, 0.0, 1.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 1.0, 0.0],
            width=0.50, height=0.50, wall_thickness=wt, cavity_depth=float(body_h * 0.78),
            cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
        )
    )
    pid += 1

    z_door_bot = z_floor + wt + 0.18
    z_door_top = z_roof - wt - 0.14
    h_door = z_door_top - z_door_bot
    z_door_mid = 0.5 * (z_door_bot + z_door_top)
    cx_fd = 0.5 * (x_b_pillar + x_firewall)
    cx_rd = 0.5 * (x_trunk + x_b_pillar)
    side_holes = [(cx_rd - 0.28, cx_rd + 0.28, z_door_bot, z_door_top), (cx_fd - 0.28, cx_fd + 0.28, z_door_bot, z_door_top)]
    for side in (-1.0, 1.0):
        y_wall = side * (hy - 0.5 * wt)
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([0.0, y_wall, 0.0]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([0.0, side, 0.0]),
                u_range=(x_trunk, x_firewall),
                v_range=(z_floor + wt, z_roof - 0.04),
                thickness=wt,
                holes=side_holes,
            )
        )
        for xb, xt in [(x_firewall - 0.06, x_roof_f), (x_b_pillar, 0.5 * (x_roof_f + x_roof_r)), (x_trunk + 0.06, x_roof_r)]:
            parts.append(convex_beam_between(np.array([xb, y_wall, z_door_top]), np.array([xt, side * (hy_roof - 0.03), z_roof - 0.5 * wt]), width=wt * 1.4, depth=wt * 1.2))
        for nm, cx_d in [("rear_door", cx_rd), ("front_door", cx_fd)]:
            portals.append(
                PortalSpec(
                    portal_id=pid, name=f"{'right' if side > 0 else 'left'}_{nm}", shape="rect",
                    center=[float(cx_d), float(y_wall), float(z_door_mid)],
                    entry_normal=[0.0, float(side), 0.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                    width=0.56, height=float(h_door), wall_thickness=wt, cavity_depth=float(hy * 1.75),
                    cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
                )
            )
            pid += 1

    combined = union_manifolds(parts)
    mesh = manifold_to_trimesh(combined) if combined is not None else trimesh.Trimesh()
    mesh.metadata["v5_detail_audit"] = compute_surface_detail_audit(mesh, None, 0)
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    max_open = max((max(p.width, p.height) for p in portals), default=0.0)
    return parts, mesh, exact_hulls, portals, corners, (float(max_open), 0.14)


def _eval_automotive_profile_z(
    X: np.ndarray,
    hx: float,
    x_firewall: float,
    x_roof_f: float,
    x_roof_r: float,
    x_trunk: float,
    z_floor: float,
    z_belt: float,
    z_hood: float,
    z_roof: float,
    subtype: str,
) -> np.ndarray:
    """
    计算真实汽车白车身侧视图上轮廓线 z_top(X)（分段 C2 光滑圆角衔接，彻底告别生硬折线砖块）。
    """
    # 1. 前机舱盖微倾斜坡（由防火墙前方向车头鼻部柔和下倾 11~16 cm）
    nose_drop = 0.16 if subtype == "sports_coupe_biw" else (0.11 if subtype == "van_frame" else 0.13)
    t_hood = np.clip((X - x_firewall) / max(0.25, hx - x_firewall), 0.0, 1.2)
    z_front_line = z_hood - nose_drop * (t_hood ** 1.25)

    # 2. 前挡风大倾角斜线（x_roof_f -> x_firewall）
    ws_dx = max(0.18, x_firewall - x_roof_f)
    z_ws_line = z_roof - (z_roof - z_hood) * ((X - x_roof_f) / ws_dx)

    # 3. 车顶与车尾轮廓（分溜背跑车 / 三厢轿车 / 两厢 SUV-厢式车-掀背车）
    if subtype == "sports_coupe_biw":
        # 优雅快背溜背线：由 x_roof_r 光滑斜降直达紧凑车尾（绝无畸长假翻斗！）
        z_tail_end = z_belt + 0.08
        rear_dx = max(0.35, x_roof_r - (-hx))
        z_rear_line = z_roof - (z_roof - z_tail_end) * np.clip((x_roof_r - X) / rear_dx, 0.0, 1.2)
        z_upper = smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.14)
        z_upper = smin_c2(z_upper, z_rear_line, k=0.22)
        # 在防火墙前平滑过渡至前翼子板/引擎盖线（严格 C2 连续）
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.14)
        return (1.0 - w_f) * z_upper + w_f * z_front_line

    if subtype == "sedan_biw":
        # 经典协调三厢轿车：后风挡斜降到紧凑后备箱盖（后备箱长仅 ~19% 车长，绝不是大翻斗！）
        z_deck = z_belt + 0.03
        rw_dx = max(0.20, x_roof_r - x_trunk)
        z_rw_line = z_roof - (z_roof - z_deck) * ((x_roof_r - X) / rw_dx)
        t_deck = np.clip((x_trunk - X) / max(0.20, x_trunk - (-hx)), 0.0, 1.2)
        z_deck_line = z_deck - 0.07 * t_deck

        z_cabin = smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12)
        z_cabin = smin_c2(z_cabin, z_rw_line, k=0.14)
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
        w_r = smoothstep_c2(-X, -x_trunk - 0.06, -x_trunk + 0.12)
        z_mid = (1.0 - w_f) * z_cabin + w_f * z_front_line
        return (1.0 - w_r) * z_mid + w_r * z_deck_line

    if subtype == "fullsize_pickup_biw":
        # 全尺寸双排皮卡：高大双排驾驶室竖直后窗壁直接阶梯跌落至齐平腰线的全长敞开货斗（真实工程皮卡轮廓！）
        z_bed_rail = z_belt + 0.04
        rw_dx = max(0.10, x_roof_r - x_trunk)
        z_rw_line = z_roof - (z_roof - z_bed_rail) * ((x_roof_r - X) / rw_dx)
        z_cabin = smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12)
        z_cabin = smin_c2(z_cabin, z_rw_line, k=0.075)
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
        w_r = smoothstep_c2(-X, -x_trunk - 0.05, -x_trunk + 0.08)
        z_mid = (1.0 - w_f) * z_cabin + w_f * z_front_line
        return (1.0 - w_r) * z_mid + w_r * z_bed_rail

    # SUV / 7座MPV / Van / 紧凑两厢（两厢饱满轮廓，车顶延伸至后 D 柱与尾门！）
    z_tail_end = z_roof - (0.22 if subtype in ("compact_hatch_biw", "hatchback_biw") else 0.10)
    rear_dx = max(0.16, x_roof_r - (-hx))
    z_rear_line = z_roof - (z_roof - z_tail_end) * np.clip((x_roof_r - X) / rear_dx, 0.0, 1.2)
    z_cabin = smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12)
    z_cabin = smin_c2(z_cabin, z_rear_line, k=0.12)
    w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
    return (1.0 - w_f) * z_cabin + w_f * z_front_line


def generate_automotive_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
    enable_v5_micro_details: bool = True,
    detail_strength: float = 1.0,
) -> Tuple[Optional[List[m3d.Manifold]], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """
    生成 v5.3 一体化 C2 冲压工艺微细节类汽车白车身主壳体（覆盖 6 款真实尺寸梯度车型）。

    返回：(manifold_parts_or_None, visual_mesh, exact_hulls, portals, corner_zones, (max_opening_m, open_area_ratio))
    """
    if not enable_v5_micro_details:
        return _generate_automotive_shell_v4_legacy(guide, rng)

    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_floor = max(0.42, cz - hz)
    z_roof = cz + hz
    body_h = z_roof - z_floor
    z_belt = z_floor + body_h * float(rng.uniform(0.47, 0.53))
    z_hood = z_floor + body_h * float(rng.uniform(0.49, 0.55))

    subtype = guide.topology_subtype
    is_pickup = subtype == "fullsize_pickup_biw"
    is_mpv_or_van = subtype in ("mpv_7seat_biw", "van_frame")
    is_offroad = subtype in ("fullsize_offroad_suv_biw", "suv_biw")

    if subtype == "sports_coupe_biw":
        # 低矮宽体快背跑车（~31% 开放式前机舱 + 流线快背大温室）
        x_firewall = hx * 0.36
        x_roof_f = hx * 0.12
        x_roof_r = -hx * 0.40
        x_trunk = -hx * 0.88
        roof_y_ratio = 0.77
        has_step_trunk = False
    elif subtype == "sedan_biw":
        # 协调三厢轿车（~29% 前机舱 + ~51% 乘员舱 + ~20% 紧凑开放式后备箱框架）
        x_firewall = hx * 0.42
        x_roof_f = hx * 0.20
        x_roof_r = -hx * 0.38
        x_trunk = -hx * 0.62
        roof_y_ratio = 0.81
        has_step_trunk = True
    elif is_pickup:
        # 全尺寸双排长货斗皮卡（~25% 前机舱 + ~41% 高大双排驾驶室 + ~34% 真实完全敞开式长货斗！）
        x_firewall = hx * 0.50
        x_roof_f = hx * 0.32
        x_roof_r = -hx * 0.24
        x_trunk = -hx * 0.32
        roof_y_ratio = 0.86
        has_step_trunk = True
    elif is_offroad:
        # 大型硬派全尺寸越野 SUV（方正高大长车身 + 三排大窗温室 + 高大尾门）
        x_firewall = hx * 0.46
        x_roof_f = hx * 0.26
        x_roof_r = -hx * 0.86
        x_trunk = -hx * 0.96
        roof_y_ratio = 0.87
        has_step_trunk = False
    elif is_mpv_or_van:
        # 7 座大型商务 MPV / 厢式车（短斜鼻车头 + 超长三排高顶大侧门舱体 + 宽尾门）
        x_firewall = hx * 0.62
        x_roof_f = hx * 0.44
        x_roof_r = -hx * 0.88
        x_trunk = -hx * 0.97
        roof_y_ratio = 0.89
        has_step_trunk = False
    else:  # compact_hatch_biw / hatchback_biw
        x_firewall = hx * 0.46
        x_roof_f = hx * 0.24
        x_roof_r = -hx * 0.72
        x_trunk = -hx * 0.94
        roof_y_ratio = 0.83
        has_step_trunk = False

    wt = float(rng.uniform(0.068, 0.080))
    hy_roof = hy * roof_y_ratio
    x_b_pillar = 0.5 * (max(x_trunk, -hx * 0.82) + x_firewall) + float(rng.uniform(-0.04, 0.04))

    # ========================================================================
    # Stage 1: 一体化流线收腰 Monocoque C2 隐式壳体 + 真实白车身框架开孔
    # ========================================================================
    pad = 0.14
    sculptor = C2VoxelSculptor(
        bbox_min=np.array([-hx - pad, -hy - pad, 0.0]),
        bbox_max=np.array([hx + pad, hy + pad, z_roof + pad]),
        voxel_size=(0.038 if 2.0 * hx >= 4.9 else 0.035),
        max_voxels=(680_000 if 2.0 * hx >= 4.9 else 540_000),
    )

    # 1.1 一体化流线车身主壳体（自带平滑 Tumblehome 侧围收腰 + 流线顶盖/前机舱轮廓 + 均匀厚壁掏空）
    def _eval_monocoque_shell(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        z_top_x = _eval_automotive_profile_z(
            X, hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype
        )
        # 真实侧围收腰（腰线以下饱满车宽 hy，腰线以上平滑内收至 hy_roof）
        t_tumble = smoothstep_c2(Z, z_belt - 0.06, z_roof)
        y_half_xz = hy * (1.0 - (1.0 - roof_y_ratio) * t_tumble)
        # 车头/车尾平面优雅微收（防止车头死板方正）
        t_end_x = smoothstep_c2(np.abs(X), hx * 0.68, hx * 1.02)
        y_half_xz = y_half_xz * (1.0 - 0.07 * t_end_x)

        d_x = np.abs(X) - hx
        d_y = np.abs(Y) - y_half_xz
        d_zt = Z - z_top_x
        d_zb = z_floor - Z

        # 四组边界用三次 C2 smax_c2 圆润倒角合成一体化车身外轮廓
        d_out = smax_c2(d_x, d_y, k=0.085)
        d_out = smax_c2(d_out, d_zt, k=0.075)
        d_out = smax_c2(d_out, d_zb, k=0.045)

        # 中空厚壁白车身壳体（内外壁同步具备 C2 圆角过渡！）
        d_in = -(d_out + wt)
        return smax_c2(d_out, d_in, k=0.020)

    sculptor.add_sdf(
        np.array([-hx, -hy, z_floor]),
        np.array([hx, hy, z_roof]),
        _eval_monocoque_shell,
        k_smooth=0.020,
        pad_extra=0.09,
    )

    # 1.2 真实白车身内部结构件（外表面保持丝滑 C2，内腔折角收紧至 12~16mm 清晰直角/锐角内缝！）
    # (a) 中央传动/电池通道脊梁
    sculptor.add_round_box(
        np.array([x_trunk + 0.04, -0.145, z_floor + wt - 0.01]),
        np.array([x_firewall, 0.145, z_floor + wt + 0.155]),
        r_edge=0.022,
        k_smooth=0.016,
    )
    # (b) 地板前后座椅横向加强梁（高度 78mm，清晰直角冲压台阶横梁，复刻真实白车身门槛-横梁翻越接缝！）
    floor_cb_xs: List[float] = []
    for x_cb in [x_b_pillar + 0.34, x_b_pillar - 0.32]:
        if x_trunk + 0.18 < x_cb < x_firewall - 0.18:
            floor_cb_xs.append(float(x_cb))
            sculptor.add_round_box(
                np.array([x_cb - 0.055, -hy + wt + 0.01, z_floor + wt - 0.01]),
                np.array([x_cb + 0.055, hy - wt - 0.01, z_floor + wt + 0.078]),
                r_edge=0.012,
                k_smooth=0.012,
            )
    # (c) 车顶中部横向冲压加强弓梁（与真实 NIO Hercules 车顶横梁一致，制造顶部双侧直角内角口袋！）
    sculptor.add_round_box(
        np.array([x_b_pillar - 0.075, -hy_roof + 0.03, z_roof - wt - 0.082]),
        np.array([x_b_pillar + 0.075, hy_roof - 0.03, z_roof - 0.005]),
        r_edge=0.014,
        k_smooth=0.015,
    )
    # (d) 仪表台内横梁（Cross-Car Beam，光滑圆形/圆角横梁）
    sculptor.add_capsule(
        np.array([x_firewall - wt - 0.08, -hy + wt + 0.04, z_belt - 0.05]),
        np.array([x_firewall - wt - 0.08, hy - wt - 0.04, z_belt - 0.05]),
        radius=0.045,
        k_smooth=0.020,
    )
    # (e) 前防火墙隔板（分隔开放式前机舱与乘员舱，底部交界收紧至 14mm 清晰直角接缝！）
    sculptor.add_round_box(
        np.array([x_firewall - 0.5 * wt, -hy + 0.02, z_floor + 0.01]),
        np.array([x_firewall + 0.5 * wt, hy - 0.02, z_hood - 0.01]),
        r_edge=0.012,
        k_smooth=0.014,
    )
    sculptor.subtract_cylinder_tunnel(
        center=np.array([x_firewall, 0.0, 0.5 * (z_floor + z_hood) - 0.02]),
        n_axis=np.array([1.0, 0.0, 0.0]),
        radius=float(rng.uniform(0.21, 0.25)),
        depth_pos=wt + 0.08,
        depth_neg=wt + 0.08,
        k_smooth=0.020,
    )
    # 三厢轿车增加后排座椅背板/衣帽架横隔框（带优雅中央通孔，真实三厢白车身结构！）
    if has_step_trunk:
        sculptor.add_round_box(
            np.array([x_trunk - 0.5 * wt, -hy + 0.03, z_floor + 0.01]),
            np.array([x_trunk + 0.5 * wt, hy - 0.03, z_belt + 0.02]),
            r_edge=0.018,
            k_smooth=0.032,
        )
        sculptor.subtract_rrect_tunnel(
            center=np.array([x_trunk, 0.0, 0.5 * (z_floor + wt + z_belt)]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([-1.0, 0.0, 0.0]),
            half_u=min(0.42, hy * 0.46),
            half_v=min(0.24, (z_belt - z_floor - wt) * 0.36),
            r_corner=0.065,
            depth_pos=wt + 0.08,
            depth_neg=wt + 0.08,
            k_smooth=0.022,
        )

    # 1.3 前后轮拱立体内轮罩弧形拱包 + 外翼子板圆弧轮拱切口（厚实密封内轮罩，绝不透薄壁孔！）
    x_wf = float(x_firewall + 0.46 * (hx - x_firewall))
    x_wr = float(-hx + 0.23 * (2.0 * hx))
    z_wheel_c = float(z_floor + 0.06)
    r_wheel_cut = float(np.clip(body_h * 0.255, 0.30, 0.36))
    r_dome_y = 0.29
    for xw, is_front in [(x_wf, True), (x_wr, False)]:
        for side in (-1.0, 1.0):
            # 厚实内轮罩弧形鼓包（半径余量 >= 115mm，确保外轮拱切口绝不凿穿内轮罩！）
            dome_c = np.array([xw, side * (hy - 0.02), z_wheel_c + 0.01], dtype=np.float64)
            dome_r = (r_wheel_cut + 0.125, r_dome_y + 0.115, r_wheel_cut + 0.125)
            sculptor.add_sdf(
                dome_c - np.array(dome_r),
                dome_c + np.array(dome_r),
                lambda X, Y, Z, dc=dome_c, dr=dome_r: smax_c2(
                    sdf_ellipsoid_dome(X, Y, Z, dc, dr),
                    z_floor - Z,
                    k=0.025,
                ),
                k_smooth=0.036,
            )
            # 前减震器塔包平顶圆润凸座（严控高度齐平并略低于前翼子板内衬，绝不顶穿引擎盖露尖角！）
            if is_front:
                z_st_cap = z_hood - 0.085
                st_c = np.array([xw - 0.04, side * (hy - 0.24), z_st_cap - 0.08], dtype=np.float64)
                st_r = (0.145, 0.135, 0.175)
                sculptor.add_sdf(
                    st_c - np.array(st_r),
                    st_c + np.array(st_r),
                    lambda X, Y, Z, sc=st_c, sr=st_r, zc=z_st_cap: smax_c2(
                        sdf_ellipsoid_dome(X, Y, Z, sc, sr),
                        Z - zc,
                        k=0.036,
                    ),
                    k_smooth=0.034,
                )
            # 沿外侧翼子板切出干净圆弧轮拱口（深度严控 <= r_dome_y - 0.090，保留 >= 90mm 厚实封闭内轮罩壁！）
            sculptor.subtract_cylinder_tunnel(
                center=np.array([xw, side * (hy + 0.02), z_wheel_c]),
                n_axis=np.array([0.0, side, 0.0]),
                radius=r_wheel_cut,
                depth_pos=0.16,
                depth_neg=r_dome_y - 0.090,
                k_smooth=0.024,
            )

    # 前机舱左右塔顶加强拉杆（真实汽车前机舱结构，优雅横跨开放式前机舱）
    sculptor.add_capsule(
        np.array([x_wf - 0.05, -(hy - 0.14), z_hood - 0.08]),
        np.array([x_wf - 0.05, (hy - 0.14), z_hood - 0.08]),
        radius=0.032,
        k_smooth=0.025,
    )

    # 1.4 落地涂装滑撬工装支腿（紧贴门槛下沿，坐实地面 z=0）
    skid_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    for sx in (-hx * 0.56, hx * 0.52):
        for sy in (-hy * 0.72, hy * 0.72):
            b0 = np.array([sx - 0.085, sy - 0.085, 0.0])
            b1 = np.array([sx + 0.085, sy + 0.085, z_floor + 0.04])
            sculptor.add_round_box(b0, b1, r_edge=0.022, k_smooth=0.032)
            skid_boxes.append((b0, b1))

    # ========================================================================
    # 1.5 真实工程比例开孔（全面取消“平盒硬挖邮票小方洞”，完全对齐真实白车身架构！）
    # ========================================================================
    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0
    cabin_min = [float(x_trunk + wt + 0.04), float(-hy + wt + 0.04), float(z_floor + wt + 0.04)]
    cabin_max = [float(x_firewall - wt - 0.04), float(hy - wt - 0.04), float(z_roof - wt - 0.04)]

    # (A) 真实白车身开放式前机舱（不封死顶板，保留翼子板内衬/减震器塔包/水箱上横梁 + 开放式水箱前框）
    eng_x0 = x_firewall + 0.08
    eng_x1 = hx - 0.14
    eng_cx = 0.5 * (eng_x0 + eng_x1)
    eng_len = max(0.36, eng_x1 - eng_x0)
    eng_w = max(0.68, 2.0 * (hy - 0.24))
    sculptor.subtract_rrect_tunnel(
        center=np.array([eng_cx, 0.0, z_hood - 0.02]),
        u_axis=np.array([1.0, 0.0, 0.0]),
        v_axis=np.array([0.0, 1.0, 0.0]),
        n_axis=np.array([0.0, 0.0, 1.0]),
        half_u=0.5 * eng_len,
        half_v=0.5 * eng_w,
        r_corner=0.095,
        depth_pos=0.22,
        depth_neg=max(0.22, z_hood - z_floor - wt - 0.12),
        k_smooth=0.024,
    )
    # 车头开放式水箱前格栅双框（左右对称进气口，中央保留真实水箱锁扣立柱！）
    grille_h = max(0.24, (z_hood - z_floor - wt) * 0.52)
    grille_cz = z_floor + wt + 0.08 + 0.5 * grille_h
    grille_side_w = max(0.32, hy * 0.58)
    for g_side in (-1.0, 1.0):
        sculptor.subtract_rrect_tunnel(
            center=np.array([hx - 0.04, g_side * (0.08 + 0.5 * grille_side_w), grille_cz]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([1.0, 0.0, 0.0]),
            half_u=0.5 * grille_side_w,
            half_v=0.5 * grille_h,
            r_corner=0.055,
            depth_pos=0.14,
            depth_neg=0.18,
            k_smooth=0.020,
        )
    portals.append(
        PortalSpec(
            portal_id=pid,
            name="engine_bay_open",
            shape="rect",
            center=[float(eng_cx), 0.0, float(z_hood - 0.05)],
            entry_normal=[0.0, 0.0, 1.0],
            tangent_u=[1.0, 0.0, 0.0],
            tangent_v=[0.0, 1.0, 0.0],
            width=float(eng_len),
            height=float(eng_w),
            wall_thickness=wt,
            cavity_depth=float(max(0.30, z_hood - z_floor - wt)),
            cavity_bbox_min=[float(x_firewall + wt), float(-hy + wt + 0.14), float(z_floor + wt)],
            cavity_bbox_max=[float(hx - wt), float(hy - wt - 0.14), float(z_hood - 0.04)],
        )
    )
    pid += 1

    # (B) 车顶双区全景开窗（由中央冲压车顶弓梁自然分隔为前后两个真实天窗区，与真实白车身一致！）
    roof_bay_specs: List[Tuple[str, float, float, float]] = []
    roof_y_open = max(0.68, 2.0 * hy_roof - 0.30)
    rf_f_x0 = x_b_pillar + 0.10
    rf_f_x1 = x_roof_f - 0.11
    rf_r_x0 = x_roof_r + 0.12
    rf_r_x1 = x_b_pillar - 0.10
    if rf_f_x1 - rf_f_x0 >= 0.36:
        roof_bay_specs.append(("roof_front_bay", 0.5 * (rf_f_x0 + rf_f_x1), rf_f_x1 - rf_f_x0, roof_y_open))
    if rf_r_x1 - rf_r_x0 >= 0.36:
        roof_bay_specs.append(("roof_rear_bay", 0.5 * (rf_r_x0 + rf_r_x1), rf_r_x1 - rf_r_x0, roof_y_open))
    if not roof_bay_specs:
        rcx = 0.5 * (x_roof_f + x_roof_r)
        roof_bay_specs.append(("roof_panoramic_bay", rcx, max(0.48, (x_roof_f - x_roof_r) * 0.62), roof_y_open))

    for rname, rcx, rlen, rw in roof_bay_specs:
        sculptor.subtract_rrect_tunnel(
            center=np.array([rcx, 0.0, z_roof - 0.5 * wt]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            n_axis=np.array([0.0, 0.0, 1.0]),
            half_u=0.5 * rlen,
            half_v=0.5 * rw,
            r_corner=0.075,
            depth_pos=0.16,
            depth_neg=wt + 0.12,
            k_smooth=0.022,
        )
        portals.append(
            PortalSpec(
                portal_id=pid,
                name=rname,
                shape="rect",
                center=[float(rcx), 0.0, float(z_roof - 0.5 * wt)],
                entry_normal=[0.0, 0.0, 1.0],
                tangent_u=[1.0, 0.0, 0.0],
                tangent_v=[0.0, 1.0, 0.0],
                width=float(rlen),
                height=float(rw),
                wall_thickness=wt,
                cavity_depth=float(body_h * 0.80),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

    # (C) 两侧真实比例圆角车门与侧窗洞（连续一体化 A/B/C/D 柱 + 厚实门槛梁！）
    pillar_gap = float(rng.choice([0.14, 0.17, 0.20, 0.23]))
    z_door_bot = z_floor + wt + float(rng.uniform(0.14, 0.19))
    z_door_top = z_roof - wt - float(rng.uniform(0.10, 0.14))
    h_door = float(np.clip(z_door_top - z_door_bot, 0.56, 0.78))
    z_door_mid = 0.5 * (z_door_bot + z_door_top)

    cabin_x0 = x_trunk + 0.16
    cabin_x1 = x_firewall - 0.18
    cabin_span = max(1.06, cabin_x1 - cabin_x0)

    if subtype == "sports_coupe_biw":
        w_fd = float(np.clip(cabin_span * 0.48, 0.68, 0.82))
        w_qtr = float(np.clip(cabin_span * 0.26, 0.42, 0.54))
        cx_fd = float(cabin_x1 - 0.5 * w_fd - 0.04)
        cx_rd = float(cx_fd - 0.5 * w_fd - pillar_gap - 0.5 * w_qtr)
        side_holes_spec = [("rear_quarter", cx_rd, w_qtr, h_door * 0.76, z_door_mid - 0.04), ("front_door", cx_fd, w_fd, h_door, z_door_mid)]
    elif is_mpv_or_van or is_offroad:
        # 7座MPV / 大型硬派越野：长车身采用真实三排侧门/侧窗布局！
        w_win = float(np.clip((cabin_span - 2.0 * pillar_gap - 0.08) / 3.0, 0.58, 0.86))
        cx_mid = 0.5 * (cabin_x0 + cabin_x1)
        step_x = w_win + pillar_gap
        side_holes_spec = [
            ("rear_window", cx_mid - step_x, w_win, h_door * (0.86 if is_offroad else 1.0), z_door_mid),
            ("mid_door", cx_mid, w_win, h_door, z_door_mid),
            ("front_door", cx_mid + step_x, w_win, h_door, z_door_mid),
        ]
    else:
        w_each = float(np.clip((cabin_span - pillar_gap - 0.08) * 0.5, 0.56, 0.84))
        cx_fd = float(x_b_pillar + 0.5 * pillar_gap + 0.5 * w_each)
        cx_rd = float(x_b_pillar - 0.5 * pillar_gap - 0.5 * w_each)
        side_holes_spec = [("rear_door", cx_rd, w_each, h_door, z_door_mid), ("front_door", cx_fd, w_each, h_door, z_door_mid)]

    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        y_wall_mid = side * (0.5 * (hy + hy_roof) - 0.3 * wt)
        d_neg_side = hy * (1.0 - roof_y_ratio) + wt + 0.14
        for d_name, d_cx, d_w, d_h, d_cz in side_holes_spec:
            # 沿侧壁法向凿通门窗洞，并以上轮廓线 z_top(X) - 0.135 自动斜切上缘，
            # 100% 保护斜 A 柱、顶盖侧梁与快背 C 柱不断裂，形成真实汽车梯形窗框！
            c_door = np.array([d_cx, side * (hy - 0.05), d_cz], dtype=np.float64)
            b_ext = np.array([0.5 * d_w + 0.04, max(0.18, d_neg_side) + 0.06, 0.5 * d_h + 0.06])
            sculptor.subtract_sdf(
                c_door - b_ext,
                c_door + b_ext,
                lambda X, Y, Z, cd=c_door, dw=d_w, dh=d_h, s=side, dn=d_neg_side: smax_c2(
                    sdf_rrect_tunnel(
                        X, Y, Z, cd,
                        np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, s, 0.0]),
                        0.5 * dw, 0.5 * dh, 0.075, 0.18, dn,
                    ),
                    Z - (_eval_automotive_profile_z(
                        X, hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype
                    ) - 0.135),
                    k=0.042,
                ),
                k_smooth=0.022,
            )
            # 估算实际有效洞心高度（兼容斜切快背三角窗）
            z_prof_c = float(_eval_automotive_profile_z(
                np.array([d_cx]), hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype
            )[0])
            eff_top = min(d_cz + 0.5 * d_h, z_prof_c - 0.135)
            eff_bot = d_cz - 0.5 * d_h
            eff_h = max(0.36, eff_top - eff_bot)
            eff_cz = 0.5 * (eff_bot + eff_top)
            portals.append(
                PortalSpec(
                    portal_id=pid,
                    name=f"{stag}_{d_name}",
                    shape="rect",
                    center=[float(d_cx), float(y_wall_mid), float(eff_cz)],
                    entry_normal=[0.0, float(side), 0.0],
                    tangent_u=[1.0, 0.0, 0.0],
                    tangent_v=[0.0, 0.0, 1.0],
                    width=float(d_w),
                    height=float(eff_h),
                    wall_thickness=wt,
                    cavity_depth=float(hy * 1.75),
                    cavity_bbox_min=cabin_min,
                    cavity_bbox_max=cabin_max,
                )
            )
            pid += 1

    # (D) 大倾角前挡风玻璃开孔（由一体化 A 柱、前风窗下横梁与顶盖前横梁围合）
    ws_center = np.array([0.5 * (x_firewall + x_roof_f), 0.0, 0.5 * (z_hood + z_roof)], dtype=np.float64)
    ws_slope = np.array([x_roof_f - x_firewall, 0.0, z_roof - z_hood], dtype=np.float64)
    ws_len_tot = float(np.linalg.norm(ws_slope))
    ws_slope /= max(1e-6, ws_len_tot)
    ws_normal = np.array([ws_slope[2], 0.0, -ws_slope[0]], dtype=np.float64)
    if ws_normal[0] < 0.0:
        ws_normal = -ws_normal
    ws_normal /= max(1e-6, float(np.linalg.norm(ws_normal)))
    ws_w = float(max(0.70, 2.0 * hy_roof - 0.38))
    ws_h = float(max(0.40, ws_len_tot - 0.20))
    sculptor.subtract_rrect_tunnel(
        center=ws_center,
        u_axis=np.array([0.0, 1.0, 0.0]),
        v_axis=ws_slope,
        n_axis=ws_normal,
        half_u=0.5 * ws_w,
        half_v=0.5 * ws_h,
        r_corner=0.075,
        depth_pos=0.20,
        depth_neg=0.22,
        k_smooth=0.022,
    )
    portals.append(
        PortalSpec(
            portal_id=pid,
            name="windshield_front",
            shape="rect",
            center=ws_center.tolist(),
            entry_normal=ws_normal.tolist(),
            tangent_u=[0.0, 1.0, 0.0],
            tangent_v=ws_slope.tolist(),
            width=ws_w,
            height=ws_h,
            wall_thickness=wt,
            cavity_depth=float(cabin_span * 0.65),
            cavity_bbox_min=cabin_min,
            cavity_bbox_max=cabin_max,
        )
    )
    pid += 1

    # (E) 车尾开孔：按车型采用完全符合现实工程的结构（溜背尾窗 / 三厢开放尾箱+后风窗 / 两厢尾门框）
    if has_step_trunk:
        # 三厢轿车：后风挡玻璃框 + 比例协调的开放式后备箱框架（绝非封闭平板挖小方洞！）
        rw_center = np.array([0.5 * (x_trunk + x_roof_r), 0.0, 0.5 * (z_belt + 0.03 + z_roof)], dtype=np.float64)
        rw_slope = np.array([x_roof_r - x_trunk, 0.0, z_roof - (z_belt + 0.03)], dtype=np.float64)
        rw_len_tot = float(np.linalg.norm(rw_slope))
        rw_slope /= max(1e-6, rw_len_tot)
        rw_normal = np.array([-rw_slope[2], 0.0, rw_slope[0]], dtype=np.float64)
        if rw_normal[0] > 0.0:
            rw_normal = -rw_normal
        rw_normal /= max(1e-6, float(np.linalg.norm(rw_normal)))
        rw_w = float(max(0.74, 2.0 * hy_roof - 0.30))
        rw_h = float(max(0.38, rw_len_tot - 0.14))
        sculptor.subtract_rrect_tunnel(
            center=rw_center, u_axis=np.array([0.0, 1.0, 0.0]), v_axis=rw_slope, n_axis=rw_normal,
            half_u=0.5 * rw_w, half_v=0.5 * rw_h, r_corner=0.070, depth_pos=0.20, depth_neg=0.22, k_smooth=0.022,
        )
        portals.append(
            PortalSpec(
                portal_id=pid, name="rear_windshield_portal", shape="rect",
                center=rw_center.tolist(), entry_normal=rw_normal.tolist(),
                tangent_u=[0.0, 1.0, 0.0], tangent_v=rw_slope.tolist(),
                width=rw_w, height=rw_h, wall_thickness=wt, cavity_depth=float(cabin_span * 0.65),
                cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

        # 紧凑三厢开放式后备箱 / 全尺寸皮卡 100% 敞开式长货斗（绝无假封顶小方洞！）
        trk_x0 = -hx + (0.09 if is_pickup else 0.11)
        trk_x1 = x_trunk - (0.06 if is_pickup else 0.07)
        if trk_x1 - trk_x0 >= 0.32:
            trk_cx = 0.5 * (trk_x0 + trk_x1)
            trk_len = trk_x1 - trk_x0
            # 皮卡货斗左右仅保留真实厚度的立体货箱围板，上方 100% 宽敞敞开！
            trk_w = max(0.72, 2.0 * (hy - (0.14 if is_pickup else 0.24)))
            z_bed_top = (z_belt + 0.04) if is_pickup else z_belt
            sculptor.subtract_rrect_tunnel(
                center=np.array([trk_cx, 0.0, z_bed_top + 0.04]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 1.0, 0.0]),
                n_axis=np.array([0.0, 0.0, 1.0]),
                half_u=0.5 * trk_len, half_v=0.5 * trk_w, r_corner=(0.060 if is_pickup else 0.085),
                depth_pos=0.28, depth_neg=max(0.24, z_bed_top - z_floor - wt - (0.06 if is_pickup else 0.14)), k_smooth=0.022,
            )
            portals.append(
                PortalSpec(
                    portal_id=pid, name=("pickup_bed_open" if is_pickup else "rear_trunk_open"), shape="rect",
                    center=[float(trk_cx), 0.0, float(z_bed_top)],
                    entry_normal=[0.0, 0.0, 1.0], tangent_u=[1.0, 0.0, 0.0], tangent_v=[0.0, 1.0, 0.0],
                    width=float(trk_len), height=float(trk_w), wall_thickness=wt,
                    cavity_depth=float(max(0.32, z_bed_top - z_floor - wt)),
                    cavity_bbox_min=[float(-hx + wt), float(-hy + wt + 0.10), float(z_floor + wt)],
                    cavity_bbox_max=[float(x_trunk - wt), float(hy - wt - 0.10), float(z_bed_top - 0.02)],
                )
            )
            pid += 1
            if is_pickup:
                # 皮卡尾部放低敞开式后尾门开口（方便车尾机械臂从 -X 方向直探货斗加工底板与轮罩内角！）
                tg_p_h = max(0.36, (z_bed_top - z_floor - wt) * 0.72)
                tg_p_cz = z_floor + wt + 0.10 + 0.5 * tg_p_h
                tg_p_w = max(0.86, trk_w - 0.10)
                sculptor.subtract_rrect_tunnel(
                    center=np.array([-hx + 0.04, 0.0, tg_p_cz]),
                    u_axis=np.array([0.0, 1.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([-1.0, 0.0, 0.0]),
                    half_u=0.5 * tg_p_w, half_v=0.5 * tg_p_h, r_corner=0.055,
                    depth_pos=0.18, depth_neg=0.22, k_smooth=0.020,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name="pickup_rear_tailgate", shape="rect",
                        center=[float(-hx + 0.5 * wt), 0.0, float(tg_p_cz)],
                        entry_normal=[-1.0, 0.0, 0.0], tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=float(tg_p_w), height=float(tg_p_h), wall_thickness=wt,
                        cavity_depth=float(trk_len * 0.85),
                        cavity_bbox_min=[float(-hx + wt), float(-hy + wt + 0.10), float(z_floor + wt)],
                        cavity_bbox_max=[float(x_trunk - wt), float(hy - wt - 0.10), float(z_bed_top - 0.02)],
                    )
                )
                pid += 1
    elif subtype == "sports_coupe_biw":
        # 溜背跑车斜掀背大后窗框（顺着快背弧线优雅贯通车尾！）
        z_tail_end = z_belt + 0.10
        fb_c = np.array([0.5 * (x_roof_r + (-hx + 0.12)), 0.0, 0.5 * (z_roof + z_tail_end)], dtype=np.float64)
        fb_sl = np.array([x_roof_r - (-hx + 0.12), 0.0, z_roof - z_tail_end], dtype=np.float64)
        fb_len = float(np.linalg.norm(fb_sl))
        fb_sl /= max(1e-6, fb_len)
        fb_n = np.array([-fb_sl[2], 0.0, fb_sl[0]], dtype=np.float64)
        if fb_n[0] > 0.0:
            fb_n = -fb_n
        fb_n /= max(1e-6, float(np.linalg.norm(fb_n)))
        fb_w = float(max(0.76, 2.0 * hy_roof - 0.28))
        fb_h = float(np.clip(fb_len - 0.22, 0.52, 0.88))
        sculptor.subtract_rrect_tunnel(
            center=fb_c, u_axis=np.array([0.0, 1.0, 0.0]), v_axis=fb_sl, n_axis=fb_n,
            half_u=0.5 * fb_w, half_v=0.5 * fb_h, r_corner=0.085, depth_pos=0.22, depth_neg=0.26, k_smooth=0.024,
        )
        portals.append(
            PortalSpec(
                portal_id=pid, name="rear_fastback_hatch", shape="rect",
                center=fb_c.tolist(), entry_normal=fb_n.tolist(),
                tangent_u=[0.0, 1.0, 0.0], tangent_v=fb_sl.tolist(),
                width=fb_w, height=fb_h, wall_thickness=wt, cavity_depth=float(cabin_span * 0.72),
                cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
            )
        )
        pid += 1
    else:
        # SUV / Van / Hatchback：完整比例协调的真实后尾门框架（Van 车型增加中置对开门立柱！）
        tg_h = float(np.clip(body_h * 0.56, 0.58, 0.82))
        tg_cz = z_floor + wt + 0.16 + 0.5 * tg_h
        if subtype == "van_frame":
            # 商用厢式车双对开尾门框（左右各一扇宽大货门，中央由真实竖向中柱分隔）
            door_w = float(max(0.46, hy_roof - 0.20))
            for g_side, dtag in [(-1.0, "left"), (1.0, "right")]:
                yc = g_side * (0.075 + 0.5 * door_w)
                sculptor.subtract_rrect_tunnel(
                    center=np.array([-hx + 0.05, yc, tg_cz]),
                    u_axis=np.array([0.0, 1.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([-1.0, 0.0, 0.0]),
                    half_u=0.5 * door_w, half_v=0.5 * tg_h, r_corner=0.065,
                    depth_pos=0.18, depth_neg=0.22, k_smooth=0.022,
                )
                portals.append(
                    PortalSpec(
                        portal_id=pid, name=f"rear_cargo_door_{dtag}", shape="rect",
                        center=[float(-hx + 0.5 * wt), float(yc), float(tg_cz)],
                        entry_normal=[-1.0, 0.0, 0.0], tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                        width=door_w, height=tg_h, wall_thickness=wt, cavity_depth=float(cabin_span * 0.75),
                        cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
                    )
                )
                pid += 1
        else:
            tg_w = float(max(0.84, 2.0 * hy_roof - 0.30))
            sculptor.subtract_rrect_tunnel(
                center=np.array([-hx + 0.06, 0.0, tg_cz]),
                u_axis=np.array([0.0, 1.0, 0.0]), v_axis=np.array([0.0, 0.0, 1.0]), n_axis=np.array([-1.0, 0.0, 0.0]),
                half_u=0.5 * tg_w, half_v=0.5 * tg_h, r_corner=0.085,
                depth_pos=0.20, depth_neg=0.26, k_smooth=0.024,
            )
            portals.append(
                PortalSpec(
                    portal_id=pid, name="rear_tailgate_hatch", shape="rect",
                    center=[float(-hx + 0.5 * wt), 0.0, float(tg_cz)],
                    entry_normal=[-1.0, 0.0, 0.0], tangent_u=[0.0, 1.0, 0.0], tangent_v=[0.0, 0.0, 1.0],
                    width=tg_w, height=tg_h, wall_thickness=wt, cavity_depth=float(cabin_span * 0.74),
                    cavity_bbox_min=cabin_min, cavity_bbox_max=cabin_max,
                )
            )
            pid += 1

    # ========================================================================
    # 1.6 提取 Stage 1 流形基壳 + 施加全局 C∞ 宏观冲压拱度与侧围鼓腹扭曲
    # ========================================================================
    base_mesh = sculptor.extract_mesh(keep_min_ratio=0.02)
    if len(base_mesh.faces) < 200:
        return None, trimesh.Trimesh(), [], [], [], (0.0, 0.0)

    crown = MacroCrowningWarp(
        hx=hx,
        hy=hy,
        z_floor=z_floor,
        z_top=z_roof,
        roof_crown_z=float(rng.uniform(0.032, 0.048)),
        side_barrel_y=float(rng.uniform(0.022, 0.036)),
        nose_taper_y=float(rng.uniform(0.038, 0.060)),
        hood_drop_z=float(rng.uniform(0.028, 0.045)),
        x_hood_start=float(x_firewall / max(hx, 0.3)),
        asymmetric_twist_y=float(rng.uniform(0.004, 0.009)),
    )
    base_mesh.vertices = crown.warp_points(np.asarray(base_mesh.vertices, dtype=np.float64))
    base_mesh.fix_normals()

    # 注册完整结构化内折角清单并经同一 C∞ 映射保持 100% 几何对齐！
    y_in = hy - wt
    z_fl_in = z_floor + wt
    z_rf_in = z_roof - wt
    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        bis_tr = np.array([-0.25, -side, -1.0], dtype=np.float64)
        bis_tr /= np.linalg.norm(bis_tr)
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_roof_apillar_L_corner",
                p0=[float(x_b_pillar + 0.14), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                p1=[float(x_firewall - 0.14), float(side * (y_in - 0.02)), float(z_door_top - 0.10)],
                l_bend_point=[float(x_roof_f - 0.05), float(side * (hy_roof - 0.05)), float(z_rf_in)],
                bisector_in=bis_tr.tolist(), wall_normal_a=[0.0, float(-side), 0.0], wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=True,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_roof_bpillar_corner",
                p0=[float(x_b_pillar - 0.34), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                p1=[float(x_b_pillar + 0.32), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                bisector_in=[0.0, float(-side * 0.707), -0.707], wall_normal_a=[0.0, float(-side), 0.0], wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=True,
            )
        )
        bis_rc = np.array([0.45, -side, -0.85], dtype=np.float64)
        bis_rc /= np.linalg.norm(bis_rc)
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_rear_tailgate_L_corner",
                p0=[float(x_trunk + wt + 0.06), float(side * (hy_roof * 0.45)), float(z_door_top)],
                p1=[float(x_trunk + wt + 0.06), float(side * (y_in - 0.04)), float(z_fl_in + 0.32)],
                l_bend_point=[float(x_trunk + wt + 0.06), float(side * (y_in - 0.06)), float(z_door_top - 0.02)],
                bisector_in=bis_rc.tolist(), wall_normal_a=[1.0, 0.0, 0.0], wall_normal_b=[0.0, float(-side), 0.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=True,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_sill_floor_front_corner",
                p0=[float(x_b_pillar + 0.08), float(side * y_in), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.08), float(side * y_in), float(z_fl_in)],
                bisector_in=[0.0, float(-side * 0.707), 0.707], wall_normal_a=[0.0, float(-side), 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=True,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_interior_long_sill_rail",
                p0=[float(max(x_trunk + 0.25, -hx * 0.76)), float(side * y_in), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.10), float(side * y_in), float(z_fl_in)],
                bisector_in=[0.0, float(-side * 0.707), 0.707], wall_normal_a=[0.0, float(-side), 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=False,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_interior_long_tunnel_rail",
                p0=[float(x_trunk + wt + 0.14), float(side * 0.15), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.14), float(side * 0.15), float(z_fl_in)],
                bisector_in=[0.0, float(side * 0.707), 0.707], wall_normal_a=[0.0, float(side), 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(-side), 0.0], is_interior=True, prefer_cross_body=False,
            )
        )
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_ext_roof_gutter_crease",
                p0=[float(x_roof_r + 0.12), float(side * hy_roof), float(z_roof)],
                p1=[float(x_roof_f - 0.12), float(side * hy_roof), float(z_roof)],
                bisector_in=[0.0, float(side * 0.707), 0.707], wall_normal_a=[0.0, float(side), 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=False, prefer_cross_body=False,
            )
        )
        # v5.1 强制内凹接缝 1：贯穿前后车顶内边梁纵缝（对齐图1 NIO Hercules 左右顶盖边梁绿线！）
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_roof_cant_rail_long",
                p0=[float(x_roof_r + 0.06), float(side * (hy_roof - 0.05)), float(z_rf_in)],
                p1=[float(x_roof_f - 0.06), float(side * (hy_roof - 0.05)), float(z_rf_in)],
                bisector_in=[0.0, float(-side * 0.707), -0.707], wall_normal_a=[0.0, float(-side), 0.0], wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=True,
            )
        )
        # v5.1 强制内凹接缝 2：开放式前机舱减震器塔根部 -> 防火墙底角 L 型内凹缝（对齐图4 跑车前机舱绿线！）
        y_eng_in = hy - 0.24
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_engbay_floor_L_corner",
                p0=[float(hx - 0.16), float(side * y_eng_in), float(z_fl_in)],
                p1=[float(x_firewall + 0.5 * wt + 0.02), float(side * 0.22), float(z_fl_in)],
                l_bend_point=[float(x_firewall + 0.5 * wt + 0.02), float(side * y_eng_in), float(z_fl_in)],
                bisector_in=[0.577, float(-side * 0.577), 0.577], wall_normal_a=[1.0, 0.0, 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=False,
            )
        )
        # v5.1 强制内凹接缝 3：后备箱/后侧围底板-后围板 L 型内凹角缝（对齐图2/图4 车尾底角绿线！）
        x_rear_in = -hx + wt + 0.06
        if x_trunk - x_rear_in >= 0.26 or not has_step_trunk:
            x_r_start = float(max(x_rear_in + 0.28, x_trunk - 0.04) if has_step_trunk else (x_b_pillar - 0.22))
            corners.append(
                InteriorCornerZone(
                    name=f"biw_{stag}_rear_trunk_floor_L_corner",
                    p0=[x_r_start, float(side * (y_in - 0.04)), float(z_fl_in)],
                    p1=[float(x_rear_in), float(side * 0.16), float(z_fl_in)],
                    l_bend_point=[float(x_rear_in), float(side * (y_in - 0.06)), float(z_fl_in)],
                    bisector_in=[0.577, float(-side * 0.577), 0.577], wall_normal_a=[1.0, 0.0, 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                    corner_side=[0.0, float(side), 0.0], is_interior=True, prefer_cross_body=False,
                )
            )
    corners.append(
        InteriorCornerZone(
            name="biw_firewall_floor_cross_corner",
            p0=[float(x_firewall - wt), float(-y_in * 0.75), float(z_fl_in)],
            p1=[float(x_firewall - wt), float(y_in * 0.75), float(z_fl_in)],
            bisector_in=[-0.707, 0.0, 0.707], wall_normal_a=[-1.0, 0.0, 0.0], wall_normal_b=[0.0, 0.0, 1.0],
            corner_side=[1.0, 0.0, 0.0], is_interior=True, prefer_cross_body=False,
        )
    )
    # v5.1 强制内凹接缝 4：地板横向加强梁根部横贯内凹接缝（对齐图3 Camry 横向台阶接缝绿线！）
    for idx_cb, x_cb in enumerate(floor_cb_xs):
        corners.append(
            InteriorCornerZone(
                name=f"biw_floor_crossmember_root_{idx_cb}",
                p0=[float(x_cb + 0.065), float(-y_in * 0.85), float(z_fl_in)],
                p1=[float(x_cb + 0.065), float(y_in * 0.85), float(z_fl_in)],
                bisector_in=[0.707, 0.0, 0.707], wall_normal_a=[1.0, 0.0, 0.0], wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, 0.0, -1.0], is_interior=True, prefer_cross_body=False,
            )
        )

    portals = crown.warp_portals(portals)
    corners = crown.warp_corner_zones(corners)

    # ========================================================================
    # Stage 2: 编排汽车专属六大 C2 冲压工艺微细节（F1 包边+端凹 / F2 座椅滑轨槽 /
    #          F3 塔包与内板凸台压窝 / F4 车身雕塑腰线 / F5 薄板微起伏）
    # ========================================================================
    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []

    # F1-1: 全部车门/天窗/尾门洞口外缘圆润包边突起 + 两端收尾光滑内凹过渡！
    for p in portals:
        if p.name in ("engine_bay_open", "rear_trunk_open", "pickup_bed_open", "windshield_front"):
            continue
        pc = np.asarray(p.center, dtype=np.float64)
        pu = np.asarray(p.tangent_u, dtype=np.float64)
        pv = np.asarray(p.tangent_v, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        # 在洞口外缘面向外偏移 42mm 处布置独立包边段，每段端部在拐角处清晰展现“圆润突起->收尾内凹”！
        segs = sample_rect_perimeter_segments(
            pc, pu, pv, 0.5 * p.width, 0.5 * p.height, offset_out=0.044, corner_trim=0.068, n_pts=14
        )
        for s_i, seg_pts in enumerate(segs):
            hemming_beads.append(
                HemmingBeadSpec(
                    name=f"hem_{p.name}_{s_i}",
                    polyline=seg_pts,
                    preferred_normal=pn,
                    bead_amp_m=float(rng.uniform(0.015, 0.020)),
                    bead_half_width_m=float(rng.uniform(0.028, 0.036)),
                    recess_amp_m=float(rng.uniform(0.014, 0.018)),
                    recess_radius_m=float(rng.uniform(0.040, 0.052)),
                    ramp_len_m=0.062,
                    warp_amp_m=0.009,
                )
            )

    # F1-2: 全部 4 个前后弧形轮拱外沿圆润卷边突起 + 弧段两端收尾内凹压窝（离地端留出安全净距防捏角！）
    for xw, wtag in [(x_wf, "front"), (x_wr, "rear")]:
        for side in (-1.0, 1.0):
            arc_c = crown.warp_points(np.array([[xw, side * hy, z_wheel_c]], dtype=np.float64))[0]
            angs = np.linspace(0.32, np.pi - 0.32, 18)
            r_lip = r_wheel_cut + 0.056
            arc_pts = np.column_stack([
                arc_c[0] + r_lip * np.cos(angs),
                np.full_like(angs, arc_c[1]),
                arc_c[2] + r_lip * np.sin(angs),
            ])
            hemming_beads.append(
                HemmingBeadSpec(
                    name=f"wheel_arch_hem_{wtag}_{'r' if side > 0 else 'l'}",
                    polyline=arc_pts,
                    preferred_normal=np.array([0.0, side, 0.0]),
                    bead_amp_m=float(rng.uniform(0.015, 0.020)),
                    bead_half_width_m=0.036,
                    recess_amp_m=float(rng.uniform(0.013, 0.017)),
                    recess_radius_m=0.046,
                    ramp_len_m=0.068,
                    warp_amp_m=0.009,
                )
            )

    # F2-1: 驾驶舱底板 4 条座椅滑轨安装凹槽（左右主副驾各双轨，带拉延微隆肩唇与水滴渐消收口！）
    rail_x0 = float(max(x_trunk + 0.24, x_b_pillar - 0.52))
    rail_x1 = float(min(x_firewall - 0.22, x_b_pillar + 0.56))
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for ry_frac, rtag in [(0.34, "inner"), (0.68, "outer")]:
            ry = side * (hy * ry_frac)
            p0_r = crown.warp_points(np.array([[rail_x0, ry, z_fl_in]], dtype=np.float64))[0]
            p1_r = crown.warp_points(np.array([[rail_x1, ry, z_fl_in]], dtype=np.float64))[0]
            stamped_channels.append(
                StampedChannelSpec(
                    name=f"seat_rail_trough_{stag}_{rtag}",
                    polyline=make_line_polyline(p0_r, p1_r, n_pts=22),
                    preferred_normal=np.array([0.0, 0.0, 1.0]),
                    amp_m=-float(rng.uniform(0.018, 0.025)),
                    shoulder_amp_m=float(rng.uniform(0.005, 0.008)),
                    half_width_m=float(rng.uniform(0.062, 0.082)),
                    end_taper_m=0.115,
                    warp_amp_m=0.013,
                    emboss_backside=True,
                )
            )
        # 门槛内侧冲压加强筋与地板排水导槽
        sill_y = side * (hy - wt - 0.10)
        p0_s = crown.warp_points(np.array([[rail_x0 - 0.06, sill_y, z_fl_in]], dtype=np.float64))[0]
        p1_s = crown.warp_points(np.array([[rail_x1 + 0.06, sill_y, z_fl_in]], dtype=np.float64))[0]
        stamped_channels.append(
            StampedChannelSpec(
                name=f"floor_stiffener_rib_{stag}",
                polyline=make_line_polyline(p0_s, p1_s, n_pts=18),
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                amp_m=float(rng.uniform(0.012, 0.017)),
                shoulder_amp_m=-0.004,
                half_width_m=0.052,
                end_taper_m=0.095,
                warp_amp_m=0.012,
            )
        )

    # F2-2: 车顶外表面双侧流水导水槽 + 顶盖微隆筋条
    for side in (-1.0, 1.0):
        gy = side * (hy_roof - 0.09)
        p0_g = crown.warp_points(np.array([[x_roof_r + 0.14, gy, z_roof]], dtype=np.float64))[0]
        p1_g = crown.warp_points(np.array([[x_roof_f - 0.14, gy, z_roof]], dtype=np.float64))[0]
        stamped_channels.append(
            StampedChannelSpec(
                name=f"roof_rain_gutter_{'r' if side > 0 else 'l'}",
                polyline=make_line_polyline(p0_g, p1_g, n_pts=18),
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                amp_m=-float(rng.uniform(0.012, 0.017)),
                shoulder_amp_m=0.0045,
                half_width_m=0.048,
                end_taper_m=0.090,
                warp_amp_m=0.009,
            )
        )

    # F4: 车身两侧贯穿雕塑腰线特征棱（Swage Character Line）+ 下裙边折影槽！
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        # 贯穿两轮拱之间的优雅上扬侧围腰线（严控避开前后轮拱弧口，彻底杜绝交界捏痕！）
        xs_sw = np.linspace(x_wr + r_wheel_cut + 0.06, x_wf - r_wheel_cut - 0.06, 20)
        if len(xs_sw) >= 4 and xs_sw[-1] - xs_sw[0] > 0.45:
            zs_sw = z_belt - 0.12 + 0.035 * np.sin(np.linspace(-0.6, 1.0, len(xs_sw)))
            sw_pts = crown.warp_points(np.column_stack([xs_sw, np.full_like(xs_sw, side * hy), zs_sw]))
            stamped_channels.append(
                StampedChannelSpec(
                    name=f"bodyside_swage_line_{stag}",
                    polyline=sw_pts,
                    preferred_normal=np.array([0.0, side, 0.0]),
                    amp_m=float(rng.uniform(0.017, 0.023)),
                    shoulder_amp_m=-float(rng.uniform(0.006, 0.009)),
                    half_width_m=0.068,
                    end_taper_m=0.14,
                    warp_amp_m=0.012,
                )
            )
        # 下门槛内收光影凹线
        xs_rk = np.linspace(x_wr + r_wheel_cut + 0.06, x_wf - r_wheel_cut - 0.06, 18)
        if len(xs_rk) >= 4 and xs_rk[-1] - xs_rk[0] > 0.35:
            rk_pts = crown.warp_points(np.column_stack([xs_rk, np.full_like(xs_rk, side * hy), np.full_like(xs_rk, z_floor + 0.13)]))
            stamped_channels.append(
                StampedChannelSpec(
                    name=f"rocker_sculpt_groove_{stag}",
                    polyline=rk_pts,
                    preferred_normal=np.array([0.0, side, 0.0]),
                    amp_m=-float(rng.uniform(0.013, 0.018)),
                    shoulder_amp_m=0.005,
                    half_width_m=0.056,
                    end_taper_m=0.11,
                    warp_amp_m=0.011,
                )
            )

    # F3: 非结构化安装凸台与螺栓定位压窝（减震器塔顶压窝 / 翼子板内衬凸台 / 防火墙传感器座 / 后轮罩定位凹坑）
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        # 前减震器塔顶同心定位压窝（精准落于平顶塔包上方，绝不产生尖角）
        st_top = crown.warp_points(np.array([[x_wf - 0.04, side * (hy - 0.24), z_hood - 0.085]], dtype=np.float64))[0]
        boss_dimples.append(
            OrganicBossDimpleSpec(
                name=f"shock_tower_mount_{stag}",
                center=st_top,
                preferred_normal=np.array([0.0, 0.0, 1.0]),
                tangent_u=np.array([1.0, 0.0, 0.0]),
                tangent_v=np.array([0.0, 1.0, 0.0]),
                radius_u_m=0.095, radius_v_m=0.090,
                boss_amp_m=0.008, dimple_amp_m=0.016, dimple_radius_m=0.046,
                warp_amp_m=0.008,
            )
        )
        # B 柱下端安全带/铰链安装凸台与偏心压窝
        bp_c = crown.warp_points(np.array([[x_b_pillar, side * (hy - wt), z_floor + wt + 0.34]], dtype=np.float64))[0]
        boss_dimples.append(
            OrganicBossDimpleSpec(
                name=f"bpillar_boss_{stag}",
                center=bp_c,
                preferred_normal=np.array([0.0, -side, 0.0]),
                tangent_u=np.array([1.0, 0.0, 0.0]),
                tangent_v=np.array([0.0, 0.0, 1.0]),
                radius_u_m=0.092, radius_v_m=0.115,
                boss_amp_m=0.015, dimple_amp_m=0.010, dimple_radius_m=0.038,
                dimple_offset_uv=(0.012, -0.015), warp_amp_m=0.013,
            )
        )
        # 防火墙内侧线束/转向柱安装凸台压窝
        fw_c = crown.warp_points(np.array([[x_firewall - 0.5 * wt, side * (hy * 0.48), z_floor + wt + 0.28]], dtype=np.float64))[0]
        boss_dimples.append(
            OrganicBossDimpleSpec(
                name=f"firewall_boss_{stag}",
                center=fw_c,
                preferred_normal=np.array([-1.0, 0.0, 0.0]),
                tangent_u=np.array([0.0, 1.0, 0.0]),
                tangent_v=np.array([0.0, 0.0, 1.0]),
                radius_u_m=0.110, radius_v_m=0.095,
                boss_amp_m=0.015, dimple_amp_m=0.011, dimple_radius_m=0.040,
                dimple_offset_uv=(0.010, 0.010), warp_amp_m=0.014,
            )
        )
        # 前后翼子板外侧非结构化特征压窝
        for xf_b, ftag in [(x_wf + 0.28, "fender_f"), (x_wr - 0.26, "quarter_r")]:
            if -hx + 0.14 < xf_b < hx - 0.14:
                fc = crown.warp_points(np.array([[xf_b, side * hy, z_belt - 0.12]], dtype=np.float64))[0]
                boss_dimples.append(
                    OrganicBossDimpleSpec(
                        name=f"{ftag}_boss_{stag}",
                        center=fc,
                        preferred_normal=np.array([0.0, side, 0.0]),
                        tangent_u=np.array([1.0, 0.0, 0.0]),
                        tangent_v=np.array([0.0, 0.0, 1.0]),
                        radius_u_m=0.115, radius_v_m=0.088,
                        boss_amp_m=0.014, dimple_amp_m=0.009, dimple_radius_m=0.038,
                        warp_amp_m=0.015,
                    )
                )

    # F7 (v5.1): 驾驶舱/机舱内腔锐角 V 型深接缝凹槽（门槛底角 / 顶盖内边梁 / 防火墙底角，外表面 100% 保持丝滑 C2！）
    sharp_creases: List[SharpInteriorCreaseSpec] = []
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        # 乘员舱门槛-底板锐角 V 缝
        p0_sv = crown.warp_points(np.array([[max(x_trunk + 0.14, -hx * 0.76), side * (hy - wt - 0.02), z_fl_in]], dtype=np.float64))[0]
        p1_sv = crown.warp_points(np.array([[x_firewall - wt - 0.06, side * (hy - wt - 0.02), z_fl_in]], dtype=np.float64))[0]
        sharp_creases.append(
            SharpInteriorCreaseSpec(
                name=f"biw_sharp_sill_floor_v_{stag}",
                polyline=make_line_polyline(p0_sv, p1_sv, n_pts=24),
                preferred_normal=np.array([0.0, -side * 0.707, 0.707]),
                depth_m=0.019, half_width_m=0.030, shoulder_amp_m=0.004, eps=0.018,
            )
        )
        # 顶盖内边梁锐角 V 缝
        p0_rv = crown.warp_points(np.array([[x_roof_r + 0.08, side * (hy_roof - 0.06), z_rf_in]], dtype=np.float64))[0]
        p1_rv = crown.warp_points(np.array([[x_roof_f - 0.08, side * (hy_roof - 0.06), z_rf_in]], dtype=np.float64))[0]
        sharp_creases.append(
            SharpInteriorCreaseSpec(
                name=f"biw_sharp_roof_cant_v_{stag}",
                polyline=make_line_polyline(p0_rv, p1_rv, n_pts=20),
                preferred_normal=np.array([0.0, -side * 0.707, -0.707]),
                depth_m=0.017, half_width_m=0.028, shoulder_amp_m=0.004, eps=0.018,
            )
        )
    # 开放式前机舱防火墙-底板横向锐角 V 缝
    p0_ef = crown.warp_points(np.array([[x_firewall + 0.5 * wt + 0.02, -(hy - 0.26), z_fl_in]], dtype=np.float64))[0]
    p1_ef = crown.warp_points(np.array([[x_firewall + 0.5 * wt + 0.02, (hy - 0.26), z_fl_in]], dtype=np.float64))[0]
    sharp_creases.append(
        SharpInteriorCreaseSpec(
            name="biw_sharp_engbay_firewall_v",
            polyline=make_line_polyline(p0_ef, p1_ef, n_pts=18),
            preferred_normal=np.array([0.707, 0.0, 0.707]),
            depth_m=0.018, half_width_m=0.030, shoulder_amp_m=0.004, eps=0.018,
        )
    )

    # 将全部 F1/F2/F3/F4/F7 特征控制点精确吸附至经拱度变换后的真实基壳表面，确保收腰曲面与轮拱处严丝合缝！
    V_base = np.asarray(base_mesh.vertices, dtype=np.float64)
    v_tree_base = cKDTree(V_base)

    def _snap_poly_to_base(pts_raw: np.ndarray) -> np.ndarray:
        _, idx_nn = v_tree_base.query(pts_raw)
        sp = V_base[idx_nn]
        if len(sp) >= 5:
            sm = sp.copy()
            sm[1:-1] = 0.25 * sp[:-2] + 0.50 * sp[1:-1] + 0.25 * sp[2:]
            return sm
        return sp

    for hb in hemming_beads:
        hb.polyline = _snap_poly_to_base(hb.polyline)
    for ch in stamped_channels:
        ch.polyline = _snap_poly_to_base(ch.polyline)
    for sc in sharp_creases:
        sc.polyline = _snap_poly_to_base(sc.polyline)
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
            amp_m=float(rng.uniform(0.0060, 0.0090)),
            wavelengths_m=(0.42, 0.26, 0.17),
            portal_clear_margin_m=0.055,
        ),
        interior_corrugation=HighFreqInteriorCorrugationSpec(
            seed=int(rng.integers(0, 2**31 - 1)),
            cavity_center=np.array([0.5 * (x_trunk + x_firewall), 0.0, 0.5 * (z_floor + z_roof)], dtype=np.float64),
            amp_m=float(rng.uniform(0.009, 0.0125)),
            wavelengths_m=(0.128, 0.088, 0.064),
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

    # 轻量兼容结构凸包列表（供 schema/test 兼容；实际碰撞 100% 由 BVHModelOBBRSS 精确执行）
    coarse_boxes = list(skid_boxes) + [
        (np.array([-hx, -hy, z_floor]), np.array([hx, hy, z_floor + wt])),
        (np.array([x_roof_r, -hy_roof, z_roof - wt]), np.array([x_roof_f, hy_roof, z_roof])),
        (np.array([x_firewall - wt, -hy, z_floor]), np.array([x_firewall, hy, z_hood])),
        (np.array([x_b_pillar - 0.07, -hy_roof, z_roof - wt - 0.08]), np.array([x_b_pillar + 0.07, hy_roof, z_roof])),
        (np.array([x_trunk, -0.15, z_floor + wt]), np.array([x_firewall, 0.15, z_floor + wt + 0.15])),
    ]
    for side in (-1.0, 1.0):
        y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
        coarse_boxes.append((np.array([-hx, y0, z_floor]), np.array([hx, y1, z_belt])))
        coarse_boxes.append((np.array([x_trunk, y0, z_belt]), np.array([x_firewall, y1, z_roof])))
    exact_hulls = build_coarse_box_hulls(coarse_boxes)

    max_open = max((max(p.width, p.height) for p in portals), default=0.0)
    # 返回 parts=None 表示已为 v5 完整 C2 雕塑壳体，自动跳过 Step 5 硬贴直角方盒！
    return None, sculpted_mesh, exact_hulls, portals, corners, (float(max_open), 0.18)


def generate_automotive_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    _, mesh, hulls, _, _, _ = generate_automotive_shell(guide, rng)
    return mesh, hulls
