"""
MP3D-Synth v6.0 汽车白车身拓扑插件（`automotive_biw`，含真实 BIW 与 6 级真实尺寸梯度程序化车身）。

零旧版遗留（彻底剥离旧版直角方盒 CSG 与冗余凸包），统一注册至 `@register_workpiece("automotive_biw")`。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..config.constraints import ConstraintConfig
from ..core.schema import InteriorCornerZone, PortalSpec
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
    make_line_polyline,
    sample_rect_perimeter_segments,
    sdf_ellipsoid_dome,
    sdf_rrect_tunnel,
    smax_c2,
    smin_c2,
    smoothstep_c2,
)
from .real_biw import is_real_biw_subtype, load_real_biw_workpiece
from .registry import GuideWorkspace, WorkpieceBuildResult, register_workpiece


def _eval_automotive_profile_z(
    X: np.ndarray, hx: float, x_firewall: float, x_roof_f: float, x_roof_r: float,
    x_trunk: float, z_floor: float, z_belt: float, z_hood: float, z_roof: float, subtype: str,
) -> np.ndarray:
    nose_drop = 0.16 if subtype == "sports_coupe_biw" else (0.11 if subtype in ("mpv_7seat_biw", "van_frame") else 0.13)
    t_hood = np.clip((X - x_firewall) / max(0.25, hx - x_firewall), 0.0, 1.2)
    z_front_line = z_hood - nose_drop * (t_hood ** 1.25)
    z_ws_line = z_roof - (z_roof - z_hood) * ((X - x_roof_f) / max(0.18, x_firewall - x_roof_f))

    if subtype == "sports_coupe_biw":
        z_rear_line = z_roof - (z_roof - (z_belt + 0.08)) * np.clip((x_roof_r - X) / max(0.35, x_roof_r + hx), 0.0, 1.2)
        z_upper = smin_c2(smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.14), z_rear_line, k=0.22)
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.14)
        return (1.0 - w_f) * z_upper + w_f * z_front_line

    if subtype == "sedan_biw":
        z_deck = z_belt + 0.03
        z_rw_line = z_roof - (z_roof - z_deck) * ((x_roof_r - X) / max(0.20, x_roof_r - x_trunk))
        z_deck_line = z_deck - 0.07 * np.clip((x_trunk - X) / max(0.20, x_trunk + hx), 0.0, 1.2)
        z_cabin = smin_c2(smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12), z_rw_line, k=0.14)
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
        w_r = smoothstep_c2(-X, -x_trunk - 0.06, -x_trunk + 0.12)
        return (1.0 - w_r) * ((1.0 - w_f) * z_cabin + w_f * z_front_line) + w_r * z_deck_line

    if subtype == "fullsize_pickup_biw":
        z_bed_rail = z_belt + 0.04
        z_rw_line = z_roof - (z_roof - z_bed_rail) * ((x_roof_r - X) / max(0.10, x_roof_r - x_trunk))
        z_cabin = smin_c2(smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12), z_rw_line, k=0.075)
        w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
        w_r = smoothstep_c2(-X, -x_trunk - 0.05, -x_trunk + 0.08)
        return (1.0 - w_r) * ((1.0 - w_f) * z_cabin + w_f * z_front_line) + w_r * z_bed_rail

    z_tail_end = z_roof - (0.22 if subtype in ("compact_hatch_biw", "hatchback_biw") else 0.10)
    z_rear_line = z_roof - (z_roof - z_tail_end) * np.clip((x_roof_r - X) / max(0.16, x_roof_r + hx), 0.0, 1.2)
    z_cabin = smin_c2(smin_c2(np.full_like(X, z_roof), z_ws_line, k=0.12), z_rear_line, k=0.12)
    w_f = smoothstep_c2(X, x_firewall - 0.06, x_firewall + 0.12)
    return (1.0 - w_f) * z_cabin + w_f * z_front_line


@register_workpiece("automotive_biw")
def build_automotive_workpiece(
    guide: GuideWorkspace,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
) -> Optional[WorkpieceBuildResult]:
    """生成真实资产白车身或 6 级真实尺寸梯度的一体化 C2 冲压工艺微细节类汽车白车身。"""
    if is_real_biw_subtype(guide.topology_subtype):
        res = load_real_biw_workpiece(guide, rng)
        if res is not None:
            return res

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
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.36, hx * 0.12, -hx * 0.40, -hx * 0.88, 0.77, False
    elif subtype == "sedan_biw":
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.42, hx * 0.20, -hx * 0.38, -hx * 0.62, 0.81, True
    elif is_pickup:
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.50, hx * 0.32, -hx * 0.24, -hx * 0.32, 0.86, True
    elif is_offroad:
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.46, hx * 0.26, -hx * 0.86, -hx * 0.96, 0.87, False
    elif is_mpv_or_van:
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.62, hx * 0.44, -hx * 0.88, -hx * 0.97, 0.89, False
    else:
        x_firewall, x_roof_f, x_roof_r, x_trunk, roof_y_ratio, has_step_trunk = hx * 0.46, hx * 0.24, -hx * 0.72, -hx * 0.94, 0.83, False

    wt = float(rng.uniform(0.068, 0.080))
    hy_roof = hy * roof_y_ratio
    x_b_pillar = 0.5 * (max(x_trunk, -hx * 0.82) + x_firewall) + float(rng.uniform(-0.04, 0.04))

    pad = 0.14
    sculptor = C2VoxelSculptor(
        bbox_min=np.array([-hx - pad, -hy - pad, 0.0]),
        bbox_max=np.array([hx + pad, hy + pad, z_roof + pad]),
        voxel_size=(0.038 if 2.0 * hx >= 4.9 else 0.035),
        max_voxels=(680_000 if 2.0 * hx >= 4.9 else 540_000),
    )

    def _eval_monocoque(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        z_top_x = _eval_automotive_profile_z(X, hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype)
        t_tumble = smoothstep_c2(Z, z_belt - 0.06, z_roof)
        y_half = hy * (1.0 - (1.0 - roof_y_ratio) * t_tumble) * (1.0 - 0.07 * smoothstep_c2(np.abs(X), hx * 0.68, hx * 1.02))
        d_out = smax_c2(smax_c2(smax_c2(np.abs(X) - hx, np.abs(Y) - y_half, k=0.085), Z - z_top_x, k=0.075), z_floor - Z, k=0.045)
        return smax_c2(d_out, -(d_out + wt), k=0.020)

    sculptor.add_sdf(np.array([-hx, -hy, z_floor]), np.array([hx, hy, z_roof]), _eval_monocoque, k_smooth=0.020, pad_extra=0.09)

    # 内部结构件（通道脊梁 / 地板座椅横梁 / 车顶加强弓梁 / 仪表横梁 / 防火墙 / 后隔框）
    sculptor.add_round_box(np.array([x_trunk + 0.04, -0.145, z_floor + wt - 0.01]), np.array([x_firewall, 0.145, z_floor + wt + 0.155]), r_edge=0.022, k_smooth=0.016)
    floor_cb_xs: List[float] = []
    for x_cb in [x_b_pillar + 0.34, x_b_pillar - 0.32]:
        if x_trunk + 0.18 < x_cb < x_firewall - 0.18:
            floor_cb_xs.append(float(x_cb))
            sculptor.add_round_box(np.array([x_cb - 0.055, -hy + wt + 0.01, z_floor + wt - 0.01]), np.array([x_cb + 0.055, hy - wt - 0.01, z_floor + wt + 0.078]), r_edge=0.012, k_smooth=0.012)
    sculptor.add_round_box(np.array([x_b_pillar - 0.075, -hy_roof + 0.03, z_roof - wt - 0.082]), np.array([x_b_pillar + 0.075, hy_roof - 0.03, z_roof - 0.005]), r_edge=0.014, k_smooth=0.015)
    sculptor.add_capsule(np.array([x_firewall - wt - 0.08, -hy + wt + 0.04, z_belt - 0.05]), np.array([x_firewall - wt - 0.08, hy - wt - 0.04, z_belt - 0.05]), radius=0.045, k_smooth=0.020)
    sculptor.add_round_box(np.array([x_firewall - 0.5 * wt, -hy + 0.02, z_floor + 0.01]), np.array([x_firewall + 0.5 * wt, hy - 0.02, z_hood - 0.01]), r_edge=0.012, k_smooth=0.014)
    sculptor.subtract_cylinder_tunnel(np.array([x_firewall, 0.0, 0.5 * (z_floor + z_hood) - 0.02]), np.array([1.0, 0.0, 0.0]), float(rng.uniform(0.21, 0.25)), wt + 0.08, wt + 0.08, k_smooth=0.020)
    if has_step_trunk:
        sculptor.add_round_box(np.array([x_trunk - 0.5 * wt, -hy + 0.03, z_floor + 0.01]), np.array([x_trunk + 0.5 * wt, hy - 0.03, z_belt + 0.02]), r_edge=0.018, k_smooth=0.032)
        sculptor.subtract_rrect_tunnel(
            np.array([x_trunk, 0.0, 0.5 * (z_floor + wt + z_belt)]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]),
            min(0.42, hy * 0.46), min(0.24, (z_belt - z_floor - wt) * 0.36), 0.065, wt + 0.08, wt + 0.08, k_smooth=0.022,
        )

    # 前后轮拱内轮罩与减震器塔包
    x_wf = float(x_firewall + 0.46 * (hx - x_firewall))
    x_wr = float(-hx + 0.23 * (2.0 * hx))
    z_wheel_c = float(z_floor + 0.06)
    r_wheel_cut = float(np.clip(body_h * 0.255, 0.30, 0.36))
    r_dome_y = 0.29
    for xw, is_front in [(x_wf, True), (x_wr, False)]:
        for side in (-1.0, 1.0):
            dome_c = np.array([xw, side * (hy - 0.02), z_wheel_c + 0.01], dtype=np.float64)
            dome_r = (r_wheel_cut + 0.125, r_dome_y + 0.115, r_wheel_cut + 0.125)
            sculptor.add_sdf(dome_c - np.array(dome_r), dome_c + np.array(dome_r), lambda X, Y, Z, dc=dome_c, dr=dome_r: smax_c2(sdf_ellipsoid_dome(X, Y, Z, dc, dr), z_floor - Z, k=0.025), k_smooth=0.036)
            if is_front:
                z_st_cap = z_hood - 0.085
                st_c = np.array([xw - 0.04, side * (hy - 0.24), z_st_cap - 0.08], dtype=np.float64)
                st_r = (0.145, 0.135, 0.175)
                sculptor.add_sdf(st_c - np.array(st_r), st_c + np.array(st_r), lambda X, Y, Z, sc=st_c, sr=st_r, zc=z_st_cap: smax_c2(sdf_ellipsoid_dome(X, Y, Z, sc, sr), Z - zc, k=0.036), k_smooth=0.034)
            sculptor.subtract_cylinder_tunnel(np.array([xw, side * (hy + 0.02), z_wheel_c]), np.array([0.0, side, 0.0]), r_wheel_cut, 0.16, r_dome_y - 0.090, k_smooth=0.024)
    sculptor.add_capsule(np.array([x_wf - 0.05, -(hy - 0.14), z_hood - 0.08]), np.array([x_wf - 0.05, (hy - 0.14), z_hood - 0.08]), radius=0.032, k_smooth=0.025)

    for sx in (-hx * 0.56, hx * 0.52):
        for sy in (-hy * 0.72, hy * 0.72):
            sculptor.add_round_box(np.array([sx - 0.085, sy - 0.085, 0.0]), np.array([sx + 0.085, sy + 0.085, z_floor + 0.04]), r_edge=0.022, k_smooth=0.032)

    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0
    cabin_min = [float(x_trunk + wt + 0.04), float(-hy + wt + 0.04), float(z_floor + wt + 0.04)]
    cabin_max = [float(x_firewall - wt - 0.04), float(hy - wt - 0.04), float(z_roof - wt - 0.04)]

    # (A) 开放式前机舱 + 水箱双格栅框
    eng_x0, eng_x1 = x_firewall + 0.08, hx - 0.14
    eng_cx, eng_len, eng_w = 0.5 * (eng_x0 + eng_x1), max(0.36, eng_x1 - eng_x0), max(0.68, 2.0 * (hy - 0.24))
    sculptor.subtract_rrect_tunnel(
        np.array([eng_cx, 0.0, z_hood - 0.02]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]),
        0.5 * eng_len, 0.5 * eng_w, 0.095, 0.22, max(0.22, z_hood - z_floor - wt - 0.12), k_smooth=0.024,
    )
    grille_h = max(0.24, (z_hood - z_floor - wt) * 0.52)
    grille_cz = z_floor + wt + 0.08 + 0.5 * grille_h
    grille_side_w = max(0.32, hy * 0.58)
    for g_side in (-1.0, 1.0):
        sculptor.subtract_rrect_tunnel(
            np.array([hx - 0.04, g_side * (0.08 + 0.5 * grille_side_w), grille_cz]),
            np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]),
            0.5 * grille_side_w, 0.5 * grille_h, 0.055, 0.14, 0.18, k_smooth=0.020,
        )
    portals.append(PortalSpec(pid, "engine_bay_open", "rect", [float(eng_cx), 0.0, float(z_hood - 0.05)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], float(eng_len), float(eng_w), wt, float(max(0.30, z_hood - z_floor - wt)), [float(x_firewall + wt), float(-hy + wt + 0.14), float(z_floor + wt)], [float(hx - wt), float(hy - wt - 0.14), float(z_hood - 0.04)]))
    pid += 1

    # (B) 车顶双区全景天窗
    roof_bays: List[Tuple[str, float, float, float]] = []
    roof_y_open = max(0.68, 2.0 * hy_roof - 0.30)
    if (x_roof_f - 0.11) - (x_b_pillar + 0.10) >= 0.36:
        roof_bays.append(("roof_front_bay", 0.5 * (x_b_pillar + 0.10 + x_roof_f - 0.11), (x_roof_f - 0.11) - (x_b_pillar + 0.10), roof_y_open))
    if (x_b_pillar - 0.10) - (x_roof_r + 0.12) >= 0.36:
        roof_bays.append(("roof_rear_bay", 0.5 * (x_roof_r + 0.12 + x_b_pillar - 0.10), (x_b_pillar - 0.10) - (x_roof_r + 0.12), roof_y_open))
    if not roof_bays:
        roof_bays.append(("roof_panoramic_bay", 0.5 * (x_roof_f + x_roof_r), max(0.48, (x_roof_f - x_roof_r) * 0.62), roof_y_open))
    for rname, rcx, rlen, rw in roof_bays:
        sculptor.subtract_rrect_tunnel(np.array([rcx, 0.0, z_roof - 0.5 * wt]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.5 * rlen, 0.5 * rw, 0.075, 0.16, wt + 0.12, k_smooth=0.022)
        portals.append(PortalSpec(pid, rname, "rect", [float(rcx), 0.0, float(z_roof - 0.5 * wt)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], float(rlen), float(rw), wt, float(body_h * 0.80), cabin_min, cabin_max))
        pid += 1

    # (C) 两侧真实比例车门与侧窗洞（含大型 7座 MPV / 全尺寸硬派越野 3 排大侧窗）
    pillar_gap = float(rng.choice([0.14, 0.17, 0.20, 0.23]))
    z_door_bot = z_floor + wt + float(rng.uniform(0.14, 0.19))
    z_door_top = z_roof - wt - float(rng.uniform(0.10, 0.14))
    h_door = float(np.clip(z_door_top - z_door_bot, 0.56, 0.78))
    z_door_mid = 0.5 * (z_door_bot + z_door_top)
    cabin_x0, cabin_x1 = x_trunk + 0.16, x_firewall - 0.18
    cabin_span = max(1.06, cabin_x1 - cabin_x0)

    if subtype == "sports_coupe_biw":
        w_fd = float(np.clip(cabin_span * 0.48, 0.68, 0.82))
        w_qtr = float(np.clip(cabin_span * 0.26, 0.42, 0.54))
        cx_fd = float(cabin_x1 - 0.5 * w_fd - 0.04)
        cx_rd = float(cx_fd - 0.5 * w_fd - pillar_gap - 0.5 * w_qtr)
        side_holes_spec = [("rear_quarter", cx_rd, w_qtr, h_door * 0.76, z_door_mid - 0.04), ("front_door", cx_fd, w_fd, h_door, z_door_mid)]
    elif is_mpv_or_van or is_offroad:
        w_win = float(np.clip((cabin_span - 2.0 * pillar_gap - 0.08) / 3.0, 0.58, 0.86))
        cx_mid = 0.5 * (cabin_x0 + cabin_x1)
        step_x = w_win + pillar_gap
        side_holes_spec = [("rear_window", cx_mid - step_x, w_win, h_door * (0.86 if is_offroad else 1.0), z_door_mid), ("mid_door", cx_mid, w_win, h_door, z_door_mid), ("front_door", cx_mid + step_x, w_win, h_door, z_door_mid)]
    else:
        w_each = float(np.clip((cabin_span - pillar_gap - 0.08) * 0.5, 0.56, 0.84))
        side_holes_spec = [("rear_door", float(x_b_pillar - 0.5 * pillar_gap - 0.5 * w_each), w_each, h_door, z_door_mid), ("front_door", float(x_b_pillar + 0.5 * pillar_gap + 0.5 * w_each), w_each, h_door, z_door_mid)]

    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        y_wall_mid = side * (0.5 * (hy + hy_roof) - 0.3 * wt)
        d_neg_side = hy * (1.0 - roof_y_ratio) + wt + 0.14
        for d_name, d_cx, d_w, d_h, d_cz in side_holes_spec:
            c_door = np.array([d_cx, side * (hy - 0.05), d_cz], dtype=np.float64)
            b_ext = np.array([0.5 * d_w + 0.04, max(0.18, d_neg_side) + 0.06, 0.5 * d_h + 0.06])
            sculptor.subtract_sdf(
                c_door - b_ext, c_door + b_ext,
                lambda X, Y, Z, cd=c_door, dw=d_w, dh=d_h, s=side, dn=d_neg_side: smax_c2(
                    sdf_rrect_tunnel(X, Y, Z, cd, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, s, 0.0]), 0.5 * dw, 0.5 * dh, 0.075, 0.18, dn),
                    Z - (_eval_automotive_profile_z(X, hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype) - 0.135),
                    k=0.042,
                ),
                k_smooth=0.022,
            )
            z_prof_c = float(_eval_automotive_profile_z(np.array([d_cx]), hx, x_firewall, x_roof_f, x_roof_r, x_trunk, z_floor, z_belt, z_hood, z_roof, subtype)[0])
            eff_top, eff_bot = min(d_cz + 0.5 * d_h, z_prof_c - 0.135), d_cz - 0.5 * d_h
            portals.append(PortalSpec(pid, f"{stag}_{d_name}", "rect", [float(d_cx), float(y_wall_mid), float(0.5 * (eff_bot + eff_top))], [0.0, float(side), 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], float(d_w), float(max(0.36, eff_top - eff_bot)), wt, float(hy * 1.75), cabin_min, cabin_max))
            pid += 1

    # (D) 大倾角前挡风玻璃开孔
    ws_center = np.array([0.5 * (x_firewall + x_roof_f), 0.0, 0.5 * (z_hood + z_roof)], dtype=np.float64)
    ws_slope = np.array([x_roof_f - x_firewall, 0.0, z_roof - z_hood], dtype=np.float64)
    ws_len_tot = float(np.linalg.norm(ws_slope))
    ws_slope /= max(1e-6, ws_len_tot)
    ws_normal = np.array([ws_slope[2], 0.0, -ws_slope[0]], dtype=np.float64)
    if ws_normal[0] < 0.0:
        ws_normal = -ws_normal
    ws_normal /= max(1e-6, float(np.linalg.norm(ws_normal)))
    ws_w, ws_h = float(max(0.70, 2.0 * hy_roof - 0.38)), float(max(0.40, ws_len_tot - 0.20))
    sculptor.subtract_rrect_tunnel(ws_center, np.array([0.0, 1.0, 0.0]), ws_slope, ws_normal, 0.5 * ws_w, 0.5 * ws_h, 0.075, 0.20, 0.22, k_smooth=0.022)
    portals.append(PortalSpec(pid, "windshield_front", "rect", ws_center.tolist(), ws_normal.tolist(), [0.0, 1.0, 0.0], ws_slope.tolist(), ws_w, ws_h, wt, float(cabin_span * 0.65), cabin_min, cabin_max))
    pid += 1

    # (E) 车尾开孔（三厢后备箱 / 全尺寸皮卡 100% 敞开长货斗+后尾门 / 溜背尾窗 / 两厢尾门框）
    if has_step_trunk:
        rw_center = np.array([0.5 * (x_trunk + x_roof_r), 0.0, 0.5 * (z_belt + 0.03 + z_roof)], dtype=np.float64)
        rw_slope = np.array([x_roof_r - x_trunk, 0.0, z_roof - (z_belt + 0.03)], dtype=np.float64)
        rw_len_tot = float(np.linalg.norm(rw_slope))
        rw_slope /= max(1e-6, rw_len_tot)
        rw_normal = np.array([-rw_slope[2], 0.0, rw_slope[0]], dtype=np.float64)
        if rw_normal[0] > 0.0:
            rw_normal = -rw_normal
        rw_normal /= max(1e-6, float(np.linalg.norm(rw_normal)))
        rw_w, rw_h = float(max(0.74, 2.0 * hy_roof - 0.30)), float(max(0.38, rw_len_tot - 0.14))
        sculptor.subtract_rrect_tunnel(rw_center, np.array([0.0, 1.0, 0.0]), rw_slope, rw_normal, 0.5 * rw_w, 0.5 * rw_h, 0.070, 0.20, 0.22, k_smooth=0.022)
        portals.append(PortalSpec(pid, "rear_windshield_portal", "rect", rw_center.tolist(), rw_normal.tolist(), [0.0, 1.0, 0.0], rw_slope.tolist(), rw_w, rw_h, wt, float(cabin_span * 0.65), cabin_min, cabin_max))
        pid += 1

        trk_x0, trk_x1 = -hx + (0.09 if is_pickup else 0.11), x_trunk - (0.06 if is_pickup else 0.07)
        if trk_x1 - trk_x0 >= 0.32:
            trk_cx, trk_len = 0.5 * (trk_x0 + trk_x1), trk_x1 - trk_x0
            trk_w = max(0.72, 2.0 * (hy - (0.14 if is_pickup else 0.24)))
            z_bed_top = (z_belt + 0.04) if is_pickup else z_belt
            sculptor.subtract_rrect_tunnel(
                np.array([trk_cx, 0.0, z_bed_top + 0.04]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]),
                0.5 * trk_len, 0.5 * trk_w, (0.060 if is_pickup else 0.085), 0.28, max(0.24, z_bed_top - z_floor - wt - (0.06 if is_pickup else 0.14)), k_smooth=0.022,
            )
            bed_min = [float(-hx + wt), float(-hy + wt + 0.10), float(z_floor + wt)]
            bed_max = [float(x_trunk - wt), float(hy - wt - 0.10), float(z_bed_top - 0.02)]
            portals.append(PortalSpec(pid, ("pickup_bed_open" if is_pickup else "rear_trunk_open"), "rect", [float(trk_cx), 0.0, float(z_bed_top)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], float(trk_len), float(trk_w), wt, float(max(0.32, z_bed_top - z_floor - wt)), bed_min, bed_max))
            pid += 1
            if is_pickup:
                tg_p_h = max(0.36, (z_bed_top - z_floor - wt) * 0.72)
                tg_p_cz, tg_p_w = z_floor + wt + 0.10 + 0.5 * tg_p_h, max(0.86, trk_w - 0.10)
                sculptor.subtract_rrect_tunnel(np.array([-hx + 0.04, 0.0, tg_p_cz]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), 0.5 * tg_p_w, 0.5 * tg_p_h, 0.055, 0.18, 0.22, k_smooth=0.020)
                portals.append(PortalSpec(pid, "pickup_rear_tailgate", "rect", [float(-hx + 0.5 * wt), 0.0, float(tg_p_cz)], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], float(tg_p_w), float(tg_p_h), wt, float(trk_len * 0.85), bed_min, bed_max))
                pid += 1
    elif subtype == "sports_coupe_biw":
        z_tail_end = z_belt + 0.10
        fb_c = np.array([0.5 * (x_roof_r + (-hx + 0.12)), 0.0, 0.5 * (z_roof + z_tail_end)], dtype=np.float64)
        fb_sl = np.array([x_roof_r - (-hx + 0.12), 0.0, z_roof - z_tail_end], dtype=np.float64)
        fb_len = float(np.linalg.norm(fb_sl))
        fb_sl /= max(1e-6, fb_len)
        fb_n = np.array([-fb_sl[2], 0.0, fb_sl[0]], dtype=np.float64)
        if fb_n[0] > 0.0:
            fb_n = -fb_n
        fb_n /= max(1e-6, float(np.linalg.norm(fb_n)))
        fb_w, fb_h = float(max(0.76, 2.0 * hy_roof - 0.28)), float(np.clip(fb_len - 0.22, 0.52, 0.88))
        sculptor.subtract_rrect_tunnel(fb_c, np.array([0.0, 1.0, 0.0]), fb_sl, fb_n, 0.5 * fb_w, 0.5 * fb_h, 0.085, 0.22, 0.26, k_smooth=0.024)
        portals.append(PortalSpec(pid, "rear_fastback_hatch", "rect", fb_c.tolist(), fb_n.tolist(), [0.0, 1.0, 0.0], fb_sl.tolist(), fb_w, fb_h, wt, float(cabin_span * 0.72), cabin_min, cabin_max))
        pid += 1
    else:
        tg_h = float(np.clip(body_h * 0.56, 0.58, 0.82))
        tg_cz = z_floor + wt + 0.16 + 0.5 * tg_h
        tg_w = float(max(0.84, 2.0 * hy_roof - 0.30))
        sculptor.subtract_rrect_tunnel(np.array([-hx + 0.06, 0.0, tg_cz]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), 0.5 * tg_w, 0.5 * tg_h, 0.085, 0.20, 0.26, k_smooth=0.024)
        portals.append(PortalSpec(pid, "rear_tailgate_hatch", "rect", [float(-hx + 0.5 * wt), 0.0, float(tg_cz)], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], tg_w, tg_h, wt, float(cabin_span * 0.74), cabin_min, cabin_max))
        pid += 1

    base_mesh = sculptor.extract_mesh(keep_min_ratio=0.02)
    if len(base_mesh.faces) < 200:
        return None

    crown = MacroCrowningWarp(
        hx=hx, hy=hy, z_floor=z_floor, z_top=z_roof,
        roof_crown_z=float(rng.uniform(0.032, 0.048)), side_barrel_y=float(rng.uniform(0.022, 0.036)),
        nose_taper_y=float(rng.uniform(0.038, 0.060)), hood_drop_z=float(rng.uniform(0.028, 0.045)),
        x_hood_start=float(x_firewall / max(hx, 0.3)), asymmetric_twist_y=float(rng.uniform(0.004, 0.009)),
    )
    base_mesh.vertices = crown.warp_points(np.asarray(base_mesh.vertices, dtype=np.float64))
    base_mesh.fix_normals()

    y_in, z_fl_in, z_rf_in = hy - wt, z_floor + wt, z_roof - wt
    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        bis_tr = np.array([-0.25, -side, -1.0]); bis_tr /= np.linalg.norm(bis_tr)
        bis_rc = np.array([0.45, -side, -0.85]); bis_rc /= np.linalg.norm(bis_rc)
        corners.extend([
            InteriorCornerZone(f"biw_{stag}_roof_apillar_L_corner", [float(x_b_pillar + 0.14), float(side * (hy_roof - 0.06)), float(z_rf_in)], [float(x_firewall - 0.14), float(side * (y_in - 0.02)), float(z_door_top - 0.10)], bis_tr.tolist(), [0.0, float(-side), 0.0], [0.0, 0.0, -1.0], [0.0, float(side), 0.0], True, True, [float(x_roof_f - 0.05), float(side * (hy_roof - 0.05)), float(z_rf_in)]),
            InteriorCornerZone(f"biw_{stag}_roof_bpillar_corner", [float(x_b_pillar - 0.34), float(side * (hy_roof - 0.06)), float(z_rf_in)], [float(x_b_pillar + 0.32), float(side * (hy_roof - 0.06)), float(z_rf_in)], [0.0, float(-side * 0.707), -0.707], [0.0, float(-side), 0.0], [0.0, 0.0, -1.0], [0.0, float(side), 0.0], True, True),
            InteriorCornerZone(f"biw_{stag}_rear_tailgate_L_corner", [float(x_trunk + wt + 0.06), float(side * (hy_roof * 0.45)), float(z_door_top)], [float(x_trunk + wt + 0.06), float(side * (y_in - 0.04)), float(z_fl_in + 0.32)], bis_rc.tolist(), [1.0, 0.0, 0.0], [0.0, float(-side), 0.0], [0.0, float(side), 0.0], True, True, [float(x_trunk + wt + 0.06), float(side * (y_in - 0.06)), float(z_door_top - 0.02)]),
            InteriorCornerZone(f"biw_{stag}_sill_floor_front_corner", [float(x_b_pillar + 0.08), float(side * y_in), float(z_fl_in)], [float(x_firewall - wt - 0.08), float(side * y_in), float(z_fl_in)], [0.0, float(-side * 0.707), 0.707], [0.0, float(-side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, True),
            InteriorCornerZone(f"biw_{stag}_interior_long_sill_rail", [float(max(x_trunk + 0.25, -hx * 0.76)), float(side * y_in), float(z_fl_in)], [float(x_firewall - wt - 0.10), float(side * y_in), float(z_fl_in)], [0.0, float(-side * 0.707), 0.707], [0.0, float(-side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, False),
            InteriorCornerZone(f"biw_{stag}_interior_long_tunnel_rail", [float(x_trunk + wt + 0.14), float(side * 0.15), float(z_fl_in)], [float(x_firewall - wt - 0.14), float(side * 0.15), float(z_fl_in)], [0.0, float(side * 0.707), 0.707], [0.0, float(side), 0.0], [0.0, 0.0, 1.0], [0.0, float(-side), 0.0], True, False),
            InteriorCornerZone(f"biw_{stag}_ext_roof_gutter_crease", [float(x_roof_r + 0.12), float(side * hy_roof), float(z_roof)], [float(x_roof_f - 0.12), float(side * hy_roof), float(z_roof)], [0.0, float(side * 0.707), 0.707], [0.0, float(side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], False, False),
            InteriorCornerZone(f"biw_{stag}_roof_cant_rail_long", [float(x_roof_r + 0.06), float(side * (hy_roof - 0.05)), float(z_rf_in)], [float(x_roof_f - 0.06), float(side * (hy_roof - 0.05)), float(z_rf_in)], [0.0, float(-side * 0.707), -0.707], [0.0, float(-side), 0.0], [0.0, 0.0, -1.0], [0.0, float(side), 0.0], True, True),
            InteriorCornerZone(f"biw_{stag}_engbay_floor_L_corner", [float(hx - 0.16), float(side * (hy - 0.24)), float(z_fl_in)], [float(x_firewall + 0.5 * wt + 0.02), float(side * 0.22), float(z_fl_in)], [0.577, float(-side * 0.577), 0.577], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, False, [float(x_firewall + 0.5 * wt + 0.02), float(side * (hy - 0.24)), float(z_fl_in)]),
        ])
        x_rear_in = -hx + wt + 0.06
        if x_trunk - x_rear_in >= 0.26 or not has_step_trunk:
            x_r_start = float(max(x_rear_in + 0.28, x_trunk - 0.04) if has_step_trunk else (x_b_pillar - 0.22))
            corners.append(InteriorCornerZone(f"biw_{stag}_rear_trunk_floor_L_corner", [x_r_start, float(side * (y_in - 0.04)), float(z_fl_in)], [float(x_rear_in), float(side * 0.16), float(z_fl_in)], [0.577, float(-side * 0.577), 0.577], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, False, [float(x_rear_in), float(side * (y_in - 0.06)), float(z_fl_in)]))
    corners.append(InteriorCornerZone("biw_firewall_floor_cross_corner", [float(x_firewall - wt), float(-y_in * 0.75), float(z_fl_in)], [float(x_firewall - wt), float(y_in * 0.75), float(z_fl_in)], [-0.707, 0.0, 0.707], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], True, False))
    for idx_cb, x_cb in enumerate(floor_cb_xs):
        corners.append(InteriorCornerZone(f"biw_floor_crossmember_root_{idx_cb}", [float(x_cb + 0.065), float(-y_in * 0.85), float(z_fl_in)], [float(x_cb + 0.065), float(y_in * 0.85), float(z_fl_in)], [0.707, 0.0, 0.707], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], True, False))

    portals = crown.warp_portals(portals)
    corners = crown.warp_corner_zones(corners)

    # Stage 2: F1~F8 C2 冲压工艺微细节 + 内腔锐角深缝
    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []
    sharp_creases: List[SharpInteriorCreaseSpec] = []

    for p in portals:
        if p.name in ("engine_bay_open", "rear_trunk_open", "pickup_bed_open", "windshield_front"):
            continue
        segs = sample_rect_perimeter_segments(np.asarray(p.center), np.asarray(p.tangent_u), np.asarray(p.tangent_v), 0.5 * p.width, 0.5 * p.height, offset_out=0.044, corner_trim=0.068, n_pts=14)
        for s_i, seg_pts in enumerate(segs):
            hemming_beads.append(HemmingBeadSpec(f"hem_{p.name}_{s_i}", seg_pts, np.asarray(p.entry_normal), float(rng.uniform(0.015, 0.020)), float(rng.uniform(0.028, 0.036)), float(rng.uniform(0.014, 0.018)), float(rng.uniform(0.040, 0.052)), 0.062, 0.009))

    for xw, wtag in [(x_wf, "front"), (x_wr, "rear")]:
        for side in (-1.0, 1.0):
            arc_c = crown.warp_points(np.array([[xw, side * hy, z_wheel_c]]))[0]
            angs = np.linspace(0.32, np.pi - 0.32, 18)
            r_lip = r_wheel_cut + 0.056
            arc_pts = np.column_stack([arc_c[0] + r_lip * np.cos(angs), np.full_like(angs, arc_c[1]), arc_c[2] + r_lip * np.sin(angs)])
            hemming_beads.append(HemmingBeadSpec(f"wheel_arch_hem_{wtag}_{'r' if side > 0 else 'l'}", arc_pts, np.array([0.0, side, 0.0]), float(rng.uniform(0.015, 0.020)), 0.036, float(rng.uniform(0.013, 0.017)), 0.046, 0.068, 0.009))

    rail_x0, rail_x1 = float(max(x_trunk + 0.24, x_b_pillar - 0.52)), float(min(x_firewall - 0.22, x_b_pillar + 0.56))
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for ry_frac, rtag in [(0.34, "inner"), (0.68, "outer")]:
            ry = side * (hy * ry_frac)
            p0_r, p1_r = crown.warp_points(np.array([[rail_x0, ry, z_fl_in], [rail_x1, ry, z_fl_in]]))
            stamped_channels.append(StampedChannelSpec(f"seat_rail_{stag}_{rtag}", make_line_polyline(p0_r, p1_r, 22), np.array([0.0, 0.0, 1.0]), -float(rng.uniform(0.018, 0.025)), float(rng.uniform(0.005, 0.008)), float(rng.uniform(0.062, 0.082)), 0.115, 0.013, True))
        p0_s, p1_s = crown.warp_points(np.array([[rail_x0 - 0.06, side * (hy - wt - 0.10), z_fl_in], [rail_x1 + 0.06, side * (hy - wt - 0.10), z_fl_in]]))
        stamped_channels.append(StampedChannelSpec(f"floor_rib_{stag}", make_line_polyline(p0_s, p1_s, 18), np.array([0.0, 0.0, 1.0]), float(rng.uniform(0.012, 0.017)), -0.004, 0.052, 0.095, 0.012))
        p0_g, p1_g = crown.warp_points(np.array([[x_roof_r + 0.14, side * (hy_roof - 0.09), z_roof], [x_roof_f - 0.14, side * (hy_roof - 0.09), z_roof]]))
        stamped_channels.append(StampedChannelSpec(f"roof_gutter_{stag}", make_line_polyline(p0_g, p1_g, 18), np.array([0.0, 0.0, 1.0]), -float(rng.uniform(0.012, 0.017)), 0.0045, 0.048, 0.090, 0.009))
        xs_sw = np.linspace(x_wr + r_wheel_cut + 0.06, x_wf - r_wheel_cut - 0.06, 20)
        if len(xs_sw) >= 4 and xs_sw[-1] - xs_sw[0] > 0.45:
            zs_sw = z_belt - 0.12 + 0.035 * np.sin(np.linspace(-0.6, 1.0, len(xs_sw)))
            stamped_channels.append(StampedChannelSpec(f"swage_{stag}", crown.warp_points(np.column_stack([xs_sw, np.full_like(xs_sw, side * hy), zs_sw])), np.array([0.0, side, 0.0]), float(rng.uniform(0.017, 0.023)), -float(rng.uniform(0.006, 0.009)), 0.068, 0.14, 0.012))
            stamped_channels.append(StampedChannelSpec(f"rocker_{stag}", crown.warp_points(np.column_stack([xs_sw, np.full_like(xs_sw, side * hy), np.full_like(xs_sw, z_floor + 0.13)])), np.array([0.0, side, 0.0]), -float(rng.uniform(0.013, 0.018)), 0.005, 0.056, 0.11, 0.011))

        st_top, bp_c, fw_c = crown.warp_points(np.array([[x_wf - 0.04, side * (hy - 0.24), z_hood - 0.085], [x_b_pillar, side * (hy - wt), z_floor + wt + 0.34], [x_firewall - 0.5 * wt, side * (hy * 0.48), z_floor + wt + 0.28]]))
        boss_dimples.extend([
            OrganicBossDimpleSpec(f"shock_mount_{stag}", st_top, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.095, 0.090, 0.008, 0.016, 0.046, (0.0, 0.0), 0.008),
            OrganicBossDimpleSpec(f"bpillar_boss_{stag}", bp_c, np.array([0.0, -side, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.092, 0.115, 0.015, 0.010, 0.038, (0.012, -0.015), 0.013),
            OrganicBossDimpleSpec(f"fw_boss_{stag}", fw_c, np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.110, 0.095, 0.015, 0.011, 0.040, (0.010, 0.010), 0.014),
        ])
        for xf_b, ftag in [(x_wf + 0.28, "fender_f"), (x_wr - 0.26, "quarter_r")]:
            if -hx + 0.14 < xf_b < hx - 0.14:
                boss_dimples.append(OrganicBossDimpleSpec(f"{ftag}_{stag}", crown.warp_points(np.array([[xf_b, side * hy, z_belt - 0.12]]))[0], np.array([0.0, side, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.115, 0.088, 0.014, 0.009, 0.038, (0.0, 0.0), 0.015))

        p0_sv, p1_sv = crown.warp_points(np.array([[max(x_trunk + 0.14, -hx * 0.76), side * (hy - wt - 0.02), z_fl_in], [x_firewall - wt - 0.06, side * (hy - wt - 0.02), z_fl_in]]))
        p0_rv, p1_rv = crown.warp_points(np.array([[x_roof_r + 0.08, side * (hy_roof - 0.06), z_rf_in], [x_roof_f - 0.08, side * (hy_roof - 0.06), z_rf_in]]))
        sharp_creases.extend([
            SharpInteriorCreaseSpec(f"biw_sharp_sill_v_{stag}", make_line_polyline(p0_sv, p1_sv, 24), np.array([0.0, -side * 0.707, 0.707]), 0.019, 0.030, 0.004, 0.065, 0.010, 0.018),
            SharpInteriorCreaseSpec(f"biw_sharp_roof_v_{stag}", make_line_polyline(p0_rv, p1_rv, 20), np.array([0.0, -side * 0.707, -0.707]), 0.017, 0.028, 0.004, 0.065, 0.010, 0.018),
        ])
    p0_ef, p1_ef = crown.warp_points(np.array([[x_firewall + 0.5 * wt + 0.02, -(hy - 0.26), z_fl_in], [x_firewall + 0.5 * wt + 0.02, (hy - 0.26), z_fl_in]]))
    sharp_creases.append(SharpInteriorCreaseSpec("biw_sharp_eng_fw_v", make_line_polyline(p0_ef, p1_ef, 18), np.array([0.707, 0.0, 0.707]), 0.018, 0.030, 0.004, 0.065, 0.010, 0.018))

    V_base = np.asarray(base_mesh.vertices, dtype=np.float64)
    v_tree = cKDTree(V_base)

    def _snap(pts_raw: np.ndarray) -> np.ndarray:
        sp = V_base[v_tree.query(pts_raw)[1]]
        if len(sp) >= 5:
            sm = sp.copy()
            sm[1:-1] = 0.25 * sp[:-2] + 0.50 * sp[1:-1] + 0.25 * sp[2:]
            return sm
        return sp

    for hb in hemming_beads:
        hb.polyline = _snap(hb.polyline)
    for ch in stamped_channels:
        ch.polyline = _snap(ch.polyline)
    for sc in sharp_creases:
        sc.polyline = _snap(sc.polyline)
    for bd in boss_dimples:
        bd.center = V_base[int(v_tree.query(bd.center)[1])].copy()

    plan = MicroDetailPlan(
        hemming_beads=hemming_beads, stamped_channels=stamped_channels, boss_dimples=boss_dimples,
        sharp_interior_creases=sharp_creases,
        undulation=UndulationSpec(int(rng.integers(0, 2**31 - 1)), float(rng.uniform(0.0060, 0.0090)), (0.42, 0.26, 0.17), 0.055),
        interior_corrugation=HighFreqInteriorCorrugationSpec(int(rng.integers(0, 2**31 - 1)), np.array([0.5 * (x_trunk + x_firewall), 0.0, 0.5 * (z_floor + z_roof)]), float(rng.uniform(0.009, 0.0125)), (0.128, 0.088, 0.064), 0.058),
        wall_thickness_m=wt,
    )
    mesh, detail_stats = apply_micro_details_to_mesh(base_mesh, plan, portals, int(rng.integers(0, 2**31 - 1)), detail_strength=cfg.detail_strength, subdivide_rounds=1, target_edge_m=0.018, max_faces=74000)
    return WorkpieceBuildResult(
        mesh=mesh, portals=portals, corner_zones=corners, guide=guide,
        workpiece_source="procedural_v6", max_opening_m=float(max((max(p.width, p.height) for p in portals), default=0.0)),
        open_area_ratio=0.18, detail_audit=detail_stats,
    )
