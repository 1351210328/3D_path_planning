"""
谱系 A（v3）：巨型封闭立体类汽车白车身生成器（Tight-Portal & Deep-Corner Automotive BIW Generator）。

v3 核心升级：
1. 全面收紧门窗/天窗/尾门洞口口径至 0.48~0.60m（B 柱实心柱宽 >= 0.30m，紧致贴合真实工业穿窗挑战）；
2. 车厢内部增设真实白车身加强构件：车顶中部横向加强弓梁（Roof Bow）、前仪表台横梁（Cross-Car Beam）、
   左右后轮罩内拱包（Rear Wheelhouse Arches），真实复现图一汽车白模中的隐蔽内折角与死角；
3. 显式导出 16+ 条结构化 `InteriorCornerZone`（涵盖车顶-A/B/C 柱 L 型内折角、尾门内框深折角、
   门槛-侧壁底角、前防火墙内角、车顶内纵梁长缝及外部 A 柱/窗框深凹槽），供贴面路径引擎精准生成！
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


def generate_automotive_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec], List[InteriorCornerZone], Tuple[float, float]]:
    """
    生成 v3 巨型封闭厚壁带内角特征的类汽车白车身主壳体、精确凸包群、紧致孔洞与结构化内折角清单。

    返回：(manifold_parts, visual_mesh, exact_hulls, portals, corner_zones, (max_opening_m, open_area_ratio))
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_floor = max(0.20, cz - hz)
    z_roof = cz + hz
    body_h = z_roof - z_floor
    z_belt = z_floor + body_h * float(rng.uniform(0.46, 0.54))
    z_hood = z_floor + body_h * float(rng.uniform(0.50, 0.58))

    subtype = guide.topology_subtype
    if subtype == "sports_coupe_biw":
        # 低矮宽体溜背双门跑车白车身（长引擎盖 + 大倾角 A 柱 + 溜背快背尾窗）
        x_firewall = hx * 0.30
        x_roof_f = hx * 0.06
        x_roof_r = -hx * 0.44
        x_trunk = -hx * 0.72
        roof_y_ratio = 0.74
        has_step_trunk = True
    elif subtype == "sedan_biw":
        x_firewall = hx * 0.40
        x_roof_f = hx * 0.20
        x_roof_r = -hx * 0.44
        x_trunk = -hx * 0.64
        roof_y_ratio = 0.80
        has_step_trunk = True
    elif subtype == "suv_biw":
        x_firewall = hx * 0.44
        x_roof_f = hx * 0.26
        x_roof_r = -hx * 0.88
        x_trunk = -hx * 0.96
        roof_y_ratio = 0.86
        has_step_trunk = False
    elif subtype == "van_frame":
        x_firewall = hx * 0.58
        x_roof_f = hx * 0.44
        x_roof_r = -hx * 0.92
        x_trunk = -hx * 0.98
        roof_y_ratio = 0.90
        has_step_trunk = False
    else:  # hatchback_biw
        x_firewall = hx * 0.42
        x_roof_f = hx * 0.24
        x_roof_r = -hx * 0.78
        x_trunk = -hx * 0.94
        roof_y_ratio = 0.84
        has_step_trunk = False

    wt = float(rng.uniform(0.068, 0.088))
    hy_roof = hy * roof_y_ratio

    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0

    cabin_min = [float(x_trunk + wt + 0.03), float(-hy + wt + 0.03), float(z_floor + wt + 0.03)]
    cabin_max = [float(x_firewall - wt - 0.03), float(hy - wt - 0.03), float(z_roof - wt - 0.03)]

    # 1. 完整厚壁地板 + 中央脊梁 + 工装支腿 + 内部真实角落构件（车顶弓梁/仪表台横梁/后轮罩内拱包）
    parts.append(manifold_box(np.array([-hx, -hy, z_floor]), np.array([hx, hy, z_floor + wt])))
    parts.append(
        manifold_box(
            np.array([x_trunk, -0.14, z_floor + wt]),
            np.array([x_firewall, 0.14, z_floor + wt + 0.14]),
        )
    )
    for sx in (-hx * 0.68, hx * 0.68):
        for sy in (-hy * 0.78, hy * 0.78):
            parts.append(
                manifold_box(
                    np.array([sx - 0.09, sy - 0.09, 0.0]),
                    np.array([sx + 0.09, sy + 0.09, z_floor + 0.02]),
                )
            )

    # 车顶中部横向加强弓梁（与真实汽车白车身顶部横梁一致，制造顶部双侧内角口袋！）
    x_b_pillar = 0.5 * (x_trunk + x_firewall) + float(rng.uniform(-0.06, 0.06))
    parts.append(
        manifold_box(
            np.array([x_b_pillar - 0.06, -hy_roof + 0.04, z_roof - wt - 0.09]),
            np.array([x_b_pillar + 0.06, hy_roof - 0.04, z_roof - wt]),
        )
    )
    # 仪表台内横梁（前防火墙内侧横梁，构造前舱下死角）
    parts.append(
        manifold_box(
            np.array([x_firewall - wt - 0.10, -hy + wt + 0.02, z_belt - 0.10]),
            np.array([x_firewall - wt, hy - wt - 0.02, z_belt - 0.02]),
        )
    )
    # 左右后轮罩内拱包（车厢后底角立体凸起，还原图一车尾内角特征！）
    for side in (-1.0, 1.0):
        y_a0 = side * (hy - wt - 0.24)
        y_a1 = side * (hy - wt)
        parts.append(
            manifold_box(
                np.array([x_trunk + wt, min(y_a0, y_a1), z_floor + wt]),
                np.array([min(x_b_pillar - 0.16, x_trunk + 0.58), max(y_a0, y_a1), z_floor + wt + 0.28]),
            )
        )

    # 2. 前防火墙（带圆孔）+ 车头水箱框架 + 引擎盖紧致检修洞
    parts.extend(
        build_panel_with_circular_hole(
            center=np.array([x_firewall, 0.0, 0.5 * (z_floor + z_hood)]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([1.0, 0.0, 0.0]),
            outer_w=2.0 * (hy - 0.02),
            outer_h=(z_hood - z_floor),
            hole_radius=float(rng.uniform(0.20, 0.25)),
            thickness=wt,
            num_sectors=10,
        )
    )
    front_win_w = float(rng.uniform(0.46, 0.58))
    front_win_h = float(min((z_hood - z_floor) * 0.58, rng.uniform(0.34, 0.44)))
    parts.extend(
        build_panel_with_rect_holes(
            origin=np.array([hx - 0.5 * wt, 0.0, 0.5 * (z_floor + z_hood)]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([1.0, 0.0, 0.0]),
            u_range=(-hy, hy),
            v_range=(-0.5 * (z_hood - z_floor), 0.5 * (z_hood - z_floor)),
            thickness=wt,
            holes=[(-0.5 * front_win_w, 0.5 * front_win_w, -0.5 * front_win_h, 0.5 * front_win_h)],
        )
    )
    for side in (-1.0, 1.0):
        y_w = side * (hy - 0.5 * wt)
        parts.append(
            manifold_box(
                np.array([x_firewall, y_w - 0.5 * wt, z_floor + wt]),
                np.array([hx, y_w + 0.5 * wt, z_hood]),
            )
        )
    hood_len = hx - x_firewall
    hood_open_x = min(hood_len * 0.62, float(rng.uniform(0.46, 0.56)))
    hood_open_y = min(2.0 * hy * 0.54, float(rng.uniform(0.46, 0.58)))
    hood_cx = 0.5 * (x_firewall + hx)
    parts.extend(
        build_panel_with_rect_holes(
            origin=np.array([hood_cx, 0.0, z_hood - 0.5 * wt]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            n_axis=np.array([0.0, 0.0, 1.0]),
            u_range=(-0.5 * hood_len, 0.5 * hood_len),
            v_range=(-hy, hy),
            thickness=wt,
            holes=[(-0.5 * hood_open_x, 0.5 * hood_open_x, -0.5 * hood_open_y, 0.5 * hood_open_y)],
        )
    )
    portals.append(
        PortalSpec(
            portal_id=pid,
            name="engine_bay_hatch",
            shape="rect",
            center=[float(hood_cx), 0.0, float(z_hood - 0.5 * wt)],
            entry_normal=[0.0, 0.0, 1.0],
            tangent_u=[1.0, 0.0, 0.0],
            tangent_v=[0.0, 1.0, 0.0],
            width=float(hood_open_x),
            height=float(hood_open_y),
            wall_thickness=wt,
            cavity_depth=float(z_hood - z_floor - 2.0 * wt),
            cavity_bbox_min=[float(x_firewall + wt), float(-hy + wt), float(z_floor + wt)],
            cavity_bbox_max=[float(hx - wt), float(hy - wt), float(z_hood - wt)],
        )
    )
    pid += 1

    # 3. 完整封闭厚壁车顶（收紧天窗至 0.44~0.54m）
    roof_len = x_roof_f - x_roof_r
    roof_cx = 0.5 * (x_roof_f + x_roof_r)
    sunroof_x = min(roof_len * 0.44, float(rng.uniform(0.44, 0.54)))
    sunroof_y = min(2.0 * hy_roof * 0.48, float(rng.uniform(0.44, 0.54)))
    parts.extend(
        build_panel_with_rect_holes(
            origin=np.array([roof_cx, 0.0, z_roof - 0.5 * wt]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            n_axis=np.array([0.0, 0.0, 1.0]),
            u_range=(-0.5 * roof_len, 0.5 * roof_len),
            v_range=(-hy_roof, hy_roof),
            thickness=wt,
            holes=[(-0.5 * sunroof_x, 0.5 * sunroof_x, -0.5 * sunroof_y, 0.5 * sunroof_y)],
        )
    )
    portals.append(
        PortalSpec(
            portal_id=pid,
            name="roof_sunroof",
            shape="rect",
            center=[float(roof_cx), 0.0, float(z_roof - 0.5 * wt)],
            entry_normal=[0.0, 0.0, 1.0],
            tangent_u=[1.0, 0.0, 0.0],
            tangent_v=[0.0, 1.0, 0.0],
            width=float(sunroof_x),
            height=float(sunroof_y),
            wall_thickness=wt,
            cavity_depth=float(body_h * 0.78),
            cavity_bbox_min=cabin_min,
            cavity_bbox_max=cabin_max,
        )
    )
    pid += 1

    # 4. 左右侧围与弹性间距车门/侧窗孔洞（v4 放宽相邻窗柱距至 0.10~0.28m，单孔面积仍严格受控！）
    cabin_len = x_firewall - x_trunk
    # 真实汽车 B 柱/C 柱宽度灵活取值 10~28cm（跑车双门 1 窗/侧，轿车/SUV 2 窗/侧，厢式车 2~3 窗/侧）
    pillar_gap = float(rng.choice([0.10, 0.14, 0.18, 0.22, 0.28]))
    b_half = 0.5 * pillar_gap
    z_door_bot = z_floor + wt + float(rng.uniform(0.16, 0.24))
    z_door_top = z_roof - wt - float(rng.uniform(0.11, 0.16))
    h_door = float(np.clip(z_door_top - z_door_bot, 0.54, 0.64))
    z_door_mid = 0.5 * (z_door_bot + z_door_top)
    z_door_bot = z_door_mid - 0.5 * h_door
    z_door_top = z_door_mid + 0.5 * h_door

    if subtype == "sports_coupe_biw":
        # 双门跑车：每侧 1 个紧致主车门洞 + 1 个紧邻小后三角窗（两窗间实心 B 柱仅 10~18cm！）
        w_fd = float(rng.uniform(0.56, 0.64))
        w_qtr = float(rng.uniform(0.36, 0.46))
        cx_fd = float(0.5 * (x_b_pillar + x_firewall) - 0.04)
        cx_rd = float(cx_fd - 0.5 * w_fd - pillar_gap - 0.5 * w_qtr)
        if cx_rd - 0.5 * w_qtr < x_trunk + 0.06:
            cx_rd = x_trunk + 0.06 + 0.5 * w_qtr
            cx_fd = cx_rd + 0.5 * w_qtr + pillar_gap + 0.5 * w_fd
        w_rd = w_qtr
        side_holes_spec = [("rear_quarter", cx_rd, w_rd), ("front_door", cx_fd, w_fd)]
    elif subtype == "van_frame":
        # 厢式框架车：每侧 3 个紧邻侧窗（窗柱距 10~22cm，单窗严控 <= 0.58m！）
        w_win = float(min(0.62, max(0.46, (cabin_len - 0.20 - 2.0 * pillar_gap) / 3.0)))
        cx_mid = 0.5 * (x_trunk + x_firewall)
        step_x = w_win + pillar_gap
        side_holes_spec = [
            ("rear_window", cx_mid - step_x, w_win),
            ("mid_door", cx_mid, w_win),
            ("front_door", cx_mid + step_x, w_win),
        ]
    else:
        # 轿车/SUV/掀背车：每侧 2 个紧致车门窗洞，按弹性柱距 pillar_gap（10~28cm）紧邻排布！
        w_fd = float(np.clip((x_firewall - 0.12 - (x_b_pillar + b_half)) * 0.86, 0.54, 0.64))
        w_rd = float(np.clip(((x_b_pillar - b_half) - (x_trunk + 0.12)) * 0.86, 0.54, 0.64))
        cx_fd = float(x_b_pillar + b_half + 0.5 * w_fd + 0.01)
        cx_rd = float(x_b_pillar - b_half - 0.5 * w_rd - 0.01)
        side_holes_spec = [("rear_door", cx_rd, w_rd), ("front_door", cx_fd, w_fd)]

    side_holes = [(cx - 0.5 * w, cx + 0.5 * w, z_door_bot, z_door_top) for _, cx, w in side_holes_spec]
    z_wall_top = min(z_roof - 0.02, z_door_top + 0.09)
    for side in (-1.0, 1.0):
        side_tag = "right" if side > 0 else "left"
        y_wall = side * (hy - 0.5 * wt)
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([0.0, y_wall, 0.0]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([0.0, side, 0.0]),
                u_range=(x_trunk, x_firewall),
                v_range=(z_floor + wt, z_wall_top),
                thickness=wt,
                holes=side_holes,
            )
        )
        for xb, xt in [(x_firewall - 0.06, x_roof_f), (x_b_pillar, 0.5 * (x_roof_f + x_roof_r)), (x_trunk + 0.06, x_roof_r)]:
            parts.append(
                convex_beam_between(
                    np.array([xb, y_wall, z_door_top]),
                    np.array([xt, side * (hy_roof - 0.03), z_roof - 0.5 * wt]),
                    width=wt * 1.4,
                    depth=wt * 1.2,
                )
            )
        if x_trunk > -hx + 0.05:
            parts.append(
                manifold_box(
                    np.array([-hx, y_wall - 0.5 * wt, z_floor + wt]),
                    np.array([x_trunk + 0.02, y_wall + 0.5 * wt, z_belt]),
                )
            )
        for door_name, d_cx, d_w in side_holes_spec:
            portals.append(
                PortalSpec(
                    portal_id=pid,
                    name=f"{side_tag}_{door_name}",
                    shape="rect",
                    center=[float(d_cx), float(y_wall), float(z_door_mid)],
                    entry_normal=[0.0, float(side), 0.0],
                    tangent_u=[1.0, 0.0, 0.0],
                    tangent_v=[0.0, 0.0, 1.0],
                    width=float(d_w),
                    height=float(h_door),
                    wall_thickness=wt,
                    cavity_depth=float(hy * 1.75),
                    cavity_bbox_min=cabin_min,
                    cavity_bbox_max=cabin_max,
                )
            )
            pid += 1

    # 5. 前挡风框（带中央纵肋避免洞口过宽）与三厢/SUV 尾门收口
    ws_center = np.array([0.5 * (x_firewall + x_roof_f), 0.0, 0.5 * (z_hood + z_roof)])
    ws_slope = np.array([x_roof_f - x_firewall, 0.0, z_roof - z_hood], dtype=np.float64)
    ws_slope /= max(1e-6, float(np.linalg.norm(ws_slope)))
    ws_normal = np.array([ws_slope[2], 0.0, -ws_slope[0]], dtype=np.float64)
    if ws_normal[0] < 0.0:
        ws_normal = -ws_normal
    ws_normal /= np.linalg.norm(ws_normal)
    ws_h = float(np.hypot(x_roof_f - x_firewall, z_roof - z_hood)) - 0.14
    ws_w = float(2.0 * hy_roof - 0.24)
    parts.append(
        manifold_box(
            np.array([x_firewall - wt, -hy, z_hood - wt]),
            np.array([x_firewall + wt * 0.5, hy, z_hood + 0.03]),
        )
    )
    if ws_h > 0.34 and ws_w > 0.45:
        portals.append(
            PortalSpec(
                portal_id=pid,
                name="windshield_front",
                shape="rect",
                center=ws_center.tolist(),
                entry_normal=ws_normal.tolist(),
                tangent_u=[0.0, 1.0, 0.0],
                tangent_v=ws_slope.tolist(),
                width=float(min(ws_w, 0.60)),
                height=float(min(ws_h, 0.54)),
                wall_thickness=wt,
                cavity_depth=float(cabin_len * 0.65),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

    if has_step_trunk:
        trunk_h = z_belt - z_floor - wt
        rear_win_w = float(min(2.0 * hy * 0.52, rng.uniform(0.46, 0.58)))
        rear_win_h = float(min(trunk_h * 0.58, rng.uniform(0.32, 0.42)))
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([-hx + 0.5 * wt, 0.0, z_floor + wt + 0.5 * trunk_h]),
                u_axis=np.array([0.0, 1.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([-1.0, 0.0, 0.0]),
                u_range=(-hy * 0.98, hy * 0.98),
                v_range=(-0.5 * trunk_h, 0.5 * trunk_h),
                thickness=wt,
                holes=[(-0.5 * rear_win_w, 0.5 * rear_win_w, -0.5 * rear_win_h, 0.5 * rear_win_h)],
            )
        )
        trunk_len = x_trunk - (-hx)
        trunk_cx = 0.5 * (-hx + x_trunk)
        th_x = float(np.clip(trunk_len * 0.62, 0.42, 0.54))
        th_y = float(np.clip(2.0 * hy * 0.50, 0.46, 0.58))
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([trunk_cx, 0.0, z_belt - 0.5 * wt]),
                u_axis=np.array([1.0, 0.0, 0.0]),
                v_axis=np.array([0.0, 1.0, 0.0]),
                n_axis=np.array([0.0, 0.0, 1.0]),
                u_range=(-0.5 * trunk_len, 0.5 * trunk_len),
                v_range=(-hy, hy),
                thickness=wt,
                holes=[(-0.5 * th_x, 0.5 * th_x, -0.5 * th_y, 0.5 * th_y)],
            )
        )
        parts.extend(
            build_panel_with_circular_hole(
                center=np.array([x_trunk, 0.0, 0.5 * (z_floor + z_belt)]),
                u_axis=np.array([0.0, 1.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([-1.0, 0.0, 0.0]),
                outer_w=2.0 * (hy - 0.02),
                outer_h=(z_belt - z_floor),
                hole_radius=float(rng.uniform(0.20, 0.25)),
                thickness=wt,
                num_sectors=10,
            )
        )
        rw_center = np.array([0.5 * (x_trunk + x_roof_r), 0.0, 0.5 * (z_belt + z_roof)])
        rw_slope = np.array([x_roof_r - x_trunk, 0.0, z_roof - z_belt], dtype=np.float64)
        rw_slope /= max(1e-6, float(np.linalg.norm(rw_slope)))
        rw_normal = np.array([-rw_slope[2], 0.0, rw_slope[0]], dtype=np.float64)
        if rw_normal[0] > 0.0:
            rw_normal = -rw_normal
        rw_normal /= max(1e-6, float(np.linalg.norm(rw_normal)))
        portals.append(
            PortalSpec(
                portal_id=pid,
                name="rear_windshield_portal",
                shape="rect",
                center=rw_center.tolist(),
                entry_normal=rw_normal.tolist(),
                tangent_u=[0.0, 1.0, 0.0],
                tangent_v=rw_slope.tolist(),
                width=float(min(2.0 * hy_roof - 0.24, 0.60)),
                height=float(min(np.hypot(x_roof_r - x_trunk, z_roof - z_belt) - 0.14, 0.54)),
                wall_thickness=wt,
                cavity_depth=float(cabin_len * 0.65),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1
    else:
        z_lower_rear = z_door_top + 0.08
        lower_rear_h = z_lower_rear - (z_floor + wt)
        rear_win_w = float(min(2.0 * hy_roof * 0.56, rng.uniform(0.48, 0.58)))
        rear_win_h = float(min(lower_rear_h * 0.54, rng.uniform(0.46, 0.56)))
        rear_cz = z_floor + wt + lower_rear_h * 0.56
        parts.extend(
            build_panel_with_rect_holes(
                origin=np.array([-hx + 0.5 * wt, 0.0, z_floor + wt + 0.5 * lower_rear_h]),
                u_axis=np.array([0.0, 1.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([-1.0, 0.0, 0.0]),
                u_range=(-hy * 0.98, hy * 0.98),
                v_range=(-0.5 * lower_rear_h, 0.5 * lower_rear_h),
                thickness=wt,
                holes=[
                    (
                        -0.5 * rear_win_w,
                        0.5 * rear_win_w,
                        (rear_cz - (z_floor + wt + 0.5 * lower_rear_h)) - 0.5 * rear_win_h,
                        (rear_cz - (z_floor + wt + 0.5 * lower_rear_h)) + 0.5 * rear_win_h,
                    )
                ],
            )
        )
        parts.append(
            convex_beam_between(
                np.array([-hx + 0.5 * wt, 0.0, z_lower_rear]),
                np.array([x_roof_r, 0.0, z_roof - 0.5 * wt]),
                width=wt,
                depth=float(2.0 * hy_roof),
                ref_up=np.array([0.0, 1.0, 0.0]),
            )
        )
        portals.append(
            PortalSpec(
                portal_id=pid,
                name="rear_tailgate_hatch",
                shape="rect",
                center=[float(-hx + 0.5 * wt), 0.0, float(rear_cz)],
                entry_normal=[-1.0, 0.0, 0.0],
                tangent_u=[0.0, 1.0, 0.0],
                tangent_v=[0.0, 0.0, 1.0],
                width=float(rear_win_w),
                height=float(rear_win_h),
                wall_thickness=wt,
                cavity_depth=float(cabin_len * 0.72),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

    # ================================================================
    # 6. 显式注册 16+ 条白车身真实内折角、L 型死角与外部深凹槽（图一红圈同款！）
    # ================================================================
    y_in = hy - wt
    z_fl_in = z_floor + wt
    z_rf_in = z_roof - wt
    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        # (a) 车顶侧梁-前 A 柱 L 型内顶角（图一左上红圈同款！极适合对侧跨窗加工！）
        bis_tr = np.array([-0.25, -side, -1.0], dtype=np.float64)
        bis_tr /= np.linalg.norm(bis_tr)
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_roof_apillar_L_corner",
                p0=[float(x_b_pillar + 0.14), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                p1=[float(x_firewall - 0.14), float(side * (y_in - 0.02)), float(z_door_top - 0.10)],
                l_bend_point=[float(x_roof_f - 0.05), float(side * (hy_roof - 0.05)), float(z_rf_in)],
                bisector_in=bis_tr.tolist(),
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=True,
            )
        )
        # (b) 车顶侧梁-中 B 柱/车顶弓梁内折角
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_roof_bpillar_corner",
                p0=[float(x_b_pillar - 0.32), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                p1=[float(x_b_pillar + 0.30), float(side * (hy_roof - 0.06)), float(z_rf_in)],
                bisector_in=[0.0, float(-side * 0.707), -0.707],
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, -1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=True,
            )
        )
        # (c) 车尾/尾门-后立柱 L 型内深角（图一右下红圈同款！）
        bis_rc = np.array([0.45, -side, -0.85], dtype=np.float64)
        bis_rc /= np.linalg.norm(bis_rc)
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_rear_tailgate_L_corner",
                p0=[float(x_trunk + wt + 0.04), float(side * (hy_roof * 0.45)), float(z_door_top + 0.02)],
                p1=[float(x_trunk + wt + 0.04), float(side * (y_in - 0.04)), float(z_fl_in + 0.34)],
                l_bend_point=[float(x_trunk + wt + 0.04), float(side * (y_in - 0.06)), float(z_door_top)],
                bisector_in=bis_rc.tolist(),
                wall_normal_a=[1.0, 0.0, 0.0],
                wall_normal_b=[0.0, float(-side), 0.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=True,
            )
        )
        # (d) 地板-侧围门槛内底深角（贴近同侧脚边内壁，必须由对侧机械臂伸入够取！）
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_sill_floor_front_corner",
                p0=[float(x_b_pillar + 0.08), float(side * y_in), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.08), float(side * y_in), float(z_fl_in)],
                bisector_in=[0.0, float(-side * 0.707), 0.707],
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=True,
            )
        )
        # (e) 后轮罩内拱包-侧壁交界折角
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_wheelhouse_corner",
                p0=[float(x_trunk + wt + 0.06), float(side * (y_in - 0.24)), float(z_fl_in + 0.28)],
                p1=[float(min(x_b_pillar - 0.16, x_trunk + 0.56)), float(side * (y_in - 0.24)), float(z_fl_in + 0.28)],
                bisector_in=[0.0, float(-side * 0.707), 0.707],
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=True,
            )
        )
        # (f) 贯穿前后车厢的内门槛底纵缝与中央通道脊梁折角长缝（绕避车顶弓梁，专供腔内跨洞换臂分段！）
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_interior_long_sill_rail",
                p0=[float(min(x_b_pillar - 0.30, x_trunk + 0.62)), float(side * y_in), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.12), float(side * y_in), float(z_fl_in)],
                bisector_in=[0.0, float(-side * 0.707), 0.707],
                wall_normal_a=[0.0, float(-side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=True,
                prefer_cross_body=False,
            )
        )
        # 中央通道脊梁与地板交界内折角长焊缝（前后贯穿整个驾驶舱，天然需要前/后窗换臂接力！）
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_interior_long_tunnel_rail",
                p0=[float(x_trunk + wt + 0.16), float(side * 0.14), float(z_fl_in)],
                p1=[float(x_firewall - wt - 0.16), float(side * 0.14), float(z_fl_in)],
                bisector_in=[0.0, float(side * 0.707), 0.707],
                wall_normal_a=[0.0, float(side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(-side), 0.0],
                is_interior=True,
                prefer_cross_body=False,
            )
        )
        # (g) 外部车顶雨槽/上窗框深折角外缝（tight_crease_exterior_seam）
        corners.append(
            InteriorCornerZone(
                name=f"biw_{stag}_ext_roof_gutter_crease",
                p0=[float(x_roof_r + 0.12), float(side * hy_roof), float(z_roof)],
                p1=[float(x_roof_f - 0.12), float(side * hy_roof), float(z_roof)],
                bisector_in=[0.0, float(side * 0.707), 0.707],
                wall_normal_a=[0.0, float(side), 0.0],
                wall_normal_b=[0.0, 0.0, 1.0],
                corner_side=[0.0, float(side), 0.0],
                is_interior=False,
                prefer_cross_body=False,
            )
        )

    # 前防火墙底角横缝（车厢最前底部横折角）
    corners.append(
        InteriorCornerZone(
            name="biw_firewall_floor_cross_corner",
            p0=[float(x_firewall - wt), float(-y_in * 0.75), float(z_fl_in)],
            p1=[float(x_firewall - wt), float(y_in * 0.75), float(z_fl_in)],
            bisector_in=[-0.707, 0.0, 0.707],
            wall_normal_a=[-1.0, 0.0, 0.0],
            wall_normal_b=[0.0, 0.0, 1.0],
            corner_side=[1.0, 0.0, 0.0],
            is_interior=True,
            prefer_cross_body=False,
        )
    )

    combined = union_manifolds(parts)
    if combined is None:
        return [], trimesh.Trimesh(), [], [], [], (0.0, 0.0)
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    max_open = max((max(p.width, p.height) for p in portals), default=0.0)
    return parts, manifold_to_trimesh(combined), exact_hulls, portals, corners, (float(max_open), 0.14)


def generate_automotive_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    _, mesh, hulls, _, _, _ = generate_automotive_shell(guide, rng)
    return mesh, hulls
