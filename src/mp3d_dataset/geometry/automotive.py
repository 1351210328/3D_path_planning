"""
谱系 A（v2）：巨型封闭立体类汽车白车身生成器（Full-Scale Closed-Shell Automotive BIW Generator）。

彻底告别 v1 的“底板搭积木”：
先构造总长 3.0~3.8m、宽 1.5~1.85m、高 1.3~1.6m 的**完整厚壁封闭立体汽车白车身（Body-in-White）**：
- 完整地板与中央传动通道隆起 + 工装支撑脚架；
- 完整封闭厚壁车顶（带紧致天窗开口）与顶部纵横加强梁；
- 大倾角 A 柱（前风挡大洞）、倾斜 C/D 柱（后风挡/尾门开口）与厚实 B 柱；
- 左右完整厚壁侧围裙板与封闭门框，精准开设 4 个紧致圆角矩形车门/车窗贯通孔洞（宽度 0.52~0.68m）；
- 前机舱（带引擎盖开口与带圆孔的防火墙）与后备箱隔舱；
- 全部由严格凸多面体拼接，既导出浑然一体的流形视觉白车身，又 100% 保证所有门洞/窗洞/天窗/车厢大空腔在碰撞体上绝对精准通透！
"""

from __future__ import annotations

from typing import List, Tuple

import manifold3d as m3d
import numpy as np
import trimesh

from ..paths.guide_manifolds import GuideWorkspace
from ..schema import PortalSpec
from .anti_imprint import manifold_box, manifold_to_hull_pair, manifold_to_trimesh, union_manifolds
from .portal_shells import (
    build_panel_with_circular_hole,
    build_panel_with_rect_holes,
    convex_beam_between,
)


def generate_automotive_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec]]:
    """
    生成巨型封闭厚壁类汽车白车身主壳体、精确不封洞凸包群与全部显式孔洞定义。

    返回：(manifold_parts, visual_mesh, exact_hulls, portals)
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_floor = max(0.20, cz - hz)
    z_roof = cz + hz
    body_h = z_roof - z_floor
    z_belt = z_floor + body_h * float(rng.uniform(0.46, 0.54))  # 车门腰线高度
    z_hood = z_floor + body_h * float(rng.uniform(0.50, 0.58))  # 前引擎盖高度

    subtype = guide.topology_subtype
    if subtype == "sedan_biw":
        x_firewall = hx * 0.42  # 前防火墙位置（+X 为车头）
        x_roof_f = hx * 0.22
        x_roof_r = -hx * 0.42
        x_trunk = -hx * 0.62
        roof_y_ratio = 0.80
        has_step_trunk = True
    elif subtype == "suv_biw":
        x_firewall = hx * 0.46
        x_roof_f = hx * 0.28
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
        x_firewall = hx * 0.44
        x_roof_f = hx * 0.26
        x_roof_r = -hx * 0.78
        x_trunk = -hx * 0.94
        roof_y_ratio = 0.84
        has_step_trunk = False

    wt = float(rng.uniform(0.065, 0.085))  # 车身框架与壁板厚度
    hy_roof = hy * roof_y_ratio

    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    pid = 0

    cabin_min = [float(x_trunk + 0.08), float(-hy + wt + 0.05), float(z_floor + wt + 0.05)]
    cabin_max = [float(x_firewall - 0.08), float(hy - wt - 0.05), float(z_roof - wt - 0.05)]

    # ================================================================
    # 1. 完整厚壁地板 + 中央传动通道隆起 + 工装支撑墩（落地稳固）
    # ================================================================
    parts.append(manifold_box(np.array([-hx, -hy, z_floor]), np.array([hx, hy, z_floor + wt])))
    # 中央纵梁隆起（模拟白车身排气管/电池包中央脊梁）
    parts.append(
        manifold_box(
            np.array([x_trunk, -0.14, z_floor + wt]),
            np.array([x_firewall, 0.14, z_floor + wt + 0.14]),
        )
    )
    # 4 个重型工装支撑柱落到地面 Z=0
    for sx in (-hx * 0.68, hx * 0.68):
        for sy in (-hy * 0.78, hy * 0.78):
            parts.append(
                manifold_box(
                    np.array([sx - 0.09, sy - 0.09, 0.0]),
                    np.array([sx + 0.09, sy + 0.09, z_floor + 0.02]),
                )
            )

    # ================================================================
    # 2. 前防火墙与后备箱隔板（各自带真圆形紧致贯穿孔，连通前后舱与车厢！）
    # ================================================================
    parts.extend(
        build_panel_with_circular_hole(
            center=np.array([x_firewall, 0.0, 0.5 * (z_floor + z_hood)]),
            u_axis=np.array([0.0, 1.0, 0.0]),
            v_axis=np.array([0.0, 0.0, 1.0]),
            n_axis=np.array([1.0, 0.0, 0.0]),
            outer_w=2.0 * (hy - 0.02),
            outer_h=(z_hood - z_floor),
            hole_radius=float(rng.uniform(0.22, 0.28)),
            thickness=wt,
            num_sectors=10,
        )
    )
    # 前部水箱散热框架（+X 车头端面，中间开设紧致前检修窗）
    front_win_w = float(rng.uniform(0.56, 0.74))
    front_win_h = float(min((z_hood - z_floor) * 0.62, rng.uniform(0.36, 0.48)))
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
    # 前机舱左右侧翼子板（包裹前机舱形成立体前舱腔）
    for side in (-1.0, 1.0):
        y_w = side * (hy - 0.5 * wt)
        parts.append(
            manifold_box(
                np.array([x_firewall, y_w - 0.5 * wt, z_floor + wt]),
                np.array([hx, y_w + 0.5 * wt, z_hood]),
            )
        )
    # 前引擎盖框（顶部开紧致机舱检修洞，供顶部/前方臂钻入前机舱！）
    hood_len = hx - x_firewall
    hood_open_x = min(hood_len * 0.68, float(rng.uniform(0.52, 0.66)))
    hood_open_y = min(2.0 * hy * 0.62, float(rng.uniform(0.56, 0.72)))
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

    # ================================================================
    # 3. 完整厚壁封闭车顶（带紧致矩形天窗孔洞！）
    # ================================================================
    roof_len = x_roof_f - x_roof_r
    roof_cx = 0.5 * (x_roof_f + x_roof_r)
    sunroof_x = min(roof_len * 0.52, float(rng.uniform(0.48, 0.64)))
    sunroof_y = min(2.0 * hy_roof * 0.58, float(rng.uniform(0.48, 0.64)))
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
            cavity_depth=float(body_h * 0.72),
            cavity_bbox_min=cabin_min,
            cavity_bbox_max=cabin_max,
        )
    )
    pid += 1

    # ================================================================
    # 4. 左右厚壁侧围与 4 个完整闭合紧致车门/车窗洞（核心窄洞！）
    # ================================================================
    # 在 [x_trunk, x_firewall] 车厢长度上均分前后双门，中间用粗壮 B 柱隔开
    cabin_len = x_firewall - x_trunk
    x_b_pillar = 0.5 * (x_trunk + x_firewall) + float(rng.uniform(-0.08, 0.08))
    b_half = float(rng.uniform(0.085, 0.115))  # B 柱半宽

    # 前后门窗洞口径：精准控制在 0.54~0.70m 宽 × 0.52~0.66m 高（配合后续孔洞收口边框达到紧致穿洞！）
    front_door_span = (x_firewall - 0.10) - (x_b_pillar + b_half)
    rear_door_span = (x_b_pillar - b_half) - (x_trunk + 0.10)
    w_fd = float(np.clip(front_door_span * rng.uniform(0.76, 0.88), 0.54, 0.70))
    w_rd = float(np.clip(rear_door_span * rng.uniform(0.76, 0.88), 0.54, 0.70))
    cx_fd = 0.5 * ((x_b_pillar + b_half) + (x_firewall - 0.08))
    cx_rd = 0.5 * ((x_trunk + 0.08) + (x_b_pillar - b_half))

    # 门洞下缘高于门槛梁（保留厚实下门槛），上缘低于车顶边梁（形成 100% 闭合门窗框！）
    z_door_bot = z_floor + wt + float(rng.uniform(0.14, 0.22))
    z_door_top = z_roof - wt - float(rng.uniform(0.10, 0.15))
    h_door = float(np.clip(z_door_top - z_door_bot, 0.52, 0.68))
    z_door_mid = 0.5 * (z_door_bot + z_door_top)
    z_door_bot = z_door_mid - 0.5 * h_door
    z_door_top = z_door_mid + 0.5 * h_door

    # 两侧垂直/略内收侧围厚板（从底板到腰线全封闭 + 车门窗框全闭合）
    side_holes = [
        (cx_rd - 0.5 * w_rd, cx_rd + 0.5 * w_rd, z_door_bot, z_door_top),
        (cx_fd - 0.5 * w_fd, cx_fd + 0.5 * w_fd, z_door_bot, z_door_top),
    ]
    for side in (-1.0, 1.0):
        side_tag = "right" if side > 0 else "left"
        y_wall = side * (hy - 0.5 * wt)
        # 下半侧围 + 闭合门框墙体（直到腰线之上，再由倾斜 A/B/C 柱无缝衔接至车顶边梁）
        z_wall_top = min(z_roof - 0.02, z_door_top + 0.09)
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

        # 上部内收窗框斜柱（A 柱、B 柱、C 柱）与倾斜车顶侧边梁，把侧围与窄顶篷无缝闭合连接
        for xb, xt in [(x_firewall - 0.06, x_roof_f), (x_b_pillar, 0.5 * (x_roof_f + x_roof_r)), (x_trunk + 0.06, x_roof_r)]:
            parts.append(
                convex_beam_between(
                    np.array([xb, y_wall, z_door_top]),
                    np.array([xt, side * (hy_roof - 0.03), z_roof - 0.5 * wt]),
                    width=wt * 1.35,
                    depth=wt * 1.15,
                )
            )

        # 后备箱两侧尾翼壁板
        if x_trunk > -hx + 0.05:
            parts.append(
                manifold_box(
                    np.array([-hx, y_wall - 0.5 * wt, z_floor + wt]),
                    np.array([x_trunk + 0.02, y_wall + 0.5 * wt, z_belt]),
                )
            )

        # 注册该侧前后两个车门/车窗紧致孔洞
        for door_name, d_cx, d_w in [("rear_door", cx_rd, w_rd), ("front_door", cx_fd, w_fd)]:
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
                    cavity_depth=float(hy * 1.35),
                    cavity_bbox_min=cabin_min,
                    cavity_bbox_max=cabin_max,
                )
            )
            pid += 1

    # ================================================================
    # 5. 前挡风玻璃倾斜框与后背门/后尾箱框（构成前/后斜向大孔洞）
    # ================================================================
    # 前挡风上/下横梁与左右 A 柱已形成大斜窗，注册前风挡孔洞（沿斜法向进入车厢！）
    ws_center = np.array([0.5 * (x_firewall + x_roof_f), 0.0, 0.5 * (z_hood + z_roof)])
    ws_slope = np.array([x_roof_f - x_firewall, 0.0, z_roof - z_hood], dtype=np.float64)
    ws_slope /= max(1e-6, float(np.linalg.norm(ws_slope)))
    ws_normal = np.array([ws_slope[2], 0.0, -ws_slope[0]], dtype=np.float64)
    if ws_normal[0] < 0.0:
        ws_normal = -ws_normal
    ws_normal /= np.linalg.norm(ws_normal)
    ws_h = float(np.hypot(x_roof_f - x_firewall, z_roof - z_hood)) - 0.14
    ws_w = float(2.0 * hy_roof - 0.20)
    # 加厚前挡风上下横梁增强真实工业车身质感
    parts.append(
        manifold_box(
            np.array([x_firewall - wt, -hy, z_hood - wt]),
            np.array([x_firewall + wt * 0.5, hy, z_hood + 0.03]),
        )
    )
    if ws_h > 0.36 and ws_w > 0.45:
        portals.append(
            PortalSpec(
                portal_id=pid,
                name="windshield_front",
                shape="rect",
                center=ws_center.tolist(),
                entry_normal=ws_normal.tolist(),
                tangent_u=[0.0, 1.0, 0.0],
                tangent_v=ws_slope.tolist(),
                width=float(min(ws_w, 1.05)),
                height=float(min(ws_h, 0.65)),
                wall_thickness=wt,
                cavity_depth=float(cabin_len * 0.55),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

    # 车尾尾门/三厢后备箱真实收口闭合（彻底消除孤立高后板！）
    if has_step_trunk:
        # 三厢轿车（sedan_biw）：车尾后保险杠围板高度严格齐平后备箱腰线 z_belt，
        # 顶面后备箱盖开设紧致后舱门洞，乘员舱后窗通过倾斜 C 柱与后窗下横梁自然衔接！
        trunk_h = z_belt - z_floor - wt
        rear_win_w = float(min(2.0 * hy * 0.56, rng.uniform(0.52, 0.68)))
        rear_win_h = float(min(trunk_h * 0.60, rng.uniform(0.32, 0.44)))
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
        # 后备箱顶盖板（带紧致后备箱开口）
        trunk_len = x_trunk - (-hx)
        trunk_cx = 0.5 * (-hx + x_trunk)
        th_x = float(np.clip(trunk_len * 0.65, 0.42, 0.58))
        th_y = float(np.clip(2.0 * hy * 0.56, 0.54, 0.72))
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
        # 乘员舱后窗下横梁 + 后隔板（带圆形贯通孔连通后备箱与座舱）
        parts.extend(
            build_panel_with_circular_hole(
                center=np.array([x_trunk, 0.0, 0.5 * (z_floor + z_belt)]),
                u_axis=np.array([0.0, 1.0, 0.0]),
                v_axis=np.array([0.0, 0.0, 1.0]),
                n_axis=np.array([-1.0, 0.0, 0.0]),
                outer_w=2.0 * (hy - 0.02),
                outer_h=(z_belt - z_floor),
                hole_radius=float(rng.uniform(0.20, 0.26)),
                thickness=wt,
                num_sectors=10,
            )
        )
        # 注册倾斜后风挡大洞（位于 C 柱之间）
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
                width=float(min(2.0 * hy_roof - 0.22, 0.92)),
                height=float(min(np.hypot(x_roof_r - x_trunk, z_roof - z_belt) - 0.14, 0.62)),
                wall_thickness=wt,
                cavity_depth=float(cabin_len * 0.55),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1
    else:
        # SUV / 掀背 / 厢式白车身：尾门与车顶后缘紧密衔接，上部内收斜梁贴合车顶宽度！
        z_lower_rear = z_door_top + 0.08
        lower_rear_h = z_lower_rear - (z_floor + wt)
        rear_win_w = float(min(2.0 * hy_roof * 0.66, rng.uniform(0.56, 0.76)))
        rear_win_h = float(min(lower_rear_h * 0.58, rng.uniform(0.48, 0.62)))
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
        # 倾斜后门上框连接尾门上缘到车顶后横梁，无缝收口！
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
                cavity_depth=float(cabin_len * 0.65),
                cavity_bbox_min=cabin_min,
                cavity_bbox_max=cabin_max,
            )
        )
        pid += 1

    combined = union_manifolds(parts)
    if combined is None:
        return [], trimesh.Trimesh(), [], []
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    return parts, manifold_to_trimesh(combined), exact_hulls, portals


# 兼容旧测试导入接口
def generate_automotive_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    parts, mesh, hulls, _ = generate_automotive_shell(guide, rng)
    return mesh, hulls
