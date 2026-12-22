"""
谱系 B（v2）：巨型封闭多腔多孔通用工业大件生成器（Closed Multi-Cavity Industrial Structures）。

彻底告别“底板搭积木”！4 种具备完整封闭厚壁外壳、内部多层隔舱与紧致圆形/方形贯通孔洞的工业巨物
（尺寸 2.7~3.5m × 1.5~1.9m × 1.3~1.75m）：
1. fuselage_bulkhead: 航空机身/大型舱段多框壳体（带真圆形减重过孔的内部承力隔框 + 两侧圆角检修窗）；
2. multi_chamber_vault: 大型厚壁 2×2/3×2 多舱室隧道钢箱（外墙与内隔墙均带紧致穿孔窗口，形成深腔迷宫）；
3. flanged_pressure_hull: 重型多孔法兰压力舱/管箱（厚壁中空主筒体 + 四周凸缘短管人孔入口 + 内环挡板）；
4. cellular_box_girder: 大型桥梁/船舶多孔钢构箱梁分段（上下封闭厚翼板 + 腹板多排真圆孔穿洞 + 内部斜肋舱）。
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


def generate_industrial_shell(
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> Tuple[List[m3d.Manifold], trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]], List[PortalSpec]]:
    """生成封闭多腔带紧致孔洞的通用工业大件主壳体、精确不封洞凸包群与孔洞定义列表。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot = max(0.18, cz - hz)
    z_top = cz + hz
    h_total = z_top - z_bot
    wt = float(rng.uniform(0.065, 0.088))
    subtype = guide.topology_subtype

    parts: List[m3d.Manifold] = []
    portals: List[PortalSpec] = []
    pid = 0

    inner_min = [float(-hx + wt + 0.06), float(-hy + wt + 0.06), float(z_bot + wt + 0.06)]
    inner_max = [float(hx - wt - 0.06), float(hy - wt - 0.06), float(z_top - wt - 0.06)]

    # 落地支撑墩（把巨型工业件稳稳支在地面 Z=0 上）
    for sx in (-hx * 0.72, hx * 0.72):
        for sy in (-hy * 0.75, hy * 0.75):
            parts.append(
                manifold_box(
                    np.array([sx - 0.10, sy - 0.10, 0.0]),
                    np.array([sx + 0.10, sy + 0.10, z_bot + 0.02]),
                )
            )

    if subtype == "fuselage_bulkhead":
        # 1. 航空机身/拱顶多隔框舱段：底板、斜肩顶壳、两侧多圆孔/方窗蒙皮、内部带真圆孔承力隔框
        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))
        # 顶盖开设 1~2 个紧致顶部检修天窗
        top_w = float(rng.uniform(0.50, 0.64))
        top_h = float(rng.uniform(0.50, 0.64))
        hy_top = hy * 0.74
        z_sh = z_bot + h_total * 0.66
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
                cavity_depth=float(h_total * 0.75),
                cavity_bbox_min=inner_min,
                cavity_bbox_max=inner_max,
            )
        )
        pid += 1

        # 两侧倾斜肩板（闭合连接侧壁与窄顶盖，呈现流畅锐利的航空机身八边形截面！）
        for side in (-1.0, 1.0):
            # 沿 X 分 3 段斜肩蒙皮，注意 depth 对应沿 X 的长度、width 对应垂直于斜面的板厚 wt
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

        # 两侧直壁（每侧沿 X 分 3 舱，每舱开一个紧致真圆孔或圆角矩形检修孔！）
        bay_xs = np.linspace(-hx, hx, 4)
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi in range(3):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                bcz = 0.5 * (z_bot + wt + z_sh)
                r_hole = float(np.clip(min(bx1 - bx0, z_sh - z_bot - wt) * 0.31, 0.24, 0.31))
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
                        cavity_depth=float(hy * 1.4),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1

        # 内部 2 道承力隔框 + 前后端面框（全部带真圆形贯通孔！）
        for idx_f, xf in enumerate([-hx + 0.5 * wt, bay_xs[1], bay_xs[2], hx - 0.5 * wt]):
            r_bulk = float(np.clip(min(hy * 0.55, h_total * 0.32), 0.27, 0.36))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([float(xf), 0.0, 0.5 * (z_bot + z_top)]),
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
            if idx_f in (0, 3):
                n_sign = -1.0 if idx_f == 0 else 1.0
                portals.append(
                    PortalSpec(
                        portal_id=pid,
                        name=f"fuselage_end_portal_{idx_f}",
                        shape="circle",
                        center=[float(xf), 0.0, float(0.5 * (z_bot + z_top))],
                        entry_normal=[n_sign, 0.0, 0.0],
                        tangent_u=[0.0, 1.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=float(2.0 * r_bulk),
                        height=float(2.0 * r_bulk),
                        wall_thickness=wt,
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 0.9),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

    elif subtype == "multi_chamber_vault":
        # 2. 大型厚壁多舱室隧道钢箱（底板、顶板、前后左右四壁全封闭开紧致窗洞 + 内部带孔隔舱墙）
        n_bays = int(rng.choice([2, 3]))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)

        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))

        # 顶板每舱开 1 个紧致天窗
        top_holes = []
        for bi in range(n_bays):
            bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
            bcx = 0.5 * (bx0 + bx1)
            tw = float(np.clip((bx1 - bx0) * 0.55, 0.46, 0.62))
            th = float(np.clip(2.0 * hy * 0.42, 0.48, 0.62))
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
                    cavity_depth=float(h_total * 0.78),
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

        # 左右两侧外墙：每舱错落高度开设紧致矩形工艺窗洞
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            s_holes = []
            for bi in range(n_bays):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                ww = float(np.clip((bx1 - bx0) * 0.58, 0.48, 0.66))
                wh = float(np.clip(h_total * 0.48, 0.48, 0.64))
                vz = cz + float(rng.uniform(-0.10, 0.10))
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
                        cavity_depth=float(hy * 1.45),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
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

        # 前后端壁 + 内部隔舱墙（全部带真圆孔贯通！）
        for idx_w, xw in enumerate(bay_xs):
            r_h = float(np.clip(min(hy * 0.52, h_total * 0.30), 0.25, 0.34))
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
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 0.9),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

    elif subtype == "flanged_pressure_hull":
        # 3. 重型多孔法兰压力舱/工艺容器（封闭厚壁箱筒 + 4~6 根凸出外部的法兰人孔短管通道！）
        parts.append(manifold_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt])))
        parts.append(manifold_box(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top])))

        # 两侧开设 2 个带突出外法兰短管（Nozzle Collar）的紧致方/圆孔，形成深套筒穿洞挑战！
        collar_len = float(rng.uniform(0.16, 0.26))
        xs_nozzle = [-hx * 0.44, hx * 0.44]
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            s_holes = []
            for ni, xn in enumerate(xs_nozzle):
                nw = float(rng.uniform(0.50, 0.62))
                nh = float(rng.uniform(0.50, 0.62))
                zc = cz + float(rng.uniform(-0.08, 0.08))
                s_holes.append((xn - 0.5 * nw, xn + 0.5 * nw, zc - 0.5 * nh, zc + 0.5 * nh))

                # 在孔洞外侧加装 4 块围成凸出方管法兰短套筒（让穿洞隧道深度达到 25~34cm！）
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
                        center=[float(xn), float(y_out), float(zc)],
                        entry_normal=[0.0, float(side), 0.0],
                        tangent_u=[1.0, 0.0, 0.0],
                        tangent_v=[0.0, 0.0, 1.0],
                        width=nw,
                        height=nh,
                        wall_thickness=float(wt + collar_len),
                        cavity_depth=float(hy * 1.4 + collar_len),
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

        # 前后封头端面 + 中央内部环形带圆孔挡板
        for idx_e, xe in enumerate([-hx + 0.5 * wt, 0.0, hx - 0.5 * wt]):
            r_h = float(np.clip(min(hy * 0.50, h_total * 0.30), 0.26, 0.34))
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
                        cavity_depth=float(hx * 0.85),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

    else:
        # 4. cellular_box_girder: 大型桥梁/船体多孔钢构箱梁（上下封闭厚翼板带孔 + 两侧多排大圆孔腹板 + 内斜肋）
        parts.append(manifold_box(np.array([-hx, -hy * 1.08, z_bot]), np.array([hx, hy * 1.08, z_bot + wt])))
        # 顶部翼板开设 2 个紧致圆孔检查口
        for xi_i, xc in enumerate([-hx * 0.45, hx * 0.45]):
            r_top = float(np.clip(hy * 0.38, 0.25, 0.32))
            parts.extend(
                build_panel_with_circular_hole(
                    center=np.array([xc, 0.0, z_top - 0.5 * wt]),
                    u_axis=np.array([1.0, 0.0, 0.0]),
                    v_axis=np.array([0.0, 1.0, 0.0]),
                    n_axis=np.array([0.0, 0.0, 1.0]),
                    outer_w=hx,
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
                    cavity_depth=float(h_total * 0.78),
                    cavity_bbox_min=inner_min,
                    cavity_bbox_max=inner_max,
                )
            )
            pid += 1

        # 两侧厚腹板：沿长度方向开 3 个规整真圆穿孔（典型大型钢构箱梁/船体减重孔形态！）
        bay_xs = np.linspace(-hx, hx, 4)
        for side in (-1.0, 1.0):
            y_web = side * (hy - 0.5 * wt)
            for bi in range(3):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx = 0.5 * (bx0 + bx1)
                r_web = float(np.clip(min(bx1 - bx0, h_total - 2.0 * wt) * 0.30, 0.25, 0.32))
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
                        cavity_depth=float(hy * 1.45),
                        cavity_bbox_min=[bx0 + wt, inner_min[1], inner_min[2]],
                        cavity_bbox_max=[bx1 - wt, inner_max[1], inner_max[2]],
                    )
                )
                pid += 1

        # 内部 2 道带大圆孔的横向隔肋 + 端面封板（同样带圆孔）
        for idx_r, xr in enumerate([-hx + 0.5 * wt, bay_xs[1], bay_xs[2], hx - 0.5 * wt]):
            r_rib = float(np.clip(min(hy * 0.50, h_total * 0.30), 0.26, 0.34))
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
                        cavity_depth=float((bay_xs[1] - bay_xs[0]) * 0.9),
                        cavity_bbox_min=inner_min,
                        cavity_bbox_max=inner_max,
                    )
                )
                pid += 1

    combined = union_manifolds(parts)
    if combined is None:
        return [], trimesh.Trimesh(), [], []
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    return parts, manifold_to_trimesh(combined), exact_hulls, portals


# 兼容旧测试导入接口
def generate_industrial_csg_workpiece(
    guide: GuideWorkspace,
    swept,
    clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    _, mesh, hulls, _ = generate_industrial_shell(guide, rng)
    return mesh, hulls
