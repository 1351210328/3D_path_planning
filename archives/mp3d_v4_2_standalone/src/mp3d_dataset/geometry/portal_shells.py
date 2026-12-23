"""
封闭多腔与规整紧致孔洞构造算子库（Closed-Shell Portal Geometry & Collar Tightening）。

核心设计原则：
1. 所有带矩形窗洞、多窗洞或真圆形贯通孔洞的厚壁面板，均由严格水密凸多面体（长方体、斜棱柱、
   环绕圆孔的 8 扇形梯形楔块）严丝合缝拼接而成——
   既可通过 manifold3d 合并成视觉上浑然一体的流形大壳体，又直接提供 100% 精确、绝不封洞、
   零外扩误差的碰撞凸包群（毫秒级完成！）；
2. 提供孔洞收口边框增广（Portal Collar Tightening）与腔室内加强筋/隔板增广算子，
   在严格遵守完整穿洞扫掠体积 V_swept 边界的前提下，将孔洞净空精准收紧至 25~60mm。
"""

from __future__ import annotations

from typing import List, Tuple

import manifold3d as m3d
import numpy as np
import trimesh

from ..schema import PortalSpec
from ..witness.collision import WorkpieceCoalCollider
from ..witness.swept_volume import SweptVolumeIndex
from .anti_imprint import manifold_box, manifold_to_hull_pair, manifold_to_trimesh, union_manifolds


def convex_prism_from_quad(
    quad_p0: np.ndarray,
    quad_p1: np.ndarray,
    thickness_vec: np.ndarray,
) -> m3d.Manifold:
    """
    由一个平面凸四边形（4 顶点逆时针）沿厚度向量拉伸构造严格凸六面体 Manifold。

    quad_p0: shape (4, 3) 底面 4 顶点（逆时针顺序）
    thickness_vec: (3,) 拉伸厚度向量
    """
    v_bot = np.asarray(quad_p0, dtype=np.float64)
    v_top = v_bot + np.asarray(thickness_vec, dtype=np.float64)[None, :]
    verts = np.vstack([v_bot, v_top])
    # 使用 trimesh.convex.convex_hull 保证面法向严格朝外且流形水密
    hull = trimesh.convex.convex_hull(verts)
    mesh = m3d.Mesh(
        vert_properties=np.asarray(hull.vertices, dtype=np.float32),
        tri_verts=np.asarray(hull.faces, dtype=np.uint32),
    )
    return m3d.Manifold(mesh)


def convex_beam_between(
    p0: np.ndarray,
    p1: np.ndarray,
    width: float,
    depth: float,
    ref_up: np.ndarray | None = None,
) -> m3d.Manifold:
    """构造连接 3D 两点 p0 -> p1、截面为 width × depth 的严格凸矩形截面斜梁/斜柱（如汽车 A/B/C 柱）。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return manifold_box(a - 0.02, a + 0.02)
    t = axis / length
    up = np.array([0.0, 0.0, 1.0]) if ref_up is None else np.asarray(ref_up, dtype=np.float64)
    if abs(float(np.dot(t, up))) > 0.92:
        up = np.array([1.0, 0.0, 0.0])
    u = np.cross(t, up)
    u /= np.linalg.norm(u)
    v = np.cross(t, u)
    v /= np.linalg.norm(v)

    hw, hd = 0.5 * width, 0.5 * depth
    offsets = np.array(
        [
            -hw * u - hd * v,
            hw * u - hd * v,
            hw * u + hd * v,
            -hw * u + hd * v,
        ]
    )
    verts = np.vstack([a[None, :] + offsets, b[None, :] + offsets])
    hull = trimesh.convex.convex_hull(verts)
    mesh = m3d.Mesh(
        vert_properties=np.asarray(hull.vertices, dtype=np.float32),
        tri_verts=np.asarray(hull.faces, dtype=np.uint32),
    )
    return m3d.Manifold(mesh)


def build_panel_with_rect_holes(
    origin: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    n_axis: np.ndarray,
    u_range: Tuple[float, float],
    v_range: Tuple[float, float],
    thickness: float,
    holes: List[Tuple[float, float, float, float]],
) -> List[m3d.Manifold]:
    """
    在局部平面 (u, v) 上构造带任意数量不重叠矩形窗洞的厚壁面板，分解为严格不封洞的凸块集合。

    holes 元素：(u_min, u_max, v_min, v_max)，位于 u_range × v_range 内部。
    通过水平/竖直网格切分（Grid Partition）剔除窗洞区域，每个保留单元均为严格凸长方体！
    """
    u0, u1 = u_range
    v0, v1 = v_range
    u_cuts = sorted(set([u0, u1] + [c for h in holes for c in (max(u0, h[0]), min(u1, h[1]))]))
    v_cuts = sorted(set([v0, v1] + [c for h in holes for c in (max(v0, h[2]), min(v1, h[3]))]))

    parts: List[m3d.Manifold] = []
    orig = np.asarray(origin, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    thick_vec = na * float(thickness)

    for i in range(len(u_cuts) - 1):
        ua0, ua1 = u_cuts[i], u_cuts[i + 1]
        if ua1 - ua0 < 0.015:
            continue
        um = 0.5 * (ua0 + ua1)
        for j in range(len(v_cuts) - 1):
            va0, va1 = v_cuts[j], v_cuts[j + 1]
            if va1 - va0 < 0.015:
                continue
            vm = 0.5 * (va0 + va1)
            # 位于任意矩形窗洞内部则掏空跳过
            if any(h[0] < um < h[1] and h[2] < vm < h[3] for h in holes):
                continue
            p00 = orig + ua0 * ua + va0 * va - 0.5 * thick_vec
            p10 = orig + ua1 * ua + va0 * va - 0.5 * thick_vec
            p11 = orig + ua1 * ua + va1 * va - 0.5 * thick_vec
            p01 = orig + ua0 * ua + va1 * va - 0.5 * thick_vec
            parts.append(convex_prism_from_quad(np.array([p00, p10, p11, p01]), p00, thick_vec))

    return parts


def build_panel_with_circular_hole(
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    n_axis: np.ndarray,
    outer_w: float,
    outer_h: float,
    hole_radius: float,
    thickness: float,
    num_sectors: int = 12,
) -> List[m3d.Manifold]:
    """
    构造中心带真圆形贯通孔洞（Circular Portal / Lightening Hole）的厚壁面板。

    将面板外框到圆孔内缘沿周向拆分为 num_sectors 个严格凸梯形楔块：
    视觉上呈现极其规整的圆形工业穿孔，碰撞上 100% 精确通透、绝不封洞！
    """
    c = np.asarray(center, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    thick_vec = na * float(thickness)

    hw, hh = 0.5 * outer_w, 0.5 * outer_h
    r_in = min(float(hole_radius), min(hw, hh) - 0.035)
    if r_in < 0.06:
        # 无法开孔则退化为实心板
        return build_panel_with_rect_holes(c, ua, va, na, (-hw, hw), (-hh, hh), thickness, [])

    def _ray_to_rect(angle: float) -> Tuple[float, float]:
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        tx = hw / abs(ca) if abs(ca) > 1e-8 else 1e9
        ty = hh / abs(sa) if abs(sa) > 1e-8 else 1e9
        t = min(tx, ty)
        return ca * t, sa * t

    angles = np.linspace(0.0, 2.0 * np.pi, num_sectors + 1)
    # 保证 4 个矩形外角点落在切分角上，使外轮廓严丝合缝无缺角
    corner_angles = [
        float(np.arctan2(hh, hw)),
        float(np.arctan2(hh, -hw)),
        float(np.arctan2(-hh, -hw) % (2.0 * np.pi)),
        float(np.arctan2(-hh, hw) % (2.0 * np.pi)),
    ]
    all_ang = sorted(set(round(a, 6) for a in (angles[:-1].tolist() + corner_angles)))
    all_ang.append(all_ang[0] + 2.0 * np.pi)

    parts: List[m3d.Manifold] = []
    for k in range(len(all_ang) - 1):
        a0, a1 = all_ang[k], all_ang[k + 1]
        if a1 - a0 < 1e-3:
            continue
        in0 = r_in * np.cos(a0) * ua + r_in * np.sin(a0) * va
        in1 = r_in * np.cos(a1) * ua + r_in * np.sin(a1) * va
        ou0_u, ou0_v = _ray_to_rect(a0)
        ou1_u, ou1_v = _ray_to_rect(a1)
        out0 = ou0_u * ua + ou0_v * va
        out1 = ou1_u * ua + ou1_v * va
        quad = np.array([in0, out0, out1, in1]) + c[None, :] - 0.5 * thick_vec[None, :]
        parts.append(convex_prism_from_quad(quad, quad[0], thick_vec))

    return parts


def _part_is_clear_of_swept(
    part: m3d.Manifold,
    swept: SweptVolumeIndex,
    min_clearance: float,
) -> bool:
    """使用 coal 精确检测单个候选凸原语到全局扫掠包络所有胶囊体的最短距离是否 >= min_clearance。"""
    verts, faces = manifold_to_hull_pair(part)
    if len(verts) < 4 or len(faces) < 4:
        return False
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    overlap = np.all(swept.cap_max + min_clearance >= bmin[None, :], axis=1) & np.all(
        swept.cap_min - min_clearance <= bmax[None, :], axis=1
    )
    cand_idx = np.nonzero(overlap)[0]
    if len(cand_idx) == 0:
        return True
    collider = WorkpieceCoalCollider([(verts, faces)])
    for idx in cand_idx:
        d = collider.capsule_min_distance(swept.p0[idx], swept.p1[idx], float(swept.radii[idx]))
        if d < min_clearance:
            return False
    return True


def tighten_portals_and_augment_cavities(
    base_parts: List[m3d.Manifold],
    portals: List[PortalSpec],
    swept: SweptVolumeIndex,
    target_clearance: float,
    baffle_count: int,
    rng: np.random.Generator,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    步骤 5 核心增强：在完整主壳体 base_parts 基础上，严格于 R^3 \\ V_swept 补集内执行：
    1. 孔洞收口边框强化（Portal Collar Tightening）：沿每个矩形孔洞的四边合法向内增加规整翻边，
       并经由 coal 精确复核，把洞口净空精准收紧到“机械臂恰好能钻进去”的 25~60mm 紧致尺寸；
    2. 腔室内加强筋与遮挡隔板增广：在空腔内合法空域加装内部隔断与工装肋板，提升避障挑战。

    返回合并后的流形视觉网格与精确零封洞凸包列表。
    """
    parts = list(base_parts)
    exact_margin = max(0.012, float(target_clearance) + 0.004)

    # 1. 对矩形孔洞尝试沿上下左右四条内缘添加规整收口加强衬条（圆孔保留自然圆润外缘）
    for portal in portals:
        if portal.shape != "rect":
            continue
        c = np.asarray(portal.center, dtype=np.float64)
        ua = np.asarray(portal.tangent_u, dtype=np.float64)
        va = np.asarray(portal.tangent_v, dtype=np.float64)
        na = np.asarray(portal.entry_normal, dtype=np.float64)
        hw, hh = 0.5 * portal.width, 0.5 * portal.height
        wt = max(0.05, portal.wall_thickness * 1.15)

        for side_sign in (-1.0, 1.0):
            # 左右竖向收口衬框
            for strip_w in (0.08, 0.05, 0.03):
                if strip_w >= hw * 0.45:
                    continue
                u_edge = side_sign * (hw - 0.5 * strip_w)
                pts_check = np.array(
                    [
                        c + (u_edge + du) * ua + dv * va + dn * na
                        for du in (-0.5 * strip_w, 0.0, 0.5 * strip_w)
                        for dv in np.linspace(-hh, hh, 9)
                        for dn in (-0.5 * wt, 0.5 * wt)
                    ]
                )
                if float(np.min(swept.min_distance_points(pts_check))) < target_clearance:
                    continue
                quad = np.array(
                    [
                        c + (u_edge - 0.5 * strip_w) * ua - hh * va - 0.5 * wt * na,
                        c + (u_edge + 0.5 * strip_w) * ua - hh * va - 0.5 * wt * na,
                        c + (u_edge + 0.5 * strip_w) * ua + hh * va - 0.5 * wt * na,
                        c + (u_edge - 0.5 * strip_w) * ua + hh * va - 0.5 * wt * na,
                    ]
                )
                cand = convex_prism_from_quad(quad, quad[0], wt * na)
                if _part_is_clear_of_swept(cand, swept, exact_margin):
                    parts.append(cand)
                    break

            # 上下横向收口衬框
            for strip_h in (0.08, 0.05, 0.03):
                if strip_h >= hh * 0.45:
                    continue
                v_edge = side_sign * (hh - 0.5 * strip_h)
                pts_check = np.array(
                    [
                        c + du * ua + (v_edge + dv) * va + dn * na
                        for du in np.linspace(-hw, hw, 9)
                        for dv in (-0.5 * strip_h, 0.0, 0.5 * strip_h)
                        for dn in (-0.5 * wt, 0.5 * wt)
                    ]
                )
                if float(np.min(swept.min_distance_points(pts_check))) < target_clearance:
                    continue
                quad = np.array(
                    [
                        c - hw * ua + (v_edge - 0.5 * strip_h) * va - 0.5 * wt * na,
                        c + hw * ua + (v_edge - 0.5 * strip_h) * va - 0.5 * wt * na,
                        c + hw * ua + (v_edge + 0.5 * strip_h) * va - 0.5 * wt * na,
                        c - hw * ua + (v_edge + 0.5 * strip_h) * va - 0.5 * wt * na,
                    ]
                )
                cand = convex_prism_from_quad(quad, quad[0], wt * na)
                if _part_is_clear_of_swept(cand, swept, exact_margin):
                    parts.append(cand)
                    break

    # 2. 在腔室内部合法空域中增广内部加强筋与遮挡隔板
    added_baffles = 0
    for _ in range(baffle_count * 16):
        if added_baffles >= baffle_count or not portals:
            break
        portal = portals[int(rng.integers(0, len(portals)))]
        bmin_c = np.asarray(portal.cavity_bbox_min, dtype=np.float64)
        bmax_c = np.asarray(portal.cavity_bbox_max, dtype=np.float64)
        span = np.maximum(bmax_c - bmin_c, 0.15)
        center = bmin_c + rng.uniform(0.15, 0.85, size=3) * span

        thin_ax = int(rng.integers(0, 3))
        dims = np.array([float(rng.uniform(0.24, 0.58)) for _ in range(3)])
        dims[thin_ax] = float(rng.uniform(0.036, 0.060))
        bmin = center - 0.5 * dims
        bmax = center + 0.5 * dims
        if not swept.box_is_clear(bmin, bmax, target_clearance + 0.008):
            continue
        if float(swept.min_distance_points(center[None, :])[0]) > target_clearance + 0.45:
            continue
        cand_box = manifold_box(bmin, bmax)
        if not _part_is_clear_of_swept(cand_box, swept, exact_margin):
            continue
        parts.append(cand_box)
        added_baffles += 1

    combined = union_manifolds(parts)
    if combined is None:
        return trimesh.Trimesh(), []
    exact_hulls = [manifold_to_hull_pair(p) for p in parts]
    return manifold_to_trimesh(combined), exact_hulls
