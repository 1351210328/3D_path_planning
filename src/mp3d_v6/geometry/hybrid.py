"""
MP3D-Synth v6.0 非对称多拓扑异构拼接工件插件（`hybrid_topology`，Zero-Legacy）。

将 100 场景审阅验证通过的 6 种异构拼接语法正式集成至 v6.0 插件架构，并修复 3 项关键工程细节：
1. **去方块化外包络**：`hybrid_shell_core` 废弃裸圆角立方体，施加非对称 3D 域扭曲与纵向锥度调制；
2. **实体占据率与纵横比质检门禁**：内部重试过滤过薄、针状或表面积贫瘠的候选，消灭纸片瑕疵；
3. **工业工装抬高与四象限接地支撑脚**：主体抬高至 `z = 0.42–0.52 m` 对齐机械臂作业高度，
   仅以主体包围盒计算 `GuideWorkspace`、`PortalSpec`（正确字段 `wall_thickness`）与 `InteriorCornerZone`。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from ..config.constraints import ConstraintConfig
from ..core.schema import InteriorCornerZone, PortalSpec
from .hybrid_modules import (
    MODULE_GROUPS,
    apply_domain_warp,
    sd_capsule,
    sd_ellipsoid_approx,
    smax,
    smin,
    transform_coords,
)
from .micro_details import compute_surface_detail_audit
from .registry import GuideWorkspace, WorkpieceBuildResult, register_workpiece


SUBTYPE_TO_GRAMMAR = {
    "hybrid_curved_spine": "A_curved_spine_graft",
    "hybrid_shell_core": "B_shell_hetero_core",
    "hybrid_carve_graft": "C_boolean_carve_graft",
    "hybrid_lty_branch": "D_lty_branch_assembly",
    "hybrid_field_morph": "E_field_morph_blend",
    "hybrid_cantilever_stack": "F_cantilever_stack",
}


def _pick_distinct_modules(rng: np.random.Generator, k: int) -> List[Tuple[str, str, object]]:
    """从互不相同的拓扑分组中随机抽取 `k` 个异构模块。"""
    groups = list(MODULE_GROUPS.keys())
    rng.shuffle(groups)
    picked = []
    for g in groups[:k]:
        nm, fn = MODULE_GROUPS[g][int(rng.integers(0, len(MODULE_GROUPS[g])))]
        picked.append((g, f"{g}_{nm}", fn))
    return picked


def _make_grid(hx: float, hy: float, hz: float, res: int = 84):
    """生成各向同性步距的三维 SDF 采样网格。"""
    span = np.array([2.0 * hx, 2.0 * hy, 2.0 * hz], dtype=np.float64)
    vs = float(np.max(span) / max(36, res - 1))
    nx, ny, nz = [max(38, min(res, int(math.ceil(span[k] / vs)) + 1)) for k in range(3)]
    xs = np.linspace(-hx, hx, nx)
    ys = np.linspace(-hy, hy, ny)
    zs = np.linspace(-hz, hz, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    sp = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0]))
    return xs, ys, zs, X, Y, Z, sp


def _build_portals(
    bmin: np.ndarray,
    bmax: np.ndarray,
    explicit_ports: List[Tuple[np.ndarray, np.ndarray, float]],
    rng: np.random.Generator,
) -> List[PortalSpec]:
    """合并显式雕切窄孔与四面（±Y, ±X）+ 顶部（+Z）主入口描述（使用 `wall_thickness` 字段）。"""
    cen = 0.5 * (bmin + bmax)
    hx, hy, hz = 0.5 * (bmax - bmin)
    inner_min = [float(bmin[0] + 0.10), float(bmin[1] + 0.10), float(bmin[2] + 0.10)]
    inner_max = [float(bmax[0] - 0.10), float(bmax[1] - 0.10), float(bmax[2] - 0.10)]
    out: List[PortalSpec] = []

    def _add(name: str, c, n, diam: float) -> None:
        nn = np.asarray(n, dtype=np.float64)
        nn /= max(1e-8, float(np.linalg.norm(nn)))
        ref = np.array([0.0, 0.0, 1.0]) if abs(nn[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        tu = np.cross(nn, ref)
        tu /= max(1e-8, float(np.linalg.norm(tu)))
        tv = np.cross(nn, tu)
        tv /= max(1e-8, float(np.linalg.norm(tv)))
        d = float(np.clip(diam, 0.54, 0.66))
        out.append(
            PortalSpec(
                portal_id=len(out),
                name=name,
                shape="circle",
                center=[float(v) for v in c],
                entry_normal=[float(v) for v in nn],
                tangent_u=[float(v) for v in tu],
                tangent_v=[float(v) for v in tv],
                width=d,
                height=d,
                wall_thickness=0.10,
                cavity_depth=float(max(0.8, min(hx, hy) * 1.25)),
                cavity_bbox_min=inner_min,
                cavity_bbox_max=inner_max,
            )
        )

    for idx, (pc, pn, diam) in enumerate(explicit_ports[:6]):
        _add(f"hybrid_exp_port_{idx}", pc, pn, diam)

    base_dirs = [
        ("hybrid_side_yn_0", [cen[0] - hx * 0.34, bmin[1] + 0.05, cen[2]], [0, -1, 0]),
        ("hybrid_side_yn_1", [cen[0] + hx * 0.34, bmin[1] + 0.05, cen[2]], [0, -1, 0]),
        ("hybrid_side_yp_0", [cen[0] - hx * 0.34, bmax[1] - 0.05, cen[2]], [0, 1, 0]),
        ("hybrid_side_yp_1", [cen[0] + hx * 0.34, bmax[1] - 0.05, cen[2]], [0, 1, 0]),
        ("hybrid_end_xn", [bmin[0] + 0.05, cen[1], cen[2]], [-1, 0, 0]),
        ("hybrid_end_xp", [bmax[0] - 0.05, cen[1], cen[2]], [1, 0, 0]),
        ("hybrid_top_zp", [cen[0], cen[1], bmax[2] - 0.05], [0, 0, 1]),
    ]
    for nm, pc, pn in base_dirs:
        if len(out) >= 10:
            break
        if any(float(np.linalg.norm(np.asarray(pc) - np.asarray(p.center))) < 0.62 for p in out):
            continue
        _add(nm, pc, pn, float(rng.uniform(0.55, 0.64)))
    return out


def _build_hybrid_corner_zones(guide: GuideWorkspace) -> List[InteriorCornerZone]:
    """在更新后的主体包络内腔注册结构化内角与折痕锚区列表（`InteriorCornerZone`）。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    ix, iy, iz = hx * 0.78, hy * 0.74, hz * 0.72
    zones: List[InteriorCornerZone] = []
    for y_s, y_tag in [(-1.0, "left"), (1.0, "right")]:
        for z_s, z_tag in [(1.0, "upper"), (-1.0, "lower")]:
            bis = np.array([0.0, -y_s, -z_s])
            bis /= np.linalg.norm(bis)
            for x_seg, (x0, x1) in [("front", (0.05, ix * 0.88)), ("rear", (-ix * 0.88, -0.05))]:
                zones.append(
                    InteriorCornerZone(
                        f"hybrid_{y_tag}_{z_tag}_{x_seg}",
                        [float(x0), float(y_s * iy), float(cz + z_s * iz)],
                        [float(x1), float(y_s * iy), float(cz + z_s * iz)],
                        bis.tolist(),
                        [0.0, float(-y_s), 0.0],
                        [0.0, 0.0, float(-z_s)],
                        [0.0, float(y_s), 0.0],
                        True,
                        True,
                    )
                )
        bis_l = np.array([0.0, -y_s, -1.0])
        bis_l /= np.linalg.norm(bis_l)
        zones.append(
            InteriorCornerZone(
                f"hybrid_{y_tag}_roof_crease",
                [float(-ix * 0.78), float(y_s * iy * 0.94), float(cz + iz * 0.92)],
                [float(ix * 0.78), float(y_s * iy * 0.94), float(cz + iz * 0.92)],
                bis_l.tolist(),
                [0.0, float(-y_s), 0.0],
                [0.0, 0.0, -1.0],
                [0.0, float(y_s), 0.0],
                True,
                False,
            )
        )
    for x_s, x_tag in [(1.0, "front"), (-1.0, "rear")]:
        for y_s, y_tag in [(-1.0, "left"), (1.0, "right")]:
            bis = np.array([-x_s, -y_s, -0.5])
            bis /= np.linalg.norm(bis)
            zones.append(
                InteriorCornerZone(
                    f"hybrid_{x_tag}_{y_tag}_L",
                    [float(x_s * ix * 0.92), float(y_s * iy * 0.25), float(cz + iz * 0.85)],
                    [float(x_s * ix * 0.92), float(y_s * iy * 0.90), float(cz - iz * 0.10)],
                    bis.tolist(),
                    [float(-x_s), 0.0, 0.0],
                    [0.0, float(-y_s), 0.0],
                    [0.0, float(y_s), 0.0],
                    True,
                    True,
                    [float(x_s * ix * 0.92), float(y_s * iy * 0.88), float(cz + iz * 0.78)],
                )
            )
    return zones


def _attach_grounding_legs(mesh: trimesh.Trimesh, z_lift: float) -> trimesh.Trimesh:
    """按四象限贪心选取底部低区实心落点，拼接 3–4 根工业落地支撑柱（半径 0.075 m）。"""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    low_pts = verts[verts[:, 2] <= (z_lift + 0.25)]
    if len(low_pts) < 12:
        low_pts = verts[np.argsort(verts[:, 2])[: min(64, len(verts))]]
    cen_xy = np.mean(verts[:, :2], axis=0)

    selected: List[np.ndarray] = []
    # 优先在四个象限各选一个最低的支撑点
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        mask = ((low_pts[:, 0] - cen_xy[0]) * sx >= 0.0) & ((low_pts[:, 1] - cen_xy[1]) * sy >= 0.0)
        cand = low_pts[mask]
        if len(cand) == 0:
            continue
        order = np.argsort(cand[:, 2])
        for idx in order[:40]:
            pt = cand[idx]
            if all(float(np.hypot(pt[0] - prev[0], pt[1] - prev[1])) >= 0.55 for prev in selected):
                selected.append(pt.copy())
                break

    # 若象限候选不足 3 根，再从全局低点补齐
    if len(selected) < 3:
        order = np.argsort(low_pts[:, 2])
        for idx in order:
            pt = low_pts[idx]
            if all(float(np.hypot(pt[0] - prev[0], pt[1] - prev[1])) >= 0.55 for prev in selected):
                selected.append(pt.copy())
                if len(selected) >= 3:
                    break

    if not selected:
        return mesh

    parts = [mesh]
    z_bot = 0.04
    for pt in selected[:4]:
        z_top = max(z_bot + 0.14, float(pt[2]) + 0.08)
        h_leg = z_top - z_bot
        cyl = trimesh.creation.cylinder(radius=0.075, height=h_leg, sections=14)
        cyl.apply_translation([float(pt[0]), float(pt[1]), z_bot + 0.5 * h_leg])
        parts.append(cyl)
    return trimesh.util.concatenate(parts)


def _sample_target_length(size_tier: str, rng: np.random.Generator) -> float:
    """按体量档位采样大幅跨度的工件主轴长度（small / medium / large）。"""
    if size_tier == "small":
        return float(rng.uniform(2.65, 3.12))
    if size_tier == "large":
        return float(rng.uniform(4.90, 5.62))
    return float(rng.uniform(3.55, 4.35))


def _evaluate_grammar_sdf(
    grammar: str,
    mods: List[Tuple[str, str, object]],
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    sp: Tuple[float, float, float],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, float]]]:
    """根据指定拼接语法构造标准化工作域内的 SDF 场与显式窄孔列表。"""
    explicit_ports: List[Tuple[np.ndarray, np.ndarray, float]] = []

    if grammar == "A_curved_spine_graft":
        s_amp = float(rng.uniform(0.18, 0.38))
        s_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        Ys = Y - s_amp * np.sin(X * 1.15 + s_ph)
        Zs = Z - float(rng.uniform(0.06, 0.18)) * np.cos(X * 0.95)
        k = len(mods)
        cuts = np.sort(rng.uniform(-1.05, 1.05, size=k - 1)) if k > 1 else np.array([])
        bounds = np.concatenate([[-1.65], cuts, [1.65]])
        phi = np.full_like(X, 0.5)
        for i, (_, _, fn) in enumerate(mods):
            x0, x1 = float(bounds[i]), float(bounds[i + 1])
            cx = 0.5 * (x0 + x1)
            lx_he = max(0.45, 0.5 * (x1 - x0) + 0.18)
            ry_he = float(rng.uniform(0.68, 1.02))
            rz_he = float(rng.uniform(0.65, 0.94))
            loc_e = tuple(rng.uniform(-0.28, 0.28, size=3))
            LX, LY, LZ = transform_coords(X, Ys, Zs, (cx, float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.10, 0.10))), loc_e)
            di = fn(LX, LY, LZ, sp, (lx_he, ry_he, rz_he), rng)
            phi = smin(phi, di, float(rng.uniform(0.07, 0.14)))
            if i < k - 1:
                fl_r = min(ry_he, rz_he) * float(rng.uniform(0.75, 0.95))
                d_fl = np.maximum(np.abs(np.sqrt(Ys * Ys + Zs * Zs) - fl_r) - 0.088, np.abs(X - x1) - 0.058)
                phi = smin(phi, d_fl, 0.05)

    elif grammar == "B_shell_hetero_core":
        # 去方块化：废弃裸圆角盒，采用非对称 3D 域扭曲椭球包络 + 纵向锥度调制！
        _, _, fn_out = mods[0]
        _, _, fn_in = mods[1]
        xw, yw, zw = apply_domain_warp(
            X, Y, Z, rng,
            amp=float(rng.uniform(0.14, 0.22)),
            freq=float(rng.uniform(1.35, 1.85)),
            twist_rad=float(rng.uniform(-0.45, 0.45)),
        )
        taper = 1.0 + 0.14 * np.sin(1.3 * X + float(rng.uniform(0.0, 2.0 * math.pi)))
        env_out = sd_ellipsoid_approx(xw, yw / taper, zw, 1.56, 1.18, 0.98)
        env_out += 0.07 * np.sin(2.4 * X + float(rng.uniform(0, 6))) * np.cos(2.2 * Y)
        shell = np.maximum(env_out, -(env_out + float(rng.uniform(0.100, 0.135))))
        d_m0 = fn_out(X, Y, Z, sp, (1.52, 1.16, 0.95), rng)
        shell = smin(shell, np.maximum(d_m0, env_out - 0.06), 0.055) if rng.random() < 0.65 else np.maximum(shell, d_m0 - 0.085)
        port_candidates = [
            (np.array([-0.55, -1.12, float(rng.uniform(-0.10, 0.15))]), np.array([0.0, -1.0, 0.0])),
            (np.array([0.55, -1.12, float(rng.uniform(-0.10, 0.15))]), np.array([0.0, -1.0, 0.0])),
            (np.array([-0.52, 1.12, float(rng.uniform(-0.10, 0.15))]), np.array([0.0, 1.0, 0.0])),
            (np.array([0.52, 1.12, float(rng.uniform(-0.10, 0.15))]), np.array([0.0, 1.0, 0.0])),
            (np.array([1.46, float(rng.uniform(-0.18, 0.18)), 0.04]), np.array([1.0, 0.0, 0.0])),
            (np.array([-1.46, float(rng.uniform(-0.18, 0.18)), 0.04]), np.array([-1.0, 0.0, 0.0])),
            (np.array([float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.18, 0.18)), 0.92]), np.array([0.0, 0.0, 1.0])),
        ]
        rng.shuffle(port_candidates)
        for pc, pn in port_candidates[: int(rng.integers(5, 8))]:
            pr = float(rng.uniform(0.28, 0.36))
            p0, p1 = pc + pn * 0.30, pc - pn * 0.42
            shell = smax(shell, -sd_capsule(X, Y, Z, tuple(p0), tuple(p1), pr), 0.03)
            explicit_ports.append((pc, pn, pr * 2.0))
        c_in = tuple(rng.uniform(-0.18, 0.18, size=3))
        e_in = tuple(rng.uniform(-0.6, 0.6, size=3))
        LX, LY, LZ = transform_coords(X, Y, Z, c_in, e_in)
        d_core = fn_in(LX, LY, LZ, sp, (0.86, 0.66, 0.56), rng)
        phi = smin(shell, d_core, 0.045)
        for _ in range(int(rng.integers(4, 6))):
            u = rng.normal(size=3)
            u /= max(1e-6, float(np.linalg.norm(u)))
            p_a = (u[0] * 0.45 + c_in[0], u[1] * 0.35 + c_in[1], u[2] * 0.32 + c_in[2])
            p_b = (u[0] * 1.40, u[1] * 1.05, u[2] * 0.85)
            phi = smin(phi, sd_capsule(X, Y, Z, p_a, p_b, 0.072), 0.04)

    elif grammar == "C_boolean_carve_graft":
        _, _, fn0 = mods[0]
        _, _, fn1 = mods[1]
        d0 = fn0(X, Y, Z, sp, (1.42, 1.08, 0.90), rng)
        for _ in range(int(rng.integers(2, 4))):
            ax = int(rng.integers(0, 3))
            off = rng.uniform(-0.36, 0.36, size=3)
            r_cut = float(rng.uniform(0.28, 0.38))
            if ax == 0:
                dc = np.sqrt((Y - off[1] - 0.16 * np.sin(X * 1.8)) ** 2 + (Z - off[2]) ** 2) - r_cut
            elif ax == 1:
                dc = np.sqrt((X - off[0] - 0.16 * np.cos(Y * 1.8)) ** 2 + (Z - off[2]) ** 2) - r_cut
            else:
                dc = np.sqrt((X - off[0]) ** 2 + (Y - off[1]) ** 2) - r_cut
            d0 = smax(d0, -dc, 0.04)
        c1 = (
            float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 0.96)),
            float(rng.uniform(-0.48, 0.48)),
            float(rng.uniform(-0.18, 0.32)),
        )
        LX, LY, LZ = transform_coords(X, Y, Z, c1, tuple(rng.uniform(-0.5, 0.5, size=3)))
        d1 = fn1(LX, LY, LZ, sp, (0.78, 0.68, 0.62), rng)
        phi = smin(d0, d1, 0.08)
        if len(mods) >= 3:
            c2 = (-c1[0] * 0.72, float(rng.uniform(-0.52, 0.52)), float(rng.uniform(-0.22, 0.30)))
            LX2, LY2, LZ2 = transform_coords(X, Y, Z, c2, tuple(rng.uniform(-0.6, 0.6, size=3)))
            d2 = mods[2][2](LX2, LY2, LZ2, sp, (0.64, 0.58, 0.54), rng)
            phi = smin(phi, d2, 0.08)

    elif grammar == "D_lty_branch_assembly":
        shape_kind = str(rng.choice(["L", "T", "Y", "S"]))
        if shape_kind == "L":
            nodes = [(-0.85, -0.35, -0.05), (0.35, -0.35, 0.05), (0.55, 0.68, 0.14)]
        elif shape_kind == "T":
            nodes = [(-0.92, 0.0, 0.0), (0.05, 0.0, 0.05), (0.88, 0.58, 0.10), (0.88, -0.58, -0.08)]
        elif shape_kind == "Y":
            nodes = [(-0.98, 0.0, -0.06), (0.02, 0.0, 0.0), (0.85, 0.72, 0.16), (0.72, -0.70, -0.10)]
        else:
            nodes = [(-1.05, -0.45, -0.08), (-0.15, 0.15, 0.08), (0.45, -0.25, 0.02), (1.08, 0.48, 0.14)]
        phi = np.full_like(X, 0.5)
        for i in range(len(nodes)):
            _, _, fn = mods[i % len(mods)]
            nc = nodes[i]
            eul = tuple(rng.uniform(-0.45, 0.45, size=3))
            he_i = (float(rng.uniform(0.58, 0.78)), float(rng.uniform(0.52, 0.68)), float(rng.uniform(0.52, 0.68)))
            LX, LY, LZ = transform_coords(X, Y, Z, nc, eul)
            di = fn(LX, LY, LZ, sp, he_i, rng)
            phi = smin(phi, di, 0.09)
            if i > 0:
                p_prev = (
                    nodes[0]
                    if shape_kind == "T" and i == 3
                    else (nodes[1] if shape_kind in ("T", "Y") and i >= 2 else nodes[i - 1])
                )
                phi = smin(phi, sd_capsule(X, Y, Z, p_prev, nc, 0.25), 0.08)

    elif grammar == "E_field_morph_blend":
        # 施加 -0.022 实体壁厚强化与斜向内隔肋，防止融合出偏薄空片
        xw, yw, zw = apply_domain_warp(
            X, Y, Z, rng,
            amp=float(rng.uniform(0.18, 0.34)),
            freq=1.4,
            twist_rad=float(rng.uniform(-0.9, 0.9)),
        )
        d0 = mods[0][2](xw, yw, zw, sp, (1.56, 1.18, 0.96), rng)
        LX, LY, LZ = transform_coords(xw, yw, zw, tuple(rng.uniform(-0.15, 0.15, size=3)), tuple(rng.uniform(-0.5, 0.5, size=3)))
        d1 = mods[1][2](LX, LY, LZ, sp, (1.52, 1.15, 0.94), rng)
        u_dir = rng.normal(size=3)
        u_dir /= max(1e-6, float(np.linalg.norm(u_dir)))
        w = 0.5 + 0.5 * np.tanh((u_dir[0] * X + u_dir[1] * Y + u_dir[2] * Z) * float(rng.uniform(1.6, 2.8)))
        phi = (1.0 - w) * d0 + w * d1 - 0.022
        if len(mods) >= 3:
            d2 = mods[2][2](X, Y, Z, sp, (1.35, 1.05, 0.88), rng)
            phi = smin(phi, np.maximum(d2, sd_ellipsoid_approx(X, Y, Z, 0.88, 0.72, 0.65) - 0.15), 0.08)
        # 外部斜向加劲肋带 + 正交内隔肋
        plane_1 = np.abs(u_dir[0] * X + u_dir[1] * Y + u_dir[2] * Z) - 0.060
        phi = smin(phi, np.maximum(plane_1, sd_ellipsoid_approx(X, Y, Z, 1.48, 1.12, 0.90) + 0.06), 0.045)
        u_orth = np.cross(u_dir, np.array([0.0, 0.0, 1.0]) if abs(u_dir[2]) < 0.8 else np.array([1.0, 0.0, 0.0]))
        u_orth /= max(1e-6, float(np.linalg.norm(u_orth)))
        plane_2 = np.abs(u_orth[0] * X + u_orth[1] * Y + u_orth[2] * Z) - 0.048
        phi = smin(phi, np.maximum(plane_2, sd_ellipsoid_approx(X, Y, Z, 1.24, 0.95, 0.76)), 0.045)

    else:  # F_cantilever_stack
        d_bot = mods[0][2](X, Y, Z + 0.34, sp, (1.42, 0.96, 0.56), rng)
        sh_x = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.58))
        sh_y = float(rng.uniform(-0.28, 0.28))
        eul_t = (float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18)), float(rng.uniform(0.35, 1.05)))
        LX, LY, LZ = transform_coords(X, Y, Z, (sh_x, sh_y, 0.42), eul_t)
        d_top = mods[1][2](LX, LY, LZ, sp, (1.18, 0.82, 0.50), rng)
        phi = smin(d_bot, d_top, 0.07)
        for px, py in ((-0.55, -0.45), (0.55, -0.45), (-0.42, 0.48), (0.62, 0.42)):
            phi = smin(phi, sd_capsule(X, Y, Z, (px, py, -0.10), (px * 0.72 + sh_x, py * 0.72 + sh_y, 0.35), 0.072), 0.03)
        if len(mods) >= 3:
            LX2, LY2, LZ2 = transform_coords(X, Y, Z, (-sh_x * 0.85, -sh_y, 0.22), tuple(rng.uniform(-0.4, 0.4, size=3)))
            phi = smin(phi, mods[2][2](LX2, LY2, LZ2, sp, (0.64, 0.56, 0.44), rng), 0.06)

    return np.asarray(phi, dtype=np.float64), explicit_ports


@register_workpiece("hybrid_topology")
def build_hybrid_workpiece(
    guide: GuideWorkspace,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
) -> Optional[WorkpieceBuildResult]:
    """MP3D-Synth v6.0 `hybrid_topology` 拓扑家族主构建入口（含质量门禁与 4 轮重试）。"""
    subtype = guide.topology_subtype
    grammar = SUBTYPE_TO_GRAMMAR.get(subtype)
    if grammar is None:
        all_g = list(SUBTYPE_TO_GRAMMAR.values())
        grammar = all_g[int(rng.integers(0, len(all_g)))]

    eff_res = max(76, min(92, int(cfg.sdf_grid_resolution)))
    hx, hy, hz = 1.92, 1.48, 1.22
    xs, ys, zs, X, Y, Z, sp = _make_grid(hx, hy, hz, res=eff_res)

    for attempt in range(4):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        srng = np.random.default_rng(sub_seed)
        target_L = _sample_target_length(guide.size_tier, srng)
        n_mods = int(srng.choice([2, 3, 4], p=[0.20, 0.56, 0.24]))
        mods = _pick_distinct_modules(srng, n_mods)

        try:
            phi, explicit_ports = _evaluate_grammar_sdf(grammar, mods, X, Y, Z, sp, srng)
        except Exception:
            continue

        # 边界封闭防等值面破洞
        phi[0, :, :] = np.maximum(phi[0, :, :], 0.06)
        phi[-1, :, :] = np.maximum(phi[-1, :, :], 0.06)
        phi[:, 0, :] = np.maximum(phi[:, 0, :], 0.06)
        phi[:, -1, :] = np.maximum(phi[:, -1, :], 0.06)
        phi[:, :, 0] = np.maximum(phi[:, :, 0], 0.06)
        phi[:, :, -1] = np.maximum(phi[:, :, -1], 0.06)

        occ = float(np.mean(phi < 0.0))
        if not (0.10 <= occ <= 0.62) and attempt < 3:
            continue
        if float(np.min(phi)) >= -1e-4 or float(np.max(phi)) <= 1e-4:
            continue

        verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=sp)
        mesh = trimesh.Trimesh(vertices=verts + np.array([xs[0], ys[0], zs[0]])[None, :], faces=faces, process=True)
        comps = mesh.split(only_watertight=False)
        if len(comps) > 1:
            comps.sort(key=lambda c: -len(c.faces))
            mesh = comps[0]

        if len(mesh.faces) < 16000 and attempt < 3:
            continue

        trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.30, iterations=2)
        mesh.fix_normals()

        # 缩放至目标工业跨度，并抬高至 z = 0.42–0.52 m 对齐 v6.0 机械臂作业高度
        bmin0, bmax0 = mesh.bounds
        ext0 = np.maximum(bmax0 - bmin0, 1e-5)
        aspect = float(np.min(ext0) / np.max(ext0))
        if aspect < 0.34 and attempt < 3:
            continue

        sc = target_L / float(np.max(ext0))
        cen0 = 0.5 * (bmin0 + bmax0)
        v = (np.asarray(mesh.vertices, dtype=np.float64) - cen0[None, :]) * sc
        z_lift = float(srng.uniform(0.42, 0.52))
        v[:, 2] -= float(v[:, 2].min()) - z_lift
        mesh.vertices = v

        # 主体表面积丰富度质检（过滤贫瘠薄片）
        bmin_body, bmax_body = mesh.bounds
        ext_b = np.maximum(bmax_body - bmin_body, 1e-4)
        bbox_area = 2.0 * float(ext_b[0] * ext_b[1] + ext_b[0] * ext_b[2] + ext_b[1] * ext_b[2])
        if float(mesh.area) < 0.58 * bbox_area and attempt < 3:
            continue

        # 同步缩放显式窄孔坐标与孔径
        scaled_exp_ports: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for pc, pn, diam in explicit_ports:
            p_new = (pc - cen0) * sc
            p_new[2] -= float(bmin0[2] - cen0[2]) * sc - z_lift
            scaled_exp_ports.append((p_new, pn, diam * sc))

        # 仅依据主体包围盒更新 GuideWorkspace、PortalSpec 与 InteriorCornerZone（排除支腿干扰）
        hx_f, hy_f, hz_f = [float(0.5 * (bmax_body[k] - bmin_body[k])) for k in range(3)]
        cz_f = float(0.5 * (bmin_body[2] + bmax_body[2]))
        updated_guide = GuideWorkspace(
            topology_family=guide.topology_family,
            topology_subtype=guide.topology_subtype,
            half_extents=(hx_f, hy_f, hz_f),
            center_z=cz_f,
            size_tier=guide.size_tier,
        )
        portals = _build_portals(bmin_body, bmax_body, scaled_exp_ports, srng)
        corner_zones = _build_hybrid_corner_zones(updated_guide)

        # 拼接四象限工业接地支撑脚（使工件物理落地而非悬空）
        mesh = _attach_grounding_legs(mesh, z_lift)
        if len(mesh.faces) > 78000:
            try:
                mesh = mesh.simplify_quadric_decimation(face_count=72000)
            except Exception:
                pass
        mesh.fix_normals()

        audit = compute_surface_detail_audit(mesh, None, 0)
        max_open = max((max(p.width, p.height) for p in portals), default=0.60)
        return WorkpieceBuildResult(
            mesh=mesh,
            portals=portals,
            corner_zones=corner_zones,
            guide=updated_guide,
            workpiece_source="procedural_v6",
            max_opening_m=float(max_open),
            open_area_ratio=0.18,
            detail_audit=audit,
        )

    return None
