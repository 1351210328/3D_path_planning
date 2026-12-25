"""
MP3D-Synth v6.0 封闭奇异拓扑插件（`exotic_topology`，支持 small / medium / large 多尺度）。

零旧版遗留（彻底移除冗余 `coacd` 与 `manifold3d` 凸包分解，提速 ~1.5 s/场景！），
保留 3D 体素大开口硬门禁、双侧成对+前后对称窄圆孔及内腔高频锐折肋与 V 槽。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import trimesh
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from ..config.constraints import ConstraintConfig
from ..core.schema import InteriorCornerZone, PortalSpec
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
from .registry import GuideWorkspace, WorkpieceBuildResult, register_workpiece


def _sample_discrete_tight_portals(guide: GuideWorkspace, rng: np.random.Generator) -> Tuple[List[PortalSpec], float]:
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    inner_min = [float(-hx + 0.08), float(-hy + 0.08), float(cz - hz + 0.08)]
    inner_max = [float(hx - 0.08), float(hy - 0.08), float(cz + hz - 0.08)]

    min_wall_gap_m = float(rng.choice([0.12, 0.16, 0.20, 0.26, 0.32]))
    len_x = 2.0 * hx
    target_num = (
        int(rng.choice([5, 6], p=[0.55, 0.45])) if len_x < 3.15
        else (int(rng.choice([7, 8, 9], p=[0.35, 0.40, 0.25])) if len_x >= 4.55 else int(rng.choice([6, 7], p=[0.50, 0.50])))
    )
    diam_base = float(rng.uniform(0.55, 0.60))
    side_step = diam_base + min_wall_gap_m + float(rng.uniform(0.02, 0.06))
    max_per_side = max(1, min(4 if len_x >= 4.55 else 3, int(np.floor((len_x * 0.82 - diam_base) / max(0.35, side_step))) + 1))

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

    must_have = [
        ("exotic_left_0", [side_xs[0], -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ("exotic_right_0", [side_xs[0], hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ]
    if len(side_xs) >= 2:
        must_have.extend([
            ("exotic_left_last", [side_xs[-1], -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ("exotic_right_last", [side_xs[-1], hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ])

    end_portals = [
        ("exotic_front_portal", [hx * 0.94, float(rng.uniform(-0.10, 0.10)), cz + float(rng.uniform(-0.04, 0.04))], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ("exotic_rear_portal", [-hx * 0.94, float(rng.uniform(-0.10, 0.10)), cz + float(rng.uniform(-0.04, 0.04))], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ]
    rng.shuffle(end_portals)
    extra_pool = []
    for idx_x in range(1, max(1, len(side_xs) - 1)):
        xv = side_xs[idx_x]
        extra_pool.append((f"exotic_left_{idx_x}", [xv, -hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
        extra_pool.append((f"exotic_right_{idx_x}", [xv, hy * 0.94, cz + float(rng.uniform(-0.04, 0.04))], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
    extra_pool.append(("exotic_top_portal", [float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.08, 0.08)), cz + hz * 0.94], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    rng.shuffle(extra_pool)

    portals: List[PortalSpec] = []
    for name, center, n, tu, tv in (must_have + end_portals + extra_pool):
        if len(portals) >= target_num:
            break
        diam = float(np.clip(diam_base + rng.uniform(-0.02, 0.02), 0.54, 0.61))
        r_new, c_new = 0.5 * diam, np.asarray(center, dtype=np.float64)
        eff_gap = max(0.085, min_wall_gap_m * 0.92)
        if any(float(np.linalg.norm(c_new - np.asarray(prev.center))) < (r_new + 0.5 * prev.width + eff_gap) for prev in portals):
            continue
        depth = float(hy * 1.45 if abs(n[1]) > 0.5 else (hz * 1.25 if abs(n[2]) > 0.5 else hx * 1.35))
        portals.append(PortalSpec(len(portals), name, "circle", [float(v) for v in center], [float(v) for v in n], [float(v) for v in tu], [float(v) for v in tv], diam, diam, 0.20, depth, inner_min, inner_max))
    return portals, min_wall_gap_m


def _build_exotic_corner_zones(guide: GuideWorkspace) -> List[InteriorCornerZone]:
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    ix, iy, iz = hx * 0.78, hy * 0.74, hz * 0.72
    zones: List[InteriorCornerZone] = []
    for y_s, y_tag in [(-1.0, "left"), (1.0, "right")]:
        for z_s, z_tag in [(1.0, "upper"), (-1.0, "lower")]:
            bis = np.array([0.0, -y_s, -z_s]); bis /= np.linalg.norm(bis)
            for x_seg, (x0, x1) in [("front", (0.05, ix * 0.88)), ("rear", (-ix * 0.88, -0.05))]:
                zones.append(InteriorCornerZone(f"exotic_{y_tag}_{z_tag}_{x_seg}", [float(x0), float(y_s * iy), float(cz + z_s * iz)], [float(x1), float(y_s * iy), float(cz + z_s * iz)], bis.tolist(), [0.0, float(-y_s), 0.0], [0.0, 0.0, float(-z_s)], [0.0, float(y_s), 0.0], True, True))
        bis_l = np.array([0.0, -y_s, -1.0]); bis_l /= np.linalg.norm(bis_l)
        zones.append(InteriorCornerZone(f"exotic_{y_tag}_roof_crease", [float(-ix * 0.78), float(y_s * iy * 0.94), float(cz + iz * 0.92)], [float(ix * 0.78), float(y_s * iy * 0.94), float(cz + iz * 0.92)], bis_l.tolist(), [0.0, float(-y_s), 0.0], [0.0, 0.0, -1.0], [0.0, float(y_s), 0.0], True, False))
    for x_s, x_tag in [(1.0, "front"), (-1.0, "rear")]:
        for y_s, y_tag in [(-1.0, "left"), (1.0, "right")]:
            bis = np.array([-x_s, -y_s, -0.5]); bis /= np.linalg.norm(bis)
            zones.append(InteriorCornerZone(f"exotic_{x_tag}_{y_tag}_L", [float(x_s * ix * 0.92), float(y_s * iy * 0.25), float(cz + iz * 0.85)], [float(x_s * ix * 0.92), float(y_s * iy * 0.90), float(cz - iz * 0.10)], bis.tolist(), [float(-x_s), 0.0, 0.0], [0.0, float(-y_s), 0.0], [0.0, float(y_s), 0.0], True, True, [float(x_s * ix * 0.92), float(y_s * iy * 0.88), float(cz + iz * 0.78)]))
    return zones


def verify_no_huge_openings(phi_final: np.ndarray, d_outer: np.ndarray, wall_t: float, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, max_allowed_opening_m: float = 0.66, max_open_area_ratio: float = 0.26, min_openings: int = 2) -> Tuple[bool, float, float, int]:
    shell_band = (d_outer >= -wall_t * 0.72) & (d_outer <= -wall_t * 0.28) & (zs[None, None, :] >= zs[0] + 0.18)
    total_band = int(np.sum(shell_band))
    if total_band < 50:
        return False, 9.9, 1.0, 0
    air_in_band = shell_band & (phi_final > 0.0)
    open_ratio = float(np.sum(air_in_band)) / float(total_band)
    labeled, n_comp = cc_label(air_in_band)
    if n_comp < min_openings:
        return False, 0.0, open_ratio, int(n_comp)
    max_span, valid_openings = 0.0, 0
    for cid in range(1, n_comp + 1):
        ix, iy, iz = np.nonzero(labeled == cid)
        if len(ix) < 6:
            continue
        valid_openings += 1
        max_span = max(max_span, float(xs[ix.max()] - xs[ix.min()]), float(ys[iy.max()] - ys[iy.min()]), float(zs[iz.max()] - zs[iz.min()]))
    return (max_span <= max_allowed_opening_m and open_ratio <= max_open_area_ratio and valid_openings >= min_openings), float(max_span), float(open_ratio), int(valid_openings)


def _apply_portal_collars_and_tunnels(phi_sealed: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, portals: List[PortalSpec], wall_t: float) -> np.ndarray:
    phi = phi_sealed.copy()
    for p in portals:
        c, n = np.asarray(p.center, dtype=np.float64), np.asarray(p.entry_normal, dtype=np.float64)
        p0, p1 = c + 0.052 * n, c - (wall_t * 0.68) * n
        ab = p1 - p0; ab2 = max(1e-8, float(np.dot(ab, ab)))
        wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
        t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
        d_rad = np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2)
        phi = smin_c2(phi, d_rad - (0.5 * p.width + 0.118), k=0.052)
    for p in portals:
        c, n = np.asarray(p.center, dtype=np.float64), np.asarray(p.entry_normal, dtype=np.float64)
        p0, p1 = c + 0.36 * n, c - (wall_t + 0.50) * n
        ab = p1 - p0; ab2 = max(1e-8, float(np.dot(ab, ab)))
        wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
        t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
        d_rad = np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2)
        depth_in = -((X - c[0]) * n[0] + (Y - c[1]) * n[1] + (Z - c[2]) * n[2])
        d_tun = d_rad - (0.5 * p.width + np.clip((depth_in - wall_t * 0.72) * 0.35, 0.0, 0.075))
        phi = smax_c2(phi, -d_tun, k=0.034)
    return phi


def _build_exotic_detail_plan(mesh: trimesh.Trimesh, guide: GuideWorkspace, portals: List[PortalSpec], wall_t: float, rng: np.random.Generator) -> MicroDetailPlan:
    V, VN = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.vertex_normals, dtype=np.float64)
    v_tree = cKDTree(V)
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    p_centers = np.array([p.center for p in portals], dtype=np.float64) if portals else np.zeros((0, 3))
    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []
    sharp_creases: List[SharpInteriorCreaseSpec] = []

    def _snap(raw_pts: np.ndarray) -> np.ndarray:
        sp = V[v_tree.query(raw_pts)[1]]
        if len(sp) >= 5:
            sm = sp.copy()
            sm[1:-1] = 0.25 * sp[:-2] + 0.50 * sp[1:-1] + 0.25 * sp[2:]
            return sm
        return sp

    for p in portals:
        pc, pu, pv, pn = np.asarray(p.center), np.asarray(p.tangent_u), np.asarray(p.tangent_v), np.asarray(p.entry_normal)
        for si, raw_seg in enumerate(sample_circular_arc_segments(pc + 0.010 * pn, pu, pv, 0.5 * p.width + 0.118, 2, 2.12, float(rng.uniform(0.15, 1.15)), 18)):
            hemming_beads.append(HemmingBeadSpec(f"exotic_hem_{p.name}_{si}", V[v_tree.query(raw_seg)[1]], pn, float(rng.uniform(0.013, 0.018)), float(rng.uniform(0.032, 0.042)), float(rng.uniform(0.011, 0.015)), float(rng.uniform(0.040, 0.052)), 0.062, 0.008))

    xs_top = np.linspace(-hx * 0.74, hx * 0.74, 24)
    for y_f, amp_v, tag_t in [(-0.46, -0.024, "groove_l"), (0.46, -0.024, "groove_r"), (0.0, 0.018, "spine")]:
        raw_c = np.column_stack([xs_top, np.full_like(xs_top, hy * y_f) + 0.08 * np.sin(2.4 * xs_top), np.full_like(xs_top, cz + hz + 0.08)])
        stamped_channels.append(StampedChannelSpec(f"exotic_top_{tag_t}", _snap(raw_c), None, amp_v, -0.30 * amp_v, float(rng.uniform(0.062, 0.082)), 0.13, 0.016))

    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        for z_off, amp_s, tag_s in [(hz * 0.44, 0.018, "rib"), (-hz * 0.42, -0.022, "ch")]:
            xs_s = np.linspace(-hx * 0.72, hx * 0.72, 22)
            stamped_channels.append(StampedChannelSpec(f"exotic_side_{stag}_{tag_s}", _snap(np.column_stack([xs_s, np.full_like(xs_s, side * (hy + 0.08)), cz + z_off + 0.07 * np.cos(2.6 * xs_s + side)])), None, amp_s, -0.30 * amp_s, 0.066, 0.12, 0.016))
        xs_in = np.linspace(-hx * 0.62, hx * 0.62, 18)
        stamped_channels.append(StampedChannelSpec(f"exotic_floor_{stag}", _snap(np.column_stack([xs_in, np.full_like(xs_in, side * hy * 0.36), np.full_like(xs_in, cz - hz + wall_t + 0.02)])), np.array([0.0, 0.0, 1.0]), -0.021, 0.006, 0.064, 0.10, 0.014))

    cand_vids = np.nonzero(V[:, 2] > (cz - hz + 0.16))[0]
    if len(cand_vids) > 200:
        rng.shuffle(cand_vids)
        placed_b: List[np.ndarray] = []
        for vid in cand_vids[:3000]:
            if len(boss_dimples) >= 14:
                break
            pt, n_v = V[vid], VN[vid]
            if float(np.dot(pt - np.array([0.0, 0.0, cz]), n_v)) < 0.15:
                continue
            if len(p_centers) > 0 and float(np.min(np.linalg.norm(p_centers - pt[None, :], axis=1))) < 0.42:
                continue
            if any(float(np.linalg.norm(pt - prev)) < 0.40 for prev in placed_b):
                continue
            ref = np.array([0.0, 0.0, 1.0]) if abs(n_v[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            tu = np.cross(n_v, ref); tu /= max(1e-8, float(np.linalg.norm(tu)))
            tv = np.cross(n_v, tu); tv /= max(1e-8, float(np.linalg.norm(tv)))
            boss_dimples.append(OrganicBossDimpleSpec(f"exotic_boss_{len(boss_dimples)}", pt.copy(), n_v.copy(), tu, tv, float(rng.uniform(0.095, 0.135)), float(rng.uniform(0.080, 0.115)), float(rng.uniform(0.016, 0.022)), float(rng.uniform(0.011, 0.016)), float(rng.uniform(0.038, 0.052)), (float(rng.uniform(-0.014, 0.014)), float(rng.uniform(-0.014, 0.014))), 0.015))
            placed_b.append(pt.copy())

    xs_ic = np.linspace(-hx * 0.68, hx * 0.68, 20)
    for y_s in (-1.0, 1.0):
        for z_s, tag_z in [(-1.0, "floor"), (1.0, "ceil")]:
            sharp_creases.append(SharpInteriorCreaseSpec(f"exotic_acute_{'r' if y_s > 0 else 'l'}_{tag_z}", _snap(np.column_stack([xs_ic, np.full_like(xs_ic, y_s * hy * 0.72), np.full_like(xs_ic, cz + z_s * hz * 0.72)])), np.array([0.0, -y_s * 0.707, -z_s * 0.707]), float(rng.uniform(0.025, 0.032)), float(rng.uniform(0.024, 0.030)), 0.006, 0.055, 0.009, 0.012))
    for x_s, xtag in [(-0.42, "rear"), (0.42, "front")]:
        angs_r = np.linspace(-0.78 * np.pi, 0.78 * np.pi, 18)
        sharp_creases.append(SharpInteriorCreaseSpec(f"exotic_ring_{xtag}", _snap(np.column_stack([np.full_like(angs_r, x_s * hx), hy * 0.76 * np.sin(angs_r), cz + hz * 0.72 * np.cos(angs_r)])), None, float(rng.uniform(0.024, 0.030)), 0.026, 0.006, 0.055, 0.009, 0.012))

    return MicroDetailPlan(
        hemming_beads=hemming_beads, stamped_channels=stamped_channels, boss_dimples=boss_dimples,
        sharp_interior_creases=sharp_creases,
        undulation=UndulationSpec(int(rng.integers(0, 2**31 - 1)), float(rng.uniform(0.0085, 0.0125)), (0.35, 0.22, 0.14), 0.060),
        interior_corrugation=HighFreqInteriorCorrugationSpec(int(rng.integers(0, 2**31 - 1)), np.array([0.0, 0.0, cz]), float(rng.uniform(0.019, 0.024)), (0.110, 0.074, 0.052), 0.062),
        wall_thickness_m=wall_t,
    )


@register_workpiece("exotic_topology")
def build_exotic_workpiece(
    guide: GuideWorkspace,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
) -> Optional[WorkpieceBuildResult]:
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    pad = 0.22
    xmin, xmax, ymin, ymax, zmin, zmax = -hx - pad, hx + pad, -hy - pad, hy + pad, 0.0, cz + hz + pad
    eff_res = max(int(cfg.sdf_grid_resolution), 76)
    span = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float64)
    vs = float(np.max(span) / max(44, eff_res - 1))
    nx, ny, nz = [max(38, min(eff_res, int(np.ceil(span[k] / vs)) + 1)) for k in range(3)]
    xs, ys, zs = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny), np.linspace(zmin, zmax, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    subtype = guide.topology_subtype
    portals, _ = _sample_discrete_tight_portals(guide, rng)
    corner_zones = _build_exotic_corner_zones(guide)

    p4 = (np.abs(X / max(hx, 0.3)) ** 4 + np.abs(Y / max(hy, 0.3)) ** 4 + np.abs((Z - cz) / max(hz, 0.3)) ** 4) ** 0.25
    d_outer_base = (p4 - 1.0) * ((hx + hy + hz) / 3.0)
    wall_t = float(rng.uniform(0.098, 0.118))

    if subtype == "gyroid_monolith":
        ph = rng.uniform(0.0, 2.0 * np.pi, size=3)
        d_skin = d_outer_base + 0.056 * (np.sin(2.5 * X + ph[0]) * np.cos(2.5 * Y + ph[1]) + 0.65 * np.cos(2.4 * (Z - cz) + ph[2]))
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))
        k_g = float(rng.uniform(2.2, 2.7))
        tpms = np.sin(k_g * X + ph[0]) * np.cos(k_g * Y + ph[1]) + np.sin(k_g * Y + ph[1]) * np.cos(k_g * (Z - cz) + ph[2]) + np.sin(k_g * (Z - cz) + ph[2]) * np.cos(k_g * X + ph[0])
        d_ribs = (np.abs(tpms) - 0.30) / (k_g * 1.15)
        d_og = np.maximum(np.maximum(d_ribs, d_skin - 0.13), -(d_skin + wall_t * 0.45))
        d_core = np.sqrt((X / (hx * 0.86)) ** 2 + (Y / (hy * 0.84)) ** 2 + ((Z - cz) / (hz * 0.82)) ** 2) - 1.0
        phi_sealed = smin_c2(smin_c2(phi_armor, d_og, 0.055), np.maximum(np.maximum(d_ribs, d_skin + wall_t - 0.03), -d_core * 0.35), 0.045)
    elif subtype == "torus_knot_vault":
        d_skin = d_outer_base + 0.05
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))
        t = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        p_k, q_k = int(rng.choice([2, 3])), int(rng.choice([3, 5]))
        kpts = np.column_stack([(hx * 0.86 + hx * 0.16 * np.cos(q_k * t)) * np.cos(p_k * t), (hy * 0.86 + hy * 0.16 * np.cos(q_k * t)) * np.sin(p_k * t), cz + hz * 0.84 * np.sin(q_k * t)])
        pts_flat = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        d_knot = cKDTree(kpts).query(pts_flat)[0].reshape(X.shape) - 0.19
        phi_sealed = smin_c2(phi_armor, np.maximum(d_knot, -(d_skin + wall_t * 0.65)), 0.085)
    elif subtype == "swiss_cavern":
        d_skin = d_outer_base.copy()
        for _ in range(8):
            bx, by, bz = float(rng.uniform(-hx * 0.72, hx * 0.72)), float(rng.uniform(-hy * 0.62, hy * 0.62)), float(cz + rng.uniform(-hz * 0.62, hz * 0.62))
            if any(np.linalg.norm(np.array([bx, by, bz]) - np.asarray(p.center)) < 0.58 for p in portals):
                continue
            d_skin = smin_c2(d_skin, np.sqrt((X - bx) ** 2 + (Y - by) ** 2 + (Z - bz) ** 2) - float(rng.uniform(0.24, 0.36)), 0.16)
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t + 0.015))
        for _ in range(10):
            ang, z_d = float(rng.uniform(0.0, 2.0 * np.pi)), float(cz + rng.uniform(-hz * 0.65, hz * 0.65))
            cx_d, cy_d = float(hx * 1.02 * np.cos(ang)), float(hy * 1.02 * np.sin(ang))
            if any(np.linalg.norm(np.array([cx_d, cy_d, z_d]) - np.asarray(p.center)) < 0.48 for p in portals):
                continue
            d_sph = np.sqrt((X - cx_d) ** 2 + (Y - cy_d) ** 2 + (Z - z_d) ** 2) - float(rng.uniform(0.14, 0.21))
            phi_armor = smax_c2(phi_armor, np.minimum(-d_sph, d_skin + 0.030), 0.028)
        phi_sealed = phi_armor
    else:
        d_skin = d_outer_base + 0.055 * (np.cos(3.4 * X) + np.cos(3.4 * Y) + np.cos(3.4 * (Z - cz)))
        phi_armor = np.maximum(d_skin, -(d_skin + wall_t))
        for _ in range(6):
            R = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
            lx = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * (Z - cz)
            ly = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * (Z - cz)
            lz = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * (Z - cz)
            q_xy = np.sqrt(lx * lx + ly * ly) - float(rng.uniform(0.85, 1.12) * min(hx, hy, hz))
            d_ring = np.sqrt(q_xy * q_xy + lz * lz) - float(rng.uniform(0.11, 0.15))
            phi_armor = smin_c2(phi_armor, np.maximum(d_ring, -(d_skin + wall_t * 0.80)), 0.065)
        phi_sealed = phi_armor

    d_core_open = (np.sqrt((X / (hx * 0.73)) ** 2 + (Y / (hy * 0.71)) ** 2 + ((Z - cz) / (hz * 0.70)) ** 2) - 1.0) * (min(hx, hy, hz) * 0.72)
    ph_in, k_in = rng.uniform(0.0, 2.0 * np.pi, size=3), float(rng.uniform(8.8, 11.4))
    wave_in = np.abs(np.sin(k_in * X + 0.45 * np.cos(k_in * 0.7 * Y) + ph_in[0])) + 0.75 * np.abs(np.sin(k_in * 0.9 * (Z - cz) + 0.40 * np.sin(k_in * 0.6 * X) + ph_in[1]))
    d_flute = np.maximum(np.maximum((0.50 - wave_in) / (k_in * 1.15), -(d_skin + wall_t + 0.056)), np.maximum(d_skin + wall_t * 0.68, -d_core_open))
    phi_sealed = smin_c2(phi_sealed, d_flute, 0.010)
    for x_rib in (-hx * 0.46, hx * 0.46):
        phi_sealed = smin_c2(phi_sealed, np.maximum(np.abs(X - x_rib) - 0.052, np.maximum(d_skin + wall_t * 0.62, -d_core_open + 0.01)), 0.010)
    d_top_rib = np.maximum(np.maximum(np.abs(X) - 0.075, np.abs(Y) - hy * 0.85), np.maximum(Z - (cz + hz * 0.88), (cz + hz * 0.68) - Z))
    phi_sealed = smin_c2(phi_sealed, np.maximum(d_top_rib, d_skin + 0.04), 0.014)

    phi_final = _apply_portal_collars_and_tunnels(phi_sealed, X, Y, Z, portals, wall_t=wall_t)
    d_base_pad = np.full_like(phi_final, 1e6)
    for sx in (-hx * 0.58, hx * 0.58):
        for sy in (-hy * 0.58, hy * 0.58):
            d_base_pad = np.minimum(d_base_pad, np.maximum(np.maximum(np.abs(X - sx) - 0.14, np.abs(Y - sy) - 0.14), np.maximum(0.05 - Z, Z - (cz - hz + 0.14))))
    phi_final = smin_c2(phi_final, d_base_pad, 0.055)
    phi_final[0, :, :] = np.maximum(phi_final[0, :, :], 0.06); phi_final[-1, :, :] = np.maximum(phi_final[-1, :, :], 0.06)
    phi_final[:, 0, :] = np.maximum(phi_final[:, 0, :], 0.06); phi_final[:, -1, :] = np.maximum(phi_final[:, -1, :], 0.06)
    phi_final[:, :, 0] = np.maximum(phi_final[:, :, 0], 0.06); phi_final[:, :, -1] = np.maximum(phi_final[:, :, -1], 0.06)
    if float(np.min(phi_final)) >= -1e-4:
        return None

    ok_open, max_open_m, open_ratio, _ = verify_no_huge_openings(phi_final, d_skin, wall_t, xs, ys, zs, 0.66, 0.26, min(2, len(portals)))
    if not ok_open:
        return None

    spacing = (float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0]))
    verts, faces, _, _ = marching_cubes(phi_final, level=0.0, spacing=spacing)
    mesh = trimesh.Trimesh(vertices=verts + np.array([xmin, ymin, zmin]), faces=faces, process=True)
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        comps.sort(key=lambda c: -len(c.faces))
        mesh = trimesh.util.concatenate([c for c in comps if len(c.faces) >= max(300, int(len(comps[0].faces) * 0.12))])

    v_mc_raw = np.asarray(mesh.vertices, dtype=np.float64).copy()
    vn_mc = np.asarray(mesh.vertex_normals, dtype=np.float64)
    to_c = np.array([0.0, 0.0, cz])[None, :] - v_mc_raw
    to_c /= np.maximum(np.linalg.norm(to_c, axis=1, keepdims=True), 1e-6)
    is_int_mc = np.sum(vn_mc * to_c, axis=1) > 0.25
    trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.295, iterations=3)
    if np.any(is_int_mc):
        v_sm = np.asarray(mesh.vertices, dtype=np.float64)
        v_sm[is_int_mc] = 0.70 * v_mc_raw[is_int_mc] + 0.30 * v_sm[is_int_mc]
        mesh.vertices = v_sm
    mesh.fix_normals()

    if cfg.enable_micro_details:
        ex_plan = _build_exotic_detail_plan(mesh, guide, portals, wall_t, rng)
        mesh, detail_stats = apply_micro_details_to_mesh(mesh, ex_plan, portals, int(rng.integers(0, 2**31 - 1)), detail_strength=cfg.detail_strength, subdivide_rounds=1, target_edge_m=0.015, max_faces=76000)
    else:
        detail_stats = compute_surface_detail_audit(mesh, None, 0)

    return WorkpieceBuildResult(
        mesh=mesh, portals=portals, corner_zones=corner_zones, guide=guide,
        workpiece_source="procedural_v6", max_opening_m=float(max_open_m),
        open_area_ratio=float(open_ratio), detail_audit=detail_stats,
    )
