"""
MP3D-Synth v6.0 封闭多腔工业大件拓扑插件（`industrial_csg`，支持 small / medium / large 多尺度）。

零旧版遗留（彻底剥离直角箱体 legacy 与冗余凸包），统一注册至 `@register_workpiece("industrial_csg")`。
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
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
    sample_circular_arc_segments,
    sample_rect_perimeter_segments,
)
from .registry import GuideWorkspace, WorkpieceBuildResult, register_workpiece


def _add_industrial_interior_corners(
    corners: List[InteriorCornerZone], hx: float, hy: float, z_bot: float, z_top: float,
    wt: float, bay_xs: np.ndarray, hy_top: Optional[float] = None,
) -> None:
    y_in = hy - wt
    y_t_in = (hy_top - wt) if hy_top is not None else y_in
    z_fl, z_rf = z_bot + wt, z_top - wt
    for side in (-1.0, 1.0):
        stag = "right" if side > 0 else "left"
        for bi in range(len(bay_xs) - 1):
            x0, x1 = float(bay_xs[bi] + wt + 0.04), float(bay_xs[bi + 1] - wt - 0.04)
            if x1 - x0 < 0.24:
                continue
            bis_L = np.array([0.55, -side * 0.65, -0.52]); bis_L /= np.linalg.norm(bis_L)
            corners.extend([
                InteriorCornerZone(f"ind_{stag}_bay{bi}_top", [x0, float(side * y_t_in), float(z_rf)], [x1, float(side * y_t_in), float(z_rf)], [0.0, float(-side * 0.707), -0.707], [0.0, float(-side), 0.0], [0.0, 0.0, -1.0], [0.0, float(side), 0.0], True, True),
                InteriorCornerZone(f"ind_{stag}_bay{bi}_bot", [x0, float(side * y_in), float(z_fl)], [x1, float(side * y_in), float(z_fl)], [0.0, float(-side * 0.707), 0.707], [0.0, float(-side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, True),
                InteriorCornerZone(f"ind_{stag}_bay{bi}_L", [x0, float(side * y_t_in * 0.40), float(z_rf)], [x0, float(side * y_in), float(0.5 * (z_fl + z_rf))], bis_L.tolist(), [1.0, 0.0, 0.0], [0.0, float(-side), 0.0], [0.0, float(side), 0.0], True, True, [x0, float(side * y_t_in), float(z_rf)]),
            ])
            if x1 - x0 >= 0.60:
                corners.append(InteriorCornerZone(f"ind_{stag}_bay{bi}_rail", [x0, float(side * y_in), float(z_fl)], [x1, float(side * y_in), float(z_fl)], [0.0, float(-side * 0.707), 0.707], [0.0, float(-side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, False))
        corners.extend([
            InteriorCornerZone(f"ind_{stag}_center_floor", [float(-hx * 0.72), float(side * 0.16), float(z_fl)], [float(hx * 0.72), float(side * 0.16), float(z_fl)], [0.0, float(-side * 0.30), 0.954], [0.0, float(-side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], True, False),
            InteriorCornerZone(f"ind_{stag}_ext_shoulder", [float(-hx + 0.25), float(side * (hy_top if hy_top is not None else hy)), float(z_top)], [float(hx - 0.25), float(side * (hy_top if hy_top is not None else hy)), float(z_top)], [0.0, float(side * 0.707), 0.707], [0.0, float(side), 0.0], [0.0, 0.0, 1.0], [0.0, float(side), 0.0], False, False),
        ])


@register_workpiece("industrial_csg")
def build_industrial_workpiece(
    guide: GuideWorkspace,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
) -> Optional[WorkpieceBuildResult]:
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    z_bot, z_top = max(0.36, cz - hz), cz + hz
    h_total = z_top - z_bot
    wt = float(rng.uniform(0.072, 0.088))
    subtype = guide.topology_subtype

    inner_min = [float(-hx + wt + 0.04), float(-hy + wt + 0.04), float(z_bot + wt + 0.04)]
    inner_max = [float(hx - wt - 0.04), float(hy - wt - 0.04), float(z_top - wt - 0.04)]
    collar_pad = 0.20 if subtype == "flanged_pressure_hull" else 0.14

    sculptor = C2VoxelSculptor(
        bbox_min=np.array([-hx - 0.14, -hy * 1.12 - collar_pad, 0.0]),
        bbox_max=np.array([hx + 0.14, hy * 1.12 + collar_pad, z_top + 0.14]),
        voxel_size=(0.040 if 2.0 * hx >= 4.6 else 0.036),
        max_voxels=(660_000 if 2.0 * hx >= 4.6 else 500_000),
    )

    portals: List[PortalSpec] = []
    corners: List[InteriorCornerZone] = []
    pid = 0
    hy_top_eff: Optional[float] = None

    for sx in (-hx * 0.70, hx * 0.70):
        for sy in (-hy * 0.72, hy * 0.72):
            sculptor.add_round_box(np.array([sx - 0.105, sy - 0.105, 0.0]), np.array([sx + 0.105, sy + 0.105, z_bot + 0.04]), r_edge=0.024, k_smooth=0.036)

    if subtype == "fuselage_bulkhead":
        hy_top = hy * 0.76
        hy_top_eff = hy_top
        z_sh = z_bot + h_total * 0.74
        sculptor.add_round_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]), 0.022, 0.034)
        sculptor.add_round_box(np.array([-hx, -hy_top, z_top - wt]), np.array([hx, hy_top, z_top]), 0.022, 0.034)
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            sculptor.add_round_box(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_sh]), 0.022, 0.034)
            p_lo, p_hi = np.array([0.0, side * (hy - 0.5 * wt), z_sh]), np.array([0.0, side * (hy_top - 0.5 * wt), z_top - 0.5 * wt])
            v_sl = p_hi - p_lo; sl_len = float(np.linalg.norm(v_sl)); v_sl /= max(1e-6, sl_len)
            u_sl = np.array([1.0, 0.0, 0.0]); n_sl = np.cross(u_sl, v_sl); n_sl /= max(1e-6, float(np.linalg.norm(n_sl)))
            sculptor.add_oriented_round_box(0.5 * (p_lo + p_hi), u_sl, v_sl, n_sl, hx, 0.5 * sl_len + 0.02, 0.5 * wt, 0.020, 0.036)

        n_bays = 2 if 2.0 * hx < 3.1 else (int(rng.choice([3, 4], p=[0.40, 0.60])) if 2.0 * hx >= 4.6 else int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30])))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)
        for idx_f, xf in enumerate(bay_xs):
            xp = float(xf + (0.5 * wt if idx_f == 0 else (-0.5 * wt if idx_f == len(bay_xs) - 1 else 0.0)))
            sculptor.add_round_box(np.array([xp - 0.5 * wt, -(hy - 0.03), z_bot + 0.02]), np.array([xp + 0.5 * wt, (hy - 0.03), z_top - 0.02]), 0.018, 0.034)
            r_bulk = float(np.clip(min(hy * 0.44, h_total * 0.26), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(np.array([xp, 0.0, 0.5 * (z_bot + z_top)]), np.array([1.0, 0.0, 0.0]), r_bulk, wt + 0.08, wt + 0.08, 0.022)
            if idx_f in (0, len(bay_xs) - 1):
                portals.append(PortalSpec(pid, f"fuselage_end_{idx_f}", "circle", [xp, 0.0, float(0.5 * (z_bot + z_top))], [-1.0 if idx_f == 0 else 1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_bulk), float(2.0 * r_bulk), wt, float(bay_xs[1] - bay_xs[0]), inner_min, inner_max))
                pid += 1

        top_w, top_h = float(rng.uniform(0.46, 0.55)), float(rng.uniform(0.46, 0.55))
        sculptor.subtract_rrect_tunnel(np.array([0.0, 0.0, z_top - 0.5 * wt]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.5 * top_w, 0.5 * top_h, 0.065, wt + 0.08, wt + 0.08, 0.022)
        portals.append(PortalSpec(pid, "fuselage_top_hatch", "rect", [0.0, 0.0, float(z_top - 0.5 * wt)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], top_w, top_h, wt, float(h_total * 0.80), inner_min, inner_max))
        pid += 1
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi in range(n_bays):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx, bcz = 0.5 * (bx0 + bx1), 0.5 * (z_bot + wt + z_sh)
                r_hole = float(np.clip(min(max(0.20, 0.5 * (bx1 - bx0) - 0.060), (z_sh - z_bot - wt) * 0.34), 0.22, 0.295))
                sculptor.subtract_cylinder_tunnel(np.array([bcx, y_wall, bcz]), np.array([0.0, side, 0.0]), r_hole, wt + 0.08, wt + 0.08, 0.022)
                portals.append(PortalSpec(pid, f"fuselage_{'r' if side > 0 else 'l'}_porthole_{bi}", "circle", [bcx, float(y_wall), float(bcz)], [0.0, float(side), 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_hole), float(2.0 * r_hole), wt, float(hy * 1.75), [bx0 + wt, inner_min[1], inner_min[2]], [bx1 - wt, inner_max[1], inner_max[2]]))
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs, hy_top=hy_top)

    elif subtype == "multi_chamber_vault":
        n_bays = 2 if 2.0 * hx < 3.1 else (int(rng.choice([3, 4], p=[0.35, 0.65])) if 2.0 * hx >= 4.6 else int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25])))
        bay_xs = np.linspace(-hx, hx, n_bays + 1)
        wall_gap_v = float(rng.choice([0.12, 0.16, 0.22, 0.28, 0.34]))
        sculptor.add_round_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]), 0.022, 0.034)
        sculptor.add_round_box(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top]), 0.022, 0.034)
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            sculptor.add_round_box(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]), 0.022, 0.034)

        for idx_w, xw in enumerate(bay_xs):
            xp = float(xw + (0.5 * wt if idx_w == 0 else (-0.5 * wt if idx_w == len(bay_xs) - 1 else 0.0)))
            sculptor.add_round_box(np.array([xp - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([xp + 0.5 * wt, hy - 0.02, z_top - 0.02]), 0.022, 0.034)
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(np.array([xp, 0.0, cz]), np.array([1.0, 0.0, 0.0]), r_h, wt + 0.08, wt + 0.08, 0.022)
            if idx_w in (0, len(bay_xs) - 1):
                portals.append(PortalSpec(pid, f"vault_end_{idx_w}", "circle", [xp, 0.0, float(cz)], [-1.0 if idx_w == 0 else 1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_h), float(2.0 * r_h), wt, float(bay_xs[1] - bay_xs[0]), inner_min, inner_max))
                pid += 1

        for bi in sorted(rng.choice(n_bays, size=int(rng.integers(1, min(3, n_bays) + 1)), replace=False).tolist()):
            bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
            bcx, tw, th = 0.5 * (bx0 + bx1), float(np.clip((bx1 - bx0) * 0.52, 0.44, 0.55)), float(np.clip(2.0 * hy * 0.36, 0.44, 0.55))
            sculptor.subtract_rrect_tunnel(np.array([bcx, 0.0, z_top - 0.5 * wt]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.5 * tw, 0.5 * th, 0.065, wt + 0.08, wt + 0.08, 0.022)
            portals.append(PortalSpec(pid, f"vault_top_{bi}", "rect", [bcx, 0.0, float(z_top - 0.5 * wt)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], tw, th, wt, float(h_total * 0.80), [bx0 + wt, inner_min[1], inner_min[2]], [bx1 - wt, inner_max[1], inner_max[2]]))
            pid += 1

        n_sw = int(rng.choice([2, 3, 4], p=[0.35, 0.40, 0.25]))
        ww = float(min(0.58, max(0.44, (2.0 * hx - 0.32 - (n_sw - 1) * wall_gap_v) / n_sw)))
        x0_w = -0.5 * (n_sw * ww + (n_sw - 1) * wall_gap_v) + 0.5 * ww
        win_cxs = [x0_w + k * (ww + wall_gap_v) for k in range(n_sw)]
        for side in (-1.0, 1.0):
            y_wall = side * (hy - 0.5 * wt)
            for bi, bcx in enumerate(win_cxs):
                wh, vz = float(np.clip(h_total * 0.46, 0.48, 0.58)), cz + float(rng.uniform(-0.07, 0.07))
                sculptor.subtract_rrect_tunnel(np.array([bcx, y_wall, vz]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, side, 0.0]), 0.5 * ww, 0.5 * wh, 0.068, wt + 0.08, wt + 0.08, 0.022)
                portals.append(PortalSpec(pid, f"vault_{'r' if side > 0 else 'l'}_win_{bi}", "rect", [bcx, float(y_wall), float(vz)], [0.0, float(side), 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], ww, wh, wt, float(hy * 1.75), inner_min, inner_max))
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    elif subtype == "flanged_pressure_hull":
        sculptor.add_round_box(np.array([-hx, -hy, z_bot]), np.array([hx, hy, z_bot + wt]), 0.022, 0.034)
        sculptor.add_round_box(np.array([-hx, -hy, z_top - wt]), np.array([hx, hy, z_top]), 0.022, 0.034)
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            sculptor.add_round_box(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]), 0.022, 0.034)
        bay_xs = np.array([-hx, 0.0, hx], dtype=np.float64)
        for idx_e, xe in enumerate([-hx + 0.5 * wt, 0.0, hx - 0.5 * wt]):
            sculptor.add_round_box(np.array([float(xe) - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([float(xe) + 0.5 * wt, hy - 0.02, z_top - 0.02]), 0.022, 0.034)
            r_h = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(np.array([float(xe), 0.0, cz]), np.array([1.0, 0.0, 0.0]), r_h, wt + 0.08, wt + 0.08, 0.022)
            if idx_e in (0, 2):
                portals.append(PortalSpec(pid, f"hull_end_{idx_e}", "circle", [float(xe), 0.0, float(cz)], [-1.0 if idx_e == 0 else 1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_h), float(2.0 * r_h), wt, float(hx * 0.95), inner_min, inner_max))
                pid += 1
        collar_len = float(rng.uniform(0.08, 0.13))
        n_noz = int(rng.choice([2, 3], p=[0.60, 0.40]))
        gap_noz = float(rng.choice([0.16, 0.22, 0.28, 0.34]))
        nw = float(min(0.56, max(0.44, (2.0 * hx - 0.45 - (n_noz - 1) * gap_noz) / n_noz)))
        xs_noz = [-0.5 * (n_noz * nw + (n_noz - 1) * gap_noz) + 0.5 * nw + k * (nw + gap_noz) for k in range(n_noz)]
        ft = 0.068
        for side in (-1.0, 1.0):
            y_wall, y_in_c, y_out = side * (hy - 0.5 * wt), side * (hy - wt * 0.4), side * (hy + collar_len)
            y0, y1 = min(y_in_c, y_out), max(y_in_c, y_out)
            for ni, xn in enumerate(xs_noz):
                nh, zc = float(rng.uniform(0.50, 0.58)), cz + float(rng.uniform(-0.06, 0.06))
                sculptor.add_round_box(np.array([xn - 0.5 * nw - ft, y0, zc - 0.5 * nh - ft]), np.array([xn + 0.5 * nw + ft, y1, zc + 0.5 * nh + ft]), 0.036, 0.040)
                sculptor.subtract_rrect_tunnel(np.array([xn, 0.5 * (y_wall + y_out), zc]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, side, 0.0]), 0.5 * nw, 0.5 * nh, 0.068, 0.5 * (wt + collar_len) + 0.10, 0.5 * (wt + collar_len) + 0.10, 0.022)
                portals.append(PortalSpec(pid, f"hull_nozzle_{'r' if side > 0 else 'l'}_{ni}", "rect", [float(xn), float(0.5 * (y_wall + y_out)), float(zc)], [0.0, float(side), 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], nw, nh, float(wt + collar_len), float(hy * 1.75 + collar_len), inner_min, inner_max))
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    else:
        sculptor.add_round_box(np.array([-hx, -hy * 1.08, z_bot]), np.array([hx, hy * 1.08, z_bot + wt]), 0.022, 0.034)
        sculptor.add_round_box(np.array([-hx, -hy * 1.08, z_top - wt]), np.array([hx, hy * 1.08, z_top]), 0.022, 0.034)
        for side in (-1.0, 1.0):
            y0, y1 = min(side * (hy - wt), side * hy), max(side * (hy - wt), side * hy)
            sculptor.add_round_box(np.array([-hx, y0, z_bot]), np.array([hx, y1, z_top]), 0.022, 0.034)
        bay_xs = np.linspace(-hx, hx, 4)
        for idx_r, xr in enumerate([-hx + 0.5 * wt, bay_xs[1], bay_xs[2], hx - 0.5 * wt]):
            sculptor.add_round_box(np.array([float(xr) - 0.5 * wt, -hy + 0.02, z_bot + 0.02]), np.array([float(xr) + 0.5 * wt, hy - 0.02, z_top - 0.02]), 0.022, 0.034)
            r_rib = float(np.clip(min(hy * 0.44, h_total * 0.25), 0.23, 0.275))
            sculptor.subtract_cylinder_tunnel(np.array([float(xr), 0.0, cz]), np.array([1.0, 0.0, 0.0]), r_rib, wt + 0.08, wt + 0.08, 0.022)
            if idx_r in (0, 3):
                portals.append(PortalSpec(pid, f"girder_end_{idx_r}", "circle", [float(xr), 0.0, float(cz)], [-1.0 if idx_r == 0 else 1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_rib), float(2.0 * r_rib), wt, float(bay_xs[1] - bay_xs[0]), inner_min, inner_max))
                pid += 1
        for xi_i, xc in enumerate([-hx * 0.66, hx * 0.66]):
            r_top = float(np.clip(hy * 0.34, 0.25, 0.285))
            sculptor.subtract_cylinder_tunnel(np.array([xc, 0.0, z_top - 0.5 * wt]), np.array([0.0, 0.0, 1.0]), r_top, wt + 0.08, wt + 0.08, 0.022)
            portals.append(PortalSpec(pid, f"girder_deck_{xi_i}", "circle", [float(xc), 0.0, float(z_top - 0.5 * wt)], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], float(2.0 * r_top), float(2.0 * r_top), wt, float(h_total * 0.80), inner_min, inner_max))
            pid += 1
        for side in (-1.0, 1.0):
            y_web = side * (hy - 0.5 * wt)
            for bi in range(3):
                bx0, bx1 = float(bay_xs[bi]), float(bay_xs[bi + 1])
                bcx, r_web = 0.5 * (bx0 + bx1), float(np.clip(min(bx1 - bx0, h_total - 2.0 * wt) * 0.31, 0.275, 0.295))
                sculptor.subtract_cylinder_tunnel(np.array([bcx, y_web, cz]), np.array([0.0, side, 0.0]), r_web, wt + 0.08, wt + 0.08, 0.022)
                portals.append(PortalSpec(pid, f"girder_{'r' if side > 0 else 'l'}_web_{bi}", "circle", [bcx, float(y_web), float(cz)], [0.0, float(side), 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], float(2.0 * r_web), float(2.0 * r_web), wt, float(hy * 1.75), [bx0 + wt, inner_min[1], inner_min[2]], [bx1 - wt, inner_max[1], inner_max[2]]))
                pid += 1
        _add_industrial_interior_corners(corners, hx, hy, z_bot, z_top, wt, bay_xs)

    for side in (-1.0, 1.0):
        for bi in range(len(bay_xs) - 1):
            xm = 0.5 * float(bay_xs[bi] + bay_xs[bi + 1])
            sculptor.add_capsule(np.array([xm, side * (hy - wt - 0.02), z_bot + wt + 0.12]), np.array([xm, side * (hy - wt - 0.22), z_bot + wt + 0.01]), 0.036, 0.012)
            sculptor.add_capsule(np.array([xm, side * ((hy_top_eff if hy_top_eff else hy) - wt - 0.02), z_top - wt - 0.12]), np.array([xm, side * ((hy_top_eff if hy_top_eff else hy) - wt - 0.20), z_top - wt - 0.01]), 0.032, 0.012)

    base_mesh = sculptor.extract_mesh(keep_min_ratio=0.02)
    if len(base_mesh.faces) < 200:
        return None

    crown = MacroCrowningWarp(
        hx=hx, hy=hy, z_floor=z_bot, z_top=z_top,
        roof_crown_z=float(rng.uniform(0.016, 0.028)), side_barrel_y=float(rng.uniform(0.012, 0.022)),
        nose_taper_y=float(rng.uniform(0.012, 0.024)), hood_drop_z=0.0, asymmetric_twist_y=float(rng.uniform(0.004, 0.008)),
    )
    base_mesh.vertices = crown.warp_points(np.asarray(base_mesh.vertices, dtype=np.float64))
    base_mesh.fix_normals()
    portals = crown.warp_portals(portals)
    corners = crown.warp_corner_zones(corners)

    hemming_beads: List[HemmingBeadSpec] = []
    stamped_channels: List[StampedChannelSpec] = []
    boss_dimples: List[OrganicBossDimpleSpec] = []
    sharp_creases: List[SharpInteriorCreaseSpec] = []

    for p in portals:
        pc, pu, pv, pn = np.asarray(p.center), np.asarray(p.tangent_u), np.asarray(p.tangent_v), np.asarray(p.entry_normal)
        segs = (
            sample_circular_arc_segments(pc, pu, pv, 0.5 * p.width + 0.044, 2, 2.18, float(rng.uniform(0.2, 0.9)), 16)
            if p.shape == "circle"
            else sample_rect_perimeter_segments(pc, pu, pv, 0.5 * p.width, 0.5 * p.height, 0.044, 0.058, 14)
        )
        for si, seg_pts in enumerate(segs):
            hemming_beads.append(HemmingBeadSpec(f"ind_hem_{p.name}_{si}", seg_pts, pn, float(rng.uniform(0.013, 0.018)), float(rng.uniform(0.032, 0.042)), float(rng.uniform(0.011, 0.016)), float(rng.uniform(0.040, 0.052)), 0.062, 0.010))

    z_fl = z_bot + wt
    hy_r = hy_top_eff if hy_top_eff is not None else hy
    for side in (-1.0, 1.0):
        stag = "r" if side > 0 else "l"
        p0_r, p1_r = crown.warp_points(np.array([[-hx + 0.24, side * hy * 0.44, z_fl], [hx - 0.24, side * hy * 0.44, z_fl]]))
        stamped_channels.append(StampedChannelSpec(f"ind_floor_trough_{stag}", make_line_polyline(p0_r, p1_r, 24), np.array([0.0, 0.0, 1.0]), -float(rng.uniform(0.018, 0.025)), float(rng.uniform(0.005, 0.008)), 0.072, 0.120, 0.014, True))
        for z_off, amp_s, tz in [(-h_total * 0.30, 0.016, "lo"), (h_total * 0.28, -0.015, "hi")]:
            zs_l = cz + z_off
            if z_bot + 0.12 < zs_l < z_top - 0.14:
                xs_l = np.linspace(-hx * 0.84, hx * 0.84, 24)
                stamped_channels.append(StampedChannelSpec(f"ind_swage_{stag}_{tz}", crown.warp_points(np.column_stack([xs_l, np.full_like(xs_l, side * hy), np.full_like(xs_l, zs_l)])), np.array([0.0, side, 0.0]), amp_s, -0.30 * amp_s, 0.062, 0.14, 0.013))
        for bx in np.linspace(-hx * 0.72, hx * 0.72, 3):
            for bz in (z_bot + 0.22, z_top - 0.22):
                c_b = crown.warp_points(np.array([[float(bx), side * hy, float(bz)]]))[0]
                if not any(np.linalg.norm(c_b - np.asarray(p.center)) < 0.36 for p in portals):
                    boss_dimples.append(OrganicBossDimpleSpec(f"ind_boss_{stag}_{bx:.2f}_{bz:.2f}", c_b, np.array([0.0, side, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), float(rng.uniform(0.09, 0.13)), float(rng.uniform(0.075, 0.105)), float(rng.uniform(0.013, 0.019)), float(rng.uniform(0.009, 0.013)), 0.040, (float(rng.uniform(-0.014, 0.014)), float(rng.uniform(-0.012, 0.012))), 0.015))
        for z_pos, nz_s, y_w, tag_v in [(z_fl, 0.707, hy - wt - 0.03, "floor"), (z_top - wt, -0.707, hy_r - wt - 0.03, "ceil")]:
            p0_v, p1_v = crown.warp_points(np.array([[-hx + wt + 0.08, side * y_w, z_pos], [hx - wt - 0.08, side * y_w, z_pos]]))
            sharp_creases.append(SharpInteriorCreaseSpec(f"ind_sharp_{tag_v}_v_{stag}", make_line_polyline(p0_v, p1_v, 24), np.array([0.0, -side * 0.707, nz_s]), 0.020, 0.032, 0.005, 0.065, 0.010, 0.018))

    for x_rib in np.linspace(-hx * 0.68, hx * 0.68, 4):
        p0_t, p1_t = crown.warp_points(np.array([[float(x_rib), -hy_r * 0.54, z_top], [float(x_rib), hy_r * 0.54, z_top]]))
        stamped_channels.append(StampedChannelSpec(f"ind_deck_rib_{x_rib:.2f}", make_line_polyline(p0_t, p1_t, 16), np.array([0.0, 0.0, 1.0]), float(rng.uniform(0.012, 0.018)), -0.004, 0.056, 0.095, 0.011))
    for x_end in (-hx, hx):
        ns = -1.0 if x_end < 0 else 1.0
        for sy in (-hy * 0.56, hy * 0.56):
            boss_dimples.append(OrganicBossDimpleSpec(f"ind_end_boss_{ns:+.0f}_{sy:+.2f}", crown.warp_points(np.array([[x_end, sy, cz + 0.18]]))[0], np.array([ns, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.11, 0.095, 0.016, 0.011, 0.042, (0.0, 0.0), 0.014))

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
        undulation=UndulationSpec(int(rng.integers(0, 2**31 - 1)), float(rng.uniform(0.0048, 0.0080)), (0.40, 0.25, 0.16), 0.055),
        interior_corrugation=HighFreqInteriorCorrugationSpec(int(rng.integers(0, 2**31 - 1)), np.array([0.0, 0.0, cz]), float(rng.uniform(0.010, 0.014)), (0.125, 0.085, 0.062), 0.058),
        wall_thickness_m=wt,
    )
    mesh, detail_stats = apply_micro_details_to_mesh(base_mesh, plan, portals, int(rng.integers(0, 2**31 - 1)), detail_strength=cfg.detail_strength, subdivide_rounds=1, target_edge_m=0.018, max_faces=74000)
    return WorkpieceBuildResult(
        mesh=mesh, portals=portals, corner_zones=corners, guide=guide,
        workpiece_source="procedural_v6", max_opening_m=float(max((max(p.width, p.height) for p in portals), default=0.0)),
        open_area_ratio=0.14, detail_audit=detail_stats,
    )
