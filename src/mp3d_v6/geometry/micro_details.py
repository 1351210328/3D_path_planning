"""
MP3D-Synth v6.0 多尺度 C2 工艺微细节 + 内腔高频锐角微雕几何引擎（Zero-Legacy）。

完整涵盖：
- 严格 C2 数学算子（`smin_c2` / `smax_c2` / `wendland_c2` / `smoothstep_c2` / `DomainWarper3D`）；
- Stage 1：AABB 剪枝加速解析 C2 隐式体素雕塑器 `C2VoxelSculptor` + `MacroCrowningWarp`；
- Stage 2：红绿协调无裂缝局部细节区自适应细分 + F1–F8 制造工艺微细节 + 雅可比防自交限幅法向位移与保锐抛光；
- 表面工艺微细节与内外锐角占比定量审计 `compute_surface_detail_audit`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from ..core.schema import InteriorCornerZone, PortalSpec


def smin_c2(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.032) -> np.ndarray:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    k_eff = max(float(k), 1e-6)
    h = np.maximum(0.0, 1.0 - np.abs(a_arr - b_arr) / k_eff)
    return np.minimum(a_arr, b_arr) - (k_eff / 6.0) * (h * h * h)


def smax_c2(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.024) -> np.ndarray:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    k_eff = max(float(k), 1e-6)
    h = np.maximum(0.0, 1.0 - np.abs(a_arr - b_arr) / k_eff)
    return np.maximum(a_arr, b_arr) + (k_eff / 6.0) * (h * h * h)


def wendland_c2(r: np.ndarray | float) -> np.ndarray:
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    u = np.maximum(0.0, 1.0 - r_arr)
    u2 = u * u
    return (u2 * u2) * (4.0 * r_arr + 1.0)


def smoothstep_c2(x: np.ndarray | float, edge0: float = 0.0, edge1: float = 1.0) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-9:
        return np.where(x_arr >= edge1, 1.0, 0.0)
    t = np.clip((x_arr - edge0) / denom, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def stamped_trough_profile_c2(
    r: np.ndarray | float,
    amp_m: float,
    shoulder_amp_m: float = 0.0,
    inner_ratio: float = 0.66,
) -> np.ndarray:
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    ir = float(np.clip(inner_ratio, 0.45, 0.72))
    r_sh = float(np.clip(ir + 0.06, 0.56, 0.78))
    return float(amp_m) * wendland_c2(r_arr / ir) + float(shoulder_amp_m) * wendland_c2(np.abs(r_arr - r_sh) / max(1.0 - r_sh, 0.14))


def sharp_v_crease_profile(
    r: np.ndarray | float,
    depth_m: float = 0.020,
    shoulder_amp_m: float = 0.005,
    eps: float = 0.018,
) -> np.ndarray:
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    e = max(float(eps), 1e-4)
    v_tip = np.maximum(0.0, 1.0 - np.sqrt(r_arr * r_arr + e * e) / float(np.sqrt(1.0 + e * e)))
    outer_env = smoothstep_c2(1.0 - r_arr, 0.0, 0.34)
    w_sh = wendland_c2(np.abs(r_arr - 0.78) / 0.22)
    return -float(depth_m) * (v_tip * outer_env) + float(shoulder_amp_m) * w_sh


class DomainWarper3D:
    """确定性 C∞ 三维多谐波域扭曲器。"""

    def __init__(self, seed: int, freq_range: Tuple[float, float] = (3.2, 8.8), n_modes: int = 6) -> None:
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        dirs = rng.normal(size=(n_modes, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
        freqs = rng.uniform(freq_range[0], freq_range[1], size=(n_modes, 1))
        self.k_vecs = (dirs * freqs).astype(np.float64)
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_modes,)).astype(np.float64)
        amps = rng.normal(size=(n_modes, 3))
        amps /= np.maximum(np.linalg.norm(amps, axis=1, keepdims=True), 1e-8)
        self.a_vecs = (amps / np.sqrt(float(n_modes))).astype(np.float64)

    def warp(self, pts: np.ndarray, amp_m: float) -> np.ndarray:
        if amp_m <= 1e-7 or len(pts) == 0:
            return pts
        p = np.asarray(pts, dtype=np.float64)
        return p + float(amp_m) * (np.sin(p @ self.k_vecs.T + self.phases[None, :]) @ self.a_vecs)

    def scalar_modulation(self, pts: np.ndarray, scale: float = 0.16) -> np.ndarray:
        if scale <= 1e-7 or len(pts) == 0:
            return np.ones(len(pts), dtype=np.float64)
        p = np.asarray(pts, dtype=np.float64)
        return 1.0 + float(scale) * np.mean(np.sin(p @ self.k_vecs[:3].T + self.phases[None, :3]), axis=1)


def sdf_round_box(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, r_edge: float = 0.018) -> np.ndarray:
    b0, b1 = np.asarray(bmin, dtype=np.float64), np.asarray(bmax, dtype=np.float64)
    c, h = 0.5 * (b0 + b1), np.maximum(0.5 * (b1 - b0), 1e-4)
    r = float(min(r_edge, 0.45 * float(np.min(h))))
    qx, qy, qz = np.abs(X - c[0]) - (h[0] - r), np.abs(Y - c[1]) - (h[1] - r), np.abs(Z - c[2]) - (h[2] - r)
    return np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2) + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0) - r


def sdf_oriented_round_box(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, center: np.ndarray,
    u_axis: np.ndarray, v_axis: np.ndarray, n_axis: np.ndarray,
    half_u: float, half_v: float, half_n: float, r_edge: float = 0.016,
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    ua, va, na = np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64), np.asarray(n_axis, dtype=np.float64)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    lu = dx * ua[0] + dy * ua[1] + dz * ua[2]
    lv = dx * va[0] + dy * va[1] + dz * va[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]
    r = float(min(r_edge, 0.45 * min(half_u, half_v, half_n)))
    qu, qv, qn = np.abs(lu) - (half_u - r), np.abs(lv) - (half_v - r), np.abs(ln) - (half_n - r)
    return np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2 + np.maximum(qn, 0.0) ** 2) + np.minimum(np.maximum(qu, np.maximum(qv, qn)), 0.0) - r


def sdf_capsule(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius: float) -> np.ndarray:
    a, b = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    ab = b - a
    ab2 = max(1e-9, float(np.dot(ab, ab)))
    wx, wy, wz = X - a[0], Y - a[1], Z - a[2]
    t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
    return np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2) - float(radius)


def sdf_rrect_tunnel(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, center: np.ndarray,
    u_axis: np.ndarray, v_axis: np.ndarray, n_axis: np.ndarray,
    half_u: float, half_v: float, r_corner: float, depth_pos: float, depth_neg: float,
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    ua, va, na = np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64), np.asarray(n_axis, dtype=np.float64)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    lu = dx * ua[0] + dy * ua[1] + dz * ua[2]
    lv = dx * va[0] + dy * va[1] + dz * va[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]
    rc = float(min(r_corner, 0.48 * min(half_u, half_v)))
    qu, qv = np.abs(lu) - (half_u - rc), np.abs(lv) - (half_v - rc)
    d_2d = np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2) + np.minimum(np.maximum(qu, qv), 0.0) - rc
    d_n = np.abs(ln - 0.5 * (depth_pos - depth_neg)) - 0.5 * (depth_pos + depth_neg)
    return np.maximum(d_2d, d_n)


def sdf_cylinder_tunnel(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, center: np.ndarray, n_axis: np.ndarray,
    radius: float, depth_pos: float, depth_neg: float,
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    na = na / max(1e-8, float(np.linalg.norm(na)))
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]
    d_rad = np.sqrt((dx - ln * na[0]) ** 2 + (dy - ln * na[1]) ** 2 + (dz - ln * na[2]) ** 2) - float(radius)
    d_n = np.abs(ln - 0.5 * (depth_pos - depth_neg)) - 0.5 * (depth_pos + depth_neg)
    return np.maximum(d_rad, d_n)


def sdf_ellipsoid_dome(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, center: np.ndarray, radii: Tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    rx, ry, rz = [max(0.02, float(v)) for v in radii]
    px, py, pz = (X - c[0]) / rx, (Y - c[1]) / ry, (Z - c[2]) / rz
    k0 = np.sqrt(px * px + py * py + pz * pz)
    k1 = np.sqrt((px / rx) ** 2 + (py / ry) ** 2 + (pz / rz) ** 2)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(rx, ry, rz))


class C2VoxelSculptor:
    """AABB 局部剪枝加速的 Stage 1 统一 C2 隐式体素雕塑场。"""

    def __init__(self, bbox_min: np.ndarray, bbox_max: np.ndarray, voxel_size: float = 0.022, max_voxels: int = 1_650_000) -> None:
        bmin, bmax = np.asarray(bbox_min, dtype=np.float64), np.asarray(bbox_max, dtype=np.float64)
        span = np.maximum(bmax - bmin, 0.20)
        h = float(voxel_size)
        est = np.prod(np.ceil(span / h) + 1)
        if est > max_voxels:
            h *= float((est / max_voxels) ** (1.0 / 3.0))
        self.nx = max(24, int(np.ceil(span[0] / h)) + 1)
        self.ny = max(24, int(np.ceil(span[1] / h)) + 1)
        self.nz = max(24, int(np.ceil(span[2] / h)) + 1)
        self.xs = np.linspace(bmin[0], bmax[0], self.nx, dtype=np.float64)
        self.ys = np.linspace(bmin[1], bmax[1], self.ny, dtype=np.float64)
        self.zs = np.linspace(bmin[2], bmax[2], self.nz, dtype=np.float64)
        self.spacing = (float(self.xs[1] - self.xs[0]), float(self.ys[1] - self.ys[0]), float(self.zs[1] - self.zs[0]))
        self.origin = np.array([self.xs[0], self.ys[0], self.zs[0]], dtype=np.float64)
        self.phi = np.full((self.nx, self.ny, self.nz), 1.0, dtype=np.float32)

    def _slice_for_aabb(self, bmin: np.ndarray, bmax: np.ndarray, pad: float):
        b0, b1 = np.asarray(bmin, dtype=np.float64) - float(pad), np.asarray(bmax, dtype=np.float64) + float(pad)
        ix0, ix1 = max(0, int(np.searchsorted(self.xs, b0[0], side="left")) - 1), min(self.nx, int(np.searchsorted(self.xs, b1[0], side="right")) + 1)
        iy0, iy1 = max(0, int(np.searchsorted(self.ys, b0[1], side="left")) - 1), min(self.ny, int(np.searchsorted(self.ys, b1[1], side="right")) + 1)
        iz0, iz1 = max(0, int(np.searchsorted(self.zs, b0[2], side="left")) - 1), min(self.nz, int(np.searchsorted(self.zs, b1[2], side="right")) + 1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            return None
        sx, sy, sz = slice(ix0, ix1), slice(iy0, iy1), slice(iz0, iz1)
        X, Y, Z = np.meshgrid(self.xs[sx], self.ys[sy], self.zs[sz], indexing="ij")
        return sx, sy, sz, X, Y, Z

    def add_sdf(self, bmin: np.ndarray, bmax: np.ndarray, eval_fn: Callable, k_smooth: float = 0.032, pad_extra: float = 0.06) -> None:
        sl = self._slice_for_aabb(bmin, bmax, max(float(pad_extra), float(k_smooth) + 2.5 * max(self.spacing)))
        if sl is None:
            return
        sx, sy, sz, X, Y, Z = sl
        self.phi[sx, sy, sz] = smin_c2(self.phi[sx, sy, sz].astype(np.float64), eval_fn(X, Y, Z), k=k_smooth).astype(np.float32)

    def subtract_sdf(self, bmin: np.ndarray, bmax: np.ndarray, eval_fn: Callable, k_smooth: float = 0.022, pad_extra: float = 0.05) -> None:
        sl = self._slice_for_aabb(bmin, bmax, max(float(pad_extra), float(k_smooth) + 2.5 * max(self.spacing)))
        if sl is None:
            return
        sx, sy, sz, X, Y, Z = sl
        self.phi[sx, sy, sz] = smax_c2(self.phi[sx, sy, sz].astype(np.float64), -eval_fn(X, Y, Z), k=k_smooth).astype(np.float32)

    def add_round_box(self, bmin: np.ndarray, bmax: np.ndarray, r_edge: float = 0.018, k_smooth: float = 0.032) -> None:
        self.add_sdf(bmin, bmax, lambda X, Y, Z: sdf_round_box(X, Y, Z, bmin, bmax, r_edge=r_edge), k_smooth=k_smooth)

    def add_capsule(self, p0: np.ndarray, p1: np.ndarray, radius: float, k_smooth: float = 0.032) -> None:
        a, b = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
        self.add_sdf(np.minimum(a, b) - radius, np.maximum(a, b) + radius, lambda X, Y, Z: sdf_capsule(X, Y, Z, a, b, radius), k_smooth=k_smooth)

    def add_oriented_round_box(
        self, center: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, n_axis: np.ndarray,
        half_u: float, half_v: float, half_n: float, r_edge: float = 0.016, k_smooth: float = 0.030,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        ua, va, na = np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64), np.asarray(n_axis, dtype=np.float64)
        ext = np.abs(ua) * half_u + np.abs(va) * half_v + np.abs(na) * half_n
        self.add_sdf(c - ext, c + ext, lambda X, Y, Z: sdf_oriented_round_box(X, Y, Z, c, ua, va, na, half_u, half_v, half_n, r_edge), k_smooth=k_smooth)

    def subtract_rrect_tunnel(
        self, center: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, n_axis: np.ndarray,
        half_u: float, half_v: float, r_corner: float, depth_pos: float, depth_neg: float, k_smooth: float = 0.020,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        ua, va, na = np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64), np.asarray(n_axis, dtype=np.float64)
        c_mid = c + 0.5 * (depth_pos - depth_neg) * na
        ext = np.abs(ua) * half_u + np.abs(va) * half_v + np.abs(na) * (0.5 * (depth_pos + depth_neg))
        self.subtract_sdf(c_mid - ext, c_mid + ext, lambda X, Y, Z: sdf_rrect_tunnel(X, Y, Z, c, ua, va, na, half_u, half_v, r_corner, depth_pos, depth_neg), k_smooth=k_smooth)

    def subtract_cylinder_tunnel(
        self, center: np.ndarray, n_axis: np.ndarray, radius: float, depth_pos: float, depth_neg: float, k_smooth: float = 0.020,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        na = np.asarray(n_axis, dtype=np.float64)
        na = na / max(1e-8, float(np.linalg.norm(na)))
        c_mid = c + 0.5 * (depth_pos - depth_neg) * na
        ext = np.abs(na) * (0.5 * (depth_pos + depth_neg)) + radius
        self.subtract_sdf(c_mid - ext, c_mid + ext, lambda X, Y, Z: sdf_cylinder_tunnel(X, Y, Z, c, na, radius, depth_pos, depth_neg), k_smooth=k_smooth)

    def extract_mesh(self, keep_min_ratio: float = 0.02) -> trimesh.Trimesh:
        phi = self.phi.copy()
        phi[0, :, :] = np.maximum(phi[0, :, :], 0.04)
        phi[-1, :, :] = np.maximum(phi[-1, :, :], 0.04)
        phi[:, 0, :] = np.maximum(phi[:, 0, :], 0.04)
        phi[:, -1, :] = np.maximum(phi[:, -1, :], 0.04)
        phi[:, :, 0] = np.maximum(phi[:, :, 0], 0.04)
        phi[:, :, -1] = np.maximum(phi[:, :, -1], 0.04)
        if float(np.min(phi)) >= -1e-4:
            return trimesh.Trimesh()
        verts, faces, _, _ = marching_cubes(phi, level=0.0, spacing=self.spacing)
        verts = verts + self.origin[None, :]
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        comps = mesh.split(only_watertight=False)
        if len(comps) > 1:
            comps.sort(key=lambda c: -len(c.faces))
            min_f = max(120, int(len(comps[0].faces) * keep_min_ratio))
            mesh = trimesh.util.concatenate([c for c in comps if len(c.faces) >= min_f])
        mesh.fix_normals()
        return mesh


@dataclass
class MacroCrowningWarp:
    """光滑可逆宏观冲压拱度与侧围鼓腹微分同胚。"""

    hx: float
    hy: float
    z_floor: float
    z_top: float
    roof_crown_z: float = 0.036
    side_barrel_y: float = 0.028
    nose_taper_y: float = 0.045
    hood_drop_z: float = 0.0
    x_hood_start: float = 0.99
    asymmetric_twist_y: float = 0.008

    def warp_points(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64)
        if len(p) == 0:
            return p.copy()
        out = p.copy()
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        body_h = max(0.30, self.z_top - self.z_floor)
        body_mask = smoothstep_c2(z, self.z_floor + 0.015, self.z_floor + 0.16)
        zn = np.clip((z - self.z_floor) / body_h, 0.0, 1.0)
        xn = np.clip(x / max(self.hx, 0.30), -1.15, 1.15)
        yn = np.clip(y / max(self.hy, 0.30), -1.15, 1.15)

        dz_crown = self.roof_crown_z * smoothstep_c2(zn, 0.48, 0.96) * np.maximum(0.0, 1.0 - yn * yn) * np.maximum(0.0, 1.0 - 0.55 * xn * xn)
        dz_hood = -self.hood_drop_z * smoothstep_c2(xn, self.x_hood_start, 1.02) * smoothstep_c2(zn, 0.20, 0.62) if self.hood_drop_z > 1e-5 else 0.0
        dy_barrel = self.side_barrel_y * body_mask * (4.0 * zn * (1.0 - zn)) * yn * np.maximum(0.0, 1.0 - 0.55 * xn * xn)
        dy_taper = -self.nose_taper_y * body_mask * smoothstep_c2(np.abs(xn), 0.55, 1.04) * yn
        dy_wave = self.asymmetric_twist_y * body_mask * np.sin(2.4 * xn + 0.4) * np.sin(np.pi * zn)
        out[:, 1] += dy_barrel + dy_taper + dy_wave
        out[:, 2] += body_mask * (dz_crown + dz_hood)
        return out

    def warp_portals(self, portals: List[PortalSpec]) -> List[PortalSpec]:
        out: List[PortalSpec] = []
        for p in portals:
            c_new = self.warp_points(np.asarray([p.center], dtype=np.float64))[0]
            b0 = self.warp_points(np.asarray([p.cavity_bbox_min], dtype=np.float64))[0]
            b1 = self.warp_points(np.asarray([p.cavity_bbox_max], dtype=np.float64))[0]
            out.append(
                PortalSpec(
                    p.portal_id, p.name, p.shape, c_new.tolist(), list(p.entry_normal),
                    list(p.tangent_u), list(p.tangent_v), float(p.width), float(p.height),
                    float(p.wall_thickness), float(p.cavity_depth),
                    np.minimum(b0, b1).tolist(), np.maximum(b0, b1).tolist(),
                )
            )
        return out

    def warp_corner_zones(self, corners: List[InteriorCornerZone]) -> List[InteriorCornerZone]:
        out: List[InteriorCornerZone] = []
        for cz in corners:
            p0 = self.warp_points(np.asarray([cz.p0], dtype=np.float64))[0]
            p1 = self.warp_points(np.asarray([cz.p1], dtype=np.float64))[0]
            lb = self.warp_points(np.asarray([cz.l_bend_point], dtype=np.float64))[0].tolist() if cz.l_bend_point is not None else None
            out.append(
                InteriorCornerZone(
                    cz.name, p0.tolist(), p1.tolist(), list(cz.bisector_in), list(cz.wall_normal_a),
                    list(cz.wall_normal_b), list(cz.corner_side), cz.is_interior, cz.prefer_cross_body, lb,
                )
            )
        return out


@dataclass
class HemmingBeadSpec:
    name: str
    polyline: np.ndarray
    preferred_normal: Optional[np.ndarray] = None
    bead_amp_m: float = 0.015
    bead_half_width_m: float = 0.036
    recess_amp_m: float = 0.014
    recess_radius_m: float = 0.048
    ramp_len_m: float = 0.070
    warp_amp_m: float = 0.011


@dataclass
class StampedChannelSpec:
    name: str
    polyline: np.ndarray
    preferred_normal: Optional[np.ndarray] = None
    amp_m: float = -0.021
    shoulder_amp_m: float = 0.006
    half_width_m: float = 0.068
    end_taper_m: float = 0.110
    warp_amp_m: float = 0.014
    emboss_backside: bool = False
    inner_ratio: float = 0.66


@dataclass
class OrganicBossDimpleSpec:
    name: str
    center: np.ndarray
    preferred_normal: Optional[np.ndarray]
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    radius_u_m: float = 0.105
    radius_v_m: float = 0.078
    boss_amp_m: float = 0.016
    dimple_amp_m: float = 0.011
    dimple_radius_m: float = 0.042
    dimple_offset_uv: Tuple[float, float] = (0.0, 0.0)
    warp_amp_m: float = 0.014


@dataclass
class UndulationSpec:
    seed: int
    amp_m: float = 0.0065
    wavelengths_m: Tuple[float, ...] = (0.40, 0.25, 0.16)
    portal_clear_margin_m: float = 0.055


@dataclass
class SharpInteriorCreaseSpec:
    name: str
    polyline: np.ndarray
    preferred_normal: Optional[np.ndarray] = None
    depth_m: float = 0.020
    half_width_m: float = 0.032
    shoulder_amp_m: float = 0.005
    end_taper_m: float = 0.065
    warp_amp_m: float = 0.010
    eps: float = 0.018


@dataclass
class HighFreqInteriorCorrugationSpec:
    seed: int
    cavity_center: np.ndarray
    amp_m: float = 0.014
    wavelengths_m: Tuple[float, ...] = (0.122, 0.084, 0.062)
    portal_clear_margin_m: float = 0.060


@dataclass
class MicroDetailPlan:
    hemming_beads: List[HemmingBeadSpec] = field(default_factory=list)
    stamped_channels: List[StampedChannelSpec] = field(default_factory=list)
    boss_dimples: List[OrganicBossDimpleSpec] = field(default_factory=list)
    sharp_interior_creases: List[SharpInteriorCreaseSpec] = field(default_factory=list)
    undulation: Optional[UndulationSpec] = None
    interior_corrugation: Optional[HighFreqInteriorCorrugationSpec] = None
    wall_thickness_m: float = 0.075

    @property
    def num_features(self) -> int:
        return (
            len(self.hemming_beads) + len(self.stamped_channels) + len(self.boss_dimples)
            + len(self.sharp_interior_creases)
            + (1 if self.undulation is not None else 0)
            + (1 if self.interior_corrugation is not None else 0)
        )


def _project_points_to_polyline(pts: np.ndarray, polyline: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    poly = np.asarray(polyline, dtype=np.float64)
    if len(poly) < 2 or len(pts) == 0:
        return np.full(len(pts), 1e6, dtype=np.float64), np.zeros(len(pts), dtype=np.float64), 0.0
    segs = np.diff(poly, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    best_d2 = np.full(len(pts), 1e12, dtype=np.float64)
    best_s = np.zeros(len(pts), dtype=np.float64)
    for i in range(len(segs)):
        L = float(seg_lens[i])
        if L < 1e-8:
            continue
        a, ab = poly[i], segs[i]
        t = np.clip(((pts - a[None, :]) @ ab) / (L * L), 0.0, 1.0)
        diff = pts - (a[None, :] + t[:, None] * ab[None, :])
        d2 = np.sum(diff * diff, axis=1)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_s[better] = cum_s[i] + t[better] * L
    return np.sqrt(best_d2), best_s, float(cum_s[-1])


def _compute_side_gate(v_normals: np.ndarray, preferred_normal: Optional[np.ndarray]) -> np.ndarray:
    if preferred_normal is None:
        return np.ones(len(v_normals), dtype=np.float64)
    pn = np.asarray(preferred_normal, dtype=np.float64)
    pn /= max(1e-8, float(np.linalg.norm(pn)))
    return smoothstep_c2(v_normals @ pn, 0.08, 0.55)


def compute_portal_throat_masks(verts: np.ndarray, portals: List[PortalSpec], undulation_margin_m: float = 0.055) -> Tuple[np.ndarray, np.ndarray]:
    n = len(verts)
    mask_bore = np.ones(n, dtype=np.float64)
    mask_wide = np.ones(n, dtype=np.float64)
    if not portals or n == 0:
        return mask_bore, mask_wide
    for p in portals:
        c = np.asarray(p.center, dtype=np.float64)
        ua = np.asarray(p.tangent_u, dtype=np.float64); ua /= max(1e-8, float(np.linalg.norm(ua)))
        va = np.asarray(p.tangent_v, dtype=np.float64); va /= max(1e-8, float(np.linalg.norm(va)))
        na = np.asarray(p.entry_normal, dtype=np.float64); na /= max(1e-8, float(np.linalg.norm(na)))
        rel = verts - c[None, :]
        lu, lv, ln = rel @ ua, rel @ va, rel @ na
        hw, hh, wt_half = 0.5 * float(p.width), 0.5 * float(p.height), max(0.05, 0.5 * float(p.wall_thickness))
        if p.shape == "circle":
            d_2d = np.sqrt(lu * lu + lv * lv) - max(hw, hh)
        else:
            rc = min(0.06, 0.25 * min(hw, hh))
            qu, qv = np.abs(lu) - (hw - rc), np.abs(lv) - (hh - rc)
            d_2d = np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2) + np.minimum(np.maximum(qu, qv), 0.0) - rc
        in_wall = 1.0 - smoothstep_c2(np.abs(ln), wt_half + 0.02, wt_half + 0.09)
        mask_bore = np.minimum(mask_bore, 1.0 - in_wall * (1.0 - smoothstep_c2(d_2d, 0.006, 0.026)))
        mask_wide = np.minimum(mask_wide, 1.0 - in_wall * (1.0 - smoothstep_c2(d_2d, undulation_margin_m * 0.45, undulation_margin_m + 0.045)))
    return mask_bore, mask_wide


def evaluate_micro_detail_field(
    verts: np.ndarray, v_normals: np.ndarray, plan: MicroDetailPlan,
    portals: List[PortalSpec], warper: DomainWarper3D, detail_strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(verts)
    disp_vec = np.zeros((n, 3), dtype=np.float64)
    active_mask = np.zeros(n, dtype=bool)
    sharp_mask = np.zeros(n, dtype=bool)
    if n == 0 or detail_strength <= 1e-6:
        return disp_vec, active_mask, sharp_mask

    ds = float(detail_strength)
    u_margin = plan.undulation.portal_clear_margin_m if plan.undulation is not None else 0.055
    mask_bore, mask_wide = compute_portal_throat_masks(verts, portals, undulation_margin_m=u_margin)

    for hb in plan.hemming_beads:
        poly = np.asarray(hb.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = max(hb.bead_half_width_m, hb.recess_radius_m * 1.8) + hb.warp_amp_m + 0.06
        idx = np.nonzero(np.all((verts >= poly.min(axis=0) - pad) & (verts <= poly.max(axis=0) + pad), axis=1))[0]
        if len(idx) == 0:
            continue
        pts_sub, vn_sub = verts[idx], v_normals[idx]
        pts_w, w_mod = warper.warp(pts_sub, hb.warp_amp_m), warper.scalar_modulation(pts_sub, scale=0.14)
        d_perp, s_par, L_tot = _project_points_to_polyline(pts_w, poly)
        if L_tot < 1e-4:
            continue
        ramp = min(hb.ramp_len_m, 0.34 * L_tot)
        end_env = smoothstep_c2(s_par, 0.0, ramp) * smoothstep_c2(L_tot - s_par, 0.0, ramp)
        rad_bead = d_perp / np.maximum(hb.bead_half_width_m * w_mod, 0.010)
        delta_bead = (hb.bead_amp_m * ds) * wendland_c2(rad_bead) * end_env
        delta_recess = np.zeros(len(idx), dtype=np.float64)
        t_s = poly[1] - poly[0]; t_s /= max(1e-8, float(np.linalg.norm(t_s)))
        t_e = poly[-1] - poly[-2]; t_e /= max(1e-8, float(np.linalg.norm(t_e)))
        for p_end, t_dir in [(poly[0] - t_s * (0.18 * hb.recess_radius_m), -t_s), (poly[-1] + t_e * (0.18 * hb.recess_radius_m), t_e)]:
            rel_e = pts_w - p_end[None, :]
            proj_t = rel_e @ t_dir
            perp_v = rel_e - proj_t[:, None] * t_dir[None, :]
            r_eff = np.sqrt((proj_t / (1.55 * hb.recess_radius_m)) ** 2 + np.sum(perp_v * perp_v, axis=1) / (hb.recess_radius_m ** 2))
            delta_recess -= (hb.recess_amp_m * ds) * wendland_c2(r_eff)
        gate = _compute_side_gate(vn_sub, hb.preferred_normal) * mask_bore[idx]
        disp_vec[idx] += ((delta_bead + delta_recess) * gate)[:, None] * vn_sub
        active_mask[idx] |= (rad_bead < 1.25) | (np.abs(delta_recess) > 1e-4)

    for ch in plan.stamped_channels:
        poly = np.asarray(ch.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = ch.half_width_m + ch.warp_amp_m + 0.05
        idx = np.nonzero(np.all((verts >= poly.min(axis=0) - pad) & (verts <= poly.max(axis=0) + pad), axis=1))[0]
        if len(idx) == 0:
            continue
        pts_sub, vn_sub = verts[idx], v_normals[idx]
        pts_w, w_mod = warper.warp(pts_sub, ch.warp_amp_m), warper.scalar_modulation(pts_sub, scale=0.14)
        d_perp, s_par, L_tot = _project_points_to_polyline(pts_w, poly)
        if L_tot < 1e-4:
            continue
        taper = min(ch.end_taper_m, 0.36 * L_tot)
        len_env = smoothstep_c2(s_par, 0.0, taper) * smoothstep_c2(L_tot - s_par, 0.0, taper)
        r_prof = d_perp / np.maximum(ch.half_width_m * w_mod * (0.65 + 0.35 * len_env), 0.015)
        prof = stamped_trough_profile_c2(r_prof, ch.amp_m * ds, ch.shoulder_amp_m * ds, ch.inner_ratio) * len_env
        m_p = mask_bore[idx]
        disp_vec[idx] += (prof * _compute_side_gate(vn_sub, ch.preferred_normal) * m_p)[:, None] * vn_sub
        if ch.emboss_backside and ch.preferred_normal is not None:
            pn = np.asarray(ch.preferred_normal, dtype=np.float64); pn /= max(1e-8, float(np.linalg.norm(pn)))
            disp_vec[idx] += (0.45 * prof * smoothstep_c2(-(vn_sub @ pn), 0.25, 0.70) * m_p)[:, None] * pn[None, :]
        active_mask[idx] |= (r_prof < 1.18)

    for bd in plan.boss_dimples:
        c = np.asarray(bd.center, dtype=np.float64)
        max_r = max(bd.radius_u_m, bd.radius_v_m) + bd.warp_amp_m + 0.04
        idx = np.nonzero(np.all(np.abs(verts - c[None, :]) <= max_r, axis=1))[0]
        if len(idx) == 0:
            continue
        pts_sub, vn_sub = verts[idx], v_normals[idx]
        pts_w = warper.warp(pts_sub, bd.warp_amp_m)
        ua = np.asarray(bd.tangent_u, dtype=np.float64); ua /= max(1e-8, float(np.linalg.norm(ua)))
        va = np.asarray(bd.tangent_v, dtype=np.float64); va /= max(1e-8, float(np.linalg.norm(va)))
        na = np.cross(ua, va); na /= max(1e-8, float(np.linalg.norm(na)))
        rel = pts_w - c[None, :]
        lu, lv, ln = rel @ ua, rel @ va, rel @ na
        slab_gate = 1.0 - smoothstep_c2(np.abs(ln), 0.055, 0.13)
        r_boss = np.sqrt((lu / max(bd.radius_u_m, 0.02)) ** 2 + (lv / max(bd.radius_v_m, 0.02)) ** 2)
        r_dimp = np.sqrt((lu - bd.dimple_offset_uv[0]) ** 2 + (lv - bd.dimple_offset_uv[1]) ** 2) / max(bd.dimple_radius_m, 0.015)
        gate = _compute_side_gate(vn_sub, bd.preferred_normal) * slab_gate * mask_bore[idx]
        disp_vec[idx] += (((bd.boss_amp_m * ds) * wendland_c2(r_boss) - (bd.dimple_amp_m * ds) * wendland_c2(r_dimp)) * gate)[:, None] * vn_sub
        active_mask[idx] |= (r_boss < 1.18) | (r_dimp < 1.25)

    if plan.undulation is not None and plan.undulation.amp_m > 1e-6:
        u_rng = np.random.default_rng(int(plan.undulation.seed) & 0x7FFFFFFF)
        pts_u = warper.warp(verts, amp_m=0.024)
        wave_sum, w_tot = np.zeros(n, dtype=np.float64), 0.0
        for oi, wl in enumerate(plan.undulation.wavelengths_m):
            k_mag, weight = 2.0 * np.pi / max(0.06, float(wl)), 0.62 ** oi
            for _ in range(2):
                d_vec = u_rng.normal(size=3); d_vec /= max(1e-8, float(np.linalg.norm(d_vec)))
                wave_sum += weight * np.sin((pts_u @ d_vec) * k_mag + float(u_rng.uniform(0.0, 2.0 * np.pi)))
                w_tot += weight
        z_min = float(np.min(verts[:, 2]))
        d_und = (plan.undulation.amp_m * ds) * (wave_sum / max(w_tot, 1e-6)) * mask_wide * smoothstep_c2(verts[:, 2], z_min + 0.04, z_min + 0.22)
        disp_vec += d_und[:, None] * v_normals

    for sc in plan.sharp_interior_creases:
        poly = np.asarray(sc.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = sc.half_width_m + sc.warp_amp_m + 0.045
        idx = np.nonzero(np.all((verts >= poly.min(axis=0) - pad) & (verts <= poly.max(axis=0) + pad), axis=1))[0]
        if len(idx) == 0:
            continue
        pts_sub, vn_sub = verts[idx], v_normals[idx]
        d_perp, s_par, L_tot = _project_points_to_polyline(warper.warp(pts_sub, sc.warp_amp_m), poly)
        if L_tot < 1e-4:
            continue
        taper = min(sc.end_taper_m, 0.30 * L_tot)
        len_env = smoothstep_c2(s_par, 0.0, taper) * smoothstep_c2(L_tot - s_par, 0.0, taper)
        r_prof = d_perp / max(sc.half_width_m, 0.012)
        prof = sharp_v_crease_profile(r_prof, sc.depth_m * ds, sc.shoulder_amp_m * ds, sc.eps) * len_env
        gate = _compute_side_gate(vn_sub, sc.preferred_normal) * mask_bore[idx]
        disp_vec[idx] += (prof * gate)[:, None] * vn_sub
        active_mask[idx] |= (r_prof < 1.20) & (gate > 0.15)
        sharp_mask[idx] |= (r_prof < 0.72) & (gate > 0.25)

    if plan.interior_corrugation is not None and plan.interior_corrugation.amp_m > 1e-6:
        ic = plan.interior_corrugation
        to_cav = np.asarray(ic.cavity_center, dtype=np.float64)[None, :] - verts
        to_cav /= np.maximum(np.linalg.norm(to_cav, axis=1, keepdims=True), 1e-6)
        int_gate = smoothstep_c2(np.sum(v_normals * to_cav, axis=1), 0.12, 0.42)
        if np.any(int_gate > 0.02):
            _, mask_ic = compute_portal_throat_masks(verts, portals, undulation_margin_m=ic.portal_clear_margin_m)
            ic_rng = np.random.default_rng(int(ic.seed) & 0x7FFFFFFF)
            pts_ic = warper.warp(verts, amp_m=0.015)
            fold_sum, w_ic = np.zeros(n, dtype=np.float64), 0.0
            for oi, wl in enumerate(ic.wavelengths_m):
                k_mag, weight = 2.0 * np.pi / max(0.04, float(wl)), 0.68 ** oi
                for _ in range(2):
                    d_vec = ic_rng.normal(size=3); d_vec /= max(1e-8, float(np.linalg.norm(d_vec)))
                    ph = float(ic_rng.uniform(0.0, 2.0 * np.pi))
                    fold_sum += weight * (1.0 - 2.0 * np.abs(np.sin(0.5 * ((pts_ic @ d_vec) * k_mag + ph))))
                    w_ic += weight
            z_min_ic = float(np.min(verts[:, 2]))
            d_ic = (ic.amp_m * ds) * (fold_sum / max(w_ic, 1e-6)) * int_gate * mask_ic * smoothstep_c2(verts[:, 2], z_min_ic + 0.05, z_min_ic + 0.20)
            disp_vec += d_ic[:, None] * v_normals
            strong_ic = (int_gate > 0.40) & (mask_ic > 0.40) & (np.abs(d_ic) > 0.0025)
            active_mask |= strong_ic
            sharp_mask |= strong_ic

    return disp_vec, active_mask, sharp_mask


def subdivide_active_detail_regions(mesh: trimesh.Trimesh, active_vertex_mask: np.ndarray, target_edge_m: float = 0.014, max_faces: int = 78000) -> trimesh.Trimesh:
    V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    if len(F) == 0 or len(F) >= max_faces or not np.any(active_vertex_mask):
        return mesh
    all_e = np.vstack([np.sort(F[:, [0, 1]], axis=1), np.sort(F[:, [1, 2]], axis=1), np.sort(F[:, [2, 0]], axis=1)])
    n_v = len(V)
    keys = all_e[:, 0] * np.int64(n_v) + all_e[:, 1]
    uniq_keys, first_idx = np.unique(keys, return_index=True)
    uniq_e = all_e[first_idx]
    e_lens = np.linalg.norm(V[uniq_e[:, 0]] - V[uniq_e[:, 1]], axis=1)
    split_e_ids = np.nonzero((active_vertex_mask[uniq_e[:, 0]] | active_vertex_mask[uniq_e[:, 1]]) & (e_lens > float(target_edge_m)))[0]
    if len(split_e_ids) == 0:
        return mesh
    max_new = max(500, int((max_faces - len(F)) * 0.48))
    if len(split_e_ids) > max_new:
        split_e_ids = np.sort(split_e_ids[np.argsort(-e_lens[split_e_ids])[:max_new]])

    split_edges = uniq_e[split_e_ids]
    new_V = np.vstack([V, 0.5 * (V[split_edges[:, 0]] + V[split_edges[:, 1]])])
    split_keys = uniq_keys[split_e_ids]
    mid_vids = np.arange(n_v, n_v + len(split_edges), dtype=np.int64)

    def _lookup(ea: np.ndarray, eb: np.ndarray) -> np.ndarray:
        k = np.minimum(ea, eb) * np.int64(n_v) + np.maximum(ea, eb)
        pos = np.minimum(np.searchsorted(split_keys, k), len(split_keys) - 1)
        return np.where(split_keys[pos] == k, mid_vids[pos], -1)

    m01, m12, m20 = _lookup(F[:, 0], F[:, 1]), _lookup(F[:, 1], F[:, 2]), _lookup(F[:, 2], F[:, 0])
    s01, s12, s20 = m01 >= 0, m12 >= 0, m20 >= 0
    cnt = s01.astype(np.int32) + s12.astype(np.int32) + s20.astype(np.int32)
    out_faces: List[np.ndarray] = []
    if np.any(cnt == 0):
        out_faces.append(F[cnt == 0])
    if np.any(cnt == 3):
        c3 = cnt == 3
        a, b, c, ab, bc, ca = F[c3, 0], F[c3, 1], F[c3, 2], m01[c3], m12[c3], m20[c3]
        out_faces.extend([np.column_stack([a, ab, ca]), np.column_stack([ab, b, bc]), np.column_stack([ca, bc, c]), np.column_stack([ab, bc, ca])])
    for mask_1, (i0, i1, i2), m_arr in [((cnt == 1) & s01, (0, 1, 2), m01), ((cnt == 1) & s12, (1, 2, 0), m12), ((cnt == 1) & s20, (2, 0, 1), m20)]:
        if np.any(mask_1):
            a, b, c, m = F[mask_1, i0], F[mask_1, i1], F[mask_1, i2], m_arr[mask_1]
            out_faces.extend([np.column_stack([a, m, c]), np.column_stack([m, b, c])])
    for mask_2, (i0, i1, i2), m_a, m_b in [((cnt == 2) & s01 & s12, (1, 2, 0), m12, m01), ((cnt == 2) & s12 & s20, (2, 0, 1), m20, m12), ((cnt == 2) & s20 & s01, (0, 1, 2), m01, m20)]:
        if np.any(mask_2):
            v0, v1, v2, ma, mb = F[mask_2, i0], F[mask_2, i1], F[mask_2, i2], m_a[mask_2], m_b[mask_2]
            out_faces.append(np.column_stack([v0, ma, mb]))
            use_a2 = np.sum((new_V[ma] - new_V[v2]) ** 2, axis=1) <= np.sum((new_V[mb] - new_V[v1]) ** 2, axis=1)
            if np.any(use_a2):
                out_faces.extend([np.column_stack([ma[use_a2], v1[use_a2], v2[use_a2]]), np.column_stack([ma[use_a2], v2[use_a2], mb[use_a2]])])
            if np.any(~use_a2):
                u = ~use_a2
                out_faces.extend([np.column_stack([ma[u], v1[u], mb[u]]), np.column_stack([mb[u], v1[u], v2[u]])])
    res = trimesh.Trimesh(vertices=new_V, faces=np.vstack(out_faces), process=False)
    res.fix_normals()
    return res


def _smooth_vertex_normals(mesh: trimesh.Trimesh, iterations: int = 2) -> np.ndarray:
    V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    vn = np.asarray(mesh.vertex_normals, dtype=np.float64).copy()
    n_v = len(V)
    if n_v == 0 or len(F) == 0:
        return vn
    u, v = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    deg = np.maximum(np.bincount(u, minlength=n_v).astype(np.float64) + np.bincount(v, minlength=n_v).astype(np.float64), 1.0)
    for _ in range(iterations):
        nb = np.zeros_like(vn)
        for d in range(3):
            nb[:, d] = (np.bincount(u, weights=vn[v, d], minlength=n_v) + np.bincount(v, weights=vn[u, d], minlength=n_v)) / deg
        vn = 0.52 * vn + 0.48 * nb
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    return vn


def _compute_local_edge_scale(mesh: trimesh.Trimesh) -> np.ndarray:
    V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    n_v = len(V)
    u, v = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    elen = np.linalg.norm(V[u] - V[v], axis=1)
    return (np.bincount(u, weights=elen, minlength=n_v) + np.bincount(v, weights=elen, minlength=n_v)) / np.maximum((np.bincount(u, minlength=n_v) + np.bincount(v, minlength=n_v)).astype(np.float64), 1.0)


def compute_surface_detail_audit(mesh: trimesh.Trimesh, disp_magnitudes_m: Optional[np.ndarray] = None, num_mfg_features: int = 0) -> Dict[str, float]:
    V, F = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    if len(V) < 8 or len(F) < 8:
        return {"detail_displacement_rms_mm": 0.0, "sharp_edge_ratio": 0.0, "exterior_sharp_edge_ratio": 0.0, "interior_sharp_edge_ratio": 0.0, "mean_curvature_p90": 0.0, "num_mfg_features": int(num_mfg_features)}
    adj_f, adj_e = mesh.face_adjacency, mesh.face_adjacency_edges
    sharp_ratio = ext_sharp_ratio = int_sharp_ratio = 0.0
    if len(adj_f) > 0:
        fn = np.asarray(mesh.face_normals, dtype=np.float64)
        angs = np.rad2deg(np.arccos(np.clip(np.sum(fn[adj_f[:, 0]] * fn[adj_f[:, 1]], axis=1), -1.0, 1.0)))
        elens = np.linalg.norm(V[adj_e[:, 0]] - V[adj_e[:, 1]], axis=1)
        sharp_m = angs >= 55.0
        sharp_ratio = float(np.sum(elens[sharp_m])) / max(float(np.sum(elens)), 1e-8)
        cen_bb = 0.5 * (V.min(axis=0) + V.max(axis=0))
        is_ext = np.sum(0.5 * (fn[adj_f[:, 0]] + fn[adj_f[:, 1]]) * (0.5 * (V[adj_e[:, 0]] + V[adj_e[:, 1]]) - cen_bb[None, :]), axis=1) >= 0.0
        ext_tot, int_tot = float(np.sum(elens[is_ext])), float(np.sum(elens[~is_ext]))
        ext_sharp_ratio = float(np.sum(elens[is_ext & sharp_m])) / max(ext_tot, 1e-8) if ext_tot > 1e-6 else sharp_ratio
        int_sharp_ratio = float(np.sum(elens[(~is_ext) & sharp_m])) / max(int_tot, 1e-8) if int_tot > 1e-6 else 0.0
    u, v = np.concatenate([F[:, 0], F[:, 1], F[:, 2]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    n_v = len(V)
    deg = np.maximum(np.bincount(u, minlength=n_v).astype(np.float64) + np.bincount(v, minlength=n_v).astype(np.float64), 1.0)
    nb_mean = np.column_stack([(np.bincount(u, weights=V[v, d], minlength=n_v) + np.bincount(v, weights=V[u, d], minlength=n_v)) / deg for d in range(3)])
    l_avg = _compute_local_edge_scale(mesh)
    curv_p90 = float(np.percentile(2.0 * np.linalg.norm(V - nb_mean, axis=1) / np.maximum(l_avg * l_avg, 1e-5), 90.0))
    rms_mm = 0.0
    if disp_magnitudes_m is not None and len(disp_magnitudes_m) > 0:
        act = disp_magnitudes_m[disp_magnitudes_m > 0.0015]
        arr = act if len(act) > 40 else (disp_magnitudes_m[disp_magnitudes_m > 1e-4] if np.any(disp_magnitudes_m > 1e-4) else disp_magnitudes_m)
        rms_mm = float(np.sqrt(np.mean(arr * arr)) * 1000.0)
    return {
        "detail_displacement_rms_mm": round(rms_mm, 3),
        "sharp_edge_ratio": round(sharp_ratio, 5),
        "exterior_sharp_edge_ratio": round(ext_sharp_ratio, 5),
        "interior_sharp_edge_ratio": round(int_sharp_ratio, 5),
        "mean_curvature_p90": round(curv_p90, 3),
        "num_mfg_features": int(num_mfg_features),
    }


def apply_micro_details_to_mesh(
    base_mesh: trimesh.Trimesh, plan: MicroDetailPlan, portals: List[PortalSpec], seed: int,
    detail_strength: float = 1.0, subdivide_rounds: int = 1, target_edge_m: float = 0.014, max_faces: int = 76000,
) -> Tuple[trimesh.Trimesh, Dict[str, float]]:
    mesh = base_mesh.copy()
    if len(mesh.vertices) < 12 or len(mesh.faces) < 12:
        return mesh, compute_surface_detail_audit(mesh, None, plan.num_features)
    warper = DomainWarper3D(seed=seed + 1337)
    ds = float(detail_strength)

    for r_i in range(max(0, int(subdivide_rounds))):
        vn0 = _smooth_vertex_normals(mesh, iterations=2)
        _, act_m, shp_m = evaluate_micro_detail_field(np.asarray(mesh.vertices, dtype=np.float64), vn0, plan, portals, warper, detail_strength=ds)
        sub_m = act_m | shp_m
        if not np.any(sub_m):
            break
        mesh = subdivide_active_detail_regions(mesh, sub_m, target_edge_m=target_edge_m * (0.85 ** r_i), max_faces=max_faces)

    trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.295, iterations=3)
    mesh.fix_normals()

    v_init = np.asarray(mesh.vertices, dtype=np.float64).copy()
    z_floor_pin = float(np.min(v_init[:, 2]))
    has_sharp = bool(plan.sharp_interior_creases) or (plan.interior_corrugation is not None)
    max_abs = min((0.040 if has_sharp else 0.032) * max(ds, 0.5), 0.44 * max(plan.wall_thickness_m, 0.05))
    final_sharp = np.zeros(len(v_init), dtype=bool)
    n_sub = 3 if has_sharp else 2
    for step_i in range(n_sub):
        V_cur = np.asarray(mesh.vertices, dtype=np.float64)
        vn_sm = _smooth_vertex_normals(mesh, iterations=1 if (has_sharp and step_i > 0) else 2)
        raw_disp, _, shp_step = evaluate_micro_detail_field(V_cur, vn_sm, plan, portals, warper, detail_strength=ds)
        final_sharp |= shp_step
        tot_d = raw_disp
        tot_mag = np.linalg.norm(tot_d, axis=1, keepdims=True)
        target_pos = v_init + tot_d * np.minimum(1.0, max_abs / np.maximum(tot_mag, 1e-9))
        step_vec = (target_pos - V_cur) * ((step_i + 1.0) / float(n_sub))
        l_loc = _compute_local_edge_scale(mesh)
        lim = np.maximum(0.008, (0.48 if has_sharp else 0.44) * l_loc)
        step_vec *= np.minimum(1.0, lim / np.maximum(np.linalg.norm(step_vec, axis=1), 1e-9))[:, None]
        pin_m = smoothstep_c2(v_init[:, 2], z_floor_pin + 0.015, z_floor_pin + 0.08)
        mesh.vertices = V_cur + step_vec * pin_m[:, None]

    v_pre = np.asarray(mesh.vertices, dtype=np.float64).copy()
    trimesh.smoothing.filter_taubin(mesh, lamb=0.16, nu=-0.168, iterations=2)
    if np.any(final_sharp):
        v_pol = np.asarray(mesh.vertices, dtype=np.float64)
        v_pol[final_sharp] = 0.92 * v_pre[final_sharp] + 0.08 * v_pol[final_sharp]
        mesh.vertices = v_pol
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    if len(mesh.vertices) == len(v_init):
        disp_mags = np.linalg.norm(np.asarray(mesh.vertices, dtype=np.float64) - v_init, axis=1)
    else:
        d_f, _, _ = evaluate_micro_detail_field(np.asarray(mesh.vertices, dtype=np.float64), _smooth_vertex_normals(mesh, 1), plan, portals, warper, detail_strength=ds)
        disp_mags = np.linalg.norm(d_f, axis=1)
    return mesh, compute_surface_detail_audit(mesh, disp_mags, num_mfg_features=plan.num_features)


def sample_rect_perimeter_segments(center: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, half_u: float, half_v: float, offset_out: float = 0.042, corner_trim: float = 0.055, n_pts: int = 14) -> List[np.ndarray]:
    c, ua, va = np.asarray(center, dtype=np.float64), np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64)
    hu, hv = float(half_u) + float(offset_out), float(half_v) + float(offset_out)
    tu, tv = max(0.06, float(half_u) - float(corner_trim)), max(0.06, float(half_v) - float(corner_trim))
    segs: List[np.ndarray] = []
    if tu > 0.08:
        ts = np.linspace(-tu, tu, n_pts)
        for sv in (-1.0, 1.0):
            segs.append(c[None, :] + ts[:, None] * ua[None, :] + (sv * hv) * va[None, :])
    if tv > 0.08:
        ts = np.linspace(-tv, tv, n_pts)
        for su in (-1.0, 1.0):
            segs.append(c[None, :] + (su * hu) * ua[None, :] + ts[:, None] * va[None, :])
    return segs


def sample_circular_arc_segments(center: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, radius: float, n_arcs: int = 2, arc_span_rad: float = 2.15, phase_offset: float = 0.35, n_pts: int = 18) -> List[np.ndarray]:
    c, ua, va = np.asarray(center, dtype=np.float64), np.asarray(u_axis, dtype=np.float64), np.asarray(v_axis, dtype=np.float64)
    segs: List[np.ndarray] = []
    step = 2.0 * np.pi / max(1, int(n_arcs))
    span = min(float(arc_span_rad), step * 0.76)
    for k in range(int(n_arcs)):
        angs = np.linspace(phase_offset + k * step, phase_offset + k * step + span, n_pts)
        segs.append(c[None, :] + (radius * np.cos(angs))[:, None] * ua[None, :] + (radius * np.sin(angs))[:, None] * va[None, :])
    return segs


def make_line_polyline(p0: np.ndarray, p1: np.ndarray, n_pts: int = 18) -> np.ndarray:
    a, b = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, max(2, int(n_pts)))
    return a[None, :] + ts[:, None] * (b - a)[None, :]
