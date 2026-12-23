"""
MP3D-Synth v5 多尺度 C1/C2 连续可导工艺微细节几何引擎（Differentiable C2 Manufacturing Micro-Detail Engine）。

核心理念（大振幅低频宏观底色 + 小振幅中高频非结构化可导工艺微细节）：
1. 严格 C2 数学算子库（Strictly C2 Operators）：
   - 三次多项式光滑最小/最大算子 `smin_c2` / `smax_c2`：值、一阶导、二阶导全域连续，
     自动将全部板件交界与外棱角转化为连续可导冲压圆角（R ≈ 18~42 mm）；
   - 紧支集 Wendland C2 径向基核函数 `wendland_c2` 与五次 C2 平滑阶跃 `smoothstep_c2`；
   - 多谐波 C∞ 三维域扭曲场 `DomainWarper3D`：让每条包边、滑轨凹槽、加强筋与安装凸台
     具有自然的非结构化工业曲面变化，彻底告别“长方体拼接与长方体挖坑”。
2. 两阶段混合微细节合成流水线（Two-Stage Hybrid Pipeline）：
   - Stage 1：AABB 局部剪枝加速的解析 C2 隐式场体素评估（~0.25s）+ Marching Cubes 提取水密基壳
     + 光滑可逆宏观冲压拱度微分同胚（`MacroCrowningWarp`，同步精确映射 PortalSpec 与 InteriorCornerZone）；
   - Stage 2：红绿协调无裂缝局部细节区自适应细分（Red-Green Conforming Subdivision，将特征带网格加密至
     10~13 mm 且总面数严控在 30k~75k）+ 六大制造工艺原语（F1 包边卷唇+收尾内凹 / F2 座椅滑轨凹槽
     与冲压拉延肩唇 / F3 非结构化安装凸台与定位压窝 / F4 车身腰线特征筋 / F5 洞口归零高频低幅微起伏 /
     F6 奇异体多尺度微雕）+ 两步雅可比防自交限幅法向位移与轻度 Taubin 精修。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from ..schema import InteriorCornerZone, PortalSpec


# ============================================================================
# 一、严格 C2 数学连续算子（Strictly C2 Mathematical Operators）
# ============================================================================

def smin_c2(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.032) -> np.ndarray:
    """
    三次多项式光滑最小值算子（Cubic Polynomial C2 Smooth-Min）。

    性质：对任意 (a, b) ∈ R^2，函数值、一阶偏导与二阶偏导均严格连续（C2），
    当 |a - b| >= k 时严格退化为精确 min(a, b)，无远场偏移！
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    k_eff = max(float(k), 1e-6)
    h = np.maximum(0.0, 1.0 - np.abs(a_arr - b_arr) / k_eff)
    return np.minimum(a_arr, b_arr) - (k_eff / 6.0) * (h * h * h)


def smax_c2(a: np.ndarray | float, b: np.ndarray | float, k: float = 0.024) -> np.ndarray:
    """
    三次多项式光滑最大值算子（Cubic Polynomial C2 Smooth-Max）。

    用于 C2 圆角布尔交集/掏洞（smax_c2(phi, -d_hole, k)），全域 C2 可导且严守孔洞净空。
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    k_eff = max(float(k), 1e-6)
    h = np.maximum(0.0, 1.0 - np.abs(a_arr - b_arr) / k_eff)
    return np.maximum(a_arr, b_arr) + (k_eff / 6.0) * (h * h * h)


def wendland_c2(r: np.ndarray | float) -> np.ndarray:
    """
    紧支集 Wendland C2 径向基核函数：W(r) = (1 - r)_+^4 * (4r + 1)，r >= 0。

    在 r=0 处 W(0)=1, W'(0)=0, W''(0)=-20（偶对称 C2），
    在 r=1 处 W(1)=W'(1)=W''(1)=0（边界平滑无缝融入母面，严格二阶可导）。
    """
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    u = np.maximum(0.0, 1.0 - r_arr)
    u2 = u * u
    return (u2 * u2) * (4.0 * r_arr + 1.0)


def smoothstep_c2(
    x: np.ndarray | float,
    edge0: float = 0.0,
    edge1: float = 1.0,
) -> np.ndarray:
    """五次多项式 C2 平滑阶跃函数（Quintic Smootherstep）：6t^5 - 15t^4 + 10t^3。"""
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
    """
    C2 冲压凹槽/加强筋组合截面剖面函数（主谷 + 两侧独立 C2 拉延微隆肩唇 Draw-Bead Shoulder）。

    - 当 amp_m < 0（如座椅滑轨凹槽/排水槽），shoulder_amp_m > 0 在 r ≈ 0.72 处产生清晰饱满的冲压肩唇
      （峰值严格等于 +shoulder_amp_m）；
    - 当 amp_m > 0（如加强筋/腰线特征棱），shoulder_amp_m < 0 在筋脚产生温和冲压收边微谷；
    - 在 r=0、肩唇峰及 r>=1 处一二阶导数均严格连续（全域 C2 可导）！
    """
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    ir = float(np.clip(inner_ratio, 0.45, 0.72))
    r_sh = float(np.clip(ir + 0.06, 0.56, 0.78))
    w_in = wendland_c2(r_arr / ir)
    w_sh = wendland_c2(np.abs(r_arr - r_sh) / max(1.0 - r_sh, 0.14))
    return float(amp_m) * w_in + float(shoulder_amp_m) * w_sh


def sharp_v_crease_profile(
    r: np.ndarray | float,
    depth_m: float = 0.020,
    shoulder_amp_m: float = 0.005,
    eps: float = 0.018,
) -> np.ndarray:
    """
    v5.1 内腔锐角/直角 V 型尖锐折槽截面剖面（Sharp/Acute Interior V-Crease Profile）。

    - 在 r = 0 处形成高曲率尖锐 V 型谷底（eps ≈ 0.018，斜壁坡度达 35°~55°，对应内角约 65°~95° 锐角/直角！）；
    - 在 r ≈ 0.78 处可叠加微幅冲压肩唇，在 r >= 1.0 处经 C2 阶跃平滑归零融入母面；
    - 返回负向内凹位移（沿内壁指向内腔的法向反方向下切 depth_m），专用于内腔高复杂度折槽。
    """
    r_arr = np.abs(np.asarray(r, dtype=np.float64))
    e = max(float(eps), 1e-4)
    norm_s = float(np.sqrt(1.0 + e * e))
    v_tip = np.maximum(0.0, 1.0 - np.sqrt(r_arr * r_arr + e * e) / norm_s)
    outer_env = smoothstep_c2(1.0 - r_arr, 0.0, 0.34)
    w_sh = wendland_c2(np.abs(r_arr - 0.78) / 0.22)
    return -float(depth_m) * (v_tip * outer_env) + float(shoulder_amp_m) * w_sh


class DomainWarper3D:
    """
    确定性 C∞ 三维多谐波域扭曲器（Deterministic Multi-Harmonic 3D Domain Warper）。

    以 6 组斜向非公度空间波叠加光滑无旋感位移场，使每一条凹槽、包边与凸台呈现自然非结构化形态。
    """

    def __init__(self, seed: int, freq_range: Tuple[float, float] = (3.2, 8.8), n_modes: int = 6) -> None:
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        dirs = rng.normal(size=(n_modes, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
        freqs = rng.uniform(freq_range[0], freq_range[1], size=(n_modes, 1))
        self.k_vecs = (dirs * freqs).astype(np.float64)  # (M, 3)
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_modes,)).astype(np.float64)
        amps = rng.normal(size=(n_modes, 3))
        amps /= np.maximum(np.linalg.norm(amps, axis=1, keepdims=True), 1e-8)
        # 按 1/sqrt(M) 归一化使总位移标准差严格对齐 amp_m
        self.a_vecs = (amps / np.sqrt(float(n_modes))).astype(np.float64)

    def warp(self, pts: np.ndarray, amp_m: float) -> np.ndarray:
        """返回施加幅值 amp_m 的域扭曲后坐标（C∞ 光滑可导）。"""
        if amp_m <= 1e-7 or len(pts) == 0:
            return pts
        p = np.asarray(pts, dtype=np.float64)
        phase = p @ self.k_vecs.T + self.phases[None, :]  # (N, M)
        disp = np.sin(phase) @ self.a_vecs                # (N, 3)
        return p + float(amp_m) * disp

    def scalar_modulation(self, pts: np.ndarray, scale: float = 0.16) -> np.ndarray:
        """返回围绕 1.0 光滑起伏的标量调制因子（用于凹槽宽度/包边厚度的非结构化渐变）。"""
        if scale <= 1e-7 or len(pts) == 0:
            return np.ones(len(pts), dtype=np.float64)
        p = np.asarray(pts, dtype=np.float64)
        phase = p @ self.k_vecs[:3].T + self.phases[None, :3]
        s = np.mean(np.sin(phase), axis=1)
        return 1.0 + float(scale) * s


# ============================================================================
# 二、Stage 1：AABB 剪枝加速的解析 C2 隐式几何原语与宏观冲压拱度扭曲
# ============================================================================

def sdf_round_box(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    r_edge: float = 0.018,
) -> np.ndarray:
    """精确轴对齐圆角长方体 SDF（棱边圆角半径 r_edge）。"""
    b0 = np.asarray(bmin, dtype=np.float64)
    b1 = np.asarray(bmax, dtype=np.float64)
    c = 0.5 * (b0 + b1)
    h = np.maximum(0.5 * (b1 - b0), 1e-4)
    r = float(min(r_edge, 0.45 * float(np.min(h))))
    qx = np.abs(X - c[0]) - (h[0] - r)
    qy = np.abs(Y - c[1]) - (h[1] - r)
    qz = np.abs(Z - c[2]) - (h[2] - r)
    out_d = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
    in_d = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    return out_d + in_d - r


def sdf_oriented_round_box(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    n_axis: np.ndarray,
    half_u: float,
    half_v: float,
    half_n: float,
    r_edge: float = 0.016,
) -> np.ndarray:
    """局部正交标架 (u, v, n) 下的精确圆角斜板/斜梁 SDF。"""
    c = np.asarray(center, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    lu = dx * ua[0] + dy * ua[1] + dz * ua[2]
    lv = dx * va[0] + dy * va[1] + dz * va[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]
    r = float(min(r_edge, 0.45 * min(half_u, half_v, half_n)))
    qu = np.abs(lu) - (half_u - r)
    qv = np.abs(lv) - (half_v - r)
    qn = np.abs(ln) - (half_n - r)
    out_d = np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2 + np.maximum(qn, 0.0) ** 2)
    in_d = np.minimum(np.maximum(qu, np.maximum(qv, qn)), 0.0)
    return out_d + in_d - r


def sdf_capsule(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
) -> np.ndarray:
    """精确 3D 胶囊体 SDF（用于光滑斜柱、加强管、塔顶拉杆、拱形肋）。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    ab = b - a
    ab2 = max(1e-9, float(np.dot(ab, ab)))
    wx, wy, wz = X - a[0], Y - a[1], Z - a[2]
    t = np.clip((wx * ab[0] + wy * ab[1] + wz * ab[2]) / ab2, 0.0, 1.0)
    d = np.sqrt((wx - t * ab[0]) ** 2 + (wy - t * ab[1]) ** 2 + (wz - t * ab[2]) ** 2)
    return d - float(radius)


def sdf_rrect_tunnel(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    n_axis: np.ndarray,
    half_u: float,
    half_v: float,
    r_corner: float,
    depth_pos: float,
    depth_neg: float,
) -> np.ndarray:
    """
    圆角矩形贯通隧道 SDF（严格限定沿 n_axis 的 [-depth_neg, +depth_pos] 区间，绝不误穿对侧壁面！）。
    """
    c = np.asarray(center, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    lu = dx * ua[0] + dy * ua[1] + dz * ua[2]
    lv = dx * va[0] + dy * va[1] + dz * va[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]

    rc = float(min(r_corner, 0.48 * min(half_u, half_v)))
    qu = np.abs(lu) - (half_u - rc)
    qv = np.abs(lv) - (half_v - rc)
    d_2d = np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2) + np.minimum(np.maximum(qu, qv), 0.0) - rc

    n_mid = 0.5 * (depth_pos - depth_neg)
    n_half = 0.5 * (depth_pos + depth_neg)
    d_n = np.abs(ln - n_mid) - n_half
    return np.maximum(d_2d, d_n)


def sdf_cylinder_tunnel(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    center: np.ndarray,
    n_axis: np.ndarray,
    radius: float,
    depth_pos: float,
    depth_neg: float,
) -> np.ndarray:
    """真圆形贯通隧道 SDF（用于工业圆孔、轮拱圆弧切口、隔框轻量化圆孔）。"""
    c = np.asarray(center, dtype=np.float64)
    na = np.asarray(n_axis, dtype=np.float64)
    na = na / max(1e-8, float(np.linalg.norm(na)))
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    ln = dx * na[0] + dy * na[1] + dz * na[2]
    rx = dx - ln * na[0]
    ry = dy - ln * na[1]
    rz = dz - ln * na[2]
    d_rad = np.sqrt(rx * rx + ry * ry + rz * rz) - float(radius)

    n_mid = 0.5 * (depth_pos - depth_neg)
    n_half = 0.5 * (depth_pos + depth_neg)
    d_n = np.abs(ln - n_mid) - n_half
    return np.maximum(d_rad, d_n)


def sdf_ellipsoid_dome(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    center: np.ndarray,
    radii: Tuple[float, float, float],
) -> np.ndarray:
    """光滑椭球穹顶近似欧氏 SDF（用于汽车减震器塔包与弧形后轮罩内拱包）。"""
    c = np.asarray(center, dtype=np.float64)
    rx, ry, rz = [max(0.02, float(v)) for v in radii]
    px = (X - c[0]) / rx
    py = (Y - c[1]) / ry
    pz = (Z - c[2]) / rz
    k0 = np.sqrt(px * px + py * py + pz * pz)
    k1 = np.sqrt((px / rx) ** 2 + (py / ry) ** 2 + (pz / rz) ** 2)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(rx, ry, rz))


class C2VoxelSculptor:
    """
    AABB 局部剪枝加速的 Stage 1 统一 C2 隐式体素雕塑场。

    仅在每个原语的局部包围盒切片内计算 SDF 并执行三次多项式 `smin_c2` / `smax_c2`，
    在 `h ≈ 20~24 mm`（~1.0~1.5M 体素）上 0.2~0.35 秒内完成整车/整舱全 C2 圆角融合！
    """

    def __init__(
        self,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        voxel_size: float = 0.022,
        max_voxels: int = 1_650_000,
    ) -> None:
        bmin = np.asarray(bbox_min, dtype=np.float64)
        bmax = np.asarray(bbox_max, dtype=np.float64)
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
        self.spacing = (
            float(self.xs[1] - self.xs[0]),
            float(self.ys[1] - self.ys[0]),
            float(self.zs[1] - self.zs[0]),
        )
        self.origin = np.array([self.xs[0], self.ys[0], self.zs[0]], dtype=np.float64)
        self.phi = np.full((self.nx, self.ny, self.nz), 1.0, dtype=np.float32)

    def _slice_for_aabb(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        pad: float,
    ) -> Optional[Tuple[slice, slice, slice, np.ndarray, np.ndarray, np.ndarray]]:
        b0 = np.asarray(bmin, dtype=np.float64) - float(pad)
        b1 = np.asarray(bmax, dtype=np.float64) + float(pad)
        ix0 = max(0, int(np.searchsorted(self.xs, b0[0], side="left")) - 1)
        ix1 = min(self.nx, int(np.searchsorted(self.xs, b1[0], side="right")) + 1)
        iy0 = max(0, int(np.searchsorted(self.ys, b0[1], side="left")) - 1)
        iy1 = min(self.ny, int(np.searchsorted(self.ys, b1[1], side="right")) + 1)
        iz0 = max(0, int(np.searchsorted(self.zs, b0[2], side="left")) - 1)
        iz1 = min(self.nz, int(np.searchsorted(self.zs, b1[2], side="right")) + 1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            return None
        sx, sy, sz = slice(ix0, ix1), slice(iy0, iy1), slice(iz0, iz1)
        X, Y, Z = np.meshgrid(self.xs[sx], self.ys[sy], self.zs[sz], indexing="ij")
        return sx, sy, sz, X, Y, Z

    def add_sdf(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        eval_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        k_smooth: float = 0.032,
        pad_extra: float = 0.06,
    ) -> None:
        """在局部 AABB 内通过严格 C2 `smin_c2` 光滑并入一个实心构件。"""
        pad = max(float(pad_extra), float(k_smooth) + 2.5 * max(self.spacing))
        sl = self._slice_for_aabb(bmin, bmax, pad)
        if sl is None:
            return
        sx, sy, sz, X, Y, Z = sl
        d_new = eval_fn(X, Y, Z)
        cur = self.phi[sx, sy, sz].astype(np.float64)
        self.phi[sx, sy, sz] = smin_c2(cur, d_new, k=k_smooth).astype(np.float32)

    def subtract_sdf(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        eval_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        k_smooth: float = 0.022,
        pad_extra: float = 0.05,
    ) -> None:
        """在局部 AABB 内通过严格 C2 `smax_c2(phi, -d_cut, k)` 光滑凿空一个孔洞或内腔。"""
        pad = max(float(pad_extra), float(k_smooth) + 2.5 * max(self.spacing))
        sl = self._slice_for_aabb(bmin, bmax, pad)
        if sl is None:
            return
        sx, sy, sz, X, Y, Z = sl
        d_cut = eval_fn(X, Y, Z)
        cur = self.phi[sx, sy, sz].astype(np.float64)
        self.phi[sx, sy, sz] = smax_c2(cur, -d_cut, k=k_smooth).astype(np.float32)

    def add_round_box(
        self,
        bmin: np.ndarray,
        bmax: np.ndarray,
        r_edge: float = 0.018,
        k_smooth: float = 0.032,
    ) -> None:
        self.add_sdf(
            bmin,
            bmax,
            lambda X, Y, Z: sdf_round_box(X, Y, Z, bmin, bmax, r_edge=r_edge),
            k_smooth=k_smooth,
        )

    def add_capsule(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        k_smooth: float = 0.032,
    ) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        bmin = np.minimum(a, b) - radius
        bmax = np.maximum(a, b) + radius
        self.add_sdf(
            bmin,
            bmax,
            lambda X, Y, Z: sdf_capsule(X, Y, Z, a, b, radius),
            k_smooth=k_smooth,
        )

    def add_oriented_round_box(
        self,
        center: np.ndarray,
        u_axis: np.ndarray,
        v_axis: np.ndarray,
        n_axis: np.ndarray,
        half_u: float,
        half_v: float,
        half_n: float,
        r_edge: float = 0.016,
        k_smooth: float = 0.030,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        ua = np.asarray(u_axis, dtype=np.float64)
        va = np.asarray(v_axis, dtype=np.float64)
        na = np.asarray(n_axis, dtype=np.float64)
        ext = np.abs(ua) * half_u + np.abs(va) * half_v + np.abs(na) * half_n
        self.add_sdf(
            c - ext,
            c + ext,
            lambda X, Y, Z: sdf_oriented_round_box(X, Y, Z, c, ua, va, na, half_u, half_v, half_n, r_edge),
            k_smooth=k_smooth,
        )

    def subtract_rrect_tunnel(
        self,
        center: np.ndarray,
        u_axis: np.ndarray,
        v_axis: np.ndarray,
        n_axis: np.ndarray,
        half_u: float,
        half_v: float,
        r_corner: float,
        depth_pos: float,
        depth_neg: float,
        k_smooth: float = 0.020,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        ua = np.asarray(u_axis, dtype=np.float64)
        va = np.asarray(v_axis, dtype=np.float64)
        na = np.asarray(n_axis, dtype=np.float64)
        c_mid = c + 0.5 * (depth_pos - depth_neg) * na
        hn = 0.5 * (depth_pos + depth_neg)
        ext = np.abs(ua) * half_u + np.abs(va) * half_v + np.abs(na) * hn
        self.subtract_sdf(
            c_mid - ext,
            c_mid + ext,
            lambda X, Y, Z: sdf_rrect_tunnel(X, Y, Z, c, ua, va, na, half_u, half_v, r_corner, depth_pos, depth_neg),
            k_smooth=k_smooth,
        )

    def subtract_cylinder_tunnel(
        self,
        center: np.ndarray,
        n_axis: np.ndarray,
        radius: float,
        depth_pos: float,
        depth_neg: float,
        k_smooth: float = 0.020,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        na = np.asarray(n_axis, dtype=np.float64)
        na = na / max(1e-8, float(np.linalg.norm(na)))
        c_mid = c + 0.5 * (depth_pos - depth_neg) * na
        hn = 0.5 * (depth_pos + depth_neg)
        ext = np.abs(na) * hn + radius
        self.subtract_sdf(
            c_mid - ext,
            c_mid + ext,
            lambda X, Y, Z: sdf_cylinder_tunnel(X, Y, Z, c, na, radius, depth_pos, depth_neg),
            k_smooth=k_smooth,
        )

    def extract_mesh(self, keep_min_ratio: float = 0.02) -> trimesh.Trimesh:
        """六面边界封口并执行 Marching Cubes 提取干净水密流形三角网格。"""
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
            kept = [c for c in comps if len(c.faces) >= min_f]
            mesh = trimesh.util.concatenate(kept)

        mesh.fix_normals()
        return mesh


# ============================================================================
# 三、全局 C∞ 宏观冲压拱度与流线微分同胚（Smooth Macro Crowning Warp）
# ============================================================================

@dataclass
class MacroCrowningWarp:
    """
    面向汽车白车身与工业多腔体的光滑可逆宏观冲压拱度扭曲（C∞ Diffeomorphism）。

    - 底部支腿附近（z <= z_floor + 0.03）位移平滑衰减归零，保证工件稳稳坐落于地面 z=0；
    - 提供统一的 `warp_points` / `warp_portals` / `warp_corner_zones`，保证所有语义锚点 100% 对齐！
    """

    hx: float
    hy: float
    z_floor: float
    z_top: float
    roof_crown_z: float = 0.036        # 顶盖横向双曲拱起幅值（m）
    side_barrel_y: float = 0.028       # 侧围腰部外凸圆润鼓度（m）
    nose_taper_y: float = 0.045        # 车头/车尾平面优雅收窄（m）
    hood_drop_z: float = 0.0           # 车头引擎盖前端柔和流线下倾（m）
    x_hood_start: float = 0.99         # 开始下倾的归一化 X 坐标（仅汽车启用）
    asymmetric_twist_y: float = 0.008  # 极轻微非对称冲压流线变化（m）

    def warp_points(self, pts: np.ndarray) -> np.ndarray:
        """将 (N, 3) 3D 点集施加严格 C∞ 光滑宏观拱度变换。"""
        p = np.asarray(pts, dtype=np.float64)
        if len(p) == 0:
            return p.copy()
        out = p.copy()
        x = p[:, 0]
        y = p[:, 1]
        z = p[:, 2]

        body_h = max(0.30, self.z_top - self.z_floor)
        # 落地支腿区平滑冻结为 0
        body_mask = smoothstep_c2(z, self.z_floor + 0.015, self.z_floor + 0.16)
        zn = np.clip((z - self.z_floor) / body_h, 0.0, 1.0)
        xn = np.clip(x / max(self.hx, 0.30), -1.15, 1.15)
        yn = np.clip(y / max(self.hy, 0.30), -1.15, 1.15)

        # 1. 顶盖圆润拱度（中央微隆、两侧轻落，随高度平滑生效）
        top_w = smoothstep_c2(zn, 0.48, 0.96)
        arch_y = np.maximum(0.0, 1.0 - yn * yn)
        arch_x = np.maximum(0.0, 1.0 - 0.55 * xn * xn)
        dz_crown = self.roof_crown_z * top_w * arch_y * arch_x

        # 2. 车头鼻部柔和流线下压（仅汽车车型启用，打造运动感/轿跑斜鼻）
        dz_hood = 0.0
        if self.hood_drop_z > 1e-5:
            hood_w = smoothstep_c2(xn, self.x_hood_start, 1.02)
            upper_w = smoothstep_c2(zn, 0.20, 0.62)
            dz_hood = -self.hood_drop_z * hood_w * upper_w

        # 3. 侧围圆润鼓腹（腰线处略外张，底裙与车顶微收）+ 前后优雅平面收窄
        mid_z_bell = 4.0 * zn * (1.0 - zn)  # 在 zn=0.5 处达峰值 1.0
        dy_barrel = self.side_barrel_y * body_mask * mid_z_bell * yn * np.maximum(0.0, 1.0 - 0.55 * xn * xn)
        end_taper = smoothstep_c2(np.abs(xn), 0.55, 1.04)
        dy_taper = -self.nose_taper_y * body_mask * end_taper * yn
        dy_wave = self.asymmetric_twist_y * body_mask * np.sin(2.4 * xn + 0.4) * np.sin(np.pi * zn)

        out[:, 1] += dy_barrel + dy_taper + dy_wave
        out[:, 2] += body_mask * (dz_crown + dz_hood)
        return out

    def warp_portals(self, portals: List[PortalSpec]) -> List[PortalSpec]:
        """同步映射全部 PortalSpec 的中心点与内腔包围盒。"""
        out: List[PortalSpec] = []
        for p in portals:
            c_new = self.warp_points(np.asarray([p.center], dtype=np.float64))[0]
            bmin_new = self.warp_points(np.asarray([p.cavity_bbox_min], dtype=np.float64))[0]
            bmax_new = self.warp_points(np.asarray([p.cavity_bbox_max], dtype=np.float64))[0]
            b0 = np.minimum(bmin_new, bmax_new)
            b1 = np.maximum(bmin_new, bmax_new)
            out.append(
                PortalSpec(
                    portal_id=p.portal_id,
                    name=p.name,
                    shape=p.shape,
                    center=[float(v) for v in c_new],
                    entry_normal=list(p.entry_normal),
                    tangent_u=list(p.tangent_u),
                    tangent_v=list(p.tangent_v),
                    width=float(p.width),
                    height=float(p.height),
                    wall_thickness=float(p.wall_thickness),
                    cavity_depth=float(p.cavity_depth),
                    cavity_bbox_min=[float(v) for v in b0],
                    cavity_bbox_max=[float(v) for v in b1],
                )
            )
        return out

    def warp_corner_zones(self, corners: List[InteriorCornerZone]) -> List[InteriorCornerZone]:
        """同步映射全部结构化内折角锚区。"""
        out: List[InteriorCornerZone] = []
        for cz in corners:
            p0 = self.warp_points(np.asarray([cz.p0], dtype=np.float64))[0]
            p1 = self.warp_points(np.asarray([cz.p1], dtype=np.float64))[0]
            lb = (
                self.warp_points(np.asarray([cz.l_bend_point], dtype=np.float64))[0].tolist()
                if cz.l_bend_point is not None
                else None
            )
            out.append(
                InteriorCornerZone(
                    name=cz.name,
                    p0=[float(v) for v in p0],
                    p1=[float(v) for v in p1],
                    bisector_in=list(cz.bisector_in),
                    wall_normal_a=list(cz.wall_normal_a),
                    wall_normal_b=list(cz.wall_normal_b),
                    corner_side=list(cz.corner_side),
                    is_interior=cz.is_interior,
                    prefer_cross_body=cz.prefer_cross_body,
                    l_bend_point=lb,
                )
            )
        return out


# ============================================================================
# 四、六大制造工艺微细节原语定义（Manufacturing Micro-Feature Primitives）
# ============================================================================

@dataclass
class HemmingBeadSpec:
    """F1：包边圆润突起 + 两端收尾光滑内凹过渡（Hemming Flange Bead & End Recess）。"""

    name: str
    polyline: np.ndarray                 # (K, 3) 沿窗框/门框/轮拱/舱口边缘的光滑曲线段
    preferred_normal: Optional[np.ndarray] = None  # 所在钣金面的主导法向（None 表示曲面全向生效）
    bead_amp_m: float = 0.015            # 主段圆润向外突起高度（+11 ~ +18 mm）
    bead_half_width_m: float = 0.036     # 突起半宽（26 ~ 44 mm）
    recess_amp_m: float = 0.014          # 包边收尾端内凹深度（-10 ~ -16 mm）
    recess_radius_m: float = 0.048       # 收尾内凹水滴状影响半径（m）
    ramp_len_m: float = 0.070            # 两端平滑渐消过渡长度（m）
    warp_amp_m: float = 0.011            # 非结构化域扭曲幅值（m）


@dataclass
class StampedChannelSpec:
    """F2 / F4：底板座椅滑轨凹槽（带拉延肩唇与水滴渐消收口）、冲压加强筋或车身腰线特征筋。"""

    name: str
    polyline: np.ndarray                 # (K, 3) 槽/筋中心线
    preferred_normal: Optional[np.ndarray] = None
    amp_m: float = -0.021                # 负值=凹槽（-14~-26 mm），正值=加强筋/特征棱（+10~+20 mm）
    shoulder_amp_m: float = 0.006        # 伴生拉延肩唇（凹槽配正肩唇，凸筋配微负脚谷）
    half_width_m: float = 0.068          # 整体剖面半宽（m）
    end_taper_m: float = 0.110           # 首尾水滴状 C2 渐消收口长度（m）
    warp_amp_m: float = 0.014            # 非结构化域扭曲幅值（m）
    emboss_backside: bool = False        # 若为 True，钣金背面同步微幅冲压回响，绝不减薄壁厚！
    inner_ratio: float = 0.66


@dataclass
class OrganicBossDimpleSpec:
    """F3：非结构化安装凸台与同心/偏心螺栓定位压窝（Mounting Boss & Locator Dimple）。"""

    name: str
    center: np.ndarray                   # (3,) 凸台中心
    preferred_normal: Optional[np.ndarray]
    tangent_u: np.ndarray                # (3,) 主切轴
    tangent_v: np.ndarray                # (3,) 副切轴
    radius_u_m: float = 0.105            # 椭圆/扭曲轮廓长半轴
    radius_v_m: float = 0.078            # 短半轴
    boss_amp_m: float = 0.016            # 凸台高度（+10 ~ +20 mm）
    dimple_amp_m: float = 0.011          # 内部定位压窝深度（-6 ~ -14 mm）
    dimple_radius_m: float = 0.042       # 定位压窝半径
    dimple_offset_uv: Tuple[float, float] = (0.0, 0.0)
    warp_amp_m: float = 0.014


@dataclass
class UndulationSpec:
    """F5：洞口归零的多频各向异性低幅曲面微起伏场（Band-Limited Multi-Frequency Undulation）。"""

    seed: int
    amp_m: float = 0.0065                # ±4 ~ ±10 mm
    wavelengths_m: Tuple[float, ...] = (0.40, 0.25, 0.16)
    portal_clear_margin_m: float = 0.055


@dataclass
class SharpInteriorCreaseSpec:
    """F7（v5.1）：内腔锐角/直角 V 型深折槽（仅作用于内腔壁面，构造高难尖锐内凹加工路径谷底）。"""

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
    """F8（v5.1）：内腔专属高频折纸/锐折微瓦楞场（短波长 60~130mm，严格内腔门控，绝不影响丝滑外表面！）。"""

    seed: int
    cavity_center: np.ndarray
    amp_m: float = 0.014
    wavelengths_m: Tuple[float, ...] = (0.122, 0.084, 0.062)
    portal_clear_margin_m: float = 0.060


@dataclass
class MicroDetailPlan:
    """单个程序化 3D 工件的完整 v5 / v5.1 工艺微细节配方。"""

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
            len(self.hemming_beads)
            + len(self.stamped_channels)
            + len(self.boss_dimples)
            + len(self.sharp_interior_creases)
            + (1 if self.undulation is not None else 0)
            + (1 if self.interior_corrugation is not None else 0)
        )


# ============================================================================
# 五、曲线段精确投影与六大工艺微细节解析位移评估器
# ============================================================================

def _project_points_to_polyline(
    pts: np.ndarray,
    polyline: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    向量化计算点集 pts (N, 3) 到折线 polyline (K, 3) 的最近垂直距离 d_perp 与弧长参数 s。

    返回：(d_perp (N,), s_param (N,), total_arc_len)
    """
    poly = np.asarray(polyline, dtype=np.float64)
    if len(poly) < 2 or len(pts) == 0:
        return np.full(len(pts), 1e6, dtype=np.float64), np.zeros(len(pts), dtype=np.float64), 0.0

    segs = np.diff(poly, axis=0)  # (S, 3)
    seg_lens = np.linalg.norm(segs, axis=1)  # (S,)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    tot_len = float(cum_s[-1])

    best_d2 = np.full(len(pts), 1e12, dtype=np.float64)
    best_s = np.zeros(len(pts), dtype=np.float64)

    for i in range(len(segs)):
        L = float(seg_lens[i])
        if L < 1e-8:
            continue
        a = poly[i]
        ab = segs[i]
        w = pts - a[None, :]
        t = np.clip((w @ ab) / (L * L), 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        diff = pts - proj
        d2 = np.sum(diff * diff, axis=1)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_s[better] = cum_s[i] + t[better] * L

    return np.sqrt(best_d2), best_s, tot_len


def _compute_side_gate(
    v_normals: np.ndarray,
    preferred_normal: Optional[np.ndarray],
) -> np.ndarray:
    """根据顶点法向与面板主导法向的夹角计算平滑 C2 单面选通权重（防止拉穿薄壁背面）。"""
    if preferred_normal is None:
        return np.ones(len(v_normals), dtype=np.float64)
    pn = np.asarray(preferred_normal, dtype=np.float64)
    pn /= max(1e-8, float(np.linalg.norm(pn)))
    cos_a = v_normals @ pn
    return smoothstep_c2(cos_a, 0.08, 0.55)


def compute_portal_throat_masks(
    verts: np.ndarray,
    portals: List[PortalSpec],
    undulation_margin_m: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算所有顶点的两组严格 C2 孔洞喉颈保护掩码：
    1. `mask_bore`: 仅在孔洞内壁喉道中平滑归零（允许 F1 包边卷唇紧贴洞口边缘外侧面板生效，绝不缩孔！）；
    2. `mask_wide`: 在孔洞内壁及洞缘外延 undulation_margin_m 范围内平滑归零（保护 F5 起伏场不侵占穿洞净空）。
    """
    n = len(verts)
    mask_bore = np.ones(n, dtype=np.float64)
    mask_wide = np.ones(n, dtype=np.float64)
    if not portals or n == 0:
        return mask_bore, mask_wide

    for p in portals:
        c = np.asarray(p.center, dtype=np.float64)
        ua = np.asarray(p.tangent_u, dtype=np.float64)
        va = np.asarray(p.tangent_v, dtype=np.float64)
        na = np.asarray(p.entry_normal, dtype=np.float64)
        ua /= max(1e-8, float(np.linalg.norm(ua)))
        va /= max(1e-8, float(np.linalg.norm(va)))
        na /= max(1e-8, float(np.linalg.norm(na)))

        rel = verts - c[None, :]
        lu = rel @ ua
        lv = rel @ va
        ln = rel @ na

        hw = 0.5 * float(p.width)
        hh = 0.5 * float(p.height)
        wt_half = max(0.05, 0.5 * float(p.wall_thickness))

        if p.shape == "circle":
            d_2d = np.sqrt(lu * lu + lv * lv) - max(hw, hh)
        else:
            rc = min(0.06, 0.25 * min(hw, hh))
            qu = np.abs(lu) - (hw - rc)
            qv = np.abs(lv) - (hh - rc)
            d_2d = np.sqrt(np.maximum(qu, 0.0) ** 2 + np.maximum(qv, 0.0) ** 2) + np.minimum(np.maximum(qu, qv), 0.0) - rc

        # 距离孔洞所在壁厚带的距离（在壁厚内部为负或极小）
        in_wall_band = 1.0 - smoothstep_c2(np.abs(ln), wt_half + 0.02, wt_half + 0.09)
        # 紧喉保护（d_2d <= 0.008 处归零，0.028 处恢复为 1）
        m_b = 1.0 - in_wall_band * (1.0 - smoothstep_c2(d_2d, 0.006, 0.026))
        # 宽边保护（供 F5 微起伏场使用）
        m_w = 1.0 - in_wall_band * (1.0 - smoothstep_c2(d_2d, undulation_margin_m * 0.45, undulation_margin_m + 0.045))
        mask_bore = np.minimum(mask_bore, m_b)
        mask_wide = np.minimum(mask_wide, m_w)

    return mask_bore, mask_wide


def evaluate_micro_detail_field(
    verts: np.ndarray,
    v_normals: np.ndarray,
    plan: MicroDetailPlan,
    portals: List[PortalSpec],
    warper: DomainWarper3D,
    detail_strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    在顶点集上精确向量化评估 F1~F8 工艺微细节法向位移场（外表面严守 C2，内腔支持高频尖锐/锐角细节）。

    返回：(disp_vec (N, 3) 世界空间位移向量, active_mask (N,) bool 活跃微细节区, sharp_mask (N,) bool 需保锐内腔区)
    """
    n = len(verts)
    disp_vec = np.zeros((n, 3), dtype=np.float64)
    active_mask = np.zeros(n, dtype=bool)
    sharp_mask = np.zeros(n, dtype=bool)
    if n == 0 or detail_strength <= 1e-6:
        return disp_vec, active_mask, sharp_mask

    ds = float(detail_strength)
    u_margin = plan.undulation.portal_clear_margin_m if plan.undulation is not None else 0.055
    mask_bore, mask_wide = compute_portal_throat_masks(verts, portals, undulation_margin_m=u_margin)

    # ------------------------------------------------------------------
    # F1: 包边圆润突起 + 两端收尾光滑内凹过渡（Hemming Bead & End Recess）
    # ------------------------------------------------------------------
    for hb in plan.hemming_beads:
        poly = np.asarray(hb.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = max(hb.bead_half_width_m, hb.recess_radius_m * 1.8) + hb.warp_amp_m + 0.06
        bmin = poly.min(axis=0) - pad
        bmax = poly.max(axis=0) + pad
        cand = np.all((verts >= bmin[None, :]) & (verts <= bmax[None, :]), axis=1)
        idx = np.nonzero(cand)[0]
        if len(idx) == 0:
            continue

        pts_sub = verts[idx]
        vn_sub = v_normals[idx]
        pts_w = warper.warp(pts_sub, hb.warp_amp_m)
        w_mod = warper.scalar_modulation(pts_sub, scale=0.14)

        d_perp, s_par, L_tot = _project_points_to_polyline(pts_w, poly)
        if L_tot < 1e-4:
            continue

        # 1) 主体圆润包边突起（沿曲线两端 C2 渐消）
        ramp = min(hb.ramp_len_m, 0.34 * L_tot)
        end_env = smoothstep_c2(s_par, 0.0, ramp) * smoothstep_c2(L_tot - s_par, 0.0, ramp)
        rad_bead = d_perp / np.maximum(hb.bead_half_width_m * w_mod, 0.010)
        delta_bead = (hb.bead_amp_m * ds) * wendland_c2(rad_bead) * end_env

        # 2) 包边两端的收尾光滑内凹压窝（沿切线外延呈水滴状 C2 凹陷！）
        delta_recess = np.zeros(len(idx), dtype=np.float64)
        t_start = poly[1] - poly[0]
        t_start /= max(1e-8, float(np.linalg.norm(t_start)))
        t_end = poly[-1] - poly[-2]
        t_end /= max(1e-8, float(np.linalg.norm(t_end)))
        end_specs = [
            (poly[0] - t_start * (0.18 * hb.recess_radius_m), -t_start),
            (poly[-1] + t_end * (0.18 * hb.recess_radius_m), t_end),
        ]
        for p_end, t_dir in end_specs:
            rel_e = pts_w - p_end[None, :]
            proj_t = rel_e @ t_dir
            perp_v = rel_e - proj_t[:, None] * t_dir[None, :]
            # 水滴状各向异性度量：沿切线方向拉长 1.55x，更符合金属压边收尾形态
            r_eff = np.sqrt((proj_t / (1.55 * hb.recess_radius_m)) ** 2 + np.sum(perp_v * perp_v, axis=1) / (hb.recess_radius_m ** 2))
            delta_recess -= (hb.recess_amp_m * ds) * wendland_c2(r_eff)

        gate = _compute_side_gate(vn_sub, hb.preferred_normal) * mask_bore[idx]
        total_d = (delta_bead + delta_recess) * gate
        disp_vec[idx] += total_d[:, None] * vn_sub
        active_mask[idx] |= (rad_bead < 1.25) | (np.abs(delta_recess) > 1e-4)

    # ------------------------------------------------------------------
    # F2 & F4: 座椅滑轨凹槽（带肩唇水滴收口）、加强筋与腰线特征筋
    # ------------------------------------------------------------------
    for ch in plan.stamped_channels:
        poly = np.asarray(ch.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = ch.half_width_m + ch.warp_amp_m + 0.05
        bmin = poly.min(axis=0) - pad
        bmax = poly.max(axis=0) + pad
        cand = np.all((verts >= bmin[None, :]) & (verts <= bmax[None, :]), axis=1)
        idx = np.nonzero(cand)[0]
        if len(idx) == 0:
            continue

        pts_sub = verts[idx]
        vn_sub = v_normals[idx]
        pts_w = warper.warp(pts_sub, ch.warp_amp_m)
        w_mod = warper.scalar_modulation(pts_sub, scale=0.14)

        d_perp, s_par, L_tot = _project_points_to_polyline(pts_w, poly)
        if L_tot < 1e-4:
            continue

        taper = min(ch.end_taper_m, 0.36 * L_tot)
        # 首尾水滴收口（沿弧长两端同时渐收宽度与深度，绝非直切方槽！）
        len_env = smoothstep_c2(s_par, 0.0, taper) * smoothstep_c2(L_tot - s_par, 0.0, taper)
        eff_hw = np.maximum(ch.half_width_m * w_mod * (0.65 + 0.35 * len_env), 0.015)
        r_prof = d_perp / eff_hw
        prof = stamped_trough_profile_c2(
            r_prof,
            amp_m=ch.amp_m * ds,
            shoulder_amp_m=ch.shoulder_amp_m * ds,
            inner_ratio=ch.inner_ratio,
        ) * len_env

        gate_front = _compute_side_gate(vn_sub, ch.preferred_normal)
        m_p = mask_bore[idx]
        disp_vec[idx] += (prof * gate_front * m_p)[:, None] * vn_sub

        # 可选薄板冲压背面温和回响（保持板厚不减薄）
        if ch.emboss_backside and ch.preferred_normal is not None:
            pn = np.asarray(ch.preferred_normal, dtype=np.float64)
            pn /= max(1e-8, float(np.linalg.norm(pn)))
            gate_back = smoothstep_c2(-(vn_sub @ pn), 0.25, 0.70)
            # 背面沿与正面相同世界方向移动 0.45 倍（即背面向外微鼓起）
            disp_vec[idx] += (0.45 * prof * gate_back * m_p)[:, None] * pn[None, :]

        active_mask[idx] |= (r_prof < 1.18)

    # ------------------------------------------------------------------
    # F3: 非结构化安装凸台与同心/偏心定位压窝（Mounting Bosses & Dimples）
    # ------------------------------------------------------------------
    for bd in plan.boss_dimples:
        c = np.asarray(bd.center, dtype=np.float64)
        max_r = max(bd.radius_u_m, bd.radius_v_m) + bd.warp_amp_m + 0.04
        cand = np.all(np.abs(verts - c[None, :]) <= max_r, axis=1)
        idx = np.nonzero(cand)[0]
        if len(idx) == 0:
            continue

        pts_sub = verts[idx]
        vn_sub = v_normals[idx]
        pts_w = warper.warp(pts_sub, bd.warp_amp_m)

        ua = np.asarray(bd.tangent_u, dtype=np.float64)
        va = np.asarray(bd.tangent_v, dtype=np.float64)
        ua /= max(1e-8, float(np.linalg.norm(ua)))
        va /= max(1e-8, float(np.linalg.norm(va)))
        na = np.cross(ua, va)
        na /= max(1e-8, float(np.linalg.norm(na)))

        rel = pts_w - c[None, :]
        lu = rel @ ua
        lv = rel @ va
        ln = rel @ na

        # 仅作用于当前面板厚度带附近，防止穿透到另一侧舱室
        slab_gate = 1.0 - smoothstep_c2(np.abs(ln), 0.055, 0.13)
        r_boss = np.sqrt((lu / max(bd.radius_u_m, 0.02)) ** 2 + (lv / max(bd.radius_v_m, 0.02)) ** 2)
        d_boss = (bd.boss_amp_m * ds) * wendland_c2(r_boss)

        du = lu - bd.dimple_offset_uv[0]
        dv = lv - bd.dimple_offset_uv[1]
        r_dimp = np.sqrt(du * du + dv * dv) / max(bd.dimple_radius_m, 0.015)
        d_dimp = -(bd.dimple_amp_m * ds) * wendland_c2(r_dimp)

        gate = _compute_side_gate(vn_sub, bd.preferred_normal) * slab_gate * mask_bore[idx]
        disp_vec[idx] += ((d_boss + d_dimp) * gate)[:, None] * vn_sub
        active_mask[idx] |= (r_boss < 1.18) | (r_dimp < 1.25)

    # ------------------------------------------------------------------
    # F5: 多频各向异性低幅曲面微起伏（严格受孔洞喉颈归零掩码保护）
    # ------------------------------------------------------------------
    if plan.undulation is not None and plan.undulation.amp_m > 1e-6:
        u_rng = np.random.default_rng(int(plan.undulation.seed) & 0x7FFFFFFF)
        pts_u = warper.warp(verts, amp_m=0.024)
        wave_sum = np.zeros(n, dtype=np.float64)
        w_total = 0.0
        for oi, wl in enumerate(plan.undulation.wavelengths_m):
            k_mag = 2.0 * np.pi / max(0.06, float(wl))
            weight = 0.62 ** oi
            for _ in range(2):
                d_vec = u_rng.normal(size=3)
                d_vec /= max(1e-8, float(np.linalg.norm(d_vec)))
                ph = float(u_rng.uniform(0.0, 2.0 * np.pi))
                wave_sum += weight * np.sin((pts_u @ d_vec) * k_mag + ph)
                w_total += weight
        wave_norm = wave_sum / max(w_total, 1e-6)
        # 底部落地支脚处平滑归零，保证平稳落地
        z_min = float(np.min(verts[:, 2]))
        floor_gate = smoothstep_c2(verts[:, 2], z_min + 0.04, z_min + 0.22)
        d_und = (plan.undulation.amp_m * ds) * wave_norm * mask_wide * floor_gate
        disp_vec += d_und[:, None] * v_normals

    # ------------------------------------------------------------------
    # F7 (v5.1): 内腔锐角/直角 V 型尖锐折槽（Sharp Interior V-Creases）
    # ------------------------------------------------------------------
    for sc in plan.sharp_interior_creases:
        poly = np.asarray(sc.polyline, dtype=np.float64)
        if len(poly) < 2:
            continue
        pad = sc.half_width_m + sc.warp_amp_m + 0.045
        bmin = poly.min(axis=0) - pad
        bmax = poly.max(axis=0) + pad
        cand = np.all((verts >= bmin[None, :]) & (verts <= bmax[None, :]), axis=1)
        idx = np.nonzero(cand)[0]
        if len(idx) == 0:
            continue

        pts_sub = verts[idx]
        vn_sub = v_normals[idx]
        pts_w = warper.warp(pts_sub, sc.warp_amp_m)
        d_perp, s_par, L_tot = _project_points_to_polyline(pts_w, poly)
        if L_tot < 1e-4:
            continue

        taper = min(sc.end_taper_m, 0.30 * L_tot)
        len_env = smoothstep_c2(s_par, 0.0, taper) * smoothstep_c2(L_tot - s_par, 0.0, taper)
        r_prof = d_perp / max(sc.half_width_m, 0.012)
        prof = sharp_v_crease_profile(
            r_prof,
            depth_m=sc.depth_m * ds,
            shoulder_amp_m=sc.shoulder_amp_m * ds,
            eps=sc.eps,
        ) * len_env

        gate = _compute_side_gate(vn_sub, sc.preferred_normal) * mask_bore[idx]
        d_val = prof * gate
        disp_vec[idx] += d_val[:, None] * vn_sub
        in_v = (r_prof < 1.20) & (gate > 0.15)
        active_mask[idx] |= in_v
        sharp_mask[idx] |= (r_prof < 0.72) & (gate > 0.25)

    # ------------------------------------------------------------------
    # F8 (v5.1): 内腔专属高频锐折微瓦楞场（仅在内壁生效，外表面严格归零！）
    # ------------------------------------------------------------------
    if plan.interior_corrugation is not None and plan.interior_corrugation.amp_m > 1e-6:
        ic = plan.interior_corrugation
        c_cav = np.asarray(ic.cavity_center, dtype=np.float64)
        to_cav = c_cav[None, :] - verts
        tc_norm = np.maximum(np.linalg.norm(to_cav, axis=1, keepdims=True), 1e-6)
        to_cav_u = to_cav / tc_norm
        # 严格内壁法向门控：仅当法向指向腔体内部时平滑开启，外表面 100% 为 0！
        int_gate = smoothstep_c2(np.sum(v_normals * to_cav_u, axis=1), 0.12, 0.42)
        if np.any(int_gate > 0.02):
            _, mask_ic = compute_portal_throat_masks(verts, portals, undulation_margin_m=ic.portal_clear_margin_m)
            ic_rng = np.random.default_rng(int(ic.seed) & 0x7FFFFFFF)
            pts_ic = warper.warp(verts, amp_m=0.015)
            fold_sum = np.zeros(n, dtype=np.float64)
            w_ic = 0.0
            for oi, wl in enumerate(ic.wavelengths_m):
                k_mag = 2.0 * np.pi / max(0.04, float(wl))
                weight = 0.68 ** oi
                for _ in range(2):
                    d_vec = ic_rng.normal(size=3)
                    d_vec /= max(1e-8, float(np.linalg.norm(d_vec)))
                    ph = float(ic_rng.uniform(0.0, 2.0 * np.pi))
                    # 锐折三角/绝对值正弦波：产生高频率尖锐折谷与锐角微脊（波长 62~128mm！）
                    tri_wave = 1.0 - 2.0 * np.abs(np.sin(0.5 * ((pts_ic @ d_vec) * k_mag + ph)))
                    fold_sum += weight * tri_wave
                    w_ic += weight
            fold_norm = fold_sum / max(w_ic, 1e-6)
            z_min_ic = float(np.min(verts[:, 2]))
            fl_gate_ic = smoothstep_c2(verts[:, 2], z_min_ic + 0.05, z_min_ic + 0.20)
            d_ic = (ic.amp_m * ds) * fold_norm * int_gate * mask_ic * fl_gate_ic
            disp_vec += d_ic[:, None] * v_normals
            strong_ic = (int_gate > 0.40) & (mask_ic > 0.40) & (np.abs(d_ic) > 0.0025)
            active_mask |= strong_ic
            sharp_mask |= strong_ic

    return disp_vec, active_mask, sharp_mask


# ============================================================================
# 六、红绿协调局部细节区自适应细分 + 雅可比防自交位移精修
# ============================================================================

def subdivide_active_detail_regions(
    mesh: trimesh.Trimesh,
    active_vertex_mask: np.ndarray,
    target_edge_m: float = 0.014,
    max_faces: int = 78000,
) -> trimesh.Trimesh:
    """
    无裂缝红绿协调三角形自适应细分（Conforming Red-Green Local Subdivision）。

    仅对处于工艺微细节活跃区且边长 > target_edge_m 的三角形执行 1-to-4 细化，
    并对相邻过渡三角形自动执行 1-to-3 / 1-to-2 绿边闭合，100% 保持流形水密且无 T 型裂缝！
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(F) == 0 or len(F) >= max_faces or not np.any(active_vertex_mask):
        return mesh

    # 标记所有至少一个端点处于活跃细节区且长度超过 target_edge_m 的无向边
    e01 = np.sort(F[:, [0, 1]], axis=1)
    e12 = np.sort(F[:, [1, 2]], axis=1)
    e20 = np.sort(F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    n_v = len(V)
    keys = all_e[:, 0] * np.int64(n_v) + all_e[:, 1]
    uniq_keys, first_idx = np.unique(keys, return_index=True)
    uniq_e = all_e[first_idx]

    e_lens = np.linalg.norm(V[uniq_e[:, 0]] - V[uniq_e[:, 1]], axis=1)
    e_active = (active_vertex_mask[uniq_e[:, 0]] | active_vertex_mask[uniq_e[:, 1]]) & (e_lens > float(target_edge_m))
    split_e_ids = np.nonzero(e_active)[0]
    if len(split_e_ids) == 0:
        return mesh

    # 控制总面数上限：若待分边过多，按边长降序仅细分最粗的那批活跃边
    max_new_edges = max(500, int((max_faces - len(F)) * 0.48))
    if len(split_e_ids) > max_new_edges:
        top_ord = np.argsort(-e_lens[split_e_ids])[:max_new_edges]
        split_e_ids = np.sort(split_e_ids[top_ord])

    split_edges = uniq_e[split_e_ids]
    mid_pts = 0.5 * (V[split_edges[:, 0]] + V[split_edges[:, 1]])
    new_V = np.vstack([V, mid_pts])

    # 建立 (u, v) -> midpoint_vertex_id 查表数组（通过排序键向量化二分查找，零 Python 循环！）
    split_keys = uniq_keys[split_e_ids]
    mid_vids = np.arange(n_v, n_v + len(split_edges), dtype=np.int64)

    def _lookup_mid(ea: np.ndarray, eb: np.ndarray) -> np.ndarray:
        lo = np.minimum(ea, eb)
        hi = np.maximum(ea, eb)
        k = lo * np.int64(n_v) + hi
        pos = np.searchsorted(split_keys, k)
        pos_c = np.minimum(pos, len(split_keys) - 1)
        hit = split_keys[pos_c] == k
        return np.where(hit, mid_vids[pos_c], -1)

    m01 = _lookup_mid(F[:, 0], F[:, 1])
    m12 = _lookup_mid(F[:, 1], F[:, 2])
    m20 = _lookup_mid(F[:, 2], F[:, 0])

    s01 = m01 >= 0
    s12 = m12 >= 0
    s20 = m20 >= 0
    cnt = s01.astype(np.int32) + s12.astype(np.int32) + s20.astype(np.int32)

    out_faces: List[np.ndarray] = []

    # Case 0: 无细分边，原样保留
    c0 = cnt == 0
    if np.any(c0):
        out_faces.append(F[c0])

    # Case 3: 三边全分 -> 4 个标准子三角形
    c3 = cnt == 3
    if np.any(c3):
        a, b, c = F[c3, 0], F[c3, 1], F[c3, 2]
        ab, bc, ca = m01[c3], m12[c3], m20[c3]
        out_faces.append(np.column_stack([a, ab, ca]))
        out_faces.append(np.column_stack([ab, b, bc]))
        out_faces.append(np.column_stack([ca, bc, c]))
        out_faces.append(np.column_stack([ab, bc, ca]))

    # Case 1: 仅分 1 边 -> 2 个绿边闭合子三角形
    for mask_1, (i0, i1, i2), m_arr in [
        ((cnt == 1) & s01, (0, 1, 2), m01),
        ((cnt == 1) & s12, (1, 2, 0), m12),
        ((cnt == 1) & s20, (2, 0, 1), m20),
    ]:
        if np.any(mask_1):
            a, b, c = F[mask_1, i0], F[mask_1, i1], F[mask_1, i2]
            m = m_arr[mask_1]
            out_faces.append(np.column_stack([a, m, c]))
            out_faces.append(np.column_stack([m, b, c]))

    # Case 2: 分 2 边 -> 3 个闭合子三角形（选较短对角线切分四边形保证三角形质量！）
    for mask_2, (i0, i1, i2), m_a, m_b in [
        ((cnt == 2) & s01 & s12, (1, 2, 0), m12, m01),  # 顶点 i0=1 的两侧边 (1,2) 与 (0,1) 被分
        ((cnt == 2) & s12 & s20, (2, 0, 1), m20, m12),
        ((cnt == 2) & s20 & s01, (0, 1, 2), m01, m20),
    ]:
        if np.any(mask_2):
            v0, v1, v2 = F[mask_2, i0], F[mask_2, i1], F[mask_2, i2]
            ma = m_a[mask_2]  # 在 (v0, v1) 上
            mb = m_b[mask_2]  # 在 (v2, v0) 上
            out_faces.append(np.column_stack([v0, ma, mb]))
            # 比较对角线 (ma, v2) 与 (mb, v1) 长度
            d_a2 = np.sum((new_V[ma] - new_V[v2]) ** 2, axis=1)
            d_b1 = np.sum((new_V[mb] - new_V[v1]) ** 2, axis=1)
            use_a2 = d_a2 <= d_b1
            if np.any(use_a2):
                out_faces.append(np.column_stack([ma[use_a2], v1[use_a2], v2[use_a2]]))
                out_faces.append(np.column_stack([ma[use_a2], v2[use_a2], mb[use_a2]]))
            if np.any(~use_a2):
                u = ~use_a2
                out_faces.append(np.column_stack([ma[u], v1[u], mb[u]]))
                out_faces.append(np.column_stack([mb[u], v1[u], v2[u]]))

    res = trimesh.Trimesh(vertices=new_V, faces=np.vstack(out_faces), process=False)
    res.fix_normals()
    return res


def _smooth_vertex_normals(mesh: trimesh.Trimesh, iterations: int = 2) -> np.ndarray:
    """对顶点法向执行轻度邻域正则化，防止圆角折痕处的位移尖刺与折叠。"""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    vn = np.asarray(mesh.vertex_normals, dtype=np.float64).copy()
    n_v = len(V)
    if n_v == 0 or len(F) == 0:
        return vn
    u = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    v = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    deg = np.bincount(u, minlength=n_v).astype(np.float64) + np.bincount(v, minlength=n_v).astype(np.float64)
    deg = np.maximum(deg, 1.0)
    for _ in range(iterations):
        nb = np.zeros_like(vn)
        for d in range(3):
            nb[:, d] = (
                np.bincount(u, weights=vn[v, d], minlength=n_v)
                + np.bincount(v, weights=vn[u, d], minlength=n_v)
            ) / deg
        vn = 0.52 * vn + 0.48 * nb
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    return vn


def _compute_local_edge_scale(mesh: trimesh.Trimesh) -> np.ndarray:
    """计算每个顶点的平均邻接边长（用于雅可比防自交位移限幅）。"""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    n_v = len(V)
    u = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    v = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    elen = np.linalg.norm(V[u] - V[v], axis=1)
    esum = np.bincount(u, weights=elen, minlength=n_v) + np.bincount(v, weights=elen, minlength=n_v)
    ecnt = np.bincount(u, minlength=n_v) + np.bincount(v, minlength=n_v)
    return esum / np.maximum(ecnt.astype(np.float64), 1.0)


def compute_surface_detail_audit(
    mesh: trimesh.Trimesh,
    disp_magnitudes_m: Optional[np.ndarray] = None,
    num_mfg_features: int = 0,
) -> Dict[str, float]:
    """
    计算 v5 网格的表面光滑度与微细节量化审计指标：
    - `detail_displacement_rms_mm`: 微细节位移均方根（mm）；
    - `sharp_edge_ratio`: 尖锐直角/硬棱边（二面角 >= 55°）长度占比；
    - `mean_curvature_p90`: 离散平均曲率绝对值的 90% 分位数（1/m）；
    - `num_mfg_features`: 施加的制造工艺微细节特征总数。
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(V) < 8 or len(F) < 8:
        return {
            "detail_displacement_rms_mm": 0.0,
            "sharp_edge_ratio": 0.0,
            "mean_curvature_p90": 0.0,
            "num_mfg_features": int(num_mfg_features),
        }

    # 1. 按边长加权的尖锐边（二面角 >= 55°）占比（全局 + 独立拆分外表面 vs 内腔表面！）
    adj_f = mesh.face_adjacency
    adj_e = mesh.face_adjacency_edges
    ext_sharp_ratio = 0.0
    int_sharp_ratio = 0.0
    if len(adj_f) > 0:
        fn = np.asarray(mesh.face_normals, dtype=np.float64)
        dots = np.clip(np.sum(fn[adj_f[:, 0]] * fn[adj_f[:, 1]], axis=1), -1.0, 1.0)
        angs_deg = np.rad2deg(np.arccos(dots))
        elens = np.linalg.norm(V[adj_e[:, 0]] - V[adj_e[:, 1]], axis=1)
        tot_el = float(np.sum(elens))
        sharp_mask_e = angs_deg >= 55.0
        sharp_el = float(np.sum(elens[sharp_mask_e]))
        sharp_ratio = sharp_el / max(tot_el, 1e-8)

        # 区分外表面棱边（边中点法向背离工件中心）与内腔棱边（法向指向工件中心）
        cen_bb = 0.5 * (V.min(axis=0) + V.max(axis=0))
        e_mid = 0.5 * (V[adj_e[:, 0]] + V[adj_e[:, 1]])
        e_nrm = 0.5 * (fn[adj_f[:, 0]] + fn[adj_f[:, 1]])
        is_ext_e = np.sum(e_nrm * (e_mid - cen_bb[None, :]), axis=1) >= 0.0
        ext_tot = float(np.sum(elens[is_ext_e]))
        int_tot = float(np.sum(elens[~is_ext_e]))
        ext_sharp_ratio = float(np.sum(elens[is_ext_e & sharp_mask_e])) / max(ext_tot, 1e-8) if ext_tot > 1e-6 else sharp_ratio
        int_sharp_ratio = float(np.sum(elens[(~is_ext_e) & sharp_mask_e])) / max(int_tot, 1e-8) if int_tot > 1e-6 else 0.0
    else:
        sharp_ratio = 0.0

    # 2. 离散拉普拉斯平均曲率估计 H ≈ 2 * |L(v)| / l_avg^2 (1/m)
    u = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    v = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    n_v = len(V)
    deg = np.bincount(u, minlength=n_v).astype(np.float64) + np.bincount(v, minlength=n_v).astype(np.float64)
    nb_mean = np.zeros_like(V)
    for d in range(3):
        nb_mean[:, d] = (
            np.bincount(u, weights=V[v, d], minlength=n_v)
            + np.bincount(v, weights=V[u, d], minlength=n_v)
        ) / np.maximum(deg, 1.0)
    l_avg = _compute_local_edge_scale(mesh)
    lap_norm = np.linalg.norm(V - nb_mean, axis=1)
    h_est = 2.0 * lap_norm / np.maximum(l_avg * l_avg, 1e-5)
    curv_p90 = float(np.percentile(h_est, 90.0))

    # 3. 活跃工艺微细节区位移 RMS（mm，过滤未改造的纯背景底面，真实反映 F1~F5 雕塑幅值！）
    if disp_magnitudes_m is not None and len(disp_magnitudes_m) > 0:
        act = disp_magnitudes_m[disp_magnitudes_m > 0.0015]
        if len(act) > 40:
            rms_mm = float(np.sqrt(np.mean(act * act)) * 1000.0)
        else:
            nz = disp_magnitudes_m[disp_magnitudes_m > 1e-4]
            rms_mm = float(np.sqrt(np.mean(nz * nz)) * 1000.0) if len(nz) > 20 else float(np.sqrt(np.mean(disp_magnitudes_m ** 2)) * 1000.0)
    else:
        rms_mm = 0.0

    return {
        "detail_displacement_rms_mm": round(rms_mm, 3),
        "sharp_edge_ratio": round(float(sharp_ratio), 5),
        "exterior_sharp_edge_ratio": round(float(ext_sharp_ratio), 5),
        "interior_sharp_edge_ratio": round(float(int_sharp_ratio), 5),
        "mean_curvature_p90": round(curv_p90, 3),
        "num_mfg_features": int(num_mfg_features),
    }


def apply_micro_details_to_mesh(
    base_mesh: trimesh.Trimesh,
    plan: MicroDetailPlan,
    portals: List[PortalSpec],
    seed: int,
    detail_strength: float = 1.0,
    subdivide_rounds: int = 1,
    target_edge_m: float = 0.014,
    max_faces: int = 76000,
) -> Tuple[trimesh.Trimesh, Dict[str, float]]:
    """
    Stage 2 主入口：局部细节区红绿自适应细分 + 两步雅可比防自交解析位移 + 外表 C2 抛光且内腔保锐。

    返回：(sculpted_mesh, detail_audit_stats)
    """
    mesh = base_mesh.copy()
    if len(mesh.vertices) < 12 or len(mesh.faces) < 12:
        return mesh, compute_surface_detail_audit(mesh, None, plan.num_features)

    warper = DomainWarper3D(seed=seed + 1337)
    ds = float(detail_strength)

    # 1. 预识别活跃微细节与内腔保锐区域并执行红绿协调局部细分（h ≈ 10~14 mm，绝不产生 T 裂缝！）
    for r_i in range(max(0, int(subdivide_rounds))):
        vn0 = _smooth_vertex_normals(mesh, iterations=2)
        _, act_mask, shp_mask0 = evaluate_micro_detail_field(
            np.asarray(mesh.vertices, dtype=np.float64),
            vn0,
            plan,
            portals,
            warper,
            detail_strength=ds,
        )
        sub_mask = act_mask | shp_mask0
        if not np.any(sub_mask):
            break
        mesh = subdivide_active_detail_regions(
            mesh,
            sub_mask,
            target_edge_m=target_edge_m * (0.85 ** r_i),
            max_faces=max_faces,
        )

    # 细分后轻度 Taubin 匀化圆角曲率，消除体素等值面残余阶梯纹
    trimesh.smoothing.filter_taubin(mesh, lamb=0.28, nu=-0.295, iterations=3)
    mesh.fix_normals()

    # 2. 多步雅可比防自交限幅法向流位移（存在内腔 F7/F8 锐角细节时启用 3 步精细推进，确保深锐角 V 槽完整成型不坍塌！）
    v_init = np.asarray(mesh.vertices, dtype=np.float64).copy()
    z_floor_pin = float(np.min(v_init[:, 2]))
    has_sharp_int = bool(plan.sharp_interior_creases) or (plan.interior_corrugation is not None)
    max_abs_disp = min((0.040 if has_sharp_int else 0.032) * max(ds, 0.5), 0.44 * max(plan.wall_thickness_m, 0.05))
    final_sharp_mask = np.zeros(len(v_init), dtype=bool)

    n_substeps = 3 if has_sharp_int else 2
    for step_i in range(n_substeps):
        V_cur = np.asarray(mesh.vertices, dtype=np.float64)
        vn_smooth = _smooth_vertex_normals(mesh, iterations=1 if (has_sharp_int and step_i > 0) else 2)
        raw_disp, _, shp_step = evaluate_micro_detail_field(
            V_cur,
            vn_smooth,
            plan,
            portals,
            warper,
            detail_strength=ds,
        )
        final_sharp_mask |= shp_step
        # 计算距目标总位移的当前子步增量
        target_pos = v_init + raw_disp
        # 严格限制偏离基壳的总幅度不超过壁厚安全上限
        tot_delta = target_pos - v_init
        tot_mag = np.linalg.norm(tot_delta, axis=1, keepdims=True)
        tot_scale = np.minimum(1.0, max_abs_disp / np.maximum(tot_mag, 1e-9))
        target_pos = v_init + tot_delta * tot_scale

        frac = (step_i + 1.0) / float(n_substeps)
        step_vec = (target_pos - V_cur) * frac

        # 按局部邻接边长限幅防三角面翻转自交（|step| <= 0.48 * l_local）
        l_local = _compute_local_edge_scale(mesh)
        step_mag = np.linalg.norm(step_vec, axis=1)
        lim = np.maximum(0.008, (0.48 if has_sharp_int else 0.44) * l_local)
        clamp = np.minimum(1.0, lim / np.maximum(step_mag, 1e-9))
        step_vec *= clamp[:, None]

        # 底部地面支腿紧贴地面 z_min 不被位移悬空
        pin_mask = smoothstep_c2(v_init[:, 2], z_floor_pin + 0.015, z_floor_pin + 0.08)
        mesh.vertices = V_cur + step_vec * pin_mask[:, None]

    # 3. 轻度保特征 Taubin 抛光：外表面 C2 丝滑，内腔 sharp_mask 顶点保留 92% 锐利折角不抹平！
    v_pre_polish = np.asarray(mesh.vertices, dtype=np.float64).copy()
    trimesh.smoothing.filter_taubin(mesh, lamb=0.16, nu=-0.168, iterations=2)
    if np.any(final_sharp_mask):
        v_pol = np.asarray(mesh.vertices, dtype=np.float64)
        v_pol[final_sharp_mask] = 0.92 * v_pre_polish[final_sharp_mask] + 0.08 * v_pol[final_sharp_mask]
        mesh.vertices = v_pol
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    # 清理后若顶点数未变化则直接计算位移统计；若清理了退化面则重估代表性位移幅值
    if len(mesh.vertices) == len(v_init):
        disp_mags = np.linalg.norm(np.asarray(mesh.vertices, dtype=np.float64) - v_init, axis=1)
    else:
        vn_f = _smooth_vertex_normals(mesh, iterations=1)
        d_f, _, _ = evaluate_micro_detail_field(
            np.asarray(mesh.vertices, dtype=np.float64), vn_f, plan, portals, warper, detail_strength=ds
        )
        disp_mags = np.linalg.norm(d_f, axis=1)

    stats = compute_surface_detail_audit(mesh, disp_mags, num_mfg_features=plan.num_features)
    return mesh, stats


# ============================================================================
# 七、通用辅助几何构造器（供三大拓扑家族快速编排 F1~F4 工艺曲线）
# ============================================================================

def sample_rect_perimeter_segments(
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    half_u: float,
    half_v: float,
    offset_out: float = 0.042,
    corner_trim: float = 0.055,
    n_pts: int = 14,
) -> List[np.ndarray]:
    """
    沿圆角矩形洞口四条外缘生成 4 段独立包边曲线（每段在拐角前留出 corner_trim 间距，
    使 F1 包边在每段端部清晰呈现“圆润突起 -> 收尾向内凹陷”的真实冲压包边过渡！）。
    """
    c = np.asarray(center, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    hu = float(half_u) + float(offset_out)
    hv = float(half_v) + float(offset_out)
    tu = max(0.06, float(half_u) - float(corner_trim))
    tv = max(0.06, float(half_v) - float(corner_trim))

    segs: List[np.ndarray] = []
    # 上缘 & 下缘
    if tu > 0.08:
        ts = np.linspace(-tu, tu, n_pts)
        for sv in (-1.0, 1.0):
            segs.append(c[None, :] + ts[:, None] * ua[None, :] + (sv * hv) * va[None, :])
    # 左缘 & 右缘
    if tv > 0.08:
        ts = np.linspace(-tv, tv, n_pts)
        for su in (-1.0, 1.0):
            segs.append(c[None, :] + (su * hu) * ua[None, :] + ts[:, None] * va[None, :])
    return segs


def sample_circular_arc_segments(
    center: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    radius: float,
    n_arcs: int = 2,
    arc_span_rad: float = 2.15,
    phase_offset: float = 0.35,
    n_pts: int = 18,
) -> List[np.ndarray]:
    """
    沿圆孔/轮拱外缘生成 n_arcs 段圆弧包边曲线，每段两端均显露圆润收尾内凹过渡。
    """
    c = np.asarray(center, dtype=np.float64)
    ua = np.asarray(u_axis, dtype=np.float64)
    va = np.asarray(v_axis, dtype=np.float64)
    segs: List[np.ndarray] = []
    step = 2.0 * np.pi / max(1, int(n_arcs))
    span = min(float(arc_span_rad), step * 0.76)
    for k in range(int(n_arcs)):
        a0 = phase_offset + k * step
        angs = np.linspace(a0, a0 + span, n_pts)
        pts = c[None, :] + (radius * np.cos(angs))[:, None] * ua[None, :] + (radius * np.sin(angs))[:, None] * va[None, :]
        segs.append(pts)
    return segs


def make_line_polyline(p0: np.ndarray, p1: np.ndarray, n_pts: int = 18) -> np.ndarray:
    """在两点间生成均匀采样折线（随后经 DomainWarper3D 自动赋予自然非结构化曲线形态）。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, max(2, int(n_pts)))
    return a[None, :] + ts[:, None] * (b - a)[None, :]


def build_coarse_box_hulls(boxes: List[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """由宏观结构长方体列表极速构造兼容 schema 的轻量凸包群（毫秒级，零封洞）。"""
    hulls: List[Tuple[np.ndarray, np.ndarray]] = []
    for bmin, bmax in boxes:
        b0 = np.asarray(bmin, dtype=np.float64)
        b1 = np.asarray(bmax, dtype=np.float64)
        if np.any(b1 - b0 < 1e-3):
            continue
        ext = b1 - b0
        cen = 0.5 * (b0 + b1)
        bm = trimesh.creation.box(extents=ext)
        bm.apply_translation(cen)
        hulls.append((np.asarray(bm.vertices, dtype=np.float64), np.asarray(bm.faces, dtype=np.int32)))
    return hulls
