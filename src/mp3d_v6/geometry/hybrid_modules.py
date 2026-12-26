"""
MP3D-Synth v6.0 非对称异构多拓扑参数化 SDF 模块库（Hybrid Topology SDF Modules）。

提供 5 大异构分组、共 18 个高度参数化、带各向异性缩放、渐变空间频率与 3D 域扭曲
（Domain Warping）的基础有符号距离场（Signed Distance Field, SDF，负值为实体、正值为空气）模块，
供 `hybrid.py` 的 6 种非对称拼接语法自由组合调用。
零旧版 `mp3d_dataset` 依赖。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import numpy as np


def smin(a: np.ndarray, b: np.ndarray, k: float = 0.08) -> np.ndarray:
    """二次多项式光滑并集（Smooth Minimum），实现无突兀折痕的连续布尔融合。"""
    h = np.maximum(k - np.abs(a - b), 0.0) / max(k, 1e-6)
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a: np.ndarray, b: np.ndarray, k: float = 0.06) -> np.ndarray:
    """二次多项式光滑交集/差集（Smooth Maximum）。"""
    return -smin(-a, -b, k)


def sd_round_box(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    bx: float, by: float, bz: float, r: float = 0.08,
) -> np.ndarray:
    """圆角长方体精确 SDF（半边长 `bx, by, bz`，圆角半径 `r`）。"""
    qx = np.abs(X) - (bx - r)
    qy = np.abs(Y) - (by - r)
    qz = np.abs(Z) - (bz - r)
    out = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
    inn = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    return out + inn - r


def sd_ellipsoid_approx(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    rx: float, ry: float, rz: float,
) -> np.ndarray:
    """近似椭球 SDF（半轴 `rx, ry, rz`）。"""
    k0 = np.sqrt((X / rx) ** 2 + (Y / ry) ** 2 + (Z / rz) ** 2)
    return (k0 - 1.0) * min(rx, ry, rz)


def sd_capsule(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    r: float,
) -> np.ndarray:
    """线段胶囊体 SDF（端点 `p0, p1`，半径 `r`）。"""
    vx, vy, vz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vv = vx * vx + vy * vy + vz * vz + 1e-12
    wx, wy, wz = X - p0[0], Y - p0[1], Z - p0[2]
    t = np.clip((wx * vx + wy * vy + wz * vz) / vv, 0.0, 1.0)
    return np.sqrt((wx - t * vx) ** 2 + (wy - t * vy) ** 2 + (wz - t * vz) ** 2) - r


def apply_domain_warp(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    rng: np.random.Generator,
    amp: float = 0.22,
    freq: float = 1.65,
    twist_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """施加非对称 3D 域扭曲（Domain Warping）与可选螺旋扭转，消除周期对称与重复性。"""
    ph = rng.uniform(0.0, 2.0 * math.pi, size=6)
    f2 = freq * float(rng.uniform(1.5, 2.4))
    dx = amp * (0.65 * np.sin(freq * Y + ph[0]) * np.cos(freq * Z + ph[1]) + 0.35 * np.sin(f2 * X + ph[2]))
    dy = amp * (0.65 * np.sin(freq * Z + ph[3]) * np.cos(freq * X + ph[4]) + 0.35 * np.cos(f2 * Y + ph[5]))
    dz = amp * (0.60 * np.cos(freq * X + ph[1]) * np.sin(freq * Y + ph[4]) + 0.30 * np.sin(f2 * Z + ph[0]))
    Xw, Yw, Zw = X + dx, Y + dy, Z + dz
    if abs(twist_rad) > 1e-3:
        ang = twist_rad * Xw * 0.55
        ca, sa = np.cos(ang), np.sin(ang)
        Yt = ca * Yw - sa * Zw
        Zt = sa * Yw + ca * Zw
        Yw, Zw = Yt, Zt
    return Xw, Yw, Zw


def transform_coords(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    center: Tuple[float, float, float],
    euler_rad: Tuple[float, float, float],
    scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将世界网格坐标变换至局部模块坐标系（支持非均匀缩放与 Z-Y-X 欧拉角逆旋转）。"""
    lx, ly, lz = X - center[0], Y - center[1], Z - center[2]
    rx, ry, rz = euler_rad
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x1 = cz * lx + sz * ly
    y1 = -sz * lx + cz * ly
    z1 = lz
    x2 = cy * x1 - sy * z1
    y2 = y1
    z2 = sy * x1 + cy * z1
    x3 = x2
    y3 = cx * y2 + sx * z2
    z3 = -sx * y2 + cx * z2
    return x3 / max(scale_xyz[0], 0.25), y3 / max(scale_xyz[1], 0.25), z3 / max(scale_xyz[2], 0.25)


def _grad_shell(f: np.ndarray, sp: Tuple[float, float, float], half_t: float) -> np.ndarray:
    """基于一阶梯度归一化（Gradient Normalization）的等壁厚隐式曲面壳化函数。"""
    gx, gy, gz = np.gradient(f, sp[0], sp[1], sp[2])
    gn = np.sqrt(gx * gx + gy * gy + gz * gz)
    gf = max(1e-4, float(np.percentile(gn, 15)) * 0.28)
    return np.clip(np.abs(f) / np.maximum(gn, gf) - half_t, -0.5, 0.5)


def _grad_coords(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, rng: np.random.Generator):
    """非均匀各向异性缩放与渐变空间频率映射，避免规整周期晶格。"""
    sx, sy, sz = rng.uniform(0.76, 1.32, size=3)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=3)
    g_amp = float(rng.uniform(0.14, 0.34))
    fm = 1.0 + g_amp * np.tanh(X * 0.85 + 0.35 * Y)
    return X * sx * fm + ph[0], Y * sy * fm + ph[1], Z * sz * fm + ph[2]


# =========================================================================
# 18 个参数化基础拓扑模块（5 大异构分组：T / A / K / F / I）
# 统一函数签名：fn(X, Y, Z, sp, half_ext, rng) -> sdf (np.ndarray)
# =========================================================================

# ---- T 组：三周期极小曲面（Triply Periodic Minimal Surface, TPMS，6 款）----
def tpms_gyroid(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.8, 4.6))
    x, y, z = _grad_coords(X * k * 0.45, Y * k * 0.45, Z * k * 0.45, rng)
    x, y, z = apply_domain_warp(x, y, z, rng, amp=float(rng.uniform(0.15, 0.42)), freq=0.9)
    f = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x) + float(rng.uniform(-0.22, 0.22))
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2])
    return smax(_grad_shell(f, sp, float(rng.uniform(0.050, 0.075))), env, 0.05)


def tpms_schwarz_p(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.6, 4.4))
    x, y, z = _grad_coords(X * k * 0.50, Y * k * 0.50, Z * k * 0.50, rng)
    x, y, z = apply_domain_warp(x, y, z, rng, amp=float(rng.uniform(0.14, 0.38)), freq=0.85)
    f = np.cos(x) + np.cos(y) + np.cos(z) + float(rng.uniform(-0.28, 0.28))
    env = sd_round_box(X, Y, Z, he[0], he[1], he[2], float(rng.uniform(0.12, 0.28)))
    return smax(_grad_shell(f, sp, float(rng.uniform(0.050, 0.074))), env, 0.05)


def tpms_schwarz_d(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.4, 3.9))
    x, y, z = _grad_coords(X * k * 0.45, Y * k * 0.45, Z * k * 0.45, rng)
    f = (
        np.sin(x) * np.sin(y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(z)
        + np.cos(x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(y) * np.sin(z)
    )
    env = sd_round_box(X, Y, Z, he[0], he[1], he[2], float(rng.uniform(0.15, 0.30)))
    return smax(_grad_shell(f, sp, float(rng.uniform(0.048, 0.070))), env, 0.05)


def tpms_iwp(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.4, 3.8))
    x, y, z = _grad_coords(X * k * 0.42, Y * k * 0.42, Z * k * 0.42, rng)
    f = 2.0 * (np.cos(x) * np.cos(y) + np.cos(y) * np.cos(z) + np.cos(z) * np.cos(x)) - (
        np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z)
    )
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2])
    return smax(_grad_shell(f, sp, float(rng.uniform(0.048, 0.068))), env, 0.05)


def tpms_clp(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.6, 4.1))
    x, y, z = _grad_coords(X * k * 0.42, Y * k * 0.42, Z * k * 0.42, rng)
    f = np.sin(z) * np.sin(2 * x) - np.cos(z) * np.sin(2 * y) + 0.42 * np.cos(x) * np.cos(y)
    env = sd_round_box(X, Y, Z, he[0], he[1], he[2], float(rng.uniform(0.10, 0.22)))
    return smax(_grad_shell(f, sp, float(rng.uniform(0.048, 0.068))), env, 0.04)


def tpms_neovius(X, Y, Z, sp, he, rng):
    k = float(rng.uniform(2.6, 4.0))
    x, y, z = _grad_coords(X * k * 0.45, Y * k * 0.45, Z * k * 0.45, rng)
    f = 3.0 * (np.cos(x) + np.cos(y) + np.cos(z)) + 4.0 * np.cos(x) * np.cos(y) * np.cos(z)
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2])
    return smax(_grad_shell(f, sp, float(rng.uniform(0.050, 0.072))), env, 0.05)


# ---- A 组：代数奇点（Algebraic Singularity）与经典流形（4 款）----
def alg_barth_chmutov(X, Y, Z, sp, he, rng):
    sc = float(rng.uniform(1.12, 1.48))
    x, y, z = X * sc / max(he[0], 0.4), Y * sc / max(he[1], 0.4), Z * sc / max(he[2], 0.4)
    x, y, z = apply_domain_warp(x, y, z, rng, amp=float(rng.uniform(0.05, 0.16)), freq=1.8)
    if rng.random() < 0.5:
        p = (1.0 + math.sqrt(5.0)) * 0.5
        p2 = p * p
        r2 = x * x + y * y + z * z
        f = 4.0 * (p2 * x * x - y * y) * (p2 * y * y - z * z) * (p2 * z * z - x * x) - (1.0 + 2.0 * p) * (r2 - 1.0) ** 2
    else:
        f = (8 * x**4 - 8 * x**2 + 1) + (8 * y**4 - 8 * y**2 + 1) + (8 * z**4 - 8 * z**2 + 1)
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2])
    return smax(_grad_shell(f, sp, float(rng.uniform(0.050, 0.070))), env, 0.04)


def alg_goursat_bretzel(X, Y, Z, sp, he, rng):
    x, y, z = X / max(he[0], 0.4), Y / max(he[1], 0.4), Z / max(he[2], 0.4)
    if rng.random() < 0.5:
        r2 = x * x + y * y + z * z
        a = float(rng.uniform(-0.68, -0.40))
        b = float(rng.uniform(-0.68, -0.36))
        f = x**4 + y**4 + z**4 + a * r2 * r2 + b * r2 + float(rng.uniform(0.28, 0.42))
        env = sd_round_box(X, Y, Z, he[0] * 1.02, he[1] * 1.02, he[2] * 1.02, 0.16)
        return smax(_grad_shell(f, sp, 0.058), env, 0.04)
    # 偏心 3 孔厚壳 Bretzel
    ox = rng.uniform(-0.22, 0.22, size=3)
    oy = rng.uniform(-0.22, 0.22, size=3)
    d = np.full_like(X, 1e6)
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0 + float(rng.uniform(-0.35, 0.35))
        cx, cy = 0.44 * he[0] * math.cos(ang) + ox[k], 0.44 * he[1] * math.sin(ang) + oy[k]
        rad = float(rng.uniform(0.42, 0.54)) * min(he[0], he[1])
        dc = np.maximum(np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) - rad, np.abs(Z) - he[2] * 0.72)
        d = smin(d, dc, 0.16)
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0 + float(rng.uniform(-0.35, 0.35))
        cx, cy = 0.44 * he[0] * math.cos(ang) + ox[k], 0.44 * he[1] * math.sin(ang) + oy[k]
        hr = float(rng.uniform(0.20, 0.28)) * min(he[0], he[1])
        d = smax(d, -(np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) - hr), 0.04)
    return d


def min_scherk_costa(X, Y, Z, sp, he, rng):
    """Scherk-Costa 型极小曲面（壁厚已较初版加厚 ~18%，减少开放薄片瑕疵）。"""
    k = float(rng.uniform(2.0, 3.2))
    xw, yw, zw = apply_domain_warp(X, Y, Z, rng, amp=float(rng.uniform(0.08, 0.20)), freq=1.6)
    f = np.sinh(xw * k * 0.42) * np.sinh(yw * k * 0.42) - np.sin(zw * k * 0.85)
    env = sd_round_box(X, Y, Z, he[0], he[1], he[2], float(rng.uniform(0.14, 0.26)))
    return smax(_grad_shell(f, sp, float(rng.uniform(0.062, 0.085))), env, 0.045)


def man_klein_dupin(X, Y, Z, sp, he, rng):
    """偏心变管径 Dupin 环腔（含 2–3 个不对称检修口）。"""
    rm = min(he[0], he[1]) * float(rng.uniform(0.62, 0.76))
    ecc = float(rng.uniform(0.20, 0.38))
    ang = np.arctan2(Y, X)
    r_xy = np.sqrt((X - ecc * rm * 0.4) ** 2 + Y * Y)
    r_tube = rm * (0.28 + 0.16 * np.cos(ang + float(rng.uniform(0.0, 3.14))))
    d_tor = np.sqrt((r_xy - rm * 0.82) ** 2 + (Z * (he[1] / max(he[2], 0.35))) ** 2) - r_tube
    d_hol = np.maximum(d_tor, -(d_tor + float(rng.uniform(0.072, 0.102))))
    for _ in range(int(rng.integers(2, 4))):
        wa = float(rng.uniform(0.0, 2.0 * math.pi))
        wx, wy = rm * 0.85 * math.cos(wa), rm * 0.85 * math.sin(wa)
        d_hol = smax(
            d_hol,
            -(np.sqrt((X - wx) ** 2 + (Y - wy) ** 2 + (Z - float(rng.uniform(-0.15, 0.25))) ** 2) - float(rng.uniform(0.24, 0.32))),
            0.03,
        )
    return d_hol


# ---- K 组：纽结（Knot）、螺旋与 4D 多胞体框笼（3 款）----
def knot_trefoil_fig8_tube(X, Y, Z, sp, he, rng):
    t = np.linspace(0.0, 2.0 * math.pi, 140, endpoint=False)
    mode = int(rng.choice([0, 1, 2]))
    if mode == 0:
        px = (np.sin(t) + 2.0 * np.sin(2.0 * t)) * 0.32 * he[0]
        py = (np.cos(t) - 2.0 * np.cos(2.0 * t)) * 0.32 * he[1]
        pz = -np.sin(3.0 * t) * 0.55 * he[2]
    elif mode == 1:
        px = (2.0 + np.cos(2.0 * t)) * np.cos(3.0 * t) * 0.32 * he[0]
        py = (2.0 + np.cos(2.0 * t)) * np.sin(3.0 * t) * 0.32 * he[1]
        pz = np.sin(4.0 * t) * 0.62 * he[2]
    else:
        r = 0.62 + 0.28 * np.cos(5.0 * t)
        px = r * np.cos(3.0 * t) * he[0]
        py = r * np.sin(3.0 * t) * he[1]
        pz = 0.52 * np.sin(5.0 * t) * he[2]
    kpts = np.column_stack([px, py, pz])
    ks = kpts[::2]
    q = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    d_min = np.empty(len(q), dtype=np.float64)
    bs = 120000
    for s0 in range(0, len(q), bs):
        qb = q[s0 : s0 + bs]
        d_min[s0 : s0 + bs] = np.min(np.linalg.norm(qb[:, None, :] - ks[None, :, :], axis=2), axis=1)
    d_k = d_min.reshape(X.shape)
    rt = float(rng.uniform(0.15, 0.23)) * min(he[0], he[1])
    if rng.random() < 0.55:
        d = np.maximum(d_k - rt, -(d_k - rt * 0.60))
        for idx in range(0, len(ks), 11):
            wc = ks[idx]
            d = smax(d, -(np.sqrt((X - wc[0]) ** 2 + (Y - wc[1]) ** 2 + (Z - wc[2]) ** 2) - rt * 0.84), 0.025)
        return d
    return d_k - rt * 0.85


def helix_braid_cage(X, Y, Z, sp, he, rng):
    """螺旋编织笼体（管径较初版加厚 ~18%，增强结构刚度与表面积）。"""
    n_s = int(rng.choice([2, 3, 4]))
    turns = float(rng.uniform(1.8, 3.2)) * math.pi
    u = np.linspace(-he[0] * 0.92, he[0] * 0.92, 56)
    t_norm = (u + he[0] * 0.92) / max(1e-5, 2.0 * he[0] * 0.92)
    pts_all = []
    for k in range(n_s):
        ph = 2.0 * math.pi * k / n_s + float(rng.uniform(-0.2, 0.2))
        ang = t_norm * turns + ph
        ry = he[1] * float(rng.uniform(0.65, 0.86)) * (0.85 + 0.15 * np.sin(ang * 0.7))
        rz = he[2] * float(rng.uniform(0.62, 0.84))
        pts_all.append(np.column_stack([u, ry * np.cos(ang), rz * np.sin(ang)]))
    ks = np.vstack(pts_all)
    q = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    d_min = np.empty(len(q), dtype=np.float64)
    for s0 in range(0, len(q), 120000):
        d_min[s0 : s0 + 120000] = np.min(np.linalg.norm(q[s0 : s0 + 120000, None, :] - ks[None, :, :], axis=2), axis=1)
    rt = float(rng.uniform(0.102, 0.155))
    d = d_min.reshape(X.shape) - rt
    for xe in (-he[0] * 0.88, he[0] * 0.88):
        r_e = min(he[1], he[2]) * 0.72
        d_ring = np.sqrt((np.sqrt(Y * Y + Z * Z) - r_e) ** 2 + (X - xe) ** 2) - rt * 0.95
        d = smin(d, d_ring, 0.045)
    # 中央加一道不对称横环防细长失稳
    r_mid = min(he[1], he[2]) * float(rng.uniform(0.66, 0.78))
    d_mid = np.sqrt((np.sqrt(Y * Y + Z * Z) - r_mid) ** 2 + (X - float(rng.uniform(-0.18, 0.18)) * he[0]) ** 2) - rt * 0.85
    d = smin(d, d_mid, 0.04)
    return d


def poly4d_nested_frame(X, Y, Z, sp, he, rng):
    """嵌套超立方/八面体斜撑框笼（硬边多面穿窗）。"""
    sx, sy, sz = he[0] * 0.92, he[1] * 0.92, he[2] * 0.92
    b_out = sd_round_box(X, Y, Z, sx, sy, sz, 0.04)
    f_out = np.maximum(b_out, -(b_out + 0.088))
    rx, ry, rz = sx * 0.72, sy * 0.72, sz * 0.72
    f_out = np.maximum(f_out, -np.maximum(np.abs(Y) - ry, np.abs(Z) - rz))
    f_out = np.maximum(f_out, -np.maximum(np.abs(X) - rx, np.abs(Z) - rz))
    f_out = np.maximum(f_out, -np.maximum(np.abs(X) - rx, np.abs(Y) - ry))
    ox, oy, oz = rng.uniform(-0.18, 0.18, size=3) * min(he)
    sc_in = float(rng.uniform(0.42, 0.56))
    b_in = sd_round_box(X - ox, Y - oy, Z - oz, sx * sc_in, sy * sc_in, sz * sc_in, 0.03)
    f_in = np.maximum(b_in, -(b_in + 0.072))
    f_in = np.maximum(f_in, -np.maximum(np.abs(Y - oy) - ry * sc_in, np.abs(Z - oz) - rz * sc_in))
    f_in = np.maximum(f_in, -np.maximum(np.abs(X - ox) - rx * sc_in, np.abs(Z - oz) - rz * sc_in))
    f_in = np.maximum(f_in, -np.maximum(np.abs(X - ox) - rx * sc_in, np.abs(Y - oy) - ry * sc_in))
    d = smin(f_out, f_in, 0.03)
    for sgn_x, sgn_y, sgn_z in ((-1, -1, -1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, 1, 1)):
        p0 = (sgn_x * sx * 0.90, sgn_y * sy * 0.90, sgn_z * sz * 0.90)
        p1 = (ox + sgn_x * sx * sc_in * 0.90, oy + sgn_y * sy * sc_in * 0.90, oz + sgn_z * sz * sc_in * 0.90)
        d = smin(d, sd_capsule(X, Y, Z, p0, p1, 0.056), 0.025)
    return d


# ---- F 组：分形（Fractal）、超材料与仿生多孔壳（3 款）----
def frac_menger_apollonian(X, Y, Z, sp, he, rng):
    if rng.random() < 0.55:
        xw, yw, zw = apply_domain_warp(X, Y, Z, rng, amp=float(rng.uniform(0.0, 0.09)), freq=1.4)
        d = sd_round_box(xw, yw, zw, he[0], he[1], he[2], 0.05)

        def cr(a, b, r):
            return np.maximum(np.abs(a) - r, np.abs(b) - r)

        r1 = min(he) * float(rng.uniform(0.28, 0.36))
        d = np.maximum(d, -np.minimum(cr(xw, yw, r1), np.minimum(cr(yw, zw, r1), cr(zw, xw, r1))))
        per = min(he) * float(rng.uniform(0.62, 0.78))
        r2 = per * float(rng.uniform(0.16, 0.22))
        mx = ((xw + per * 0.5) % per) - per * 0.5
        my = ((yw + per * 0.5) % per) - per * 0.5
        mz = ((zw + per * 0.5) % per) - per * 0.5
        return np.maximum(d, -np.minimum(cr(mx, my, r2), np.minimum(cr(my, mz, r2), cr(mz, mx, r2))))
    d = sd_round_box(X, Y, Z, he[0], he[1], he[2], float(rng.uniform(0.12, 0.24)))
    d = smax(d, -sd_ellipsoid_approx(X, Y, Z, he[0] * 0.72, he[1] * 0.70, he[2] * 0.68), 0.04)
    for _ in range(int(rng.integers(10, 16))):
        c = rng.uniform(-0.95, 0.95, size=3) * np.asarray(he)
        r = float(rng.uniform(0.22, 0.44)) * min(he)
        d = smax(d, -(np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - r), 0.03)
    return d


def meta_foam_auxetic(X, Y, Z, sp, he, rng):
    """非规则扰动多孔骨架（类 Kelvin / Weaire-Phelan Voronoi 胞元）。"""
    n_s = int(rng.integers(10, 16))
    sites = rng.uniform(-1.05, 1.05, size=(n_s, 3)) * np.asarray(he)[None, :]
    q = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    d_out = np.empty(len(q), dtype=np.float64)
    for s0 in range(0, len(q), 90000):
        dm = np.linalg.norm(q[s0 : s0 + 90000, None, :] - sites[None, :, :], axis=2)
        p3 = np.partition(dm, 2, axis=1)
        d_out[s0 : s0 + 90000] = np.maximum(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]) - float(rng.uniform(0.098, 0.140))
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2]) if rng.random() < 0.5 else sd_round_box(X, Y, Z, he[0], he[1], he[2], 0.16)
    return smax(d_out.reshape(X.shape), env, 0.04)


def bio_voronoi_coral(X, Y, Z, sp, he, rng):
    """脑珊瑚迷宫沟槽壳（非对称蜿蜒深凹槽 + 观察窗）。"""
    xw, yw, zw = apply_domain_warp(X, Y, Z, rng, amp=float(rng.uniform(0.24, 0.42)), freq=float(rng.uniform(2.0, 3.0)))
    k = float(rng.uniform(5.2, 8.0))
    ridges = np.sin(k * xw + 2.4 * np.cos(k * 0.72 * yw)) + 0.35 * np.cos(k * 0.85 * zw)
    env = sd_ellipsoid_approx(X, Y, Z, he[0], he[1], he[2])
    shell = np.maximum(env + float(rng.uniform(0.06, 0.10)) * ridges, -(env + float(rng.uniform(0.20, 0.28))))
    for _ in range(int(rng.integers(3, 5))):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        wx, wy, wz = he[0] * 0.92 * math.cos(ang), he[1] * 0.92 * math.sin(ang), float(rng.uniform(-0.35, 0.35)) * he[2]
        shell = smax(shell, -(np.sqrt((X - wx) ** 2 + (Y - wy) ** 2 + (Z - wz) ** 2) - float(rng.uniform(0.28, 0.36))), 0.03)
    return shell


# ---- I 组：折纸锐棱与重工多腔体（2 款）----
def origami_yoshimura_miura(X, Y, Z, sp, he, rng):
    """三浦/吉村锐角折痕波纹厚壁壳（遍布锯齿折缝与工业穿窗）。"""
    kx = float(rng.uniform(3.2, 5.4))
    ky = float(rng.uniform(3.0, 4.8))
    ph = float(rng.uniform(0.0, 3.14))
    zig_x = (2.0 / math.pi) * np.arcsin(np.sin(kx * X + ph))
    zig_y = (2.0 / math.pi) * np.arcsin(np.sin(ky * Y + 0.7 * zig_x))
    amp = float(rng.uniform(0.085, 0.145))
    d_base = sd_round_box(X, Y, Z, he[0], he[1], he[2], 0.08) + amp * (0.65 * zig_y + 0.35 * zig_x)
    d = np.maximum(d_base, -(d_base + float(rng.uniform(0.086, 0.120))))
    for sx in (-1.0, 1.0):
        for px in np.linspace(-he[0] * 0.45, he[0] * 0.45, 2):
            d = smax(d, -sd_round_box(X - px, Y - sx * he[1] * 0.95, Z, 0.28, 0.38, 0.28, 0.04), 0.025)
    for sx in (-1.0, 1.0):
        d = smax(d, -sd_round_box(X - sx * he[0] * 0.95, Y, Z, 0.38, 0.28, 0.28, 0.04), 0.025)
    return d


def ind_tokamak_wing_hull(X, Y, Z, sp, he, rng):
    """工业肋板隔舱或 D 型托卡马克环腔（壳厚与肋板较初版加厚 ~18%，减少偏薄开放面）。"""
    if rng.random() < 0.5:
        d_out = sd_round_box(X, Y, Z, he[0], he[1], he[2], 0.055)
        d = np.maximum(d_out, -(d_out + 0.098))
        n_ribs = int(rng.integers(2, 4))
        for rx in np.linspace(-he[0] * 0.55, he[0] * 0.55, n_ribs):
            rx_j = rx + float(rng.uniform(-0.12, 0.12))
            rib = sd_round_box(X - rx_j, Y, Z, 0.058, he[1] * 0.98, he[2] * 0.98, 0.012)
            rib = np.maximum(
                rib,
                -(np.sqrt((Y - float(rng.uniform(-0.15, 0.15))) ** 2 + Z**2) - min(he[1], he[2]) * float(rng.uniform(0.36, 0.46))),
            )
            d = smin(d, rib, 0.02)
        for sx in (-1.0, 1.0):
            for px in np.linspace(-he[0] * 0.48, he[0] * 0.48, 2):
                d = smax(d, -sd_round_box(X - px, Y - sx * he[1] * 0.95, Z, 0.28, 0.38, 0.28, 0.05), 0.022)
        d = smax(d, -sd_round_box(X, Y, Z - he[2] * 0.92, he[0] * 0.52, he[1] * 0.36, 0.32, 0.05), 0.022)
        return d
    r_xy = np.sqrt(X * X + Y * Y)
    rm = min(he[0], he[1]) * 0.62
    d_s = (np.abs((r_xy - rm) / (rm * 0.58)) ** 2.3 + np.abs(Z / (he[2] * 0.88)) ** 2.3) ** (1.0 / 2.3)
    d = np.maximum((d_s - 1.0) * rm * 0.52, -((d_s - 0.66) * rm * 0.52))
    n_w = int(rng.integers(5, 8))
    for k in range(n_w):
        a = 2.0 * math.pi * k / n_w + float(rng.uniform(-0.15, 0.15))
        wx, wy = rm * 1.48 * math.cos(a), rm * 1.48 * math.sin(a)
        d = smax(d, -(np.sqrt((X - wx) ** 2 + (Y - wy) ** 2 + Z * Z) - float(rng.uniform(0.26, 0.33))), 0.028)
    return d


MODULE_GROUPS: Dict[str, List[Tuple[str, Callable]]] = {
    "T": [
        ("gyroid", tpms_gyroid),
        ("schwarz_p", tpms_schwarz_p),
        ("schwarz_d", tpms_schwarz_d),
        ("iwp", tpms_iwp),
        ("clp", tpms_clp),
        ("neovius", tpms_neovius),
    ],
    "A": [
        ("barth_chmutov", alg_barth_chmutov),
        ("goursat_bretzel", alg_goursat_bretzel),
        ("scherk_costa", min_scherk_costa),
        ("klein_dupin", man_klein_dupin),
    ],
    "K": [
        ("knot_tube", knot_trefoil_fig8_tube),
        ("helix_braid", helix_braid_cage),
        ("poly4d_frame", poly4d_nested_frame),
    ],
    "F": [
        ("menger_apoll", frac_menger_apollonian),
        ("meta_foam", meta_foam_auxetic),
        ("voronoi_coral", bio_voronoi_coral),
    ],
    "I": [
        ("origami_fold", origami_yoshimura_miura),
        ("tokamak_wing", ind_tokamak_wing_hull),
    ],
}

ALL_MODULES: Dict[str, Tuple[str, Callable]] = {
    f"{g}_{nm}": (g, fn)
    for g, lst in MODULE_GROUPS.items()
    for nm, fn in lst
}
