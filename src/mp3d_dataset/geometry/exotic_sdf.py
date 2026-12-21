"""
谱系 C：光怪陆离但拓扑合理的复杂 3D 形态生成器（Exotic High-Genus Topology Generator）。

通过严格数学定义的三维有符号距离场（SDF）+ 去烙印粗光滑排斥通道 + Marching Cubes
等值面提取，生成 4 类高亏格、多空腔、自带大量自然诱饵通道（Decoy Passages）的非常规形态：
1. gyroid_tpms: 三周期极小曲面（Gyroid / Schwarz P）截取多孔雕塑体；
2. twisted_pipe_net: 空间扭曲环面结与三维螺旋分叉管网；
3. metaball_cavern: 光滑融球群与镂空洞窟有机拱壳；
4. eccentric_cage: 偏心旋转交错环带与穿孔嵌套球笼。
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from ..paths.guide_manifolds import GuideWorkspace
from ..witness.swept_volume import SweptVolumeIndex
from .anti_imprint import (
    build_coarse_exclusion_sdf_grid,
    smooth_max,
    smooth_min,
)


def _eval_gyroid_tpms_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成截取于超椭球/圆角盒体内的 Gyroid / Schwarz-P 三周期极小曲面多孔体 SDF（内部 < 0）。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    nx = X / max(hx, 0.2)
    ny = Y / max(hy, 0.2)
    nz = (Z - cz) / max(hz, 0.2)

    # 旋转三维周期晶格使多孔走向呈现丰富的非轴对齐形态
    R = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
    Xr = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * (Z - cz)
    Yr = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * (Z - cz)
    Zr = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * (Z - cz)

    # 晶格波数：周期约 0.65~0.95m，孔洞宽敞立体且壁面厚实饱满
    k = float(rng.uniform(4.4, 6.8))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=3)
    kx, ky, kz = k * Xr + phase[0], k * Yr + phase[1], k * Zr + phase[2]

    variant = str(rng.choice(["gyroid", "schwarz_p"]))
    if variant == "gyroid":
        tpms = (
            np.sin(kx) * np.cos(ky)
            + np.sin(ky) * np.cos(kz)
            + np.sin(kz) * np.cos(kx)
        )
        # 转换为近似欧氏距离量纲的厚壁壳体（|tpms| - wall_t < 0 为实体）
        wall_t = float(rng.uniform(0.55, 0.78))
        sdf_tpms = (np.abs(tpms) - wall_t) / (k * 1.05)
    else:
        tpms = np.cos(kx) + np.cos(ky) + np.cos(kz)
        wall_t = float(rng.uniform(0.75, 1.05))
        sdf_tpms = (np.abs(tpms) - wall_t) / (k * 1.05)

    # 超椭球外包络（p=4 介于椭球和圆角盒之间）
    p_norm = (np.abs(nx) ** 4 + np.abs(ny) ** 4 + np.abs(nz) ** 4) ** 0.25
    scale_avg = (hx + hy + hz) / 3.0
    sdf_env = (p_norm - 1.06) * scale_avg
    return smooth_max(sdf_tpms, sdf_env, k=0.04)


def _eval_twisted_pipe_net_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成空间扭曲环面结（Torus Knot）+ 多分支螺旋管网的光滑融合 SDF。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    M = len(pts)
    sdf_flat = np.full(M, 1e6, dtype=np.float64)

    # 1. 主环面结曲线 (p, q)
    p_k = int(rng.choice([2, 3]))
    q_k = int(rng.choice([3, 5]))
    t = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    R_maj = min(hx, hy) * float(rng.uniform(0.58, 0.72))
    r_min = min(hx, hy, hz) * float(rng.uniform(0.24, 0.34))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    kx = (R_maj + r_min * np.cos(q_k * t + phase)) * np.cos(p_k * t) * (hx / max(min(hx, hy), 0.2))
    ky = (R_maj + r_min * np.cos(q_k * t + phase)) * np.sin(p_k * t) * (hy / max(min(hx, hy), 0.2))
    kz = cz + r_min * 1.35 * np.sin(q_k * t + phase) * (hz / max(min(hx, hy), 0.2))
    knot_pts = np.column_stack([kx, ky, kz])
    tube_r = float(rng.uniform(0.095, 0.145))

    # 向量化计算到环面结折线采样点集的平滑包络（用球串近似极速计算）
    chunk = 4096
    for i0 in range(0, M, chunk):
        i1 = min(M, i0 + chunk)
        d_mat = np.linalg.norm(pts[i0:i1, None, :] - knot_pts[None, :, :], axis=2) - tube_r
        sdf_flat[i0:i1] = np.min(d_mat, axis=1)

    # 2. 叠加 3~5 条空间分叉拱桥管道
    n_branches = int(rng.integers(3, 6))
    for _ in range(n_branches):
        a = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy), cz + rng.uniform(-hz, hz)])
        b = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy), cz + rng.uniform(-hz, hz)])
        mid = 0.5 * (a + b) + rng.uniform(-0.35, 0.35, size=3)
        u = np.linspace(0.0, 1.0, 24)[:, None]
        curve = (1 - u) ** 2 * a[None, :] + 2 * (1 - u) * u * mid[None, :] + (u ** 2) * b[None, :]
        br_r = float(rng.uniform(0.065, 0.115))
        for i0 in range(0, M, chunk):
            i1 = min(M, i0 + chunk)
            d_b = np.min(np.linalg.norm(pts[i0:i1, None, :] - curve[None, :, :], axis=2) - br_r, axis=1)
            sdf_flat[i0:i1] = smooth_min(sdf_flat[i0:i1], d_b, k=0.07)

    return sdf_flat.reshape(X.shape)


def _eval_metaball_cavern_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成有机融球拱壳 + 多重穿孔负球洞窟（Organic Metaball Cavern）SDF。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    sdf = np.full_like(X, 1e6, dtype=np.float64)

    # 正融球集群（构成主体骨架与拱桥，加大尺寸保证高大饱满）
    n_pos = int(rng.integers(18, 28))
    for _ in range(n_pos):
        cx = float(rng.uniform(-hx * 0.90, hx * 0.90))
        cy = float(rng.uniform(-hy * 0.90, hy * 0.90))
        cz_i = float(cz + rng.uniform(-hz * 0.85, hz * 0.85))
        rad = float(rng.uniform(0.24, 0.44))
        d_s = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz_i) ** 2) - rad
        sdf = smooth_min(sdf, d_s, k=0.14)

    # 负融球/圆柱穿孔（挖出大量非凸有机腔室与诱饵隧道）
    n_holes = int(rng.integers(5, 9))
    for _ in range(n_holes):
        cx = float(rng.uniform(-hx * 0.72, hx * 0.72))
        cy = float(rng.uniform(-hy * 0.72, hy * 0.72))
        cz_i = float(cz + rng.uniform(-hz * 0.65, hz * 0.65))
        rad = float(rng.uniform(0.14, 0.24))
        d_h = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz_i) ** 2) - rad
        sdf = smooth_max(sdf, -d_h, k=0.06)

    return sdf


def _eval_eccentric_cage_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    guide: GuideWorkspace,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成偏心交错旋转环带（Interlocking Tilted Tori）与穿孔多层球笼 SDF。"""
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    sdf = np.full_like(X, 1e6, dtype=np.float64)

    n_rings = int(rng.integers(6, 10))
    scale_r = min(hx, hy, hz)
    for _ in range(n_rings):
        c = np.array(
            [
                float(rng.uniform(-hx * 0.42, hx * 0.42)),
                float(rng.uniform(-hy * 0.42, hy * 0.42)),
                float(cz + rng.uniform(-hz * 0.35, hz * 0.35)),
            ]
        )
        R = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        lx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
        ly = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
        lz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz

        R_major = float(rng.uniform(0.45, 0.98) * max(scale_r, 0.45))
        r_minor = float(rng.uniform(0.060, 0.105))
        q_xy = np.sqrt(lx * lx + ly * ly) - R_major
        d_torus = np.sqrt(q_xy * q_xy + lz * lz) - r_minor
        sdf = smooth_min(sdf, d_torus, k=0.05)

    # 叠加一个大尺度带孔球壳核心
    r_shell = float(scale_r * rng.uniform(0.62, 0.85))
    d_sphere_shell = np.abs(np.sqrt(X * X + Y * Y + (Z - cz) ** 2) - r_shell) - 0.055
    # 用周期性三角函数在球壳上均匀开孔，形成类似镂空灯笼/笼架结构
    holes = np.sin(5.5 * X) * np.sin(5.5 * Y) * np.sin(5.5 * (Z - cz)) - 0.12
    d_cage = smooth_max(d_sphere_shell, -holes * 0.14, k=0.03)
    sdf = smooth_min(sdf, d_cage, k=0.05)
    return sdf


def _clean_sdf_mesh(mesh: trimesh.Trimesh, max_faces: int = 24000) -> trimesh.Trimesh:
    """剔除体积过小的悬浮碎渣，仅保留有结构意义的主连通分量，并控制三角面数。"""
    if len(mesh.faces) == 0:
        return mesh
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        # 保留面数 >= 最大连通分量 8% 且 >= 120 面的主构件（滤除微小浮空碎点）
        counts = [len(c.faces) for c in components]
        max_c = max(counts)
        kept = [c for c in components if len(c.faces) >= max(120, int(max_c * 0.08))]
        if not kept:
            kept = [components[int(np.argmax(counts))]]
        mesh = trimesh.util.concatenate(kept)

    # 轻量拉普拉斯平滑去体素阶梯感（极低幅度，防止明显膨胀）
    trimesh.smoothing.filter_taubin(mesh, lamb=0.35, nu=-0.37, iterations=4)
    mesh.fix_normals()
    return mesh


def generate_exotic_workpiece(
    guide: GuideWorkspace,
    swept: SweptVolumeIndex,
    clearance: float,
    grid_res: int,
    rng: np.random.Generator,
) -> trimesh.Trimesh:
    """
    在扫掠禁入区补集内生成光怪陆离但拓扑合理的高亏格复杂 3D 网格。

    体素网格在边界留出正值安全边框，保证 Marching Cubes 提取出完整水密封闭流形。
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    pad = 0.22
    xmin, xmax = -hx - pad, hx + pad
    ymin, ymax = -hy - pad, hy + pad
    zmin, zmax = max(0.02, cz - hz - pad * 0.6), cz + hz + pad

    span = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float64)
    voxel_size = float(np.max(span) / max(36, grid_res - 1))
    nx = max(32, min(grid_res, int(np.ceil(span[0] / voxel_size)) + 1))
    ny = max(32, min(grid_res, int(np.ceil(span[1] / voxel_size)) + 1))
    nz = max(32, min(grid_res, int(np.ceil(span[2] / voxel_size)) + 1))

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(zmin, zmax, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    subtype = guide.topology_subtype
    if subtype == "gyroid_tpms":
        phi_raw = _eval_gyroid_tpms_sdf(X, Y, Z, guide, rng)
    elif subtype == "twisted_pipe_net":
        phi_raw = _eval_twisted_pipe_net_sdf(X, Y, Z, guide, rng)
    elif subtype == "metaball_cavern":
        phi_raw = _eval_metaball_cavern_sdf(X, Y, Z, guide, rng)
    else:
        phi_raw = _eval_eccentric_cage_sdf(X, Y, Z, guide, rng)

    # 构造去烙印粗光滑排斥距离场（精准控制净空，避免过度削薄）
    d_safe = build_coarse_exclusion_sdf_grid(xs, ys, zs, swept, clearance, voxel_size)
    clearance_eff = clearance + voxel_size * 0.60
    phi_final = smooth_max(phi_raw, clearance_eff - d_safe, k=0.035)

    # 外边界强制正值封口，确保提取出的网格严格封闭水密
    phi_final[0, :, :] = np.maximum(phi_final[0, :, :], 0.05)
    phi_final[-1, :, :] = np.maximum(phi_final[-1, :, :], 0.05)
    phi_final[:, 0, :] = np.maximum(phi_final[:, 0, :], 0.05)
    phi_final[:, -1, :] = np.maximum(phi_final[:, -1, :], 0.05)
    phi_final[:, :, 0] = np.maximum(phi_final[:, :, 0], 0.05)
    phi_final[:, :, -1] = np.maximum(phi_final[:, :, -1], 0.05)

    if float(np.min(phi_final)) >= -1e-4:
        return trimesh.Trimesh()

    spacing = (
        float(xs[1] - xs[0]),
        float(ys[1] - ys[0]),
        float(zs[1] - zs[0]),
    )
    verts, faces, _, _ = marching_cubes(phi_final, level=0.0, spacing=spacing)
    verts = verts + np.array([xmin, ymin, zmin], dtype=np.float64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    return _clean_sdf_mesh(mesh)
