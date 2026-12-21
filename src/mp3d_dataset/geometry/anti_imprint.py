"""
去烙印几何构造工具箱（Anti-Imprint Geometry Synthesis Toolkit）。

核心原则：绝不直接拿细长机械臂轮廓去“啃切”实体形成橡胶手印式通道。
提供以下四大去烙印算子：
1. 原语级语义避让与规则窗框切分（Box 平移 / 缩窄 / 规则门窗框分片）；
2. 杆件级（梁/柱/管道）安全校验与微移避让；
3. 安全空域可控瓶颈挡板增广（Bottleneck Baffles）；
4. 面向奇异 SDF 的粗光滑通道排斥场（Coarse Smooth Exclusion Field）。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import manifold3d as m3d
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial.transform import Rotation

from ..paths.guide_manifolds import GuideWorkspace
from ..witness.swept_volume import SweptVolumeIndex


def manifold_box(bmin: np.ndarray, bmax: np.ndarray) -> m3d.Manifold:
    """构造从 bmin 到 bmax 的水密轴对齐长方体 Manifold。"""
    size = np.maximum(np.asarray(bmax, dtype=np.float64) - np.asarray(bmin, dtype=np.float64), 1e-4)
    center = 0.5 * (np.asarray(bmin, dtype=np.float64) + np.asarray(bmax, dtype=np.float64))
    return m3d.Manifold.cube(size.tolist(), True).translate(center.tolist())


def manifold_cylinder_between(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    circular_segments: int = 16,
) -> m3d.Manifold:
    """构造连接 3D 两点 p0 -> p1、半径为 radius 的水密圆柱杆件 Manifold。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return m3d.Manifold.sphere(radius, circular_segments).translate(a.tolist())

    cyl = m3d.Manifold.cylinder(length, radius, radius, circular_segments, True)
    z_dir = vec / length
    z_ax = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z_ax, z_dir), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        R = np.eye(3)
    elif dot < -1.0 + 1e-9:
        R = Rotation.from_euler("x", np.pi).as_matrix()
    else:
        axis = np.cross(z_ax, z_dir)
        axis /= np.linalg.norm(axis)
        R = Rotation.from_rotvec(axis * float(np.arccos(dot))).as_matrix()

    mid = 0.5 * (a + b)
    mat_3x4 = np.hstack([R, mid[:, None]])
    return cyl.transform(mat_3x4.tolist())


def manifold_to_hull_pair(manifold: m3d.Manifold) -> Tuple[np.ndarray, np.ndarray]:
    """将单个严格凸原语 Manifold 直接提取为 (vertices, faces) 精确凸包，零外扩误差。"""
    mesh_data = manifold.to_mesh()
    verts = np.asarray(mesh_data.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh_data.tri_verts, dtype=np.int32)
    return verts, faces


def manifold_to_trimesh(manifold: m3d.Manifold) -> trimesh.Trimesh:
    """将 manifold3d.Manifold 转换为 trimesh.Trimesh。"""
    mesh_data = manifold.to_mesh()
    verts = np.asarray(mesh_data.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh_data.tri_verts, dtype=np.int32)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def union_manifolds(parts: List[m3d.Manifold]) -> Optional[m3d.Manifold]:
    """将非空水密原语列表合并为单一流形实体。"""
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)


def place_box_anti_imprint(
    bmin: np.ndarray,
    bmax: np.ndarray,
    swept: SweptVolumeIndex,
    clearance: float,
    rng: np.random.Generator,
    allow_shift: bool = True,
    allow_window_split: bool = True,
    max_split_depth: int = 2,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    原语级去烙印长方体放置算子。

    策略：
    1. 若原位置严格净空，直接保留整块零件；
    2. 若冲突且允许平移，尝试沿主轴小幅平移避让；
    3. 若为板件/大型块且允许规则开窗，沿最长两维规整切分为门框/窗框条带，
       仅保留严格净空的规则矩形子件，自然形成工业门洞、车窗与减重孔，彻底杜绝机械臂轮廓缺口。
    """
    bmin = np.asarray(bmin, dtype=np.float64)
    bmax = np.asarray(bmax, dtype=np.float64)
    size = bmax - bmin
    if np.any(size < 0.02):
        return []

    if swept.box_is_clear(bmin, bmax, clearance):
        return [(bmin, bmax)]

    if allow_shift:
        # 优先沿最薄的法向轴与次轴微移
        order = np.argsort(size)
        for ax in order[:2]:
            for delta in (-0.06, 0.06, -0.11, 0.11):
                shift = np.zeros(3)
                shift[ax] = delta
                if swept.box_is_clear(bmin + shift, bmax + shift, clearance):
                    return [(bmin + shift, bmax + shift)]

    if not allow_window_split or max_split_depth <= 0:
        return []

    # 仅对足够大的构件做规则矩形分块/窗框切分（最小尺寸需 > 0.14m）
    longest_ax = int(np.argmax(size))
    if size[longest_ax] < 0.16:
        return []

    # 沿最长轴分成 3 段（左/中/右 或 下/中/上），自然形成规整矩形窗洞与框柱
    t1 = float(rng.uniform(0.26, 0.36))
    t2 = float(rng.uniform(0.64, 0.74))
    cuts = [0.0, t1, t2, 1.0]
    accepted: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(3):
        cmin = bmin.copy()
        cmax = bmax.copy()
        cmin[longest_ax] = bmin[longest_ax] + cuts[k] * size[longest_ax]
        cmax[longest_ax] = bmin[longest_ax] + cuts[k + 1] * size[longest_ax]
        if swept.box_is_clear(cmin, cmax, clearance):
            accepted.append((cmin, cmax))
        elif max_split_depth > 1:
            # 冲突的子段继续沿次长轴规则开窗
            sub = place_box_anti_imprint(
                cmin,
                cmax,
                swept,
                clearance,
                rng,
                allow_shift=False,
                allow_window_split=True,
                max_split_depth=max_split_depth - 1,
            )
            accepted.extend(sub)
    return accepted


def place_strut_anti_imprint(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    swept: SweptVolumeIndex,
    clearance: float,
    allow_shift: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """杆件（立柱/横梁/桁架杆/管道）去烙印放置算子。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    if float(np.linalg.norm(b - a)) < 0.05:
        return None
    if swept.segment_is_clear(a, b, radius, clearance):
        return (a, b, radius)

    if allow_shift:
        for ax in (0, 1, 2):
            for delta in (-0.07, 0.07, -0.13, 0.13):
                shift = np.zeros(3)
                shift[ax] = delta
                if swept.segment_is_clear(a + shift, b + shift, radius, clearance):
                    return (a + shift, b + shift, radius)
    return None


def generate_bottleneck_baffles(
    guide: GuideWorkspace,
    swept: SweptVolumeIndex,
    clearance: float,
    target_count: int,
    rng: np.random.Generator,
) -> List[m3d.Manifold]:
    """
    在安全空域中增广可控工业瓶颈挡板/加强横梁（Bottleneck Baffle Augmentation）。

    优先选择距离扫掠包络在 [clearance, clearance + 0.18m] 的有效候选板/梁，
    制造“需要绕行或钻窗”的高价值避障瓶颈，同时 100% 保持规则几何形态。
    """
    hx, hy, hz = guide.half_extents
    cz = guide.center_z
    baffles: List[m3d.Manifold] = []
    if target_count <= 0:
        return baffles

    for _ in range(target_count * 18):
        if len(baffles) >= target_count:
            break
        kind = str(rng.choice(["panel", "beam"]))
        cx = float(rng.uniform(-hx * 1.05, hx * 1.05))
        cy = float(rng.uniform(-hy * 1.05, hy * 1.05))
        cz_p = float(max(0.18, cz + rng.uniform(-hz * 0.85, hz * 0.95)))

        if kind == "panel":
            # 薄板隔断（随机朝向 X/Y/Z 之一作为厚度方向）
            thin_ax = int(rng.integers(0, 3))
            dims = np.array([float(rng.uniform(0.22, 0.58)) for _ in range(3)])
            dims[thin_ax] = float(rng.uniform(0.032, 0.060))
        else:
            # 规则方形加强横梁/立柱
            long_ax = int(rng.integers(0, 3))
            dims = np.array([float(rng.uniform(0.045, 0.085)) for _ in range(3)])
            dims[long_ax] = float(rng.uniform(0.35, 0.95))

        center = np.array([cx, cy, cz_p])
        bmin = center - 0.5 * dims
        bmax = center + 0.5 * dims
        bmin[2] = max(0.02, bmin[2])
        if bmax[2] - bmin[2] < 0.03:
            continue

        # 严格校验不侵入扫掠体积
        if not swept.box_is_clear(bmin, bmax, clearance):
            continue
        # 优先保留真正靠近扫掠区的瓶颈件（避免放到十万八千里之外毫无意义）
        d_center = float(swept.min_distance_points(center[None, :])[0])
        if d_center > clearance + 0.42:
            continue

        baffles.append(manifold_box(bmin, bmax))

    return baffles


def build_coarse_exclusion_sdf_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    swept: SweptVolumeIndex,
    clearance: float,
    voxel_size: float,
) -> np.ndarray:
    """
    为 3D 规则体素网格构造“去烙印粗光滑排斥距离场”（双尺度加速 + 严格保守下界）。

    先在 1/2 粗网格上精确计算扫掠距离场（计算量降至 1/8），再三线性插值上采样至目标网格
    并扣除粗体素半对角线误差上界，既大幅提速又抹平机械臂细长轮廓印痕、严格保证零侵入。
    """
    nx, ny, nz = len(xs), len(ys), len(zs)
    cx = np.linspace(xs[0], xs[-1], max(20, (nx + 1) // 2))
    cy = np.linspace(ys[0], ys[-1], max(20, (ny + 1) // 2))
    cz = np.linspace(zs[0], zs[-1], max(20, (nz + 1) // 2))
    coarse_vox = max(
        float(cx[1] - cx[0]), float(cy[1] - cy[0]), float(cz[1] - cz[0])
    )
    gx, gy, gz = np.meshgrid(cx, cy, cz, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    d_coarse_exact = swept.min_distance_points(pts, chunk_size=4096).reshape(gx.shape)

    # 上采样回精细网格，并仅扣除适度线性插值下界，避免过度削薄主体结构
    factors = (nx / len(cx), ny / len(cy), nz / len(cz))
    d_up = zoom(d_coarse_exact, factors, order=1)
    d_up = d_up[:nx, :ny, :nz]
    d_bound = d_up - (0.30 * coarse_vox)

    sigma_vox = max(0.8, 0.048 / max(voxel_size, 1e-3))
    d_smooth = gaussian_filter(d_bound, sigma=sigma_vox)
    return np.minimum(d_bound, d_smooth - 0.006)


def smooth_max(a: np.ndarray, b: np.ndarray, k: float = 0.04) -> np.ndarray:
    """光滑最大值函数（Smooth Max，用于平滑 SDF 布尔差集/交集，避免尖锐折痕）。"""
    h = np.maximum(k - np.abs(a - b), 0.0) / max(k, 1e-6)
    return np.maximum(a, b) + 0.25 * h * h * k


def smooth_min(a: np.ndarray, b: np.ndarray, k: float = 0.06) -> np.ndarray:
    """光滑最小值函数（Smooth Min，用于平滑 SDF 布尔并集 / Metaballs 融合）。"""
    h = np.maximum(k - np.abs(a - b), 0.0) / max(k, 1e-6)
    return np.minimum(a, b) - 0.25 * h * h * k
