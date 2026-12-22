"""
3D 工件网格后处理、凸分解与防侵入凸包复检模块（v2 Mesh Post-processing & Zero-Intrusion Guard）。
"""

from __future__ import annotations

from typing import List, Tuple

import coacd
import numpy as np
import trimesh

from ..witness.collision import WorkpieceCoalCollider
from ..witness.swept_volume import SweptVolumeIndex

coacd.set_log_level("error")


def _hull_min_dist_to_swept(
    verts: np.ndarray,
    faces: np.ndarray,
    swept: SweptVolumeIndex,
) -> float:
    """利用 coal 精确计算单个凸包到全局扫掠胶囊体簇的最小有符号距离。"""
    collider = WorkpieceCoalCollider([(verts, faces)])
    if collider.num_hulls == 0:
        return float("inf")
    hmin = collider.aabb_min[0]
    hmax = collider.aabb_max[0]
    overlap = np.all(swept.cap_max + 0.25 >= hmin[None, :], axis=1) & np.all(
        swept.cap_min - 0.25 <= hmax[None, :], axis=1
    )
    cand_idx = np.nonzero(overlap)[0]
    if len(cand_idx) == 0:
        return 0.25
    min_d = float("inf")
    for idx in cand_idx:
        d = collider.capsule_min_distance(swept.p0[idx], swept.p1[idx], float(swept.radii[idx]))
        if d < min_d:
            min_d = d
            if min_d < -0.02:
                return min_d
    return min_d


def postprocess_and_decompose(
    mesh: trimesh.Trimesh,
    swept: SweptVolumeIndex | None = None,
    coacd_threshold: float = 0.065,
    max_convex_hull: int = 72,
    min_safe_clearance_m: float = 0.005,
    exact_primitive_hulls: List[Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Tuple[trimesh.Trimesh, List[Tuple[np.ndarray, np.ndarray]]]:
    """清理视觉网格并输出安全精确的碰撞凸包群。"""
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        return trimesh.Trimesh(), []

    clean_mesh = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        process=True,
    )
    clean_mesh.update_faces(clean_mesh.nondegenerate_faces())
    clean_mesh.remove_unreferenced_vertices()
    clean_mesh.fix_normals()

    if len(clean_mesh.faces) < 4:
        return trimesh.Trimesh(), []

    if exact_primitive_hulls is not None and len(exact_primitive_hulls) > 0:
        raw_parts = exact_primitive_hulls
    else:
        coacd_mesh = coacd.Mesh(
            np.asarray(clean_mesh.vertices, dtype=np.float64),
            np.asarray(clean_mesh.faces, dtype=np.int32),
        )
        raw_parts = coacd.run_coacd(
            coacd_mesh,
            threshold=float(coacd_threshold),
            max_convex_hull=int(max_convex_hull),
            preprocess_mode="off",
            resolution=1200,
            mcts_iterations=40,
            mcts_max_depth=2,
            seed=42,
        )

    if swept is None:
        return clean_mesh, [
            (np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int32))
            for v, f in raw_parts
            if len(v) >= 4 and len(f) >= 4
        ]

    safe_hulls: List[Tuple[np.ndarray, np.ndarray]] = []
    for verts, faces in raw_parts:
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        if len(v) < 4 or len(f) < 4:
            continue
        d = _hull_min_dist_to_swept(v, f, swept)
        if d >= min_safe_clearance_m:
            safe_hulls.append((v, f))
            continue
        centroid = v.mean(axis=0, keepdims=True)
        for shrink in (0.96, 0.92, 0.86):
            v_shrunk = centroid + (v - centroid) * shrink
            if _hull_min_dist_to_swept(v_shrunk, f, swept) >= min_safe_clearance_m:
                safe_hulls.append((v_shrunk, f))
                break

    return clean_mesh, safe_hulls
