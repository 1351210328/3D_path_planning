"""
高速向量化精确碰撞检测内核（Vectorized Exact Capsule & Coal Convex Hull Collision Engine）。

两层几何精确检测：
1. 批量向量化胶囊体-胶囊体精确解析距离（Ericson 算法 + AABB 预筛）：微秒级完成单臂自碰与多臂互碰检测；
2. 胶囊体-工件 CoACD 凸包群精确距离（基于 coal 3.0 / hpp-fcl）：严格复核机械臂与工件净空。
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import coal
import numpy as np
from scipy.spatial.transform import Rotation


def segment_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> float:
    """计算 3D 空间两条闭线段 [p0, p1] 与 [q0, q1] 之间的精确欧氏最短距离。"""
    mat = batch_segment_segment_distance(
        np.asarray(p0, dtype=np.float64)[None, :],
        np.asarray(p1, dtype=np.float64)[None, :],
        np.asarray(q0, dtype=np.float64)[None, :],
        np.asarray(q1, dtype=np.float64)[None, :],
    )
    return float(mat[0, 0])


def batch_segment_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> np.ndarray:
    """
    向量化计算两组 3D 闭线段集合 (M,) 与 (K,) 之间的全部 (M, K) 精确最短距离矩阵（Ericson 算法）。
    """
    u = p1[:, None, :] - p0[:, None, :]  # (M, 1, 3)
    v = q1[None, :, :] - q0[None, :, :]  # (1, K, 3)
    w = p0[:, None, :] - q0[None, :, :]  # (M, K, 3)

    a = np.sum(u * u, axis=2)  # (M, 1)
    b = np.sum(u * v, axis=2)  # (M, K)
    c = np.sum(v * v, axis=2)  # (1, K)
    d = np.sum(u * w, axis=2)  # (M, K)
    e = np.sum(v * w, axis=2)  # (M, K)

    D = a * c - b * b  # (M, K)
    SMALL = 1e-12

    sD = np.where(D < SMALL, 1.0, D)
    tD = np.where(D < SMALL, c, D)
    sN = np.where(D < SMALL, 0.0, b * e - c * d)
    tN = np.where(D < SMALL, e, a * e - b * d)

    # 裁剪 sN 到 [0, sD]
    s_lt0 = (D >= SMALL) & (sN < 0.0)
    s_gt = (D >= SMALL) & (sN > sD)
    sN = np.where(s_lt0, 0.0, np.where(s_gt, sD, sN))
    tN = np.where(s_lt0, e, np.where(s_gt, e + b, tN))
    tD = np.where(s_lt0 | s_gt, c, tD)

    # 裁剪 tN 到 [0, tD]
    t_lt0 = tN < 0.0
    t_gt = tN > tD

    tN_final = np.where(t_lt0, 0.0, np.where(t_gt, tD, tN))

    # t < 0 分支重新计算 s
    sN_t0 = np.where(-d < 0.0, 0.0, np.where(-d > a, sD, -d))
    sD_t0 = np.where((-d >= 0.0) & (-d <= a), a, sD)

    # t > tD 分支重新计算 s
    ndb = -d + b
    sN_t1 = np.where(ndb < 0.0, 0.0, np.where(ndb > a, sD, ndb))
    sD_t1 = np.where((ndb >= 0.0) & (ndb <= a), a, sD)

    sN_final = np.where(t_lt0, sN_t0, np.where(t_gt, sN_t1, sN))
    sD_final = np.where(t_lt0, sD_t0, np.where(t_gt, sD_t1, sD))

    sc = np.where(np.abs(sN_final) < SMALL, 0.0, sN_final / np.maximum(sD_final, SMALL))
    tc = np.where(np.abs(tN_final) < SMALL, 0.0, tN_final / np.maximum(tD, SMALL))

    dP = w + sc[:, :, None] * u - tc[:, :, None] * v
    return np.linalg.norm(dP, axis=2)


def pack_capsules(
    capsules_world: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将胶囊体列表打包为紧凑数组：(p0, p1, radii, joint_ids, aabb_min, aabb_max)。"""
    p0 = np.array([c[0] for c in capsules_world], dtype=np.float64)
    p1 = np.array([c[1] for c in capsules_world], dtype=np.float64)
    r = np.array([c[2] for c in capsules_world], dtype=np.float64)
    jids = np.array([c[3] for c in capsules_world], dtype=np.int32)
    aabb_min = np.min(np.minimum(p0, p1) - r[:, None], axis=0)
    aabb_max = np.max(np.maximum(p0, p1) + r[:, None], axis=0)
    return p0, p1, r, jids, aabb_min, aabb_max


def check_packed_inter_collision(
    pack_a: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pack_b: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    margin: float = 0.005,
) -> Tuple[bool, float]:
    """对已打包的两组胶囊体执行 AABB 预筛 + 全向量化精确互碰撞检测。"""
    p0a, p1a, ra, _, amin_a, amax_a = pack_a
    p0b, p1b, rb, _, amin_b, amax_b = pack_b
    gap = np.maximum(0.0, np.maximum(amin_a - amax_b, amin_b - amax_a))
    lb = float(np.linalg.norm(gap))
    if lb >= margin + 0.05:
        return False, lb
    d_mat = batch_segment_segment_distance(p0a, p1a, p0b, p1b) - (ra[:, None] + rb[None, :])
    min_d = float(np.min(d_mat))
    return (min_d < margin), min_d


def capsule_capsule_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    r1: float,
    q0: np.ndarray,
    q1: np.ndarray,
    r2: float,
) -> float:
    """两个 3D 胶囊体之间的精确有符号最短表面距离（< 0 表示穿透碰撞）。"""
    return segment_segment_distance(p0, p1, q0, q1) - (r1 + r2)


def _should_ignore_self_pair(idx_a: int, idx_b: int) -> bool:
    """判断同一台机械臂上两个连杆是否因直接铰接而免检自碰撞。"""
    if abs(idx_a - idx_b) <= 1:
        return True
    if min(idx_a, idx_b) >= 4 and abs(idx_a - idx_b) <= 2:
        return True
    return False


def check_self_collision(
    capsules_world: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
    margin: float = 0.002,
) -> bool:
    """全向量化检测单台机械臂是否存在非相邻连杆自碰撞（True 表示发生自碰）。"""
    p0, p1, r, jids, _, _ = pack_capsules(capsules_world)
    n = len(r)
    if n <= 2:
        return False
    d_mat = batch_segment_segment_distance(p0, p1, p0, p1) - (r[:, None] + r[None, :])
    for i in range(n):
        for k in range(i + 1, n):
            if _should_ignore_self_pair(int(jids[i]), int(jids[k])):
                continue
            if float(d_mat[i, k]) < margin:
                return True
    return False


def check_inter_robot_collision(
    caps_a: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
    caps_b: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
    margin: float = 0.005,
) -> Tuple[bool, float]:
    """
    检测两台不同机械臂之间是否存在互碰撞（带 AABB 预筛与向量化计算）。

    返回：(is_colliding, min_signed_distance_m)
    """
    return check_packed_inter_collision(pack_capsules(caps_a), pack_capsules(caps_b), margin=margin)


def _capsule_to_coal(p0: np.ndarray, p1: np.ndarray, radius: float) -> Tuple[coal.Capsule, coal.Transform3s]:
    """将世界系端点与半径转换为 coal.Capsule 与 coal.Transform3s。"""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    mid = 0.5 * (p0 + p1)
    if length < 1e-8:
        return coal.Capsule(radius, 1e-6), coal.Transform3s(np.eye(3), mid)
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
    return coal.Capsule(radius, length), coal.Transform3s(R, mid)


class WorkpieceCoalCollider:
    """
    基于 coal (hpp-fcl) 的工件 CoACD 凸分解精确碰撞与距离查询器。

    先用每个凸包的 AABB 做极速粗剔除，再对候选凸包执行 GJK/EPA 精确距离计算。
    """

    def __init__(self, hulls: List[Tuple[np.ndarray, np.ndarray]]) -> None:
        self.convex_shapes: List[coal.Convex] = []
        self.aabb_min: List[np.ndarray] = []
        self.aabb_max: List[np.ndarray] = []
        self._identity = coal.Transform3s(np.eye(3), np.zeros(3))
        self._dist_req = coal.DistanceRequest()
        self._col_req = coal.CollisionRequest()

        for verts, faces in hulls:
            v = np.asarray(verts, dtype=np.float64)
            f = np.asarray(faces, dtype=np.int32)
            if len(v) < 4 or len(f) < 4:
                continue
            pts = coal.StdVec_Vec3s()
            for row in v:
                pts.append(row)
            tris = coal.StdVec_Triangle()
            for tri in f:
                tris.append(coal.Triangle(int(tri[0]), int(tri[1]), int(tri[2])))
            shape = coal.Convex(pts, tris)
            self.convex_shapes.append(shape)
            self.aabb_min.append(v.min(axis=0))
            self.aabb_max.append(v.max(axis=0))

        self.num_hulls = len(self.convex_shapes)
        if self.num_hulls > 0:
            self.aabb_min_arr = np.asarray(self.aabb_min, dtype=np.float64)  # (H, 3)
            self.aabb_max_arr = np.asarray(self.aabb_max, dtype=np.float64)  # (H, 3)
        else:
            self.aabb_min_arr = np.zeros((0, 3), dtype=np.float64)
            self.aabb_max_arr = np.zeros((0, 3), dtype=np.float64)

    def capsule_min_distance(self, p0: np.ndarray, p1: np.ndarray, radius: float) -> float:
        """计算单个世界系胶囊体到工件所有凸包的精确有符号最短距离（向量化 AABB 预筛）。"""
        if self.num_hulls == 0:
            return float("inf")
        cap_min = np.minimum(p0, p1) - radius
        cap_max = np.maximum(p0, p1) + radius
        gaps = np.maximum(0.0, np.maximum(cap_min[None, :] - self.aabb_max_arr, self.aabb_min_arr - cap_max[None, :]))
        lbs = np.linalg.norm(gaps, axis=1)
        order = np.argsort(lbs)

        cap_shape, cap_tf = _capsule_to_coal(p0, p1, radius)
        min_d = float("inf")
        res = coal.DistanceResult()
        for i in order:
            if float(lbs[i]) >= min_d:
                break
            res.clear()
            d = float(coal.distance(cap_shape, cap_tf, self.convex_shapes[int(i)], self._identity, self._dist_req, res))
            if d < min_d:
                min_d = d
                if min_d <= -1e-4:
                    return min_d
        return min_d

    def capsule_collides(self, p0: np.ndarray, p1: np.ndarray, radius: float, clearance: float) -> bool:
        """极速布尔碰撞判定：仅对进入 clearance 包围盒的 0~3 个近邻凸包调用 coal，命中即早停。"""
        if self.num_hulls == 0:
            return False
        pad = radius + clearance
        c_min = np.minimum(p0, p1) - pad
        c_max = np.maximum(p0, p1) + pad
        cand_idx = np.nonzero(
            np.all(self.aabb_max_arr >= c_min[None, :], axis=1)
            & np.all(self.aabb_min_arr <= c_max[None, :], axis=1)
        )[0]
        if len(cand_idx) == 0:
            return False
        cap_shape, cap_tf = _capsule_to_coal(p0, p1, radius)
        res = coal.DistanceResult()
        for i in cand_idx:
            res.clear()
            d = float(coal.distance(cap_shape, cap_tf, self.convex_shapes[int(i)], self._identity, self._dist_req, res))
            if d < clearance:
                return True
        return False

    def robot_collides(
        self,
        capsules_world: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
        clearance: float,
    ) -> bool:
        """极速整臂-工件碰撞早停判定（比全距离计算快 10~20 倍，专供 IK/Bi-RRT 规划内循环）。"""
        if self.num_hulls == 0:
            return False
        # 优先检测最容易碰洞壁的末端工具与前臂（倒序遍历早停最快！）
        for p0, p1, r, _ in reversed(capsules_world):
            if self.capsule_collides(p0, p1, r, clearance):
                return True
        return False

    def robot_min_distance(
        self,
        capsules_world: Sequence[Tuple[np.ndarray, np.ndarray, float, int]],
    ) -> float:
        """计算整台机械臂（所有连杆+工具）到工件凸包群的精确最短距离。"""
        min_d = float("inf")
        for p0, p1, r, _ in capsules_world:
            d = self.capsule_min_distance(p0, p1, r)
            if d < min_d:
                min_d = d
                if min_d <= -1e-4:
                    return min_d
        return min_d
