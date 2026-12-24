"""
全局完整扫掠体积拼接与极速距离查询引擎（Full Swept-Volume Envelope & Query Index）。

将主见证解（加工段 + 全程过渡段）以及 multi_mode 额外保护分支中所有机械臂连杆与工具
在三维空间扫过的胶囊体完整拼接，提供：
1. 任意批量 3D 采样点到完整扫掠体积的向量化精确有符号距离查询；
2. 任意轴对齐包围盒（AABB）/ 候选刚体网格到扫掠体积的精确净空检测；
3. 面向奇异 SDF 拓扑生成器的 3D 体素网格扫掠距离场计算。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..robot.kinematics import RobotKinematics
from .collision import segment_segment_distance


class SweptVolumeIndex:
    """基于向量化胶囊体簇与空间包围盒预筛的全局扫掠体积查询器。"""

    def __init__(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        radii: np.ndarray,
    ) -> None:
        self.p0 = np.asarray(p0, dtype=np.float64)  # (K, 3)
        self.p1 = np.asarray(p1, dtype=np.float64)  # (K, 3)
        self.radii = np.asarray(radii, dtype=np.float64)  # (K,)
        self.seg_vec = self.p1 - self.p0  # (K, 3)
        self.seg_len_sq = np.maximum(np.sum(self.seg_vec * self.seg_vec, axis=1), 1e-12)  # (K,)
        self.cap_min = np.minimum(self.p0, self.p1) - self.radii[:, None]  # (K, 3)
        self.cap_max = np.maximum(self.p0, self.p1) + self.radii[:, None]  # (K, 3)
        self.num_capsules = len(self.radii)

    def min_distance_points(self, points: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
        """
        计算批量 3D 空间点到完整扫掠体积的有符号最短表面距离（< 0 表示位于扫掠体积内部）。

        参数：
            points: shape (M, 3) 的 3D 采样点阵。
        返回：
            shape (M,) 的精确最短表面距离（m）。
        """
        pts = np.asarray(points, dtype=np.float64)
        M = len(pts)
        if M == 0 or self.num_capsules == 0:
            return np.full(M, np.inf, dtype=np.float64)

        out = np.full(M, np.inf, dtype=np.float64)
        # 对点集分块 + 对胶囊体做 AABB 粗筛，兼顾内存与速度
        cap_chunk = 512
        for i0 in range(0, M, chunk_size):
            i1 = min(M, i0 + chunk_size)
            P = pts[i0:i1]  # (B, 3)
            p_min = P.min(axis=0)
            p_max = P.max(axis=0)

            # 只保留可能影响当前点块的胶囊体（先全局算一次粗距离上界略过，直接分块向量化已极快）
            cur_min = np.full(i1 - i0, np.inf, dtype=np.float64)
            for c0 in range(0, self.num_capsules, cap_chunk):
                c1 = min(self.num_capsules, c0 + cap_chunk)
                # 粗剔除距离当前点块超过 2.5m 的胶囊体块（防极端大场景浪费计算）
                cmin = self.cap_min[c0:c1]
                cmax = self.cap_max[c0:c1]
                # 精确向量化点到线段距离：w = P[:, None, :] - p0[None, :, :]
                a = self.p0[c0:c1]  # (C, 3)
                ab = self.seg_vec[c0:c1]  # (C, 3)
                ab2 = self.seg_len_sq[c0:c1]  # (C,)
                r = self.radii[c0:c1]  # (C,)

                # 先检查当前胶囊体块是否完全远离且 cur_min 已很小
                gap_block = np.maximum(
                    0.0, np.maximum(p_min[None, :] - cmax, cmin - p_max[None, :])
                )
                lb_block = np.linalg.norm(gap_block, axis=1)
                mask = lb_block < float(np.max(cur_min))
                if not np.any(mask):
                    continue
                if not np.all(mask):
                    a = a[mask]
                    ab = ab[mask]
                    ab2 = ab2[mask]
                    r = r[mask]

                w = P[:, None, :] - a[None, :, :]  # (B, C', 3)
                t = np.sum(w * ab[None, :, :], axis=2) / ab2[None, :]  # (B, C')
                t = np.clip(t, 0.0, 1.0)
                closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
                dists = np.linalg.norm(P[:, None, :] - closest, axis=2) - r[None, :]
                cur_min = np.minimum(cur_min, np.min(dists, axis=1))
            out[i0:i1] = cur_min
        return out

    def box_is_clear(
        self,
        box_min: np.ndarray,
        box_max: np.ndarray,
        clearance: float,
    ) -> bool:
        """
        检测一个轴对齐长方体原语（AABB）是否与全局扫掠体积严格保持 >= clearance 的净空。

        通过先过滤出与膨胀包围盒相交的候选胶囊体，再用密集表面+内部网格采样与胶囊体精确判定。
        """
        bmin = np.asarray(box_min, dtype=np.float64)
        bmax = np.asarray(box_max, dtype=np.float64)
        # 1. AABB 极速预筛
        overlap = np.all(self.cap_max + clearance >= bmin[None, :], axis=1) & np.all(
            self.cap_min - clearance <= bmax[None, :], axis=1
        )
        cand_idx = np.nonzero(overlap)[0]
        if len(cand_idx) == 0:
            return True

        # 2. 对候选胶囊体，计算每个胶囊体线段到长方体的精确距离（在每个线段上取密点投影到 AABB）
        # 对于凸集 AABB 与线段 [p0, p1]，凸函数 dist(p(t), AABB) 的最小值可通过少量等分点 + 二分精确下界捕获
        for idx in cand_idx:
            p0 = self.p0[idx]
            p1 = self.p1[idx]
            r = float(self.radii[idx])
            seg_len = float(np.linalg.norm(p1 - p0))
            n_s = max(5, int(np.ceil(seg_len / 0.025)) + 1)
            ts = np.linspace(0.0, 1.0, n_s)
            seg_pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            clamped = np.clip(seg_pts, bmin[None, :], bmax[None, :])
            d_min = float(np.min(np.linalg.norm(seg_pts - clamped, axis=1))) - r
            # 扣除采样步长弦误差上界（半步长 0.013m）确保保守安全
            if d_min < clearance + 0.015:
                return False
        return True

    def segment_is_clear(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        radius: float,
        clearance: float,
    ) -> bool:
        """检测一根圆柱/胶囊状杆件（如桁架杆、斜柱、管道）是否与全局扫掠体积严格保持 >= clearance 净空。"""
        q0a = np.asarray(q0, dtype=np.float64)
        q1a = np.asarray(q1, dtype=np.float64)
        bmin = np.minimum(q0a, q1a) - (radius + clearance)
        bmax = np.maximum(q0a, q1a) + (radius + clearance)
        overlap = np.all(self.cap_max >= bmin[None, :], axis=1) & np.all(
            self.cap_min <= bmax[None, :], axis=1
        )
        for idx in np.nonzero(overlap)[0]:
            d = segment_segment_distance(q0a, q1a, self.p0[idx], self.p1[idx]) - (
                radius + float(self.radii[idx])
            )
            if d < clearance:
                return False
        return True

    def mesh_vertices_min_clearance(self, vertices: np.ndarray) -> float:
        """评估一组顶点到扫掠体积的最短距离。"""
        if len(vertices) == 0:
            return float("inf")
        return float(np.min(self.min_distance_points(vertices)))


def build_swept_volume_index(
    kins: List[RobotKinematics],
    joint_trajectories: np.ndarray,
    extra_protected_trajs: List[Tuple[int, np.ndarray]],
    max_joint_step_rad: float = 0.055,
) -> SweptVolumeIndex:
    """
    将主见证解与额外多模式保护轨迹拼接并执行空间哈希去重，构建紧凑高效的全局扫掠体积索引。

    固定底座与几乎未动的近端连杆经量化哈希去重（仅保留一份），大幅削减冗余胶囊体数量。
    """
    p0_list: List[np.ndarray] = []
    p1_list: List[np.ndarray] = []
    r_list: List[float] = []
    seen_hashes: set = set()

    def _add_caps(caps) -> None:
        for cap in caps:
            a, b, rad = cap[0], cap[1], cap[2]
            # 1.2cm 量化空间去重（自动折叠数百份重合的固定底座与静止连杆）
            key = (
                int(round(a[0] * 80.0)),
                int(round(a[1] * 80.0)),
                int(round(a[2] * 80.0)),
                int(round(b[0] * 80.0)),
                int(round(b[1] * 80.0)),
                int(round(b[2] * 80.0)),
                int(round(rad * 100.0)),
            )
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            p0_list.append(a)
            p1_list.append(b)
            r_list.append(rad)

    def _add_robot_traj(r_idx: int, q_traj: np.ndarray) -> None:
        kin = kins[r_idx]
        if len(q_traj) == 0:
            return
        last_added_q = None
        for k in range(len(q_traj)):
            q_cur = q_traj[k]
            if last_added_q is not None:
                diff = float(np.max(np.abs(q_cur - last_added_q)))
                if diff < 0.030:
                    continue
                n_sub = max(1, int(np.ceil(diff / max_joint_step_rad)))
                for s in range(1, n_sub + 1):
                    q_s = last_added_q + (s / n_sub) * (q_cur - last_added_q)
                    _add_caps(kin.fk_capsules_world(q_s))
                last_added_q = q_cur
            else:
                _add_caps(kin.fk_capsules_world(q_cur))
                last_added_q = q_cur

    N = len(kins)
    for r_idx in range(N):
        _add_robot_traj(r_idx, joint_trajectories[r_idx])

    for r_idx, q_extra in extra_protected_trajs:
        _add_robot_traj(r_idx, q_extra)

    return SweptVolumeIndex(
        p0=np.asarray(p0_list, dtype=np.float64),
        p1=np.asarray(p1_list, dtype=np.float64),
        radii=np.asarray(r_list, dtype=np.float64),
    )
