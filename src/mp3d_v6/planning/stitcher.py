"""
MP3D-Synth v6.0 支持子区间裁剪（Sub-Interval Trimming）的 1–3 臂接力区间覆盖拼接器。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .roadmap import PortalRoadmapTree


@dataclass
class RobotIntervalCandidate:
    """单台机械臂经某棵穿洞树对某条路径连续子区间的精确无碰跟踪候选。"""

    robot_id: int
    tree: PortalRoadmapTree
    attach_node_idx: int
    attach_wp_idx: int           # 经过 edge_collision_free 校验直连 tree.nodes[attach_node_idx] 的精确路点索引
    start_wp: int
    end_wp: int
    q_seg: np.ndarray            # (end_wp - start_wp + 1, 6)
    used_quats: np.ndarray       # (L, 4) 对应完整路径的精确 6-DoF 四元数


def stitch_best_interval_cover(
    arc_lengths: np.ndarray,
    candidates: List[RobotIntervalCandidate],
    robot_load_counts: List[int],
    min_keep_len_m: float,
    prefer_multi_arm: bool = False,
) -> Optional[Tuple[int, int, List[Tuple[RobotIntervalCandidate, int, int]]]]:
    """
    通用 1–3 臂贪心子区间覆盖拼接器（支持裁剪不可达端头，保留最大连续无碰作业段！）：

    返回：`(ts0, ts1, [(cand, local_s, local_e), ...])`，其中 `local_s, local_e` 为相对裁剪区间
    `[ts0..ts1]` 的闭区间局部索引（保证并集严密覆盖 `[0..ts1-ts0]`，且保留原始 `cand` 无损滑轨！）。
    """
    if not candidates:
        return None
    arc = arc_lengths
    best_score = -1e9
    best_res: Optional[Tuple[int, int, List[Tuple[RobotIntervalCandidate, int, int]]]] = None

    # 1. 最优单臂连续区间（轻度偏爱低负载机械臂，避免摆设）
    for c1 in candidates:
        L1 = float(arc[c1.end_wp] - arc[c1.start_wp])
        if L1 < min_keep_len_m or (c1.end_wp - c1.start_wp) < 2:
            continue
        load_pen = 0.015 * float(robot_load_counts[c1.robot_id])
        ext_pen = 0.04 if c1.tree.is_exterior else 0.0
        sc = L1 - load_pen - ext_pen
        if sc > best_score:
            best_score = sc
            best_res = (c1.start_wp, c1.end_wp, [(c1, 0, c1.end_wp - c1.start_wp)])

    # 2. 双臂重叠换臂接力区间
    scands = sorted(candidates, key=lambda c: (c.start_wp, -c.end_wp))
    nh = len(scands)
    two_chains: List[Tuple[int, int, int, RobotIntervalCandidate, RobotIntervalCandidate]] = []
    for i in range(nh):
        c1 = scands[i]
        for j in range(nh):
            if i == j:
                continue
            c2 = scands[j]
            if c1.robot_id == c2.robot_id and c1.tree.tree_id == c2.tree.tree_id:
                continue
            if not (c1.start_wp < c2.start_wp <= c1.end_wp < c2.end_wp):
                continue
            sp = max(c1.start_wp + 2, min(c2.end_wp - 2, (c2.start_wp + c1.end_wp) // 2))
            if not (c2.start_wp <= sp <= c1.end_wp and c1.start_wp + 2 <= sp <= c2.end_wp - 2):
                continue
            if float(arc[sp] - arc[c1.start_wp]) < 0.06 or float(arc[c2.end_wp] - arc[sp]) < 0.06:
                continue
            two_chains.append((c1.start_wp, sp, c2.end_wp, c1, c2))
            L12 = float(arc[c2.end_wp] - arc[c1.start_wp])
            if L12 < min_keep_len_m:
                continue
            bonus = (0.34 if prefer_multi_arm else 0.14) if (c1.robot_id != c2.robot_id) else 0.04
            sc = L12 + bonus - 0.01 * (robot_load_counts[c1.robot_id] + robot_load_counts[c2.robot_id])
            if sc > best_score:
                best_score = sc
                best_res = (
                    c1.start_wp, c2.end_wp,
                    [(c1, 0, sp - c1.start_wp), (c2, sp - c1.start_wp, c2.end_wp - c1.start_wp)],
                )

    # 3. 三臂连续接力区间（专攻 L4 骨干长缝）
    if two_chains and nh >= 3 and prefer_multi_arm:
        for s1, sp1, e2, c1, c2 in two_chains:
            for c3 in scands:
                if (c3.robot_id == c2.robot_id and c3.tree.tree_id == c2.tree.tree_id) or (c3.robot_id == c1.robot_id and c3.tree.tree_id == c1.tree.tree_id):
                    continue
                if not (c2.start_wp < c3.start_wp <= e2 < c3.end_wp and c3.start_wp > sp1 + 1):
                    continue
                sp2 = max(sp1 + 2, min(c3.end_wp - 2, (c3.start_wp + e2) // 2))
                if not (c3.start_wp <= sp2 <= e2 and sp1 + 2 <= sp2 <= c3.end_wp - 2):
                    continue
                if float(arc[sp2] - arc[sp1]) < 0.06 or float(arc[c3.end_wp] - arc[sp2]) < 0.06:
                    continue
                L123 = float(arc[c3.end_wp] - arc[s1])
                if L123 < min_keep_len_m:
                    continue
                n_dist = len({c1.robot_id, c2.robot_id, c3.robot_id})
                sc = L123 + (0.48 if n_dist >= 3 else (0.34 if n_dist == 2 else 0.06))
                if sc > best_score:
                    best_score = sc
                    best_res = (
                        s1, c3.end_wp,
                        [(c1, 0, sp1 - s1), (c2, sp1 - s1, sp2 - s1), (c3, sp2 - s1, c3.end_wp - s1)],
                    )

    return best_res
