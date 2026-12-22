"""
v2 真实主壳体避障 + RCM 前三轴抑制多机见证解规划器（v2 Shell-Aware Min-J123 Witness Planner）。

核心特性（严格对齐主人拍板修订）：
1. 严格臂-工件零碰撞与单臂零自碰：每一条洞内/孔缘/跨洞加工段及每一段 Home <-> 洞口 <-> 路径起点
   过渡轨迹均在真实主壳体 WorkpieceCoalCollider 约束下规划并 100% 过检；
2. 洞内加工路径强制启用 RCM 前三轴幅度抑制（Weighted Min-J123 IK + 单段前三轴摆幅限位），
   大幅压缩穿洞时的扫掠体积；
3. 刻意解耦动态臂间互碰：2~5 台机械臂从 t=0 同步并行执行各自最优无工件碰轨迹，不人为错峰规避
   臂间动态干涉，由此为阶段二协同避碰规划算法自然提供高价值的多机冲突场景！
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..robot.kinematics import RobotKinematics
from ..schema import PathSegmentAssignment, PortalSpec, TargetPath
from .collision import WorkpieceCoalCollider, check_self_collision
from .rrt_planner import plan_portal_aware_transition, time_parameterize_joint_waypoints


@dataclass
class _PlannedSegment:
    """内部使用的单段待执行加工任务（缓存已验证的 Home 进出洞过渡路点避免重复 Bi-RRT）。"""

    path_idx: int
    segment_id: int
    robot_id: int
    start_wp_idx: int
    end_wp_idx: int
    direction: int
    q_waypoints: np.ndarray  # 按执行方向排好的关节角路点 (K, 6)
    seg_length_m: float
    max_feed_speed_mps: float
    portal_id: int
    j123_range_rad: float
    wps_from_home: List[np.ndarray]
    wps_to_home: List[np.ndarray]


@dataclass
class WitnessPlanResult:
    """v2 真实主壳体避障见证解输出。"""

    selected_paths: List[TargetPath]
    timestamps: np.ndarray  # (T,)
    joint_trajectories: np.ndarray  # (N, T, 6)
    assignments: List[PathSegmentAssignment]
    witness_makespan_s: float
    num_handoff_paths: int
    num_multi_arm_reachable_paths: int
    num_interior_paths: int
    avg_j123_work_range_rad: float
    extra_protected_trajs: List[Tuple[int, np.ndarray]]


def _select_covering_segments(
    L: int,
    positions: np.ndarray,
    robot_base_positions: np.ndarray,
    candidates: List[Tuple[int, int, int, np.ndarray]],
    prefer_split: bool,
    robot_loads: np.ndarray,
    rng: np.random.Generator,
) -> Optional[List[Tuple[int, int, int, np.ndarray]]]:
    """选出覆盖全部微元边 [0, L-1] 的最少分段方案（优先空间就近切入 + 极小前三轴摆幅）。"""
    if not candidates:
        return None

    def _seg_cost(r_id: int, s_i: int, e_i: int, q_seg: np.ndarray) -> float:
        mid_pt = positions[(s_i + e_i) // 2]
        d_base = float(np.linalg.norm(mid_pt - robot_base_positions[r_id]))
        j123_span = float(np.max(np.ptp(q_seg[:, :3], axis=0)))
        return d_base * 1.8 + j123_span * 1.6 + float(robot_loads[r_id]) * 0.22

    full_cands = [c for c in candidates if c[1] == 0 and c[2] == L - 1]
    distinct_robots = set(c[0] for c in candidates)

    if prefer_split and len(distinct_robots) >= 2 and L >= 6:
        best_pair = None
        best_score = float("inf")
        mid_lo = max(2, int(L * 0.25))
        mid_hi = min(L - 3, int(L * 0.75))
        for c1 in candidates:
            r1, s1, e1, q1 = c1
            if s1 != 0 or e1 < mid_lo:
                continue
            for c2 in candidates:
                r2, s2, e2, q2 = c2
                if r2 == r1 or e2 != L - 1:
                    continue
                if s2 <= e1 and s2 <= mid_hi:
                    split_lo, split_hi = max(mid_lo, s2), min(mid_hi, e1)
                    split_idx = min(e1, max(s2, (s2 + e1) // 2)) if split_lo > split_hi else int(rng.integers(split_lo, split_hi + 1))
                    if split_idx <= 1 or split_idx >= L - 2:
                        continue
                    q1_sub = q1[: split_idx - s1 + 1]
                    q2_sub = q2[split_idx - s2 :]
                    score = _seg_cost(r1, 0, split_idx, q1_sub) + _seg_cost(r2, split_idx, L - 1, q2_sub)
                    if score < best_score:
                        best_score = score
                        best_pair = [(r1, 0, split_idx, q1_sub), (r2, split_idx, L - 1, q2_sub)]
        if best_pair is not None:
            return best_pair

    if full_cands and not prefer_split:
        full_cands.sort(key=lambda c: _seg_cost(c[0], 0, L - 1, c[3]) + float(rng.uniform(0.0, 0.08)))
        return [full_cands[0]]

    # 贪心换臂分段覆盖
    chosen: List[Tuple[int, int, int, np.ndarray]] = []
    cur = 0
    used_robots: List[int] = []
    while cur < L - 1 and len(chosen) < 4:
        covering = [c for c in candidates if c[1] <= cur and c[2] > cur]
        if not covering:
            break
        covering.sort(
            key=lambda c: (
                -c[2] * 0.40 + _seg_cost(c[0], cur, c[2], c[3][cur - c[1] :]),
                1 if (used_robots and c[0] == used_robots[-1]) else 0,
            )
        )
        r_b, s_b, e_b, q_b = covering[0]
        chosen.append((r_b, cur, e_b, q_b[cur - s_b :]))
        used_robots.append(r_b)
        cur = e_b

    if cur >= L - 1:
        return chosen
    if full_cands:
        full_cands.sort(key=lambda c: _seg_cost(c[0], 0, L - 1, c[3]))
        return [full_cands[0]]
    return None


def _time_parameterize_work_segment(
    kin: RobotKinematics,
    q_wps: np.ndarray,
    seg_length_m: float,
    max_feed_speed_mps: float,
    dt: float,
    vel_scale: float = 0.82,
) -> np.ndarray:
    """将加工段关节路点按关节速度上限与加工线速度上限均匀时间重采样。"""
    v_lim = kin.q_max_vel * vel_scale
    n_wps = len(q_wps)
    if n_wps < 2:
        return q_wps.copy()
    avg_step_m = seg_length_m / max(1, n_wps - 1)
    min_step_time_feed = avg_step_m / max(0.05, max_feed_speed_mps)

    frames: List[np.ndarray] = [q_wps[0]]
    for k in range(n_wps - 1):
        qa, qb = q_wps[k], q_wps[k + 1]
        t_joint = float(np.max(np.abs(qb - qa) / np.maximum(v_lim, 1e-4)))
        t_step = max(t_joint, min_step_time_feed, dt)
        n_sub = max(1, int(np.ceil(t_step / dt)))
        for j in range(1, n_sub + 1):
            alpha = j / n_sub
            frames.append((1.0 - alpha) * qa + alpha * qb)
    return np.asarray(frames, dtype=np.float64)


def solve_free_space_witness(
    kins: List[RobotKinematics],
    candidate_paths: List[TargetPath],
    target_num_paths: int,
    dt: float,
    rng: np.random.Generator,
    inter_robot_margin: float = 0.0,
    wp_collider: Optional[WorkpieceCoalCollider] = None,
    portals: Optional[List[PortalSpec]] = None,
    shell_clearance_m: float = 0.015,
    max_interior_j123_span_rad: float = 0.68,
) -> Optional[WitnessPlanResult]:
    """
    在真实主壳体避障约束下，求解 2~5 台实体机械臂的完整穿洞加工见证解。

    严格确保：
    - 每台臂的每帧轨迹（含 Home 出发、外部绕障、窄洞进入、低前三轴摆幅加工、安全退出、回 Home）
      与 3D 工件严格 0 碰撞且单臂 0 自碰；
    - 不对多台臂之间做人为避碰错峰，保留自然并行冲突度供阶段二多机协同算法发挥。
    """
    _ = inter_robot_margin
    N = len(kins)
    robot_base_positions = np.array([k.spec.base_position for k in kins], dtype=np.float64)
    homes = [k.home_q.copy() for k in kins]
    portal_by_id: Dict[int, PortalSpec] = {p.portal_id: p for p in (portals or [])}

    def _make_shell_invalid_fn(r_idx: int):
        kin_r = kins[r_idx]

        def _invalid(q: np.ndarray) -> bool:
            caps = kin_r.fk_capsules_world(q)
            if check_self_collision(caps, margin=0.004):
                return True
            if wp_collider is not None and wp_collider.robot_collides(caps, shell_clearance_m):
                return True
            return False

        return _invalid

    def _make_clearance_fn(r_idx: int):
        kin_r = kins[r_idx]

        def _clr(q: np.ndarray) -> float:
            if wp_collider is None:
                return 0.5
            return float(wp_collider.robot_min_distance(kin_r.fk_capsules_world(q)))

        return _clr

    invalid_fns = [_make_shell_invalid_fn(r) for r in range(N)]
    clearance_fns = [_make_clearance_fn(r) for r in range(N)]

    # 首先校验全部机械臂的 home_q 相对主壳体严格无碰撞
    for r in range(N):
        if invalid_fns[r](homes[r]):
            return None

    selected_paths: List[TargetPath] = []
    planned_segments: List[_PlannedSegment] = []
    robot_loads = np.zeros(N, dtype=np.float64)
    num_handoff_paths = 0
    num_multi_arm_reachable = 0
    num_interior_paths = 0

    # 按语义类型分桶均衡抽取：优先保障 ~50% 深腔钻洞路径、~25% 跨洞换臂长路径、~25% 孔缘路径
    int_cands = [c for c in candidate_paths if c.meta.path_type == "portal_interior_seam"]
    ho_cands = [c for c in candidate_paths if c.meta.path_type == "cross_portal_handoff_seam"]
    rim_cands = [c for c in candidate_paths if c.meta.path_type not in ("portal_interior_seam", "cross_portal_handoff_seam")]

    quota_int = max(4, int(round(target_num_paths * 0.50)))
    quota_ho = max(2, int(round(target_num_paths * 0.25)))
    quota_rim = max(2, target_num_paths - quota_int - quota_ho)
    buckets = [
        (int_cands, quota_int),
        (ho_cands, quota_ho),
        (rim_cands, quota_rim),
    ]
    leftovers: List[TargetPath] = []

    def _try_accept_candidate(cand: TargetPath) -> bool:
        nonlocal num_handoff_paths, num_multi_arm_reachable, num_interior_paths
        L = len(cand.positions)
        portal = portal_by_id.get(cand.meta.portal_id)
        portal_in_dir = (-np.asarray(portal.entry_normal, dtype=np.float64)) if portal is not None else None
        is_int = cand.meta.is_interior

        all_intervals: List[Tuple[int, int, int, np.ndarray]] = []
        reaching_robots = set()

        for r_idx, kin in enumerate(kins):
            if portal is not None:
                c_p = np.asarray(portal.center, dtype=np.float64)
                n_out = np.asarray(portal.entry_normal, dtype=np.float64)
                to_base = robot_base_positions[r_idx] - c_p
                if float(np.linalg.norm(to_base)) > kin.spec.approx_reach + 0.30:
                    continue
                if is_int and abs(n_out[2]) < 0.55 and float(np.dot(to_base, n_out)) < -0.30:
                    continue

            ivs = kin.track_continuous_intervals(
                cand.positions,
                cand.quaternions_xyzw,
                rng=rng,
                self_collision_fn=invalid_fns[r_idx],
                max_joint_jump_rad=0.38,
                min_segment_wps=max(3, min(5, L)),
                min_j123=is_int,
                max_j123_span_rad=(max_interior_j123_span_rad if is_int else None),
                portal_entry_dir=portal_in_dir,
                clearance_score_fn=clearance_fns[r_idx],
            )
            if ivs:
                reaching_robots.add(r_idx)
                for s_i, e_i, q_seg in ivs:
                    all_intervals.append((r_idx, s_i, e_i, q_seg))

        if not all_intervals:
            return False

        prefer_split = cand.meta.path_type == "cross_portal_handoff_seam"
        chosen = _select_covering_segments(
            L, cand.positions, robot_base_positions, all_intervals, prefer_split, robot_loads, rng
        )
        if chosen is None:
            return False

        # 关键保障（主人第 4 点核心要求）：
        # 立即校验并缓存每一段 Home -> 绕障进洞 -> 加工起点，以及加工终点 -> 安全退洞 -> Home 的完整无碰解！
        verified_segs: List[Tuple[int, int, int, int, int, np.ndarray, float, float, List[np.ndarray], List[np.ndarray]]] = []
        for seg_idx, (r_id, s_i, e_i, q_seg) in enumerate(chosen):
            direction = 1 if rng.random() < 0.5 else -1
            q_exec = q_seg.copy() if direction == 1 else q_seg[::-1].copy()
            p_in = plan_portal_aware_transition(
                kins[r_id], homes[r_id], q_exec[0], invalid_fns[r_id], rng, start_portal=None, goal_portal=portal
            )
            if p_in is None:
                return False
            p_out = plan_portal_aware_transition(
                kins[r_id], q_exec[-1], homes[r_id], invalid_fns[r_id], rng, start_portal=portal, goal_portal=None
            )
            if p_out is None:
                return False
            seg_len = float(cand.arc_lengths[e_i] - cand.arc_lengths[s_i])
            j123_span = float(np.max(np.ptp(q_exec[:, :3], axis=0)))
            verified_segs.append((seg_idx, r_id, s_i, e_i, direction, q_exec, seg_len, j123_span, p_in, p_out))

        new_pid = len(selected_paths)
        cand.meta.path_id = new_pid
        selected_paths.append(cand)

        if len(set(v[1] for v in verified_segs)) >= 2:
            num_handoff_paths += 1
        if len(reaching_robots) >= 2:
            num_multi_arm_reachable += 1
        if is_int:
            num_interior_paths += 1

        for seg_idx, r_id, s_i, e_i, direction, q_exec, seg_len, j123_span, p_in, p_out in verified_segs:
            robot_loads[r_id] += seg_len + 0.35
            planned_segments.append(
                _PlannedSegment(
                    path_idx=new_pid,
                    segment_id=seg_idx,
                    robot_id=r_id,
                    start_wp_idx=s_i,
                    end_wp_idx=e_i,
                    direction=direction,
                    q_waypoints=q_exec,
                    seg_length_m=seg_len,
                    max_feed_speed_mps=cand.meta.max_feed_speed_mps,
                    portal_id=cand.meta.portal_id,
                    j123_range_rad=j123_span,
                    wps_from_home=p_in,
                    wps_to_home=p_out,
                )
            )
        return True

    # 第一轮：按桶完成各类目标路径配额
    for bucket, quota in buckets:
        accepted_here = 0
        for idx_c, cand in enumerate(bucket):
            if accepted_here >= quota or len(selected_paths) >= target_num_paths:
                leftovers.extend(bucket[idx_c:])
                break
            if _try_accept_candidate(cand):
                accepted_here += 1

    # 第二轮：若某类配额未满，从其余未尝试候选中自动补足至 target_num_paths
    for cand in leftovers:
        if len(selected_paths) >= target_num_paths:
            break
        _try_accept_candidate(cand)

    if len(selected_paths) < max(6, int(target_num_paths * 0.65)):
        return None

    # 为每台机械臂独立拼接从 t=0 出发的完整连续轨迹：
    # Home -> (绕障进洞) -> 加工段 1 -> (退洞绕障进下一洞) -> 加工段 2 -> ... -> (退洞) -> Home
    per_robot_segs: Dict[int, List[_PlannedSegment]] = {r: [] for r in range(N)}
    for seg in planned_segments:
        per_robot_segs[seg.robot_id].append(seg)

    per_robot_trajs: List[np.ndarray] = []
    assignments: List[PathSegmentAssignment] = []

    for r in range(N):
        kin = kins[r]
        segs = per_robot_segs[r]
        if not segs:
            per_robot_trajs.append(homes[r][None, :].copy())
            continue

        # 按孔洞分组 + 最近邻排序，减少多余进出洞次数
        ordered: List[_PlannedSegment] = []
        rem = list(segs)
        cur_q = homes[r]
        cur_pid = -1
        while rem:
            rem.sort(key=lambda s: (0 if s.portal_id == cur_pid else 1, float(np.linalg.norm(s.q_waypoints[0] - cur_q))))
            nxt = rem.pop(0)
            ordered.append(nxt)
            cur_q = nxt.q_waypoints[-1]
            cur_pid = nxt.portal_id

        frames_chunks: List[np.ndarray] = [homes[r][None, :].copy()]
        cur_q = homes[r]
        cur_portal: Optional[PortalSpec] = None
        prev_seg: Optional[_PlannedSegment] = None
        cur_frame_count = 1

        for seg in ordered:
            nxt_portal = portal_by_id.get(seg.portal_id)
            if prev_seg is None:
                # 首段直接复用已验证的 Home -> 加工起点 过渡路点，零重复规划开销！
                wps_trans = seg.wps_from_home
            else:
                # 优先尝试直接段间过渡（更短更紧凑），失败则无缝经 Home 中转（100% 必通！）
                wps_trans = plan_portal_aware_transition(
                    kin, cur_q, seg.q_waypoints[0], invalid_fns[r], rng, start_portal=cur_portal, goal_portal=nxt_portal
                )
                if wps_trans is None:
                    wps_trans = prev_seg.wps_to_home + seg.wps_from_home[1:]

            q_trans = time_parameterize_joint_waypoints(kin, wps_trans, dt=dt, vel_scale=0.80)
            frames_chunks.append(q_trans[1:])
            cur_frame_count += len(q_trans) - 1

            work_start_f = cur_frame_count - 1
            q_work = _time_parameterize_work_segment(
                kin, seg.q_waypoints, seg.seg_length_m, seg.max_feed_speed_mps, dt=dt, vel_scale=0.82
            )
            frames_chunks.append(q_work[1:])
            cur_frame_count += len(q_work) - 1
            work_end_f = cur_frame_count - 1

            assignments.append(
                PathSegmentAssignment(
                    path_id=seg.path_idx,
                    segment_id=seg.segment_id,
                    robot_id=r,
                    start_wp_idx=seg.start_wp_idx,
                    end_wp_idx=seg.end_wp_idx,
                    direction=seg.direction,
                    t_start=float(work_start_f * dt),
                    t_end=float(work_end_f * dt),
                    start_frame_idx=int(work_start_f),
                    end_frame_idx=int(work_end_f),
                    j123_range_rad=float(seg.j123_range_rad),
                )
            )
            cur_q = seg.q_waypoints[-1]
            cur_portal = nxt_portal
            prev_seg = seg

        # 收尾直接复用已验证的安全退洞回 Home 路点
        assert prev_seg is not None
        q_back = time_parameterize_joint_waypoints(kin, prev_seg.wps_to_home, dt=dt, vel_scale=0.80)
        frames_chunks.append(q_back[1:])
        per_robot_trajs.append(np.vstack(frames_chunks))

    total_frames = max(2, max(len(t) for t in per_robot_trajs))
    timestamps = np.arange(total_frames, dtype=np.float64) * dt
    joint_trajs = np.zeros((N, total_frames, 6), dtype=np.float64)
    for r in range(N):
        tr = per_robot_trajs[r]
        joint_trajs[r, : len(tr), :] = tr
        if len(tr) < total_frames:
            joint_trajs[r, len(tr) :, :] = homes[r][None, :]

    assignments.sort(key=lambda a: (a.path_id, a.segment_id))
    j123_vals = [a.j123_range_rad for a in assignments]
    avg_j123 = float(np.mean(j123_vals)) if j123_vals else 0.0

    return WitnessPlanResult(
        selected_paths=selected_paths,
        timestamps=timestamps,
        joint_trajectories=joint_trajs,
        assignments=assignments,
        witness_makespan_s=float(timestamps[-1]),
        num_handoff_paths=num_handoff_paths,
        num_multi_arm_reachable_paths=num_multi_arm_reachable,
        num_interior_paths=num_interior_paths,
        avg_j123_work_range_rad=avg_j123,
        extra_protected_trajs=[],
    )
