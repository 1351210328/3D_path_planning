"""
自由空间多机协同见证解规划器（Free-Space Multi-Robot Witness Planner）。

职责：
1. 在空旷空间中对候选 6-DoF 目标路径池进行多臂连续区间覆盖分析（支持双向遍历与中途换臂分段）；
2. 选出足额且 100% 完整覆盖的目标路径，确保包含一定比例的换臂分段路径与多臂竞争路径；
3. 为每台机械臂规划无自碰、无互碰、严格满足速度限位的完整连续轨迹
   （Home -> 过渡 -> 路径分段加工 -> 过渡 -> ... -> Home）；
4. 为标记为 multi_mode 的路径额外采集替代机械臂/替代 IK 分支的保护轨迹，
   用于调控最终场景中“多种方式可达 vs. 仅少量方式可达”的难度结构。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..robot.kinematics import RobotKinematics
from ..schema import PathSegmentAssignment, TargetPath
from .collision import (
    check_inter_robot_collision,
    check_packed_inter_collision,
    check_self_collision,
    pack_capsules,
)


@dataclass
class _PlannedSegment:
    """内部使用的单段待调度加工任务。"""

    path_idx: int
    segment_id: int
    robot_id: int
    start_wp_idx: int
    end_wp_idx: int
    direction: int  # +1 正向，-1 反向
    q_waypoints: np.ndarray  # 按实际执行方向排好序的关节角序列 (K, 6)
    seg_length_m: float
    max_feed_speed_mps: float


@dataclass
class WitnessPlanResult:
    """自由空间见证解规划输出。"""

    selected_paths: List[TargetPath]
    timestamps: np.ndarray  # shape (T,)
    joint_trajectories: np.ndarray  # shape (N, T, 6)
    assignments: List[PathSegmentAssignment]
    witness_makespan_s: float
    num_handoff_paths: int
    num_multi_arm_reachable_paths: int
    # 额外保护轨迹（仅用于扩大 multi_mode 路径的扫掠保护区，不计入主见证解）
    extra_protected_trajs: List[Tuple[int, np.ndarray]]  # [(robot_id, q_traj (K,6)), ...]


def _select_covering_segments(
    L: int,
    positions: np.ndarray,
    robot_base_positions: np.ndarray,
    candidates: List[Tuple[int, int, int, np.ndarray]],
    prefer_split: bool,
    robot_loads: np.ndarray,
    rng: np.random.Generator,
) -> Optional[List[Tuple[int, int, int, np.ndarray]]]:
    """
    从候选区间列表中选出覆盖全部微元边 [0, L-1] 的最少分段组合。

    关键改进（空间就近优先）：优先将每个子段分配给距离该子段几何中心最近的机械臂，
    让机械臂从各自外侧自然伸入作业，避免大臂横劈工件正中央导致核心 3D 骨架被扫空。
    """
    if not candidates:
        return None

    def _seg_dist(r_id: int, s_i: int, e_i: int) -> float:
        mid_pt = positions[(s_i + e_i) // 2]
        return float(np.linalg.norm(mid_pt - robot_base_positions[r_id]))

    full_cands = [c for c in candidates if c[1] == 0 and c[2] == L - 1]
    distinct_robots = set(c[0] for c in candidates)

    # 若要求优先换臂分段（且有 >=2 台机械臂参与候选），寻找“左近右近”两台不同臂的自然接力覆盖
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
                    split_lo = max(mid_lo, s2)
                    split_hi = min(mid_hi, e1)
                    if split_lo > split_hi:
                        split_idx = min(e1, max(s2, (s2 + e1) // 2))
                    else:
                        split_idx = int(rng.integers(split_lo, split_hi + 1))
                    if split_idx <= 1 or split_idx >= L - 2:
                        continue
                    # 强烈偏好各臂处理距离自己底座更近的一端
                    d_spatial = _seg_dist(r1, 0, split_idx) + _seg_dist(r2, split_idx, L - 1)
                    score = d_spatial * 2.4 + float(robot_loads[r1] + robot_loads[r2]) * 0.25 + abs(split_idx - L * 0.5) * 0.03
                    if score < best_score:
                        best_score = score
                        q1_sub = q1[: split_idx - s1 + 1]
                        q2_sub = q2[split_idx - s2 :]
                        best_pair = [
                            (r1, 0, split_idx, q1_sub),
                            (r2, split_idx, L - 1, q2_sub),
                        ]
        if best_pair is not None:
            return best_pair

    # 其次若存在单臂全覆盖且不强制分段，按“空间就近 + 负载均衡”综合选择
    if full_cands and not prefer_split:
        full_cands.sort(
            key=lambda c: _seg_dist(c[0], 0, L - 1) * 2.2 + float(robot_loads[c[0]]) * 0.25 + float(rng.uniform(0.0, 0.12))
        )
        return [full_cands[0]]

    # 贪心区间覆盖（允许 2~3 台臂分段接力覆盖 [0, L-1]，优先就近且延伸远）
    chosen: List[Tuple[int, int, int, np.ndarray]] = []
    cur = 0
    used_robots: List[int] = []
    while cur < L - 1 and len(chosen) < 4:
        covering = [c for c in candidates if c[1] <= cur and c[2] > cur]
        if not covering:
            break
        covering.sort(
            key=lambda c: (
                -c[2] * 0.35 + _seg_dist(c[0], cur, c[2]) * 1.8,
                1 if (used_robots and c[0] == used_robots[-1]) else 0,
                float(robot_loads[c[0]]),
            )
        )
        best = covering[0]
        r_b, s_b, e_b, q_b = best
        q_slice = q_b[cur - s_b :]
        chosen.append((r_b, cur, e_b, q_slice))
        used_robots.append(r_b)
        cur = e_b

    if cur >= L - 1:
        return chosen

    if full_cands:
        full_cands.sort(key=lambda c: _seg_dist(c[0], 0, L - 1) * 2.0 + float(robot_loads[c[0]]) * 0.25)
        return [full_cands[0]]
    return None


def _plan_joint_transition(
    kin: RobotKinematics,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    rng: np.random.Generator,
    dt: float,
    invalid_fn=None,
    vel_scale: float = 0.80,
) -> Optional[np.ndarray]:
    """
    规划单台机械臂从 q_start 到 q_goal 的无自碰、且不撞其他机械臂待机姿的平滑过渡轨迹。

    优先直连线性插值；若中途存在碰撞，则通过安全中继点绕避；全部失败返回 None。
    """
    def _is_invalid(q: np.ndarray) -> bool:
        if invalid_fn is not None:
            return bool(invalid_fn(q))
        return check_self_collision(kin.fk_capsules_world(q))

    def _segment_valid(qa: np.ndarray, qb: np.ndarray) -> bool:
        steps = max(2, int(np.ceil(float(np.max(np.abs(qb - qa))) / 0.08)))
        for s in np.linspace(0.0, 1.0, steps + 1):
            q_mid = (1.0 - s) * qa + s * qb
            if _is_invalid(q_mid):
                return False
        return True

    def _interpolate_timed(waypoints: List[np.ndarray]) -> np.ndarray:
        chunks: List[np.ndarray] = []
        v_lim = kin.q_max_vel * vel_scale
        for i in range(len(waypoints) - 1):
            qa, qb = waypoints[i], waypoints[i + 1]
            dur = float(np.max(np.abs(qb - qa) / np.maximum(v_lim, 1e-4)))
            n_steps = max(2, int(np.ceil(dur / dt)))
            u = np.linspace(0.0, 1.0, n_steps + 1)
            seg = qa[None, :] + u[:, None] * (qb - qa)[None, :]
            chunks.append(seg if i == 0 else seg[1:])
        return np.vstack(chunks) if chunks else q_start[None, :].copy()

    if _segment_valid(q_start, q_goal):
        return _interpolate_timed([q_start, q_goal])

    via_candidates = [kin.home_q]
    for _ in range(35):
        q_mid = 0.5 * (q_start + q_goal) + rng.uniform(-1.0, 1.0, size=6)
        q_mid = np.clip(q_mid, kin.q_min, kin.q_max)
        via_candidates.append(q_mid)

    for q_via in via_candidates:
        if _segment_valid(q_start, q_via) and _segment_valid(q_via, q_goal):
            return _interpolate_timed([q_start, q_via, q_goal])

    return None


def _time_parameterize_work_segment(
    kin: RobotKinematics,
    q_wps: np.ndarray,
    seg_length_m: float,
    max_feed_speed_mps: float,
    dt: float,
    vel_scale: float = 0.82,
) -> Tuple[np.ndarray, List[int]]:
    """
    将加工路径关节路点序列按关节速度上限与加工进给速度上限均匀时间重采样。

    返回：(q_traj (T_seg, 6), wp_frame_offsets 对应每个路点在 q_traj 中的索引)
    """
    v_lim = kin.q_max_vel * vel_scale
    n_wps = len(q_wps)
    if n_wps < 2:
        return q_wps.copy(), [0]

    avg_step_m = seg_length_m / max(1, n_wps - 1)
    min_step_time_feed = avg_step_m / max(0.05, max_feed_speed_mps)

    frames: List[np.ndarray] = [q_wps[0]]
    offsets: List[int] = [0]
    for k in range(n_wps - 1):
        qa, qb = q_wps[k], q_wps[k + 1]
        t_joint = float(np.max(np.abs(qb - qa) / np.maximum(v_lim, 1e-4)))
        t_step = max(t_joint, min_step_time_feed, dt)
        n_sub = max(1, int(np.ceil(t_step / dt)))
        for j in range(1, n_sub + 1):
            alpha = j / n_sub
            frames.append((1.0 - alpha) * qa + alpha * qb)
        offsets.append(len(frames) - 1)

    return np.asarray(frames, dtype=np.float64), offsets


def _ensure_collision_free_homes(
    kins: List[RobotKinematics],
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """确保所有机械臂的初始安全位姿 home_q 之间彼此无互碰且无自碰。"""
    N = len(kins)
    homes = [k.home_q.copy() for k in kins]
    caps_list = [kins[i].fk_capsules_world(homes[i]) for i in range(N)]

    for i in range(N):
        conflict = check_self_collision(caps_list[i])
        if not conflict:
            for j in range(i):
                col, _ = check_inter_robot_collision(caps_list[i], caps_list[j], margin=0.04)
                if col:
                    conflict = True
                    break
        if not conflict:
            continue

        # 采样一个向后收拢的安全停泊姿态
        for _ in range(80):
            q_try = kins[i].home_q + rng.uniform(-0.75, 0.75, size=6)
            q_try = np.clip(q_try, kins[i].q_min, kins[i].q_max)
            c_try = kins[i].fk_capsules_world(q_try)
            if check_self_collision(c_try):
                continue
            ok = True
            for j in range(N):
                if j == i:
                    continue
                col, _ = check_inter_robot_collision(c_try, caps_list[j], margin=0.04)
                if col:
                    ok = False
                    break
            if ok:
                homes[i] = q_try
                caps_list[i] = c_try
                kins[i].home_q = q_try
                kins[i].spec.home_q = q_try.tolist()
                break
    return homes


def solve_free_space_witness(
    kins: List[RobotKinematics],
    candidate_paths: List[TargetPath],
    target_num_paths: int,
    dt: float,
    rng: np.random.Generator,
    inter_robot_margin: float = 0.025,
) -> Optional[WitnessPlanResult]:
    """
    在自由空间内筛选足额目标路径并求解 100% 合法的多机协同见证解。

    返回 WitnessPlanResult；若候选池不足以构成目标数量的有效路径则返回 None。
    """
    N = len(kins)
    robot_base_positions = np.array([k.spec.base_position for k in kins], dtype=np.float64)
    homes = _ensure_collision_free_homes(kins, rng)
    home_caps = [kins[r].fk_capsules_world(homes[r]) for r in range(N)]
    home_packs = [pack_capsules(c) for c in home_caps]

    def _make_static_invalid_fn(r_idx: int):
        """单臂在构型 q 下是否发生自碰，或与其它静止处于 home_q 的机械臂发生互碰（向量化极速版）。"""
        kin_r = kins[r_idx]
        other_packs = [home_packs[j] for j in range(N) if j != r_idx]
        m_inter = inter_robot_margin + 0.008

        def _invalid(q: np.ndarray) -> bool:
            caps = kin_r.fk_capsules_world(q)
            if check_self_collision(caps, margin=0.004):
                return True
            pk = pack_capsules(caps)
            for op in other_packs:
                col, _ = check_packed_inter_collision(pk, op, margin=m_inter)
                if col:
                    return True
            return False

        return _invalid

    static_invalid_fns = [_make_static_invalid_fn(r) for r in range(N)]

    selected_paths: List[TargetPath] = []
    planned_segments: List[_PlannedSegment] = []
    extra_protected: List[Tuple[int, np.ndarray]] = []
    robot_loads = np.zeros(N, dtype=np.float64)
    num_handoff_paths = 0
    num_multi_arm_reachable = 0

    for cand in candidate_paths:
        if len(selected_paths) >= target_num_paths:
            break
        L = len(cand.positions)
        all_intervals: List[Tuple[int, int, int, np.ndarray]] = []
        reaching_robots = set()

        for r_idx, kin in enumerate(kins):
            ivs = kin.track_continuous_intervals(
                cand.positions,
                cand.quaternions_xyzw,
                rng=rng,
                self_collision_fn=static_invalid_fns[r_idx],
                max_joint_jump_rad=0.40,
                min_segment_wps=max(3, min(5, L)),
            )
            if ivs:
                reaching_robots.add(r_idx)
                for s_i, e_i, q_seg in ivs:
                    all_intervals.append((r_idx, s_i, e_i, q_seg))

        if not all_intervals:
            continue

        prefer_split = cand.meta.path_type == "long_handoff_seam"
        chosen = _select_covering_segments(
            L, cand.positions, robot_base_positions, all_intervals, prefer_split, robot_loads, rng
        )
        if chosen is None:
            continue

        # 预先验证所选每个分段都能与本臂 home_q 之间找到无静碰进退过渡，避免后续调度失败
        seg_bundles: List[Tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        all_trans_ok = True
        for seg_idx, (r_id, s_i, e_i, q_seg) in enumerate(chosen):
            direction = 1 if rng.random() < 0.5 else -1
            q_exec = q_seg.copy() if direction == 1 else q_seg[::-1].copy()
            q_in = _plan_joint_transition(
                kins[r_id], homes[r_id], q_exec[0], rng, dt=dt, invalid_fn=static_invalid_fns[r_id]
            )
            if q_in is None:
                all_trans_ok = False
                break
            q_out = _plan_joint_transition(
                kins[r_id], q_exec[-1], homes[r_id], rng, dt=dt, invalid_fn=static_invalid_fns[r_id]
            )
            if q_out is None:
                all_trans_ok = False
                break
            seg_len = float(cand.arc_lengths[e_i] - cand.arc_lengths[s_i])
            seg_bundles.append((seg_idx, r_id, s_i, e_i, direction, q_exec, q_in, q_out, seg_len))
        if not all_trans_ok:
            continue

        new_pid = len(selected_paths)
        cand.meta.path_id = new_pid
        selected_paths.append(cand)

        used_arms = set(b[1] for b in seg_bundles)
        if len(used_arms) >= 2:
            num_handoff_paths += 1
        if len(reaching_robots) >= 2:
            num_multi_arm_reachable += 1

        for seg_idx, r_id, s_i, e_i, direction, q_exec, q_in, q_out, seg_len in seg_bundles:
            robot_loads[r_id] += seg_len + 0.3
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
                )
            )

        # 对 multi_mode 路径，额外保留 1 组不同机械臂或不同构型分支的完整进退保护轨迹
        if cand.meta.reachability_mode == "multi_mode":
            main_r0 = chosen[0][0]
            alt_cands = [c for c in all_intervals if c[0] != main_r0 and (c[2] - c[1]) >= max(3, L // 2)]
            if not alt_cands:
                alt_cands = [
                    c
                    for c in all_intervals
                    if c[0] == main_r0
                    and c[1] == chosen[0][1]
                    and c[2] == chosen[0][2]
                    and float(np.linalg.norm(c[3][0] - chosen[0][3][0])) > 0.50
                ]
            if alt_cands:
                alt_r, _, _, alt_q = alt_cands[0]
                t_in = _plan_joint_transition(
                    kins[alt_r], homes[alt_r], alt_q[0], rng, dt=dt * 2.0, invalid_fn=static_invalid_fns[alt_r]
                )
                t_out = _plan_joint_transition(
                    kins[alt_r], alt_q[-1], homes[alt_r], rng, dt=dt * 2.0, invalid_fn=static_invalid_fns[alt_r]
                )
                if t_in is not None and t_out is not None:
                    extra_protected.append((alt_r, np.vstack([t_in, alt_q, t_out])))

    if len(selected_paths) < max(4, int(target_num_paths * 0.75)):
        return None

    robot_blocks: List[Tuple[int, _PlannedSegment, np.ndarray, int, int]] = []
    for seg in planned_segments:
        r = seg.robot_id
        kin = kins[r]
        q_in = _plan_joint_transition(
            kin, homes[r], seg.q_waypoints[0], rng, dt=dt, invalid_fn=static_invalid_fns[r]
        )
        q_out = _plan_joint_transition(
            kin, seg.q_waypoints[-1], homes[r], rng, dt=dt, invalid_fn=static_invalid_fns[r]
        )
        if q_in is None or q_out is None:
            return None
        q_work, _ = _time_parameterize_work_segment(
            kin, seg.q_waypoints, seg.seg_length_m, seg.max_feed_speed_mps, dt=dt
        )
        work_start = len(q_in) - 1
        work_end = work_start + len(q_work) - 1
        block_q = np.vstack([q_in[:-1], q_work, q_out[1:]])
        robot_blocks.append((r, seg, block_q, work_start, work_end))

    robot_blocks.sort(key=lambda item: -len(item[2]))

    robot_busy_until = np.zeros(N, dtype=int)
    scheduled_blocks: List[Tuple[int, _PlannedSegment, np.ndarray, int, int, int]] = []
    active_packs: List[Dict[int, tuple]] = [{} for _ in range(N)]
    robot_occupied_frames: List[set] = [set() for _ in range(N)]

    for r, seg, block_q, w_s, w_e in robot_blocks:
        B = len(block_q)
        block_packs = [pack_capsules(kins[r].fk_capsules_world(block_q[t])) for t in range(B)]

        t0 = 0
        max_existing = max(1, int(np.max(robot_busy_until)) + 4)
        placed = False

        # 先按 stride=3 粗检再对候选时间窗全帧精确校验，大幅降低无谓检测
        coarse_idx = list(range(0, B, 3))
        if coarse_idx[-1] != B - 1:
            coarse_idx.append(B - 1)

        for _try in range(250):
            if any((t0 + k) in robot_occupied_frames[r] for k in coarse_idx) or any(
                (t0 + k) in robot_occupied_frames[r] for k in range(B)
            ):
                t0 += max(6, B // 4)
                continue

            # 1) 粗步长快筛
            collision_at = -1
            for k in coarse_idx:
                g_t = t0 + k
                p_self = block_packs[k]
                for other in range(N):
                    if other == r:
                        continue
                    p_other = active_packs[other].get(g_t, home_packs[other])
                    col, _ = check_packed_inter_collision(p_self, p_other, margin=inter_robot_margin)
                    if col:
                        collision_at = k
                        break
                if collision_at >= 0:
                    break

            # 2) 粗筛通过后逐帧严格复核
            if collision_at < 0:
                for k in range(B):
                    g_t = t0 + k
                    p_self = block_packs[k]
                    for other in range(N):
                        if other == r:
                            continue
                        p_other = active_packs[other].get(g_t, home_packs[other])
                        col, _ = check_packed_inter_collision(p_self, p_other, margin=inter_robot_margin)
                        if col:
                            collision_at = k
                            break
                    if collision_at >= 0:
                        break

            if collision_at < 0:
                placed = True
                break
            if t0 < max_existing:
                t0 += max(8, min(24, B // 4))
            else:
                t0 = int(np.max(robot_busy_until)) + 2
                max_existing = t0 + B

        if not placed:
            return None

        # 登记该任务块
        for k in range(B):
            g_t = t0 + k
            active_packs[r][g_t] = block_packs[k]
            robot_occupied_frames[r].add(g_t)
        robot_busy_until[r] = max(robot_busy_until[r], t0 + B)
        scheduled_blocks.append((r, seg, block_q, t0, t0 + w_s, t0 + w_e))

    total_frames = max(2, int(np.max(robot_busy_until)) + 1)
    timestamps = np.arange(total_frames, dtype=np.float64) * dt
    joint_trajs = np.zeros((N, total_frames, 6), dtype=np.float64)
    for r in range(N):
        joint_trajs[r, :, :] = homes[r][None, :]

    assignments: List[PathSegmentAssignment] = []
    for r, seg, block_q, t0, g_ws, g_we in scheduled_blocks:
        B = len(block_q)
        joint_trajs[r, t0 : t0 + B, :] = block_q
        assignments.append(
            PathSegmentAssignment(
                path_id=seg.path_idx,
                segment_id=seg.segment_id,
                robot_id=r,
                start_wp_idx=seg.start_wp_idx,
                end_wp_idx=seg.end_wp_idx,
                direction=seg.direction,
                t_start=float(timestamps[g_ws]),
                t_end=float(timestamps[g_we]),
                start_frame_idx=int(g_ws),
                end_frame_idx=int(g_we),
            )
        )

    assignments.sort(key=lambda a: (a.path_id, a.segment_id))
    return WitnessPlanResult(
        selected_paths=selected_paths,
        timestamps=timestamps,
        joint_trajectories=joint_trajs,
        assignments=assignments,
        witness_makespan_s=float(timestamps[-1]),
        num_handoff_paths=num_handoff_paths,
        num_multi_arm_reachable_paths=num_multi_arm_reachable,
        extra_protected_trajs=extra_protected,
    )
