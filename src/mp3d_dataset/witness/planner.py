"""
v3 跨腔视线孔洞路由 + 极窄可行窗筛查 + RCM 前三轴抑制多机见证解规划器。

核心升级（全面对齐 v3 需求文档）：
1. 全局视线孔洞路由（Line-of-Sight Multi-Portal Routing）：打破同侧洞口限制，自动识别并优先
   使用位于工件对侧的机械臂从对面窗户/洞口穿越整个内腔加工远侧角落（cross_body_corner_seam）；
2. 极窄可行运动窗口定量探针（evaluate_corridor_narrowness）：在加工段起/中/终施加 ±10.3°
   关节空间随机微扰，量化碰撞存活率（corridor_survival_rate），优先选拔窄走廊高难解；
3. 五类贴面路径均衡配额（~27% 对侧跨窗 / ~33% 深腔折角 / ~18% 腔内换臂 / ~12% 外凹槽 / ~10% 常规简单）；
4. 严守臂-工件 0 碰、单臂 0 自碰、全程 Home 无碰连通与洞内 RCM Min-J123 抑制，刻意解耦并保留动态臂间冲突度！
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..robot.kinematics import RobotKinematics
from ..schema import PathSegmentAssignment, PortalSpec, TargetPath, TargetPathMeta
from .collision import WorkpieceCoalCollider, check_self_collision
from .rrt_planner import plan_portal_aware_transition, time_parameterize_joint_waypoints


@dataclass
class _PlannedSegment:
    """内部使用的单段待执行加工任务（缓存已验证的 Home 进出洞路点与实际穿入孔洞）。"""

    path_idx: int
    segment_id: int
    robot_id: int
    start_wp_idx: int
    end_wp_idx: int
    direction: int
    q_waypoints: np.ndarray
    seg_length_m: float
    max_feed_speed_mps: float
    entry_portal_id: int
    j123_range_rad: float
    is_cross_body: bool
    corridor_survival_rate: float
    wps_from_home: List[np.ndarray]
    wps_to_home: List[np.ndarray]


@dataclass
class WitnessPlanResult:
    """v3 真实主壳体避障穿洞见证解输出。"""

    selected_paths: List[TargetPath]
    timestamps: np.ndarray
    joint_trajectories: np.ndarray
    assignments: List[PathSegmentAssignment]
    witness_makespan_s: float
    num_handoff_paths: int
    num_multi_arm_reachable_paths: int
    num_interior_paths: int
    num_cross_body_paths: int
    num_corner_paths: int
    num_narrow_corridor_paths: int
    num_simple_paths: int
    avg_j123_work_range_rad: float
    avg_corridor_survival_rate: float
    extra_protected_trajs: List[Tuple[int, np.ndarray]]


def evaluate_corridor_narrowness(
    kin: RobotKinematics,
    q_exec: np.ndarray,
    wp_collider: Optional[WorkpieceCoalCollider],
    rng: np.random.Generator,
    num_samples: int = 24,
    delta_rad: float = 0.18,
) -> float:
    """
    定量测量加工段所处运动走廊的狭窄程度（±10.3° 前四轴随机微扰无工件碰存活率）。

    返回 survival_rate ∈ [0.0, 1.0]：越低代表可行运动窗口越狭窄、避障求解越具挑战性！
    """
    if wp_collider is None or len(q_exec) == 0:
        return 1.0
    anchors = [0, len(q_exec) // 2, len(q_exec) - 1]
    per_anchor = max(4, num_samples // len(anchors))
    survived = 0
    total = 0
    for a_i in anchors:
        q0 = q_exec[a_i]
        for _ in range(per_anchor):
            dq = np.zeros(6, dtype=np.float64)
            dq[:4] = rng.uniform(-delta_rad, delta_rad, size=4)
            q_p = np.clip(q0 + dq, kin.q_min, kin.q_max)
            caps = kin.fk_capsules_world(q_p)
            if not wp_collider.robot_collides(caps, 0.005):
                survived += 1
            total += 1
    return float(survived / max(1, total))


def _check_cross_body_reach(
    base_pos: np.ndarray,
    path_mid: np.ndarray,
    portal: Optional[PortalSpec],
    wp_center: np.ndarray,
) -> bool:
    """判断机械臂经由 portal 加工 path_mid 是否构成真正的对侧跨窗/深跨腔作业。"""
    if portal is None:
        return False
    p_c = np.asarray(portal.center, dtype=np.float64)
    p_n = np.asarray(portal.entry_normal, dtype=np.float64)
    depth_in = float(np.dot(p_c - path_mid, p_n))
    # 条件 1：沿入洞法向轴线，机械臂底座与目标路径分处工件中轴面的相反两侧（跨过中心平面 >= 12cm！）
    base_side = float(np.dot(base_pos - wp_center, p_n))
    path_side = float(np.dot(path_mid - wp_center, p_n))
    # 若为顶部洞口，落地臂（位于洞口下方）不得误判为跨顶穿洞！
    if p_n[2] > 0.65 and base_pos[2] + 0.75 < p_c[2]:
        return False
    opposite_half = (base_side > 0.25) and (path_side < -0.10)
    # 条件 2：或从该孔洞直穿深入腔室 >= 0.72m（跨越超过半个车宽/舱宽！）
    deep_across = (depth_in >= 0.72) and (base_side > 0.05)
    return (opposite_half and depth_in >= 0.42) or deep_across


def _find_candidate_entry_portals(
    r_base: np.ndarray,
    r_reach: float,
    path_positions: np.ndarray,
    portals: List[PortalSpec],
    wp_collider: Optional[WorkpieceCoalCollider],
    wp_center: np.ndarray,
    require_cross_body: bool,
) -> List[Tuple[PortalSpec, bool]]:
    """
    为指定机械臂与腔内目标路径筛选全部具备无遮挡视线、且位于该臂正面可达锥角内的合法入洞口。
    对长跨度腔内换臂路径同时测试起/中/终三个锚点，只要任意一段有畅通视线即可经该洞口分段接力！
    """
    L = len(path_positions)
    sample_pts = [path_positions[L // 2], path_positions[max(0, L // 5)], path_positions[min(L - 1, (4 * L) // 5)]]
    out: List[Tuple[PortalSpec, bool, float]] = []
    for p in portals:
        pc = np.asarray(p.center, dtype=np.float64)
        pn = np.asarray(p.entry_normal, dtype=np.float64)
        to_b = r_base - pc
        dist_b = float(np.linalg.norm(to_b))
        if dist_b < 0.28 or dist_b > r_reach * 0.94:
            continue
        # 顶洞必须由肩高接近或高于顶面的机械臂进入，严禁将落地矮肩臂错误路由至 2m 高顶窗！
        if pn[2] >= 0.65:
            if r_base[2] + 0.85 < pc[2]:
                continue
        elif float(np.dot(to_b / dist_b, pn)) < 0.20:
            continue

        best_pt = None
        best_dist = float("inf")
        for sp in sample_pts:
            depth_in = float(np.dot(pc - sp, pn))
            if depth_in < 0.06:
                continue
            if wp_collider is not None:
                p_start = pc - 0.04 * pn
                v_ray = sp - p_start
                ray_l = float(np.linalg.norm(v_ray))
                if ray_l > 0.16:
                    p_end = sp - (0.07 / ray_l) * v_ray
                    if wp_collider.capsule_collides(p_start, p_end, 0.032, 0.0):
                        continue
            d_tot = dist_b + float(np.linalg.norm(sp - pc))
            if d_tot < best_dist:
                best_dist = d_tot
                best_pt = sp

        if best_pt is None:
            continue
        is_cb = _check_cross_body_reach(r_base, best_pt, p, wp_center)
        if require_cross_body and not is_cb:
            continue
        out.append((p, is_cb, best_dist))

    out.sort(key=lambda x: (0 if x[1] else 1, x[2]))
    return [(p, is_cb) for p, is_cb, _ in out[:2]]


def _select_covering_segments(
    L: int,
    positions: np.ndarray,
    robot_base_positions: np.ndarray,
    candidates: List[Tuple[int, int, int, np.ndarray, int, bool]],
    prefer_split: bool,
    robot_loads: np.ndarray,
    rng: np.random.Generator,
) -> Optional[List[Tuple[int, int, int, np.ndarray, int, bool]]]:
    """
    选出覆盖全部微元边 [0, L-1] 的最优分段方案。
    candidates 元素：(robot_id, s_i, e_i, q_seg, entry_portal_id, is_cross_body)
    """
    if not candidates:
        return None

    def _seg_cost(r_id: int, s_i: int, e_i: int, q_seg: np.ndarray, is_cb: bool) -> float:
        mid_pt = positions[(s_i + e_i) // 2]
        d_base = float(np.linalg.norm(mid_pt - robot_base_positions[r_id]))
        j123_span = float(np.max(np.ptp(q_seg[:, :3], axis=0)))
        cb_bonus = -0.85 if is_cb else 0.0
        return d_base * 1.1 + j123_span * 1.6 + float(robot_loads[r_id]) * 0.22 + cb_bonus

    full_cands = [c for c in candidates if c[1] == 0 and c[2] == L - 1]
    distinct_robots = set(c[0] for c in candidates)

    if prefer_split and len(distinct_robots) >= 2 and L >= 6:
        best_pair = None
        best_score = float("inf")
        mid_lo = max(2, int(L * 0.25))
        mid_hi = min(L - 3, int(L * 0.75))
        for c1 in candidates:
            r1, s1, e1, q1, p1, cb1 = c1
            if s1 != 0 or e1 < mid_lo:
                continue
            for c2 in candidates:
                r2, s2, e2, q2, p2, cb2 = c2
                if r2 == r1 or e2 != L - 1:
                    continue
                if s2 <= e1 and s2 <= mid_hi:
                    split_lo, split_hi = max(mid_lo, s2), min(mid_hi, e1)
                    split_idx = min(e1, max(s2, (s2 + e1) // 2)) if split_lo > split_hi else int(rng.integers(split_lo, split_hi + 1))
                    if split_idx <= 1 or split_idx >= L - 2:
                        continue
                    q1_sub = q1[: split_idx - s1 + 1]
                    q2_sub = q2[split_idx - s2 :]
                    # 优先选择从不同孔洞分段接力的双臂组合
                    diff_portal_bonus = -0.6 if (p1 >= 0 and p2 >= 0 and p1 != p2) else 0.0
                    score = _seg_cost(r1, 0, split_idx, q1_sub, cb1) + _seg_cost(r2, split_idx, L - 1, q2_sub, cb2) + diff_portal_bonus
                    if score < best_score:
                        best_score = score
                        best_pair = [(r1, 0, split_idx, q1_sub, p1, cb1), (r2, split_idx, L - 1, q2_sub, p2, cb2)]
        if best_pair is not None:
            return best_pair

    if full_cands and not prefer_split:
        full_cands.sort(key=lambda c: _seg_cost(c[0], 0, L - 1, c[3], c[5]) + float(rng.uniform(0.0, 0.08)))
        return [full_cands[0]]

    # 贪心换臂分段覆盖
    chosen: List[Tuple[int, int, int, np.ndarray, int, bool]] = []
    cur = 0
    used_robots: List[int] = []
    while cur < L - 1 and len(chosen) < 4:
        covering = [c for c in candidates if c[1] <= cur and c[2] > cur]
        if not covering:
            break
        covering.sort(
            key=lambda c: (
                -c[2] * 0.40 + _seg_cost(c[0], cur, c[2], c[3][cur - c[1] :], c[5]),
                1 if (used_robots and c[0] == used_robots[-1]) else 0,
            )
        )
        r_b, s_b, e_b, q_b, p_b, cb_b = covering[0]
        chosen.append((r_b, cur, e_b, q_b[cur - s_b :], p_b, cb_b))
        used_robots.append(r_b)
        cur = e_b

    if cur >= L - 1:
        return chosen
    if full_cands:
        full_cands.sort(key=lambda c: _seg_cost(c[0], 0, L - 1, c[3], c[5]))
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
    shell_clearance_m: float = 0.014,
    max_interior_j123_span_rad: float = 0.68,
) -> Optional[WitnessPlanResult]:
    """
    在真实封闭主壳体避障下，执行 v3 跨腔视线孔洞路由、极窄走廊筛查与深腔 Bi-RRT 穿洞见证规划。
    """
    _ = inter_robot_margin
    N = len(kins)
    robot_base_positions = np.array([k.spec.base_position for k in kins], dtype=np.float64)
    homes = [k.home_q.copy() for k in kins]
    portals_list = list(portals or [])
    portal_by_id: Dict[int, PortalSpec] = {p.portal_id: p for p in portals_list}

    if portals_list:
        wp_center = 0.5 * (
            np.asarray(portals_list[0].cavity_bbox_min, dtype=np.float64)
            + np.asarray(portals_list[0].cavity_bbox_max, dtype=np.float64)
        )
    else:
        wp_center = np.array([0.0, 0.0, 0.9], dtype=np.float64)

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

    for r in range(N):
        if invalid_fns[r](homes[r]):
            return None

    selected_paths: List[TargetPath] = []
    planned_segments: List[_PlannedSegment] = []
    robot_loads = np.zeros(N, dtype=np.float64)
    num_handoff_paths = 0
    num_multi_arm_reachable = 0
    num_interior_paths = 0
    num_cross_body_paths = 0
    num_corner_paths = 0
    num_narrow_corridor_paths = 0
    num_simple_paths = 0

    # 五类贴面路径精准分桶配额（27% 对侧跨窗 / 33% 深腔折角 / 18% 腔内换臂 / 12% 外凹槽 / 10% 常规简单）
    cb_cands = [c for c in candidate_paths if c.meta.path_type == "cross_body_corner_seam"]
    dc_cands = [c for c in candidate_paths if c.meta.path_type == "deep_corner_pocket_seam"]
    ho_cands = [c for c in candidate_paths if c.meta.path_type == "interior_surface_handoff_seam"]
    ex_cands = [c for c in candidate_paths if c.meta.path_type == "tight_crease_exterior_seam"]
    sp_cands = [c for c in candidate_paths if c.meta.path_type == "simple_accessible_seam"]

    q_cb = max(2, int(round(target_num_paths * 0.27)))
    q_dc = max(3, int(round(target_num_paths * 0.33)))
    q_ho = max(2, int(round(target_num_paths * 0.18)))
    q_ex = max(1, int(round(target_num_paths * 0.12)))
    q_sp = max(1, int(round(target_num_paths * 0.10)))

    buckets = [
        (cb_cands, q_cb, True),   # 严格要求实证对侧跨窗
        (dc_cands, q_dc, False),
        (ho_cands, q_ho, False),
        (ex_cands, q_ex, False),
        (sp_cands, q_sp, False),
    ]
    leftovers: List[Tuple[TargetPath, bool]] = []

    def _try_accept_candidate(cand: TargetPath, strict_cross_body: bool) -> bool:
        nonlocal num_handoff_paths, num_multi_arm_reachable, num_interior_paths
        nonlocal num_cross_body_paths, num_corner_paths, num_narrow_corridor_paths, num_simple_paths

        L = len(cand.positions)
        path_mid = cand.positions[L // 2]
        is_int = cand.meta.is_interior
        ptype = cand.meta.path_type

        # (robot_id, s_i, e_i, q_seg, entry_portal_id, is_cross_body)
        all_intervals: List[Tuple[int, int, int, np.ndarray, int, bool]] = []
        reaching_robots = set()

        for r_idx, kin in enumerate(kins):
            if is_int and portals_list:
                entry_cands = _find_candidate_entry_portals(
                    kin.shoulder_pos_world,
                    kin.shoulder_reach,
                    cand.positions,
                    portals_list,
                    wp_collider,
                    wp_center,
                    require_cross_body=strict_cross_body,
                )
                if not entry_cands:
                    continue
                for portal_use, is_cb in entry_cands:
                    p_center = np.asarray(portal_use.center, dtype=np.float64)
                    p_in_dir = path_mid - p_center
                    pn = float(np.linalg.norm(p_in_dir))
                    p_in_dir = p_in_dir / pn if pn > 1e-5 else -np.asarray(portal_use.entry_normal, dtype=np.float64)
                    ivs = kin.track_continuous_intervals(
                        cand.positions,
                        cand.quaternions_xyzw,
                        rng=rng,
                        self_collision_fn=invalid_fns[r_idx],
                        max_joint_jump_rad=0.40,
                        min_segment_wps=max(3, min(5, L)),
                        min_j123=True,
                        max_j123_span_rad=(
                            max_interior_j123_span_rad * 1.65
                            if ptype == "interior_surface_handoff_seam"
                            else max_interior_j123_span_rad
                        ),
                        portal_entry_dir=p_in_dir,
                        clearance_score_fn=clearance_fns[r_idx],
                        portal_center=p_center,
                    )
                    if ivs:
                        reaching_robots.add(r_idx)
                        for s_i, e_i, q_seg in ivs:
                            all_intervals.append((r_idx, s_i, e_i, q_seg, portal_use.portal_id, is_cb))
                        break  # 该臂已找到最优穿洞分支，不必重复跑次优洞口
            else:
                # 外部深折槽与 ~10% 常规简单路径
                portal_opt = portal_by_id.get(cand.meta.portal_id)
                p_in_dir = (-np.asarray(portal_opt.entry_normal, dtype=np.float64)) if portal_opt is not None else None
                ivs = kin.track_continuous_intervals(
                    cand.positions,
                    cand.quaternions_xyzw,
                    rng=rng,
                    self_collision_fn=invalid_fns[r_idx],
                    max_joint_jump_rad=0.40,
                    min_segment_wps=max(3, min(5, L)),
                    min_j123=False,
                    max_j123_span_rad=None,
                    portal_entry_dir=p_in_dir,
                    clearance_score_fn=clearance_fns[r_idx],
                )
                if ivs:
                    reaching_robots.add(r_idx)
                    for s_i, e_i, q_seg in ivs:
                        all_intervals.append((r_idx, s_i, e_i, q_seg, cand.meta.portal_id, False))

        if not all_intervals:
            return False

        prefer_split = ptype == "interior_surface_handoff_seam"
        chosen = _select_covering_segments(
            L, cand.positions, robot_base_positions, all_intervals, prefer_split, robot_loads, rng
        )

        # 若深腔贴角或腔内长缝仅因首尾 1~2 个路点超出窄窗锥角而差一点全覆盖，则精准裁剪为合法无碰核心子段！
        work_cand = cand
        if chosen is None and is_int:
            if prefer_split:
                # 尝试找到两台不同臂拼接的最大连续重叠子段（长度 >= 0.45m）
                best_pair_trim = None
                best_span = -1
                for r1, s1, e1, q1, p1, cb1 in all_intervals:
                    for r2, s2, e2, q2, p2, cb2 in all_intervals:
                        if r2 == r1:
                            continue
                        if s1 <= s2 <= e1 and e2 >= e1 and (e2 - s1) >= 6:
                            ov_len = float(cand.arc_lengths[e2] - cand.arc_lengths[s1])
                            if ov_len >= 0.40 and (e2 - s1) > best_span:
                                sp = max(s1 + 2, min(e2 - 2, (s2 + e1) // 2))
                                if sp > s1 + 1 and sp < e2 - 1 and s1 <= sp <= e1 and s2 <= sp <= e2:
                                    best_span = e2 - s1
                                    best_pair_trim = (
                                        s1,
                                        e2,
                                        [
                                            (r1, 0, sp - s1, q1[: sp - s1 + 1], p1, cb1),
                                            (r2, sp - s1, e2 - s1, q2[sp - s2 :], p2, cb2),
                                        ],
                                    )
                if best_pair_trim is not None:
                    ts0, ts1, chosen = best_pair_trim
                    new_arc = cand.arc_lengths[ts0 : ts1 + 1] - cand.arc_lengths[ts0]
                    new_meta = TargetPathMeta(**{**cand.meta.__dict__, "num_waypoints": int(ts1 - ts0 + 1), "total_length_m": float(new_arc[-1])})
                    work_cand = TargetPath(
                        meta=new_meta,
                        positions=cand.positions[ts0 : ts1 + 1].copy(),
                        quaternions_xyzw=cand.quaternions_xyzw[ts0 : ts1 + 1].copy(),
                        arc_lengths=new_arc.copy(),
                    )
                else:
                    # 若暂无双臂重叠段，也允许保留单臂长度 >= 0.36m 的连续腔内核心贴面段
                    valid_long = [
                        iv for iv in all_intervals
                        if (iv[2] - iv[1] + 1) >= 8 and float(cand.arc_lengths[iv[2]] - cand.arc_lengths[iv[1]]) >= 0.34
                    ]
                    if valid_long:
                        valid_long.sort(key=lambda iv: -(iv[2] - iv[1]))
                        r_b, ts0, ts1, q_b, p_b, cb_b = valid_long[0]
                        new_arc = cand.arc_lengths[ts0 : ts1 + 1] - cand.arc_lengths[ts0]
                        new_meta = TargetPathMeta(**{**cand.meta.__dict__, "num_waypoints": int(ts1 - ts0 + 1), "total_length_m": float(new_arc[-1])})
                        work_cand = TargetPath(
                            meta=new_meta,
                            positions=cand.positions[ts0 : ts1 + 1].copy(),
                            quaternions_xyzw=cand.quaternions_xyzw[ts0 : ts1 + 1].copy(),
                            arc_lengths=new_arc.copy(),
                        )
                        chosen = [(r_b, 0, ts1 - ts0, q_b, p_b, cb_b)]
            else:
                # 单臂深角路径：挑选覆盖 >= 65% 且弧长 >= 0.16m 的最优连续核心段
                min_wps_trim = max(5, int(np.ceil(L * 0.65)))
                valid_trims = [
                    iv for iv in all_intervals
                    if (iv[2] - iv[1] + 1) >= min_wps_trim
                    and float(cand.arc_lengths[iv[2]] - cand.arc_lengths[iv[1]]) >= 0.16
                ]
                if valid_trims:
                    valid_trims.sort(key=lambda iv: (-(iv[2] - iv[1]), 0 if iv[5] else 1))
                    r_b, ts0, ts1, q_b, p_b, cb_b = valid_trims[0]
                    new_arc = cand.arc_lengths[ts0 : ts1 + 1] - cand.arc_lengths[ts0]
                    new_meta = TargetPathMeta(**{**cand.meta.__dict__, "num_waypoints": int(ts1 - ts0 + 1), "total_length_m": float(new_arc[-1])})
                    work_cand = TargetPath(
                        meta=new_meta,
                        positions=cand.positions[ts0 : ts1 + 1].copy(),
                        quaternions_xyzw=cand.quaternions_xyzw[ts0 : ts1 + 1].copy(),
                        arc_lengths=new_arc.copy(),
                    )
                    chosen = [(r_b, 0, ts1 - ts0, q_b, p_b, cb_b)]

        if chosen is None:
            return False

        # 校验并缓存每段：极窄可行窗口探针 + Home -> 实际入洞口 -> 加工起点 -> 退洞 -> Home 完整无碰！
        verified_segs: List[
            Tuple[int, int, int, int, int, np.ndarray, float, float, int, bool, float, List[np.ndarray], List[np.ndarray]]
        ] = []
        for seg_idx, (r_id, s_i, e_i, q_seg, entry_pid, is_cb) in enumerate(chosen):
            direction = 1 if rng.random() < 0.5 else -1
            q_exec = q_seg.copy() if direction == 1 else q_seg[::-1].copy()

            # 极窄可行窗筛查（仅针对深腔高难路径；simple_accessible_seam 豁免以保留 10% 简单路径）
            surv = evaluate_corridor_narrowness(kins[r_id], q_exec, wp_collider, rng, num_samples=21, delta_rad=0.18)
            if ptype in ("deep_corner_pocket_seam", "cross_body_corner_seam") and surv > 0.78:
                # 过于宽敞容易（±10° 乱晃都几乎不碰壁）的洞内候选直接筛除！
                return False

            entry_portal = portal_by_id.get(entry_pid)
            if entry_portal is not None and portals_list:
                # 按实际前臂中点核验真实穿入孔洞（杜绝因邻洞距离相近导致朝错洞硬抽）
                caps_q0 = kins[r_id].fk_capsules_world(q_exec[0])
                fa_mid = 0.5 * (caps_q0[3][0] + caps_q0[min(4, len(caps_q0) - 1)][1])
                best_p = min(
                    portals_list,
                    key=lambda p: float(np.linalg.norm(fa_mid - np.asarray(p.center, dtype=np.float64))),
                )
                if float(np.linalg.norm(fa_mid - np.asarray(best_p.center, dtype=np.float64))) + 0.15 < float(
                    np.linalg.norm(fa_mid - np.asarray(entry_portal.center, dtype=np.float64))
                ):
                    entry_portal = best_p
                    entry_pid = best_p.portal_id
            p_in = plan_portal_aware_transition(
                kins[r_id], homes[r_id], q_exec[0], invalid_fns[r_id], rng, start_portal=None, goal_portal=entry_portal
            )
            if p_in is None:
                return False
            p_out = plan_portal_aware_transition(
                kins[r_id], q_exec[-1], homes[r_id], invalid_fns[r_id], rng, start_portal=entry_portal, goal_portal=None
            )
            if p_out is None:
                return False

            seg_len = float(work_cand.arc_lengths[e_i] - work_cand.arc_lengths[s_i])
            j123_span = float(np.max(np.ptp(q_exec[:, :3], axis=0)))
            verified_segs.append(
                (seg_idx, r_id, s_i, e_i, direction, q_exec, seg_len, j123_span, entry_pid, is_cb, surv, p_in, p_out)
            )

        new_pid = len(selected_paths)
        any_cb = any(v[9] for v in verified_segs)
        min_surv = float(min(v[10] for v in verified_segs))
        work_cand.meta.path_id = new_pid
        work_cand.meta.entry_portal_id = int(verified_segs[0][8])
        work_cand.meta.is_cross_body = bool(any_cb)
        work_cand.meta.corridor_survival_rate = float(min_surv)
        if any_cb and work_cand.meta.path_type == "deep_corner_pocket_seam":
            # 若深腔折角恰好也实现了对侧跨窗，如实升级标注！
            work_cand.meta.reachability_mode = "cross_body"
        selected_paths.append(work_cand)

        if len(set(v[1] for v in verified_segs)) >= 2:
            num_handoff_paths += 1
        if len(reaching_robots) >= 2:
            num_multi_arm_reachable += 1
        if is_int:
            num_interior_paths += 1
        if any_cb:
            num_cross_body_paths += 1
        if work_cand.meta.is_corner_seam:
            num_corner_paths += 1
        if min_surv <= 0.58:
            num_narrow_corridor_paths += 1
        if ptype == "simple_accessible_seam":
            num_simple_paths += 1

        for seg_idx, r_id, s_i, e_i, direction, q_exec, seg_len, j123_span, entry_pid, is_cb, surv, p_in, p_out in verified_segs:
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
                    max_feed_speed_mps=work_cand.meta.max_feed_speed_mps,
                    entry_portal_id=entry_pid,
                    j123_range_rad=j123_span,
                    is_cross_body=is_cb,
                    corridor_survival_rate=surv,
                    wps_from_home=p_in,
                    wps_to_home=p_out,
                )
            )
        return True

    # 第一轮：按五类配额均衡抽取
    for bucket, quota, strict_cb in buckets:
        acc = 0
        for idx_c, cand in enumerate(bucket):
            if acc >= quota or len(selected_paths) >= target_num_paths:
                leftovers.extend((c, False) for c in bucket[idx_c:])
                break
            if _try_accept_candidate(cand, strict_cross_body=strict_cb):
                acc += 1

    # 第二轮：若有桶未满，从未尝试候选中补足（优先高难内腔路径，控制简单路径不超 18%）
    max_simple_allowed = max(1, int(round(target_num_paths * 0.15)))
    for cand, strict_cb in leftovers:
        if len(selected_paths) >= target_num_paths:
            break
        if cand.meta.path_type == "simple_accessible_seam" and num_simple_paths >= max_simple_allowed:
            continue
        _try_accept_candidate(cand, strict_cross_body=strict_cb)

    if len(selected_paths) < max(7, int(target_num_paths * 0.58)):
        return None

    # 为每台机械臂独立拼接从 t=0 出发的完整连续轨迹（刻意不人为错峰规避臂间动态冲突）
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

        ordered: List[_PlannedSegment] = []
        rem = list(segs)
        cur_q = homes[r]
        cur_pid = -1
        while rem:
            rem.sort(key=lambda s: (0 if s.entry_portal_id == cur_pid else 1, float(np.linalg.norm(s.q_waypoints[0] - cur_q))))
            nxt = rem.pop(0)
            ordered.append(nxt)
            cur_q = nxt.q_waypoints[-1]
            cur_pid = nxt.entry_portal_id

        frames_chunks: List[np.ndarray] = [homes[r][None, :].copy()]
        cur_q = homes[r]
        cur_portal: Optional[PortalSpec] = None
        prev_seg: Optional[_PlannedSegment] = None
        cur_frame_count = 1

        for seg in ordered:
            nxt_portal = portal_by_id.get(seg.entry_portal_id)
            if prev_seg is None:
                wps_trans = seg.wps_from_home
            else:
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
                    entry_portal_id=int(seg.entry_portal_id),
                    is_cross_body=bool(seg.is_cross_body),
                    corridor_survival_rate=float(seg.corridor_survival_rate),
                )
            )
            cur_q = seg.q_waypoints[-1]
            cur_portal = nxt_portal
            prev_seg = seg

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
    surv_vals = [a.corridor_survival_rate for a in assignments]

    return WitnessPlanResult(
        selected_paths=selected_paths,
        timestamps=timestamps,
        joint_trajectories=joint_trajs,
        assignments=assignments,
        witness_makespan_s=float(timestamps[-1]),
        num_handoff_paths=num_handoff_paths,
        num_multi_arm_reachable_paths=num_multi_arm_reachable,
        num_interior_paths=num_interior_paths,
        num_cross_body_paths=num_cross_body_paths,
        num_corner_paths=num_corner_paths,
        num_narrow_corridor_paths=num_narrow_corridor_paths,
        num_simple_paths=num_simple_paths,
        avg_j123_work_range_rad=float(np.mean(j123_vals)) if j123_vals else 0.0,
        avg_corridor_survival_rate=float(np.mean(surv_vals)) if surv_vals else 1.0,
        extra_protected_trajs=[],
    )
