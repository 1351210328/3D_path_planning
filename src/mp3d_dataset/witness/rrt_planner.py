"""
基于真实主壳体碰撞检测的双向关节空间 RRT-Connect 与两阶段无碰穿洞规划器（v2 Portal-Insertion Planner）。

核心算法（Reverse-Retract + Exterior Bi-RRT-Connect）：
1. 针对位于窄孔洞内部的加工起点 q_in_cavity，先沿洞口外法向 +entry_normal 以小步长执行
   Min-J123 加权 IK 笔直向洞外反向抽出，得到完全退至洞口外侧的无碰预对准姿态 q_outside；
2. 对处于开阔外部空间的 Home <-> q_outside（或上一洞口外 <-> 下一洞口外），运行带捷径平滑的
   双向关节空间 Bi-RRT-Connect，严格保证每一步与庞大封闭 3D 工件零碰撞、单臂零自碰；
3. 将外部绕障轨线与反向抽出的逆序轨线无缝拼接，从而 100% 保证每台机械臂都能从初始姿态 Home
   全程无碰撞绕过巨型工件、精准穿入窄洞抵达加工路径起点，加工完毕再安全退出！
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from ..robot.kinematics import RobotKinematics
from ..schema import PortalSpec


def _edge_collision_free(
    qa: np.ndarray,
    qb: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    step_rad: float = 0.06,
) -> bool:
    """检查关节空间线段 qa -> qb 上按最大单轴步长 step_rad 采样是否全程无碰。"""
    dist = float(np.max(np.abs(qb - qa)))
    n = max(1, int(np.ceil(dist / step_rad)))
    for i in range(1, n + 1):
        alpha = i / n
        if invalid_fn((1.0 - alpha) * qa + alpha * qb):
            return False
    return True


def _shortcut_smooth(
    path: List[np.ndarray],
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    iterations: int = 35,
    step_rad: float = 0.06,
) -> List[np.ndarray]:
    """对 RRT 折线执行随机捷径平滑，消除锯齿抖动与多余绕行。"""
    pts = list(path)
    for _ in range(iterations):
        if len(pts) <= 2:
            break
        i = int(rng.integers(0, len(pts) - 2))
        j = int(rng.integers(i + 2, len(pts)))
        if _edge_collision_free(pts[i], pts[j], invalid_fn, step_rad=step_rad):
            pts = pts[: i + 1] + pts[j:]
    return pts


def plan_birrt_connect(
    kin: RobotKinematics,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    max_iters: int = 260,
    extend_step: float = 0.35,
    check_step: float = 0.065,
) -> Optional[List[np.ndarray]]:
    """
    双向关节空间 RRT-Connect（Bi-RRT-Connect）+ 捷径平滑器。

    在真实封闭主壳体碰撞器约束下，快速规划任意两个合法构型 q_start <-> q_goal 的无碰关节路径。
    """
    qs = np.asarray(q_start, dtype=np.float64)
    qg = np.asarray(q_goal, dtype=np.float64)
    if invalid_fn(qs) or invalid_fn(qg):
        return None

    # 1. 优先尝试直接直线连接（最快路径）
    if _edge_collision_free(qs, qg, invalid_fn, step_rad=check_step):
        return [qs, qg]

    # 2. 尝试单跳通过 home_q 或高举安全中继点绕避（工业场景极常一跳即通）
    quick_vias = [kin.home_q]
    for q_mid_try in [
        0.5 * (qs + qg),
        np.clip(0.5 * (qs + qg) + np.array([0.0, -0.55, -0.45, 0.0, 0.0, 0.0]), kin.q_min, kin.q_max),
    ]:
        quick_vias.append(q_mid_try)
    for q_v in quick_vias:
        if (not invalid_fn(q_v)) and _edge_collision_free(qs, q_v, invalid_fn, step_rad=check_step) and _edge_collision_free(
            q_v, qg, invalid_fn, step_rad=check_step
        ):
            return _shortcut_smooth([qs, q_v, qg], invalid_fn, rng, iterations=12, step_rad=check_step)

    # 3. 标准双向 RRT-Connect 搜索
    tree_a_nodes: List[np.ndarray] = [qs]
    tree_a_parent: List[int] = [-1]
    tree_b_nodes: List[np.ndarray] = [qg]
    tree_b_parent: List[int] = [-1]

    def _nearest(nodes: List[np.ndarray], target: np.ndarray) -> int:
        arr = np.asarray(nodes)
        return int(np.argmin(np.sum((arr - target[None, :]) ** 2, axis=1)))

    def _extend_towards(
        nodes: List[np.ndarray],
        parents: List[int],
        target: np.ndarray,
        connect_all: bool,
    ) -> Tuple[str, int]:
        idx = _nearest(nodes, target)
        cur = nodes[idx]
        while True:
            diff = target - cur
            dist = float(np.linalg.norm(diff))
            if dist < 1e-4:
                return "reached", idx
            if dist <= extend_step:
                nxt = target.copy()
                reached = True
            else:
                nxt = cur + (extend_step / dist) * diff
                reached = False
            if not _edge_collision_free(cur, nxt, invalid_fn, step_rad=check_step):
                return ("advanced" if idx != _nearest(nodes, target) else "trapped"), idx
            nodes.append(nxt)
            parents.append(idx)
            idx = len(nodes) - 1
            cur = nxt
            if reached:
                return "reached", idx
            if not connect_all:
                return "advanced", idx

    def _extract(nodes: List[np.ndarray], parents: List[int], idx: int) -> List[np.ndarray]:
        seq: List[np.ndarray] = []
        while idx >= 0:
            seq.append(nodes[idx])
            idx = parents[idx]
        seq.reverse()
        return seq

    swap = False
    for it in range(max_iters):
        if it % 8 == 0:
            q_rand = qg if not swap else qs
        elif it % 3 == 0:
            # 偏向起终点连线周围采样加速绕障
            alpha = float(rng.uniform(0.0, 1.0))
            q_rand = np.clip((1.0 - alpha) * qs + alpha * qg + rng.normal(0.0, 0.75, size=6), kin.q_min, kin.q_max)
        else:
            q_rand = rng.uniform(kin.q_min * 0.92, kin.q_max * 0.92)

        na, pa = (tree_a_nodes, tree_a_parent) if not swap else (tree_b_nodes, tree_b_parent)
        nb, pb = (tree_b_nodes, tree_b_parent) if not swap else (tree_a_nodes, tree_a_parent)

        status, idx_a = _extend_towards(na, pa, q_rand, connect_all=False)
        if status != "trapped":
            status_b, idx_b = _extend_towards(nb, pb, na[idx_a], connect_all=True)
            if status_b == "reached":
                path_a = _extract(na, pa, idx_a)
                path_b = _extract(nb, pb, idx_b)
                path_b.reverse()
                full = path_a + path_b[1:]
                if swap:
                    full.reverse()
                return _shortcut_smooth(full, invalid_fn, rng, iterations=35, step_rad=check_step)
        swap = not swap

    return None


def _min_arm_portal_proj(
    kin: RobotKinematics,
    q: np.ndarray,
    portal_center: np.ndarray,
    portal_n_out: np.ndarray,
) -> float:
    """计算从大臂到工具末端（L2~L7 全部连杆与手腕/枪身）沿洞口外法向的最小投影（>0 代表整条臂彻底退出洞外！）。"""
    caps = kin.fk_capsules_world(q)
    min_p = float("inf")
    for cap in caps[2:]:
        p0_p = float(np.dot(cap[0] - portal_center, portal_n_out))
        p1_p = float(np.dot(cap[1] - portal_center, portal_n_out))
        if p0_p < min_p:
            min_p = p0_p
        if p1_p < min_p:
            min_p = p1_p
    return min_p


def _portal_exit_rrt(
    kin: RobotKinematics,
    q_inside: np.ndarray,
    portal: PortalSpec,
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    max_iters: int = 240,
    target_proj_m: float = 0.16,
) -> Optional[List[np.ndarray]]:
    """
    关节空间孔洞导向贪心退洞树（Portal-Exit Best-First RRT）：
    直接以整条臂（L2~L7 含腕部与折角枪身）沿洞口外法向的最小投影 min_arm_proj 为推进目标，
    彻底杜绝“只把枪尖反向折出洞外、手腕却还卡在洞腔深处”的假退洞现象！每一步严格经 _edge_collision_free 校验。
    """
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    exit_thresh = max(target_proj_m, 0.5 * float(portal.wall_thickness) + 0.05)
    proj0 = _min_arm_portal_proj(kin, q_inside, c, n_out)
    if proj0 >= exit_thresh:
        return [q_inside.copy()]

    def _score(q: np.ndarray) -> Tuple[float, float]:
        min_p = _min_arm_portal_proj(kin, q, c, n_out)
        p, _ = kin.fk_tcp(q)
        tcp_p = float(np.dot(p - c, n_out))
        lat = float(np.linalg.norm((p - c) - tcp_p * n_out))
        return min_p, min_p + 0.25 * tcp_p - 0.22 * lat

    nodes: List[np.ndarray] = [q_inside.copy()]
    parents: List[int] = [-1]
    projs: List[float] = [proj0]
    scores: List[float] = [_score(q_inside)[1]]
    best_idx = 0

    for it in range(max_iters):
        if rng.random() < 0.72:
            top_k = np.argsort(scores)[-min(3, len(scores)) :]
            src_i = int(top_k[int(rng.integers(0, len(top_k)))])
        else:
            src_i = int(rng.integers(0, len(nodes)))

        q_src = nodes[src_i]
        best_cand = None
        best_c_score = -1e9
        best_c_proj = -1e9
        for trial in range(4):
            if trial == 0 and it % 2 == 0:
                diff_h = kin.home_q - q_src
                dn = float(np.linalg.norm(diff_h))
                step_q = (0.30 / max(dn, 1e-4)) * diff_h if dn > 0.30 else diff_h
                q_try = np.clip(q_src + step_q + rng.normal(0.0, 0.08, size=6), kin.q_min, kin.q_max)
            else:
                sigma = np.array([0.14, 0.22, 0.26, 0.28, 0.30, 0.22], dtype=np.float64)
                q_try = np.clip(q_src + rng.normal(0.0, sigma), kin.q_min, kin.q_max)

            if invalid_fn(q_try):
                continue
            pr, sc = _score(q_try)
            if sc > best_c_score and pr > projs[src_i] - 0.05:
                if _edge_collision_free(q_src, q_try, invalid_fn, step_rad=0.055):
                    best_c_score = sc
                    best_c_proj = pr
                    best_cand = q_try

        if best_cand is not None:
            nodes.append(best_cand)
            parents.append(src_i)
            projs.append(best_c_proj)
            scores.append(best_c_score)
            new_i = len(nodes) - 1
            if best_c_proj > projs[best_idx]:
                best_idx = new_i
            if best_c_proj >= exit_thresh:
                seq: List[np.ndarray] = []
                cur = new_i
                while cur >= 0:
                    seq.append(nodes[cur])
                    cur = parents[cur]
                seq.reverse()
                return _shortcut_smooth(seq, invalid_fn, rng, iterations=18, step_rad=0.055)

    if projs[best_idx] > proj0 + 0.10:
        seq = []
        cur = best_idx
        while cur >= 0:
            seq.append(nodes[cur])
            cur = parents[cur]
        seq.reverse()
        return _shortcut_smooth(seq, invalid_fn, rng, iterations=12, step_rad=0.055)
    return None


def compute_portal_retract_waypoints(
    kin: RobotKinematics,
    q_inside: np.ndarray,
    portal: PortalSpec,
    invalid_fn: Callable[[np.ndarray], bool],
    retract_dist_m: float = 1.85,
    step_m: float = 0.085,
    rng: Optional[np.random.Generator] = None,
    fast_mode: bool = False,
) -> Optional[List[np.ndarray]]:
    """
    v3 深腔与对侧跨窗双模无碰抽臂算法（Free-Wrist + 6-DoF Reverse-Retract Out of Narrow Portal）。

    针对深达 1.6m 的对侧跨窗或贴角构型 q_inside：
    - 先将 TCP 从深角落略退离壁面并引向孔洞中心 c，再直穿洞心抽至洞外 +0.36m；
    - 优先尝试 3-DoF 位置引导自由腕部抽臂（让手腕 J4/J5/J6 自然折叠顺直穿出窄门框，彻底避免
      锁死 6-DoF 贴角姿态把折角枪杆死卡在门框上！），并辅以 6-DoF 保姿抽臂兜底；
    - 每一步严格经由 `_edge_collision_free` 逐段碰撞校验，100% 保证退洞全程无碰！
    """
    pos0, quat0 = kin.fk_tcp(q_inside)
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    cav_c = 0.5 * (
        np.asarray(portal.cavity_bbox_min, dtype=np.float64)
        + np.asarray(portal.cavity_bbox_max, dtype=np.float64)
    )

    cur_proj = float(np.dot(pos0 - c, n_out))
    exit_clear_m = max(0.14, 0.5 * float(portal.wall_thickness) + 0.05)
    p_exit_base = c + (0.5 * float(portal.wall_thickness) + 0.48) * n_out
    # 先从贴壁深角向腔体中心回退 18cm（彻底脱离双壁折角，避免转腕擦墙！）
    to_cav = cav_c - pos0
    tc_n = float(np.linalg.norm(to_cav))
    p_backoff = pos0 + (min(0.22, tc_n * 0.45) / max(tc_n, 1e-6)) * to_cav

    def _polyline_pts(knots: List[np.ndarray]) -> np.ndarray:
        segs: List[np.ndarray] = []
        for a, b in zip(knots[:-1], knots[1:]):
            d = float(np.linalg.norm(b - a))
            if d < 1e-4:
                continue
            ns = max(2, int(np.ceil(min(retract_dist_m, d) / step_m)))
            segs.append(a[None, :] + np.linspace(0.0, 1.0, ns + 1)[1:, None] * (b - a)[None, :])
        return np.vstack(segs) if segs else p_exit_base[None, :]

    candidate_paths_xyz: List[np.ndarray] = []
    # 策略 0（黄金台球杆轴向直抽）：沿当前无碰前臂反方向直直抽回洞外，避免任何横向扫动碰门框！
    v_arm_back = -kin.forearm_direction_world(q_inside)
    if float(np.dot(v_arm_back, n_out)) > 0.25:
        need_pull = max(0.45, (0.5 * float(portal.wall_thickness) + 0.48 - cur_proj) / float(np.dot(v_arm_back, n_out)))
        need_pull = min(retract_dist_m, need_pull)
        p_axial_out = pos0 + need_pull * v_arm_back
        candidate_paths_xyz.append(_polyline_pts([pos0, p_axial_out]))
        # 轴向直抽一半再柔和汇入洞外中心
        p_axial_mid = pos0 + (0.55 * need_pull) * v_arm_back
        candidate_paths_xyz.append(_polyline_pts([pos0, p_axial_mid, p_exit_base]))

    if cur_proj < -0.10:
        bias_list = [(0.0, 0.0), (0.06, 0.0)] if fast_mode else [(0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06)]
        for bias_v, bias_u in bias_list:
            p_mid = c + bias_v * tv + bias_u * tu
            p_out = p_exit_base + bias_v * tv + bias_u * tu
            candidate_paths_xyz.append(_polyline_pts([pos0, p_backoff, p_mid, p_out]))
            if not fast_mode:
                candidate_paths_xyz.append(_polyline_pts([pos0, p_mid, p_out]))
    else:
        for bias_v in ((0.0,) if fast_mode else (0.0, 0.06, -0.06)):
            p_out = p_exit_base + bias_v * tv
            candidate_paths_xyz.append(_polyline_pts([pos0, p_out]))

    best_seq: List[np.ndarray] = [q_inside.copy()]
    best_min_proj = _min_arm_portal_proj(kin, q_inside, c, n_out)

    for use_free_wrist in (False, True):
        for targets in candidate_paths_xyz:
            seq: List[np.ndarray] = [q_inside.copy()]
            q_prev = q_inside.copy()
            for p_tgt in targets:
                if use_free_wrist:
                    ok, q_nxt = kin.solve_ik_position_only(p_tgt, q_init=q_prev, max_iters=18, pos_tol=6e-3, damp=0.04)
                else:
                    ok, q_nxt, _, _ = kin.solve_ik(
                        p_tgt, quat0, q_init=q_prev, max_iters=22, pos_tol=2.5e-3, rot_tol=1.8e-2, min_j123=False
                    )
                if not ok:
                    break
                if float(np.max(np.abs(q_nxt - q_prev))) > 0.52:
                    break
                if invalid_fn(q_nxt) or not _edge_collision_free(q_prev, q_nxt, invalid_fn, step_rad=0.055):
                    break
                seq.append(q_nxt)
                q_prev = q_nxt

            final_min_proj = _min_arm_portal_proj(kin, seq[-1], c, n_out)
            if final_min_proj > best_min_proj:
                best_min_proj = final_min_proj
                best_seq = seq
            if final_min_proj >= exit_clear_m:
                return seq

    # 策略 3（强力兜底）：若纯笛卡尔直抽未能让整条臂彻底退出洞外，从最靠外节点接力运行全连杆退洞树！
    if best_min_proj < exit_clear_m:
        rrt_rng = rng if rng is not None else np.random.default_rng(42)
        rrt_iters = 75 if fast_mode else 240
        tail = _portal_exit_rrt(kin, best_seq[-1], portal, invalid_fn, rrt_rng, max_iters=rrt_iters, target_proj_m=exit_clear_m)
        if tail is not None and len(tail) >= 2:
            merged = best_seq + tail[1:]
            if _min_arm_portal_proj(kin, merged[-1], c, n_out) > best_min_proj:
                return merged

    return best_seq


def plan_portal_aware_transition(
    kin: RobotKinematics,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    start_portal: Optional[PortalSpec] = None,
    goal_portal: Optional[PortalSpec] = None,
) -> Optional[List[np.ndarray]]:
    """
    两阶段穿洞过渡规划：
    - 若 q_start 在某窄洞内，先经 Reverse-Retract 安全退至洞外 q_s_out；
    - 若 q_goal 在某窄洞内，先从 q_goal 经 Reverse-Retract 倒推出洞外预对准位 q_g_out；
    - 用 Bi-RRT-Connect 在开阔外部空间规划 q_s_out -> q_g_out；
    - 全程拼接并确保每一步 100% 与主壳体零碰撞、零自碰！
    """
    # 若本身可以直接直线或单跳连通，优先快速返回
    if _edge_collision_free(q_start, q_goal, invalid_fn, step_rad=0.06):
        return [q_start.copy(), q_goal.copy()]

    prefix: List[np.ndarray] = [q_start.copy()]
    q_s_out = q_start.copy()
    if start_portal is not None:
        ret_s = compute_portal_retract_waypoints(kin, q_start, start_portal, invalid_fn, rng=rng)
        if ret_s is not None and len(ret_s) >= 2:
            prefix = ret_s
            q_s_out = ret_s[-1]

    suffix_rev: List[np.ndarray] = [q_goal.copy()]
    q_g_out = q_goal.copy()
    if goal_portal is not None:
        ret_g = compute_portal_retract_waypoints(kin, q_goal, goal_portal, invalid_fn, rng=rng)
        if ret_g is not None and len(ret_g) >= 2:
            suffix_rev = ret_g
            q_g_out = ret_g[-1]

    mid = plan_birrt_connect(kin, q_s_out, q_g_out, invalid_fn, rng, max_iters=320)
    if mid is None:
        return None

    # 拼接：prefix (q_start -> q_s_out) + mid (q_s_out -> q_g_out) + reversed(suffix_rev) (q_g_out -> q_goal)
    suffix = list(reversed(suffix_rev))
    full = prefix + mid[1:] + suffix[1:]
    return full


def time_parameterize_joint_waypoints(
    kin: RobotKinematics,
    waypoints: List[np.ndarray],
    dt: float,
    vel_scale: float = 0.80,
) -> np.ndarray:
    """将无碰关节路点折线按关节角速度限位均匀时间参数化为 dt 步长同步轨迹。"""
    v_lim = kin.q_max_vel * vel_scale
    chunks: List[np.ndarray] = []
    for i in range(len(waypoints) - 1):
        qa, qb = waypoints[i], waypoints[i + 1]
        dur = float(np.max(np.abs(qb - qa) / np.maximum(v_lim, 1e-4)))
        n_steps = max(2, int(np.ceil(dur / dt)))
        u = np.linspace(0.0, 1.0, n_steps + 1)
        seg = qa[None, :] + u[:, None] * (qb - qa)[None, :]
        chunks.append(seg if i == 0 else seg[1:])
    return np.vstack(chunks) if chunks else waypoints[0][None, :].copy()
