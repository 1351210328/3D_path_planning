"""
MP3D-Synth v6.0 关节空间 Bi-RRT-Connect、穿洞退臂与 GPU 批量边碰撞校验器（Zero-Legacy）。

提供：
1. `edge_collision_free` / `shortcut_smooth` / `plan_birrt_connect`：精确 CPU `coal` 兜底规划；
2. `batch_edges_collision_free_gpu`：将多条待测关节空间边的全部插值点打包为 **1 次**
   `backend.batch_fk_collide` 大 Batch CUDA Kernel，加速骨架树扩展与捷径平滑！
3. `compute_portal_retract_waypoints` / `plan_portal_aware_transition` / `time_parameterize_joint_waypoints`。
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from ..backends.base import ComputeBackend, RobotGpuData
from ..core.schema import PortalSpec
from ..robot.kinematics import RobotKinematics


def edge_collision_free(
    qa: np.ndarray,
    qb: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    step_rad: float = 0.055,
) -> bool:
    """检查关节空间线段 `qa -> qb` 上按最大单轴步长 `step_rad` 采样是否全程无碰。"""
    dist = float(np.max(np.abs(qb - qa)))
    n = max(1, int(np.ceil(dist / step_rad)))
    for i in range(1, n + 1):
        alpha = i / n
        if invalid_fn((1.0 - alpha) * qa + alpha * qb):
            return False
    return True


def batch_edges_collision_free_gpu(
    q_starts: np.ndarray,
    q_ends: np.ndarray,
    robot_gpu: RobotGpuData,
    backend: ComputeBackend,
    step_rad: float = 0.055,
    clearance: float = 0.0035,
    max_samples_per_edge: int = 16,
) -> np.ndarray:
    """
    GPU 大 Batch 并发校验 `E` 条关节空间边的工件净空（单次 CUDA Kernel 校验全部边插值点！）。
    返回布尔数组 `free_mask (E,)`。
    """
    qs = np.asarray(q_starts, dtype=np.float64).reshape(-1, 6)
    qe = np.asarray(q_ends, dtype=np.float64).reshape(-1, 6)
    E = len(qs)
    if E == 0:
        return np.zeros(0, dtype=bool)
    max_d = np.max(np.abs(qe - qs), axis=1)
    n_steps = np.clip(np.ceil(max_d / step_rad).astype(np.int32), 1, max_samples_per_edge)
    total_pts = int(np.sum(n_steps))
    q_all = np.empty((total_pts, 6), dtype=np.float64)
    edge_ids = np.empty(total_pts, dtype=np.int32)
    cur = 0
    for i in range(E):
        ni = int(n_steps[i])
        u = np.linspace(0.0, 1.0, ni + 1)[1:, None]
        q_all[cur : cur + ni] = (1.0 - u) * qs[i][None, :] + u * qe[i][None, :]
        edge_ids[cur : cur + ni] = i
        cur += ni
    hits, _ = backend.batch_fk_collide(robot_gpu, q_all, clearance=clearance)
    free = np.ones(E, dtype=bool)
    if np.any(hits):
        free[np.unique(edge_ids[hits])] = False
    return free


def shortcut_smooth(
    path: List[np.ndarray],
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    iterations: int = 30,
    step_rad: float = 0.055,
) -> List[np.ndarray]:
    """对 RRT 关节折线执行随机捷径平滑，消除锯齿抖动与多余绕行。"""
    pts = list(path)
    for _ in range(iterations):
        if len(pts) <= 2:
            break
        i = int(rng.integers(0, len(pts) - 2))
        j = int(rng.integers(i + 2, len(pts)))
        if edge_collision_free(pts[i], pts[j], invalid_fn, step_rad=step_rad):
            pts = pts[: i + 1] + pts[j:]
    return pts


def plan_birrt_connect(
    kin: RobotKinematics,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    max_iters: int = 240,
    extend_step: float = 0.35,
    check_step: float = 0.06,
) -> Optional[List[np.ndarray]]:
    """双向关节空间 RRT-Connect + 捷径平滑器。"""
    qs = np.asarray(q_start, dtype=np.float64)
    qg = np.asarray(q_goal, dtype=np.float64)
    if invalid_fn(qs) or invalid_fn(qg):
        return None
    if edge_collision_free(qs, qg, invalid_fn, step_rad=check_step):
        return [qs.copy(), qg.copy()]

    for q_v in (
        kin.home_q,
        0.5 * (qs + qg),
        np.clip(0.5 * (qs + qg) + np.array([0.0, -0.55, -0.45, 0.0, 0.0, 0.0]), kin.q_min, kin.q_max),
    ):
        if (not invalid_fn(q_v)) and edge_collision_free(qs, q_v, invalid_fn, check_step) and edge_collision_free(q_v, qg, invalid_fn, check_step):
            return shortcut_smooth([qs.copy(), q_v.copy(), qg.copy()], invalid_fn, rng, iterations=10, step_rad=check_step)

    ta_n, ta_p = [qs.copy()], [-1]
    tb_n, tb_p = [qg.copy()], [-1]

    def _nearest(nodes: List[np.ndarray], tgt: np.ndarray) -> int:
        return int(np.argmin(np.sum((np.asarray(nodes) - tgt[None, :]) ** 2, axis=1)))

    def _extend(nodes: List[np.ndarray], parents: List[int], tgt: np.ndarray, connect_all: bool) -> Tuple[str, int]:
        idx = _nearest(nodes, tgt)
        idx0 = idx
        cur = nodes[idx]
        while True:
            diff = tgt - cur
            dist = float(np.linalg.norm(diff))
            if dist < 1e-4:
                return "reached", idx
            nxt, reached = (tgt.copy(), True) if dist <= extend_step else (cur + (extend_step / dist) * diff, False)
            if not edge_collision_free(cur, nxt, invalid_fn, check_step):
                return ("advanced" if idx != idx0 else "trapped"), idx
            nodes.append(nxt); parents.append(idx); idx = len(nodes) - 1; cur = nxt
            if reached:
                return "reached", idx
            if not connect_all:
                return "advanced", idx

    def _extract(nodes: List[np.ndarray], parents: List[int], idx: int) -> List[np.ndarray]:
        seq = []
        while idx >= 0:
            seq.append(nodes[idx]); idx = parents[idx]
        seq.reverse()
        return seq

    swap = False
    for it in range(max_iters):
        if it % 8 == 0:
            q_rand = qg if not swap else qs
        elif it % 3 == 0:
            a = float(rng.uniform(0.0, 1.0))
            q_rand = np.clip((1.0 - a) * qs + a * qg + rng.normal(0.0, 0.75, size=6), kin.q_min, kin.q_max)
        else:
            q_rand = rng.uniform(kin.q_min * 0.92, kin.q_max * 0.92)
        na, pa = (ta_n, ta_p) if not swap else (tb_n, tb_p)
        nb, pb = (tb_n, tb_p) if not swap else (ta_n, ta_p)
        st, ia = _extend(na, pa, q_rand, connect_all=False)
        if st != "trapped":
            stb, ib = _extend(nb, pb, na[ia], connect_all=True)
            if stb == "reached":
                p_a = _extract(na, pa, ia)
                p_b = _extract(nb, pb, ib)
                p_b.reverse()
                full = p_a + p_b[1:]
                if swap:
                    full.reverse()
                return shortcut_smooth(full, invalid_fn, rng, iterations=28, step_rad=check_step)
        swap = not swap
    return None


def _min_arm_portal_proj(kin: RobotKinematics, q: np.ndarray, portal_c: np.ndarray, portal_n: np.ndarray) -> float:
    caps = kin.fk_capsules_world(q)
    min_p = float("inf")
    for cap in caps[2:]:
        for pt in (cap[0], cap[1]):
            pr = float(np.dot(pt - portal_c, portal_n))
            if pr < min_p:
                min_p = pr
    return min_p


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
    """双模无碰抽臂算法（轴向直抽 + 自由腕部/6-DoF 反向退出 + 贪心退洞树兜底）。"""
    pos0, quat0 = kin.fk_tcp(q_inside)
    c = np.asarray(portal.center, dtype=np.float64)
    n_out = np.asarray(portal.entry_normal, dtype=np.float64)
    tv = np.asarray(portal.tangent_v, dtype=np.float64)
    tu = np.asarray(portal.tangent_u, dtype=np.float64)
    cav_c = 0.5 * (np.asarray(portal.cavity_bbox_min, dtype=np.float64) + np.asarray(portal.cavity_bbox_max, dtype=np.float64))

    cur_proj = float(np.dot(pos0 - c, n_out))
    exit_clear_m = max(0.14, 0.5 * float(portal.wall_thickness) + 0.05)
    p_exit = c + (0.5 * float(portal.wall_thickness) + 0.48) * n_out
    to_cav = cav_c - pos0
    tcn = float(np.linalg.norm(to_cav))
    p_back = pos0 + (min(0.22, tcn * 0.45) / max(tcn, 1e-6)) * to_cav

    def _poly(knots: List[np.ndarray]) -> np.ndarray:
        segs = []
        for a, b in zip(knots[:-1], knots[1:]):
            d = float(np.linalg.norm(b - a))
            if d < 1e-4:
                continue
            ns = max(2, int(np.ceil(min(retract_dist_m, d) / step_m)))
            segs.append(a[None, :] + np.linspace(0.0, 1.0, ns + 1)[1:, None] * (b - a)[None, :])
        return np.vstack(segs) if segs else p_exit[None, :]

    cands: List[np.ndarray] = []
    v_back = -kin.forearm_direction_world(q_inside)
    if float(np.dot(v_back, n_out)) > 0.25:
        need = min(retract_dist_m, max(0.45, (0.5 * float(portal.wall_thickness) + 0.48 - cur_proj) / float(np.dot(v_back, n_out))))
        cands.append(_poly([pos0, pos0 + need * v_back]))
        cands.append(_poly([pos0, pos0 + 0.55 * need * v_back, p_exit]))

    biases = ((0.0, 0.0), (0.06, 0.0)) if fast_mode else ((0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06))
    for bv, bu in biases:
        if cur_proj < -0.10:
            cands.append(_poly([pos0, p_back, c + bv * tv + bu * tu, p_exit + bv * tv + bu * tu]))
        else:
            cands.append(_poly([pos0, p_exit + bv * tv]))

    best_seq = [q_inside.copy()]
    best_proj = _min_arm_portal_proj(kin, q_inside, c, n_out)
    for free_w in (False, True):
        for tgts in cands:
            seq = [q_inside.copy()]
            qp = q_inside.copy()
            for pt in tgts:
                if free_w:
                    ok, qn = kin.solve_ik_position_only(pt, qp, max_iters=18, pos_tol=6e-3, damp=0.04)
                else:
                    ok, qn, _, _ = kin.solve_ik(pt, quat0, qp, max_iters=22, pos_tol=2.5e-3, rot_tol=1.8e-2, min_j123=False)
                if not ok or float(np.max(np.abs(qn - qp))) > 0.52:
                    break
                if invalid_fn(qn) or not edge_collision_free(qp, qn, invalid_fn, step_rad=0.055):
                    break
                seq.append(qn); qp = qn
            fp = _min_arm_portal_proj(kin, seq[-1], c, n_out)
            if fp > best_proj:
                best_proj, best_seq = fp, seq
            if fp >= exit_clear_m:
                return seq

    # 简单贪心退洞树兜底
    if best_proj < exit_clear_m and rng is not None:
        nodes, parents, projs = [best_seq[-1].copy()], [-1], [best_proj]
        bi = 0
        for _ in range(70 if fast_mode else 180):
            si = int(np.argsort(projs)[-min(3, len(projs)):][int(rng.integers(0, min(3, len(projs))))])
            qs = nodes[si]
            sigma = np.array([0.14, 0.22, 0.26, 0.28, 0.30, 0.22])
            qt = np.clip(qs + rng.normal(0.0, sigma), kin.q_min, kin.q_max)
            if invalid_fn(qt):
                continue
            pr = _min_arm_portal_proj(kin, qt, c, n_out)
            if pr > projs[si] - 0.04 and edge_collision_free(qs, qt, invalid_fn, 0.055):
                nodes.append(qt); parents.append(si); projs.append(pr)
                ni = len(nodes) - 1
                if pr > projs[bi]:
                    bi = ni
                if pr >= exit_clear_m:
                    bi = ni
                    break
        if projs[bi] > best_proj + 0.08:
            tail, cur = [], bi
            while cur >= 0:
                tail.append(nodes[cur]); cur = parents[cur]
            tail.reverse()
            return best_seq + tail[1:]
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
    if edge_collision_free(q_start, q_goal, invalid_fn, step_rad=0.055):
        return [q_start.copy(), q_goal.copy()]
    prefix, qs_out = [q_start.copy()], q_start.copy()
    if start_portal is not None:
        rs = compute_portal_retract_waypoints(kin, q_start, start_portal, invalid_fn, rng=rng)
        if rs and len(rs) >= 2:
            prefix, qs_out = rs, rs[-1]
    suffix_rev, qg_out = [q_goal.copy()], q_goal.copy()
    if goal_portal is not None:
        rg = compute_portal_retract_waypoints(kin, q_goal, goal_portal, invalid_fn, rng=rng)
        if rg and len(rg) >= 2:
            suffix_rev, qg_out = rg, rg[-1]
    mid = plan_birrt_connect(kin, qs_out, qg_out, invalid_fn, rng, max_iters=280)
    if mid is None:
        return None
    return prefix + mid[1:] + list(reversed(suffix_rev))[1:]


def time_parameterize_joint_waypoints(
    kin: RobotKinematics,
    waypoints: List[np.ndarray],
    dt: float,
    vel_scale: float = 0.80,
) -> np.ndarray:
    """将无碰关节折线按各轴角速度限位均匀时间参数化为 `dt` 同步采样轨迹。"""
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
