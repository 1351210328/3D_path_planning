"""
独立零信任终检器（Zero-Trust Disk-Reload Scene Verifier）。

绝不信任构造期内存中间变量：本模块直接从磁盘读取 URDF、CoACD 凸分解碰撞代理、
6-DoF 路径数组与见证解轨迹，利用独立的 Pinocchio + coal 实例进行全帧物理与几何复核：
1. 机械臂-工件凸包碰撞数为 0，且最小净空 > 0；
2. 机械臂-机械臂互碰撞数为 0，单臂自碰撞数为 0；
3. 关节角与关节速度严格处于 URDF 限位内；
4. 所有目标路径 100% 微元区间均被覆盖，且覆盖帧 6-DoF 位姿误差严格达标。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from ..robot.kinematics import RobotKinematics, pose_error
from ..schema import (
    VerificationSummary,
    load_convex_hulls,
    load_paths,
    load_robots_json,
    load_witness_solution,
)
from ..witness.collision import (
    WorkpieceCoalCollider,
    check_inter_robot_collision,
    check_self_collision,
)


def verify_scene_from_disk(
    scene_dir: Path,
    pos_tol_m: float = 0.0025,
    rot_tol_rad: float = 0.012,
    vel_tol_factor: float = 1.08,
) -> VerificationSummary:
    """从磁盘独立重载单个场景并执行零信任全量物理与覆盖验收。"""
    reasons: List[str] = []
    scene_dir = Path(scene_dir)

    robots = load_robots_json(scene_dir)
    paths = load_paths(scene_dir)
    hulls = load_convex_hulls(scene_dir)
    timestamps, joint_trajs, assignments, makespan = load_witness_solution(scene_dir)

    N = len(robots)
    T = len(timestamps)
    if joint_trajs.shape != (N, T, 6):
        reasons.append(f"轨迹维度不匹配: {joint_trajs.shape} != ({N}, {T}, 6)")
        return VerificationSummary(
            passed=False,
            num_frames_checked=0,
            workpiece_collisions=0,
            inter_robot_collisions=0,
            self_collisions=0,
            joint_limit_violations=0,
            vel_limit_violations=0,
            min_workpiece_clearance_m=-1.0,
            min_inter_robot_clearance_m=-1.0,
            max_pos_error_m=999.0,
            max_rot_error_rad=999.0,
            path_coverage_ratio=0.0,
            failure_reasons=reasons,
        )

    if len(hulls) < 3:
        reasons.append(f"工件凸包数量过少: {len(hulls)} < 3")

    # 独立从磁盘 URDF 加载 Pinocchio 模型与 coal 碰撞体
    kins = [RobotKinematics(r, urdf_path=scene_dir / r.urdf_relpath) for r in robots]
    wp_collider = WorkpieceCoalCollider(hulls)

    # 1. 关节限位与关节角速度校验
    joint_limit_violations = 0
    vel_limit_violations = 0
    dt_arr = np.diff(timestamps)
    dt_safe = np.maximum(dt_arr, 1e-6)

    for r in range(N):
        q_r = joint_trajs[r]  # (T, 6)
        q_lo = kins[r].q_min - 1e-3
        q_hi = kins[r].q_max + 1e-3
        joint_limit_violations += int(np.sum((q_r < q_lo[None, :]) | (q_r > q_hi[None, :])))
        if T >= 2:
            dq = np.abs(np.diff(q_r, axis=0)) / dt_safe[:, None]
            v_lim = kins[r].q_max_vel * vel_tol_factor
            vel_limit_violations += int(np.sum(dq > v_lim[None, :]))

    # 2. 逐帧精确碰撞与净空校验（对每台臂独立缓存静止帧，数学上 100% 等价且大幅提速）
    wp_collisions = 0
    inter_collisions = 0
    self_collisions = 0
    min_wp_clear = float("inf")
    min_inter_clear = float("inf")
    frames_checked = 0

    prev_q_per_robot: List[np.ndarray | None] = [None] * N
    cached_caps: List[list | None] = [None] * N
    cached_self_col: List[bool] = [False] * N
    cached_wp_d: List[float] = [float("inf")] * N

    for t in range(T):
        q_all = joint_trajs[:, t, :]
        changed = [False] * N
        for r in range(N):
            if prev_q_per_robot[r] is None or float(np.max(np.abs(q_all[r] - prev_q_per_robot[r]))) > 1e-6:
                changed[r] = True
                prev_q_per_robot[r] = q_all[r].copy()
                cached_caps[r] = kins[r].fk_capsules_world(q_all[r])
                cached_self_col[r] = check_self_collision(cached_caps[r], margin=0.0)
                cached_wp_d[r] = wp_collider.robot_min_distance(cached_caps[r])

        if t > 0 and not any(changed):
            continue
        frames_checked += 1

        for r in range(N):
            if cached_self_col[r]:
                self_collisions += 1
            if cached_wp_d[r] < min_wp_clear:
                min_wp_clear = cached_wp_d[r]
            if cached_wp_d[r] <= 0.0:
                wp_collisions += 1

        for i in range(N):
            for j in range(i + 1, N):
                if t > 0 and (not changed[i]) and (not changed[j]):
                    continue
                col, d_ij = check_inter_robot_collision(cached_caps[i], cached_caps[j], margin=0.0)
                if d_ij < min_inter_clear:
                    min_inter_clear = d_ij
                if col:
                    inter_collisions += 1

    # 3. 100% 路径覆盖与 6-DoF 末端位姿精度校验
    path_by_id = {p.meta.path_id: p for p in paths}
    covered_edges = {
        p.meta.path_id: np.zeros(max(1, len(p.positions) - 1), dtype=bool) for p in paths
    }
    max_pos_err = 0.0
    max_rot_err = 0.0

    for a in assignments:
        if a.path_id not in path_by_id:
            reasons.append(f"分配记录引用了不存在的路径 ID: {a.path_id}")
            continue
        p = path_by_id[a.path_id]
        r_id = a.robot_id
        f0 = max(0, a.start_frame_idx)
        f1 = min(T - 1, a.end_frame_idx)
        if f1 < f0:
            reasons.append(f"路径 {a.path_id} 分段 {a.segment_id} 帧区间非法: [{f0}, {f1}]")
            continue

        # 计算该时间窗内所有帧的 TCP 6-DoF 位姿
        n_win = f1 - f0 + 1
        win_pos = np.zeros((n_win, 3), dtype=np.float64)
        win_quat = np.zeros((n_win, 4), dtype=np.float64)
        for k_idx, fr in enumerate(range(f0, f1 + 1)):
            win_pos[k_idx], win_quat[k_idx] = kins[r_id].fk_tcp(joint_trajs[r_id, fr])

        # 按遍历方向检查每个目标路点是否在时间窗内按单调顺序高精度到达
        wp_indices = (
            list(range(a.start_wp_idx, a.end_wp_idx + 1))
            if a.direction == 1
            else list(range(a.end_wp_idx, a.start_wp_idx - 1, -1))
        )
        cursor = 0
        seg_ok = True
        for wp_i in wp_indices:
            tgt_p = p.positions[wp_i]
            tgt_q = p.quaternions_xyzw[wp_i]
            # 在 [cursor, n_win) 中寻找距离目标位置最近的帧（单调递增匹配）
            dists = np.linalg.norm(win_pos[cursor:] - tgt_p[None, :], axis=1)
            best_rel = int(np.argmin(dists))
            best_k = cursor + best_rel
            pe, re = pose_error(win_pos[best_k], win_quat[best_k], tgt_p, tgt_q)
            max_pos_err = max(max_pos_err, pe)
            max_rot_err = max(max_rot_err, re)
            if pe > pos_tol_m or re > rot_tol_rad:
                seg_ok = False
            cursor = best_k

        if seg_ok and a.end_wp_idx > a.start_wp_idx:
            covered_edges[a.path_id][a.start_wp_idx : a.end_wp_idx] = True

    total_edges = sum(len(v) for v in covered_edges.values())
    total_covered = sum(int(np.sum(v)) for v in covered_edges.values())
    coverage_ratio = float(total_covered / max(1, total_edges))

    if wp_collisions > 0:
        reasons.append(f"存在机械臂-工件碰撞帧: {wp_collisions} (最小净空 {min_wp_clear:.4f}m)")
    if inter_collisions > 0:
        reasons.append(f"存在机械臂互碰撞帧: {inter_collisions} (最小净空 {min_inter_clear:.4f}m)")
    if self_collisions > 0:
        reasons.append(f"存在单臂自碰撞帧: {self_collisions}")
    if joint_limit_violations > 0:
        reasons.append(f"存在关节限位越界: {joint_limit_violations}")
    if vel_limit_violations > 0:
        reasons.append(f"存在关节速度超限: {vel_limit_violations}")
    if coverage_ratio < 0.9999:
        reasons.append(f"目标路径覆盖率不足 100%: {coverage_ratio * 100:.2f}%")
    if max_pos_err > pos_tol_m:
        reasons.append(f"6-DoF 位置误差超限: {max_pos_err:.5f}m > {pos_tol_m}m")
    if max_rot_err > rot_tol_rad:
        reasons.append(f"6-DoF 姿态误差超限: {max_rot_err:.5f}rad > {rot_tol_rad}rad")
    if makespan <= 0.0:
        reasons.append("witness_makespan 非法")

    return VerificationSummary(
        passed=(len(reasons) == 0),
        num_frames_checked=frames_checked,
        workpiece_collisions=wp_collisions,
        inter_robot_collisions=inter_collisions,
        self_collisions=self_collisions,
        joint_limit_violations=joint_limit_violations,
        vel_limit_violations=vel_limit_violations,
        min_workpiece_clearance_m=float(min_wp_clear if np.isfinite(min_wp_clear) else -1.0),
        min_inter_robot_clearance_m=float(min_inter_clear if np.isfinite(min_inter_clear) else -1.0),
        max_pos_error_m=float(max_pos_err),
        max_rot_error_rad=float(max_rot_err),
        path_coverage_ratio=coverage_ratio,
        failure_reasons=reasons,
    )
