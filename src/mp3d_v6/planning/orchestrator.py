"""
MP3D-Synth v6.0 五阶段 GPU 加速保底见证解编排器（Phase-A GPU + Phase-B 平行传输 + Phase-C 零空间 RCM）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..backends.base import ComputeBackend
from ..backends.cpu_coal import WorkpieceCoalCollider, check_self_collision
from ..config.constraints import ConstraintConfig
from ..core.schema import PortalSpec, TargetPath, TargetPathMeta
from ..paths.crease_graph import classify_length_tier, classify_path_morphology
from ..paths.surface_snapper import (
    INTERIOR_ZONES,
    SURFACE_ZONES,
    batch_snap_and_verify_seams,
    measure_exact_surface_distances,
    resample_and_orient_seam,
    sample_zone_surface_walk,
    sample_zone_surface_walk_at_seed,
)
from ..robot.kinematics import RobotKinematics
from .assembler import AcceptedWorkTask, WitnessPlanResult, assemble_portal_clustered_trajectories
from .roadmap import PortalRoadmapTree, build_forward_cavity_trees
from .rrt import edge_collision_free
from .stitcher import RobotIntervalCandidate, stitch_best_interval_cover
from .tracker import (
    batch_precheck_candidates_gpu,
    build_parallel_transport_quats_from_anchor,
    evaluate_corridor_narrowness_batch,
    rotate_quats_about_local_z,
    solve_pos_soft_aim,
    track_adaptive_corner,
    track_seam_from_anchor,
)


def _find_tree_attach(
    tr: PortalRoadmapTree,
    q_seg: np.ndarray,
    s_i: int,
    e_i: int,
    ai: int,
    tp_pos: np.ndarray,
    inv_fn,
    step_rad: float,
) -> Optional[Tuple[int, int]]:
    """在 `[ai, s_i, e_i]` × 各路点最近 3 个树节点上寻找经过严格 `edge_collision_free` 的真附着点。"""
    safe_step = min(float(step_rad), 0.030)
    for wp_att in dict.fromkeys([ai, s_i, e_i]):
        if s_i <= wp_att <= e_i:
            q_att = q_seg[wp_att - s_i]
            for nid_att in tr.nearest_nodes(tp_pos[wp_att], k=3):
                if edge_collision_free(tr.nodes[nid_att], q_att, inv_fn, step_rad=safe_step):
                    return int(nid_att), int(wp_att)
    return None


def _min_keep_len_for_path(tp: TargetPath) -> float:
    if tp.meta.is_mandatory_concave_seam:
        return 0.20
    tier = tp.meta.length_tier
    if tier == "L4_backbone":
        return 0.60
    if tier == "L3_long":
        return 0.28
    if tier == "L2_medium":
        return 0.11
    return 0.055


def _solve_single_candidate_exact(
    tp: TargetPath,
    gpu_seeds: List[Tuple[int, PortalRoadmapTree, int, int, float, np.ndarray]],
    kins: List[RobotKinematics],
    trees: List[PortalRoadmapTree],
    ext_trees: Dict[int, PortalRoadmapTree],
    wp_collider: WorkpieceCoalCollider,
    shell_clearance: float,
    max_j123_span_rad: float,
    robot_load_counts: List[int],
    step_rad: float,
    rng: np.random.Generator,
    allow_phase_bc: bool = True,
    allowed_robots: Optional[List[int]] = None,
) -> Optional[Tuple[int, int, List[Tuple[RobotIntervalCandidate, int, int]], np.ndarray]]:
    """
    三阶段高精度 6-DoF 求解器（返回 `(ts0, ts1, stitched_list, full_used_quats)`）：
    - Phase-A: GPU `batch_dls_ik_and_collide` 预筛种子按滚转角分组 + 1–3 臂子区间裁剪拼接；
    - Phase-B: 自然姿态平行传输救援；
    - Phase-C: 零空间 RCM 自适应微倾拐角跟踪（重记录精确连续 6-DoF 四元数）。
    """
    L = len(tp.positions)
    if L < 3:
        return None
    is_int = bool(tp.meta.is_interior)
    is_long = tp.meta.length_tier in ("L4_backbone", "L3_long")
    min_keep = _min_keep_len_for_path(tp)
    if is_int:
        j_mult = 1.95 if tp.meta.length_tier == "L4_backbone" else (1.70 if tp.meta.length_tier == "L3_long" else 1.15)
        j123_lim = max_j123_span_rad * j_mult
    else:
        j123_lim = None
    allow_set = set(allowed_robots) if allowed_robots is not None else set(range(len(kins)))

    inv_cache: Dict[int, object] = {}

    def _get_inv(r_i: int):
        fn = inv_cache.get(r_i)
        if fn is None:
            kin_l = kins[r_i]
            def _inv(q: np.ndarray, k_loc=kin_l) -> bool:
                caps = k_loc.fk_capsules_world(q)
                return wp_collider.robot_collides(caps, shell_clearance) or check_self_collision(caps, 0.001)
            inv_cache[r_i] = _inv
            fn = _inv
        return fn

    # ---- Phase A: GPU 命中种子精确追踪与子区间拼接 ----
    if gpu_seeds:
        by_roll: Dict[float, List[Tuple[int, PortalRoadmapTree, int, int, np.ndarray]]] = {}
        for r_id, tr, nid, ai, roll, q_sol in gpu_seeds:
            by_roll.setdefault(round(float(roll), 3), []).append((r_id, tr, nid, ai, q_sol))
        roll_order = sorted(by_roll.items(), key=lambda kv: (-len({x[0] for x in kv[1]}), -len(kv[1])))

        for rk, group in roll_order:
            quats_r = rotate_quats_about_local_z(tp.quaternions_xyzw, float(rk))
            group_sorted = sorted(group, key=lambda x: (robot_load_counts[x[0]], 1 if x[1].is_exterior else 0))
            intervals: List[RobotIntervalCandidate] = []
            tries_by_r: Dict[int, int] = {}
            full_rs: set = set()
            for r_id, tr, _, ai, q_sol in group_sorted:
                if r_id in full_rs or tries_by_r.get(r_id, 0) >= (3 if is_long else 2):
                    continue
                tries_by_r[r_id] = tries_by_r.get(r_id, 0) + 1
                inv_r = _get_inv(r_id)
                res = track_seam_from_anchor(
                    kins[r_id], tp.positions, quats_r, ai, q_sol, inv_r,
                    max_joint_jump_rad=0.40, max_j123_span_rad=j123_lim,
                    min_j123=is_int, step_rad=step_rad, min_seg_wps=min(3, L),
                )
                if res is None:
                    continue
                s_i, e_i, q_seg = res
                if float(tp.arc_lengths[e_i] - tp.arc_lengths[s_i]) < min(0.06, min_keep):
                    continue
                att = _find_tree_attach(tr, q_seg, s_i, e_i, ai, tp.positions, inv_r, step_rad)
                if att is None:
                    continue
                intervals.append(RobotIntervalCandidate(r_id, tr, att[0], att[1], s_i, e_i, q_seg, quats_r))
                if s_i == 0 and e_i == L - 1:
                    full_rs.add(r_id)
                    if (not is_long) or len(full_rs) >= 2:
                        break
            st = stitch_best_interval_cover(tp.arc_lengths, intervals, robot_load_counts, min_keep, prefer_multi_arm=is_long)
            if st is not None:
                return st[0], st[1], st[2], quats_r

    if not allow_phase_bc:
        return None

    # 筛选离本路径最近的 3 棵可用骨架树用于 Phase-B / Phase-C
    cand_trees: List[PortalRoadmapTree] = [
        tr for tr in trees if tr.robot_id in allow_set
    ] + [ext_trees[r] for r in allow_set if r in ext_trees]
    if not cand_trees:
        return None
    s_idx = np.unique(np.linspace(0, L - 1, min(5, L), dtype=int))
    s_pts = tp.positions[s_idx]
    scored_t = []
    for tr in cand_trees:
        kin = kins[tr.robot_id]
        if float(np.min(np.linalg.norm(s_pts - kin.shoulder_pos_world[None, :], axis=1))) > kin.shoulder_reach + 0.12:
            continue
        d_min, wi_best, nid_best = 99.0, L // 2, 0
        for wi in s_idx:
            ni = tr.nearest_nodes(tp.positions[wi], k=1)[0]
            dd = float(np.linalg.norm(tr.tcp_pos[ni] - tp.positions[wi]))
            if dd < d_min:
                d_min, wi_best, nid_best = dd, int(wi), int(ni)
        bias = 0.30 if (is_int and tr.is_exterior) else 0.0
        scored_t.append((d_min + bias + 0.02 * robot_load_counts[tr.robot_id], tr, wi_best, nid_best, d_min))
    if not scored_t:
        return None
    scored_t.sort(key=lambda t: t[0])

    # ---- Phase B: 自然姿态平行传输救援（仅尝试距离 <= 0.95m 的最近 2 棵树！）----
    R_raw = Rotation.from_quat(tp.quaternions_xyzw).as_matrix()
    for _, tr0, anc0, nid0, d0 in scored_t[:2]:
        if d0 > (0.95 if is_int else 1.55):
            continue
        kin0, inv0 = kins[tr0.robot_id], _get_inv(tr0.robot_id)
        q_sd0 = tr0.nodes[nid0]
        ok_p, qp0 = kin0.solve_ik_position_only(tp.positions[anc0], q_init=q_sd0, max_iters=20, pos_tol=5e-4, damp=0.04)
        if (not ok_p) or inv0(qp0) or float(np.max(np.abs(qp0 - q_sd0))) > 1.45:
            continue
        if not edge_collision_free(q_sd0, qp0, inv0, step_rad=step_rad):
            continue
        _, q_nat = kin0.fk_tcp(qp0)
        R_nat = Rotation.from_quat(q_nat).as_matrix()
        if float(np.dot(R_nat[:, 2], R_raw[anc0, :, 2])) < 0.25:
            continue
        q_seq_nat = build_parallel_transport_quats_from_anchor(tp.quaternions_xyzw, anc0, R_nat, max_bend_rad=1.28)
        nat_ints: List[RobotIntervalCandidate] = []
        for _, tr, ai, ni, dm in scored_t[:3]:
            if dm > 1.15:
                continue
            inv_r = _get_inv(tr.robot_id)
            res = track_seam_from_anchor(
                kins[tr.robot_id], tp.positions, q_seq_nat, ai, tr.nodes[ni], inv_r,
                max_joint_jump_rad=0.40, max_j123_span_rad=j123_lim, min_j123=is_int,
                step_rad=step_rad, min_seg_wps=min(3, L),
            )
            if res is None:
                continue
            att = _find_tree_attach(tr, res[2], res[0], res[1], ai, tp.positions, inv_r, step_rad)
            if att is not None:
                nat_ints.append(RobotIntervalCandidate(tr.robot_id, tr, att[0], att[1], res[0], res[1], res[2], q_seq_nat))
        st_b = stitch_best_interval_cover(tp.arc_lengths, nat_ints, robot_load_counts, min_keep, prefer_multi_arm=is_long)
        if st_b is not None:
            return st_b[0], st_b[1], st_b[2], q_seq_nat

    # ---- Phase C: 零空间 RCM 自适应微倾拐角跟踪（仅针对 <= 0.95m 可达内腔）----
    if is_int:
        z_des_all = R_raw[:, :, 2]
        j_rcm = max_j123_span_rad * (2.05 if tp.meta.is_mandatory_concave_seam else 1.75)
        for _, tr, ai, ni, dm in scored_t[:2]:
            if dm > 0.95:
                continue
            kin_c, inv_c = kins[tr.robot_id], _get_inv(tr.robot_id)
            q_sd = tr.nodes[ni]
            ok_h, q_h = solve_pos_soft_aim(kin_c, tp.positions[ai], z_des_all[ai], q_sd, q_sd, max_iters=20, pos_tol=4e-4)
            if (not ok_h) or inv_c(q_h):
                continue
            rcm = track_adaptive_corner(kin_c, tp.positions, z_des_all, ai, q_h, inv_c, rng, max_j123_span_rad=j_rcm, step_rad=step_rad)
            if rcm is None:
                continue
            s_i, e_i, q_seg, q_ach = rcm
            if float(tp.arc_lengths[e_i] - tp.arc_lengths[s_i]) < min_keep:
                continue
            att = _find_tree_attach(tr, q_seg, s_i, e_i, ai, tp.positions, inv_c, step_rad)
            if att is None:
                continue
            full_q = tp.quaternions_xyzw.copy()
            full_q[s_i : e_i + 1] = q_ach
            cand = RobotIntervalCandidate(tr.robot_id, tr, att[0], att[1], s_i, e_i, q_seg, full_q)
            return s_i, e_i, [(cand, 0, e_i - s_i)], full_q

    return None


def solve_witness_plan(
    kins: List[RobotKinematics],
    candidates: List[TargetPath],
    pool_info: Dict,
    portals: List[PortalSpec],
    wp_collider: WorkpieceCoalCollider,
    backend: ComputeBackend,
    cfg: ConstraintConfig,
    rng: np.random.Generator,
    body_min: np.ndarray,
    body_max: np.ndarray,
    is_real_biw: bool = False,
) -> Optional[WitnessPlanResult]:
    """MP3D-Synth v6.0 五阶段 GPU 加速保底见证解主求解器。"""
    N = len(kins)
    if N == 0 or not candidates:
        return None

    budget = pool_info["budget"]
    target_n, min_n = int(budget["target_num_paths"]), int(budget["min_num_paths"])
    target_len, min_len = float(budget["target_total_length_m"]), float(budget["min_total_length_m"])
    zone_bank, crease_graph, surf_helper = pool_info["zone_bank"], pool_info["crease_graph"], pool_info["surf_helper"]
    scfg, bcfg = cfg.standoff, cfg.path_budget
    shell_clr = scfg.shell_clearance_real_biw_m if is_real_biw else scfg.shell_clearance_procedural_m
    step_rad = 0.030 if is_real_biw else 0.036
    body_cen = 0.5 * (np.asarray(body_min, dtype=np.float64) + np.asarray(body_max, dtype=np.float64))

    min_acc_sep = float(np.clip(0.105 - 0.00028 * target_n, 0.028, 0.068))
    cg_harv_sep = max(0.022, min_acc_sep * 0.56)

    robots_gpu = [k.export_gpu_data() for k in kins]
    trees, ext_trees = build_forward_cavity_trees(
        kins=kins, robots_gpu=robots_gpu, portals=portals,
        wp_collider=wp_collider, backend=backend, rng=rng,
        shell_clearance=shell_clr, step_rad=step_rad,
    )

    # 预构建纯腔内深处（tcp_depth >= 0.04m）可达骨架 KDTree（大幅提升 Pass 2/3/4 靶向补采命中率！）
    all_int_pts = [tr.tcp_pos[tr.tcp_depth >= 0.04] for tr in trees if np.any(tr.tcp_depth >= 0.04)]
    if not all_int_pts:
        all_int_pts = [tr.tcp_pos for tr in trees if len(tr.tcp_pos) > 0]
    interior_tcp_kd = cKDTree(np.vstack(all_int_pts)) if all_int_pts else None
    per_r_tcp_kd: Dict[int, Optional[cKDTree]] = {}
    for r_id in range(N):
        r_pts = [tr.tcp_pos[tr.tcp_depth >= 0.04] for tr in trees if tr.robot_id == r_id and np.any(tr.tcp_depth >= 0.04)]
        if not r_pts:
            r_pts = [tr.tcp_pos for tr in trees if tr.robot_id == r_id and len(tr.tcp_pos) > 0]
        if not r_pts and r_id in ext_trees:
            r_pts = [ext_trees[r_id].tcp_pos]
        per_r_tcp_kd[r_id] = cKDTree(np.vstack(r_pts)) if r_pts else None

    accepted_paths: List[TargetPath] = []
    accepted_mids: List[np.ndarray] = []
    accepted_samples: List[np.ndarray] = []
    tasks_by_robot: Dict[int, List[AcceptedWorkTask]] = {r: [] for r in range(N)}
    robot_segs = [0] * N
    robot_lens = [0.0] * N
    x_neg_cnt = x_pos_cnt = y_neg_cnt = y_pos_cnt = simple_cnt = ext_ceil_cnt = 0
    total_acc_len = 0.0
    max_simple_allowed = max(4, int(np.floor(target_n * min(0.12, bcfg.max_simple_ratio))))
    max_ext_ceil_allowed = max(4, int(np.floor(target_n * 0.10)))
    mand_cap = max(14, int(round(target_n * bcfg.mandatory_panel_seam_cap_ratio)))

    def _is_ext_blocked(tp: TargetPath, check_caps: bool) -> bool:
        if not check_caps or tp.meta.is_interior:
            return False
        if tp.meta.surface_zone == "simple_accessible_seam":
            return (simple_cnt >= max_simple_allowed) or (tp.meta.length_tier == "L4_backbone")
        if tp.meta.surface_zone == "exterior_ceiling_crease":
            return ext_ceil_cnt >= max_ext_ceil_allowed
        return False

    def _is_dup(pts: np.ndarray, sep_m: float, is_long: bool = False) -> bool:
        if not accepted_mids:
            return False
        if is_long and accepted_samples:
            ex = np.vstack(accepted_samples)
            q = pts[:: max(1, len(pts) // 10)]
            return float(np.mean(np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1) < 0.060)) > 0.48
        mid = pts[len(pts) // 2]
        return float(np.min(np.linalg.norm(np.asarray(accepted_mids) - mid[None, :], axis=1))) < sep_m

    def _accept_path(
        tp: TargetPath,
        ts0: int,
        ts1: int,
        stitched_list: List[Tuple[RobotIntervalCandidate, int, int]],
        used_quats: np.ndarray,
    ) -> None:
        nonlocal x_neg_cnt, x_pos_cnt, y_neg_cnt, y_pos_cnt, simple_cnt, ext_ceil_cnt, total_acc_len
        p_idx = len(accepted_paths)
        new_pid = p_idx
        trim_pos = tp.positions[ts0 : ts1 + 1].copy()
        trim_quats = used_quats[ts0 : ts1 + 1].copy()
        trim_arc = (tp.arc_lengths[ts0 : ts1 + 1] - tp.arc_lengths[ts0]).copy()
        trim_len = float(trim_arc[-1])

        tp.positions = trim_pos
        tp.quaternions_xyzw = trim_quats
        tp.arc_lengths = trim_arc
        tp.meta.path_id = new_pid
        tp.meta.num_waypoints = len(trim_pos)
        tp.meta.total_length_m = trim_len
        tp.meta.length_tier = classify_length_tier(trim_len)
        tp.meta.shape_class = classify_path_morphology(trim_pos)[0]
        tp.meta.entry_portal_id = int(stitched_list[0][0].tree.portal_id)
        tp.meta.corridor_survival_rate = evaluate_corridor_narrowness_batch(
            robots_gpu[stitched_list[0][0].robot_id], stitched_list[0][0].q_seg, backend, shell_clr
        )
        accepted_paths.append(tp)

        mid = trim_pos[len(trim_pos) // 2]
        accepted_mids.append(mid)
        accepted_samples.append(trim_pos[:: max(1, len(trim_pos) // 6)].copy())
        total_acc_len += trim_len
        if not tp.meta.is_interior:
            if tp.meta.surface_zone == "simple_accessible_seam":
                simple_cnt += 1
            elif tp.meta.surface_zone == "exterior_ceiling_crease":
                ext_ceil_cnt += 1
        if mid[0] < body_cen[0]:
            x_neg_cnt += 1
        else:
            x_pos_cnt += 1
        if mid[1] < body_cen[1]:
            y_neg_cnt += 1
        else:
            y_pos_cnt += 1

        for seg_id, (cand, local_s, local_e) in enumerate(stitched_list):
            # 将索引精确平移至裁剪后路径坐标系，确保 att_loc / s_loc / e_loc 100% 合法！
            full_s_shifted = int(cand.start_wp - ts0)
            att_wp_shifted = int(cand.attach_wp_idx - ts0)
            s_loc = int(local_s - full_s_shifted)
            e_loc = int(local_e - full_s_shifted)
            q_sub = cand.q_seg[s_loc : e_loc + 1]
            sub_len = float(trim_arc[local_e] - trim_arc[local_s])
            tasks_by_robot[cand.robot_id].append(
                AcceptedWorkTask(
                    path_idx=p_idx, path_id=new_pid, segment_id=seg_id,
                    robot_id=cand.robot_id, tree=cand.tree, attach_node_idx=cand.attach_node_idx,
                    attach_wp_idx=att_wp_shifted, full_start_wp=full_s_shifted, full_q_seg=cand.q_seg,
                    start_wp=int(local_s), end_wp=int(local_e), q_seg=q_sub,
                    arc_len_m=sub_len, feed_speed_mps=float(tp.meta.max_feed_speed_mps),
                )
            )
            # 动态生长腔内骨架树（绝不跳步抽稀！确保每条树边均严格继承已校验无碰的连续折线，零切角穿模！）
            att_i_seg = int(cand.attach_wp_idx - cand.start_wp)
            if len(cand.tree.nodes) < 520:
                if att_i_seg + 1 < len(cand.q_seg):
                    fwd_add = [cand.q_seg[k] for k in range(att_i_seg, len(cand.q_seg))]
                    cand.tree.add_chain(cand.attach_node_idx, fwd_add, kins[cand.robot_id])
                if att_i_seg > 0 and len(cand.tree.nodes) < 520:
                    bwd_add = [cand.q_seg[k] for k in range(att_i_seg, -1, -1)]
                    cand.tree.add_chain(cand.attach_node_idx, bwd_add, kins[cand.robot_id])
            robot_segs[cand.robot_id] += 1
            robot_lens[cand.robot_id] += sub_len

    max_p_hard = int(budget["max_num_paths"])

    def _run_gpu_batch_pass(
        c_list: List[TargetPath], sep_m: float, cap_n: int, cap_len: float,
        allow_phase_bc: bool = True, allowed_robots: Optional[List[int]] = None, check_simple_cap: bool = True,
    ) -> int:
        added = 0
        bsz = 64
        n_limit = min(int(cap_n), max_p_hard + (12 if allowed_robots is not None else 0))
        for b0 in range(0, len(c_list), bsz):
            if len(accepted_paths) >= n_limit or (len(accepted_paths) >= cap_n and total_acc_len >= cap_len):
                break
            chunk = c_list[b0 : b0 + bsz]
            alive = [
                tp for tp in chunk
                if (not _is_ext_blocked(tp, check_simple_cap))
                and (not _is_dup(tp.positions, sep_m, is_long=(tp.meta.length_tier in ("L4_backbone", "L3_long"))))
            ]
            if not alive:
                continue
            gpu_map = batch_precheck_candidates_gpu(
                alive, kins, robots_gpu, trees, ext_trees, backend,
                shell_clearance=shell_clr, max_ik_batch=cfg.backend.max_ik_batch,
                allowed_robot_ids=allowed_robots,
            )
            for ci, tp in enumerate(alive):
                if len(accepted_paths) >= n_limit or (len(accepted_paths) >= cap_n and total_acc_len >= cap_len):
                    break
                if _is_ext_blocked(tp, check_simple_cap) or _is_dup(tp.positions, sep_m, is_long=(tp.meta.length_tier in ("L4_backbone", "L3_long"))):
                    continue
                solved = _solve_single_candidate_exact(
                    tp, gpu_map.get(ci, []), kins, trees, ext_trees, wp_collider, shell_clr,
                    cfg.max_interior_j123_span_rad, robot_segs, step_rad=step_rad, rng=rng,
                    allow_phase_bc=allow_phase_bc, allowed_robots=allowed_robots,
                )
                if solved is not None:
                    _accept_path(tp, solved[0], solved[1], solved[2], solved[3])
                    added += 1
        return added

    # Pass 0: 强制高难内凹板件接缝
    mand_cands = [c for c in candidates if c.meta.is_mandatory_concave_seam]
    _run_gpu_batch_pass(mand_cands, min_acc_sep * 0.72, mand_cap, target_len * 0.50, allow_phase_bc=True, check_simple_cap=False)

    # Pass 1A: 优先吃干抹净全部 L4 / L3 骨干长缝（严防被 L1 碎段抢占 max_num_paths 配额！）
    reg_cands = [c for c in candidates if not c.meta.is_mandatory_concave_seam]
    reg_long = [c for c in reg_cands if c.meta.length_tier in ("L4_backbone", "L3_long")]
    reg_long.sort(key=lambda c: (0 if c.meta.length_tier == "L4_backbone" else 1, 0 if c.meta.is_interior else 1))
    reg_med = [c for c in reg_cands if c.meta.length_tier == "L2_medium"]
    reg_med.sort(key=lambda c: 0 if c.meta.is_interior else 1)
    reg_short = [c for c in reg_cands if c.meta.length_tier == "L1_short"]
    reg_short.sort(key=lambda c: 0 if c.meta.is_interior else 1)
    _run_gpu_batch_pass(reg_long, min_acc_sep, max_p_hard, target_len, allow_phase_bc=True, check_simple_cap=True)

    def _harvest_targeted(
        n_raw: int, zone_pool: Tuple[str, ...], tier_choices: Tuple[str, ...],
        allowed_robots: Optional[List[int]] = None, bias_axis: Optional[int] = None, bias_sign: float = 0.0,
        sep_m: float = cg_harv_sep, cap_n: int = target_n + 24, cap_len: float = target_len + 12.0,
        allow_short_fallback: bool = True,
    ) -> int:
        hint_kd = per_r_tcp_kd[allowed_robots[0]] if (allowed_robots and len(allowed_robots) == 1) else interior_tcp_kd
        # 预构建本轮可达折痕直采队列（从 hint_kd <= 0.90m 精准发芽，大幅提高内腔命中率！）
        cg_queue: List[Tuple[int, str]] = []
        if hint_kd is not None:
            for zn in zone_pool:
                eids_z = crease_graph.entries_by_zone.get(zn, [])
                if not eids_z:
                    continue
                e_pts = np.array([crease_graph.entries[e].pos for e in eids_z], dtype=np.float64)
                dh, _ = hint_kd.query(e_pts)
                ok_i = np.nonzero(dh <= 0.90)[0]
                if bias_axis is not None and abs(bias_sign) > 0.5 and len(ok_i) > 0:
                    cv = float(body_cen[bias_axis])
                    ok_b = ok_i[(e_pts[ok_i, bias_axis] - cv) * bias_sign >= 0.0]
                    if len(ok_b) >= 4:
                        ok_i = ok_b
                if len(ok_i) > 0:
                    ord_i = ok_i[np.argsort(dh[ok_i] + rng.uniform(0.0, 0.30, size=len(ok_i)))]
                    cg_queue.extend((eids_z[int(ii)], zn) for ii in ord_i[: max(8, n_raw // max(1, len(zone_pool)))])
            rng.shuffle(cg_queue)

        raw_p, raw_d, raw_tz, raw_st, raw_info = [], [], [], [], []
        cg_prob = 0.48 if (is_real_biw or len(cg_queue) < (n_raw // 2)) else 0.78
        for idx_r in range(n_raw):
            wk = None; is_cr = False; zn = str(rng.choice(zone_pool))
            tr_n = str(rng.choice(tier_choices))
            if cg_queue and idx_r < len(cg_queue) and rng.random() < cg_prob:
                eid_q, zn = cg_queue[idx_r]
                cg_tr = crease_graph.trace_from_entry(eid_q, tr_n, rng, reachable_hint_tree=hint_kd, max_hint_dist_m=0.80)
                if cg_tr is None and tr_n == "L4_backbone":
                    cg_tr = crease_graph.trace_from_entry(eid_q, "L3_long", rng, reachable_hint_tree=hint_kd, max_hint_dist_m=0.80)
                if cg_tr is None and tr_n in ("L4_backbone", "L3_long"):
                    cg_tr = crease_graph.trace_from_entry(eid_q, "L2_medium", rng, reachable_hint_tree=hint_kd, max_hint_dist_m=0.80)
                if cg_tr is None and allow_short_fallback and tr_n in ("L4_backbone", "L3_long", "L2_medium"):
                    cg_tr = crease_graph.trace_from_entry(eid_q, "L1_short", rng)
                if cg_tr is not None:
                    wk = cg_tr[:3]; is_cr = True
            if wk is None:
                tgt_l = float(rng.uniform(0.65, 1.35)) if tr_n in ("L4_backbone", "L3_long") else float(rng.uniform(0.22, 0.44))
                zp = zone_bank.zones_pts.get(zn); zn_v = zone_bank.zones_nrm.get(zn)
                if zp is not None and len(zp) >= 4:
                    cand_ids = np.arange(len(zp))
                    if bias_axis is not None and abs(bias_sign) > 0.5:
                        bm = (zp[:, bias_axis] - float(body_cen[bias_axis])) * bias_sign >= 0.0
                        if np.any(bm):
                            cand_ids = np.nonzero(bm)[0]
                    if hint_kd is not None and zn in INTERIOR_ZONES and len(cand_ids) > 10:
                        dh, _ = hint_kd.query(zp[cand_ids])
                        near = cand_ids[dh <= 0.85]
                        if len(near) >= 4:
                            cand_ids = near
                    si = int(cand_ids[int(rng.integers(0, len(cand_ids)))])
                    wk = sample_zone_surface_walk_at_seed(zp[si], zn_v[si], surf_helper, backend, rng, tgt_l)
            if wk is None or len(wk[0]) < 3:
                continue
            raw_p.append(wk[0]); raw_d.append(wk[1]); raw_tz.append(wk[2])
            raw_st.append(float(rng.uniform(scfg.target_min_m, scfg.target_max_m)))
            raw_info.append((zn, is_cr))

        if not raw_p:
            return 0
        sn = batch_snap_and_verify_seams(raw_p, raw_d, raw_st, surf_helper, backend, scfg)
        pre_t, pre_pts = [], []
        for tz, st, (zn, is_cr), res in zip(raw_tz, raw_st, raw_info, sn):
            if res is None:
                continue
            sp, _ = res
            try:
                pts, qts, arc = resample_and_orient_seam(sp, tz, step_m=scfg.path_step_m, roll_offset_rad=0.0, approach_hint_dir=(body_cen - sp[len(sp) // 2]))
            except Exception:
                continue
            if len(pts) < 4 or float(arc[-1]) < 0.075:
                continue
            pre_pts.append(pts)
            is_int = zn in INTERIOR_ZONES
            meta = TargetPathMeta(
                path_id=-1, path_type=("deep_corner_pocket_seam" if is_int else "simple_accessible_seam"),
                reachability_mode=("narrow_corridor" if is_int else "simple"),
                num_waypoints=len(pts), total_length_m=float(arc[-1]), standoff_m=float(st),
                max_feed_speed_mps=float(rng.uniform(0.18, 0.35)), is_interior=is_int,
                is_corner_seam=is_cr, surface_zone=zn, length_tier=classify_length_tier(float(arc[-1])),
                shape_class=classify_path_morphology(pts)[0], is_crease_seam=is_cr,
            )
            pre_t.append(TargetPath(meta=meta, positions=pts, quaternions_xyzw=qts, arc_lengths=arc))
        if not pre_t:
            return 0
        d_all = measure_exact_surface_distances(np.vstack(pre_pts), surf_helper, backend)
        cur = 0; clean_t = []
        for tp in pre_t:
            de = d_all[cur : cur + len(tp.positions)]; cur += len(tp.positions)
            asd = float(np.mean(de))
            if scfg.mean_min_m <= asd <= scfg.mean_max_m and float(np.min(de)) >= scfg.point_min_m and float(np.max(de)) <= scfg.point_max_m + 0.001:
                tp.meta.surface_standoff_actual_m = asd
                clean_t.append(tp)
        return _run_gpu_batch_pass(clean_t, sep_m, cap_n, cap_len, allow_phase_bc=True, allowed_robots=allowed_robots, check_simple_cap=(allowed_robots is None))

    # Pass 1B: 趁名额充裕，先靶向补采内腔 L4/L3 长骨干缝，确保总长轻松跨过 2× 门禁！
    for _ in range(6):
        if len(accepted_paths) >= int(max_p_hard * 0.68) or total_acc_len >= target_len * 0.68:
            break
        _harvest_targeted(
            120, INTERIOR_ZONES, ("L4_backbone", "L3_long"),
            sep_m=cg_harv_sep, cap_n=int(max_p_hard * 0.72), cap_len=target_len * 0.72,
            allow_short_fallback=False,
        )

    # Pass 1C: 再接收 L2_medium，最后留给 L1_short 的名额严格控制避免挤爆总长预算！
    med_cap = max_p_hard if total_acc_len >= min_len * 0.85 else int(max_p_hard * 0.86)
    _run_gpu_batch_pass(reg_med, min_acc_sep, med_cap, target_len, allow_phase_bc=True, check_simple_cap=True)
    short_cap = max_p_hard if total_acc_len >= min_len else int(max_p_hard * 0.92)
    _run_gpu_batch_pass(reg_short, min_acc_sep, short_cap, target_len, allow_phase_bc=True, check_simple_cap=True)

    # Pass 2: 2× 条数与长度缺口靶向补采（总长未达标前优先长缝且禁止自动降级为 L1_short！）
    for _ in range(8):
        if len(accepted_paths) >= max_p_hard or (len(accepted_paths) >= target_n and total_acc_len >= target_len):
            break
        if total_acc_len < min_len:
            t_ch = ("L4_backbone", "L3_long")
            allow_sf = False
        elif total_acc_len < target_len:
            t_ch = ("L4_backbone", "L3_long", "L2_medium")
            allow_sf = False
        else:
            t_ch = ("L2_medium", "L1_short", "L3_long")
            allow_sf = True
        _harvest_targeted(
            112, INTERIOR_ZONES, t_ch, sep_m=cg_harv_sep,
            cap_n=max_p_hard, cap_len=target_len, allow_short_fallback=allow_sf,
        )

    # Pass 3: 零摆设机械臂硬保活
    for r_id in range(N):
        for _ in range(4):
            if robot_segs[r_id] >= bcfg.min_segs_per_robot and robot_lens[r_id] >= bcfg.min_len_per_robot_m:
                break
            z_try = INTERIOR_ZONES if robot_segs[r_id] == 0 else SURFACE_ZONES
            added_r = _harvest_targeted(
                54, z_try, ("L2_medium", "L3_long"), allowed_robots=[r_id],
                sep_m=max(0.020, cg_harv_sep * 0.70), cap_n=len(accepted_paths) + 4, cap_len=total_acc_len + 3.0,
            )
            if added_r == 0 and z_try == INTERIOR_ZONES:
                _harvest_targeted(
                    42, ("exterior_ceiling_crease", "simple_accessible_seam"), ("L2_medium", "L1_short"),
                    allowed_robots=[r_id], sep_m=0.020, cap_n=len(accepted_paths) + 4, cap_len=total_acc_len + 3.0,
                )

    # Pass 4: X/Y 均匀度与最低条数/总长下限兜底
    for _ in range(4):
        n_tot = max(1, len(accepted_paths))
        xn, yn = x_neg_cnt / n_tot, y_neg_cnt / n_tot
        ok_x = bcfg.min_half_balance_ratio <= xn <= (1.0 - bcfg.min_half_balance_ratio)
        ok_y = bcfg.min_half_balance_ratio <= yn <= (1.0 - bcfg.min_half_balance_ratio)
        ok_tot = (len(accepted_paths) >= min_n) and (total_acc_len >= min_len)
        if ok_x and ok_y and ok_tot:
            break
        if not ok_x:
            _harvest_targeted(80, INTERIOR_ZONES, ("L2_medium", "L3_long", "L1_short"), bias_axis=0, bias_sign=(-1.0 if xn < bcfg.min_half_balance_ratio else 1.0), sep_m=max(0.022, cg_harv_sep * 0.8), cap_n=max(target_n, len(accepted_paths) + 18), cap_len=max(target_len, total_acc_len + 6.0))
        if not ok_y:
            _harvest_targeted(80, INTERIOR_ZONES, ("L2_medium", "L3_long", "L1_short"), bias_axis=1, bias_sign=(-1.0 if yn < bcfg.min_half_balance_ratio else 1.0), sep_m=max(0.022, cg_harv_sep * 0.8), cap_n=max(target_n, len(accepted_paths) + 18), cap_len=max(target_len, total_acc_len + 6.0))
        if not ok_tot:
            _harvest_targeted(96, INTERIOR_ZONES, ("L3_long", "L2_medium", "L4_backbone"), sep_m=max(0.020, cg_harv_sep * 0.72), cap_n=max(min_n + 4, len(accepted_paths) + 28), cap_len=max(min_len + 2.0, total_acc_len + 10.0))

    if not accepted_paths:
        return None
    return assemble_portal_clustered_trajectories(
        accepted_paths=accepted_paths, tasks_by_robot=tasks_by_robot,
        kins=kins, wp_collider=wp_collider, rng=rng,
        dt=cfg.traj_dt_s, shell_clearance=shell_clr, step_rad=step_rad,
    )
