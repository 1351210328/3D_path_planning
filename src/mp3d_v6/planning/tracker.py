"""
MP3D-Synth v6.0 GPU 批量锚点预筛 + Phase-B 平行传输 + Phase-C 零空间 RCM 自适应追踪引擎。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from ..backends.base import ComputeBackend, RobotGpuData
from ..core.schema import TargetPath
from ..robot.kinematics import RobotKinematics
from .roadmap import PortalRoadmapTree
from .rrt import edge_collision_free

ROLL_OFFSETS_RAD = (0.0, np.pi, 0.5 * np.pi, -0.5 * np.pi)


def rotate_quats_about_local_z(quats_xyzw: np.ndarray, roll_rad: float) -> np.ndarray:
    if abs(roll_rad) < 1e-6:
        return quats_xyzw.copy()
    q_out = (Rotation.from_quat(quats_xyzw) * Rotation.from_euler("z", roll_rad)).as_quat()
    for i in range(len(q_out)):
        if i == 0 and q_out[i, 3] < 0.0:
            q_out[i] = -q_out[i]
        elif i > 0 and float(np.dot(q_out[i], q_out[i - 1])) < 0.0:
            q_out[i] = -q_out[i]
    return q_out


def build_parallel_transport_quats_from_anchor(
    raw_quats_xyzw: np.ndarray,
    anchor_idx: int,
    R_nat: np.ndarray,
    max_bend_rad: float = 1.28,
) -> np.ndarray:
    """将锚点处自然无碰 6-DoF 姿态 `R_nat` 沿路径原始工具轴 `+Z` 平滑平行传输至整条长缝。"""
    L = len(raw_quats_xyzw)
    z_all = Rotation.from_quat(raw_quats_xyzw).as_matrix()[:, :, 2]
    z_all = z_all / np.maximum(np.linalg.norm(z_all, axis=1, keepdims=True), 1e-8)
    out_R = np.zeros((L, 3, 3), dtype=np.float64)
    out_R[anchor_idx] = R_nat

    def _step(Rp: np.ndarray, zp: np.ndarray, zc: np.ndarray) -> np.ndarray:
        cv = np.cross(zp, zc)
        sn = float(np.linalg.norm(cv))
        if sn < 1e-5:
            return Rp.copy()
        ang = min(0.32, float(np.arctan2(sn, float(np.clip(np.dot(zp, zc), -1.0, 1.0)))))
        return Rotation.from_rotvec((cv / sn) * ang).as_matrix() @ Rp

    for k in range(anchor_idx + 1, L):
        Rc = _step(out_R[k - 1], z_all[k - 1], z_all[k])
        out_R[k] = Rc if Rotation.from_matrix(R_nat.T @ Rc).magnitude() <= max_bend_rad else out_R[k - 1]
    for k in range(anchor_idx - 1, -1, -1):
        Rc = _step(out_R[k + 1], z_all[k + 1], z_all[k])
        out_R[k] = Rc if Rotation.from_matrix(R_nat.T @ Rc).magnitude() <= max_bend_rad else out_R[k + 1]

    quats = np.zeros((L, 4), dtype=np.float64)
    for k in range(L):
        qk = Rotation.from_matrix(out_R[k]).as_quat()
        if k == 0 and qk[3] < 0.0:
            qk = -qk
        elif k > 0 and float(np.dot(qk, quats[k - 1])) < 0.0:
            qk = -qk
        quats[k] = qk
    return quats


def extract_continuous_quats_from_qs(kin: RobotKinematics, q_seq: np.ndarray) -> np.ndarray:
    """从精确关节序列提取连续无符号跳变的 6-DoF TCP 四元数序列。"""
    out = np.zeros((len(q_seq), 4), dtype=np.float64)
    for k in range(len(q_seq)):
        _, qk = kin.fk_tcp(q_seq[k])
        if k == 0 and qk[3] < 0.0:
            qk = -qk
        elif k > 0 and float(np.dot(qk, out[k - 1])) < 0.0:
            qk = -qk
        out[k] = qk
    return out


def solve_pos_soft_aim(
    kin: RobotKinematics,
    target_pos: np.ndarray,
    z_des: np.ndarray,
    q_init: np.ndarray,
    q_anchor: Optional[np.ndarray] = None,
    max_iters: int = 20,
    pos_tol: float = 3e-4,
) -> Tuple[bool, np.ndarray]:
    """硬位置（<=0.3mm）+ 零空间柔和喷嘴瞄准 RCM-IK（专攻窄洞内腔高难折角长缝）。"""
    q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), kin.q_min, kin.q_max)
    tgt = np.asarray(target_pos, dtype=np.float64)
    zd = np.asarray(z_des, dtype=np.float64); zd /= max(1e-8, float(np.linalg.norm(zd)))
    w_inv = np.array([0.42, 0.42, 0.50, 1.0, 1.15, 1.25], dtype=np.float64)
    I3, I6 = np.eye(3), np.eye(6)

    for it in range(max_iters):
        pin.forwardKinematics(kin.model, kin.data, q)
        pin.updateFramePlacement(kin.model, kin.data, kin.tcp_frame_id)
        M = kin.data.oMf[kin.tcp_frame_id]
        ep = tgt - M.translation
        pe = float(np.linalg.norm(ep))
        zc = M.rotation[:, 2]
        dz = float(np.clip(np.dot(zc, zd), -1.0, 1.0))
        if pe < pos_tol and (dz >= 0.42 or it >= 6):
            return True, q
        J6 = pin.computeFrameJacobian(kin.model, kin.data, q, kin.tcp_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        Jp, Jw = J6[:3, :], J6[3:, :]
        Jpinv = (w_inv[:, None] * Jp.T) @ np.linalg.inv((Jp * w_inv[None, :]) @ Jp.T + (0.024 * 0.024) * I3)
        gain = 0.42 if dz < 0.35 else (0.20 if dz < 0.65 else 0.08)
        dq_null = gain * (Jw.T @ np.cross(zc, zd))
        if q_anchor is not None:
            dq_null[:3] += 0.07 * (q_anchor[:3] - q[:3])
        dq = Jpinv @ ep + (I6 - Jpinv @ Jp) @ dq_null
        ms = float(np.max(np.abs(dq)))
        if ms > 0.25:
            dq *= 0.25 / ms
        q = np.clip(q + dq, kin.q_min, kin.q_max)

    pin.forwardKinematics(kin.model, kin.data, q)
    pin.updateFramePlacement(kin.model, kin.data, kin.tcp_frame_id)
    return (float(np.linalg.norm(tgt - kin.data.oMf[kin.tcp_frame_id].translation)) < pos_tol * 2.5), q


def track_adaptive_corner(
    kin: RobotKinematics,
    pts: np.ndarray,
    z_des_all: np.ndarray,
    anc: int,
    q_anc: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    rng: np.random.Generator,
    max_j123_span_rad: float = 1.45,
    step_rad: float = 0.055,
) -> Optional[Tuple[int, int, np.ndarray, np.ndarray]]:
    """
    Phase-C 零空间 RCM 自适应顺滑腕部避障跟踪器：
    返回 `(s_i, e_i, q_seg, achieved_quats)`，其中 `achieved_quats` 为精确实测连续 6-DoF 四元数！
    """
    L = len(pts)
    jlo, jhi = q_anc[:3].copy(), q_anc[:3].copy()

    def _step(qp: np.ndarray, pt: np.ndarray, zd: np.ndarray) -> Optional[np.ndarray]:
        chk_trig = min(float(step_rad), 0.024)
        chk_step = min(float(step_rad), 0.028)
        ok, qk = solve_pos_soft_aim(kin, pt, zd, qp, q_anc)
        if ok and float(np.max(np.abs(qk - qp))) <= 0.38 and (not invalid_fn(qk)):
            if float(np.max(np.abs(qk - qp))) <= chk_trig or edge_collision_free(qp, qk, invalid_fn, step_rad=chk_step):
                return qk
        for _ in range(2):
            qs = qp.copy()
            qs[3:] = np.clip(qs[3:] + rng.uniform(-0.22, 0.22, size=3), kin.q_min[3:], kin.q_max[3:])
            ok2, qk2 = solve_pos_soft_aim(kin, pt, zd, qs, q_anc)
            if ok2 and float(np.max(np.abs(qk2 - qp))) <= 0.42 and (not invalid_fn(qk2)):
                if float(np.max(np.abs(qk2 - qp))) <= chk_trig or edge_collision_free(qp, qk2, invalid_fn, step_rad=chk_step):
                    return qk2
        return None

    fwd, qp = [q_anc], q_anc
    for k in range(anc + 1, L):
        qk = _step(qp, pts[k], z_des_all[k])
        if qk is None:
            break
        nlo, nhi = np.minimum(jlo, qk[:3]), np.maximum(jhi, qk[:3])
        if float(np.max(nhi - nlo)) > max_j123_span_rad:
            break
        jlo, jhi = nlo, nhi; fwd.append(qk); qp = qk

    bwd, qp = [], q_anc
    for k in range(anc - 1, -1, -1):
        qk = _step(qp, pts[k], z_des_all[k])
        if qk is None:
            break
        nlo, nhi = np.minimum(jlo, qk[:3]), np.maximum(jhi, qk[:3])
        if float(np.max(nhi - nlo)) > max_j123_span_rad:
            break
        jlo, jhi = nlo, nhi; bwd.append(qk); qp = qk

    bwd.reverse()
    s_i, e_i = anc - len(bwd), anc + len(fwd) - 1
    if (e_i - s_i + 1) < min(3, L):
        return None
    q_seg = np.vstack(bwd + fwd)
    return s_i, e_i, q_seg, extract_continuous_quats_from_qs(kin, q_seg)


def batch_precheck_candidates_gpu(
    candidates: List[TargetPath],
    kins: List[RobotKinematics],
    robots_gpu: List[RobotGpuData],
    trees: List[PortalRoadmapTree],
    ext_trees: Dict[int, PortalRoadmapTree],
    backend: ComputeBackend,
    shell_clearance: float,
    max_ik_batch: int = 2048,
    allowed_robot_ids: Optional[List[int]] = None,
) -> Dict[int, List[Tuple[int, PortalRoadmapTree, int, int, float, np.ndarray]]]:
    """GPU 大 Batch 并发预筛 `(M 候选 × 可达树 × (近邻 + 腕部翻转) × 4 滚转角)` 锚点种子！"""
    hits_by_cand: Dict[int, List[Tuple[int, PortalRoadmapTree, int, int, float, np.ndarray]]] = {ci: [] for ci in range(len(candidates))}
    if not candidates:
        return hits_by_cand

    allow_set = set(allowed_robot_ids) if allowed_robot_ids is not None else set(range(len(kins)))
    trees_by_robot: Dict[int, List[PortalRoadmapTree]] = {r: [] for r in allow_set}
    for tr in trees:
        if tr.robot_id in allow_set:
            trees_by_robot[tr.robot_id].append(tr)
    for r in allow_set:
        if r in ext_trees:
            trees_by_robot[r].append(ext_trees[r])

    for r_id in sorted(allow_set):
        kin, rg = kins[r_id], robots_gpu[r_id]
        r_trees = trees_by_robot.get(r_id, [])
        if not r_trees:
            continue
        sh, reach_lim = kin.shoulder_pos_world, kin.shoulder_reach + 0.14
        meta_rows, tgt_pos_l, tgt_rot_l, q_init_l = [], [], [], []

        for ci, tp in enumerate(candidates):
            L = len(tp.positions)
            if L < 2:
                continue
            mid_i = L // 2
            anchors = [mid_i] if L < 12 else [mid_i, max(0, L // 4), min(L - 1, (3 * L) // 4)]
            if tp.meta.is_interior:
                use_trees = [tr for tr in r_trees if not tr.is_exterior]
                if r_id in ext_trees:
                    use_trees.append(ext_trees[r_id])
            else:
                use_trees = [tr for tr in r_trees if tr.is_exterior] or r_trees

            for ai in anchors:
                pt = tp.positions[ai]
                if float(np.linalg.norm(pt - sh)) > reach_lim:
                    continue
                R_base = Rotation.from_quat(tp.quaternions_xyzw[ai]).as_matrix()
                for tr in use_trees:
                    n_ids = tr.nearest_nodes(pt, k=1)
                    if not n_ids:
                        continue
                    nid = n_ids[0]
                    if (not tr.is_exterior) and float(np.linalg.norm(tr.tcp_pos[nid] - pt)) > 1.35:
                        continue
                    qs0 = tr.nodes[nid]
                    qf = qs0.copy()
                    qf[3] = ((qf[3] + np.pi + np.pi) % (2.0 * np.pi)) - np.pi
                    qf[4] = -qf[4]
                    qf[5] = ((qf[5] + np.pi + np.pi) % (2.0 * np.pi)) - np.pi
                    qf = np.clip(qf, kin.q_min, kin.q_max)
                    for q_seed in (qs0, qf):
                        for roll in ROLL_OFFSETS_RAD:
                            R_r = R_base @ Rotation.from_euler("z", roll).as_matrix() if abs(roll) > 1e-6 else R_base
                            meta_rows.append((ci, tr, nid, ai, float(roll)))
                            tgt_pos_l.append(pt); tgt_rot_l.append(R_r); q_init_l.append(q_seed)

        if not meta_rows:
            continue
        pos_arr = np.asarray(tgt_pos_l, dtype=np.float32)
        rot_arr = np.asarray(tgt_rot_l, dtype=np.float32)
        qi_arr = np.asarray(q_init_l, dtype=np.float32)
        for s0 in range(0, len(meta_rows), max_ik_batch):
            s1 = min(len(meta_rows), s0 + max_ik_batch)
            q_sols, ok_mask = backend.batch_dls_ik_and_collide(
                rg, pos_arr[s0:s1], rot_arr[s0:s1], qi_arr[s0:s1],
                clearance=shell_clearance, max_iters=20, pos_tol=1.2e-3, rot_tol=1.4e-2,
            )
            for li in np.nonzero(ok_mask)[0]:
                ci, tr, nid, ai, roll = meta_rows[s0 + int(li)]
                hits_by_cand[ci].append((r_id, tr, nid, ai, roll, q_sols[int(li)].copy()))
    return hits_by_cand


def track_seam_from_anchor(
    kin: RobotKinematics,
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    anchor_idx: int,
    q_anchor_seed: np.ndarray,
    invalid_fn: Callable[[np.ndarray], bool],
    max_joint_jump_rad: float = 0.40,
    max_j123_span_rad: Optional[float] = None,
    min_j123: bool = True,
    step_rad: float = 0.055,
    min_seg_wps: int = 3,
) -> Optional[Tuple[int, int, np.ndarray]]:
    """从种子 `q_anchor_seed` 执行 Pinocchio + CPU `coal` 100% 精确双向连续跟踪。"""
    L = len(positions)
    ok_a, q_a, _, _ = kin.solve_ik(
        positions[anchor_idx], quats_xyzw[anchor_idx], q_init=q_anchor_seed,
        max_iters=26, pos_tol=2.5e-4, rot_tol=2.5e-3, min_j123=min_j123,
    )
    if (not ok_a) or invalid_fn(q_a):
        return None
    j_lo, j_hi = q_a[:3].copy(), q_a[:3].copy()

    def _extend_dir(indices):
        out, qp = [], q_a
        nonlocal j_lo, j_hi
        chk_trig = min(float(step_rad), 0.024)
        chk_step = min(float(step_rad), 0.028)
        for k in indices:
            ok, qk, _, _ = kin.solve_ik(positions[k], quats_xyzw[k], q_init=qp, max_iters=22, pos_tol=3.5e-4, rot_tol=3.5e-3, min_j123=min_j123)
            if not ok or float(np.max(np.abs(qk - qp))) > max_joint_jump_rad:
                break
            nlo, nhi = np.minimum(j_lo, qk[:3]), np.maximum(j_hi, qk[:3])
            if max_j123_span_rad is not None and float(np.max(nhi - nlo)) > max_j123_span_rad:
                break
            if invalid_fn(qk):
                break
            if float(np.max(np.abs(qk - qp))) > chk_trig and (not edge_collision_free(qp, qk, invalid_fn, step_rad=chk_step)):
                break
            j_lo, j_hi = nlo, nhi; out.append(qk); qp = qk
        return out

    fwd = _extend_dir(range(anchor_idx + 1, L))
    bwd = _extend_dir(range(anchor_idx - 1, -1, -1))
    bwd.reverse()
    s_i, e_i = anchor_idx - len(bwd), anchor_idx + len(fwd)
    if (e_i - s_i + 1) < min(min_seg_wps, L):
        return None
    return s_i, e_i, np.vstack(bwd + [q_a] + fwd)


def evaluate_corridor_narrowness_batch(
    rg: RobotGpuData,
    q_seg: np.ndarray,
    backend: ComputeBackend,
    shell_clearance: float = 0.0035,
) -> float:
    if len(q_seg) == 0:
        return 1.0
    s_idx = np.unique(np.linspace(0, len(q_seg) - 1, min(6, len(q_seg)), dtype=int))
    pert = np.array([
        [0.08, 0, 0, 0, 0, 0], [-0.08, 0, 0, 0, 0, 0], [0, 0.07, 0, 0, 0, 0], [0, -0.07, 0, 0, 0, 0],
        [0, 0, 0.08, 0, 0, 0], [0, 0, -0.08, 0, 0, 0], [0, 0, 0, 0.14, 0, 0], [0, 0, 0, 0, 0.14, 0], [0, 0, 0, 0, -0.14, 0],
    ], dtype=np.float64)
    probes = (q_seg[s_idx][:, None, :] + pert[None, :, :]).reshape(-1, 6)
    hits, _ = backend.batch_fk_collide(rg, probes, clearance=shell_clearance * 0.5)
    return float(1.0 - np.mean(hits))
