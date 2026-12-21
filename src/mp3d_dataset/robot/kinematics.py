"""
基于 Pinocchio 的高速运动学正解（FK）与多分支 6-DoF 逆运动学（IK）求解器。

核心能力：
1. 直接从 ManipulatorSpec 内存构建（或从磁盘 URDF 加载）Pinocchio 运动学模型；
2. 微秒级 6-DoF FK（返回 TCP 位置 + 单位四元数 + 各碰撞胶囊体世界系端点）；
3. 带关节限位投影的阻尼最小二乘（Damped Least Squares, DLS）6-DoF IK；
4. 多构型象限种子枚举，发现同一 6-DoF 位姿下的多种无自碰分支；
5. 连续路径热启动跟踪，精确提取任意机械臂能够连续覆盖的路径区间。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from ..schema import LinkGeomSpec, ManipulatorSpec
from .generator import get_link_capsules_local
from .urdf_builder import build_urdf_string


def pose_to_se3(position: np.ndarray, quat_xyzw: np.ndarray) -> pin.SE3:
    """将位置与 [qx, qy, qz, qw] 四元数转换为 Pinocchio SE3 变换矩阵。"""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    rot = Rotation.from_quat(q).as_matrix()
    return pin.SE3(rot, np.asarray(position, dtype=np.float64))


def se3_to_pose(M: pin.SE3) -> Tuple[np.ndarray, np.ndarray]:
    """将 Pinocchio SE3 转换为 (position, quat_xyzw)。"""
    pos = np.asarray(M.translation, dtype=np.float64).copy()
    quat = Rotation.from_matrix(np.asarray(M.rotation, dtype=np.float64)).as_quat()
    if quat[3] < 0.0:
        quat = -quat
    return pos, quat


def pose_error(
    pos_a: np.ndarray,
    quat_a_xyzw: np.ndarray,
    pos_b: np.ndarray,
    quat_b_xyzw: np.ndarray,
) -> Tuple[float, float]:
    """计算两个 6-DoF 位姿之间的位置误差（m）与旋转角误差（rad）。"""
    pos_err = float(np.linalg.norm(pos_a - pos_b))
    qa = np.asarray(quat_a_xyzw, dtype=np.float64)
    qb = np.asarray(quat_b_xyzw, dtype=np.float64)
    qa /= max(1e-12, float(np.linalg.norm(qa)))
    qb /= max(1e-12, float(np.linalg.norm(qb)))
    dot = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
    rot_err = float(2.0 * np.arccos(dot))
    return pos_err, rot_err


class RobotKinematics:
    """单台异构 6R 机械臂的 Pinocchio 运动学与多分支 6-DoF IK 封装。"""

    def __init__(self, spec: ManipulatorSpec, urdf_path: Optional[Path] = None) -> None:
        self.spec = spec
        if urdf_path is not None and urdf_path.exists():
            self.model = pin.buildModelFromUrdf(str(urdf_path))
        else:
            urdf_xml = build_urdf_string(spec)
            self.model = pin.buildModelFromXML(urdf_xml)
        self.data = self.model.createData()
        self.tcp_frame_id = self.model.getFrameId("tcp_frame")
        self.q_min = np.asarray(spec.joint_lower_limits, dtype=np.float64)
        self.q_max = np.asarray(spec.joint_upper_limits, dtype=np.float64)
        self.q_max_vel = np.asarray(spec.joint_max_vel, dtype=np.float64)
        self.q_max_acc = np.asarray(spec.joint_max_acc, dtype=np.float64)
        self.home_q = np.asarray(spec.home_q, dtype=np.float64)

        # 缓存每个胶囊体所属的 Pinocchio Frame ID，用于极速世界系端点计算
        self.capsules_local: List[LinkGeomSpec] = get_link_capsules_local(spec)
        frame_name_map = {
            0: "base_link",
            1: "link_1",
            2: "link_2",
            3: "link_3",
            4: "link_4",
            5: "link_5",
            6: "link_6",
            7: "tool_link",
        }
        self.capsule_frame_ids: List[int] = [
            self.model.getFrameId(frame_name_map[c.parent_joint_idx])
            for c in self.capsules_local
        ]
        self._cap_p0 = [np.asarray(c.p0_local, dtype=np.float64) for c in self.capsules_local]
        self._cap_p1 = [np.asarray(c.p1_local, dtype=np.float64) for c in self.capsules_local]
        self._cap_r = [float(c.radius) for c in self.capsules_local]

    def fk_tcp(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """运动学正解（FK）：计算给定关节角 q 的 TCP 6-DoF 位姿 (pos, quat_xyzw)。"""
        q_arr = np.asarray(q, dtype=np.float64)
        pin.forwardKinematics(self.model, self.data, q_arr)
        pin.updateFramePlacement(self.model, self.data, self.tcp_frame_id)
        return se3_to_pose(self.data.oMf[self.tcp_frame_id])

    def fk_capsules_world(self, q: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, float, int]]:
        """
        计算所有碰撞胶囊体在世界坐标系中的端点与半径。

        返回列表元素：(p0_world, p1_world, radius, parent_joint_idx)
        """
        q_arr = np.asarray(q, dtype=np.float64)
        pin.forwardKinematics(self.model, self.data, q_arr)
        pin.updateFramePlacements(self.model, self.data)
        out: List[Tuple[np.ndarray, np.ndarray, float, int]] = []
        for idx, fid in enumerate(self.capsule_frame_ids):
            M = self.data.oMf[fid]
            R = M.rotation
            t = M.translation
            p0_w = R @ self._cap_p0[idx] + t
            p1_w = R @ self._cap_p1[idx] + t
            out.append((p0_w, p1_w, self._cap_r[idx], self.capsules_local[idx].parent_joint_idx))
        return out

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_quat_xyzw: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        max_iters: int = 55,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        damp: float = 1e-3,
    ) -> Tuple[bool, np.ndarray, float, float]:
        """
        单初值 6-DoF 阻尼最小二乘（Damped Least Squares）逆运动学求解。

        返回：(success, q_sol, pos_err_m, rot_err_rad)
        """
        oMdes = pose_to_se3(target_pos, target_quat_xyzw)
        q = (
            self.home_q.copy()
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=np.float64), self.q_min, self.q_max)
        )
        I6 = np.eye(6, dtype=np.float64)

        for _ in range(max_iters):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacement(self.model, self.data, self.tcp_frame_id)
            oMcur = self.data.oMf[self.tcp_frame_id]
            dMi = oMcur.actInv(oMdes)
            err = pin.log6(dMi).vector  # [v_err(3), w_err(3)]
            p_err = float(np.linalg.norm(err[:3]))
            r_err = float(np.linalg.norm(err[3:]))
            if p_err < pos_tol and r_err < rot_tol:
                return True, q, p_err, r_err

            J = pin.computeFrameJacobian(
                self.model, self.data, q, self.tcp_frame_id, pin.ReferenceFrame.LOCAL
            )
            # 自适应阻尼：距离目标较远时增大阻尼防奇异发散
            lam = damp + 0.08 * min(1.0, p_err + 0.3 * r_err)
            JJt = J @ J.T + (lam * lam) * I6
            dq = J.T @ np.linalg.solve(JJt, err)

            # 限制单步最大关节变化量提升收敛稳定性
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.45:
                dq *= 0.45 / max_step

            q = np.clip(q + dq, self.q_min, self.q_max)

        # 最终复核误差
        pos_f, quat_f = self.fk_tcp(q)
        p_err, r_err = pose_error(pos_f, quat_f, target_pos, target_quat_xyzw)
        ok = (p_err < pos_tol * 5.0) and (r_err < rot_tol * 5.0)
        return ok, q, p_err, r_err

    def _heuristic_seeds(self, target_pos: np.ndarray, rng: np.random.Generator, n_extra: int = 8) -> List[np.ndarray]:
        """根据目标点在底座坐标系下的方位角构造多象限构型种子（覆盖肩/肘/腕翻转分支）。"""
        base_pos = np.asarray(self.spec.base_position, dtype=np.float64)
        base_R = Rotation.from_quat(self.spec.base_quaternion_xyzw).as_matrix()
        p_local = base_R.T @ (target_pos - base_pos)
        yaw = float(np.arctan2(p_local[1], p_local[0]))

        seeds: List[np.ndarray] = [
            np.clip(np.array([yaw, 0.20, 0.45, 0.0, 0.40, 0.0]), self.q_min, self.q_max),
            np.clip(np.array([yaw, 0.65, -0.85, 0.0, 0.40, 0.0]), self.q_min, self.q_max),
            np.clip(np.array([yaw, -0.35, 0.95, np.pi * 0.85, -0.55, 0.0]), self.q_min, self.q_max),
            np.clip(np.array([yaw, 0.45, 0.25, -np.pi * 0.85, -0.45, 0.0]), self.q_min, self.q_max),
            np.zeros(6, dtype=np.float64),
            self.home_q.copy(),
        ]
        yaw_flip = ((yaw + np.pi + np.pi) % (2.0 * np.pi)) - np.pi
        if self.q_min[0] <= yaw_flip <= self.q_max[0]:
            seeds.append(
                np.clip(np.array([yaw_flip, -0.55, -0.45, 0.0, 0.60, 0.0]), self.q_min, self.q_max)
            )
        for k in range(n_extra):
            q_rand = rng.uniform(self.q_min * 0.82, self.q_max * 0.82)
            # 前半随机种子偏向目标方位角，后半完全全局采样覆盖大偏置腕构型
            if k < n_extra // 2:
                q_rand[0] = float(np.clip(yaw + rng.uniform(-1.0, 1.0), self.q_min[0], self.q_max[0]))
            seeds.append(q_rand)
        return seeds

    def solve_ik_multi_branch(
        self,
        target_pos: np.ndarray,
        target_quat_xyzw: np.ndarray,
        rng: np.random.Generator,
        self_collision_fn: Optional[Callable[[np.ndarray], bool]] = None,
        max_branches: int = 3,
        branch_sep_rad: float = 0.50,
    ) -> List[np.ndarray]:
        """
        枚举同一 6-DoF 目标位姿下的多个不同无自碰构型分支。

        参数：
            self_collision_fn: 返回 True 表示发生自碰撞（无效），False 表示无自碰撞。
        """
        base_pos = np.asarray(self.spec.base_position, dtype=np.float64)
        if float(np.linalg.norm(target_pos - base_pos)) > self.spec.approx_reach + 0.18:
            return []

        solutions: List[np.ndarray] = []
        for seed in self._heuristic_seeds(target_pos, rng, n_extra=8):
            ok, q_sol, _, _ = self.solve_ik(
                target_pos, target_quat_xyzw, q_init=seed, max_iters=50, pos_tol=2e-4, rot_tol=2e-3
            )
            if not ok:
                continue
            if self_collision_fn is not None and self_collision_fn(q_sol):
                continue
            if all(float(np.linalg.norm(q_sol - prev)) > branch_sep_rad for prev in solutions):
                solutions.append(q_sol)
                if len(solutions) >= max_branches:
                    break
        return solutions

    def track_continuous_intervals(
        self,
        positions: np.ndarray,
        quaternions_xyzw: np.ndarray,
        rng: np.random.Generator,
        self_collision_fn: Optional[Callable[[np.ndarray], bool]] = None,
        max_joint_jump_rad: float = 0.42,
        min_segment_wps: int = 3,
    ) -> List[Tuple[int, int, np.ndarray]]:
        """
        沿一条 6-DoF 目标路径提取本机械臂能够连续无自碰跟踪的所有有效区间。

        返回列表元素：(start_idx, end_idx, q_traj_segment)，其中 q_traj_segment.shape == (end_idx - start_idx + 1, 6)。
        """
        L = len(positions)
        if L < 2:
            return []

        base_pos = np.asarray(self.spec.base_position, dtype=np.float64)
        dists = np.linalg.norm(positions - base_pos[None, :], axis=1)
        if float(np.min(dists)) > self.spec.approx_reach + 0.12:
            return []

        # 优先从中点、起点、终点启动双向热跟踪，若已获 2 个全覆盖分支则提前结束
        anchor_indices = [L // 2, 0, L - 1]
        if L >= 16:
            anchor_indices.extend([L // 4, (3 * L) // 4])
        seen_anchors = []
        for a in anchor_indices:
            if a not in seen_anchors:
                seen_anchors.append(a)

        best_intervals: List[Tuple[int, int, np.ndarray]] = []
        seen_signatures: List[Tuple[int, int, np.ndarray]] = []
        full_count = 0

        for anchor in seen_anchors:
            if full_count >= 2:
                break
            if dists[anchor] > self.spec.approx_reach + 0.12:
                continue
            branches = self.solve_ik_multi_branch(
                positions[anchor],
                quaternions_xyzw[anchor],
                rng=rng,
                self_collision_fn=self_collision_fn,
                max_branches=2,
            )
            for q_anchor in branches:
                dup = False
                for s_i, e_i, q_seg in seen_signatures:
                    if s_i <= anchor <= e_i:
                        if float(np.linalg.norm(q_seg[anchor - s_i] - q_anchor)) < 0.35:
                            dup = True
                            break
                if dup:
                    continue

                fwd_qs: List[np.ndarray] = [q_anchor]
                q_prev = q_anchor
                for k in range(anchor + 1, L):
                    ok, q_k, _, _ = self.solve_ik(
                        positions[k],
                        quaternions_xyzw[k],
                        q_init=q_prev,
                        max_iters=22,
                        pos_tol=3e-4,
                        rot_tol=3e-3,
                    )
                    if not ok:
                        break
                    if float(np.max(np.abs(q_k - q_prev))) > max_joint_jump_rad:
                        break
                    if self_collision_fn is not None and self_collision_fn(q_k):
                        break
                    fwd_qs.append(q_k)
                    q_prev = q_k

                bwd_qs: List[np.ndarray] = []
                q_prev = q_anchor
                for k in range(anchor - 1, -1, -1):
                    ok, q_k, _, _ = self.solve_ik(
                        positions[k],
                        quaternions_xyzw[k],
                        q_init=q_prev,
                        max_iters=22,
                        pos_tol=3e-4,
                        rot_tol=3e-3,
                    )
                    if not ok:
                        break
                    if float(np.max(np.abs(q_k - q_prev))) > max_joint_jump_rad:
                        break
                    if self_collision_fn is not None and self_collision_fn(q_k):
                        break
                    bwd_qs.append(q_k)
                    q_prev = q_k

                bwd_qs.reverse()
                full_q = np.vstack(bwd_qs + fwd_qs)
                start_idx = anchor - len(bwd_qs)
                end_idx = anchor + len(fwd_qs) - 1
                if (end_idx - start_idx + 1) >= min(min_segment_wps, L):
                    seen_signatures.append((start_idx, end_idx, full_q))
                    best_intervals.append((start_idx, end_idx, full_q))
                    if start_idx == 0 and end_idx == L - 1:
                        full_count += 1

        best_intervals.sort(key=lambda item: (item[1] - item[0]), reverse=True)
        return best_intervals
