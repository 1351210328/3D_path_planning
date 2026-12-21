"""自由空间见证解规划、碰撞内核与完整扫掠包络查询单元测试。"""

from __future__ import annotations

import numpy as np

from mp3d_dataset.paths.guide_manifolds import sample_guide_workspace
from mp3d_dataset.paths.path_generator import generate_candidate_paths
from mp3d_dataset.robot.kinematics import RobotKinematics
from mp3d_dataset.robot.layout import generate_robot_layout
from mp3d_dataset.witness.collision import capsule_capsule_distance
from mp3d_dataset.witness.planner import solve_free_space_witness
from mp3d_dataset.witness.swept_volume import build_swept_volume_index


def test_capsule_distance_exactness() -> None:
    """验证解析胶囊体距离函数精确度。"""
    d = capsule_capsule_distance(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        0.05,
        np.array([0.2, 0.0, 0.0]),
        np.array([0.2, 0.0, 1.0]),
        0.05,
    )
    assert abs(d - 0.1) < 1e-9


def test_witness_planner_and_swept_volume() -> None:
    """验证 4 臂自由空间见证解（含 6-DoF 路径覆盖与扫掠包络距离查询）。"""
    rng = np.random.default_rng(2026)
    guide = sample_guide_workspace("automotive_biw", "medium", rng)
    _, robots = generate_robot_layout(4, guide.half_extents, guide.center_z, "automotive_biw", rng)
    kins = [RobotKinematics(r) for r in robots]

    cands = generate_candidate_paths(
        target_num_paths=10,
        guide=guide,
        robots=robots,
        handoff_ratio=0.30,
        free_space_ratio=0.25,
        multi_mode_ratio=0.50,
        step_m=0.03,
        rng=rng,
    )
    plan = solve_free_space_witness(kins, cands, target_num_paths=10, dt=0.02, rng=rng)
    assert plan is not None
    assert len(plan.selected_paths) >= 8
    assert plan.witness_makespan_s > 0.0

    swept = build_swept_volume_index(kins, plan.joint_trajectories, plan.extra_protected_trajs)
    assert swept.num_capsules > 50

    # 机械臂底座中心必然在扫掠体积内部（距离 < 0）
    base_pt = np.array([robots[0].base_position], dtype=np.float64)
    assert float(swept.min_distance_points(base_pt)[0]) < 0.0
    # 远离场景 10m 的点必然具有正大净空
    far_pt = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
    assert float(swept.min_distance_points(far_pt)[0]) > 5.0
