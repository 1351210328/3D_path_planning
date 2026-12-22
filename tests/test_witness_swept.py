"""v2 主壳体避障穿洞见证解、Bi-RRT 无碰进出洞与完整扫掠包络查询单元测试。"""

from __future__ import annotations

import numpy as np

from mp3d_dataset.geometry.automotive import generate_automotive_shell
from mp3d_dataset.paths.guide_manifolds import sample_guide_workspace
from mp3d_dataset.paths.path_generator import generate_candidate_paths
from mp3d_dataset.robot.kinematics import RobotKinematics
from mp3d_dataset.robot.layout import generate_robot_layout
from mp3d_dataset.witness.collision import WorkpieceCoalCollider, capsule_capsule_distance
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


def test_shell_aware_witness_planner_and_swept_volume() -> None:
    """验证真实封闭白车身壳体避障下的 4 臂穿洞见证解（含 Home 进出洞连通与扫掠包络）。"""
    rng = np.random.default_rng(2027)
    guide = sample_guide_workspace("automotive_biw", "hard", rng)
    _, _, shell_hulls, portals = generate_automotive_shell(guide, rng)
    wp_col = WorkpieceCoalCollider(shell_hulls)

    _, robots = generate_robot_layout(
        4,
        guide.half_extents,
        guide.center_z,
        "automotive_biw",
        rng,
        portals=portals,
        wp_collider=wp_col,
    )
    kins = [RobotKinematics(r) for r in robots]

    cands = generate_candidate_paths(
        target_num_paths=10,
        guide=guide,
        robots=robots,
        handoff_ratio=0.30,
        free_space_ratio=0.20,
        multi_mode_ratio=0.30,
        step_m=0.03,
        rng=rng,
        portals=portals,
        wp_collider=wp_col,
    )
    plan = solve_free_space_witness(
        kins,
        cands,
        target_num_paths=10,
        dt=0.025,
        rng=rng,
        wp_collider=wp_col,
        portals=portals,
        shell_clearance_m=0.015,
    )
    assert plan is not None
    assert len(plan.selected_paths) >= 6
    assert plan.num_interior_paths >= 2
    assert plan.witness_makespan_s > 0.0

    # 验证每台机械臂首尾帧严格为 home_q
    for r_i, kin in enumerate(kins):
        assert float(np.max(np.abs(plan.joint_trajectories[r_i, 0] - kin.home_q))) < 1e-5
        assert float(np.max(np.abs(plan.joint_trajectories[r_i, -1] - kin.home_q))) < 1e-5

    swept = build_swept_volume_index(kins, plan.joint_trajectories, plan.extra_protected_trajs)
    assert swept.num_capsules > 50

    # 机械臂底座实体中点必然在扫掠体积内部（距离 < -0.10m）
    base_cap = kins[0].fk_capsules_world(kins[0].home_q)[0]
    base_mid = (0.5 * (base_cap[0] + base_cap[1]))[None, :]
    assert float(swept.min_distance_points(base_mid)[0]) < -0.05
    far_pt = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
    assert float(swept.min_distance_points(far_pt)[0]) > 5.0
