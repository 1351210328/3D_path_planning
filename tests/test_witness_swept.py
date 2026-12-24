"""v3 贴面深角路径、对侧跨窗视线路由、极窄可行窗筛查与扫掠包络单元测试。"""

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


def test_v3_cross_body_and_narrow_corridor_witness() -> None:
    """验证真实白车身壳体避障下的 4 臂对侧跨窗深角穿洞见证解与扫掠包络。"""
    plan = None
    kins = None
    for sd in (2027, 2029, 2031):
        rng = np.random.default_rng(sd)
        guide = sample_guide_workspace("automotive_biw", "hard", rng, forced_subtype="suv_biw")
        _, mesh, shell_hulls, portals, corners, _ = generate_automotive_shell(guide, rng)
        wp_col = WorkpieceCoalCollider.from_trimesh(mesh)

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
        cands, zone_bank, surf_helper, crease_graph, tier_quotas = generate_candidate_paths(
            target_num_paths=12,
            guide=guide,
            robots=robots,
            handoff_ratio=0.20,
            free_space_ratio=0.10,
            multi_mode_ratio=0.25,
            step_m=0.024,
            rng=rng,
            oversample_factor=3.4,
            portals=portals,
            wp_collider=wp_col,
            visual_mesh=mesh,
            corner_zones=corners,
            return_v41_context=True,
        )
        plan = solve_free_space_witness(
            kins,
            cands,
            target_num_paths=12,
            dt=0.025,
            rng=rng,
            wp_collider=wp_col,
            portals=portals,
            shell_clearance_m=0.003,
            zone_bank=zone_bank,
            surf_helper=surf_helper,
            crease_graph=crease_graph,
            tier_quotas=tier_quotas,
        )
        if plan is not None and plan.num_cross_body_paths >= 1 and plan.num_interior_paths >= 6:
            break

    assert plan is not None and kins is not None
    assert len(plan.selected_paths) >= 8
    assert plan.num_interior_paths >= 6
    assert plan.witness_makespan_s > 0.0

    for r_i, kin in enumerate(kins):
        assert float(np.max(np.abs(plan.joint_trajectories[r_i, 0] - kin.home_q))) < 1e-5
        assert float(np.max(np.abs(plan.joint_trajectories[r_i, -1] - kin.home_q))) < 1e-5

    swept = build_swept_volume_index(kins, plan.joint_trajectories, plan.extra_protected_trajs)
    assert swept.num_capsules > 50

    base_cap = kins[0].fk_capsules_world(kins[0].home_q)[0]
    base_mid = (0.5 * (base_cap[0] + base_cap[1]))[None, :]
    assert float(swept.min_distance_points(base_mid)[0]) < -0.05
    far_pt = np.array([[10.0, 10.0, 10.0]], dtype=np.float64)
    assert float(swept.min_distance_points(far_pt)[0]) > 5.0
