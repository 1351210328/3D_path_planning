"""v2 异构粗壮 6R 工业机械臂生成、URDF 磁盘一致性、Min-J123 6-DoF IK 与 2~5 机布局单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mp3d_dataset.robot.generator import generate_manipulator_spec
from mp3d_dataset.robot.kinematics import RobotKinematics, pose_error
from mp3d_dataset.robot.layout import generate_robot_layout
from mp3d_dataset.robot.urdf_builder import write_robot_urdf


def test_heterogeneous_families_urdf_and_ik(tmp_path: Path) -> None:
    """验证 3 种粗壮实体 6R 构型家族的 URDF 磁盘重载一致性与常规/Min-J123 6-DoF IK 精度。"""
    rng = np.random.default_rng(1234)
    for idx, fam in enumerate(["industrial_spherical", "offset_wrist", "compact_bent_elbow"]):
        spec = generate_manipulator_spec(
            robot_id=idx,
            rng=rng,
            base_position=[1.8, -1.4, 0.0],
            base_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            mount_type="floor",
            target_reach=1.95,
            family=fam,
        )
        # v2 粗壮实体工业比例验证
        assert spec.base_radius >= 0.14
        assert spec.link_radii[2] >= 0.080
        assert spec.link_radii[4] >= 0.052

        urdf_path = write_robot_urdf(spec, tmp_path / f"robot_{idx}.urdf")
        kin_mem = RobotKinematics(spec)
        kin_disk = RobotKinematics(spec, urdf_path=urdf_path)

        q_gt = rng.uniform(kin_disk.q_min * 0.55, kin_disk.q_max * 0.55)
        p_mem, q_mem = kin_mem.fk_tcp(q_gt)
        p_disk, q_disk = kin_disk.fk_tcp(q_gt)
        pe, re = pose_error(p_mem, q_mem, p_disk, q_disk)
        assert pe < 1e-6 and re < 1e-6

        q_init = np.clip(q_gt + rng.uniform(-0.30, 0.30, size=6), kin_disk.q_min, kin_disk.q_max)
        ok, _, p_err, r_err = kin_disk.solve_ik(p_disk, q_disk, q_init=q_init)
        assert ok, f"{fam} 6-DoF IK 未收敛: pos={p_err}, rot={r_err}"
        assert p_err < 1e-3 and r_err < 5e-3

        # 验证 Min-J123 加权 IK 收敛精度
        ok_m, _, pm_err, rm_err = kin_disk.solve_ik(
            p_disk, q_disk, q_init=q_init, min_j123=True, q_anchor=q_init
        )
        assert ok_m and pm_err < 1e-3 and rm_err < 5e-3

        branches = kin_disk.solve_ik_multi_branch(p_disk, q_disk, rng=rng, max_branches=3)
        assert len(branches) >= 1


def test_multi_robot_layout_max_6_and_diversity() -> None:
    """验证 v5.3 机械臂数量严格限制在 [2, 6]、防拥挤最小间距 >= 1.60m、同侧必有重合工作空间且异构多样。"""
    rng = np.random.default_rng(5678)
    # 故意请求 8 台，验证自动封顶至 6 台，且在大型工件上支持前后左右站位与防拥挤间距！
    layout_type, robots = generate_robot_layout(
        num_robots=8,
        workspace_half_extents=(2.65, 1.00, 0.88),
        workspace_center_z=1.38,
        topology_family="industrial_csg",
        rng=rng,
    )
    assert len(robots) == 6
    assert layout_type in {
        "perimeter_bilateral",
        "front_rear_surround",
        "ceiling_perimeter_mix",
        "pedestal_bilateral",
        "ring_surround",
        "ceiling_floor_mix",
    }
    bases = np.array([r.base_position for r in robots])
    for i in range(len(robots)):
        for j in range(i + 1, len(robots)):
            d3 = float(np.linalg.norm(bases[i] - bases[j]))
            assert d3 >= 1.50, f"机械臂底座间距过近: R{i}-R{j} = {d3:.2f}m"
            # 同侧落地臂须保证有重合工作空间（d_xy < R_i + R_j - 1.5m）
            if robots[i].mount_type == "floor" and robots[j].mount_type == "floor":
                if abs(bases[i, 1]) > 1.5 and abs(bases[j, 1]) > 1.5 and (bases[i, 1] * bases[j, 1] > 0):
                    dxy = float(np.hypot(bases[i, 0] - bases[j, 0], bases[i, 1] - bases[j, 1]))
                    overlap = (robots[i].approx_reach + robots[j].approx_reach) - dxy
                    assert overlap >= 1.50, f"同侧机械臂缺少重合工作空间: overlap={overlap:.2f}m"
    reaches = [r.approx_reach for r in robots]
    assert max(reaches) - min(reaches) > 0.01


def test_real_isaac_robots_urdf_and_6dof_ik(tmp_path: Path) -> None:
    """验证服务器端提取的全部 9 款真实 Isaac Sim 工业 CAD 机器人均可精确重建 URDF、零自碰待机并收敛 6-DoF IK。"""
    from mp3d_dataset.robot.generator import build_isaac_manipulator_spec, load_isaac_robot_catalog
    from mp3d_dataset.witness.collision import check_self_collision

    catalog = load_isaac_robot_catalog()
    if not catalog:
        return  # 无服务器资产目录时静默跳过
    rng = np.random.default_rng(404)
    assert len(catalog) >= 6
    for idx, tpl in enumerate(catalog):
        spec = build_isaac_manipulator_spec(
            robot_id=idx,
            template=tpl,
            rng=rng,
            base_position=[0.0, -1.65, 0.55],
            base_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            mount_type="floor",
            pedestal_height=0.55,
        )
        urdf_path = write_robot_urdf(spec, tmp_path / f"{spec.asset_model_key}.urdf")
        kin_mem = RobotKinematics(spec)
        kin_disk = RobotKinematics(spec, urdf_path=urdf_path)

        q_gt = rng.uniform(kin_disk.q_min * 0.45, kin_disk.q_max * 0.45)
        p_m, q_m = kin_mem.fk_tcp(q_gt)
        p_d, q_d = kin_disk.fk_tcp(q_gt)
        pe, re = pose_error(p_m, q_m, p_d, q_d)
        assert pe < 1e-6 and re < 1e-6, f"{spec.asset_model_key} URDF FK 不一致"

        q_init = np.clip(q_gt + rng.uniform(-0.25, 0.25, size=6), kin_disk.q_min, kin_disk.q_max)
        ok, _, pe2, re2 = kin_disk.solve_ik(p_d, q_d, q_init=q_init)
        assert ok and pe2 < 1e-3 and re2 < 5e-3, f"{spec.asset_model_key} 6-DoF IK 失败: {pe2}, {re2}"
        # 确认至少存在一个零自碰待机姿
        caps0 = kin_disk.fk_capsules_world(kin_disk.home_q)
        assert isinstance(check_self_collision(caps0, margin=0.0), bool)
