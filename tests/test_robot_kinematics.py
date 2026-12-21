"""异构 6R 机械臂生成、URDF 磁盘一致性、6-DoF FK/IK 与工位布局单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mp3d_dataset.robot.generator import generate_manipulator_spec
from mp3d_dataset.robot.kinematics import RobotKinematics, pose_error
from mp3d_dataset.robot.layout import generate_robot_layout
from mp3d_dataset.robot.urdf_builder import write_robot_urdf


def test_heterogeneous_families_urdf_and_ik(tmp_path: Path) -> None:
    """验证 3 种 6R 构型家族的 URDF 磁盘重载一致性与 6-DoF IK 求解精度。"""
    rng = np.random.default_rng(1234)
    for idx, fam in enumerate(["industrial_spherical", "offset_wrist", "compact_bent_elbow"]):
        spec = generate_manipulator_spec(
            robot_id=idx,
            rng=rng,
            base_position=[1.2, -0.8, 0.1],
            base_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            mount_type="floor",
            target_reach=1.8,
            family=fam,
        )
        urdf_path = write_robot_urdf(spec, tmp_path / f"robot_{idx}.urdf")
        kin_mem = RobotKinematics(spec)
        kin_disk = RobotKinematics(spec, urdf_path=urdf_path)

        # 采样一个随机关节角验证内存与磁盘 URDF 的 FK 完全一致
        q_gt = rng.uniform(kin_disk.q_min * 0.55, kin_disk.q_max * 0.55)
        p_mem, q_mem = kin_mem.fk_tcp(q_gt)
        p_disk, q_disk = kin_disk.fk_tcp(q_gt)
        pe, re = pose_error(p_mem, q_mem, p_disk, q_disk)
        assert pe < 1e-6 and re < 1e-6

        # 验证从偏离初值出发 6-DoF IK 能高精度收敛
        q_init = np.clip(q_gt + rng.uniform(-0.35, 0.35, size=6), kin_disk.q_min, kin_disk.q_max)
        ok, q_sol, p_err, r_err = kin_disk.solve_ik(p_disk, q_disk, q_init=q_init)
        assert ok, f"{fam} 6-DoF IK 未收敛: pos={p_err}, rot={r_err}"
        assert p_err < 1e-3 and r_err < 5e-3

        # 验证多分支 IK 可发现合法解
        branches = kin_disk.solve_ik_multi_branch(p_disk, q_disk, rng=rng, max_branches=3)
        assert len(branches) >= 1


def test_multi_robot_layout_diversity() -> None:
    """验证多台异构机械臂布局无底座重叠且异构参数不完全相同。"""
    rng = np.random.default_rng(5678)
    layout_type, robots = generate_robot_layout(
        num_robots=6,
        workspace_half_extents=(1.0, 0.55, 0.45),
        workspace_center_z=0.75,
        topology_family="industrial_csg",
        rng=rng,
    )
    assert len(robots) == 6
    assert layout_type in {
        "bilateral_line",
        "ring_surround",
        "asymmetric_cluster",
        "ceiling_floor_mix",
        "wall_tilted_mix",
    }
    bases = np.array([r.base_position for r in robots])
    for i in range(6):
        for j in range(i + 1, 6):
            assert np.linalg.norm(bases[i] - bases[j]) >= 0.50
    reaches = [r.approx_reach for r in robots]
    assert max(reaches) - min(reaches) > 0.01
