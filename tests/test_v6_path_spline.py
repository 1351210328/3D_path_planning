"""
MP3D-Synth v6.0 路径参数样条（PathSpline）拟合、细粒度保存与任意粒度重采样单元测试。

覆盖：
1. PCHIP 保形三次位置样条 + SO(3) Slerp 姿态样条在所有控制节点处零误差插值；
2. 仅 2 个控制点的极端短路径标准 `(4, 1, 3)` 系数退化保护；
3. 导数计算与无损 B-Spline 转换一致性；
4. 密采样（5 mm）+ 多段换臂 `PathSegmentAssignment` 起终点索引精确重映射；
5. `paths.npz` + `path_splines.npz` 磁盘序列化/重载往返校验，以及无 `path_splines.npz` 历史数据向后兼容。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mp3d_v6.core.schema import (
    PathSegmentAssignment,
    TargetPath,
    TargetPathMeta,
    load_paths_bundle,
    save_paths_bundle,
)
from mp3d_v6.paths.spline import (
    build_path_spline,
    densify_paths_and_remap_assignments,
    evaluate_path_spline,
    evaluate_path_spline_derivatives,
    path_spline_to_bspline,
    resample_path_from_spline,
)


def _make_sample_path(path_id: int, num_pts: int = 18) -> TargetPath:
    t = np.linspace(0.0, 1.0, num_pts)
    pos = np.column_stack([0.6 * t, 0.15 * np.sin(np.pi * t), 1.0 + 0.08 * np.cos(1.5 * np.pi * t)])
    eul = np.column_stack([0.2 * t, 0.4 * np.sin(np.pi * t), -0.3 * t])
    quats = Rotation.from_euler("xyz", eul).as_quat()
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    meta = TargetPathMeta(
        path_id=path_id,
        path_type="interior_surface_handoff_seam",
        reachability_mode="narrow_corridor",
        num_waypoints=len(pos),
        total_length_m=float(arc[-1]),
        standoff_m=0.009,
        max_feed_speed_mps=0.25,
    )
    return TargetPath(meta=meta, positions=pos, quaternions_xyzw=quats, arc_lengths=arc)


def test_spline_exact_node_interpolation_and_bspline_equivalence() -> None:
    p = _make_sample_path(0, num_pts=20)
    sp = build_path_spline(p.positions, p.quaternions_xyzw, p.arc_lengths)
    assert sp.pos_coeffs.shape == (4, len(sp.knots) - 1, 3)

    # 控制节点零误差插值
    pos_eval, quat_eval = evaluate_path_spline(sp, sp.knots)
    assert np.max(np.abs(pos_eval - sp.ctrl_positions)) < 1e-12
    dots = np.abs(np.sum(quat_eval * sp.ctrl_quats_xyzw, axis=1))
    assert np.min(dots) > 1.0 - 1e-12

    # 切向量与无损 B-Spline 转换一致
    s_mid = np.linspace(0.0, sp.total_arc_length_m, 45)
    d1 = evaluate_path_spline_derivatives(sp, s_mid, order=1)
    assert d1.shape == (45, 3)
    assert float(np.min(np.linalg.norm(d1, axis=1))) > 0.5
    bsp = path_spline_to_bspline(sp)
    pos_mid, _ = evaluate_path_spline(sp, s_mid)
    assert np.max(np.abs(bsp(s_mid) - pos_mid)) < 1e-10


def test_two_point_degenerate_spline_shape() -> None:
    p2 = _make_sample_path(1, num_pts=2)
    sp = build_path_spline(p2.positions, p2.quaternions_xyzw, p2.arc_lengths)
    assert sp.pos_coeffs.shape == (4, 1, 3)
    pos_r, quat_r, arc_r = resample_path_from_spline(sp, step_m=0.005)
    assert len(pos_r) >= 100
    assert np.allclose(np.linalg.norm(quat_r, axis=1), 1.0, atol=1e-9)
    assert abs(float(arc_r[-1]) - float(p2.arc_lengths[-1])) < 1e-6


def test_densify_remap_and_disk_roundtrip(tmp_path: Path) -> None:
    p0 = _make_sample_path(0, num_pts=18)
    assigns = [
        PathSegmentAssignment(0, 0, 0, 0, 9, +1, 10, 80, -1),
        PathSegmentAssignment(0, 1, 1, 9, 17, -1, 100, 180, -1),
    ]
    d_paths, d_assigns = densify_paths_and_remap_assignments([p0], assigns, export_step_m=0.005, build_splines=True)
    dp = d_paths[0]
    assert dp.meta.has_spline is True
    assert dp.meta.sample_step_m == 0.005
    assert dp.spline is not None
    assert len(dp.positions) > len(p0.positions) * 4

    # 验证换臂分段起终点精确命中原控制点位姿（0 误差）
    for a_old, a_new in zip(assigns, d_assigns):
        for old_i, new_i in ((a_old.start_wp_idx, a_new.start_wp_idx), (a_old.end_wp_idx, a_new.end_wp_idx)):
            assert float(np.linalg.norm(dp.positions[new_i] - p0.positions[old_i])) < 1e-10
            assert abs(float(np.dot(dp.quaternions_xyzw[new_i], p0.quaternions_xyzw[old_i]))) > 1.0 - 1e-10

    # 磁盘往返测试（含 path_splines.npz + 任意粒度重采样）
    save_paths_bundle(tmp_path, d_paths, save_splines=True)
    assert (tmp_path / "paths.npz").exists()
    assert (tmp_path / "path_splines.npz").exists()
    loaded = load_paths_bundle(tmp_path)
    assert len(loaded) == 1 and loaded[0].spline is not None
    pos_2mm, quat_2mm, arc_2mm = loaded[0].resample(step_m=0.002)
    pos_50, quat_50, _ = loaded[0].resample(num_points=50)
    assert len(pos_2mm) > len(loaded[0].positions) * 2
    assert len(pos_50) == 50
    assert np.allclose(np.linalg.norm(quat_2mm, axis=1), 1.0, atol=1e-7)
    assert np.allclose(np.linalg.norm(quat_50, axis=1), 1.0, atol=1e-7)
    assert abs(float(arc_2mm[-1]) - float(loaded[0].arc_lengths[-1])) < 1e-3

    # 模拟删除 path_splines.npz 测试向后兼容（历史数据集仍可正常加载并按需重采样）
    (tmp_path / "path_splines.npz").unlink()
    loaded_legacy = load_paths_bundle(tmp_path)
    assert loaded_legacy[0].spline is None
    pos_fb, _, _ = loaded_legacy[0].resample(step_m=0.010)
    assert len(pos_fb) >= 40
