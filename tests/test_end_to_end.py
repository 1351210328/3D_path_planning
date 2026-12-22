"""v3 端到端全高难单场景构建 + 磁盘重载零信任终检 + 贴面/对侧跨窗/窄走廊全维度联调测试。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from mp3d_dataset.pipeline.loader import MP3DDataset
from mp3d_dataset.pipeline.scene_builder import SceneBuildConfig, build_single_scene
from mp3d_dataset.pipeline.verifier import verify_scene_from_disk


@pytest.mark.parametrize("family", ["automotive_biw", "industrial_csg", "exotic_topology"])
def test_end_to_end_v3_build_and_zero_trust_verify(tmp_path: Path, family: str) -> None:
    """对三大拓扑家族各执行一次 v3 端到端生成、零信任磁盘复核与贴面深角/对侧跨窗/大开口审计验证。"""
    cfg = SceneBuildConfig(
        scene_id=f"scene_v3_test_{family}",
        split="train",
        seed=9501 + sum(ord(c) for c in family),
        difficulty="hard",
        topology_family=family,
        num_robots_range=(3, 4),
        num_paths_range=(11, 13),
        handoff_ratio_range=(0.18, 0.25),
        free_space_ratio_range=(0.10, 0.15),
        multi_mode_ratio=0.25,
        clearance_range=(0.020, 0.042),
        baffle_count_range=(2, 4),
        path_step_m=0.030,
        traj_dt_s=0.025,
        coacd_threshold=0.064,
        coacd_max_hulls=68,
        sdf_grid_resolution=54,
        max_interior_j123_span_rad=0.68,
        max_retries=10,
    )
    ok, meta, msg = build_single_scene(cfg, tmp_path)
    assert ok and meta is not None, f"{family} v3 端到端构建失败: {msg}"

    scene_dir = tmp_path / "train" / cfg.scene_id
    ver = verify_scene_from_disk(scene_dir)
    assert ver.passed, f"{family} 独立终检失败: {ver.failure_reasons}"
    assert ver.workpiece_collisions == 0
    assert ver.self_collisions == 0
    assert ver.static_base_collisions == 0
    assert ver.home_to_start_verified is True
    assert ver.inter_robot_collisions >= 0
    assert ver.path_coverage_ratio >= 0.9999
    assert ver.min_workpiece_clearance_m > 0.0

    # v3 核心质量红线验证
    assert meta.num_robots <= 5
    assert meta.num_portals >= 3
    assert meta.num_interior_paths >= 4
    assert meta.num_cross_body_paths >= 1
    assert meta.num_narrow_corridor_paths >= 2
    assert meta.avg_path_surface_dist_mm <= 60.0
    if family == "exotic_topology":
        assert meta.max_shell_opening_m <= 0.64
        assert meta.shell_open_area_ratio <= 0.18

    idx_data = {"dataset_name": "unit_test_v3", "scenes": [asdict(meta)]}
    (tmp_path / "dataset_index.json").write_text(json.dumps(idx_data), encoding="utf-8")
    ds = MP3DDataset(tmp_path, split="train")
    assert len(ds) == 1
    loaded = ds.load_scene(0, include_witness=True)
    assert len(loaded.robots) == meta.num_robots
    assert len(loaded.paths) == meta.num_paths
    assert len(loaded.portals) == meta.num_portals
    assert len(loaded.build_kinematics()) == meta.num_robots
    assert loaded.build_workpiece_collider().num_hulls == meta.workpiece_num_convex_hulls
