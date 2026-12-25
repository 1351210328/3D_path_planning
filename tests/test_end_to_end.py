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
        scene_id=f"scene_v4_test_{family}",
        split="train",
        seed=9501 + sum(ord(c) for c in family),
        difficulty="hard",
        topology_family=family,
        topology_subtype=("real_nio_hercules_suv" if family == "automotive_biw" else None),
        num_robots_range=(3, 4),
        num_paths_range=(20, 24),
        handoff_ratio_range=(0.15, 0.24),
        free_space_ratio_range=(0.06, 0.10),
        multi_mode_ratio=0.25,
        clearance_range=(0.018, 0.040),
        baffle_count_range=(2, 3),
        path_step_m=0.024,
        traj_dt_s=0.035,
        coacd_threshold=0.068,
        coacd_max_hulls=64,
        sdf_grid_resolution=54,
        max_interior_j123_span_rad=0.78,
        min_required_paths=16,
        max_retries=6,
    )
    ok, meta, msg = build_single_scene(cfg, tmp_path)
    assert ok and meta is not None, f"{family} v4 端到端构建失败: {msg}"

    scene_dir = tmp_path / "train" / cfg.scene_id
    ver = verify_scene_from_disk(scene_dir, collision_mode="bvh")
    assert ver.passed, f"{family} 独立终检失败: {ver.failure_reasons}"
    assert ver.workpiece_collisions == 0
    assert ver.self_collisions == 0
    assert ver.static_base_collisions == 0
    assert ver.home_to_start_verified is True
    assert ver.inter_robot_collisions >= 0
    assert ver.path_coverage_ratio >= 0.9999
    assert ver.min_workpiece_clearance_m > 0.0

    # v5.3 核心质量红线验证（含结构折痕、2~6 臂自适应、零摆设与 5-15mm 极紧贴面）
    assert meta.num_robots <= 6
    assert meta.num_portals >= 2
    assert meta.num_interior_paths >= int(meta.num_paths * 0.70)
    assert 5.0 <= meta.avg_path_surface_dist_mm <= 15.5, f"贴面距离偏离 5-15mm: {meta.avg_path_surface_dist_mm:.2f}mm"
    assert meta.crease_seam_ratio >= 0.45
    assert meta.non_straight_length_ratio >= 0.25
    assert meta.schema_version == "5.3"
    assert meta.num_mandatory_concave_paths >= 2
    if meta.num_long_backbone_paths >= 1:
        assert meta.interior_l4_ratio >= 0.50
    if family == "exotic_topology":
        assert meta.max_shell_opening_m <= 0.66
        assert meta.shell_open_area_ratio <= 0.26

    idx_data = {"dataset_name": "unit_test_v4", "scenes": [asdict(meta)]}
    (tmp_path / "dataset_index.json").write_text(json.dumps(idx_data), encoding="utf-8")
    ds = MP3DDataset(tmp_path, split="train")
    assert len(ds) == 1
    loaded = ds.load_scene(0, include_witness=True)
    assert len(loaded.robots) == meta.num_robots
    assert len(loaded.paths) == meta.num_paths
    assert len(loaded.portals) == meta.num_portals
    assert len(loaded.build_kinematics()) == meta.num_robots
    assert loaded.build_workpiece_collider().has_geometry
