"""端到端单场景构建 + 磁盘重载零信任终检 + Dataset Loader 联调测试。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from mp3d_dataset.pipeline.loader import MP3DDataset
from mp3d_dataset.pipeline.scene_builder import SceneBuildConfig, build_single_scene
from mp3d_dataset.pipeline.verifier import verify_scene_from_disk


@pytest.mark.parametrize("family", ["automotive_biw", "industrial_csg", "exotic_topology"])
def test_end_to_end_build_and_zero_trust_verify(tmp_path: Path, family: str) -> None:
    """对三大拓扑家族各执行一次端到端场景生成、零信任磁盘复核与 Loader 读取测试。"""
    cfg = SceneBuildConfig(
        scene_id=f"scene_test_{family}",
        split="train",
        seed=9001 + sum(ord(c) for c in family),
        difficulty="easy",
        topology_family=family,
        num_robots_range=(2, 3),
        num_paths_range=(8, 10),
        handoff_ratio_range=(0.20, 0.30),
        free_space_ratio_range=(0.25, 0.35),
        multi_mode_ratio=0.55,
        clearance_range=(0.05, 0.07),
        baffle_count_range=(1, 2),
        path_step_m=0.03,
        traj_dt_s=0.02,
        coacd_threshold=0.07,
        coacd_max_hulls=36,
        sdf_grid_resolution=56,
        max_retries=8,
    )
    ok, meta, msg = build_single_scene(cfg, tmp_path)
    assert ok and meta is not None, f"{family} 端到端构建失败: {msg}"

    scene_dir = tmp_path / "train" / cfg.scene_id
    ver = verify_scene_from_disk(scene_dir)
    assert ver.passed, f"{family} 独立终检失败: {ver.failure_reasons}"
    assert ver.workpiece_collisions == 0
    assert ver.inter_robot_collisions == 0
    assert ver.self_collisions == 0
    assert ver.path_coverage_ratio >= 0.9999
    assert ver.min_workpiece_clearance_m > 0.0

    # 验证通过 MP3DDataset Loader 正常读取
    idx_data = {"dataset_name": "unit_test", "scenes": [asdict(meta)]}
    (tmp_path / "dataset_index.json").write_text(json.dumps(idx_data), encoding="utf-8")
    ds = MP3DDataset(tmp_path, split="train")
    assert len(ds) == 1
    loaded = ds.load_scene(0, include_witness=True)
    assert len(loaded.robots) == meta.num_robots
    assert len(loaded.paths) == meta.num_paths
    assert len(loaded.build_kinematics()) == meta.num_robots
    assert loaded.build_workpiece_collider().num_hulls == meta.workpiece_num_convex_hulls
