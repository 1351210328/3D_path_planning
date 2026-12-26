"""
MP3D-Synth v6.0 端到端集成测试：
1. `.glb` 压缩网格无轴旋转、零偏差精确回环验证；
2. 2× 小模型友好路径预算分档校验（确保小型件不被强逼 >200 条！）；
3. 单场景完整生成 -> 分片存储 + SQLite WAL 写入 -> `MP3Dv6Dataset` 重载 -> 纯 CPU `coal` 零信任终检 PASS！
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import trimesh

from mp3d_v6.config import BackendConfig, ConstraintConfig, PathBudgetConfig, StorageConfig
from mp3d_v6.paths import compute_v6_path_budget
from mp3d_v6.pipeline import SceneTaskSpec, build_single_scene
from mp3d_v6.storage import MP3Dv6Dataset, ShardedDatasetStore, load_workpiece_mesh, save_workpiece_mesh, verify_scene_from_disk


def test_glb_roundtrip_preserves_exact_coordinates() -> None:
    tmp_dir = Path(".cache/tmp/pytest_v6_glb")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        mesh = trimesh.creation.box(extents=[4.2, 1.8, 1.4])
        mesh.apply_translation([0.35, -0.12, 1.15])
        rel = save_workpiece_mesh(mesh, tmp_dir, "glb")
        loaded = load_workpiece_mesh(tmp_dir, rel)
        assert len(loaded.faces) == len(mesh.faces)
        assert float(np.max(np.abs(loaded.bounds - mesh.bounds))) < 1e-4
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_small_model_budget_is_friendly_and_2x() -> None:
    cfg = PathBudgetConfig()
    rng = np.random.default_rng(7)
    # 紧凑小型件 L=2.7m -> 严格落在 [160, 200] / [42, 55] m
    b_small = compute_v6_path_budget(None, np.array([-1.35, -0.75, 0.5]), np.array([1.35, 0.75, 1.8]), cfg, rng)
    assert b_small["size_budget_tier"] == "compact"
    assert 160 <= b_small["min_num_paths"] and b_small["max_num_paths"] <= 200
    assert 42.0 <= b_small["min_total_length_m"] and b_small["len_range_m"][1] <= 55.0

    # 中型车 L=3.7m -> [200, 248] / [60, 80] m
    b_med = compute_v6_path_budget(None, np.array([-1.85, -0.88, 0.5]), np.array([1.85, 0.88, 1.9]), cfg, rng)
    assert b_med["size_budget_tier"] == "medium"
    assert b_med["num_range"] == (200, 248)

    # 全尺寸标准车 L=4.6m -> [212, 276] / [78, 99] m
    b_full = compute_v6_path_budget(None, np.array([-2.3, -0.92, 0.5]), np.array([2.3, 0.92, 1.9]), cfg, rng)
    assert b_full["size_budget_tier"] == "full_biw"
    assert b_full["num_range"] == (212, 276)

    # 大型车 L=5.4m -> [236, 304] / [91, 115] m
    b_lrg = compute_v6_path_budget(None, np.array([-2.7, -1.0, 0.5]), np.array([2.7, 1.0, 2.2]), cfg, rng)
    assert b_lrg["size_budget_tier"] == "large"
    assert b_lrg["num_range"] == (236, 304)


def test_topology_aware_budget_scales() -> None:
    cfg = PathBudgetConfig()
    rng = np.random.default_rng(11)
    # exotic_topology: 中型 L=3.7m -> num * 0.72, len * 0.68
    b_ex = compute_v6_path_budget(
        None, np.array([-1.85, -0.88, 0.5]), np.array([1.85, 0.88, 1.9]), cfg, rng,
        topology_family="exotic_topology",
    )
    assert b_ex["budget_family_scale"] == {"num": 0.72, "len": 0.68}
    assert b_ex["num_range"] == (round(200 * 0.72), round(248 * 0.72))
    assert b_ex["len_range_m"] == (round(60.0 * 0.68, 2), round(80.0 * 0.68, 2))

    # real_biw: 全尺寸 L=4.6m -> num 保持 1.0, len * 0.78
    b_real = compute_v6_path_budget(
        None, np.array([-2.3, -0.92, 0.5]), np.array([2.3, 0.92, 1.9]), cfg, rng,
        topology_family="automotive_biw", is_real_biw=True,
    )
    assert b_real["budget_family_scale"] == {"num": 1.0, "len": 0.78}
    assert b_real["num_range"] == (212, 276)
    assert b_real["len_range_m"] == (round(78.0 * 0.78, 2), round(99.0 * 0.78, 2))

    # 工业多腔体: 保持 1.0× 不变
    b_ind = compute_v6_path_budget(
        None, np.array([-1.35, -0.75, 0.5]), np.array([1.35, 0.75, 1.8]), cfg, rng,
        topology_family="industrial_csg",
    )
    assert b_ind["budget_family_scale"] == {"num": 1.0, "len": 1.0}
    assert b_ind["num_range"] == (160, 200)


def test_v6_e2e_single_compact_scene_build_and_strict_cpu_verify() -> None:
    tmp_root = Path(".cache/tmp/pytest_v6_e2e")
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        cfg = ConstraintConfig(
            backend=BackendConfig(mode="auto", warp_cache_dir=".cache/warp"),
            storage=StorageConfig(shard_size=1000, mesh_format="glb"),
            max_retries=4,
        )
        store = ShardedDatasetStore(tmp_root, cfg.storage)
        task = SceneTaskSpec(
            scene_id="scene_00000", split="train", scene_idx=0, seed=60009,
            topology_family="industrial_csg", topology_subtype="flanged_pressure_hull",
            size_tier="small", num_robots_range=(2, 3),
        )
        meta = build_single_scene(task, store, cfg, verbose=True)
        assert meta is not None, "端到端小型场景构建必须成功"
        assert meta.size_tier == "compact"
        assert meta.num_paths >= 160, f"紧凑小件条数={meta.num_paths} < 160"
        assert store.has_passed_scene("scene_00000")

        ds = MP3Dv6Dataset(tmp_root, split="train", include_witness=True)
        assert len(ds) == 1
        sc = ds[0]
        ver_cpu = verify_scene_from_disk(sc.scene_dir, cfg=cfg, strict_cpu_only=True)
        assert ver_cpu.passed, f"纯 CPU coal 黄金基准复核失败: {ver_cpu.failure_reasons}"
        assert ver_cpu.workpiece_collisions == 0
        assert ver_cpu.self_collisions == 0
        assert ver_cpu.path_coverage_ratio >= 0.9999
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
