#!/usr/bin/env python3
"""
MP3D-Synth v6.0 GPU（NVIDIA Warp）vs CPU（Pinocchio + coal）分阶段实测基准测试脚本。

在紧凑小车（real_ccsa_yaris_hatchback）、标准轿车（sedan_biw）与大型越野/奇异体
（swiss_cavern）三档真实体量上，以 2× 翻倍路径密度实测各阶段耗时、显存占用与 10,000 场景预计工期（ETA）。
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from mp3d_v6.backends import create_backend
from mp3d_v6.backends.cpu_coal import WorkpieceCoalCollider
from mp3d_v6.config import BackendConfig, ConstraintConfig
from mp3d_v6.geometry import generate_workpiece, is_real_biw_subtype, sample_guide_workspace
from mp3d_v6.paths import generate_candidate_paths
from mp3d_v6.pipeline import detect_available_gpus
from mp3d_v6.planning import solve_witness_plan
from mp3d_v6.robot import RobotKinematics, compute_adaptive_robot_count, generate_robot_layout
from mp3d_v6.storage import ShardedDatasetStore, verify_scene_from_disk


def _query_gpu_mem_mb(gpu_idx: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def _run_one_mode(family: str, subtype: str, size_tier: str, seed: int, mode: str, gpu_dev: str, tmp_root: Path) -> Dict:
    rng = np.random.default_rng(seed)
    cfg = ConstraintConfig(backend=BackendConfig(mode=mode, gpu_device=gpu_dev))
    t0 = time.perf_counter()

    guide = sample_guide_workspace(family, rng, forced_subtype=subtype, size_tier=size_tier)
    wp_res = generate_workpiece(guide, cfg, rng)
    t_wp = time.perf_counter() - t0
    print(f"    [{subtype}|{mode}] wp={t_wp:.1f}s (F={len(wp_res.mesh.faces)})", flush=True)

    t1 = time.perf_counter()
    is_real = is_real_biw_subtype(wp_res.guide.topology_subtype)
    wp_col = WorkpieceCoalCollider.from_trimesh(wp_res.mesh)
    backend = create_backend(wp_res.mesh, cfg.backend)
    n_rob = compute_adaptive_robot_count(wp_res.guide.half_extents, (2, 6), rng, portals=wp_res.portals)
    _, robots = generate_robot_layout(
        num_robots=n_rob,
        workspace_half_extents=wp_res.guide.half_extents,
        workspace_center_z=wp_res.guide.center_z,
        rng=rng,
        wp_collider=wp_col,
        portals=wp_res.portals,
        topology_family=wp_res.guide.topology_family,
        layout_cfg=cfg.layout,
        tip_cfg=cfg.tool_tip,
    )
    kins = [RobotKinematics(r) for r in robots]
    t_lay = time.perf_counter() - t1
    print(f"    [{subtype}|{mode}] layout={t_lay:.1f}s (R={len(robots)})", flush=True)

    t2 = time.perf_counter()
    cands, pool_info = generate_candidate_paths(
        wp_res.guide, wp_res.mesh, robots, wp_res.portals, wp_res.corner_zones, backend, cfg, rng, is_real_biw=is_real
    )
    t_path = time.perf_counter() - t2
    print(f"    [{subtype}|{mode}] paths={t_path:.1f}s (cands={len(cands)}, budget={pool_info['budget']['target_num_paths']})", flush=True)

    t3 = time.perf_counter()
    plan_res = solve_witness_plan(
        kins, cands, pool_info, wp_res.portals, wp_col, backend, cfg, rng,
        wp_res.mesh.bounds[0], wp_res.mesh.bounds[1], is_real_biw=is_real,
    )
    t_plan = time.perf_counter() - t3
    print(f"    [{subtype}|{mode}] plan={t_plan:.1f}s (P={len(plan_res.paths) if plan_res else 0})", flush=True)

    t4 = time.perf_counter()
    store = ShardedDatasetStore(tmp_root / f"{subtype}_{mode}")
    _, _, sdir = store.scene_abs_dir("train", "bench_00000", 0)
    from mp3d_v6.core.schema import SceneMetadata
    dummy_meta = SceneMetadata(
        scene_id="bench_00000", split="train", shard_id="shard_000", seed=seed, difficulty="hard",
        topology_family=family, topology_subtype=subtype, size_tier=str(pool_info["budget"]["size_budget_tier"]),
        layout_type="bench", num_robots=len(robots), num_portals=len(wp_res.portals),
        num_paths=(len(plan_res.paths) if plan_res else 0), num_interior_paths=0, num_handoff_paths=0,
        num_multi_arm_reachable_paths=0,
        total_path_length_m=(float(sum(p.meta.total_length_m for p in plan_res.paths)) if plan_res else 0.0),
        workpiece_bbox_min=wp_res.mesh.bounds[0].tolist(), workpiece_bbox_max=wp_res.mesh.bounds[1].tolist(),
        workpiece_extents_m=(wp_res.mesh.bounds[1] - wp_res.mesh.bounds[0]).tolist(),
        workpiece_num_vertices=len(wp_res.mesh.vertices), workpiece_num_faces=len(wp_res.mesh.faces),
        workpiece_mesh_relpath="workpiece.glb", witness_makespan_s=(plan_res.makespan_s if plan_res else 0.0),
        avg_j123_work_range_rad=0.0, inter_robot_conflict_frames=0, num_cross_body_paths=0,
        num_corner_paths=0, num_narrow_corridor_paths=0, num_simple_paths=0,
        avg_corridor_survival_rate=1.0, avg_path_surface_dist_mm=0.0, min_robot_base_dist_m=0.0,
        min_same_side_overlap_m=0.0, x_balance_neg_ratio=0.5, y_balance_neg_ratio=0.5,
        per_robot_seg_counts={}, max_shell_opening_m=0.0, shell_open_area_ratio=0.0,
        backend_used=backend.name,
    )
    ver_ok = False
    if plan_res is not None and plan_res.paths:
        store.save_scene(
            sdir, wp_res.mesh, robots, wp_res.portals, plan_res.paths,
            plan_res.timestamps, plan_res.joint_trajectories, plan_res.assignments,
            plan_res.makespan_s, dummy_meta,
        )
        ver = verify_scene_from_disk(sdir, cfg=cfg, backend_mode=mode)
        ver_ok = bool(ver.passed)
    t_ver = time.perf_counter() - t4
    print(f"    [{subtype}|{mode}] verify={t_ver:.1f}s (ok={ver_ok})", flush=True)

    total = t_wp + t_lay + t_path + t_plan + t_ver
    return {
        "subtype": subtype,
        "size_tier": dummy_meta.size_tier,
        "mode": mode,
        "backend": backend.name,
        "num_robots": len(robots),
        "num_paths": dummy_meta.num_paths,
        "total_len_m": round(dummy_meta.total_path_length_m, 2),
        "workpiece_s": round(t_wp, 2),
        "layout_s": round(t_lay, 2),
        "paths_s": round(t_path, 2),
        "planning_s": round(t_plan, 2),
        "verify_s": round(t_ver, 2),
        "total_s": round(total, 2),
        "verify_passed": ver_ok,
    }


def main() -> None:
    gpus = detect_available_gpus(min_free_mb=1800)
    gpu_idx = gpus[0][0] if gpus else 0
    gpu_dev = f"cuda:{gpu_idx}"
    tmp_root = Path(".cache/tmp/v6_bench")
    tmp_root.mkdir(parents=True, exist_ok=True)
    cases = [
        ("industrial_csg", "flanged_pressure_hull", "small", 60101),
        ("automotive_biw", "sedan_biw", "medium", 60102),
        ("exotic_topology", "swiss_cavern", "medium", 60103),
    ]
    mem_before = _query_gpu_mem_mb(gpu_idx)
    report: List[Dict] = []

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-cpu", action="store_true", help="对全部 3 档场景均执行慢速纯 CPU 对比")
    args = parser.parse_args()

    print(f"[BenchmarkV6] 使用 GPU={gpu_dev} (显存基线={mem_before} MB) 对比 gpu_warp vs cpu_coal (2× 路径)", flush=True)
    out_p = Path(".cache/tmp/v6_benchmark_report.json")
    gpu_rows: List[Dict] = []
    for fam, sub, tier, seed in cases:
        r_gpu = _run_one_mode(fam, sub, tier, seed, "gpu_warp", gpu_dev, tmp_root)
        gpu_rows.append(r_gpu)
        out_p.write_text(json.dumps({"gpu_device": gpu_dev, "gpu_only_progress": gpu_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    cpu_targets = cases if args.full_cpu else cases[:1]
    for (fam, sub, tier, seed), r_gpu in zip(cpu_targets, gpu_rows):
        r_cpu = _run_one_mode(fam, sub, tier, seed, "cpu_coal", "cpu", tmp_root)
        spd = r_cpu["total_s"] / max(0.01, r_gpu["total_s"])
        print(
            f"  [{sub} | {r_gpu['size_tier']}] "
            f"GPU: {r_gpu['total_s']:.1f}s (P={r_gpu['num_paths']},L={r_gpu['total_len_m']}m, path={r_gpu['paths_s']}s, plan={r_gpu['planning_s']}s, ver={r_gpu['verify_s']}s, ok={r_gpu['verify_passed']}) | "
            f"CPU: {r_cpu['total_s']:.1f}s (path={r_cpu['paths_s']}s, plan={r_cpu['planning_s']}s, ver={r_cpu['verify_s']}s) | "
            f"Speedup={spd:.2f}×",
            flush=True,
        )
        report.append({"gpu": r_gpu, "cpu": r_cpu, "speedup": round(spd, 2)})
        out_p.write_text(json.dumps({"gpu_device": gpu_dev, "gpu_cases": gpu_rows, "cpu_compared": report}, indent=2, ensure_ascii=False), encoding="utf-8")

    mem_after = _query_gpu_mem_mb(gpu_idx)
    avg_gpu_s = float(np.mean([x["total_s"] for x in gpu_rows]))
    avg_cpu_s = float(np.mean([x["cpu"]["total_s"] for x in report]))
    paired_gpu_s = float(np.mean([x["gpu"]["total_s"] for x in report]))
    eta_8w_h = (10000.0 * avg_gpu_s) / (8.0 * 3600.0)
    eta_12w_h = (10000.0 * avg_gpu_s) / (12.0 * 3600.0)
    summary = {
        "gpu_device": gpu_dev,
        "vram_delta_mb": max(0, mem_after - mem_before) if (mem_before >= 0 and mem_after >= 0) else -1,
        "avg_gpu_scene_s": round(avg_gpu_s, 2),
        "paired_gpu_scene_s": round(paired_gpu_s, 2),
        "paired_cpu_scene_s": round(avg_cpu_s, 2),
        "paired_speedup": round(avg_cpu_s / max(0.01, paired_gpu_s), 2),
        "eta_10k_8workers_hours": round(eta_8w_h, 2),
        "eta_10k_12workers_hours": round(eta_12w_h, 2),
        "gpu_cases": gpu_rows,
        "cases": report,
    }
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[BenchmarkV6] 汇总报告已保存 -> {out_p}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
