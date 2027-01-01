"""
MP3D-Synth v6.0 多 GPU 并发 / CPU 自适应回落批量数据集生成调度器（Batch Runner）。

核心能力：
1. 自动探测 `nvidia-smi` 各张 GPU 剩余显存（按空闲显存降序动态分发 Worker，绝不写死 `cuda:0`！）；
2. 单 Warp Worker 仅占 ~450–650 MB 显存，共享服务器也能稳健多卡并行；
3. 支持 SQLite WAL 断点续跑（`resume=True` 自动跳过已完成且 `passed=1` 的场景）。
"""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from ..config.constraints import (
    BackendConfig,
    ConstraintConfig,
    LayoutConfig,
    PathBudgetConfig,
    StandoffConfig,
    StorageConfig,
    ToolTipConfig,
)
from ..storage import ShardedDatasetStore
from .scene_builder import SceneTaskSpec, build_single_scene


def detect_available_gpus(min_free_mb: int = 2048) -> List[Tuple[int, int]]:
    """查询 `nvidia-smi` 返回空闲显存 >= `min_free_mb` 的 `(gpu_index, free_mb)` 列表（优先空闲算力卡，其次按显存降序）。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL,
        )
        rows: List[Tuple[int, int, int]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                idx, free_mb, util = int(parts[0]), int(parts[1]), int(parts[2])
                if free_mb >= min_free_mb:
                    rows.append((idx, free_mb, util))
        rows.sort(key=lambda t: (1 if t[2] >= 50 else 0, t[2] // 25, -t[1]))
        return [(idx, free_mb) for idx, free_mb, _ in rows]
    except Exception:
        return []


def load_config_and_tasks(
    config_path: Path | str,
    backend_override: Optional[str] = None,
) -> Tuple[ConstraintConfig, Path, List[SceneTaskSpec], int]:
    """解析 v6.0 YAML 配置文件并展开为标准 `ConstraintConfig` 与 `SceneTaskSpec` 任务列表。"""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(raw.get("output_dir", "datasets/mp3d_v6"))
    base_seed = int(raw.get("base_seed", 202660))
    workers = int(raw.get("workers", 4))

    pb_raw = raw.get("path_budget") or {}
    path_budget = PathBudgetConfig(
        scale_multiplier=float(pb_raw.get("scale_multiplier", 2.0)),
        compact_num_range=tuple(pb_raw.get("compact_num_range", [160, 200])),
        compact_len_range_m=tuple(pb_raw.get("compact_len_range_m", [42.0, 55.0])),
        medium_num_range=tuple(pb_raw.get("medium_num_range", [200, 248])),
        medium_len_range_m=tuple(pb_raw.get("medium_len_range_m", [60.0, 80.0])),
        full_biw_num_range=tuple(pb_raw.get("full_biw_num_range", [212, 276])),
        full_biw_len_range_m=tuple(pb_raw.get("full_biw_len_range_m", [78.0, 99.0])),
        large_num_range=tuple(pb_raw.get("large_num_range", [236, 304])),
        large_len_range_m=tuple(pb_raw.get("large_len_range_m", [91.0, 115.0])),
        min_interior_ratio=float(pb_raw.get("min_interior_ratio", 0.72)),
        max_simple_ratio=float(pb_raw.get("max_simple_ratio", 0.14)),
        min_half_balance_ratio=float(pb_raw.get("min_half_balance_ratio", 0.24)),
        min_segs_per_robot=int(pb_raw.get("min_segs_per_robot", 2)),
        min_len_per_robot_m=float(pb_raw.get("min_len_per_robot_m", 0.25)),
        mandatory_panel_seam_cap_ratio=float(pb_raw.get("mandatory_panel_seam_cap_ratio", 0.22)),
        exotic_num_scale=float(pb_raw.get("exotic_num_scale", 0.72)),
        exotic_len_scale=float(pb_raw.get("exotic_len_scale", 0.68)),
        real_biw_len_scale=float(pb_raw.get("real_biw_len_scale", 0.78)),
    )
    be_raw = raw.get("backend") or {}
    backend_cfg = BackendConfig(
        mode=str(backend_override or be_raw.get("mode", "auto")),
        gpu_device=str(be_raw.get("gpu_device", "cuda:0")),
        warp_cache_dir=str(be_raw.get("warp_cache_dir", ".cache/warp")),
        max_ik_batch=int(be_raw.get("max_ik_batch", 2048)),
        verify_near_band_m=float(be_raw.get("verify_near_band_m", 0.012)),
    )
    st_raw = raw.get("storage") or {}
    storage_cfg = StorageConfig(
        shard_size=int(st_raw.get("shard_size", 1000)),
        mesh_format=str(st_raw.get("mesh_format", "glb")),
        sqlite_index_name=str(st_raw.get("sqlite_index_name", "manifest.sqlite")),
        export_path_step_m=float(st_raw.get("export_path_step_m", 0.005)),
        save_path_splines=bool(st_raw.get("save_path_splines", True)),
    )
    cfg = ConstraintConfig(
        schema_version="6.0",
        standoff=StandoffConfig(),
        tool_tip=ToolTipConfig(),
        path_budget=path_budget,
        layout=LayoutConfig(real_robot_ratio=float(raw.get("real_robot_ratio", 0.75))),
        backend=backend_cfg,
        storage=storage_cfg,
        traj_dt_s=float(raw.get("traj_dt_s", 0.035)),
        max_interior_j123_span_rad=float(raw.get("max_interior_j123_span_rad", 0.80)),
        sdf_grid_resolution=int(raw.get("sdf_grid_resolution", 84)),
        enable_micro_details=bool(raw.get("enable_micro_details", True)),
        detail_strength=float(raw.get("detail_strength", 1.0)),
        max_retries=int(raw.get("max_retries_per_scene", 8)),
    )

    tasks: List[SceneTaskSpec] = []
    explicit = raw.get("explicit_scenes")
    if explicit:
        for idx, item in enumerate(explicit):
            tasks.append(
                SceneTaskSpec(
                    scene_id=str(item["scene_id"]),
                    split=str(item.get("split", "train")),
                    scene_idx=idx,
                    seed=int(item.get("seed", base_seed + idx * 101)),
                    topology_family=str(item["topology_family"]),
                    topology_subtype=item.get("topology_subtype"),
                    size_tier=item.get("size_tier"),
                    num_robots_range=tuple(item.get("num_robots", [2, 6])),
                )
            )
    else:
        rng = np.random.default_rng(base_seed)
        fam_dict = raw.get("topology_families") or {"automotive_biw": 0.55, "industrial_csg": 0.25, "exotic_topology": 0.20}
        fams = list(fam_dict.keys())
        f_probs = np.array([float(fam_dict[k]) for k in fams], dtype=np.float64); f_probs /= f_probs.sum()
        splits = raw.get("splits") or {"train": 100}
        global_idx = 0
        for split_name, count in splits.items():
            for _ in range(int(count)):
                fam = fams[int(rng.choice(len(fams), p=f_probs))]
                tasks.append(
                    SceneTaskSpec(
                        scene_id=f"scene_{global_idx:05d}",
                        split=str(split_name),
                        scene_idx=global_idx,
                        seed=int(base_seed + global_idx * 101),
                        topology_family=fam,
                        num_robots_range=(2, 6),
                    )
                )
                global_idx += 1

    return cfg, out_dir, tasks, workers


def _worker_exec(args: Tuple[SceneTaskSpec, str, ConstraintConfig, str]) -> Optional[Dict[str, Any]]:
    task, root_dir, cfg, gpu_dev = args
    cfg.backend.gpu_device = gpu_dev
    store = ShardedDatasetStore(root_dir, cfg.storage)
    meta = build_single_scene(task, store, cfg, verbose=True)
    if meta is None:
        return None
    return {
        "scene_id": meta.scene_id,
        "subtype": meta.topology_subtype,
        "size_tier": meta.size_tier,
        "num_robots": meta.num_robots,
        "num_paths": meta.num_paths,
        "total_len_m": meta.total_path_length_m,
        "avg_surf_mm": meta.avg_path_surface_dist_mm,
        "elapsed_s": meta.build_elapsed_s,
        "backend": meta.backend_used,
    }


def run_batch_generation(
    config_path: Path | str,
    resume: bool = True,
    backend_override: Optional[str] = None,
    workers_override: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg, out_dir, all_tasks, cfg_workers = load_config_and_tasks(config_path, backend_override=backend_override)
    store = ShardedDatasetStore(out_dir, cfg.storage)

    pending = [t for t in all_tasks if (not resume) or (not store.has_passed_scene(t.scene_id))]
    gpus = detect_available_gpus(min_free_mb=1500) if cfg.backend.mode != "cpu_coal" else []
    n_workers = max(1, int(workers_override or cfg_workers))
    n_workers = min(n_workers, max(1, len(pending)))

    if gpus:
        # 每卡按空闲显存安全分配最多 5 个并发 Warp 槽位（单 Worker 仅占 ~500 MB 显存，按空闲显存加权分发）
        gpu_slots: List[str] = []
        for g_idx, free_mb in gpus:
            cap = max(1, min(5, free_mb // 1500))
            gpu_slots.extend([f"cuda:{g_idx}"] * cap)
        assigned_devs = [gpu_slots[i % len(gpu_slots)] for i in range(len(pending))]
        print(
            f"[MP3D-v6] 待生成 {len(pending)}/{len(all_tasks)} 场景 | workers={n_workers} | "
            f"检测到 GPU={[(f'cuda:{g}', f'{m}MB') for g, m in gpus]} | backend={cfg.backend.mode}",
            flush=True,
        )
    else:
        assigned_devs = ["cpu"] * len(pending)
        if cfg.backend.mode == "auto":
            cfg.backend.mode = "cpu_coal"
        print(
            f"[MP3D-v6] 待生成 {len(pending)}/{len(all_tasks)} 场景 | workers={n_workers} | 使用纯 CPU coal 后端",
            flush=True,
        )

    results: List[Optional[Dict[str, Any]]] = []
    if pending:
        jobs = [(task, str(out_dir), cfg, dev) for task, dev in zip(pending, assigned_devs)]
        if n_workers <= 1 or len(jobs) == 1:
            for jb in jobs:
                results.append(_worker_exec(jb))
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                for res in pool.imap_unordered(_worker_exec, jobs):
                    results.append(res)

    idx_path = store.export_json_index()
    ok_rows = [r for r in results if r is not None]
    elapsed = time.perf_counter() - t0
    all_passed = sum(1 for r in store.list_scenes(passed_only=True))
    summary = {
        "output_dir": str(out_dir),
        "index_path": str(idx_path),
        "total_requested": len(all_tasks),
        "newly_generated": len(ok_rows),
        "total_passed_in_db": all_passed,
        "failed_this_run": len(pending) - len(ok_rows),
        "wall_elapsed_s": round(elapsed, 2),
    }
    print(f"[MP3D-v6] 批量生成完成: {summary}", flush=True)
    return summary
