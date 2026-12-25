"""
多进程并行数据集批量构建器（Multi-Process Parallel Dataset Builder）。

特性：
- 按 YAML 配置精确分配 train/val/test、三大拓扑家族与 Easy/Medium/Hard 三级难度；
- 支持断点续跑（已存在且通过 metadata.verification.passed 的场景自动跳过）；
- 充分利用多核服务器并设置单进程单线程 BLAS 避免线程争抢；
- 自动输出全局 dataset_index.json 与完整汇总统计。
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

from ..paths.guide_manifolds import FAMILY_SUBTYPES
from ..schema import SceneMetadata, load_scene_metadata
from .scene_builder import SceneBuildConfig, build_single_scene


def _allocate_counts(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    """按比例精确分配整数配额，保证总和严格等于 total。"""
    keys = list(weights.keys())
    raw = np.array([weights[k] for k in keys], dtype=np.float64)
    raw /= np.sum(raw)
    exact = raw * total
    floors = np.floor(exact).astype(int)
    rem = total - int(np.sum(floors))
    order = np.argsort(-(exact - floors))
    for i in range(rem):
        floors[order[i]] += 1
    return {keys[i]: int(floors[i]) for i in range(len(keys))}


def build_task_list(cfg_dict: Dict[str, Any]) -> List[SceneBuildConfig]:
    """根据 YAML 配置生成确定性的全部场景构建任务清单（按拓扑×难度均衡交叉排布）。"""
    base_seed = int(cfg_dict["base_seed"])
    splits: Dict[str, int] = cfg_dict["splits"]
    fam_weights: Dict[str, float] = cfg_dict["topology_families"]
    diff_cfgs: Dict[str, Dict[str, Any]] = cfg_dict["difficulties"]
    diff_weights = {k: float(v["ratio"]) for k, v in diff_cfgs.items()}

    tasks: List[SceneBuildConfig] = []
    global_idx = 0

    # 支持显式指定原型展示清单（如 v4_prototype_12.yaml 精准指定 4 真实白车身 + 2 程序化白车身 + 3 工业 + 3 奇异）
    explicit_list = cfg_dict.get("explicit_scenes")
    if explicit_list:
        dc_default = diff_cfgs.get("hard") or next(iter(diff_cfgs.values()))
        for idx, item in enumerate(explicit_list):
            split_name = str(item.get("split", "train"))
            fam_name = str(item["topology_family"])
            subtype_name = str(item["topology_subtype"])
            dc = diff_cfgs.get(str(item.get("difficulty", "hard")), dc_default)
            nr = item.get("num_robots", dc["num_robots"])
            np_rng = item.get("num_paths", dc["num_paths"])
            scene_id = str(item.get("scene_id", f"scene_{idx:05d}"))
            tasks.append(
                SceneBuildConfig(
                    scene_id=scene_id,
                    split=split_name,
                    seed=int(item.get("seed", base_seed + idx * 37)),
                    difficulty=str(item.get("difficulty", "hard")),
                    topology_family=fam_name,
                    topology_subtype=subtype_name,
                    size_tier=(str(item["size_tier"]) if item.get("size_tier") else None),
                    num_robots_range=(int(nr[0]), int(nr[1])),
                    num_paths_range=(int(np_rng[0]), int(np_rng[1])),
                    handoff_ratio_range=(float(dc["handoff_path_ratio"][0]), float(dc["handoff_path_ratio"][1])),
                    free_space_ratio_range=(float(dc["free_space_path_ratio"][0]), float(dc["free_space_path_ratio"][1])),
                    multi_mode_ratio=float(dc["multi_mode_ratio"]),
                    clearance_range=(float(dc["clearance_m"][0]), float(dc["clearance_m"][1])),
                    baffle_count_range=(int(dc["baffle_count"][0]), int(dc["baffle_count"][1])),
                    path_step_m=float(cfg_dict.get("path_step_m", 0.036)),
                    traj_dt_s=float(cfg_dict.get("traj_dt_s", 0.035)),
                    coacd_threshold=float(cfg_dict.get("coacd_threshold", 0.068)),
                    coacd_max_hulls=int(cfg_dict.get("coacd_max_hulls", 64)),
                    sdf_grid_resolution=int(cfg_dict.get("sdf_grid_resolution", 84)),
                    max_interior_j123_span_rad=float(
                        dc.get("max_interior_j123_span_rad", cfg_dict.get("max_interior_j123_span_rad", 0.75))
                    ),
                    real_robot_ratio=float(cfg_dict.get("real_robot_ratio", 0.74)),
                    min_required_paths=int(item.get("min_required_paths", cfg_dict.get("min_required_paths", 100))),
                    enable_v5_micro_details=bool(item.get("enable_v5_micro_details", cfg_dict.get("enable_v5_micro_details", True))),
                    detail_strength=float(item.get("detail_strength", cfg_dict.get("detail_strength", 1.0))),
                    max_retries=int(cfg_dict.get("max_retries_per_scene", 8)),
                )
            )
        return tasks

    for split_name, split_count in splits.items():
        if split_count <= 0:
            continue
        # 交叉配额表：先分难度，再在每个难度内按比例分拓扑家族，并轮询均衡分配全部 12 种子类型
        diff_counts = _allocate_counts(split_count, diff_weights)
        fam_subtype_cursor: Dict[str, int] = {k: 0 for k in FAMILY_SUBTYPES}
        combos: List[Tuple[str, str, str]] = []
        for diff_name, d_cnt in diff_counts.items():
            fam_counts = _allocate_counts(d_cnt, fam_weights)
            for fam_name, f_cnt in fam_counts.items():
                subtypes = FAMILY_SUBTYPES[fam_name]
                for _ in range(f_cnt):
                    st = subtypes[fam_subtype_cursor[fam_name] % len(subtypes)]
                    fam_subtype_cursor[fam_name] += 1
                    combos.append((diff_name, fam_name, st))

        rng = np.random.default_rng(base_seed + sum(ord(c) for c in split_name))
        rng.shuffle(combos)

        for local_i, (diff_name, fam_name, subtype_name) in enumerate(combos):
            dc = diff_cfgs[diff_name]
            scene_id = f"scene_{global_idx:05d}"
            tasks.append(
                SceneBuildConfig(
                    scene_id=scene_id,
                    split=split_name,
                    seed=base_seed + global_idx * 37 + local_i,
                    difficulty=diff_name,
                    topology_family=fam_name,
                    topology_subtype=subtype_name,
                    num_robots_range=(int(dc["num_robots"][0]), int(dc["num_robots"][1])),
                    num_paths_range=(int(dc["num_paths"][0]), int(dc["num_paths"][1])),
                    handoff_ratio_range=(float(dc["handoff_path_ratio"][0]), float(dc["handoff_path_ratio"][1])),
                    free_space_ratio_range=(float(dc["free_space_path_ratio"][0]), float(dc["free_space_path_ratio"][1])),
                    multi_mode_ratio=float(dc["multi_mode_ratio"]),
                    clearance_range=(float(dc["clearance_m"][0]), float(dc["clearance_m"][1])),
                    baffle_count_range=(int(dc["baffle_count"][0]), int(dc["baffle_count"][1])),
                    path_step_m=float(cfg_dict.get("path_step_m", 0.025)),
                    traj_dt_s=float(cfg_dict.get("traj_dt_s", 0.02)),
                    coacd_threshold=float(cfg_dict.get("coacd_threshold", 0.055)),
                    coacd_max_hulls=int(cfg_dict.get("coacd_max_hulls", 80)),
                    sdf_grid_resolution=int(cfg_dict.get("sdf_grid_resolution", 84)),
                    max_interior_j123_span_rad=float(
                        dc.get("max_interior_j123_span_rad", cfg_dict.get("max_interior_j123_span_rad", 0.75))
                    ),
                    real_robot_ratio=float(cfg_dict.get("real_robot_ratio", 0.74)),
                    min_required_paths=int(cfg_dict.get("min_required_paths", 100)),
                    enable_v5_micro_details=bool(cfg_dict.get("enable_v5_micro_details", True)),
                    detail_strength=float(cfg_dict.get("detail_strength", 1.0)),
                    max_retries=int(cfg_dict.get("max_retries_per_scene", 8)),
                )
            )
            global_idx += 1

    return tasks


def _worker_build(args: Tuple[SceneBuildConfig, str]) -> Tuple[str, bool, Dict[str, Any] | None, str]:
    """子进程入口函数（隔离单线程 BLAS 防线程过载）。"""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg, out_dir_str = args
    out_dir = Path(out_dir_str)
    scene_dir = out_dir / cfg.split / cfg.scene_id

    # 支持断点续跑：若已完成且通过零信任校验则直接复用
    meta_file = scene_dir / "metadata.json"
    if meta_file.exists():
        try:
            existing = load_scene_metadata(scene_dir)
            if existing.verification is not None and existing.verification.passed:
                return cfg.scene_id, True, asdict(existing), "cached"
        except Exception:
            pass

    ok, meta, msg = build_single_scene(cfg, out_dir)
    return cfg.scene_id, ok, (asdict(meta) if meta is not None else None), msg


def run_batch_generation(
    config_path: Path,
    override_workers: int | None = None,
    override_output_dir: str | None = None,
) -> Dict[str, Any]:
    """执行 YAML 指定的整套数据集多进程构建并写入 dataset_index.json。"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    out_dir = Path(override_output_dir or cfg_dict["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(override_workers or cfg_dict.get("workers", 16))
    tasks = build_task_list(cfg_dict)
    total = len(tasks)

    t0 = time.time()
    print(f"[MP3D] 开始构建数据集 `{cfg_dict['dataset_name']}`: 共 {total} 个场景, workers={workers}")

    succeeded_map: Dict[str, Dict[str, Any]] = {}
    failed_tasks: List[SceneBuildConfig] = list(tasks)
    final_failures: List[Tuple[str, str]] = []

    for round_idx in range(4):
        if not failed_tasks:
            break
        if round_idx > 0:
            print(f"[MP3D] 启动第 {round_idx} 轮自动补跑: 待补 {len(failed_tasks)} 个场景", flush=True)
            for t in failed_tasks:
                t.seed = int(t.seed + 100003 * round_idx)

        work_items = [(t, str(out_dir)) for t in failed_tasks]
        round_total = len(work_items)
        next_failed: List[SceneBuildConfig] = []
        task_by_id = {t.scene_id: t for t in failed_tasks}
        final_failures = []

        if workers <= 1:
            for idx, item in enumerate(work_items, 1):
                sid, ok, meta_d, msg = _worker_build(item)
                if ok and meta_d is not None:
                    succeeded_map[sid] = meta_d
                else:
                    next_failed.append(task_by_id[sid])
                    final_failures.append((sid, msg))
                if idx % 5 == 0 or idx == round_total:
                    print(
                        f"[MP3D] R{round_idx} 进度 {idx}/{round_total} | 累计成功={len(succeeded_map)}/{total} | 耗时={time.time()-t0:.1f}s",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(max_workers=min(workers, round_total)) as ex:
                futs = [ex.submit(_worker_build, item) for item in work_items]
                done = 0
                step_log = max(1, min(30, round_total // 10))
                for fut in as_completed(futs):
                    sid, ok, meta_d, msg = fut.result()
                    done += 1
                    if ok and meta_d is not None:
                        succeeded_map[sid] = meta_d
                    else:
                        next_failed.append(task_by_id[sid])
                        final_failures.append((sid, msg))
                    if done % step_log == 0 or done == round_total:
                        print(
                            f"[MP3D] R{round_idx} 进度 {done}/{round_total} | 累计成功={len(succeeded_map)}/{total} | 耗时={time.time()-t0:.1f}s",
                            flush=True,
                        )
        failed_tasks = next_failed

    succeeded = sorted(succeeded_map.values(), key=lambda d: d["scene_id"])
    failed = final_failures
    elapsed = time.time() - t0

    # 汇总全局索引与统计
    index_data = {
        "dataset_name": cfg_dict["dataset_name"],
        "total_requested": total,
        "total_succeeded": len(succeeded),
        "total_failed": len(failed),
        "generation_seconds": round(elapsed, 2),
        "splits": {
            sp: [d["scene_id"] for d in succeeded if d["split"] == sp]
            for sp in ("train", "val", "test")
        },
        "scenes": succeeded,
        "failures": [{"scene_id": sid, "reason": msg} for sid, msg in failed],
    }
    with open(out_dir / "dataset_index.json", "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)

    print(
        f"[MP3D] 构建完成: {len(succeeded)}/{total} 成功, 失败 {len(failed)}, 总耗时 {elapsed:.1f}s -> {out_dir}"
    )
    return index_data
