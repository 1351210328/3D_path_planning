#!/usr/bin/env python3
"""独立零信任全量数据集校验与 v2 全高难质量统计审计脚本。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

_SELF_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SELF_SRC not in sys.path:
    sys.path.insert(0, _SELF_SRC)

import numpy as np

from mp3d_dataset.pipeline.verifier import verify_scene_from_disk
from mp3d_dataset.schema import load_scene_metadata


def _verify_one(scene_dir_str: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sdir = Path(scene_dir_str)
    meta = load_scene_metadata(sdir)
    ver = verify_scene_from_disk(sdir)
    return meta.scene_id, asdict(meta), asdict(ver)


def _summarize_group(sub: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
    """汇总一组场景的 v2 核心几何、穿洞与协同挑战连续指标。"""
    extents = np.array([m.get("workpiece_extents_m", [0.0, 0.0, 0.0]) for m, _ in sub], dtype=np.float64)
    inter_conflicts = [int(v.get("inter_robot_collisions", 0)) for _, v in sub]
    return {
        "count": len(sub),
        "pass_rate": float(np.mean([1.0 if v["passed"] else 0.0 for _, v in sub])),
        "avg_robots": float(np.mean([m["num_robots"] for m, _ in sub])),
        "max_robots": int(np.max([m["num_robots"] for m, _ in sub])),
        "avg_portals": float(np.mean([m.get("num_portals", 0) for m, _ in sub])),
        "avg_paths": float(np.mean([m["num_paths"] for m, _ in sub])),
        "avg_total_path_length_m": float(np.mean([m.get("total_path_length_m", 0.0) for m, _ in sub])),
        "avg_long_backbone_paths": float(np.mean([m.get("num_long_backbone_paths", 0) for m, _ in sub])),
        "avg_interior_l4_pct": float(np.mean([v.get("interior_l4_ratio", 0.0) * 100.0 for _, v in sub])),
        "avg_interior_l3_pct": float(np.mean([v.get("interior_l3_ratio", 0.0) * 100.0 for _, v in sub])),
        "avg_long_backbone_len_pct": float(np.mean([v.get("long_backbone_length_ratio", 0.0) * 100.0 for _, v in sub])),
        "avg_non_straight_len_pct": float(np.mean([v.get("non_straight_length_ratio", 0.0) * 100.0 for _, v in sub])),
        "avg_crease_seam_pct": float(np.mean([v.get("crease_seam_ratio", 0.0) * 100.0 for _, v in sub])),
        "avg_interior_paths": float(np.mean([m.get("num_interior_paths", 0) for m, _ in sub])),
        "avg_cross_body_paths": float(np.mean([m.get("num_cross_body_paths", 0) for m, _ in sub])),
        "avg_corner_paths": float(np.mean([m.get("num_corner_paths", 0) for m, _ in sub])),
        "avg_narrow_corridor_paths": float(np.mean([m.get("num_narrow_corridor_paths", 0) for m, _ in sub])),
        "avg_simple_paths": float(np.mean([m.get("num_simple_paths", 0) for m, _ in sub])),
        "avg_handoff_paths": float(np.mean([m["num_handoff_paths"] for m, _ in sub])),
        "avg_multi_arm_paths": float(np.mean([m["num_multi_arm_reachable_paths"] for m, _ in sub])),
        "avg_path_surface_dist_mm": float(np.mean([v.get("avg_path_surface_dist_mm", 0.0) for _, v in sub])),
        "avg_corridor_survival_pct": float(np.mean([v.get("avg_corridor_survival_rate", 1.0) * 100.0 for _, v in sub])),
        "max_shell_opening_m": float(np.max([m.get("max_shell_opening_m", 0.0) for m, _ in sub])),
        "avg_workpiece_extents_m": [round(float(x), 3) for x in np.mean(extents, axis=0)],
        "avg_min_wp_clear_mm": float(np.mean([v["min_workpiece_clearance_m"] * 1000.0 for _, v in sub])),
        "p50_min_wp_clear_mm": float(np.median([v["min_workpiece_clearance_m"] * 1000.0 for _, v in sub])),
        "avg_j123_work_range_deg": float(np.rad2deg(np.mean([v.get("avg_j123_work_range_rad", 0.0) for _, v in sub]))),
        "max_j123_work_range_deg": float(np.rad2deg(np.max([v.get("max_j123_work_range_rad", 0.0) for _, v in sub]))),
        "avg_inter_robot_conflict_frames": float(np.mean(inter_conflicts)),
        "ratio_scenes_with_inter_robot_conflict": float(np.mean([1.0 if c > 0 else 0.0 for c in inter_conflicts])),
        "avg_makespan_s": float(np.mean([m["witness_makespan_s"] for m, _ in sub])),
        "max_pos_err_mm": float(np.max([v["max_pos_error_m"] * 1000.0 for _, v in sub])),
        "max_rot_err_mrad": float(np.max([v["max_rot_error_rad"] * 1000.0 for _, v in sub])),
        "total_workpiece_collisions": int(np.sum([v["workpiece_collisions"] for _, v in sub])),
        "total_self_collisions": int(np.sum([v["self_collisions"] for _, v in sub])),
        "total_static_base_collisions": int(np.sum([v.get("static_base_collisions", 0) for _, v in sub])),
        "home_to_start_verified_rate": float(
            np.mean([1.0 if v.get("home_to_start_verified", True) else 0.0 for _, v in sub])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对已落盘数据集执行独立零信任全量复核与统计汇总")
    parser.add_argument("--dataset_dir", type=str, required=True, help="数据集根目录")
    parser.add_argument("--workers", type=int, default=32, help="并行进程数")
    parser.add_argument("--report_json", type=str, default=None, help="可选：保存审计报告 JSON 路径")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    with open(ds_dir / "dataset_index.json", "r", encoding="utf-8") as f:
        index = json.load(f)

    scene_dirs = [str(ds_dir / s["split"] / s["scene_id"]) for s in index["scenes"]]
    total = len(scene_dirs)
    t0 = time.time()
    print(f"[Verify] 开始全量独立校验: 共 {total} 个场景, workers={args.workers}", flush=True)

    passed = 0
    failed_list: List[Dict[str, Any]] = []
    records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, total))) as ex:
        futs = [ex.submit(_verify_one, sd) for sd in scene_dirs]
        for i, fut in enumerate(as_completed(futs), 1):
            sid, meta_d, ver_d = fut.result()
            records.append((meta_d, ver_d))
            if ver_d["passed"]:
                passed += 1
            else:
                failed_list.append({"scene_id": sid, "reasons": ver_d["failure_reasons"]})
            if i % max(1, min(50, max(1, total // 5))) == 0 or i == total:
                print(
                    f"[Verify] 进度 {i}/{total} | 通过={passed} 失败={len(failed_list)} | 耗时={time.time()-t0:.1f}s",
                    flush=True,
                )

    overall = _summarize_group(records) if records else {}
    by_family_metrics: Dict[str, Dict[str, Any]] = {}
    for fam in ("automotive_biw", "industrial_csg", "exotic_topology"):
        sub = [(m, v) for m, v in records if m["topology_family"] == fam]
        if sub:
            by_family_metrics[fam] = _summarize_group(sub)

    by_subtype: Dict[str, int] = {}
    by_layout: Dict[str, int] = {}
    for m, _ in records:
        by_subtype[m["topology_subtype"]] = by_subtype.get(m["topology_subtype"], 0) + 1
        by_layout[m["layout_type"]] = by_layout.get(m["layout_type"], 0) + 1

    summary = {
        "dataset_dir": str(ds_dir),
        "total_scenes": total,
        "passed": passed,
        "failed": len(failed_list),
        "pass_rate": float(passed / max(1, total)),
        "elapsed_s": round(time.time() - t0, 2),
        "overall": overall,
        "by_topology_family": by_family_metrics,
        "by_topology_subtype": by_subtype,
        "by_layout_type": by_layout,
        "failures": failed_list,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if len(failed_list) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
