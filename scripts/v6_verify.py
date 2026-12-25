#!/usr/bin/env python3
"""MP3D-Synth v6.0 独立磁盘重载零信任终检脚本（支持纯 CPU coal 黄金基准核验）。"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mp3d_v6.config import ConstraintConfig
from mp3d_v6.storage import ShardedDatasetStore, verify_scene_from_disk


def _check_one(args):
    scene_dir, strict_cpu = args
    v = verify_scene_from_disk(scene_dir, cfg=ConstraintConfig(), strict_cpu_only=strict_cpu)
    return scene_dir.name, v


def main() -> None:
    parser = argparse.ArgumentParser(description="独立校验 MP3D-Synth v6.0 分片数据集全部场景")
    parser.add_argument("--dataset", type=str, required=True, help="v6.0 数据集根目录")
    parser.add_argument("--strict-cpu", action="store_true", help="强制全帧纯 CPU coal 精确审计（验证 GPU 预筛零漏检）")
    parser.add_argument("--workers", type=int, default=4, help="并发校验进程数")
    args = parser.parse_args()

    ds_root = Path(args.dataset)
    store = ShardedDatasetStore(ds_root)
    recs = store.list_scenes(passed_only=False)
    if not recs:
        print(f"[VerifyV6] 未在 {ds_root} 找到任何场景记录！", flush=True)
        sys.exit(1)

    jobs = [(ds_root / r["rel_dir"], bool(args.strict_cpu)) for r in recs]
    mode_tag = "STRICT-CPU-COAL" if args.strict_cpu else "HYBRID-GPU+CPU"
    print(f"[VerifyV6] 开始独立磁盘终检 {len(jobs)} 个场景 | 模式={mode_tag}", flush=True)

    failed = 0
    if args.workers <= 1 or len(jobs) == 1:
        results = [_check_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            results = list(ex.map(_check_one, jobs))

    for sid, v in results:
        status = "PASS" if v.passed else "FAIL"
        if not v.passed:
            failed += 1
        print(
            f"  [{status}] {sid} | frames={v.num_frames_checked} exact={v.cpu_exact_frames_checked} "
            f"wp_hit={v.workpiece_collisions} self_hit={v.self_collisions} base_hit={v.static_base_collisions} "
            f"inter={v.inter_robot_collisions} cov={v.path_coverage_ratio:.4f} "
            f"pos_err={v.max_pos_error_m*1000:.2f}mm rot_err={v.max_rot_error_rad:.4f}rad "
            f"surf={v.avg_path_surface_dist_mm:.2f}mm clr={v.min_workpiece_clearance_m*1000:.2f}mm "
            f"{v.failure_reasons if v.failure_reasons else ''}",
            flush=True,
        )

    print(f"[VerifyV6] 汇总: {len(results) - failed}/{len(results)} PASS | mode={mode_tag}", flush=True)
    if failed > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
