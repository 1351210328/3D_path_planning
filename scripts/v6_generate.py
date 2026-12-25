#!/usr/bin/env python3
"""MP3D-Synth v6.0 批量数据集生成命令行入口（Zero-Legacy）。"""

from __future__ import annotations

import argparse

from mp3d_v6.pipeline import run_batch_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 MP3D-Synth v6.0 多机械臂 3D 协同路径规划虚拟数据集")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--backend", type=str, default=None, choices=["auto", "gpu_warp", "cpu_coal"], help="覆盖计算后端")
    parser.add_argument("--workers", type=int, default=None, help="覆盖并发 Worker 进程数")
    parser.add_argument("--no_resume", action="store_true", help="禁用 SQLite 断点续跑并全量重跑")
    args = parser.parse_args()
    run_batch_generation(
        config_path=args.config,
        resume=(not args.no_resume),
        backend_override=args.backend,
        workers_override=args.workers,
    )


if __name__ == "__main__":
    main()
