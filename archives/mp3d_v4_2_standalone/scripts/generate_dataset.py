#!/usr/bin/env python3
"""数据集批量生成命令行入口脚本。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SELF_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SELF_SRC not in sys.path:
    sys.path.insert(0, _SELF_SRC)

from mp3d_dataset.pipeline.batch_runner import run_batch_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 MP3D-Synth 多机械臂 3D 路径规划虚拟数据集")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--workers", type=int, default=None, help="覆盖并行工作进程数")
    parser.add_argument("--output_dir", type=str, default=None, help="覆盖数据集输出目录")
    args = parser.parse_args()

    run_batch_generation(
        config_path=Path(args.config),
        override_workers=args.workers,
        override_output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
