#!/usr/bin/env python3
"""MP3D-Synth v6.0 Blender 5.2.6 LTS 多视角 Cycles GPU 渲染命令行入口（Zero-Legacy）。"""

from __future__ import annotations

import argparse

from mp3d_v6.viz import render_v6_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 Blender 5.2.6 LTS 渲染 MP3D-Synth v6.0 分片数据集")
    parser.add_argument("--dataset", type=str, required=True, help="v6.0 数据集根目录")
    parser.add_argument("--output_dir", type=str, required=True, help="渲染图与彩色 .blend 输出目录")
    parser.add_argument("--blender_bin", type=str, default=None, help="可选 Blender 可执行文件路径")
    parser.add_argument("--all_scenes", action="store_true", help="渲染全部已通过场景")
    parser.add_argument("--max_scenes", type=int, default=14, help="最多渲染场景数")
    parser.add_argument("--workers", type=int, default=4, help="并行 Blender 渲染进程数")
    parser.add_argument("--samples", type=int, default=48, help="Cycles 采样数")
    args = parser.parse_args()
    render_v6_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output_dir,
        blender_bin=args.blender_bin,
        all_scenes=args.all_scenes,
        max_scenes=args.max_scenes,
        workers=args.workers,
        samples=args.samples,
    )


if __name__ == "__main__":
    main()
