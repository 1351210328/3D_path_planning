#!/usr/bin/env python3
"""批量抽样渲染四视图 PNG 与交互式 Plotly 3D HTML 可视化脚本。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from mp3d_dataset.viz.visualize import export_interactive_html, render_scene_quad_view


def main() -> None:
    parser = argparse.ArgumentParser(description="批量抽样导出数据集场景四视图 PNG 与交互式 3D HTML")
    parser.add_argument("--dataset_dir", type=str, required=True, help="数据集根目录")
    parser.add_argument("--output_dir", type=str, required=True, help="渲染输出目录")
    parser.add_argument("--num_per_group", type=int, default=1, help="每个分组渲染样本数")
    parser.add_argument("--by_subtype", action="store_true", help="按全部 12 种拓扑子类型分组抽样")
    parser.add_argument("--with_html", action="store_true", help="是否同时导出交互式 Plotly HTML")
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(ds_dir / "dataset_index.json", "r", encoding="utf-8") as f:
        index = json.load(f)

    grouped = defaultdict(list)
    for s in index["scenes"]:
        key = (s["topology_family"], s["topology_subtype"]) if args.by_subtype else (s["topology_family"], s["difficulty"])
        grouped[key].append(s)

    rendered = 0
    for (k1, k2), items in sorted(grouped.items()):
        for item in items[: args.num_per_group]:
            sdir = ds_dir / item["split"] / item["scene_id"]
            tag = f"{k1}_{k2}_{item['difficulty']}_{item['scene_id']}"
            png_path = out_dir / f"{tag}.png"
            render_scene_quad_view(sdir, png_path)
            if args.with_html:
                export_interactive_html(sdir, out_dir / f"{tag}.html")
            rendered += 1
            print(f"[Render] 已导出: {png_path.name}", flush=True)

    print(f"[Render] 共完成 {rendered} 个场景渲染 -> {out_dir}")


if __name__ == "__main__":
    main()
