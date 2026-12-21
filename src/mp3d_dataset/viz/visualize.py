"""
场景多视角高清静态渲染（PNG）与交互式 3D 动画导出（Plotly HTML）。

用于：
1. 原型与正式数据集的肉眼视觉质量审查（检查 3D 拓扑合理性、去烙印效果、异构机械臂布局与 6-DoF 分段路径）；
2. 生成自包含交互式 HTML 供本地浏览器 360 度旋转检视与动画回放。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import plotly.graph_objects as go
import trimesh

from ..robot.kinematics import RobotKinematics
from ..schema import (
    load_paths,
    load_robots_json,
    load_scene_metadata,
    load_witness_solution,
)


_ROBOT_COLORS = [
    "#E63946",
    "#2A9D8F",
    "#E9C46A",
    "#457B9D",
    "#9B5DE5",
    "#F4A261",
    "#00BBF9",
    "#F15BB5",
]


def _subsample_faces(mesh: trimesh.Trimesh, max_tris: int = 3500) -> Tuple[np.ndarray, np.ndarray]:
    """静态 Matplotlib 渲染时对超高面数网格抽样三角面，避免渲染耗时过长。"""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(faces) <= max_tris:
        return verts, faces
    idx = np.linspace(0, len(faces) - 1, max_tris, dtype=int)
    return verts, faces[idx]


def _draw_robot_skeleton(ax, kin: RobotKinematics, q: np.ndarray, color: str, alpha: float = 0.95) -> None:
    """在 Matplotlib 3D 坐标轴中绘制单台机械臂当前姿态的连杆骨架与基座。"""
    caps = kin.fk_capsules_world(q)
    for p0, p1, r, j_idx in caps:
        lw = max(1.8, r * 42.0)
        c = "#263238" if j_idx == 0 else ("#00B4D8" if j_idx == 7 else color)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=c, linewidth=lw, alpha=alpha, solid_capstyle="round")
    bp = kin.spec.base_position
    ax.scatter([bp[0]], [bp[1]], [bp[2]], color="#111111", s=26, depthshade=False)


def render_scene_quad_view(scene_dir: Path, out_png: Path) -> Path:
    """
    渲染单场景四视图高清质检 PNG：
    - 左上：等轴测斜 45° 主视（工件 + 机械臂初始位姿 + 全部 6-DoF 路径）
    - 右上：俯视 XY（直观检查工位布局、重叠区与去烙印通道）
    - 左下：侧视 XZ（直观检查汽车白模/工业结构轮廓与立式/倒挂安装）
    - 右下：协同作业关键帧快照（按分段机械臂着色，直观展示多臂伸入与换臂分段）
    """
    scene_dir = Path(scene_dir)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    meta = load_scene_metadata(scene_dir)
    mesh = trimesh.load(scene_dir / "workpiece_visual.obj", force="mesh")
    robots = load_robots_json(scene_dir)
    paths = load_paths(scene_dir)
    timestamps, joint_trajs, assignments, makespan = load_witness_solution(scene_dir)
    kins = [RobotKinematics(r, urdf_path=scene_dir / r.urdf_relpath) for r in robots]

    verts, faces = _subsample_faces(mesh, max_tris=3200)
    tris = verts[faces]

    # 计算统一空间显示范围
    all_pts = [verts]
    for r in robots:
        all_pts.append(np.asarray(r.base_position)[None, :])
    for p in paths:
        all_pts.append(p.positions)
    cat = np.vstack(all_pts)
    c_mid = 0.5 * (cat.min(axis=0) + cat.max(axis=0))
    half = float(0.55 * np.max(cat.max(axis=0) - cat.min(axis=0)))
    half = max(half, 1.0)

    # 挑选一帧有多臂活跃加工的时刻用于右下角协同姿态展示
    work_frames = sorted(set((a.start_frame_idx + a.end_frame_idx) // 2 for a in assignments))
    snap_frame = work_frames[len(work_frames) // 2] if work_frames else 0

    fig = plt.figure(figsize=(15, 12), dpi=135)
    views = [
        ("Isometric 3D (Workpiece + Paths + Home)", 28, -52, False),
        ("Top View XY (Layout & Anti-Imprint Check)", 88, -90, False),
        ("Side View XZ (Elevation & Mounts)", 8, -90, False),
        ("Collaborative Work Snapshot (Segment Colors)", 24, 38, True),
    ]

    for idx, (title, elev, azim, show_work_snap) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        poly = Poly3DCollection(
            tris,
            facecolor="#90A4AE",
            edgecolor="#455A64",
            linewidths=0.12,
            alpha=0.52 if show_work_snap else 0.72,
        )
        ax.add_collection3d(poly)

        # 绘制目标路径（图 4 按分配机械臂分段着色，其余按路径类型着色）
        if show_work_snap:
            for a in assignments:
                p = paths[a.path_id]
                seg_pts = p.positions[a.start_wp_idx : a.end_wp_idx + 1]
                col = _ROBOT_COLORS[a.robot_id % len(_ROBOT_COLORS)]
                ax.plot(seg_pts[:, 0], seg_pts[:, 1], seg_pts[:, 2], color=col, linewidth=2.2, alpha=0.95)
            # 叠加每台臂在各自加工代表帧的伸入姿态
            for r_i in range(len(kins)):
                r_assigns = [a for a in assignments if a.robot_id == r_i]
                if r_assigns:
                    fr = (r_assigns[0].start_frame_idx + r_assigns[0].end_frame_idx) // 2
                else:
                    fr = snap_frame
                _draw_robot_skeleton(ax, kins[r_i], joint_trajs[r_i, fr], _ROBOT_COLORS[r_i % len(_ROBOT_COLORS)], alpha=0.92)
        else:
            type_color = {
                "surface_seam": "#FF5722",
                "free_space_curve": "#2979FF",
                "long_handoff_seam": "#D500F9",
            }
            for p in paths:
                c = type_color.get(p.meta.path_type, "#FF5722")
                ax.plot(p.positions[:, 0], p.positions[:, 1], p.positions[:, 2], color=c, linewidth=1.8, alpha=0.9)
            for r_i, kin in enumerate(kins):
                _draw_robot_skeleton(ax, kin, kin.home_q, _ROBOT_COLORS[r_i % len(_ROBOT_COLORS)], alpha=0.88)

        ax.set_xlim(c_mid[0] - half, c_mid[0] + half)
        ax.set_ylim(c_mid[1] - half, c_mid[1] + half)
        ax.set_zlim(max(0.0, c_mid[2] - half * 0.75), c_mid[2] + half * 1.15)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=10, fontweight="bold")

    min_cl = meta.verification.min_workpiece_clearance_m if meta.verification else -1.0
    fig.suptitle(
        f"{meta.scene_id} | {meta.topology_family}/{meta.topology_subtype} | {meta.difficulty.upper()} | "
        f"layout={meta.layout_type} | robots={meta.num_robots} | paths={meta.num_paths} (handoff={meta.num_handoff_paths}) | "
        f"hulls={meta.workpiece_num_convex_hulls} | min_clear={min_cl*1000:.1f}mm | makespan={makespan:.1f}s",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def export_interactive_html(scene_dir: Path, out_html: Path, max_anim_frames: int = 60) -> Path:
    """导出自包含交互式 Plotly 3D HTML（含工件网格、6-DoF 分段路径与多臂协同运动滑块动画）。"""
    scene_dir = Path(scene_dir)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    meta = load_scene_metadata(scene_dir)
    mesh = trimesh.load(scene_dir / "workpiece_visual.obj", force="mesh")
    robots = load_robots_json(scene_dir)
    paths = load_paths(scene_dir)
    timestamps, joint_trajs, assignments, makespan = load_witness_solution(scene_dir)
    kins = [RobotKinematics(r, urdf_path=scene_dir / r.urdf_relpath) for r in robots]

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int32)

    static_traces = [
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            color="#90A4AE",
            opacity=0.62,
            name="Workpiece",
            flatshading=True,
        )
    ]

    for a in assignments:
        p = paths[a.path_id]
        seg = p.positions[a.start_wp_idx : a.end_wp_idx + 1]
        col = _ROBOT_COLORS[a.robot_id % len(_ROBOT_COLORS)]
        static_traces.append(
            go.Scatter3d(
                x=seg[:, 0],
                y=seg[:, 1],
                z=seg[:, 2],
                mode="lines",
                line=dict(color=col, width=4),
                name=f"P{a.path_id}-S{a.segment_id}(R{a.robot_id})",
                showlegend=False,
            )
        )

    def _robot_traces_at(frame_idx: int) -> List[go.Scatter3d]:
        traces: List[go.Scatter3d] = []
        for r_i, kin in enumerate(kins):
            caps = kin.fk_capsules_world(joint_trajs[r_i, frame_idx])
            xs, ys, zs = [], [], []
            for p0, p1, _, _ in caps:
                xs.extend([p0[0], p1[0], None])
                ys.extend([p0[1], p1[1], None])
                zs.extend([p0[2], p1[2], None])
            traces.append(
                go.Scatter3d(
                    x=xs,
                    y=ys,
                    z=zs,
                    mode="lines+markers",
                    line=dict(color=_ROBOT_COLORS[r_i % len(_ROBOT_COLORS)], width=8),
                    marker=dict(size=3),
                    name=f"Robot {r_i} ({kin.spec.family})",
                )
            )
        return traces

    T = len(timestamps)
    frame_ids = np.linspace(0, T - 1, min(T, max_anim_frames), dtype=int).tolist()
    init_data = static_traces + _robot_traces_at(frame_ids[0])
    robot_trace_indices = list(range(len(static_traces), len(init_data)))

    frames = []
    for fid in frame_ids:
        frames.append(
            go.Frame(
                data=_robot_traces_at(fid),
                traces=robot_trace_indices,
                name=f"{timestamps[fid]:.2f}s",
            )
        )

    fig = go.Figure(data=init_data, frames=frames)
    fig.update_layout(
        title=f"{meta.scene_id} | {meta.topology_family}/{meta.topology_subtype} ({meta.difficulty}) | makespan={makespan:.1f}s",
        scene=dict(aspectmode="data"),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(label="Play", method="animate", args=[None, {"frame": {"duration": 90, "redraw": True}, "fromcurrent": True}]),
                    dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                ],
            )
        ],
        sliders=[
            dict(
                steps=[
                    dict(method="animate", args=[[fr.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}], label=fr.name)
                    for fr in frames
                ]
            )
        ],
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    return out_html
