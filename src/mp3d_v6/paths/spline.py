"""
MP3D-Synth v6.0 6-DoF 目标加工路径参数样条拟合、求值与任意粒度重采样引擎（Path Spline Engine）。

设计要点：
1. **保形三次 Hermite 位置样条（Shape-Preserving Cubic Hermite Spline / PCHIP）**：
   - 严格通过每一个经规划与离缝验证的控制路点（节点位置误差为 0），且满足单调保形特性，
     在 L/U/Z 型急弯与凹角贴面处绝不产生普通自然三次样条的 Runge 过冲（Overshoot），避免切入工件壁面；
   - 统一保存为标准分段三次多项式系数 `pos_coeffs`（形状 `(4, M-1, 3)`，幂基形式 `c0*ds^3 + c1*ds^2 + c2*ds + c3`）
     与严格递增节点弧长 `knots`（形状 `(M,)`），可直接脱离 SciPy 用多项式解析求值或导数计算，亦可无损转 B-Spline。
2. **SO(3) 流形连续姿态样条（Continuous Quaternion Slerp）**：
   - 对控制点四元数做半球连续化对齐（相邻点积 `>= 0`），通过球面线性插值（Spherical Linear Interpolation, Slerp）
     在任意弧长处精确求取单位四元数姿态，在所有控制节点处与原验证姿态完全一致。
3. **落盘密采样与分段锚点精确重映射**：
   - 规划期保持高效步距（默认 `24 mm`），落盘保存时通过样条自动以更细粒度（默认 `5 mm`）密集采样；
   - 自动将保底见证解 `PathSegmentAssignment` 中所有起终点与换臂分段锚点弧长精确并入密采样网格并重映射索引，
     确保独立磁盘重载零信任终检（`verify_scene_from_disk`）100% 精确对齐与零偏差覆盖。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import BSpline, PPoly, PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from ..core.schema import PathSegmentAssignment, PathSpline, TargetPath


def _canonicalize_quaternions(quats_xyzw: np.ndarray) -> np.ndarray:
    """单位化并连续半球对齐四元数序列（相邻点积 >= 0，首帧 qw >= 0），消除双倍覆盖符号跳变。"""
    q = np.asarray(quats_xyzw, dtype=np.float64).copy()
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    if len(q) > 0 and q[0, 3] < 0.0:
        q[0] = -q[0]
    for i in range(1, len(q)):
        if float(np.dot(q[i], q[i - 1])) < 0.0:
            q[i] = -q[i]
    return q


def build_path_spline(
    positions: np.ndarray,
    quaternions_xyzw: np.ndarray,
    arc_lengths: Optional[np.ndarray] = None,
) -> PathSpline:
    """
    由离散 6-DoF 路点拟合连续可微的保形三次位置样条（PCHIP）+ SO(3) Slerp 姿态样条。

    参数：
    - `positions`: `(K, 3)` 路点世界坐标（米）
    - `quaternions_xyzw`: `(K, 4)` 路点末端姿态四元数 `[qx, qy, qz, qw]`
    - `arc_lengths`: 可选 `(K,)` 累积弧长；省略时自动按折线欧氏距离计算
    """
    pos = np.asarray(positions, dtype=np.float64)
    quat = _canonicalize_quaternions(quaternions_xyzw)
    if len(pos) < 2:
        raise ValueError(f"拟合样条至少需要 2 个路点，当前仅有 {len(pos)} 个")

    if arc_lengths is not None and len(arc_lengths) == len(pos):
        arc = np.asarray(arc_lengths, dtype=np.float64) - float(arc_lengths[0])
    else:
        seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])

    # 清洗严格递增节点（始终保留首尾端点，剔除间距 <= 1e-6 m 的退化重合点）
    keep_idx: List[int] = [0]
    for i in range(1, len(arc) - 1):
        if arc[i] - arc[keep_idx[-1]] > 1e-6:
            keep_idx.append(i)
    if arc[-1] - arc[keep_idx[-1]] > 1e-6:
        keep_idx.append(len(arc) - 1)
    elif len(keep_idx) >= 2:
        # 尾点与倒数第二个保留点过近时，用精确尾点替换，确保终点坐标绝对无偏移
        keep_idx[-1] = len(arc) - 1
    else:
        # 极端零长度退化路径：强制构造微小正弧长，保证数据结构完备
        knots = np.array([0.0, 1e-4], dtype=np.float64)
        ctrl_pos = np.vstack([pos[0], pos[-1]])
        ctrl_quat = _canonicalize_quaternions(np.vstack([quat[0], quat[-1]]))
        coeffs = np.zeros((4, 1, 3), dtype=np.float64)
        coeffs[2, 0, :] = (ctrl_pos[1] - ctrl_pos[0]) / 1e-4
        coeffs[3, 0, :] = ctrl_pos[0]
        return PathSpline(
            spline_type="pchip_cubic_slerp",
            degree=3,
            knots=knots,
            pos_coeffs=coeffs,
            ctrl_positions=ctrl_pos,
            ctrl_quats_xyzw=ctrl_quat,
            total_arc_length_m=float(knots[-1]),
        )

    knots = arc[keep_idx].astype(np.float64)
    ctrl_pos = pos[keep_idx].astype(np.float64)
    ctrl_quat = _canonicalize_quaternions(quat[keep_idx])

    interp = PchipInterpolator(knots, ctrl_pos, axis=0)
    c_raw = np.asarray(interp.c, dtype=np.float64)
    # 当 M == 2 时，SciPy 返回 (2, 1, 3) 线性系数；前补零统一为标准 (4, M-1, 3) 三次幂基
    if c_raw.shape[0] < 4:
        pad = np.zeros((4 - c_raw.shape[0], c_raw.shape[1], c_raw.shape[2]), dtype=np.float64)
        c_raw = np.vstack([pad, c_raw])

    return PathSpline(
        spline_type="pchip_cubic_slerp",
        degree=3,
        knots=knots,
        pos_coeffs=c_raw,
        ctrl_positions=ctrl_pos,
        ctrl_quats_xyzw=ctrl_quat,
        total_arc_length_m=float(knots[-1]),
    )


def evaluate_path_spline(
    spline: PathSpline,
    s_query: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在任意弧长数组 `s_query`（单位 m）处精确求值 6-DoF 位姿 `(positions, quaternions_xyzw)`。
    """
    s = np.asarray(s_query, dtype=np.float64).ravel()
    s_min, s_max = float(spline.knots[0]), float(spline.knots[-1])
    s_clamped = np.clip(s, s_min, s_max)

    ppoly = PPoly(np.asarray(spline.pos_coeffs, dtype=np.float64), np.asarray(spline.knots, dtype=np.float64))
    pos_out = np.asarray(ppoly(s_clamped), dtype=np.float64)

    slerp = Slerp(np.asarray(spline.knots, dtype=np.float64), Rotation.from_quat(spline.ctrl_quats_xyzw))
    quat_out = _canonicalize_quaternions(slerp(s_clamped).as_quat())
    return pos_out, quat_out


def evaluate_path_spline_derivatives(
    spline: PathSpline,
    s_query: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """求取位置样条在 `s_query` 处的第 `order` 阶导数（`order=1` 为切向量，`order=2` 为二阶曲率向量）。"""
    s = np.asarray(s_query, dtype=np.float64).ravel()
    s_clamped = np.clip(s, float(spline.knots[0]), float(spline.knots[-1]))
    ppoly = PPoly(np.asarray(spline.pos_coeffs, dtype=np.float64), np.asarray(spline.knots, dtype=np.float64))
    return np.asarray(ppoly.derivative(int(order))(s_clamped), dtype=np.float64)


def path_spline_to_bspline(spline: PathSpline) -> BSpline:
    """
    将 C1 保形分段三次 Hermite 位置样条精确无损转换为标准三次 `BSpline`（Double-Knot Cubic B-Spline）：
    - 外端 4 重节点、内部节点 2 重节点（满足 C1 连续），由各区间三次 Bézier 控制点直接闭式构造，
      在整条曲线上与 `PPoly` 数学恒等（误差 < 1e-12 m），方便直接对接 CAD/NURBS 生态！
    """
    knots = np.asarray(spline.knots, dtype=np.float64)
    ppoly = PPoly(np.asarray(spline.pos_coeffs, dtype=np.float64), knots)
    m_cnt = len(knots)
    pts = np.asarray(ppoly(knots), dtype=np.float64)                 # (M, 3)
    derivs = np.asarray(ppoly.derivative(1)(knots), dtype=np.float64)  # (M, 3)

    # 构造 4 重端节点 + 2 重内节点向量，长度 2*M + 4
    if m_cnt > 2:
        t_vec = np.concatenate([np.repeat(knots[0], 4), np.repeat(knots[1:-1], 2), np.repeat(knots[-1], 4)])
    else:
        t_vec = np.concatenate([np.repeat(knots[0], 4), np.repeat(knots[-1], 4)])

    # 构造 2*M 个精确 B-Spline 控制点（首尾点 + 每段左右内部 Bézier 臂点）
    ctrl = np.zeros((2 * m_cnt, 3), dtype=np.float64)
    ctrl[0] = pts[0]
    for i in range(m_cnt - 1):
        h_i = float(knots[i + 1] - knots[i])
        ctrl[2 * i + 1] = pts[i] + (h_i / 3.0) * derivs[i]
        ctrl[2 * i + 2] = pts[i + 1] - (h_i / 3.0) * derivs[i + 1]
    ctrl[-1] = pts[-1]
    return BSpline(t_vec, ctrl, 3, extrapolate=False)


def _merge_arc_grid(
    total_len: float,
    step_m: Optional[float] = None,
    num_points: Optional[int] = None,
    required_s: Optional[np.ndarray] = None,
) -> np.ndarray:
    """构建包含必选锚点弧长的严格递增采样网格（优先保留必选锚点的精确弧长值）。"""
    if num_points is not None:
        n_pts = max(2, int(num_points))
        base = np.linspace(0.0, total_len, n_pts, dtype=np.float64)
    else:
        st = max(1e-4, float(step_m if step_m is not None else 0.005))
        n_pts = max(2, int(np.ceil(total_len / st)) + 1)
        base = np.linspace(0.0, total_len, n_pts, dtype=np.float64)

    if required_s is None or len(required_s) == 0:
        return base

    req = np.clip(np.asarray(required_s, dtype=np.float64).ravel(), 0.0, total_len)
    req = np.unique(np.concatenate([[0.0, total_len], req]))
    # 剔除距离任意必选锚点过近（< 1e-5 m）的普通网格点，确保锚点绝对不被吞并
    tol = min(1e-5, max(1e-7, total_len * 1e-6))
    keep_base = np.all(np.abs(base[:, None] - req[None, :]) > tol, axis=1)
    merged = np.sort(np.concatenate([req, base[keep_base]]))
    return merged


def resample_path_from_spline(
    spline: PathSpline,
    step_m: Optional[float] = None,
    num_points: Optional[int] = None,
    required_s: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    基于已保存的 `PathSpline` 按任意步距 `step_m` 或固定点数 `num_points` 重新离散采样。

    返回 `(positions, quaternions_xyzw, arc_lengths)`，均为 `float64` 数组。
    """
    total_len = float(spline.knots[-1] - spline.knots[0])
    s_grid = _merge_arc_grid(total_len, step_m=step_m, num_points=num_points, required_s=required_s)
    s_abs = float(spline.knots[0]) + s_grid
    pos, quat = evaluate_path_spline(spline, s_abs)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    arc_exact = np.concatenate([[0.0], np.cumsum(seg)])
    return pos, quat, arc_exact


def densify_paths_and_remap_assignments(
    paths: List[TargetPath],
    assignments: List[PathSegmentAssignment],
    export_step_m: float = 0.005,
    build_splines: bool = True,
) -> Tuple[List[TargetPath], List[PathSegmentAssignment]]:
    """
    落盘前统一为所有目标路径拟合参数样条，并按 `export_step_m`（默认 5 mm）进行更细粒度重采样，
    同时精确重映射 `assignments` 中的起终点路点索引，保证零误差覆盖与终检 100% 兼容。
    """
    need_densify = float(export_step_m) > 0.0
    if not build_splines and not need_densify:
        return paths, assignments

    # 按 path_id 收集保底见证解中引用的全部关键分段端点索引
    assign_by_pid: Dict[int, List[PathSegmentAssignment]] = {}
    for a in assignments:
        assign_by_pid.setdefault(int(a.path_id), []).append(a)

    new_paths: List[TargetPath] = []
    wp_index_maps: Dict[int, Dict[int, int]] = {}

    for p in paths:
        pid = int(p.meta.path_id)
        orig_arc = np.asarray(p.arc_lengths, dtype=np.float64)
        orig_arc = orig_arc - float(orig_arc[0]) if len(orig_arc) > 0 else orig_arc

        if len(p.positions) < 2:
            new_paths.append(p)
            continue

        spline = p.spline if p.spline is not None else build_path_spline(p.positions, p.quaternions_xyzw, orig_arc)

        if need_densify:
            # 收集该路径全部被 assignments 引用的起终点原始弧长作为必选锚点
            used_old_indices = sorted(
                {
                    int(np.clip(idx_v, 0, len(orig_arc) - 1))
                    for a in assign_by_pid.get(pid, [])
                    for idx_v in (a.start_wp_idx, a.end_wp_idx)
                }
            )
            req_s = np.array([float(orig_arc[i]) for i in used_old_indices], dtype=np.float64) if used_old_indices else None
            total_len = float(spline.knots[-1] - spline.knots[0])
            s_grid = _merge_arc_grid(total_len, step_m=float(export_step_m), required_s=req_s)
            s_abs = float(spline.knots[0]) + s_grid
            pos_d, quat_d = evaluate_path_spline(spline, s_abs)
            seg_d = np.linalg.norm(np.diff(pos_d, axis=0), axis=1)
            arc_d = np.concatenate([[0.0], np.cumsum(seg_d)])

            # 精确映射每一个被引用旧索引到新密采样索引（与 s_grid 中对应锚点 0 误差匹配！）
            idx_map: Dict[int, int] = {}
            for old_i in used_old_indices:
                target_s = float(np.clip(orig_arc[old_i], 0.0, total_len))
                idx_map[old_i] = int(np.argmin(np.abs(s_grid - target_s)))
            wp_index_maps[pid] = idx_map

            meta_new = replace(
                p.meta,
                num_waypoints=int(len(pos_d)),
                total_length_m=float(arc_d[-1]),
                sample_step_m=float(export_step_m),
                has_spline=bool(build_splines),
                spline_type=(spline.spline_type if build_splines else ""),
                num_spline_knots=(int(len(spline.knots)) if build_splines else 0),
            )
            new_paths.append(
                TargetPath(
                    meta=meta_new,
                    positions=pos_d,
                    quaternions_xyzw=quat_d,
                    arc_lengths=arc_d,
                    spline=(spline if build_splines else None),
                )
            )
        else:
            meta_new = replace(
                p.meta,
                has_spline=bool(build_splines),
                spline_type=(spline.spline_type if build_splines else ""),
                num_spline_knots=(int(len(spline.knots)) if build_splines else 0),
            )
            new_paths.append(
                TargetPath(
                    meta=meta_new,
                    positions=np.asarray(p.positions, dtype=np.float64),
                    quaternions_xyzw=np.asarray(p.quaternions_xyzw, dtype=np.float64),
                    arc_lengths=np.asarray(p.arc_lengths, dtype=np.float64),
                    spline=(spline if build_splines else None),
                )
            )

    if not need_densify:
        return new_paths, assignments

    new_assigns: List[PathSegmentAssignment] = []
    for a in assignments:
        imap = wp_index_maps.get(int(a.path_id))
        if imap:
            ns = imap.get(int(a.start_wp_idx), int(a.start_wp_idx))
            ne = imap.get(int(a.end_wp_idx), int(a.end_wp_idx))
            if ns > ne:
                ns, ne = ne, ns
            new_assigns.append(replace(a, start_wp_idx=int(ns), end_wp_idx=int(ne)))
        else:
            new_assigns.append(replace(a))

    return new_paths, new_assigns
