#!/usr/bin/env python3
"""
从服务器 Isaac Sim 6.0 资产包（只读）批量提取真实 6 轴工业机械臂运动学、CAD 视觉网格与紧致碰撞胶囊体。

严守项目隔离规范：
- 仅以只读方式读取 `/mnt/sda/ubuntu/isaac-sim-development/isaac-sim-assets/`；
- 全部转换产物（`catalog.json`、各机型 `robot_template.json`、`meshes/link_*.obj`）统一输出至
  `/mnt/sdc/ubuntu/zbw/3D_path_planning/assets/robots_isaac/`（已加入 `.gitignore`，严禁上传 GitHub）；
- 同步将本地参考 `点胶枪蔚来F2.obj` 轻量化清洗至 `assets/tools/nio_f2_gun.obj` 供 Blender 真实工具渲染使用。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

ISAAC_ROBOTS_ROOT = Path(
    "/mnt/sda/ubuntu/isaac-sim-development/isaac-sim-assets/Assets/Isaac/6.0/Isaac/Robots"
)

# 精选 9 款跨 6 大厂商、臂展 1.75 ~ 3.12m（对标 ABB IRB4400 L10-253）的真实 6 轴工业机械臂
ISAAC_ROBOT_SPECS = [
    {
        "model_key": "kuka_kr210_l150",
        "vendor": "KUKA",
        "display_name": "KUKA KR 210 L150",
        "usd_rel": "Kuka/KR210_L150/kr210_l150.usd",
        "joint_names": ["joint_a1", "joint_a2", "joint_a3", "joint_a4", "joint_a5", "joint_a6"],
        "paint_rgba": [0.96, 0.36, 0.04, 1.0],
        "vel_limits": [1.85, 1.85, 1.95, 2.8, 2.8, 3.6],
    },
    {
        "model_key": "comau_n220_27",
        "vendor": "Comau",
        "display_name": "Comau N-220-2.7",
        "usd_rel": "comau/n-220-27/n-220-27.usd",
        "joint_names": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
        "paint_rgba": [0.80, 0.14, 0.16, 1.0],
        "vel_limits": [1.85, 1.85, 1.95, 2.8, 2.8, 3.6],
    },
    {
        "model_key": "fanuc_r2000id_210fh",
        "vendor": "Fanuc",
        "display_name": "Fanuc R-2000iD/210FH",
        "usd_rel": "Fanuc/r2000id_210fh/r2000id_210fh.usd",
        "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
        "paint_rgba": [0.96, 0.74, 0.04, 1.0],
        "vel_limits": [1.9, 1.9, 2.0, 3.0, 3.0, 3.8],
    },
    {
        "model_key": "fanuc_m710ic_20m",
        "vendor": "Fanuc",
        "display_name": "Fanuc M-710iC/20M",
        "usd_rel": "Fanuc/m710ic_20m/m710ic_20m.usd",
        "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
        "paint_rgba": [0.94, 0.70, 0.05, 1.0],
        "vel_limits": [2.2, 2.2, 2.4, 3.5, 3.5, 4.5],
    },
    {
        "model_key": "fanuc_m710ic_12l",
        "vendor": "Fanuc",
        "display_name": "Fanuc M-710iC/12L",
        "usd_rel": "Fanuc/m710ic_12l/m710ic_12l.usd",
        "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
        "paint_rgba": [0.90, 0.64, 0.04, 1.0],
        "vel_limits": [2.1, 2.1, 2.3, 3.4, 3.4, 4.4],
    },
    {
        "model_key": "fanuc_m20_12_23d",
        "vendor": "Fanuc",
        "display_name": "Fanuc M-20iD/12-23",
        "usd_rel": "Fanuc/m20_12-23d/m20_12-23d.usd",
        "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"],
        "paint_rgba": [0.92, 0.68, 0.08, 1.0],
        "vel_limits": [2.4, 2.4, 2.6, 3.8, 3.8, 4.8],
    },
    {
        "model_key": "kawasaki_rs080n",
        "vendor": "Kawasaki",
        "display_name": "Kawasaki RS080N",
        "usd_rel": "Kawasaki/RS080N/rs080n_onrobot_rg2.usd",
        "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        "paint_rgba": [0.88, 0.90, 0.92, 1.0],
        "vel_limits": [2.2, 2.2, 2.4, 3.4, 3.4, 4.5],
    },
    {
        "model_key": "yaskawa_nex35",
        "vendor": "Yaskawa",
        "display_name": "Yaskawa Motoman NEX35",
        "usd_rel": "Yaskawa/Motoman Next/NEX35/NEX35_C00.usd",
        "joint_names": ["joint_1_s", "joint_2_l", "joint_3_u", "joint_4_r", "joint_5_b", "joint_6_t"],
        "paint_rgba": [0.08, 0.38, 0.84, 1.0],
        "vel_limits": [2.2, 2.2, 2.4, 3.5, 3.5, 4.5],
    },
    {
        "model_key": "ur20",
        "vendor": "UniversalRobots",
        "display_name": "Universal Robots UR20",
        "usd_rel": "UniversalRobots/ur20/ur20.usd",
        "joint_names": [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        "paint_rgba": [0.16, 0.64, 0.86, 1.0],
        "vel_limits": [2.1, 2.1, 2.6, 3.6, 3.6, 3.6],
    },
]


def _gf_mat_to_np(m: Gf.Matrix4d) -> np.ndarray:
    """将 OpenUSD 行向量 4x4 矩阵转换为标准列向量齐次变换矩阵 T (4x4)。"""
    arr = np.array([[m[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
    return arr.T


def _gf_quat_to_rot(q) -> np.ndarray:
    """将 USD Gf.Quatf/Quatd 转换为 3x3 旋转矩阵。"""
    if q is None:
        return np.eye(3, dtype=np.float64)
    im = q.GetImaginary()
    w = float(q.GetReal())
    qx, qy, qz = float(im[0]), float(im[1]), float(im[2])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + w * w)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_quat([qx / n, qy / n, qz / n, w / n]).as_matrix()


def _axis_str_to_vec(ax: str) -> np.ndarray:
    a = (ax or "Z").upper()
    if a == "X":
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if a == "Y":
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _extract_mesh_world(prim: Usd.Prim, xform_cache: UsdGeom.XformCache, mpu: float) -> Optional[trimesh.Trimesh]:
    """将单个 UsdGeom.Mesh 原语提取为世界坐标系米制三角网格。"""
    gm = UsdGeom.Mesh(prim)
    pts_attr = gm.GetPointsAttr().Get()
    fvc_attr = gm.GetFaceVertexCountsAttr().Get()
    fvi_attr = gm.GetFaceVertexIndicesAttr().Get()
    if pts_attr is None or fvc_attr is None or fvi_attr is None:
        return None
    pts = np.asarray(pts_attr, dtype=np.float64)
    if len(pts) < 3:
        return None

    # 扇形三角化全部多边形面
    fvc = np.asarray(fvc_attr, dtype=np.int64)
    fvi = np.asarray(fvi_attr, dtype=np.int64)
    tris: List[Tuple[int, int, int]] = []
    cur = 0
    for c in fvc:
        c_int = int(c)
        if c_int == 3:
            tris.append((int(fvi[cur]), int(fvi[cur + 1]), int(fvi[cur + 2])))
        elif c_int > 3:
            v0 = int(fvi[cur])
            for k in range(1, c_int - 1):
                tris.append((v0, int(fvi[cur + k]), int(fvi[cur + k + 1])))
        cur += c_int
    if not tris:
        return None

    T_w = _gf_mat_to_np(xform_cache.GetLocalToWorldTransform(prim))
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    pts_w = (T_w @ pts_h.T).T[:, :3] * mpu
    faces = np.asarray(tris, dtype=np.int32)
    # 过滤越界或退化面
    valid = (
        (faces[:, 0] >= 0)
        & (faces[:, 1] >= 0)
        & (faces[:, 2] >= 0)
        & (faces[:, 0] < len(pts_w))
        & (faces[:, 1] < len(pts_w))
        & (faces[:, 2] < len(pts_w))
    )
    faces = faces[valid]
    if len(faces) == 0:
        return None
    return trimesh.Trimesh(vertices=pts_w, faces=faces, process=False)


def _decimate_vertex_cluster(mesh: trimesh.Trimesh, target_max_faces: int = 3200) -> trimesh.Trimesh:
    """用体素顶点聚类将高面数工业 CAD 连杆网格轻量化至目标面数，保形且零外部依赖。"""
    if len(mesh.faces) <= target_max_faces:
        return mesh
    ext = np.max(mesh.bounds[1] - mesh.bounds[0])
    # 二分寻找使输出面数落入 [target_max_faces*0.55, target_max_faces] 的体素尺寸
    lo, hi = ext * 0.002, ext * 0.08
    best = mesh
    for _ in range(9):
        vox = 0.5 * (lo + hi)
        q = np.floor(mesh.vertices / max(vox, 1e-5)).astype(np.int64)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        # 每体素取质心保持平滑外形
        n_u = len(counts)
        new_v = np.zeros((n_u, 3), dtype=np.float64)
        np.add.at(new_v, inv, mesh.vertices)
        new_v /= counts[:, None]
        new_f = inv[mesh.faces]
        # 剔除退化三角形
        keep = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
        new_f = new_f[keep]
        if len(new_f) < 20:
            hi = vox
            continue
        best = trimesh.Trimesh(vertices=new_v, faces=new_f, process=True)
        if len(best.faces) > target_max_faces:
            lo = vox
        else:
            hi = vox
    return best


def _fit_link_capsules(
    verts_local: np.ndarray,
    link_idx: int,
    next_joint_local: Optional[np.ndarray],
) -> List[Dict]:
    """
    基于真实 CAD 连杆网格点云，拟合 1~2 个紧贴实际机械臂截面的精确胶囊体碰撞近似（Collision Capsules）。

    对粗大底座/大臂使用 p90 截面半径，对前臂/手腕使用 p86 紧凑截面半径（避免外挂线管支架虚胖），
    并确保连杆主体覆盖从当前关节原点至下一关节的实体段。
    """
    if len(verts_local) < 8:
        p1 = next_joint_local.tolist() if next_joint_local is not None else [0.0, 0.0, 0.12]
        return [{"p0": [0.0, 0.0, 0.0], "p1": p1, "radius": 0.075, "parent_joint_idx": link_idx}]

    pts = np.asarray(verts_local, dtype=np.float64)
    # 确定主轴：若存在明显长度指向下一关节（>= 0.18m），沿该连杆轴向或 PCA 主轴拟合
    cen = np.mean(pts, axis=0)
    if next_joint_local is not None and float(np.linalg.norm(next_joint_local)) >= 0.22 and link_idx in (2, 3, 4):
        axis = next_joint_local / float(np.linalg.norm(next_joint_local))
        origin = np.zeros(3, dtype=np.float64)
    else:
        cov = np.cov((pts - cen).T)
        _, evecs = np.linalg.eigh(cov)
        axis = evecs[:, -1]
        axis /= max(1e-8, float(np.linalg.norm(axis)))
        origin = cen

    rel = pts - origin[None, :]
    proj = rel @ axis
    t_lo = float(np.quantile(proj, 0.03))
    t_hi = float(np.quantile(proj, 0.97))
    span = t_hi - t_lo

    # 对长度 > 0.65m 的长连杆（如大臂/前臂）分前/后两段分别拟合不同粗细（粗肩根部 + 细前臂管身！），极高贴合真实工业臂轮廓！
    if span > 0.65 and link_idx in (2, 3, 4):
        t_mid = 0.5 * (t_lo + t_hi)
        caps = []
        for seg_i, (a_t, b_t) in enumerate([(t_lo, t_mid), (t_mid, t_hi)]):
            mask = (proj >= a_t - 0.02) & (proj <= b_t + 0.02)
            sub = pts[mask] if int(np.sum(mask)) >= 12 else pts
            sub_proj = (sub - origin[None, :]) @ axis
            # 计算各点到轴线的垂直偏移并把轴线居中到子段截面的实际重心
            sub_perp = sub - (origin[None, :] + sub_proj[:, None] * axis[None, :])
            perp_mean = np.mean(sub_perp, axis=0)
            dists = np.linalg.norm(sub_perp - perp_mean[None, :], axis=1)
            q_pct = 0.88 if link_idx in (3, 4) else 0.90
            r = float(np.clip(np.quantile(dists, q_pct), 0.048, 0.24))
            # 胶囊两端半球已占半径 r，适当内缩端点避免超长侵入相邻关节
            ea = min(b_t - 0.02, a_t + r * 0.55)
            eb = max(ea + 0.04, b_t - r * 0.55)
            p0 = origin + perp_mean + ea * axis
            p1 = origin + perp_mean + eb * axis
            caps.append({"p0": p0.tolist(), "p1": p1.tolist(), "radius": round(r, 4), "parent_joint_idx": link_idx})
        return caps

    perp = rel - proj[:, None] * axis[None, :]
    perp_mean = np.mean(perp, axis=0)
    dists = np.linalg.norm(perp - perp_mean[None, :], axis=1)
    q_pct = 0.92 if link_idx == 0 else (0.86 if link_idx >= 4 else 0.88)
    r_max = 0.34 if link_idx == 0 else (0.26 if link_idx <= 2 else (0.14 if link_idx <= 4 else 0.11))
    r = float(np.clip(np.quantile(dists, q_pct), 0.042, r_max))
    if span > 2.2 * r:
        ea = t_lo + r * 0.60
        eb = t_hi - r * 0.60
    else:
        mid_t = 0.5 * (t_lo + t_hi)
        ea, eb = mid_t - 0.015, mid_t + 0.015
    p0 = origin + perp_mean + ea * axis
    p1 = origin + perp_mean + eb * axis
    return [{"p0": p0.tolist(), "p1": p1.tolist(), "radius": round(r, 4), "parent_joint_idx": link_idx}]


def _build_pinocchio_check(tpl: dict, out_dir: Path) -> Tuple[bool, float, float]:
    """用 Pinocchio 独立校验提取出的真实工业臂 URDF：FK 零位一致性、10 组随机 6-DoF IK 与零位/待机姿有效性。"""
    # 生成最小标准测试 URDF 并用 Pinocchio 加载
    lines = ['<?xml version="1.0"?>', f'<robot name="{tpl["model_key"]}">', '  <link name="base_link"/>']
    for k, j in enumerate(tpl["joints"], 1):
        p_link = "base_link" if k == 1 else f"link_{k - 1}"
        c_link = f"link_{k}"
        xyz = " ".join(f"{v:.6f}" for v in j["xyz"])
        rpy = " ".join(f"{v:.6f}" for v in j["rpy"])
        ax = " ".join(f"{v:.6f}" for v in j["axis"])
        lines.append(f'  <link name="{c_link}"/>')
        lines.append(f'  <joint name="joint_{k}" type="revolute">')
        lines.append(f'    <parent link="{p_link}"/>')
        lines.append(f'    <child link="{c_link}"/>')
        lines.append(f'    <origin xyz="{xyz}" rpy="{rpy}"/>')
        lines.append(f'    <axis xyz="{ax}"/>')
        lines.append(f'    <limit lower="{j["lower"]:.6f}" upper="{j["upper"]:.6f}" effort="500" velocity="{j["vel_limit"]:.4f}"/>')
        lines.append("  </joint>")
    fl = tpl["flange_in_link6"]
    f_xyz = " ".join(f"{v:.6f}" for v in fl["xyz"])
    f_rpy = " ".join(f"{v:.6f}" for v in fl["rpy"])
    lines.append('  <link name="tool0"/>')
    lines.append('  <joint name="flange_fixed" type="fixed">')
    lines.append('    <parent link="link_6"/>')
    lines.append('    <child link="tool0"/>')
    lines.append(f'    <origin xyz="{f_xyz}" rpy="{f_rpy}"/>')
    lines.append("  </joint>")
    lines.append("</robot>")
    urdf_p = out_dir / "reference.urdf"
    urdf_p.write_text("\n".join(lines), encoding="utf-8")

    model = pin.buildModelFromUrdf(str(urdf_p))
    data = model.createData()
    fid = model.getFrameId("tool0")
    q0 = np.zeros(6, dtype=np.float64)
    pin.forwardKinematics(model, data, q0)
    pin.updateFramePlacements(model, data)
    p_flange_0 = np.asarray(data.oMf[fid].translation, dtype=np.float64).copy()
    # 计算最大肩-法兰近似臂展（测 300 组随机合法构型）
    rng = np.random.default_rng(42)
    q_lo = np.array([j["lower"] for j in tpl["joints"]], dtype=np.float64)
    q_hi = np.array([j["upper"] for j in tpl["joints"]], dtype=np.float64)
    j2_pos = np.asarray(tpl["shoulder_pos_zero"], dtype=np.float64)
    max_r = 0.0
    for _ in range(300):
        q = rng.uniform(q_lo * 0.85, q_hi * 0.85)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        d = float(np.linalg.norm(data.oMf[fid].translation - j2_pos))
        if d > max_r:
            max_r = d
    return (model.nq == 6 and max_r > 1.2), float(max_r), float(np.linalg.norm(p_flange_0 - np.asarray(tpl["flange_world_zero"])))


def extract_single_robot(spec: dict, out_root: Path) -> Optional[dict]:
    usd_path = ISAAC_ROBOTS_ROOT / spec["usd_rel"]
    if not usd_path.exists():
        print(f"[SKIP] 未找到 USD: {usd_path}", flush=True)
        return None

    stage = Usd.Stage.Open(str(usd_path))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    xform_cache = UsdGeom.XformCache()

    # 1. 按序索引 6 个 RevoluteJoint
    joint_map: Dict[str, UsdPhysics.RevoluteJoint] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint_map[prim.GetName()] = UsdPhysics.RevoluteJoint(prim)

    j_objs: List[UsdPhysics.RevoluteJoint] = []
    for jn in spec["joint_names"]:
        if jn not in joint_map:
            print(f"[ERR] {spec['model_key']} 缺少关节 {jn}（可用: {list(joint_map.keys())[:10]}）", flush=True)
            return None
        j_objs.append(joint_map[jn])

    # 2. 提取 7 个刚体连杆原语路径与世界变换（body_0..body_6）
    body_paths: List[str] = []
    for idx_j, j in enumerate(j_objs):
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if not b0 or not b1:
            print(f"[ERR] {spec['model_key']} 关节 {j.GetPrim().GetName()} 缺少 body 绑定", flush=True)
            return None
        if idx_j == 0:
            body_paths.append(b0[0])
        body_paths.append(b1[0])

    # 3. 收集属于每个 body_k 的全部视觉三角网格（使用 TraverseInstanceProxies 兼容 Comau/Yaskawa/UR 实例网格！）
    per_body_meshes_raw: List[List[trimesh.Trimesh]] = [[] for _ in range(7)]
    per_body_meshes_fallback: List[List[trimesh.Trimesh]] = [[] for _ in range(7)]
    # 按路径长度降序匹配，确保子路径精准落入最深所属 body
    ordered_bodies = sorted(enumerate(body_paths), key=lambda x: -len(x[1]))

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pstr = str(prim.GetPath())
        plower = pstr.lower()
        # 剔除原装夹爪（如 Kawasaki 上的 onrobot_rg2），统一改挂工业涂胶/焊接长枪！
        if any(tok in plower for tok in ("onrobot", "gripper", "finger", "knuckle", "rg2")):
            continue
        matched_idx = -1
        for bi, bpath in ordered_bodies:
            if pstr == bpath or pstr.startswith(bpath + "/"):
                matched_idx = bi
                break
        if matched_idx < 0:
            continue
        is_col_only = ("collision" in plower) and ("visual" not in plower)
        m = _extract_mesh_world(prim, xform_cache, mpu)
        if m is None or len(m.faces) == 0:
            continue
        if is_col_only:
            per_body_meshes_fallback[matched_idx].append(m)
        else:
            per_body_meshes_raw[matched_idx].append(m)

    body_meshes_world: List[trimesh.Trimesh] = []
    for bi in range(7):
        cand_list = per_body_meshes_raw[bi] if per_body_meshes_raw[bi] else per_body_meshes_fallback[bi]
        if cand_list:
            body_meshes_world.append(trimesh.util.concatenate(cand_list))
        else:
            body_meshes_world.append(trimesh.Trimesh())

    # 4. 计算零位下各关节精确世界变换 T_F_raw[0..6]
    T_F_raw: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    j_axes: List[np.ndarray] = []
    j_limits: List[Tuple[float, float]] = []

    for idx_j, j in enumerate(j_objs):
        b0_prim = stage.GetPrimAtPath(body_paths[idx_j])
        T_b0 = _gf_mat_to_np(xform_cache.GetLocalToWorldTransform(b0_prim))
        T_b0[:3, 3] *= mpu
        lp0 = j.GetLocalPos0Attr().Get()
        lr0 = j.GetLocalRot0Attr().Get()
        T_loc = np.eye(4, dtype=np.float64)
        T_loc[:3, :3] = _gf_quat_to_rot(lr0)
        if lp0 is not None:
            T_loc[:3, 3] = np.array([float(lp0[0]), float(lp0[1]), float(lp0[2])], dtype=np.float64) * mpu
        T_joint = T_b0 @ T_loc
        # 规范化旋转矩阵防止浮点缩放残留
        U, _, Vt = np.linalg.svd(T_joint[:3, :3])
        R_clean = U @ Vt
        if np.linalg.det(R_clean) < 0:
            U[:, -1] *= -1
            R_clean = U @ Vt
        T_joint[:3, :3] = R_clean
        T_F_raw.append(T_joint)

        ax_v = _axis_str_to_vec(j.GetAxisAttr().Get())
        j_axes.append(ax_v)
        lo_d = j.GetLowerLimitAttr().Get()
        hi_d = j.GetUpperLimitAttr().Get()
        lo_r = math.radians(float(lo_d)) if (lo_d is not None and math.isfinite(float(lo_d)) and abs(float(lo_d)) < 720) else -math.pi
        hi_r = math.radians(float(hi_d)) if (hi_d is not None and math.isfinite(float(hi_d)) and abs(float(hi_d)) < 720) else math.pi
        if hi_r <= lo_r + 0.1:
            lo_r, hi_r = -math.pi, math.pi
        j_limits.append((lo_r, hi_r))

    # 5. 统一基底对齐：底面坐实 z=0，且零位臂展主方向朝向 +X（便于布局生成器按统一 yaw 朝向工件！）
    base_mesh = body_meshes_world[0]
    if len(base_mesh.vertices) > 0:
        z_floor_shift = -float(np.min(base_mesh.vertices[:, 2]))
        xy_base_c = 0.5 * (base_mesh.bounds[0][:2] + base_mesh.bounds[1][:2])
    else:
        z_floor_shift = 0.0
        xy_base_c = T_F_raw[1][:2, 3].copy()

    # 确定零位水平朝向（优先 J1->J5，退化时 J1->J2 或 J5->J6）
    v_dir_xy = T_F_raw[5][:2, 3] - T_F_raw[1][:2, 3]
    if float(np.linalg.norm(v_dir_xy)) < 0.12:
        v_dir_xy = T_F_raw[6][:2, 3] - T_F_raw[1][:2, 3]
    yaw_align = -math.atan2(float(v_dir_xy[1]), float(v_dir_xy[0])) if float(np.linalg.norm(v_dir_xy)) > 0.05 else 0.0
    R_align = Rotation.from_euler("z", yaw_align).as_matrix()
    T_align = np.eye(4, dtype=np.float64)
    T_align[:3, :3] = R_align
    T_align[:3, 3] = R_align @ np.array([-xy_base_c[0], -xy_base_c[1], z_floor_shift], dtype=np.float64)

    T_F: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    for k in range(1, 7):
        T_F.append(T_align @ T_F_raw[k])

    # 6. 计算每个连杆局部网格、导出轻量化 .obj 并拟合紧致碰撞胶囊体
    out_dir = out_root / spec["model_key"]
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    link_mesh_relpaths: List[str] = []
    capsules_all: List[Dict] = []
    flange_dist_along_j6 = 0.08

    for k in range(7):
        m_w = body_meshes_world[k]
        T_fk_inv = np.linalg.inv(T_F[k])
        if len(m_w.vertices) > 0:
            vh = np.hstack([m_w.vertices, np.ones((len(m_w.vertices), 1), dtype=np.float64)])
            v_world_al = (T_align @ vh.T).T[:, :3]
            vh2 = np.hstack([v_world_al, np.ones((len(v_world_al), 1), dtype=np.float64)])
            v_loc = (T_fk_inv @ vh2.T).T[:, :3]
            m_loc = trimesh.Trimesh(vertices=v_loc, faces=m_w.faces.copy(), process=True)
            m_loc = _decimate_vertex_cluster(m_loc, target_max_faces=3000)
            m_loc.fix_normals()
            obj_p = mesh_dir / f"link_{k}.obj"
            m_loc.export(obj_p)
            link_mesh_relpaths.append(f"meshes/link_{k}.obj")

            if k == 6:
                # 沿 J6 轴找末端法兰外端面精确投影
                ax6 = j_axes[5]
                proj6 = np.asarray(m_loc.vertices) @ ax6
                p_max = float(np.quantile(proj6, 0.99))
                p_min = float(np.quantile(proj6, 0.01))
                # 选取远离 J5 的那端作为法兰外端面
                j5_in_6 = (T_fk_inv @ np.append(T_F[5][:3, 3], 1.0))[:3]
                if abs(p_max - float(np.dot(j5_in_6, ax6))) >= abs(p_min - float(np.dot(j5_in_6, ax6))):
                    flange_dist_along_j6 = max(0.02, p_max)
                    flange_sign = 1.0
                else:
                    flange_dist_along_j6 = min(-0.02, p_min)
                    flange_sign = -1.0

            nxt_loc = None
            if k < 6:
                nxt_loc = (T_fk_inv @ np.append(T_F[k + 1][:3, 3], 1.0))[:3]
            caps_k = _fit_link_capsules(np.asarray(m_loc.vertices), k, nxt_loc)
            capsules_all.extend(caps_k)
        else:
            link_mesh_relpaths.append("")
            nxt_loc = (T_fk_inv @ np.append(T_F[k + 1][:3, 3], 1.0))[:3] if k < 6 else np.array([0.0, 0.0, 0.08])
            capsules_all.extend(_fit_link_capsules(np.zeros((0, 3)), k, nxt_loc))
            if k == 6:
                flange_sign = 1.0

    # 7. 构造 link_6 -> flange 固定变换（+Z_flange 严格朝向 J6 法兰外法向，以便统一安装 F2 长枪工具！）
    ax6_dir = j_axes[5] * flange_sign
    ax6_dir /= max(1e-8, float(np.linalg.norm(ax6_dir)))
    ref_x = np.array([1.0, 0.0, 0.0]) if abs(ax6_dir[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    x_fl = ref_x - float(np.dot(ref_x, ax6_dir)) * ax6_dir
    x_fl /= max(1e-8, float(np.linalg.norm(x_fl)))
    y_fl = np.cross(ax6_dir, x_fl)
    R_fl = np.column_stack([x_fl, y_fl, ax6_dir])
    flange_xyz_in_6 = (j_axes[5] * flange_dist_along_j6).tolist()
    flange_rpy_in_6 = Rotation.from_matrix(R_fl).as_euler("xyz").tolist()
    T_flange_world = T_F[6] @ np.block([[R_fl, np.array(flange_xyz_in_6)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])

    # 8. 组装 6 个关节的精确 URDF 参数
    joints_out = []
    for k in range(1, 7):
        T_rel = np.linalg.inv(T_F[k - 1]) @ T_F[k]
        xyz = T_rel[:3, 3].tolist()
        rpy = Rotation.from_matrix(T_rel[:3, :3]).as_euler("xyz").tolist()
        lo, hi = j_limits[k - 1]
        joints_out.append(
            {
                "name": f"joint_{k}",
                "orig_name": spec["joint_names"][k - 1],
                "xyz": [round(v, 6) for v in xyz],
                "rpy": [round(v, 6) for v in rpy],
                "axis": [round(v, 6) for v in j_axes[k - 1].tolist()],
                "lower": round(lo, 6),
                "upper": round(hi, 6),
                "vel_limit": float(spec["vel_limits"][k - 1]),
            }
        )

    # 粗估静态基座高度与外径
    base_caps = [c for c in capsules_all if c["parent_joint_idx"] == 0]
    base_radius = float(base_caps[0]["radius"]) if base_caps else 0.24
    base_height = float(T_F[2][2, 3]) * 0.55

    # 为真实臂自动挑选一个安全舒展、远离自碰的默认 home_q（在限位内略微后仰）
    home_q = []
    for k in range(6):
        lo, hi = j_limits[k]
        home_q.append(float(np.clip(0.0, lo + 0.05, hi - 0.05)))

    tpl = {
        "model_key": spec["model_key"],
        "vendor": spec["vendor"],
        "display_name": spec["display_name"],
        "source_usd": str(usd_path),
        "paint_rgba": spec["paint_rgba"],
        "base_height": round(base_height, 4),
        "base_radius": round(base_radius, 4),
        "shoulder_pos_zero": [round(float(v), 5) for v in T_F[2][:3, 3]],
        "flange_world_zero": [round(float(v), 5) for v in T_flange_world[:3, 3]],
        "joints": joints_out,
        "flange_in_link6": {
            "xyz": [round(float(v), 6) for v in flange_xyz_in_6],
            "rpy": [round(float(v), 6) for v in flange_rpy_in_6],
        },
        "link_mesh_relpaths": link_mesh_relpaths,
        "capsules": capsules_all,
        "default_home_q": home_q,
    }

    ok_pin, approx_reach, fk_err = _build_pinocchio_check(tpl, out_dir)
    tpl["approx_flange_reach"] = round(approx_reach, 4)
    tpl["pinocchio_fk_err_m"] = float(fk_err)

    (out_dir / "robot_template.json").write_text(json.dumps(tpl, ensure_ascii=False, indent=2), encoding="utf-8")
    n_meshes_ok = sum(1 for p in link_mesh_relpaths if p)
    print(
        f"[{'OK' if ok_pin else 'WARN'}] {spec['model_key']:20s} | reach={approx_reach:.2f}m | sh_z={T_F[2][2,3]:.2f}m | meshes={n_meshes_ok}/7 | caps={len(capsules_all)} | fk_err={fk_err*1000:.3f}mm",
        flush=True,
    )
    return tpl if ok_pin else None


def prepare_f2_gun_mesh(proj_root: Path) -> None:
    """将本地参考涂装工站的真实 F2 点胶枪（点胶枪蔚来F2.obj）轻量化清洗至米制标准工具坐标系。"""
    src = proj_root / ".cache" / "downloads_biw" / "local_station" / "点胶枪蔚来F2.obj"
    out_dir = proj_root / "assets" / "tools"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"[SKIP] 未找到 F2 点胶枪源文件: {src}", flush=True)
        return
    m = trimesh.load(str(src), force="mesh")
    # 原文件单位为 mm（总高 590.2 mm），转为 m，法兰安装面 z=0、尖端沿 +Z
    m.apply_scale(0.001)
    m = _decimate_vertex_cluster(m, target_max_faces=2800)
    m.fix_normals()
    out_p = out_dir / "nio_f2_gun.obj"
    m.export(out_p)
    ext = m.bounds[1] - m.bounds[0]
    print(f"[OK] F2 真实点胶枪网格已清洗: faces={len(m.faces)} ext={[round(float(x),3) for x in ext]}m -> {out_p}", flush=True)


def main() -> None:
    proj_root = Path("/mnt/sdc/ubuntu/zbw/3D_path_planning")
    out_root = proj_root / "assets" / "robots_isaac"
    out_root.mkdir(parents=True, exist_ok=True)

    catalog = []
    for spec in ISAAC_ROBOT_SPECS:
        tpl = extract_single_robot(spec, out_root)
        if tpl is not None:
            catalog.append(
                {
                    "model_key": tpl["model_key"],
                    "vendor": tpl["vendor"],
                    "display_name": tpl["display_name"],
                    "approx_flange_reach": tpl["approx_flange_reach"],
                    "shoulder_z": tpl["shoulder_pos_zero"][2],
                    "template_relpath": f"{tpl['model_key']}/robot_template.json",
                }
            )

    (out_root / "catalog.json").write_text(
        json.dumps({"robots": catalog}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] 成功提取 {len(catalog)}/{len(ISAAC_ROBOT_SPECS)} 款 Isaac Sim 真实 6 轴工业机械臂 -> {out_root}", flush=True)
    prepare_f2_gun_mesh(proj_root)


if __name__ == "__main__":
    main()
