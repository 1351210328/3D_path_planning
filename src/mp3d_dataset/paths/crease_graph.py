"""
MP3D-Synth v4.1 通用 3D 结构折痕与接缝图引擎（Universal Crease & Structural Seam Graph Engine）。

以真实 `涂装工站`（NIO Hercules 整车 67.16m PVC 胶条 + L1_ISS 4 机 27.54m 166 段实测）为定量标尺，
彻底解决旧版 v4 “短巧克力棒化 + 面板正中央随机撒点”问题，且不依赖汽车硬编码、通用适配任意 3D 网格
（真实薄壁冲压白车身 / 程序化白车身 / 多舱工业 CSG / 光滑奇异 SDF）：

1. 三源通用结构特征边提取（焊接容差 4mm，兼容薄壁冲压件未焊缝与翻面法向）：
   - 尖锐二面角折痕边（折叠法向夹角 >= 22°）：自动捕获底板-门槛接缝、地板横纵梁、门窗/尾门框、
     车顶流水槽、轮罩棱线以及工业 CSG 全部舱壁-底板-隔框交线；
   - 自由边界/法兰边（单邻面边）与三面汇交 T 型边（>=3 邻面边）；
   - 高离散曲率/法向散度脊谷链（当平滑奇异 SDF 尖锐折边不足时，自动提取凹谷与结构肋脊线）；
   - 融合显式注册的 InteriorCornerZone 结构二面角骨架。
2. 多形态可控折痕链追踪（CreaseChainTracer）：
   - 彻底取消“遇折角即 break 截断”，改为在折痕交汇节点主动按目标形态执行 55°~125° 转向，
     稳定生成五类工业形态：`straight`、`smooth_arc`、`L_bend`、`U_or_Z_bend`、`multi_bend_3D`；
   - 支持双向生长与 <=85mm 微断缝桥接，原生提取 1.00~2.40m 超长骨干接缝（L4）以及
     L3（0.45~1.00m）、L2（0.18~0.45m）、L1（0.06~0.18m）四级重尾多尺度路径！
3. 精确路径形态分类器（classify_path_morphology）：
   - 采用与涂装工站测绘完全一致的曲折度、尖拐角数、累计转角与共面度判据，便于 1:1 验收对齐。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..schema import InteriorCornerZone, PortalSpec
from ..witness.collision import WorkpieceCoalCollider
from .surface_seams import INTERIOR_ZONES, SURFACE_ZONES, SurfaceQueryHelper

LENGTH_TIERS = ("L4_backbone", "L3_long", "L2_medium", "L1_short")

# 四级长度尺度边界（m）：严格对齐涂装工站重尾帕累托分布
LENGTH_TIER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "L4_backbone": (1.00, 2.40),
    "L3_long": (0.45, 1.00),
    "L2_medium": (0.18, 0.45),
    "L1_short": (0.06, 0.18),
}

# 各长度层级的目标形态抽样概率（确保按总长度统计非直线比例稳定落在 55%~68%，对齐涂装工站 61.5%！）
TIER_MORPHOLOGY_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    "L4_backbone": [
        ("straight", 0.24),
        ("smooth_arc", 0.24),
        ("L_bend", 0.18),
        ("U_or_Z_bend", 0.18),
        ("multi_bend_3D", 0.16),
    ],
    "L3_long": [
        ("straight", 0.22),
        ("smooth_arc", 0.24),
        ("L_bend", 0.24),
        ("U_or_Z_bend", 0.18),
        ("multi_bend_3D", 0.12),
    ],
    "L2_medium": [
        ("straight", 0.40),
        ("smooth_arc", 0.24),
        ("L_bend", 0.24),
        ("U_or_Z_bend", 0.12),
    ],
    "L1_short": [
        ("straight", 0.68),
        ("smooth_arc", 0.18),
        ("L_bend", 0.14),
    ],
}


def classify_length_tier(length_m: float) -> str:
    """将路径物理弧长归入 L1~L4 四级尺度标签。"""
    if length_m >= 1.00:
        return "L4_backbone"
    if length_m >= 0.45:
        return "L3_long"
    if length_m >= 0.18:
        return "L2_medium"
    return "L1_short"


def classify_path_morphology(positions: np.ndarray) -> Tuple[str, float, float, int]:
    """
    与涂装工站测绘完全同口径的 3D 路径几何形态分类器。

    返回：(shape_class, tortuosity, total_turn_deg, n_sharp_bends)
    shape_class ∈ {"straight", "smooth_arc", "L_bend", "U_or_Z_bend", "multi_bend_3D"}
    """
    pts = np.asarray(positions, dtype=np.float64)
    if len(pts) < 3:
        return "straight", 1.0, 0.0, 0

    diffs = np.diff(pts, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    arc_len = float(np.sum(seglens))
    if arc_len < 1e-5:
        return "straight", 1.0, 0.0, 0
    chord_len = float(np.linalg.norm(pts[-1] - pts[0]))
    tort = arc_len / max(chord_len, 1e-6)

    # 先按 ~6~8cm 尺度抽稀计算真实宏观拐角，屏蔽三角网格 2cm 级别微抖动
    step_macro = min(0.085, max(0.032, arc_len / max(4.0, min(18.0, arc_len / 0.075))))
    arc_cum = np.concatenate([[0.0], np.cumsum(seglens)])
    n_macro = max(3, int(round(arc_len / step_macro)) + 1)
    s_macro = np.linspace(0.0, arc_len, n_macro)
    pm = np.column_stack([np.interp(s_macro, arc_cum, pts[:, d]) for d in range(3)])

    vecs = np.diff(pm, axis=0)
    vnorms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = vnorms[:, 0] > 1e-5
    vecs = vecs[valid] / np.maximum(vnorms[valid], 1e-8)
    if len(vecs) < 2:
        return "straight", tort, 0.0, 0

    dots = np.clip(np.sum(vecs[:-1] * vecs[1:], axis=1), -1.0, 1.0)
    turns_deg = np.rad2deg(np.arccos(dots))
    total_turn = float(np.sum(turns_deg))
    max_turn = float(np.max(turns_deg))

    # 统计分离的尖锐拐角簇（将跨 2 个相邻微段的单次 90° 拐角合并计为 1 次拐角！）
    sharp_mask = turns_deg >= 26.0
    n_sharp = 0
    cluster_angles: List[float] = []
    cur_ang = 0.0
    for k, is_s in enumerate(sharp_mask):
        if is_s:
            cur_ang += float(turns_deg[k])
        else:
            if cur_ang >= 34.0:
                n_sharp += 1
                cluster_angles.append(cur_ang)
            cur_ang = 0.0
    if cur_ang >= 34.0:
        n_sharp += 1
        cluster_angles.append(cur_ang)

    # 三维非平面度（最小主轴奇异值 / 最大主轴奇异值）
    centered = pm - pm.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(centered, full_matrices=False)
    planarity = float(sv[2] / max(sv[0], 1e-6)) if len(sv) >= 3 else 0.0

    max_cluster = max(cluster_angles) if cluster_angles else max_turn
    if n_sharp >= 3 or (n_sharp >= 2 and planarity >= 0.055) or (total_turn >= 165.0 and planarity >= 0.06):
        shape = "multi_bend_3D"
    elif n_sharp == 2 or (tort >= 1.22 and total_turn >= 108.0):
        shape = "U_or_Z_bend"
    elif n_sharp == 1 and max_cluster >= 38.0:
        shape = "L_bend"
    elif tort >= 1.035 or total_turn >= 28.0:
        shape = "smooth_arc"
    else:
        shape = "straight"

    return shape, float(tort), float(total_turn), int(n_sharp)


@dataclass
class CreaseEntry:
    """结构折痕图上某个带自由法向、内凹二面角属性与语义分区标签的可用节点视角。"""

    node_id: int
    pos: np.ndarray                 # (3,) 工件表面折痕位置
    free_normal: np.ndarray         # (3,) 指向自由空域的二面角角平分法向（离缝偏移方向）
    zone: str                       # 6 大语义表面区之一
    is_sharp_crease: bool           # True: 二面角/边界/T型/注册角; False: 光滑脊谷线
    dihedral_deg: float             # 局部折叠二面角（°）
    is_concave_dihedral: bool = False  # v5.1 True 表示经切平面双向探针证实的真正内凹直角/锐角接缝！
    concave_angle_deg: float = 180.0   # v5.1 实测内凹张角（°，越小越尖锐，<=95° 为直角/锐角！）
    is_portal_rim: bool = False        # v5.1 True 表示位于开放窗框/门框边缘（常规抽样降权！）


class CreaseSeamGraph:
    """
    通用 3D 结构折痕与接缝骨架图（Crease & Structural Seam Graph）。

    在任意三角网格上 0.15~0.45 秒内提取出底板-门槛接缝、横纵梁折角、门窗/尾门法兰边、
    车顶流水槽、工业 CSG 舱壁交线与光滑奇异 SDF 凹谷脊线，并支持按 4 级尺度与 5 类形态追踪。
    """

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        surf_helper: SurfaceQueryHelper,
        body_min: np.ndarray,
        body_max: np.ndarray,
        portals: List[PortalSpec],
        wp_collider: Optional[WorkpieceCoalCollider],
        rng: np.random.Generator,
        corner_zones: Optional[List[InteriorCornerZone]] = None,
        weld_tol_m: float = 0.004,
        dihedral_deg_thresh: float = 22.0,
        condense_voxel_m: float = 0.038,
        max_nodes: int = 4200,
    ) -> None:
        self.body_min = np.asarray(body_min, dtype=np.float64)
        self.body_max = np.asarray(body_max, dtype=np.float64)
        self.center = 0.5 * (self.body_min + self.body_max)
        self.extents = np.maximum(self.body_max - self.body_min, 0.25)
        self.surf_helper = surf_helper
        self.wp_collider = wp_collider
        self.portals = list(portals)

        self.node_pos: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.node_is_sharp: np.ndarray = np.zeros((0,), dtype=bool)
        self.node_dihedral: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.node_is_junction: np.ndarray = np.zeros((0,), dtype=bool)
        self.eff_voxel_m: float = condense_voxel_m
        self.adj: List[List[int]] = []
        self.node_tree: Optional[cKDTree] = None

        # 每个节点对应的所有合法自由侧视角（薄壁白车身单节点可能同时拥有内壁与外壁两面！）
        self.entries: List[CreaseEntry] = []
        self.node_entries: Dict[int, List[int]] = {}
        self.entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.backbone_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.junction_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.concave_entries: List[int] = []
        self.concave_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.comp_span: np.ndarray = np.zeros((0,), dtype=np.float64)

        if mesh is None or len(mesh.faces) < 12 or len(mesh.vertices) < 8:
            return

        self._extract_and_condense(
            mesh=mesh,
            corner_zones=corner_zones or [],
            weld_tol_m=weld_tol_m,
            dihedral_deg_thresh=dihedral_deg_thresh,
            condense_voxel_m=condense_voxel_m,
            max_nodes=max_nodes,
            rng=rng,
        )
        if len(self.node_pos) < 8:
            return
        self._classify_nodes(rng=rng)
        self._compute_component_spans()

    def _extract_and_condense(
        self,
        mesh: trimesh.Trimesh,
        corner_zones: List[InteriorCornerZone],
        weld_tol_m: float,
        dihedral_deg_thresh: float,
        condense_voxel_m: float,
        max_nodes: int,
        rng: np.random.Generator,
    ) -> None:
        V = np.asarray(mesh.vertices, dtype=np.float64)
        F = np.asarray(mesh.faces, dtype=np.int64)
        FN = np.asarray(mesh.face_normals, dtype=np.float64)
        fn_norm = np.linalg.norm(FN, axis=1, keepdims=True)
        FN = FN / np.maximum(fn_norm, 1e-8)

        # 1. 4mm 空间网格拓扑焊接（解决冲压薄壁件不同钣金分片间顶点未焊接问题！）
        q_xyz = np.round(V / weld_tol_m).astype(np.int64)
        _, uniq_first, inv = np.unique(q_xyz, axis=0, return_index=True, return_inverse=True)
        n_w = len(uniq_first)
        V_w = np.zeros((n_w, 3), dtype=np.float64)
        counts_v = np.bincount(inv, minlength=n_w).astype(np.float64)
        for d in range(3):
            V_w[:, d] = np.bincount(inv, weights=V[:, d], minlength=n_w) / np.maximum(counts_v, 1.0)

        F_w = inv[F]
        valid_f = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 0] != F_w[:, 2])
        F_w = F_w[valid_f]
        FN_w = FN[valid_f]
        if len(F_w) == 0:
            return

        # 2. 向量化构造全部无向边 -> 邻接面映射
        e01 = np.sort(F_w[:, [0, 1]], axis=1)
        e12 = np.sort(F_w[:, [1, 2]], axis=1)
        e20 = np.sort(F_w[:, [2, 0]], axis=1)
        all_edges = np.vstack([e01, e12, e20])
        edge_face_ids = np.tile(np.arange(len(F_w), dtype=np.int64), 3)

        keys = all_edges[:, 0] * np.int64(n_w) + all_edges[:, 1]
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        edges_s = all_edges[order]
        fids_s = edge_face_ids[order]

        _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
        uniq_edges = edges_s[idx_start]

        # 源 A：尖锐二面角折痕边（折叠法向夹角 >= 22°，对翻面法向天然免疫！）
        cos_thresh = float(np.cos(np.deg2rad(dihedral_deg_thresh)))
        mask_c2 = counts == 2
        idx_c2 = idx_start[mask_c2]
        f_a = fids_s[idx_c2]
        f_b = fids_s[idx_c2 + 1]
        dots_abs = np.clip(np.abs(np.sum(FN_w[f_a] * FN_w[f_b], axis=1)), 0.0, 1.0)
        angles_c2 = np.rad2deg(np.arccos(dots_abs))
        sharp_c2_edges = uniq_edges[mask_c2][dots_abs <= cos_thresh]
        sharp_c2_angs = angles_c2[dots_abs <= cos_thresh]

        # 源 B：自由边界/法兰边（count == 1）与三面汇交 T 型板缝（count >= 3）
        bnd_edges = uniq_edges[counts == 1]
        tjunc_edges = uniq_edges[counts >= 3]

        feat_edges_list: List[np.ndarray] = []
        feat_sharp_list: List[np.ndarray] = []
        feat_ang_list: List[np.ndarray] = []

        if len(sharp_c2_edges) > 0:
            feat_edges_list.append(sharp_c2_edges)
            feat_sharp_list.append(np.ones(len(sharp_c2_edges), dtype=bool))
            feat_ang_list.append(sharp_c2_angs)
        if len(tjunc_edges) > 0:
            feat_edges_list.append(tjunc_edges)
            feat_sharp_list.append(np.ones(len(tjunc_edges), dtype=bool))
            feat_ang_list.append(np.full(len(tjunc_edges), 85.0, dtype=np.float64))
        if len(bnd_edges) > 0:
            feat_edges_list.append(bnd_edges)
            feat_sharp_list.append(np.ones(len(bnd_edges), dtype=bool))
            feat_ang_list.append(np.full(len(bnd_edges), 70.0, dtype=np.float64))

        total_sharp_edges = sum(len(x) for x in feat_edges_list)
        sharp_edge_frac = float(total_sharp_edges) / max(1.0, float(len(uniq_edges)))

        # 源 C（v5 升级）：有符号离散平均曲率（Signed Mean Curvature）凹谷/凸脊与法向散度联合提取！
        # 当模型为光滑 C2 圆角冲压壳体或奇异 SDF（锐角边比例偏低或总数 < 4500）时自动互补激活，
        # 优先锁定内凹圆角谷底（h_signed > 0：内底角/顶角/座椅滑轨槽底）与显著凸脊（包边/腰线）！
        if total_sharp_edges < 4500 or sharp_edge_frac < 0.045:
            u_e = uniq_edges[:, 0]
            v_e = uniq_edges[:, 1]
            deg = np.bincount(u_e, minlength=n_w) + np.bincount(v_e, minlength=n_w)
            nb_sum = np.zeros_like(V_w)
            for d in range(3):
                nb_sum[:, d] = (
                    np.bincount(u_e, weights=V_w[v_e, d], minlength=n_w)
                    + np.bincount(v_e, weights=V_w[u_e, d], minlength=n_w)
                )
            nb_mean = nb_sum / np.maximum(deg[:, None], 1.0)
            lap_vec = nb_mean - V_w  # 指向邻域质心：凹谷处与朝外法向同向！
            lap_mag = np.linalg.norm(lap_vec, axis=1)

            v_nsum = np.zeros_like(V_w)
            v_ncnt = np.zeros(n_w, dtype=np.float64)
            for corner_k in range(3):
                vid_k = F_w[:, corner_k]
                v_ncnt += np.bincount(vid_k, minlength=n_w)
                for d in range(3):
                    v_nsum[:, d] += np.bincount(vid_k, weights=FN_w[:, d], minlength=n_w)
            v_nlen = np.linalg.norm(v_nsum, axis=1)
            n_coherence = v_nlen / np.maximum(v_ncnt, 1.0)
            n_div = np.clip(1.0 - n_coherence, 0.0, 1.0)
            v_nunit = v_nsum / np.maximum(v_nlen[:, None], 1e-8)

            # 有符号曲率加权：内凹圆角折谷（h_signed > 0）赋予 1.45x 权重，凸棱赋予 0.85x 权重！
            h_signed = np.sum(lap_vec * v_nunit, axis=1)
            signed_mag = 1.45 * np.maximum(h_signed, 0.0) + 0.85 * np.maximum(-h_signed, 0.0) + 0.35 * lap_mag

            curv_score = (signed_mag / max(float(np.percentile(signed_mag, 90)), 1e-6)) + 1.65 * (
                n_div / max(float(np.percentile(n_div, 90)), 1e-6)
            )
            pct_thr = 74.0 if (total_sharp_edges < 1100 or sharp_edge_frac < 0.025) else 82.0
            thr_c = float(np.percentile(curv_score, pct_thr))
            thr_hi = float(np.percentile(curv_score, 84.0))
            hi_v = curv_score >= thr_c
            ridge_mask = hi_v[u_e] & hi_v[v_e]
            ridge_edges = uniq_edges[ridge_mask]
            if len(ridge_edges) > 0:
                feat_edges_list.append(ridge_edges)
                # 曲率显著的 C2 圆角凹谷或高曲率肋脊均标记为结构特征边，确保高分光滑网格内腔折痕充分入图！
                strong_val = (
                    ((h_signed[ridge_edges[:, 0]] + h_signed[ridge_edges[:, 1]]) > 0.0)
                    | (0.5 * (curv_score[ridge_edges[:, 0]] + curv_score[ridge_edges[:, 1]]) >= thr_hi)
                )
                feat_sharp_list.append(strong_val)
                ridge_angs = np.clip(
                    np.rad2deg(
                        np.arccos(
                            np.clip(1.0 - 0.5 * (n_div[ridge_edges[:, 0]] + n_div[ridge_edges[:, 1]]), 0.0, 1.0)
                        )
                    )
                    * 2.2,
                    20.0,
                    78.0,
                )
                feat_ang_list.append(ridge_angs)

        # 3. 过滤底部地面/滑撬支腿噪点（z < z_floor + 0.014）并将全部特征边压缩至 ~38mm 体素骨架图！
        z_cut = float(self.body_min[2] + 0.014)
        if feat_edges_list:
            fe_all = np.vstack(feat_edges_list)
            fs_all = np.concatenate(feat_sharp_list)
            fa_all = np.concatenate(feat_ang_list)
            pa = V_w[fe_all[:, 0]]
            pb = V_w[fe_all[:, 1]]
            keep_z = (pa[:, 2] >= z_cut) & (pb[:, 2] >= z_cut)
            pa = pa[keep_z]
            pb = pb[keep_z]
            fs_all = fs_all[keep_z]
            fa_all = fa_all[keep_z]
        else:
            pa = np.zeros((0, 3), dtype=np.float64)
            pb = np.zeros((0, 3), dtype=np.float64)
            fs_all = np.zeros((0,), dtype=bool)
            fa_all = np.zeros((0,), dtype=np.float64)

        # 源 D：注入程序化 BIW / CSG 显式注册的黄金 InteriorCornerZone 结构二面角线（每 38mm 插值细分）
        cz_pa: List[np.ndarray] = []
        cz_pb: List[np.ndarray] = []
        for cz in corner_zones:
            pts_seq = [np.asarray(cz.p0, dtype=np.float64)]
            if cz.l_bend_point is not None:
                pts_seq.append(np.asarray(cz.l_bend_point, dtype=np.float64))
            pts_seq.append(np.asarray(cz.p1, dtype=np.float64))
            for k in range(len(pts_seq) - 1):
                seg = pts_seq[k + 1] - pts_seq[k]
                slen = float(np.linalg.norm(seg))
                n_sub = max(1, int(np.ceil(slen / condense_voxel_m)))
                ts = np.linspace(0.0, 1.0, n_sub + 1)
                chain = pts_seq[k][None, :] + ts[:, None] * seg[None, :]
                for m in range(n_sub):
                    if chain[m, 2] >= z_cut and chain[m + 1, 2] >= z_cut:
                        cz_pa.append(chain[m])
                        cz_pb.append(chain[m + 1])

        if cz_pa:
            pa = np.vstack([pa, np.asarray(cz_pa, dtype=np.float64)]) if len(pa) else np.asarray(cz_pa, dtype=np.float64)
            pb = np.vstack([pb, np.asarray(cz_pb, dtype=np.float64)]) if len(pb) else np.asarray(cz_pb, dtype=np.float64)
            fs_all = np.concatenate([fs_all, np.ones(len(cz_pa), dtype=bool)])
            fa_all = np.concatenate([fa_all, np.full(len(cz_pa), 90.0, dtype=np.float64)])

        if len(pa) == 0:
            return

        # 3.5 对长锐角特征边（如 CSG/程序化板件 0.3~2.0m 整边）按 condense_voxel_m 均匀细分，确保整条棱线零遗漏！
        seg_lens_raw = np.linalg.norm(pb - pa, axis=1)
        long_mask = seg_lens_raw > (condense_voxel_m * 1.35)
        if np.any(long_mask):
            keep_short = ~long_mask
            sub_pa = [pa[keep_short]] if np.any(keep_short) else []
            sub_pb = [pb[keep_short]] if np.any(keep_short) else []
            sub_fs = [fs_all[keep_short]] if np.any(keep_short) else []
            sub_fa = [fa_all[keep_short]] if np.any(keep_short) else []
            l_pa = pa[long_mask]
            l_pb = pb[long_mask]
            l_fs = fs_all[long_mask]
            l_fa = fa_all[long_mask]
            l_len = seg_lens_raw[long_mask]
            for idx_l in range(len(l_pa)):
                n_s = max(2, min(80, int(np.ceil(float(l_len[idx_l]) / condense_voxel_m))))
                ts = np.linspace(0.0, 1.0, n_s + 1)
                ch = l_pa[idx_l][None, :] + ts[:, None] * (l_pb[idx_l] - l_pa[idx_l])[None, :]
                sub_pa.append(ch[:-1])
                sub_pb.append(ch[1:])
                sub_fs.append(np.full(n_s, bool(l_fs[idx_l]), dtype=bool))
                sub_fa.append(np.full(n_s, float(l_fa[idx_l]), dtype=np.float64))
            pa = np.vstack(sub_pa)
            pb = np.vstack(sub_pb)
            fs_all = np.concatenate(sub_fs)
            fa_all = np.concatenate(sub_fa)

        # 4. 38mm 空间体素聚类压缩：消除 5mm 三角网微锯齿，凝炼出干净平滑的 3D 结构骨架图！
        vox_a = np.round(pa / condense_voxel_m).astype(np.int64)
        vox_b = np.round(pb / condense_voxel_m).astype(np.int64)
        vox_all = np.vstack([vox_a, vox_b])
        pts_all = np.vstack([pa, pb])
        shp_all = np.concatenate([fs_all, fs_all])
        ang_all = np.concatenate([fa_all, fa_all])

        _, uniq_idx, inv_vox = np.unique(vox_all, axis=0, return_index=True, return_inverse=True)
        n_nodes = len(uniq_idx)
        n_e = len(pa)
        id_a = inv_vox[:n_e]
        id_b = inv_vox[n_e:]

        node_pos = np.zeros((n_nodes, 3), dtype=np.float64)
        cnt_n = np.bincount(inv_vox, minlength=n_nodes).astype(np.float64)
        for d in range(3):
            node_pos[:, d] = np.bincount(inv_vox, weights=pts_all[:, d], minlength=n_nodes) / np.maximum(cnt_n, 1.0)
        node_sharp = np.bincount(inv_vox, weights=shp_all.astype(np.float64), minlength=n_nodes) > 0.5
        node_dihedral = np.bincount(inv_vox, weights=ang_all, minlength=n_nodes) / np.maximum(cnt_n, 1.0)

        eff_voxel = condense_voxel_m
        if n_nodes > max_nodes:
            scale_v = condense_voxel_m * float(np.sqrt(n_nodes / float(max_nodes)))
            eff_voxel = scale_v
            vox_2 = np.round(node_pos / scale_v).astype(np.int64)
            _, u2, inv2 = np.unique(vox_2, axis=0, return_index=True, return_inverse=True)
            n2 = len(u2)
            pos2 = np.zeros((n2, 3), dtype=np.float64)
            cnt2 = np.bincount(inv2, minlength=n2).astype(np.float64)
            for d in range(3):
                pos2[:, d] = np.bincount(inv2, weights=node_pos[:, d], minlength=n2) / np.maximum(cnt2, 1.0)
            shp2 = np.bincount(inv2, weights=node_sharp.astype(np.float64), minlength=n2) > 0.5
            dih2 = np.bincount(inv2, weights=node_dihedral, minlength=n2) / np.maximum(cnt2, 1.0)
            id_a = inv2[id_a]
            id_b = inv2[id_b]
            node_pos, node_sharp, node_dihedral = pos2, shp2, dih2
            n_nodes = n2

        self.eff_voxel_m = float(eff_voxel)
        max_edge_d = max(0.145, eff_voxel * 2.35)
        adj_sets: List[set] = [set() for _ in range(n_nodes)]
        diff_e = np.linalg.norm(node_pos[id_a] - node_pos[id_b], axis=1)
        valid_ge = (id_a != id_b) & (diff_e <= max_edge_d)
        for u, v in zip(id_a[valid_ge].tolist(), id_b[valid_ge].tolist()):
            adj_sets[u].add(v)
            adj_sets[v].add(u)

        # 5. 自适应微断缝自动桥接：按有效体素尺度放大桥接半径，保证 4 万面冲压白车身门槛/顶槽不断链！
        bridge_r = max(0.072, eff_voxel * 1.85)
        tree = cKDTree(node_pos)
        pairs = tree.query_pairs(r=bridge_r)
        for u, v in pairs:
            if v not in adj_sets[u] and len(adj_sets[u]) < 8 and len(adj_sets[v]) < 8:
                adj_sets[u].add(v)
                adj_sets[v].add(u)

        self.node_pos = node_pos
        self.node_is_sharp = node_sharp
        self.node_dihedral = node_dihedral
        self.adj = [sorted(s) for s in adj_sets]
        self.node_tree = tree

        # 检测真正存在 >=48° 非共线分支的结构拐角汇交节点（用于精确锚定 L/U/Z 折角缝！）
        is_junc = np.zeros(n_nodes, dtype=bool)
        for u in range(n_nodes):
            nbs = self.adj[u]
            if len(nbs) < 2:
                continue
            vecs = node_pos[nbs] - node_pos[u][None, :]
            vns = np.linalg.norm(vecs, axis=1, keepdims=True)
            ok_v = vns[:, 0] > 1e-4
            if int(np.sum(ok_v)) < 2:
                continue
            uv = vecs[ok_v] / vns[ok_v]
            # 只要存在两邻边夹角在 [48°, 132°]（|cos| <= 0.67），即为真实结构拐点！
            dots = np.abs(uv @ uv.T)
            np.fill_diagonal(dots, 1.0)
            if float(np.min(dots)) <= 0.67:
                is_junc[u] = True
        self.node_is_junction = is_junc

    def _classify_nodes(self, rng: np.random.Generator) -> None:
        """为折痕图上每个节点计算自由侧二面角平分法向，并精准划入 6 大语义表面区！"""
        n_nodes = len(self.node_pos)
        if n_nodes == 0 or self.surf_helper.tree is None:
            return

        bmin, bmax = self.body_min, self.body_max
        center = self.center
        hx, hy = 0.5 * self.extents[0], 0.5 * self.extents[1]
        z_floor = float(bmin[2])
        z_roof = float(bmax[2])
        body_h = max(0.3, z_roof - z_floor)

        p_centers = np.array([p.center for p in self.portals], dtype=np.float64) if self.portals else np.zeros((0, 3))
        if len(p_centers) > 0:
            d_portal = np.min(np.linalg.norm(self.node_pos[:, None, :] - p_centers[None, :, :], axis=2), axis=1)
        else:
            d_portal = np.full(n_nodes, 9.9, dtype=np.float64)

        in_hull = (
            (self.node_pos[:, 0] >= bmin[0] + 0.02)
            & (self.node_pos[:, 0] <= bmax[0] - 0.02)
            & (self.node_pos[:, 1] >= bmin[1] + 0.02)
            & (self.node_pos[:, 1] <= bmax[1] - 0.02)
            & (self.node_pos[:, 2] >= z_floor + 0.015)
            & (self.node_pos[:, 2] <= z_roof - 0.015)
        )

        k_q = min(12, len(self.surf_helper.surf_pts))
        _, nn_idx = self.surf_helper.tree.query(self.node_pos, k=k_q)
        if k_q == 1:
            nn_idx = nn_idx[:, None]

        wp_col = self.wp_collider
        standoff_chk = 0.011
        probe_r = 0.012

        def _is_clear(pt: np.ndarray, nf: np.ndarray) -> bool:
            cand = pt + standoff_chk * nf
            if wp_col is None or not wp_col.has_geometry:
                return True
            if wp_col.capsule_collides(cand, cand + np.array([0.0, 0.0, 1e-4]), 0.0046, 0.0):
                return False
            if wp_col.capsule_collides(pt + 0.003 * nf, cand, 0.0020, 0.0):
                return False
            # 确认枪尖后方有细锥进枪通道（5-10mm 外延 + 细长锥体净空预判）
            if wp_col.capsule_collides(cand + 0.009 * nf, cand + 0.072 * nf, 0.0080, 0.0):
                return False
            return True

        def _ray_hits(origin: np.ndarray, direction: np.ndarray, dist_m: float) -> bool:
            if wp_col is None or not wp_col.has_geometry:
                return False
            return wp_col.capsule_collides(origin + 0.05 * direction, origin + dist_m * direction, probe_r, 0.0)

        def _probe_concave_dihedral(pt: np.ndarray, nf: np.ndarray, node_dih_deg: float) -> Tuple[bool, float]:
            """
            v5.1 通用法向免疫内凹二面角精确探测算子（兼容薄壁翻面冲压白车身 + 水密多腔体 + 奇异体）：
            在离缝点 p_off = pt + s * nf 处，沿垂直于 nf 的切平面内发射 4 组对向射线 (+u_k, -u_k)：
            - 平面/凸角/开放窗框沿切平面均落入空域，零对向命中；
            - 真正内凹直角/锐角（90°、65° 等）处，+u_k 与 -u_k 必然同时命中两侧实体夹壁！
            - 精确内凹张角 θ = arctan(d_+ / s) + arctan(d_- / s)，完全不依赖网格朝向！
            """
            if wp_col is None or not wp_col.has_geometry:
                if node_dih_deg >= 52.0:
                    return True, float(max(55.0, 180.0 - min(node_dih_deg, 125.0)))
                return False, 180.0

            s_off = 0.044
            p_off_c = pt + s_off * nf
            ref = np.array([0.0, 0.0, 1.0]) if abs(nf[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(ref, nf)
            t1 /= max(1e-8, float(np.linalg.norm(t1)))
            t2 = np.cross(nf, t1)

            best_angle = 180.0
            found = False
            r_pr = 0.011
            d_max = 0.112
            # 4 组相隔 45° 的切平面正反对向探针
            for c_ang, s_ang in ((1.0, 0.0), (0.0, 1.0), (0.70710678, 0.70710678), (0.70710678, -0.70710678)):
                u = c_ang * t1 + s_ang * t2
                if not wp_col.capsule_collides(p_off_c + 0.016 * u, p_off_c + d_max * u, r_pr, 0.0):
                    continue
                if not wp_col.capsule_collides(p_off_c - 0.016 * u, p_off_c - d_max * u, r_pr, 0.0):
                    continue
                found = True
                # 两级快速折半距离估角（~1.5us）
                d_pos = 0.095
                if wp_col.capsule_collides(p_off_c + 0.016 * u, p_off_c + 0.044 * u, r_pr, 0.0):
                    d_pos = 0.032
                elif wp_col.capsule_collides(p_off_c + 0.016 * u, p_off_c + 0.070 * u, r_pr, 0.0):
                    d_pos = 0.056
                d_neg = 0.095
                if wp_col.capsule_collides(p_off_c - 0.016 * u, p_off_c - 0.044 * u, r_pr, 0.0):
                    d_neg = 0.032
                elif wp_col.capsule_collides(p_off_c - 0.016 * u, p_off_c - 0.070 * u, r_pr, 0.0):
                    d_neg = 0.056
                theta_deg = float(np.rad2deg(np.arctan(d_pos / s_off) + np.arctan(d_neg / s_off)))
                if theta_deg < best_angle:
                    best_angle = theta_deg
                    if best_angle <= 88.0:
                        break
            return found, best_angle

        # 预缓存孔洞几何参数用于极速判别开放窗框/门框边缘（is_portal_rim）
        p_rim_data = []
        for p in self.portals:
            pc_p = np.asarray(p.center, dtype=np.float64)
            pu_p = np.asarray(p.tangent_u, dtype=np.float64)
            pv_p = np.asarray(p.tangent_v, dtype=np.float64)
            pn_p = np.asarray(p.entry_normal, dtype=np.float64)
            pu_p /= max(1e-8, float(np.linalg.norm(pu_p)))
            pv_p /= max(1e-8, float(np.linalg.norm(pv_p)))
            pn_p /= max(1e-8, float(np.linalg.norm(pn_p)))
            p_rim_data.append((pc_p, pu_p, pv_p, pn_p, 0.5 * float(p.width), 0.5 * float(p.height), p.shape == "circle", max(0.055, 0.5 * float(p.wall_thickness))))

        def _is_on_open_portal_rim(pt: np.ndarray) -> bool:
            for pc_p, pu_p, pv_p, pn_p, hw_p, hh_p, is_circ, wt_h in p_rim_data:
                rel_p = pt - pc_p
                ln_p = abs(float(np.dot(rel_p, pn_p)))
                if ln_p > wt_h + 0.045:
                    continue
                lu_p = abs(float(np.dot(rel_p, pu_p)))
                lv_p = abs(float(np.dot(rel_p, pv_p)))
                if is_circ:
                    d_2d = float(np.hypot(lu_p, lv_p)) - max(hw_p, hh_p)
                else:
                    d_2d = max(lu_p - hw_p, lv_p - hh_p)
                if -0.055 <= d_2d <= 0.068:
                    return True
            return False

        if n_nodes > 3400:
            degs = np.array([len(a) for a in self.adj])
            prio = np.nonzero((degs >= 2) & self.node_is_sharp)[0]
            rest = np.nonzero(~((degs >= 2) & self.node_is_sharp))[0]
            if len(prio) > 2800:
                prio = rng.choice(prio, size=2800, replace=False)
            n_rest = max(0, 3400 - len(prio))
            if len(rest) > n_rest:
                rest = rng.choice(rest, size=n_rest, replace=False)
            eval_ids = np.concatenate([prio, rest])
        else:
            eval_ids = np.arange(n_nodes)

        for nid in eval_ids.tolist():
            if len(self.adj[nid]) == 0:
                continue
            pt = self.node_pos[nid]
            rel = pt - center
            z_frac = (pt[2] - z_floor) / body_h
            inside_box = bool(in_hull[nid])
            dp = float(d_portal[nid])

            nbs = self.surf_helper.surf_normals[nn_idx[nid]]
            n1 = nbs[0]
            abs_dots = np.abs(nbs @ n1)
            k2 = int(np.argmin(abs_dots))
            n2 = nbs[k2]
            cand_dirs: List[np.ndarray] = []
            if float(abs_dots[k2]) < 0.84:
                for s1 in (1.0, -1.0):
                    for s2 in (1.0, -1.0):
                        v = s1 * n1 + s2 * n2
                        vn = float(np.linalg.norm(v))
                        if vn > 0.25:
                            cand_dirs.append(v / vn)
            else:
                n_avg = np.mean(nbs * np.sign(np.where(nbs @ n1 >= 0, 1.0, -1.0))[:, None], axis=0)
                n_avg /= max(1e-8, float(np.linalg.norm(n_avg)))
                cand_dirs.extend([n_avg, -n_avg])

            to_c = center - pt
            tc_n = float(np.linalg.norm(to_c))
            if tc_n > 0.15:
                cand_dirs.append(to_c / tc_n)

            used_zones = set()
            for nf in cand_dirs:
                if not _is_clear(pt, nf):
                    continue
                p_off = pt + standoff_chk * nf
                zone = self._assign_zone(pt, nf, p_off, rel, z_frac, inside_box, dp, hx, hy, body_h, _ray_hits)
                if zone is None or zone in used_zones:
                    continue
                used_zones.add(zone)
                # 仅对内腔区执行法向免疫双射线内凹探测（外部区域不做强制内凹，提速 2x+！）
                if zone in INTERIOR_ZONES:
                    is_conc, conc_ang = _probe_concave_dihedral(pt, nf, float(self.node_dihedral[nid]))
                else:
                    is_conc, conc_ang = False, 180.0
                # 真正内凹夹壁接缝（对向探针双命中）绝非开放薄窗边！仅将非内凹的窗/门框边标记为 portal_rim 降权！
                is_rim = (not is_conc) and _is_on_open_portal_rim(pt)
                eid = len(self.entries)
                self.entries.append(
                    CreaseEntry(
                        node_id=nid,
                        pos=pt,
                        free_normal=nf,
                        zone=zone,
                        is_sharp_crease=bool(self.node_is_sharp[nid]),
                        dihedral_deg=float(self.node_dihedral[nid]),
                        is_concave_dihedral=bool(is_conc),
                        concave_angle_deg=float(conc_ang),
                        is_portal_rim=bool(is_rim),
                    )
                )
                self.node_entries.setdefault(nid, []).append(eid)
                self.entries_by_zone[zone].append(eid)
                if is_conc:
                    self.concave_entries.append(eid)
                    self.concave_entries_by_zone[zone].append(eid)

    @staticmethod
    def _assign_zone(
        pt: np.ndarray,
        nf: np.ndarray,
        p_off: np.ndarray,
        rel: np.ndarray,
        z_frac: float,
        inside_box: bool,
        dp: float,
        hx: float,
        hy: float,
        body_h: float,
        ray_hits_fn,
    ) -> Optional[str]:
        if inside_box and z_frac >= 0.54 and nf[2] <= -0.25:
            if abs(rel[1]) <= hy * 0.96 and abs(rel[0]) <= hx * 0.92 and dp >= 0.10:
                return "interior_ceiling"

        if z_frac >= 0.66 and nf[2] >= 0.35:
            if not ray_hits_fn(p_off, np.array([0.0, 0.0, 1.0]), 0.85):
                return "exterior_ceiling_crease"

        if inside_box and z_frac <= 0.52 and nf[2] >= 0.22 and abs(rel[1]) <= hy * 0.97 and abs(rel[0]) <= hx * 0.94:
            up_or_side = (
                ray_hits_fn(p_off, np.array([0.0, 0.0, 1.0]), body_h * 1.08)
                or (
                    ray_hits_fn(p_off, np.array([0.0, 1.0, 0.0]), hy * 2.0)
                    and ray_hits_fn(p_off, np.array([0.0, -1.0, 0.0]), hy * 2.0)
                )
                or (
                    abs(rel[0]) <= hx * 0.82
                    and (
                        ray_hits_fn(p_off, np.array([0.0, 0.55, 0.83]), body_h * 1.15)
                        or ray_hits_fn(p_off, np.array([0.0, -0.55, 0.83]), body_h * 1.15)
                    )
                )
            )
            if up_or_side and dp >= 0.08:
                return "interior_floor_corner"

        if inside_box and abs(rel[1]) >= hy * 0.20 and abs(nf[1]) >= 0.28 and (rel[1] * nf[1] < -0.05):
            if 0.05 <= z_frac <= 0.95 and dp >= 0.10:
                has_enc = (
                    ray_hits_fn(p_off, np.array([0.0, 0.0, 1.0]), body_h * 1.02)
                    or ray_hits_fn(p_off, np.array([0.0, -np.sign(rel[1]), 0.30]) / 1.044, hy * 2.15)
                )
                if has_enc:
                    return "interior_side_wall"

        if inside_box and abs(rel[0]) >= hx * 0.16 and abs(nf[0]) >= 0.28 and (rel[0] * nf[0] < -0.05):
            if 0.05 <= z_frac <= 0.94 and abs(rel[1]) <= hy * 0.95 and dp >= 0.10:
                has_enc = (
                    ray_hits_fn(p_off, np.array([0.0, 0.0, 1.0]), body_h * 1.02)
                    or ray_hits_fn(p_off, np.array([0.0, 1.0, 0.0]), hy * 1.75)
                    or ray_hits_fn(p_off, np.array([0.0, -1.0, 0.0]), hy * 1.75)
                )
                if has_enc:
                    return "interior_front_rear"

        out_dir = np.array([rel[0] / max(hx, 0.3), rel[1] / max(hy, 0.3), 0.12], dtype=np.float64)
        out_dir /= max(1e-6, float(np.linalg.norm(out_dir)))
        if float(np.dot(nf, out_dir)) >= 0.35 and z_frac >= 0.10:
            if not ray_hits_fn(p_off, nf, 0.75):
                return "simple_accessible_seam"

        return None

    def _compute_component_spans(self) -> None:
        """计算每个连通折痕分量的三维包络跨度，优先从大跨度骨干分量上提取 L4/L3 长缝！"""
        n = len(self.node_pos)
        comp_id = np.full(n, -1, dtype=np.int32)
        spans: List[float] = []
        cid = 0
        for i in range(n):
            if comp_id[i] >= 0 or not self.adj[i]:
                continue
            q = [i]
            comp_id[i] = cid
            members = [i]
            head = 0
            while head < len(q):
                u = q[head]
                head += 1
                for v in self.adj[u]:
                    if comp_id[v] < 0:
                        comp_id[v] = cid
                        q.append(v)
                        members.append(v)
            pts = self.node_pos[members]
            sp = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            spans.append(sp)
            cid += 1

        self.comp_span = np.array([spans[c] if c >= 0 else 0.0 for c in comp_id], dtype=np.float64)
        for z in SURFACE_ZONES:
            eids = self.entries_by_zone[z]
            if not eids:
                continue
            big = [e for e in eids if self.comp_span[self.entries[e].node_id] >= 0.75]
            self.backbone_entries_by_zone[z] = big if len(big) >= 6 else list(eids)
            juncs = [e for e in eids if self.node_is_junction[self.entries[e].node_id]]
            self.junction_entries_by_zone[z] = juncs if len(juncs) >= 4 else list(eids)

    def _pick_normal_for_neighbor(
        self,
        nb_nid: int,
        n_cur: np.ndarray,
        p_cur: np.ndarray,
        zone_lock_interior: bool,
        standoff_chk: float = 0.011,
    ) -> Optional[np.ndarray]:
        """为相邻折痕节点选取与当前自由侧法向连续、且不穿薄壁的平滑法向（v5.2 紧贴面 11~17mm 自适应微抬）。"""
        p_nb = self.node_pos[nb_nid]
        wp_col = self.wp_collider

        def _seg_ok(cand_n: np.ndarray) -> bool:
            if wp_col is None or not wp_col.has_geometry:
                return True
            for st in (standoff_chk, standoff_chk + 0.003, standoff_chk + 0.006):
                a_off = p_cur + st * n_cur
                b_off = p_nb + st * cand_n
                if not wp_col.capsule_collides(b_off, b_off + np.array([0.0, 0.0, 1e-4]), 0.0044, 0.0):
                    if not wp_col.capsule_collides(a_off, b_off, 0.0035, 0.0):
                        return True
            return False

        best_n = None
        best_dot = -0.12 if zone_lock_interior else 0.15
        for eid in self.node_entries.get(nb_nid, ()):
            ent = self.entries[eid]
            if zone_lock_interior and ent.zone not in INTERIOR_ZONES:
                continue
            if (not zone_lock_interior) and ent.zone in INTERIOR_ZONES:
                continue
            d = float(np.dot(ent.free_normal, n_cur))
            if d > best_dot and _seg_ok(ent.free_normal):
                best_dot = d
                best_n = ent.free_normal
        if best_n is not None:
            return best_n

        if self.surf_helper.tree is not None:
            _, _, sn = self.surf_helper.nearest_surface(p_nb[None, :])
            sn0 = sn[0]
            if float(np.dot(sn0, n_cur)) < 0.0:
                sn0 = -sn0
            # 内腔 90° 二面角沿直线延伸时优先保持当前 45° 角平分法向（w_cur=1.0），避免单面法向偏靠一侧壁面撞墙！
            for w_cur in (1.0, 0.76, 0.45):
                cand_n = w_cur * n_cur + (1.0 - w_cur) * sn0
                cn = float(np.linalg.norm(cand_n))
                if cn < 1e-4:
                    continue
                cand_n /= cn
                if float(np.dot(cand_n, n_cur)) < 0.10:
                    continue
                if _seg_ok(cand_n):
                    return cand_n
        return None

    def _grow_one_direction(
        self,
        start_nid: int,
        start_nrm: np.ndarray,
        target_len_m: float,
        turn_milestones: List[float],
        want_arc: bool,
        zone_lock_interior: bool,
        rng: np.random.Generator,
        visited_pts: List[np.ndarray],
        preferred_axis: Optional[np.ndarray] = None,
        init_dir: Optional[np.ndarray] = None,
        allow_long_bridge: bool = False,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.72,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        """沿折痕图单向追踪（支持指定弧长里程碑转角、可达内腔走廊软引导与内腔死角自动 90° 拐角续走）。"""
        pts_out: List[np.ndarray] = []
        nrms_out: List[np.ndarray] = []
        cur_nid = start_nid
        p_cur = self.node_pos[cur_nid]
        n_cur = start_nrm.copy()
        ema_dir = init_dir.copy() if init_dir is not None else None
        is_pure_straight = (not want_arc) and (len(turn_milestones) == 0)
        acc_len = 0.0
        turn_idx = 0
        visited_nids = {start_nid}
        max_step_d = max(0.135, self.eff_voxel_m * 2.45)
        bridge_rad = max(0.125, self.eff_voxel_m * 2.25) if allow_long_bridge else max(0.095, self.eff_voxel_m * 1.90)
        max_steps = max(6, int(np.ceil(target_len_m / 0.032)) + 16)
        use_hint = bool(zone_lock_interior and reachable_hint_tree is not None)

        for _ in range(max_steps):
            if acc_len >= target_len_m:
                break

            want_turn_now = (
                ema_dir is not None
                and turn_idx < len(turn_milestones)
                and acc_len >= turn_milestones[turn_idx]
            )

            # 优先保留全部直接图邻边，再补充空间桥接近邻（绝不随机丢弃唯一前向边！）
            adj_cands = [nb for nb in self.adj[cur_nid] if nb not in visited_nids]
            adj_set = set(adj_cands)
            cands = list(adj_cands)
            if (len(cands) < 3 or want_turn_now or allow_long_bridge or is_pure_straight) and self.node_tree is not None:
                extra = self.node_tree.query_ball_point(p_cur, bridge_rad)
                extra_filt = [nb for nb in extra if nb != cur_nid and nb not in visited_nids and nb not in adj_set]
                if len(extra_filt) > 16:
                    ex_pts = self.node_pos[extra_filt]
                    ex_d = np.linalg.norm(ex_pts - p_cur[None, :], axis=1)
                    keep_k = np.argsort(ex_d)[:16]
                    extra_filt = [extra_filt[int(i)] for i in keep_k]
                cands.extend(extra_filt)

            if not cands:
                break

            # 预查询全部候选邻点到已穿洞内腔骨架树的距离（防止内腔长缝盲目跑进机械臂完全够不到的封闭盲腔！）
            hint_dists = None
            if use_hint and cands:
                c_pts = self.node_pos[cands]
                hd, _ = reachable_hint_tree.query(c_pts)
                hint_dists = np.asarray(hd, dtype=np.float64)

            def _select_best(allow_corner_fallback: bool) -> Tuple[int, Optional[np.ndarray], float, Optional[np.ndarray], float]:
                b_nb = -1
                b_n = None
                b_sc = -1e9
                b_dir = None
                b_st = 0.0
                for idx_nb, nb in enumerate(cands):
                    p_nb = self.node_pos[nb]
                    vec = p_nb - p_cur
                    d_step = float(np.linalg.norm(vec))
                    if d_step < 0.022 or d_step > max_step_d:
                        continue
                    if len(visited_pts) >= 4:
                        prev_arr = np.asarray(visited_pts[:-2], dtype=np.float64)
                        if float(np.min(np.linalg.norm(prev_arr - p_nb[None, :], axis=1))) < 0.055:
                            continue

                    h_bonus = 0.0
                    if hint_dists is not None:
                        dh = float(hint_dists[idx_nb])
                        if dh > max_hint_dist_m + 0.16:
                            continue
                        if dh <= 0.45:
                            h_bonus = 1.45
                        elif dh <= max_hint_dist_m:
                            h_bonus = 0.75 * (1.0 - (dh - 0.45) / max(0.15, max_hint_dist_m - 0.45))
                        else:
                            h_bonus = -1.60

                    d_unit = vec / d_step
                    score = h_bonus
                    if ema_dir is None:
                        if preferred_axis is not None:
                            score += 2.2 * abs(float(np.dot(d_unit, preferred_axis)))
                        score += 0.45 * float(self.node_is_sharp[nb]) + 0.12 * float(rng.random())
                    elif want_turn_now or allow_corner_fallback:
                        cos_t = float(np.dot(d_unit, ema_dir))
                        if -0.45 <= cos_t <= 0.65:
                            score += 4.0 - 2.4 * abs(cos_t - 0.08)
                        else:
                            if allow_corner_fallback:
                                continue
                            score -= 2.2
                        score += 0.50 * float(self.node_is_sharp[nb])
                    elif want_arc:
                        cos_t = float(np.dot(d_unit, ema_dir))
                        if cos_t < 0.45:
                            continue
                        score += 3.0 - 1.6 * abs(cos_t - 0.90) + 0.25 * float(self.node_is_sharp[nb])
                    else:
                        cos_t = float(np.dot(d_unit, ema_dir))
                        min_c = 0.78 if is_pure_straight else 0.68
                        if cos_t < min_c:
                            continue
                        score += 4.0 * cos_t + 0.25 * float(self.node_is_sharp[nb])
                        if preferred_axis is not None:
                            score += 0.75 * abs(float(np.dot(d_unit, preferred_axis)))

                    if nb in adj_set:
                        score += 0.35
                    else:
                        score -= 0.35 * (d_step / max_step_d)

                    if score <= b_sc:
                        continue

                    n_nb = self._pick_normal_for_neighbor(nb, n_cur, p_cur, zone_lock_interior=zone_lock_interior)
                    if n_nb is None:
                        continue

                    b_sc = score
                    b_nb = nb
                    b_n = n_nb
                    b_dir = d_unit
                    b_st = d_step
                return b_nb, b_n, b_sc, b_dir, b_st

            best_nb, best_n_nb, _, best_dir, best_step = _select_best(allow_corner_fallback=False)
            # 内腔长缝直行撞上隔板/立柱/盲区边界时，自动沿垂直内角折痕平滑转 90° 续走（自然产出真 L/U/3D 内角长缝！）
            if best_nb < 0 and allow_long_bridge and zone_lock_interior and ema_dir is not None and not want_turn_now:
                best_nb, best_n_nb, _, best_dir, best_step = _select_best(allow_corner_fallback=True)

            if best_nb < 0 or best_n_nb is None or best_dir is None:
                break

            did_turn = ema_dir is not None and float(np.dot(best_dir, ema_dir)) <= 0.66
            if did_turn:
                if want_turn_now:
                    turn_idx += 1
                ema_dir = best_dir.copy()
            elif ema_dir is None:
                ema_dir = best_dir.copy()
            elif is_pure_straight:
                ema_dir = 0.86 * ema_dir + 0.14 * best_dir
                ema_dir /= max(1e-8, float(np.linalg.norm(ema_dir)))
            elif want_arc:
                ema_dir = 0.55 * ema_dir + 0.45 * best_dir
                ema_dir /= max(1e-8, float(np.linalg.norm(ema_dir)))
            else:
                ema_dir = 0.78 * ema_dir + 0.22 * best_dir
                ema_dir /= max(1e-8, float(np.linalg.norm(ema_dir)))

            p_nb = self.node_pos[best_nb]
            pts_out.append(p_nb)
            nrms_out.append(best_n_nb)
            visited_pts.append(p_nb)
            visited_nids.add(best_nb)
            acc_len += best_step
            cur_nid = best_nb
            p_cur = p_nb
            n_cur = best_n_nb

        return pts_out, nrms_out, acc_len

    def trace_from_entry(
        self,
        entry_id: int,
        length_tier: str,
        rng: np.random.Generator,
        preferred_axis: Optional[np.ndarray] = None,
        forced_shape: Optional[str] = None,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.72,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        """从指定的已知可达折痕节点视角 entry_id 出发，双向追踪目标尺度与形态的结构接缝骨架。"""
        if entry_id < 0 or entry_id >= len(self.entries):
            return None
        seed_ent = self.entries[entry_id]
        zone_name = seed_ent.zone
        lo_len, hi_len = LENGTH_TIER_BOUNDS[length_tier]
        if length_tier == "L4_backbone":
            target_len = float(rng.uniform(1.12, min(hi_len, 2.25)))
        elif length_tier == "L3_long":
            target_len = float(rng.uniform(0.50, 0.96))
        elif length_tier == "L2_medium":
            target_len = float(rng.uniform(0.20, 0.44))
        else:
            target_len = float(rng.uniform(0.075, 0.17))

        if forced_shape is not None:
            want_shape = forced_shape
        else:
            w_items = TIER_MORPHOLOGY_WEIGHTS[length_tier]
            probs = np.array([w for _, w in w_items], dtype=np.float64)
            probs /= probs.sum()
            want_shape = w_items[int(rng.choice(len(w_items), p=probs))][0]

        return self._trace_seeded(
            seed_ent,
            zone_name,
            length_tier,
            target_len,
            lo_len,
            hi_len,
            want_shape,
            rng,
            preferred_axis,
            reachable_hint_tree=reachable_hint_tree,
            max_hint_dist_m=max_hint_dist_m,
        )

    def _trace_seeded(
        self,
        seed_ent: CreaseEntry,
        zone_name: str,
        length_tier: str,
        target_len: float,
        lo_len: float,
        hi_len: float,
        want_shape: str,
        rng: np.random.Generator,
        preferred_axis: Optional[np.ndarray] = None,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.72,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        zone_lock_int = zone_name in INTERIOR_ZONES
        want_arc = want_shape == "smooth_arc"
        at_junc_L = (want_shape in ("L_bend", "U_or_Z_bend")) and bool(self.node_is_junction[seed_ent.node_id])
        if want_shape == "L_bend":
            fwd_turns = [] if at_junc_L else [target_len * float(rng.uniform(0.38, 0.58))]
            bwd_turns: List[float] = []
        elif want_shape == "U_or_Z_bend":
            fwd_turns = [target_len * float(rng.uniform(0.26, 0.38)), target_len * float(rng.uniform(0.62, 0.76))]
            bwd_turns = [target_len * 0.25]
        elif want_shape == "multi_bend_3D":
            fwd_turns = [target_len * f for f in (0.20, 0.44, 0.68, 0.88)]
            bwd_turns = [target_len * 0.22, target_len * 0.48]
        else:
            fwd_turns = []
            bwd_turns = []

        if preferred_axis is None and length_tier in ("L4_backbone", "L3_long"):
            if zone_name == "interior_front_rear":
                preferred_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            elif zone_name in ("exterior_ceiling_crease", "interior_floor_corner"):
                preferred_axis = (
                    np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    if rng.random() < 0.72
                    else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                )
            else:
                preferred_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64) if rng.random() < 0.55 else None

        visited_pts: List[np.ndarray] = [seed_ent.pos]
        allow_bridge = length_tier in ("L4_backbone", "L3_long")
        fwd_frac = 0.52 if at_junc_L else (0.58 if length_tier == "L4_backbone" else (0.65 if length_tier == "L3_long" else 0.85))
        fwd_target = target_len * fwd_frac
        fwd_pts, fwd_nrms, fwd_len = self._grow_one_direction(
            start_nid=seed_ent.node_id,
            start_nrm=seed_ent.free_normal,
            target_len_m=fwd_target,
            turn_milestones=fwd_turns,
            want_arc=want_arc,
            zone_lock_interior=zone_lock_int,
            rng=rng,
            visited_pts=visited_pts,
            preferred_axis=preferred_axis,
            allow_long_bridge=allow_bridge,
            reachable_hint_tree=reachable_hint_tree,
            max_hint_dist_m=max_hint_dist_m,
        )

        rem_len = max(0.0, target_len - fwd_len)
        bwd_pts: List[np.ndarray] = []
        bwd_nrms: List[np.ndarray] = []
        if rem_len > 0.035:
            rev_init = None
            if fwd_pts:
                v0 = fwd_pts[0] - seed_ent.pos
                vn0 = float(np.linalg.norm(v0))
                if vn0 > 1e-5:
                    d0 = v0 / vn0
                    if at_junc_L:
                        ortho_nb_dir = None
                        best_abs = 0.65
                        for nb in self.adj[seed_ent.node_id]:
                            vb = self.node_pos[nb] - seed_ent.pos
                            vbn = float(np.linalg.norm(vb))
                            if vbn > 1e-4:
                                u_b = vb / vbn
                                ab = abs(float(np.dot(u_b, d0)))
                                if ab < best_abs:
                                    best_abs = ab
                                    ortho_nb_dir = u_b
                        rev_init = ortho_nb_dir if ortho_nb_dir is not None else -d0
                    else:
                        rev_init = -d0
            bwd_pts, bwd_nrms, _ = self._grow_one_direction(
                start_nid=seed_ent.node_id,
                start_nrm=seed_ent.free_normal,
                target_len_m=rem_len,
                turn_milestones=bwd_turns,
                want_arc=want_arc,
                zone_lock_interior=zone_lock_int,
                rng=rng,
                visited_pts=visited_pts,
                preferred_axis=preferred_axis,
                init_dir=rev_init,
                allow_long_bridge=allow_bridge,
                reachable_hint_tree=reachable_hint_tree,
                max_hint_dist_m=max_hint_dist_m,
            )

        full_pts = list(reversed(bwd_pts)) + [seed_ent.pos] + fwd_pts
        full_nrms = list(reversed(bwd_nrms)) + [seed_ent.free_normal] + fwd_nrms
        if len(full_pts) < 3:
            return None

        w_pts = np.asarray(full_pts, dtype=np.float64)
        w_nrms = np.asarray(full_nrms, dtype=np.float64)
        w_nrms /= np.maximum(np.linalg.norm(w_nrms, axis=1, keepdims=True), 1e-8)

        total_arc = float(np.sum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1)))
        if total_arc < lo_len * 0.94:
            return None

        if total_arc > hi_len:
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1))])
            cut_i = int(np.searchsorted(cum, hi_len))
            cut_i = max(3, min(len(w_pts), cut_i + 1))
            w_pts = w_pts[:cut_i]
            w_nrms = w_nrms[:cut_i]

        if len(w_pts) >= 5:
            p_sm = w_pts.copy()
            for _ in range(2):
                p_nxt_s = p_sm.copy()
                for k_s in range(1, len(p_sm) - 1):
                    v1 = p_sm[k_s] - p_sm[k_s - 1]
                    v2 = p_sm[k_s + 1] - p_sm[k_s]
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 > 1e-5 and n2 > 1e-5 and float(np.dot(v1, v2) / (n1 * n2)) > 0.72:
                        p_nxt_s[k_s] = 0.25 * p_sm[k_s - 1] + 0.50 * p_sm[k_s] + 0.25 * p_sm[k_s + 1]
                p_sm = p_nxt_s
            w_pts = p_sm

        if len(w_nrms) >= 4:
            n_sm = w_nrms.copy()
            for _ in range(2):
                n_sm[1:-1] = 0.22 * n_sm[:-2] + 0.56 * n_sm[1:-1] + 0.22 * n_sm[2:]
                n_sm /= np.maximum(np.linalg.norm(n_sm, axis=1, keepdims=True), 1e-8)
            w_nrms = n_sm

        return w_pts, w_nrms, -w_nrms, bool(seed_ent.is_sharp_crease)

    def sample_crease_seam(
        self,
        zone_name: str,
        length_tier: str,
        rng: np.random.Generator,
        existing_sample_pts: Optional[np.ndarray] = None,
        min_seed_sep_m: float = 0.12,
        preferred_axis: Optional[np.ndarray] = None,
        forced_shape: Optional[str] = None,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.65,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        """
        在指定语义区与长度层级（L4/L3/L2/L1）下，从结构折痕图追踪一条真实接缝骨架。

        返回：(raw_pts, offset_dirs, tool_z_dirs, is_sharp_crease)
        """
        pool = (
            self.backbone_entries_by_zone.get(zone_name, [])
            if length_tier in ("L4_backbone", "L3_long")
            else self.entries_by_zone.get(zone_name, [])
        )
        if len(pool) < 4:
            pool = self.entries_by_zone.get(zone_name, [])
        if len(pool) < 3:
            return None

        lo_len, hi_len = LENGTH_TIER_BOUNDS[length_tier]
        if length_tier == "L4_backbone":
            target_len = float(rng.uniform(1.12, min(hi_len, 2.25)))
        elif length_tier == "L3_long":
            target_len = float(rng.uniform(0.50, 0.96))
        elif length_tier == "L2_medium":
            target_len = float(rng.uniform(0.20, 0.44))
        else:
            target_len = float(rng.uniform(0.075, 0.17))

        if forced_shape is not None:
            want_shape = forced_shape
        else:
            w_items = TIER_MORPHOLOGY_WEIGHTS[length_tier]
            probs = np.array([w for _, w in w_items], dtype=np.float64)
            probs /= probs.sum()
            want_shape = w_items[int(rng.choice(len(w_items), p=probs))][0]

        # 对 L_bend / U_or_Z_bend / multi_bend_3D 在中短尺度直接优先从真实结构拐角汇交点发芽（确保规则 CSG/BIW 也能拐出锐利 90° L 缝！）
        if want_shape in ("L_bend", "U_or_Z_bend", "multi_bend_3D") and length_tier in ("L2_medium", "L1_short", "L3_long"):
            j_pool = self.junction_entries_by_zone.get(zone_name, [])
            if len(j_pool) >= 4:
                pool = j_pool

        # 若提供可达骨架树 KDTree（专攻极窄孔洞奇异体/工业壳体！），仅筛选位于机器人已穿洞走廊附近的折痕种子！
        if reachable_hint_tree is not None and len(pool) >= 4:
            pool_pts = np.array([self.entries[e].pos for e in pool], dtype=np.float64)
            d_hint, _ = reachable_hint_tree.query(pool_pts)
            near_mask = d_hint <= max_hint_dist_m
            if int(np.sum(near_mask)) >= 3:
                pool = [pool[i] for i in np.nonzero(near_mask)[0].tolist()]

        best_eid = pool[int(rng.integers(0, len(pool)))]
        best_score = -1e9
        n_trials = min(22, len(pool))
        for _ in range(n_trials):
            cand_eid = pool[int(rng.integers(0, len(pool)))]
            ent = self.entries[cand_eid]
            sc = 0.35 * float(ent.is_sharp_crease) + 0.12 * min(3.0, float(self.comp_span[ent.node_id]))
            if ent.is_concave_dihedral:
                sc += 0.72 + (0.35 if ent.concave_angle_deg <= 98.0 else 0.0)
            elif ent.is_portal_rim:
                sc -= 1.35
            if want_shape in ("L_bend", "U_or_Z_bend", "multi_bend_3D") and self.node_is_junction[ent.node_id]:
                sc += 0.55
            if existing_sample_pts is not None and len(existing_sample_pts) > 0:
                d_ex = float(np.min(np.linalg.norm(existing_sample_pts - ent.pos[None, :], axis=1)))
                if d_ex < min_seed_sep_m * 0.65:
                    continue
                sc += min(d_ex, 0.45) * 2.5
            if length_tier == "L4_backbone" and zone_name in ("interior_floor_corner", "exterior_ceiling_crease"):
                y_frac = abs(ent.pos[1] - self.center[1]) / max(0.2, 0.5 * self.extents[1])
                if y_frac >= 0.45:
                    sc += 0.65
            if sc > best_score:
                best_score = sc
                best_eid = cand_eid

        seed_ent = self.entries[best_eid]
        return self._trace_seeded(
            seed_ent,
            zone_name,
            length_tier,
            target_len,
            lo_len,
            hi_len,
            want_shape,
            rng,
            preferred_axis,
            reachable_hint_tree=reachable_hint_tree,
            max_hint_dist_m=max_hint_dist_m,
        )

    def _trace_concave_corridor_chain(
        self,
        start_ent: CreaseEntry,
        axis_u: Optional[np.ndarray],
        lat_axis: Optional[np.ndarray],
        lat_tol_m: float,
        target_len_m: float,
        rng: np.random.Generator,
        allow_vertical_climb: bool = False,
        allow_perimeter_turn: bool = False,
        concave_nid_set: Optional[set] = None,
        min_arc_m: float = 0.14,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """
        v5.1 跨横梁翻越 / 内凹走廊锁定折痕链追踪器（Corridor-Guided Step-Climbing Concave Tracer）：
        - `allow_vertical_climb=True` 时，沿主轴 axis_u（如车长 X）推进过程中允许纯竖直 Z 爬升与回落，
          完美连续翻越地板横向加强梁/座椅台阶，复刻真实白车身底板-门槛波浪形贴缝！
        - `allow_perimeter_turn=True` 时，遇防火墙/后围墙自动沿内凹直角转 90° 连续走完 U/L 型包角！
        """
        if concave_nid_set is None:
            concave_nid_set = {self.entries[e].node_id for e in self.concave_entries}

        p_seed = start_ent.pos.copy()
        zone_lock_int = start_ent.zone in INTERIOR_ZONES
        max_step_d = max(0.145, self.eff_voxel_m * 2.55)
        bridge_r = max(0.125, self.eff_voxel_m * 2.35)
        # 双向严格共享已访问节点与空间点集，彻底杜绝双向重复踩点拼出“原路折返”回文路径！
        shared_vis_nids = {start_ent.node_id}
        shared_vis_pts: List[np.ndarray] = [p_seed]

        def _grow_dir(dir_sign: float, custom_init_dir: Optional[np.ndarray] = None) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], float]:
            pts_d: List[np.ndarray] = []
            nrms_d: List[np.ndarray] = []
            angs_d: List[float] = []
            cur_nid = start_ent.node_id
            p_cur = start_ent.pos.copy()
            n_cur = start_ent.free_normal.copy()
            if custom_init_dir is not None:
                ema: Optional[np.ndarray] = custom_init_dir.copy()
            elif axis_u is not None:
                ema = (axis_u * dir_sign).copy()
            else:
                ema = None
            acc = 0.0
            max_st = max(8, int(np.ceil(target_len_m / 0.032)) + 16)

            for _ in range(max_st):
                if acc >= target_len_m:
                    break
                adj_c = [nb for nb in self.adj[cur_nid] if nb not in shared_vis_nids]
                adj_s = set(adj_c)
                cands = list(adj_c)
                if self.node_tree is not None and (len(cands) < 4 or allow_vertical_climb or allow_perimeter_turn):
                    ex = self.node_tree.query_ball_point(p_cur, bridge_r)
                    ex_f = [nb for nb in ex if nb != cur_nid and nb not in shared_vis_nids and nb not in adj_s]
                    if len(ex_f) > 18:
                        ex_d = np.linalg.norm(self.node_pos[ex_f] - p_cur[None, :], axis=1)
                        ex_f = [ex_f[int(i)] for i in np.argsort(ex_d)[:18]]
                    cands.extend(ex_f)
                if not cands:
                    break

                best_nb = -1
                best_n = None
                best_sc = -1e9
                best_dir = None
                best_st = 0.0
                best_ang = 180.0

                for nb in cands:
                    p_nb = self.node_pos[nb]
                    vec = p_nb - p_cur
                    d_st = float(np.linalg.norm(vec))
                    if d_st < 0.022 or d_st > max_step_d:
                        continue
                    # 严格防止路径贴近或折返到任何已访问点（忽略当前点及前 1 步邻居）
                    if len(shared_vis_pts) >= 2:
                        chk_pts = [q for q in shared_vis_pts if float(np.linalg.norm(q - p_cur)) > 0.045]
                        if chk_pts:
                            pa = np.asarray(chk_pts, dtype=np.float64)
                            if float(np.min(np.linalg.norm(pa - p_nb[None, :], axis=1))) < 0.062:
                                continue

                    # 走廊侧向偏移约束（仅当不拐 U/L 角时锁定单侧走廊）
                    if lat_axis is not None and not allow_perimeter_turn:
                        lat_dev = abs(float(np.dot(p_nb - p_seed, lat_axis)))
                        if lat_dev > lat_tol_m:
                            continue

                    d_u = vec / d_st
                    # 评估内凹度分值（强偏爱真正内凹直角/锐角节点，严斥开放窗框！）
                    nb_eids = self.node_entries.get(nb, ())
                    is_nb_conc = nb in concave_nid_set
                    nb_rim = any(self.entries[e].is_portal_rim for e in nb_eids) and (not is_nb_conc)
                    nb_ang = min((self.entries[e].concave_angle_deg for e in nb_eids if self.entries[e].is_concave_dihedral), default=140.0)

                    sc = (2.60 if is_nb_conc else (0.35 if self.node_is_sharp[nb] else -0.40))
                    if is_nb_conc and nb_ang <= 98.0:
                        sc += 0.85
                    if nb_rim:
                        sc -= 2.20

                    if allow_vertical_climb and axis_u is not None:
                        # 跨横梁模式：主轴前进 >= -0.022m 即允许纯 Z 上下爬越台阶，严禁倒车！
                        fwd_dir = axis_u * dir_sign
                        prog_main = float(np.dot(vec, fwd_dir))
                        if prog_main < -0.024:
                            continue
                        # 限制高度不跑上车顶（仅在地板横梁 +-0.24m 起伏范围内爬越）
                        if abs(float(p_nb[2] - p_seed[2])) > 0.24:
                            continue
                        prog_cos = float(np.dot(d_u, fwd_dir))
                        z_climb = abs(float(d_u[2]))
                        # 既奖励沿主轴前推，又允许遇横梁时竖直翻越！
                        sc += 3.8 * max(0.0, prog_cos) + 1.35 * z_climb * (1.0 if prog_main >= -0.008 else 0.0)
                    elif ema is not None:
                        cos_t = float(np.dot(d_u, ema))
                        if allow_perimeter_turn:
                            if cos_t < -0.15:
                                continue
                            # 允许顺直前进或在拐角处平稳转 90° 走 U/L 型包边！
                            sc += (3.0 * cos_t) if cos_t >= 0.45 else (1.85 if is_nb_conc else -0.8)
                        else:
                            if cos_t < 0.50:
                                continue
                            sc += 3.6 * cos_t
                    else:
                        sc += 0.25 * float(rng.random())

                    if nb in adj_s:
                        sc += 0.35
                    if sc <= best_sc:
                        continue

                    n_nb = self._pick_normal_for_neighbor(nb, n_cur, p_cur, zone_lock_interior=zone_lock_int)
                    if n_nb is None:
                        continue
                    best_sc = sc
                    best_nb = nb
                    best_n = n_nb
                    best_dir = d_u
                    best_st = d_st
                    best_ang = nb_ang

                if best_nb < 0 or best_n is None or best_dir is None:
                    break

                if ema is None:
                    ema = best_dir.copy()
                elif allow_perimeter_turn and float(np.dot(best_dir, ema)) <= 0.58:
                    ema = best_dir.copy()
                elif not allow_vertical_climb:
                    ema = 0.72 * ema + 0.28 * best_dir
                    ema /= max(1e-8, float(np.linalg.norm(ema)))

                p_nb = self.node_pos[best_nb]
                pts_d.append(p_nb)
                nrms_d.append(best_n)
                angs_d.append(best_ang)
                shared_vis_pts.append(p_nb)
                shared_vis_nids.add(best_nb)
                acc += best_st
                cur_nid = best_nb
                p_cur = p_nb
                n_cur = best_n

            return pts_d, nrms_d, angs_d, acc

        f_pts, f_nrms, f_angs, _ = _grow_dir(+1.0)
        b_init = None
        if axis_u is None and f_pts:
            v0 = f_pts[0] - start_ent.pos
            vn0 = float(np.linalg.norm(v0))
            if vn0 > 1e-5:
                b_init = -(v0 / vn0)
        b_pts, b_nrms, b_angs, _ = _grow_dir(-1.0, custom_init_dir=b_init)
        full_pts = list(reversed(b_pts)) + [start_ent.pos] + f_pts
        full_nrms = list(reversed(b_nrms)) + [start_ent.free_normal] + f_nrms
        full_angs = list(reversed(b_angs)) + [start_ent.concave_angle_deg] + f_angs
        if len(full_pts) < 4:
            return None

        w_pts = np.asarray(full_pts, dtype=np.float64)
        w_nrms = np.asarray(full_nrms, dtype=np.float64)
        w_nrms /= np.maximum(np.linalg.norm(w_nrms, axis=1, keepdims=True), 1e-8)
        # 严格防自相交/折返安全阀：任两非相邻点（索引差 >= 4）间距必须 >= 4.5cm，彻底杜绝回文路径！
        if len(w_pts) >= 6:
            d_self = np.linalg.norm(w_pts[:, None, :] - w_pts[None, :, :], axis=2)
            idx_m = np.arange(len(w_pts))
            far_m = np.abs(idx_m[:, None] - idx_m[None, :]) >= 4
            if np.any(d_self[far_m] < 0.045):
                return None
        tot_arc = float(np.sum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1)))
        if tot_arc < min_arc_m:
            return None
        if tot_arc > 2.35:
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1))])
            ci = max(4, min(len(w_pts), int(np.searchsorted(cum, 2.35)) + 1))
            w_pts = w_pts[:ci]
            w_nrms = w_nrms[:ci]
            full_angs = full_angs[:ci]

        # 温和法向平滑（保留台阶/90°拐角清晰几何折线，绝不把横梁爬坡抹平！）
        if len(w_nrms) >= 4:
            n_sm = w_nrms.copy()
            for _ in range(2):
                n_sm[1:-1] = 0.20 * n_sm[:-2] + 0.60 * n_sm[1:-1] + 0.20 * n_sm[2:]
                n_sm /= np.maximum(np.linalg.norm(n_sm, axis=1, keepdims=True), 1e-8)
            w_nrms = n_sm

        eff_ang = float(np.percentile([a for a in full_angs if a < 175.0], 35)) if any(a < 175.0 for a in full_angs) else float(start_ent.concave_angle_deg)
        return w_pts, w_nrms, -w_nrms, eff_ang

    def extract_mandatory_concave_seams(
        self,
        rng: np.random.Generator,
        max_seams: int = 28,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.85,
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float, str]]:
        """
        v5.1 通用强制高复杂度内凹二面角/直角/锐角接缝提取器（适配全部真实白车身、程序化白车身、工业多腔与奇异体！）：

        自动锁定六大结构接缝特征走廊：
        1. 左右内顶盖-侧围纵贯边梁内凹接缝（复刻图1 NIO Hercules 左右顶盖边梁绿线）；
        2. 左右底板-车门门槛跨横梁翻越纵缝（复刻图3 Camry / 图4 跑车跨横梁波浪绿线）；
        3. 前围防火墙/开放式前机舱减震塔根部 L/Y 型内凹角缝（复刻图2/图4 前舱角绿线）；
        4. 后备箱/车尾底板-侧围-后围 U/L 型包角内凹缝（复刻图2 DrivAer 尾箱 U 形绿线）；
        5. 舱内横向地板横梁/隔框/环肋根部内凹接缝（复刻图3 横向台阶绿线 + 工业隔框 + 奇异环肋）；
        6. 全模型最尖锐的锐角/直角内凹谷底贪心覆盖（专攻不规则奇异体高频折肋锐角内缝！）。

        若传入 `reachable_hint_tree`（已穿洞内腔骨架树 KDTree），优先聚焦机器人实际可达走廊内的内凹锐角缝！
        返回列表元素：(raw_pts, off_dirs, tool_z, zone_name, concave_angle_deg, seam_tag)
        """
        pool_eids = [e for e in self.concave_entries if self.entries[e].zone in INTERIOR_ZONES]
        if len(pool_eids) < 12:
            # 极光滑网格回退：选取所有非开放窗框、高二面角的内腔节点
            pool_eids = [
                e for e, ent in enumerate(self.entries)
                if (ent.zone in INTERIOR_ZONES) and (not ent.is_portal_rim) and (ent.dihedral_deg >= 32.0 or ent.is_concave_dihedral)
            ]
        if not pool_eids:
            return []

        if reachable_hint_tree is not None:
            p_arr = np.array([self.entries[e].pos for e in pool_eids], dtype=np.float64)
            dh, _ = reachable_hint_tree.query(p_arr)
            near_eids = [pool_eids[i] for i in np.nonzero(dh <= max_hint_dist_m)[0].tolist()]
            if len(near_eids) >= 6:
                pool_eids = near_eids

        conc_nids = {self.entries[e].node_id for e in pool_eids}
        bmin, bmax = self.body_min, self.body_max
        cen = self.center
        hx = max(0.30, 0.5 * self.extents[0])
        hy = max(0.30, 0.5 * self.extents[1])
        z_fl = float(bmin[2])
        body_h = max(0.30, float(bmax[2] - bmin[2]))

        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float, str]] = []
        covered_pts: List[np.ndarray] = []

        def _is_covered(pts: np.ndarray, thresh_m: float = 0.16) -> bool:
            if not covered_pts:
                return False
            ex = np.vstack(covered_pts)
            st = max(1, len(pts) // 10)
            q = pts[::st]
            dm = np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1)
            return float(np.mean(dm < thresh_m)) > 0.52

        def _register_chain(
            eid: int,
            axis_u: Optional[np.ndarray],
            lat_axis: Optional[np.ndarray],
            lat_tol: float,
            tgt_len: float,
            climb: bool,
            turn: bool,
            tag: str,
            min_len: float = 0.24,
        ) -> bool:
            ent = self.entries[eid]
            tr = self._trace_concave_corridor_chain(
                start_ent=ent,
                axis_u=axis_u,
                lat_axis=lat_axis,
                lat_tol_m=lat_tol,
                target_len_m=tgt_len,
                rng=rng,
                allow_vertical_climb=climb,
                allow_perimeter_turn=turn,
                concave_nid_set=conc_nids,
            )
            if tr is None:
                return False
            w_pts, w_nrms, w_tz, eff_ang = tr
            arc = float(np.sum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1)))
            if arc < min_len or _is_covered(w_pts, thresh_m=0.16):
                return False
            results.append((w_pts, w_nrms, w_tz, ent.zone, eff_ang, tag))
            covered_pts.append(w_pts[:: max(1, len(w_pts) // 12)].copy())
            return True

        ax_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ax_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        def _pick_corridor_seeds(pred_fn, max_k: int = 4) -> List[int]:
            cands = [e for e in pool_eids if pred_fn(self.entries[e])]
            cands.sort(key=lambda e: (self.entries[e].concave_angle_deg, -float(self.comp_span[self.entries[e].node_id])))
            picked: List[int] = []
            for e in cands:
                p_e = self.entries[e].pos
                if all(float(np.linalg.norm(p_e - self.entries[o].pos)) >= 0.32 for o in picked):
                    picked.append(e)
                    if len(picked) >= max_k:
                        break
            return picked

        # 走廊 1：左右内顶盖-侧围纵贯边梁内凹接缝（如 NIO Hercules 图1 左右绿色顶梁纵缝！）
        for side, stag in ((-1.0, "left"), (1.0, "right")):
            seeds_rc = _pick_corridor_seeds(
                lambda ent, s=side: (
                    ((ent.pos[2] - z_fl) / body_h >= 0.56)
                    and ((ent.pos[1] - cen[1]) * s >= hy * 0.22)
                    and ent.zone in ("interior_ceiling", "interior_side_wall")
                ),
                max_k=3,
            )
            for e_rc in seeds_rc:
                _register_chain(e_rc, ax_x, ax_y, 0.28, 1.85, climb=False, turn=False, tag=f"cant_rail_{stag}", min_len=0.35)

        # 走廊 2：左右底板-门槛跨横梁翻越纵缝（如 Camry 图3 / 跑车 图4 左右爬越地板横梁的绿色波浪缝！）
        for side, stag in ((-1.0, "left"), (1.0, "right")):
            seeds_fs = _pick_corridor_seeds(
                lambda ent, s=side: (
                    ((ent.pos[2] - z_fl) / body_h <= 0.45)
                    and ((ent.pos[1] - cen[1]) * s >= hy * 0.26)
                    and ent.zone in ("interior_floor_corner", "interior_side_wall")
                ),
                max_k=4,
            )
            for e_fs in seeds_fs:
                _register_chain(e_fs, ax_x, ax_y, 0.26, 2.05, climb=True, turn=False, tag=f"floor_sill_climb_{stag}", min_len=0.35)

        # 走廊 3：前舱/防火墙/开放式机舱 L/Y 型内凹角缝（如 DrivAer 图2 前围 Y 角 / 跑车 图4 机舱底角！）
        seeds_fr = _pick_corridor_seeds(
            lambda ent: ((ent.pos[0] - cen[0]) >= hx * 0.20) and ent.zone in ("interior_front_rear", "interior_floor_corner", "interior_side_wall"),
            max_k=4,
        )
        for e_fr in seeds_fr:
            _register_chain(e_fr, ax_y, ax_x, 0.34, 1.35, climb=False, turn=True, tag="front_firewall_corner", min_len=0.26)

        # 走廊 4：车尾/后备箱底板-侧围-后围 U/L 型包角内凹接缝（如 DrivAer 图2 后备箱 U 形绿线！）
        seeds_rr = _pick_corridor_seeds(
            lambda ent: ((ent.pos[0] - cen[0]) <= -hx * 0.24) and ent.zone in ("interior_floor_corner", "interior_front_rear", "interior_side_wall"),
            max_k=4,
        )
        for e_rr in seeds_rr:
            _register_chain(e_rr, ax_y, ax_x, 0.42, 1.65, climb=False, turn=True, tag="rear_trunk_u_corner", min_len=0.28)

        # 走廊 5：中舱横向地板横梁/座椅台阶/工业隔框/奇异体环向肋根部内凹接缝（图3 横向绿线！）
        seeds_tr = _pick_corridor_seeds(
            lambda ent: (abs(ent.pos[0] - cen[0]) <= hx * 0.55) and ((ent.pos[2] - z_fl) / body_h <= 0.52),
            max_k=4,
        )
        for e_tr in seeds_tr:
            _register_chain(e_tr, ax_y, ax_x, 0.26, 1.35, climb=False, turn=True, tag="transverse_step_rib", min_len=0.26)

        # 走廊 6：全模型最尖锐的锐角/直角内凹谷底贪心扫描（专攻奇异体高频折肋锐角内腔与未覆盖死角！）
        sharp_sorted = sorted(
            pool_eids,
            key=lambda e: (self.entries[e].concave_angle_deg, -float(self.comp_span[self.entries[e].node_id])),
        )
        for e_sh in sharp_sorted:
            if len(results) >= max_seams:
                break
            ent_s = self.entries[e_sh]
            if covered_pts:
                ex_all = np.vstack(covered_pts)
                if float(np.min(np.linalg.norm(ex_all - ent_s.pos[None, :], axis=1))) < 0.24:
                    continue
            _register_chain(e_sh, None, None, 0.50, 1.15, climb=False, turn=True, tag="acute_concave_valley", min_len=0.22)

        return results[:max_seams]
