"""
MP3D-Synth v6.0 GPU 全批量通用 3D 结构折痕与接缝图引擎（CreaseSeamGraph）。

核心升级（相比 v5.3 CPU 逐点分类 2.8 s → RTX A6000 `< 30 ms`）：
- `_classify_nodes_batched` 将全部 ~3,400 个骨架节点 × 双侧候选法向一次性打包为：
  1. **1 次** `backend.batch_capsule_collides`（离缝 + 连线 + 细锥进枪通道净空）；
  2. **1 次** `backend.batch_capsule_collides`（内腔天花板/侧壁/外顶包围 8 射线）；
  3. **1 次** `backend.batch_concave_dihedral_probe`（精确切平面 8 射线内凹二面角测量）；
- 完整保留四级重尾多尺度（L4/L3/L2/L1）追踪、5 类工业曲线形态分类及内凹走廊翻越追踪器。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..backends.base import ComputeBackend
from ..core.schema import InteriorCornerZone, PortalSpec
from .surface_snapper import INTERIOR_ZONES, SURFACE_ZONES, SurfaceQueryHelper

LENGTH_TIERS = ("L4_backbone", "L3_long", "L2_medium", "L1_short")

LENGTH_TIER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "L4_backbone": (0.95, 2.25),
    "L3_long": (0.45, 0.95),
    "L2_medium": (0.18, 0.45),
    "L1_short": (0.065, 0.18),
}

TIER_MORPHOLOGY_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    "L4_backbone": [("straight", 0.24), ("smooth_arc", 0.24), ("L_bend", 0.18), ("U_or_Z_bend", 0.18), ("multi_bend_3D", 0.16)],
    "L3_long": [("straight", 0.22), ("smooth_arc", 0.24), ("L_bend", 0.24), ("U_or_Z_bend", 0.18), ("multi_bend_3D", 0.12)],
    "L2_medium": [("straight", 0.40), ("smooth_arc", 0.24), ("L_bend", 0.24), ("U_or_Z_bend", 0.12)],
    "L1_short": [("straight", 0.68), ("smooth_arc", 0.18), ("L_bend", 0.14)],
}


def classify_length_tier(length_m: float) -> str:
    if length_m >= 0.95:
        return "L4_backbone"
    if length_m >= 0.45:
        return "L3_long"
    if length_m >= 0.18:
        return "L2_medium"
    return "L1_short"


def classify_path_morphology(positions: np.ndarray) -> Tuple[str, float, float, int]:
    """与真实涂装工站测绘完全同口径的 3D 路径几何形态分类器。"""
    pts = np.asarray(positions, dtype=np.float64)
    if len(pts) < 3:
        return "straight", 1.0, 0.0, 0
    seglens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc_len = float(np.sum(seglens))
    if arc_len < 1e-5:
        return "straight", 1.0, 0.0, 0
    tort = arc_len / max(float(np.linalg.norm(pts[-1] - pts[0])), 1e-6)
    step_macro = min(0.085, max(0.032, arc_len / max(4.0, min(18.0, arc_len / 0.075))))
    arc_cum = np.concatenate([[0.0], np.cumsum(seglens)])
    s_macro = np.linspace(0.0, arc_len, max(3, int(round(arc_len / step_macro)) + 1))
    pm = np.column_stack([np.interp(s_macro, arc_cum, pts[:, d]) for d in range(3)])
    vecs = np.diff(pm, axis=0)
    vn = np.linalg.norm(vecs, axis=1, keepdims=True)
    ok = vn[:, 0] > 1e-5
    vecs = vecs[ok] / np.maximum(vn[ok], 1e-8)
    if len(vecs) < 2:
        return "straight", tort, 0.0, 0
    turns_deg = np.rad2deg(np.arccos(np.clip(np.sum(vecs[:-1] * vecs[1:], axis=1), -1.0, 1.0)))
    total_turn = float(np.sum(turns_deg))
    max_turn = float(np.max(turns_deg))
    sharp_mask = turns_deg >= 26.0
    n_sharp, cluster_angles, cur_ang = 0, [], 0.0
    for k, is_s in enumerate(sharp_mask):
        if is_s:
            cur_ang += float(turns_deg[k])
        elif cur_ang >= 34.0:
            n_sharp += 1
            cluster_angles.append(cur_ang)
            cur_ang = 0.0
        else:
            cur_ang = 0.0
    if cur_ang >= 34.0:
        n_sharp += 1
        cluster_angles.append(cur_ang)
    _, sv, _ = np.linalg.svd(pm - pm.mean(axis=0, keepdims=True), full_matrices=False)
    planarity = float(sv[2] / max(sv[0], 1e-6)) if len(sv) >= 3 else 0.0
    max_c = max(cluster_angles) if cluster_angles else max_turn
    if n_sharp >= 3 or (n_sharp >= 2 and planarity >= 0.055) or (total_turn >= 165.0 and planarity >= 0.06):
        shape = "multi_bend_3D"
    elif n_sharp == 2 or (tort >= 1.22 and total_turn >= 108.0):
        shape = "U_or_Z_bend"
    elif n_sharp == 1 and max_c >= 38.0:
        shape = "L_bend"
    elif tort >= 1.035 or total_turn >= 28.0:
        shape = "smooth_arc"
    else:
        shape = "straight"
    return shape, float(tort), float(total_turn), int(n_sharp)


@dataclass
class CreaseEntry:
    node_id: int
    pos: np.ndarray
    free_normal: np.ndarray
    zone: str
    is_sharp_crease: bool
    dihedral_deg: float
    is_concave_dihedral: bool = False
    concave_angle_deg: float = 180.0
    is_portal_rim: bool = False


class CreaseSeamGraph:
    """GPU 大 Batch 加速通用 3D 结构折痕与接缝骨架图。"""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        surf_helper: SurfaceQueryHelper,
        body_min: np.ndarray,
        body_max: np.ndarray,
        portals: List[PortalSpec],
        backend: Optional[ComputeBackend],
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
        self.backend = backend
        self.portals = list(portals)

        self.node_pos = np.zeros((0, 3), dtype=np.float64)
        self.node_is_sharp = np.zeros((0,), dtype=bool)
        self.node_dihedral = np.zeros((0,), dtype=np.float64)
        self.node_is_junction = np.zeros((0,), dtype=bool)
        self.eff_voxel_m = condense_voxel_m
        self.adj: List[List[int]] = []
        self.node_tree: Optional[cKDTree] = None

        self.entries: List[CreaseEntry] = []
        self.node_entries: Dict[int, List[int]] = {}
        self.entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.backbone_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.junction_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.concave_entries: List[int] = []
        self.concave_entries_by_zone: Dict[str, List[int]] = {z: [] for z in SURFACE_ZONES}
        self.comp_span = np.zeros((0,), dtype=np.float64)

        if mesh is None or len(mesh.faces) < 12 or len(mesh.vertices) < 8:
            return
        self._extract_and_condense(mesh, corner_zones or [], weld_tol_m, dihedral_deg_thresh, condense_voxel_m, max_nodes)
        if len(self.node_pos) < 8:
            return
        self._classify_nodes_batched(rng)
        self._compute_component_spans()

    def _extract_and_condense(
        self,
        mesh: trimesh.Trimesh,
        corner_zones: List[InteriorCornerZone],
        weld_tol_m: float,
        dihedral_deg_thresh: float,
        condense_voxel_m: float,
        max_nodes: int,
    ) -> None:
        V = np.asarray(mesh.vertices, dtype=np.float64)
        F = np.asarray(mesh.faces, dtype=np.int64)
        FN = np.asarray(mesh.face_normals, dtype=np.float64)
        FN = FN / np.maximum(np.linalg.norm(FN, axis=1, keepdims=True), 1e-8)

        q_xyz = np.round(V / weld_tol_m).astype(np.int64)
        _, uniq_first, inv = np.unique(q_xyz, axis=0, return_index=True, return_inverse=True)
        n_w = len(uniq_first)
        V_w = np.zeros((n_w, 3), dtype=np.float64)
        cv = np.bincount(inv, minlength=n_w).astype(np.float64)
        for d in range(3):
            V_w[:, d] = np.bincount(inv, weights=V[:, d], minlength=n_w) / np.maximum(cv, 1.0)
        F_w = inv[F]
        vf = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 0] != F_w[:, 2])
        F_w, FN_w = F_w[vf], FN[vf]
        if len(F_w) == 0:
            return

        all_edges = np.vstack([np.sort(F_w[:, [0, 1]], axis=1), np.sort(F_w[:, [1, 2]], axis=1), np.sort(F_w[:, [2, 0]], axis=1)])
        edge_fids = np.tile(np.arange(len(F_w), dtype=np.int64), 3)
        keys = all_edges[:, 0] * np.int64(n_w) + all_edges[:, 1]
        order = np.argsort(keys, kind="mergesort")
        keys_s, edges_s, fids_s = keys[order], all_edges[order], edge_fids[order]
        _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
        uniq_edges = edges_s[idx_start]

        cos_thresh = float(np.cos(np.deg2rad(dihedral_deg_thresh)))
        mask_c2 = counts == 2
        idx_c2 = idx_start[mask_c2]
        dots_abs = np.clip(np.abs(np.sum(FN_w[fids_s[idx_c2]] * FN_w[fids_s[idx_c2 + 1]], axis=1)), 0.0, 1.0)
        sharp_c2 = uniq_edges[mask_c2][dots_abs <= cos_thresh]
        sharp_ang = np.rad2deg(np.arccos(dots_abs[dots_abs <= cos_thresh]))
        bnd_e = uniq_edges[counts == 1]
        tj_e = uniq_edges[counts >= 3]

        fe_l, fs_l, fa_l = [], [], []
        if len(sharp_c2) > 0:
            fe_l.append(sharp_c2); fs_l.append(np.ones(len(sharp_c2), dtype=bool)); fa_l.append(sharp_ang)
        if len(tj_e) > 0:
            fe_l.append(tj_e); fs_l.append(np.ones(len(tj_e), dtype=bool)); fa_l.append(np.full(len(tj_e), 85.0))
        if len(bnd_e) > 0:
            fe_l.append(bnd_e); fs_l.append(np.ones(len(bnd_e), dtype=bool)); fa_l.append(np.full(len(bnd_e), 70.0))

        tot_sharp = sum(len(x) for x in fe_l)
        if tot_sharp < 4500 or float(tot_sharp) / max(1.0, float(len(uniq_edges))) < 0.045:
            u_e, v_e = uniq_edges[:, 0], uniq_edges[:, 1]
            deg = np.bincount(u_e, minlength=n_w) + np.bincount(v_e, minlength=n_w)
            nb_sum = np.zeros_like(V_w)
            for d in range(3):
                nb_sum[:, d] = np.bincount(u_e, weights=V_w[v_e, d], minlength=n_w) + np.bincount(v_e, weights=V_w[u_e, d], minlength=n_w)
            lap_vec = (nb_sum / np.maximum(deg[:, None], 1.0)) - V_w
            lap_mag = np.linalg.norm(lap_vec, axis=1)
            v_nsum = np.zeros_like(V_w); v_ncnt = np.zeros(n_w, dtype=np.float64)
            for ck in range(3):
                vid = F_w[:, ck]
                v_ncnt += np.bincount(vid, minlength=n_w)
                for d in range(3):
                    v_nsum[:, d] += np.bincount(vid, weights=FN_w[:, d], minlength=n_w)
            v_nlen = np.linalg.norm(v_nsum, axis=1)
            n_div = np.clip(1.0 - v_nlen / np.maximum(v_ncnt, 1.0), 0.0, 1.0)
            v_nu = v_nsum / np.maximum(v_nlen[:, None], 1e-8)
            h_s = np.sum(lap_vec * v_nu, axis=1)
            sm = 1.45 * np.maximum(h_s, 0.0) + 0.85 * np.maximum(-h_s, 0.0) + 0.35 * lap_mag
            cs = sm / max(float(np.percentile(sm, 90)), 1e-6) + 1.65 * (n_div / max(float(np.percentile(n_div, 90)), 1e-6))
            pct_t = 74.0 if (tot_sharp < 1100 or float(tot_sharp) / max(1.0, float(len(uniq_edges))) < 0.025) else 82.0
            hi_v = cs >= float(np.percentile(cs, pct_t))
            re = uniq_edges[hi_v[u_e] & hi_v[v_e]]
            if len(re) > 0:
                fe_l.append(re)
                fs_l.append(((h_s[re[:, 0]] + h_s[re[:, 1]]) > 0.0) | (0.5 * (cs[re[:, 0]] + cs[re[:, 1]]) >= float(np.percentile(cs, 84.0))))
                fa_l.append(np.clip(np.rad2deg(np.arccos(np.clip(1.0 - 0.5 * (n_div[re[:, 0]] + n_div[re[:, 1]]), 0.0, 1.0))) * 2.2, 20.0, 78.0))

        z_cut = float(self.body_min[2] + 0.014)
        if fe_l:
            fe_all, fs_all, fa_all = np.vstack(fe_l), np.concatenate(fs_l), np.concatenate(fa_l)
            pa, pb = V_w[fe_all[:, 0]], V_w[fe_all[:, 1]]
            kz = (pa[:, 2] >= z_cut) & (pb[:, 2] >= z_cut)
            pa, pb, fs_all, fa_all = pa[kz], pb[kz], fs_all[kz], fa_all[kz]
        else:
            pa = pb = np.zeros((0, 3), dtype=np.float64)
            fs_all = np.zeros((0,), dtype=bool); fa_all = np.zeros((0,), dtype=np.float64)

        cz_pa, cz_pb = [], []
        for cz in corner_zones:
            seq = [np.asarray(cz.p0, dtype=np.float64)]
            if cz.l_bend_point is not None:
                seq.append(np.asarray(cz.l_bend_point, dtype=np.float64))
            seq.append(np.asarray(cz.p1, dtype=np.float64))
            for k in range(len(seq) - 1):
                seg = seq[k + 1] - seq[k]
                ns = max(1, int(np.ceil(float(np.linalg.norm(seg)) / condense_voxel_m)))
                ch = seq[k][None, :] + np.linspace(0.0, 1.0, ns + 1)[:, None] * seg[None, :]
                for m in range(ns):
                    if ch[m, 2] >= z_cut and ch[m + 1, 2] >= z_cut:
                        cz_pa.append(ch[m]); cz_pb.append(ch[m + 1])
        if cz_pa:
            pa = np.vstack([pa, np.asarray(cz_pa)]) if len(pa) else np.asarray(cz_pa)
            pb = np.vstack([pb, np.asarray(cz_pb)]) if len(pb) else np.asarray(cz_pb)
            fs_all = np.concatenate([fs_all, np.ones(len(cz_pa), dtype=bool)])
            fa_all = np.concatenate([fa_all, np.full(len(cz_pa), 90.0)])
        if len(pa) == 0:
            return

        seg_lr = np.linalg.norm(pb - pa, axis=1)
        lm = seg_lr > (condense_voxel_m * 1.35)
        if np.any(lm):
            ks = ~lm
            spa = [pa[ks]] if np.any(ks) else []
            spb = [pb[ks]] if np.any(ks) else []
            sfs = [fs_all[ks]] if np.any(ks) else []
            sfa = [fa_all[ks]] if np.any(ks) else []
            for idx_l in np.nonzero(lm)[0]:
                n_s = max(2, min(80, int(np.ceil(float(seg_lr[idx_l]) / condense_voxel_m))))
                ch = pa[idx_l][None, :] + np.linspace(0.0, 1.0, n_s + 1)[:, None] * (pb[idx_l] - pa[idx_l])[None, :]
                spa.append(ch[:-1]); spb.append(ch[1:])
                sfs.append(np.full(n_s, bool(fs_all[idx_l]), dtype=bool))
                sfa.append(np.full(n_s, float(fa_all[idx_l])))
            pa, pb, fs_all, fa_all = np.vstack(spa), np.vstack(spb), np.concatenate(sfs), np.concatenate(sfa)

        vox_all = np.round(np.vstack([pa, pb]) / condense_voxel_m).astype(np.int64)
        pts_all = np.vstack([pa, pb])
        shp_all = np.concatenate([fs_all, fs_all])
        ang_all = np.concatenate([fa_all, fa_all])
        _, ui, inv_v = np.unique(vox_all, axis=0, return_index=True, return_inverse=True)
        n_nodes = len(ui)
        n_e = len(pa)
        id_a, id_b = inv_v[:n_e], inv_v[n_e:]
        node_pos = np.zeros((n_nodes, 3), dtype=np.float64)
        cn = np.bincount(inv_v, minlength=n_nodes).astype(np.float64)
        for d in range(3):
            node_pos[:, d] = np.bincount(inv_v, weights=pts_all[:, d], minlength=n_nodes) / np.maximum(cn, 1.0)
        node_sharp = np.bincount(inv_v, weights=shp_all.astype(np.float64), minlength=n_nodes) > 0.5
        node_dih = np.bincount(inv_v, weights=ang_all, minlength=n_nodes) / np.maximum(cn, 1.0)

        eff_voxel = condense_voxel_m
        if n_nodes > max_nodes:
            scale_v = condense_voxel_m * float(np.sqrt(n_nodes / float(max_nodes)))
            eff_voxel = scale_v
            _, u2, inv2 = np.unique(np.round(node_pos / scale_v).astype(np.int64), axis=0, return_index=True, return_inverse=True)
            n2 = len(u2)
            p2 = np.zeros((n2, 3), dtype=np.float64)
            c2 = np.bincount(inv2, minlength=n2).astype(np.float64)
            for d in range(3):
                p2[:, d] = np.bincount(inv2, weights=node_pos[:, d], minlength=n2) / np.maximum(c2, 1.0)
            node_sharp = np.bincount(inv2, weights=node_sharp.astype(np.float64), minlength=n2) > 0.5
            node_dih = np.bincount(inv2, weights=node_dih, minlength=n2) / np.maximum(c2, 1.0)
            id_a, id_b, node_pos, n_nodes = inv2[id_a], inv2[id_b], p2, n2

        self.eff_voxel_m = float(eff_voxel)
        adj_sets: List[set] = [set() for _ in range(n_nodes)]
        de = np.linalg.norm(node_pos[id_a] - node_pos[id_b], axis=1)
        vg = (id_a != id_b) & (de <= max(0.145, eff_voxel * 2.35))
        for u, v in zip(id_a[vg].tolist(), id_b[vg].tolist()):
            adj_sets[u].add(v); adj_sets[v].add(u)

        tree = cKDTree(node_pos)
        for u, v in tree.query_pairs(r=max(0.072, eff_voxel * 1.85)):
            if v not in adj_sets[u] and len(adj_sets[u]) < 8 and len(adj_sets[v]) < 8:
                adj_sets[u].add(v); adj_sets[v].add(u)

        self.node_pos = node_pos
        self.node_is_sharp = node_sharp
        self.node_dihedral = node_dih
        self.adj = [sorted(s) for s in adj_sets]
        self.node_tree = tree
        is_j = np.zeros(n_nodes, dtype=bool)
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
            dots = np.abs(uv @ uv.T)
            np.fill_diagonal(dots, 1.0)
            if float(np.min(dots)) <= 0.67:
                is_j[u] = True
        self.node_is_junction = is_j

    def _classify_nodes_batched(self, rng: np.random.Generator) -> None:
        """GPU 全批量节点自由视角分类与内凹二面角探测（全流程仅 3 次并发 Kernel！）。"""
        n_nodes = len(self.node_pos)
        if n_nodes == 0 or self.surf_helper.tree is None:
            return
        bmin, bmax, center = self.body_min, self.body_max, self.center
        hx, hy = 0.5 * self.extents[0], 0.5 * self.extents[1]
        z_floor, z_roof = float(bmin[2]), float(bmax[2])
        body_h = max(0.3, z_roof - z_floor)

        p_centers = np.array([p.center for p in self.portals], dtype=np.float64) if self.portals else np.zeros((0, 3))
        d_portal = np.min(np.linalg.norm(self.node_pos[:, None, :] - p_centers[None, :, :], axis=2), axis=1) if len(p_centers) else np.full(n_nodes, 9.9)
        in_hull = (
            (self.node_pos[:, 0] >= bmin[0] + 0.02) & (self.node_pos[:, 0] <= bmax[0] - 0.02)
            & (self.node_pos[:, 1] >= bmin[1] + 0.02) & (self.node_pos[:, 1] <= bmax[1] - 0.02)
            & (self.node_pos[:, 2] >= z_floor + 0.015) & (self.node_pos[:, 2] <= z_roof - 0.015)
        )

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

        k_q = min(12, len(self.surf_helper.surf_pts))
        _, nn_idx = self.surf_helper.tree.query(self.node_pos[eval_ids], k=k_q)
        if k_q == 1:
            nn_idx = nn_idx[:, None]

        # 展开所有 (nid, cand_free_normal) 对
        c_nids, c_pts, c_nrms = [], [], []
        for row_i, nid in enumerate(eval_ids.tolist()):
            if not self.adj[nid]:
                continue
            pt = self.node_pos[nid]
            nbs = self.surf_helper.surf_normals[nn_idx[row_i]]
            n1 = nbs[0]
            ad = np.abs(nbs @ n1)
            k2 = int(np.argmin(ad))
            cands: List[np.ndarray] = []
            if float(ad[k2]) < 0.84:
                n2 = nbs[k2]
                for s1 in (1.0, -1.0):
                    for s2 in (1.0, -1.0):
                        v = s1 * n1 + s2 * n2
                        vn = float(np.linalg.norm(v))
                        if vn > 0.25:
                            cands.append(v / vn)
            else:
                na = np.mean(nbs * np.sign(np.where(nbs @ n1 >= 0, 1.0, -1.0))[:, None], axis=0)
                na /= max(1e-8, float(np.linalg.norm(na)))
                cands.extend([na, -na])
            tc = center - pt
            tcn = float(np.linalg.norm(tc))
            if tcn > 0.15:
                cands.append(tc / tcn)
            for nf in cands:
                c_nids.append(nid); c_pts.append(pt); c_nrms.append(nf)

        if not c_nids:
            return
        pts_a = np.asarray(c_pts, dtype=np.float64)
        nrm_a = np.asarray(c_nrms, dtype=np.float64)
        nid_a = np.asarray(c_nids, dtype=np.int32)
        M = len(pts_a)
        so = 0.011
        p_off = pts_a + so * nrm_a

        # Batch 1: 离缝净空 + 连线 + 细锥进枪通道（3×M 一次发 GPU！）
        if self.backend is not None:
            eps_z = np.array([0.0, 0.0, 1e-4], dtype=np.float64)
            a1 = np.vstack([p_off, pts_a + 0.003 * nrm_a, p_off + 0.009 * nrm_a])
            b1 = np.vstack([p_off + eps_z[None, :], p_off, p_off + 0.072 * nrm_a])
            r1 = np.concatenate([np.full(M, 0.0046), np.full(M, 0.0020), np.full(M, 0.0080)])
            h3 = self.backend.batch_capsule_collides(a1, b1, r1, clearance=0.0).reshape(3, M)
            keep_m = ~(h3[0] | h3[1] | h3[2])
        else:
            keep_m = np.ones(M, dtype=bool)

        k_idx = np.nonzero(keep_m)[0]
        if len(k_idx) == 0:
            return
        pk, nk, pok, nidk = pts_a[k_idx], nrm_a[k_idx], p_off[k_idx], nid_a[k_idx]
        K = len(pk)
        rel = pk - center[None, :]
        zf = (pk[:, 2] - z_floor) / body_h
        inh = in_hull[nidk]
        dp = d_portal[nidk]

        # Batch 2: 8 方向包围射线一次性批量 GPU 发射！
        if self.backend is not None:
            up_d = np.tile([0.0, 0.0, 1.0], (K, 1))
            yp_d = np.tile([0.0, 1.0, 0.0], (K, 1))
            yn_d = np.tile([0.0, -1.0, 0.0], (K, 1))
            op_d = np.column_stack([np.zeros(K), -np.where(rel[:, 1] >= 0.0, 1.0, -1.0), np.full(K, 0.30)]) / 1.044
            obp = np.tile([0.0, 0.55, 0.83], (K, 1))
            obn = np.tile([0.0, -0.55, 0.83], (K, 1))
            r_dirs = [up_d, up_d, yp_d, yn_d, op_d, obp, obn, nk]
            r_lens = [0.85, body_h * 1.08, hy * 2.0, hy * 2.0, hy * 2.15, body_h * 1.15, body_h * 1.15, 0.75]
            a2 = np.vstack([pok + 0.05 * d for d in r_dirs])
            b2 = np.vstack([pok + Lr * d for d, Lr in zip(r_dirs, r_lens)])
            rh = self.backend.batch_capsule_collides(a2, b2, np.full(len(a2), 0.012), clearance=0.0).reshape(len(r_dirs), K)
            h_sky, h_body, h_yp, h_yn, h_op, h_obp, h_obn, h_out = rh
        else:
            h_sky = h_body = h_yp = h_yn = h_op = h_obp = h_obn = h_out = np.zeros(K, dtype=bool)

        # 向量化判定语义区并对内腔去重
        cand_entries: List[Tuple[int, np.ndarray, np.ndarray, str]] = []
        used_nz: Dict[int, set] = {}
        out_dir = np.column_stack([rel[:, 0] / max(hx, 0.3), rel[:, 1] / max(hy, 0.3), np.full(K, 0.12)])
        out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-6)
        out_dot = np.sum(nk * out_dir, axis=1)

        for i in range(K):
            nid = int(nidk[i])
            z = None
            if inh[i] and zf[i] >= 0.54 and nk[i, 2] <= -0.25 and abs(rel[i, 1]) <= hy * 0.96 and abs(rel[i, 0]) <= hx * 0.92 and dp[i] >= 0.10:
                z = "interior_ceiling"
            elif zf[i] >= 0.66 and nk[i, 2] >= 0.35 and (not h_sky[i]):
                z = "exterior_ceiling_crease"
            elif inh[i] and zf[i] <= 0.52 and nk[i, 2] >= 0.22 and abs(rel[i, 1]) <= hy * 0.97 and abs(rel[i, 0]) <= hx * 0.94 and dp[i] >= 0.08:
                if h_body[i] or (h_yp[i] and h_yn[i]) or (abs(rel[i, 0]) <= hx * 0.82 and (h_obp[i] or h_obn[i])):
                    z = "interior_floor_corner"
            elif inh[i] and abs(rel[i, 1]) >= hy * 0.20 and abs(nk[i, 1]) >= 0.28 and (rel[i, 1] * nk[i, 1] < -0.05) and (0.05 <= zf[i] <= 0.95) and dp[i] >= 0.10:
                if h_body[i] or h_op[i]:
                    z = "interior_side_wall"
            elif inh[i] and abs(rel[i, 0]) >= hx * 0.16 and abs(nk[i, 0]) >= 0.28 and (rel[i, 0] * nk[i, 0] < -0.05) and (0.05 <= zf[i] <= 0.94) and abs(rel[i, 1]) <= hy * 0.95 and dp[i] >= 0.10:
                if h_body[i] or h_yp[i] or h_yn[i]:
                    z = "interior_front_rear"
            elif out_dot[i] >= 0.35 and zf[i] >= 0.10 and (not h_out[i]):
                z = "simple_accessible_seam"
            if z is None:
                continue
            s_nz = used_nz.setdefault(nid, set())
            if z in s_nz:
                continue
            s_nz.add(z)
            cand_entries.append((nid, pk[i], nk[i], z))

        if not cand_entries:
            return

        # Batch 3: 一次性并发 GPU 内凹二面角 8 射线精确探测！
        int_idxs = [i for i, ce in enumerate(cand_entries) if ce[3] in INTERIOR_ZONES]
        is_c_map: Dict[int, Tuple[bool, float]] = {}
        if int_idxs and self.backend is not None:
            ic_pts = np.asarray([cand_entries[i][1] for i in int_idxs], dtype=np.float64)
            ic_nrm = np.asarray([cand_entries[i][2] for i in int_idxs], dtype=np.float64)
            ic_flags, ic_angs = self.backend.batch_concave_dihedral_probe(ic_pts, ic_nrm, s_off=0.044, d_max=0.112)
            for loc_i, orig_i in enumerate(int_idxs):
                is_c_map[orig_i] = (bool(ic_flags[loc_i]), float(ic_angs[loc_i]))

        # 预缓存孔洞参数判别开放窗边
        p_rim = []
        for p in self.portals:
            pu = np.asarray(p.tangent_u, dtype=np.float64); pu /= max(1e-8, float(np.linalg.norm(pu)))
            pv = np.asarray(p.tangent_v, dtype=np.float64); pv /= max(1e-8, float(np.linalg.norm(pv)))
            pn = np.asarray(p.entry_normal, dtype=np.float64); pn /= max(1e-8, float(np.linalg.norm(pn)))
            p_rim.append((np.asarray(p.center, dtype=np.float64), pu, pv, pn, 0.5 * float(p.width), 0.5 * float(p.height), p.shape == "circle", max(0.055, 0.5 * float(p.wall_thickness))))

        def _is_rim(pt: np.ndarray) -> bool:
            for pc_p, pu_p, pv_p, pn_p, hw_p, hh_p, is_c, wt_h in p_rim:
                rp = pt - pc_p
                if abs(float(np.dot(rp, pn_p))) > wt_h + 0.045:
                    continue
                lu, lv = abs(float(np.dot(rp, pu_p))), abs(float(np.dot(rp, pv_p)))
                d2 = (float(np.hypot(lu, lv)) - max(hw_p, hh_p)) if is_c else max(lu - hw_p, lv - hh_p)
                if -0.055 <= d2 <= 0.068:
                    return True
            return False

        for i, (nid, pt, nf, z) in enumerate(cand_entries):
            is_conc, c_ang = is_c_map.get(i, (False, 180.0))
            if self.backend is None and z in INTERIOR_ZONES and self.node_dihedral[nid] >= 52.0:
                is_conc, c_ang = True, float(max(55.0, 180.0 - min(self.node_dihedral[nid], 125.0)))
            eid = len(self.entries)
            self.entries.append(
                CreaseEntry(
                    node_id=nid, pos=pt, free_normal=nf, zone=z,
                    is_sharp_crease=bool(self.node_is_sharp[nid]), dihedral_deg=float(self.node_dihedral[nid]),
                    is_concave_dihedral=is_conc, concave_angle_deg=c_ang, is_portal_rim=(not is_conc) and _is_rim(pt),
                )
            )
            self.node_entries.setdefault(nid, []).append(eid)
            self.entries_by_zone[z].append(eid)
            if is_conc:
                self.concave_entries.append(eid)
                self.concave_entries_by_zone[z].append(eid)

    def _compute_component_spans(self) -> None:
        n = len(self.node_pos)
        comp_id = np.full(n, -1, dtype=np.int32)
        spans: List[float] = []
        cid = 0
        for i in range(n):
            if comp_id[i] >= 0 or not self.adj[i]:
                continue
            q, members, head = [i], [i], 0
            comp_id[i] = cid
            while head < len(q):
                u = q[head]; head += 1
                for v in self.adj[u]:
                    if comp_id[v] < 0:
                        comp_id[v] = cid; q.append(v); members.append(v)
            pts = self.node_pos[members]
            spans.append(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))))
            cid += 1
        self.comp_span = np.array([spans[c] if c >= 0 else 0.0 for c in comp_id], dtype=np.float64)
        for z in SURFACE_ZONES:
            eids = self.entries_by_zone[z]
            if not eids:
                continue
            big = [e for e in eids if self.comp_span[self.entries[e].node_id] >= 0.70]
            self.backbone_entries_by_zone[z] = big if len(big) >= 6 else list(eids)
            juncs = [e for e in eids if self.node_is_junction[self.entries[e].node_id]]
            self.junction_entries_by_zone[z] = juncs if len(juncs) >= 4 else list(eids)

    def _pick_normal_for_neighbor(self, nb_nid: int, n_cur: np.ndarray, p_cur: np.ndarray, zone_lock_interior: bool) -> Optional[np.ndarray]:
        p_nb = self.node_pos[nb_nid]
        best_n, best_dot = None, (-0.12 if zone_lock_interior else 0.15)
        for eid in self.node_entries.get(nb_nid, ()):
            ent = self.entries[eid]
            if zone_lock_interior and ent.zone not in INTERIOR_ZONES:
                continue
            if (not zone_lock_interior) and ent.zone in INTERIOR_ZONES:
                continue
            d = float(np.dot(ent.free_normal, n_cur))
            if d > best_dot:
                best_dot, best_n = d, ent.free_normal
        if best_n is not None:
            return best_n
        if self.surf_helper.tree is not None:
            _, _, sn = self.surf_helper.nearest_surface(p_nb[None, :])
            sn0 = -sn[0] if float(np.dot(sn[0], n_cur)) < 0.0 else sn[0]
            cand = 0.76 * n_cur + 0.24 * sn0
            cn = float(np.linalg.norm(cand))
            if cn > 1e-4 and float(np.dot(cand / cn, n_cur)) >= 0.10:
                return cand / cn
        return n_cur.copy()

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
        max_hint_dist_m: float = 0.75,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        pts_out, nrms_out = [], []
        cur_nid, p_cur, n_cur = start_nid, self.node_pos[start_nid], start_nrm.copy()
        ema_dir = init_dir.copy() if init_dir is not None else None
        is_pure_straight = (not want_arc) and (len(turn_milestones) == 0)
        acc_len, turn_idx = 0.0, 0
        visited_nids = {start_nid}
        max_step_d = max(0.135, self.eff_voxel_m * 2.45)
        bridge_rad = max(0.125, self.eff_voxel_m * 2.25) if allow_long_bridge else max(0.095, self.eff_voxel_m * 1.90)
        max_steps = max(6, int(np.ceil(target_len_m / 0.032)) + 16)
        use_hint = bool(zone_lock_interior and reachable_hint_tree is not None)

        for _ in range(max_steps):
            if acc_len >= target_len_m:
                break
            want_turn = ema_dir is not None and turn_idx < len(turn_milestones) and acc_len >= turn_milestones[turn_idx]
            adj_cands = [nb for nb in self.adj[cur_nid] if nb not in visited_nids]
            adj_set = set(adj_cands)
            cands = list(adj_cands)
            if (len(cands) < 3 or want_turn or allow_long_bridge or is_pure_straight) and self.node_tree is not None:
                extra = [nb for nb in self.node_tree.query_ball_point(p_cur, bridge_rad) if nb != cur_nid and nb not in visited_nids and nb not in adj_set]
                if len(extra) > 16:
                    ed = np.linalg.norm(self.node_pos[extra] - p_cur[None, :], axis=1)
                    extra = [extra[int(i)] for i in np.argsort(ed)[:16]]
                cands.extend(extra)
            if not cands:
                break
            hdists = reachable_hint_tree.query(self.node_pos[cands])[0] if (use_hint and cands) else None

            def _sel(corner_fb: bool):
                b_nb, b_n, b_sc, b_dir, b_st = -1, None, -1e9, None, 0.0
                for idx_nb, nb in enumerate(cands):
                    p_nb = self.node_pos[nb]
                    vec = p_nb - p_cur
                    d_st = float(np.linalg.norm(vec))
                    if d_st < 0.022 or d_st > max_step_d:
                        continue
                    if len(visited_pts) >= 4 and float(np.min(np.linalg.norm(np.asarray(visited_pts[:-2]) - p_nb[None, :], axis=1))) < 0.052:
                        continue
                    hb = 0.0
                    if hdists is not None:
                        dh = float(hdists[idx_nb])
                        if dh > max_hint_dist_m + 0.16:
                            continue
                        hb = 1.45 if dh <= 0.45 else (0.75 * (1.0 - (dh - 0.45) / max(0.15, max_hint_dist_m - 0.45)) if dh <= max_hint_dist_m else -1.60)
                    du = vec / d_st
                    sc = hb
                    if ema_dir is None:
                        sc += (2.2 * abs(float(np.dot(du, preferred_axis))) if preferred_axis is not None else 0.0) + 0.45 * float(self.node_is_sharp[nb]) + 0.12 * float(rng.random())
                    elif want_turn or corner_fb:
                        ct = float(np.dot(du, ema_dir))
                        if corner_fb and not (-0.45 <= ct <= 0.65):
                            continue
                        sc += (4.0 - 2.4 * abs(ct - 0.08)) if (-0.45 <= ct <= 0.65) else -2.2
                        sc += 0.50 * float(self.node_is_sharp[nb])
                    elif want_arc:
                        ct = float(np.dot(du, ema_dir))
                        if ct < 0.45:
                            continue
                        sc += 3.0 - 1.6 * abs(ct - 0.90) + 0.25 * float(self.node_is_sharp[nb])
                    else:
                        ct = float(np.dot(du, ema_dir))
                        if ct < (0.78 if is_pure_straight else 0.68):
                            continue
                        sc += 4.0 * ct + 0.25 * float(self.node_is_sharp[nb])
                        if preferred_axis is not None:
                            sc += 0.75 * abs(float(np.dot(du, preferred_axis)))
                    sc += 0.35 if nb in adj_set else -0.35 * (d_st / max_step_d)
                    if sc <= b_sc:
                        continue
                    n_nb = self._pick_normal_for_neighbor(nb, n_cur, p_cur, zone_lock_interior)
                    if n_nb is None:
                        continue
                    b_nb, b_n, b_sc, b_dir, b_st = nb, n_nb, sc, du, d_st
                return b_nb, b_n, b_dir, b_st

            bnb, bn, bdir, bst = _sel(False)
            if bnb < 0 and allow_long_bridge and zone_lock_interior and ema_dir is not None and not want_turn:
                bnb, bn, bdir, bst = _sel(True)
            if bnb < 0 or bn is None or bdir is None:
                break
            if ema_dir is not None and float(np.dot(bdir, ema_dir)) <= 0.66:
                if want_turn:
                    turn_idx += 1
                ema_dir = bdir.copy()
            elif ema_dir is None:
                ema_dir = bdir.copy()
            else:
                alpha = 0.86 if is_pure_straight else (0.55 if want_arc else 0.78)
                ema_dir = alpha * ema_dir + (1.0 - alpha) * bdir
                ema_dir /= max(1e-8, float(np.linalg.norm(ema_dir)))
            p_nb = self.node_pos[bnb]
            pts_out.append(p_nb); nrms_out.append(bn); visited_pts.append(p_nb); visited_nids.add(bnb)
            acc_len += bst; cur_nid = bnb; p_cur = p_nb; n_cur = bn
        return pts_out, nrms_out, acc_len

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
        max_hint_dist_m: float = 0.75,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        z_int = zone_name in INTERIOR_ZONES
        want_arc = want_shape == "smooth_arc"
        at_j = (want_shape in ("L_bend", "U_or_Z_bend")) and bool(self.node_is_junction[seed_ent.node_id])
        if want_shape == "L_bend":
            ft, bt = ([] if at_j else [target_len * float(rng.uniform(0.38, 0.58))]), []
        elif want_shape == "U_or_Z_bend":
            ft, bt = [target_len * float(rng.uniform(0.26, 0.38)), target_len * float(rng.uniform(0.62, 0.76))], [target_len * 0.25]
        elif want_shape == "multi_bend_3D":
            ft, bt = [target_len * f for f in (0.20, 0.44, 0.68, 0.88)], [target_len * 0.22, target_len * 0.48]
        else:
            ft, bt = [], []
        if preferred_axis is None and length_tier in ("L4_backbone", "L3_long"):
            if zone_name == "interior_front_rear":
                preferred_axis = np.array([0.0, 1.0, 0.0])
            elif zone_name in ("exterior_ceiling_crease", "interior_floor_corner"):
                preferred_axis = np.array([1.0, 0.0, 0.0]) if rng.random() < 0.72 else np.array([0.0, 1.0, 0.0])
            else:
                preferred_axis = np.array([1.0, 0.0, 0.0]) if rng.random() < 0.55 else None

        visited_pts = [seed_ent.pos]
        allow_b = length_tier in ("L4_backbone", "L3_long")
        fwd_f = 0.52 if at_j else (0.58 if length_tier == "L4_backbone" else (0.65 if length_tier == "L3_long" else 0.85))
        fp, fn, fl = self._grow_one_direction(
            seed_ent.node_id, seed_ent.free_normal, target_len * fwd_f, ft, want_arc, z_int, rng,
            visited_pts, preferred_axis, None, allow_b, reachable_hint_tree, max_hint_dist_m,
        )
        rem = max(0.0, target_len - fl)
        bp, bn = [], []
        if rem > 0.035:
            ri = None
            if fp:
                v0 = fp[0] - seed_ent.pos; vn0 = float(np.linalg.norm(v0))
                if vn0 > 1e-5:
                    d0 = v0 / vn0
                    ri = -d0
                    if at_j:
                        best_ab = 0.65
                        for nb in self.adj[seed_ent.node_id]:
                            vb = self.node_pos[nb] - seed_ent.pos; vbn = float(np.linalg.norm(vb))
                            if vbn > 1e-4:
                                ub = vb / vbn
                                if abs(float(np.dot(ub, d0))) < best_ab:
                                    best_ab, ri = abs(float(np.dot(ub, d0))), ub
            bp, bn, _ = self._grow_one_direction(
                seed_ent.node_id, seed_ent.free_normal, rem, bt, want_arc, z_int, rng,
                visited_pts, preferred_axis, ri, allow_b, reachable_hint_tree, max_hint_dist_m,
            )
        full_p = list(reversed(bp)) + [seed_ent.pos] + fp
        full_n = list(reversed(bn)) + [seed_ent.free_normal] + fn
        if len(full_p) < 3:
            return None
        wp = np.asarray(full_p, dtype=np.float64)
        wn = np.asarray(full_n, dtype=np.float64)
        wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-8)
        tot = float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1)))
        if tot < lo_len * 0.90:
            return None
        if tot > hi_len:
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
            ci = max(3, min(len(wp), int(np.searchsorted(cum, hi_len)) + 1))
            wp, wn = wp[:ci], wn[:ci]
        if len(wp) >= 5:
            ps = wp.copy()
            for _ in range(2):
                pn = ps.copy()
                for ks in range(1, len(ps) - 1):
                    v1, v2 = ps[ks] - ps[ks - 1], ps[ks + 1] - ps[ks]
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 > 1e-5 and n2 > 1e-5 and float(np.dot(v1, v2) / (n1 * n2)) > 0.72:
                        pn[ks] = 0.25 * ps[ks - 1] + 0.50 * ps[ks] + 0.25 * ps[ks + 1]
                ps = pn
            wp = ps
        if len(wn) >= 4:
            for _ in range(2):
                wn[1:-1] = 0.22 * wn[:-2] + 0.56 * wn[1:-1] + 0.22 * wn[2:]
                wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-8)
        return wp, wn, -wn, bool(seed_ent.is_sharp_crease)

    def trace_from_entry(
        self,
        entry_id: int,
        length_tier: str,
        rng: np.random.Generator,
        preferred_axis: Optional[np.ndarray] = None,
        forced_shape: Optional[str] = None,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.75,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        """从已知可达折痕节点 `entry_id` 直接双向追踪目标尺度接缝骨架（专供走廊极速收割器）。"""
        if entry_id < 0 or entry_id >= len(self.entries):
            return None
        seed_ent = self.entries[entry_id]
        lo_len, hi_len = LENGTH_TIER_BOUNDS[length_tier]
        if length_tier == "L4_backbone":
            t_len = float(rng.uniform(1.06, min(hi_len, 2.20)))
        elif length_tier == "L3_long":
            t_len = float(rng.uniform(0.48, 0.94))
        elif length_tier == "L2_medium":
            t_len = float(rng.uniform(0.20, 0.44))
        else:
            t_len = float(rng.uniform(0.075, 0.175))
        if forced_shape is not None:
            w_sh = forced_shape
        else:
            wi = TIER_MORPHOLOGY_WEIGHTS[length_tier]
            pr = np.array([w for _, w in wi], dtype=np.float64); pr /= pr.sum()
            w_sh = wi[int(rng.choice(len(wi), p=pr))][0]
        return self._trace_seeded(
            seed_ent, seed_ent.zone, length_tier, t_len, lo_len, hi_len, w_sh, rng,
            preferred_axis, reachable_hint_tree, max_hint_dist_m,
        )

    def sample_crease_seam(
        self,
        zone_name: str,
        length_tier: str,
        rng: np.random.Generator,
        existing_sample_pts: Optional[np.ndarray] = None,
        min_seed_sep_m: float = 0.08,
        preferred_axis: Optional[np.ndarray] = None,
        forced_shape: Optional[str] = None,
        reachable_hint_tree: Optional[cKDTree] = None,
        max_hint_dist_m: float = 0.75,
        bias_half_axis: Optional[int] = None,
        bias_half_sign: float = 0.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        pool = self.backbone_entries_by_zone.get(zone_name, []) if length_tier in ("L4_backbone", "L3_long") else self.entries_by_zone.get(zone_name, [])
        if len(pool) < 4:
            pool = self.entries_by_zone.get(zone_name, [])
        if len(pool) < 3:
            return None
        if bias_half_axis is not None and abs(bias_half_sign) > 0.5:
            c_v = float(self.center[bias_half_axis])
            bp = [e for e in pool if (float(self.entries[e].pos[bias_half_axis]) - c_v) * bias_half_sign >= -0.05]
            if len(bp) >= 3:
                pool = bp

        lo_len, hi_len = LENGTH_TIER_BOUNDS[length_tier]
        if length_tier == "L4_backbone":
            t_len = float(rng.uniform(1.06, min(hi_len, 2.20)))
        elif length_tier == "L3_long":
            t_len = float(rng.uniform(0.48, 0.94))
        elif length_tier == "L2_medium":
            t_len = float(rng.uniform(0.20, 0.44))
        else:
            t_len = float(rng.uniform(0.075, 0.175))

        if forced_shape is not None:
            w_sh = forced_shape
        else:
            wi = TIER_MORPHOLOGY_WEIGHTS[length_tier]
            pr = np.array([w for _, w in wi], dtype=np.float64); pr /= pr.sum()
            w_sh = wi[int(rng.choice(len(wi), p=pr))][0]

        if w_sh in ("L_bend", "U_or_Z_bend", "multi_bend_3D") and length_tier in ("L2_medium", "L1_short", "L3_long"):
            jp = self.junction_entries_by_zone.get(zone_name, [])
            if len(jp) >= 4:
                pool = jp
        if reachable_hint_tree is not None and len(pool) >= 4:
            dh, _ = reachable_hint_tree.query(np.array([self.entries[e].pos for e in pool]))
            nm = dh <= max_hint_dist_m
            if int(np.sum(nm)) >= 3:
                pool = [pool[i] for i in np.nonzero(nm)[0].tolist()]

        best_eid, best_sc = pool[int(rng.integers(0, len(pool)))], -1e9
        for _ in range(min(22, len(pool))):
            ce = pool[int(rng.integers(0, len(pool)))]
            ent = self.entries[ce]
            sc = 0.35 * float(ent.is_sharp_crease) + 0.12 * min(3.0, float(self.comp_span[ent.node_id]))
            sc += (0.72 + (0.35 if ent.concave_angle_deg <= 98.0 else 0.0)) if ent.is_concave_dihedral else (-1.35 if ent.is_portal_rim else 0.0)
            if w_sh in ("L_bend", "U_or_Z_bend", "multi_bend_3D") and self.node_is_junction[ent.node_id]:
                sc += 0.55
            if existing_sample_pts is not None and len(existing_sample_pts) > 0:
                dex = float(np.min(np.linalg.norm(existing_sample_pts - ent.pos[None, :], axis=1)))
                if dex < min_seed_sep_m * 0.55:
                    continue
                sc += min(dex, 0.45) * 2.5
            if sc > best_sc:
                best_sc, best_eid = sc, ce
        return self._trace_seeded(
            self.entries[best_eid], zone_name, length_tier, t_len, lo_len, hi_len, w_sh, rng,
            preferred_axis, reachable_hint_tree, max_hint_dist_m,
        )

    def trace_concave_corridor_chain(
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
        if concave_nid_set is None:
            concave_nid_set = {self.entries[e].node_id for e in self.concave_entries}
        p_seed = start_ent.pos.copy()
        z_int = start_ent.zone in INTERIOR_ZONES
        max_step_d = max(0.145, self.eff_voxel_m * 2.55)
        bridge_r = max(0.125, self.eff_voxel_m * 2.35)
        shared_nids = {start_ent.node_id}
        shared_pts = [p_seed]

        def _grow(ds: float, c_init: Optional[np.ndarray] = None):
            pd, nd, ad = [], [], []
            cur_n, p_c, n_c = start_ent.node_id, start_ent.pos.copy(), start_ent.free_normal.copy()
            ema = c_init.copy() if c_init is not None else ((axis_u * ds).copy() if axis_u is not None else None)
            acc = 0.0
            for _ in range(max(8, int(np.ceil(target_len_m / 0.032)) + 16)):
                if acc >= target_len_m:
                    break
                adj_c = [nb for nb in self.adj[cur_n] if nb not in shared_nids]
                adj_s = set(adj_c)
                cands = list(adj_c)
                if self.node_tree is not None and (len(cands) < 4 or allow_vertical_climb or allow_perimeter_turn):
                    ex = [nb for nb in self.node_tree.query_ball_point(p_c, bridge_r) if nb != cur_n and nb not in shared_nids and nb not in adj_s]
                    if len(ex) > 18:
                        ex = [ex[int(i)] for i in np.argsort(np.linalg.norm(self.node_pos[ex] - p_c[None, :], axis=1))[:18]]
                    cands.extend(ex)
                if not cands:
                    break
                bnb, bn, bsc, bdir, bst, bang = -1, None, -1e9, None, 0.0, 180.0
                for nb in cands:
                    p_nb = self.node_pos[nb]
                    vec = p_nb - p_c
                    dst = float(np.linalg.norm(vec))
                    if dst < 0.022 or dst > max_step_d:
                        continue
                    chk = [q for q in shared_pts if float(np.linalg.norm(q - p_c)) > 0.045]
                    if chk and float(np.min(np.linalg.norm(np.asarray(chk) - p_nb[None, :], axis=1))) < 0.062:
                        continue
                    if lat_axis is not None and not allow_perimeter_turn and abs(float(np.dot(p_nb - p_seed, lat_axis))) > lat_tol_m:
                        continue
                    du = vec / dst
                    nbe = self.node_entries.get(nb, ())
                    ic = nb in concave_nid_set
                    nb_ang = min((self.entries[e].concave_angle_deg for e in nbe if self.entries[e].is_concave_dihedral), default=140.0)
                    sc = (2.60 if ic else (0.35 if self.node_is_sharp[nb] else -0.40)) + (0.85 if (ic and nb_ang <= 98.0) else 0.0)
                    if any(self.entries[e].is_portal_rim for e in nbe) and not ic:
                        sc -= 2.20
                    if allow_vertical_climb and axis_u is not None:
                        fd = axis_u * ds
                        pm = float(np.dot(vec, fd))
                        if pm < -0.024 or abs(float(p_nb[2] - p_seed[2])) > 0.24:
                            continue
                        sc += 3.8 * max(0.0, float(np.dot(du, fd))) + 1.35 * abs(float(du[2])) * (1.0 if pm >= -0.008 else 0.0)
                    elif ema is not None:
                        ct = float(np.dot(du, ema))
                        if allow_perimeter_turn:
                            if ct < -0.15:
                                continue
                            sc += (3.0 * ct) if ct >= 0.45 else (1.85 if ic else -0.8)
                        else:
                            if ct < 0.50:
                                continue
                            sc += 3.6 * ct
                    sc += 0.35 if nb in adj_s else 0.0
                    if sc <= bsc:
                        continue
                    n_nb = self._pick_normal_for_neighbor(nb, n_c, p_c, z_int)
                    if n_nb is None:
                        continue
                    bnb, bn, bsc, bdir, bst, bang = nb, n_nb, sc, du, dst, nb_ang
                if bnb < 0 or bn is None or bdir is None:
                    break
                if ema is None or (allow_perimeter_turn and float(np.dot(bdir, ema)) <= 0.58):
                    ema = bdir.copy()
                elif not allow_vertical_climb:
                    ema = 0.72 * ema + 0.28 * bdir
                    ema /= max(1e-8, float(np.linalg.norm(ema)))
                p_nb = self.node_pos[bnb]
                pd.append(p_nb); nd.append(bn); ad.append(bang); shared_pts.append(p_nb); shared_nids.add(bnb)
                acc += bst; cur_n = bnb; p_c = p_nb; n_c = bn
            return pd, nd, ad

        fp, fn, fa = _grow(+1.0)
        b_init = -(fp[0] - start_ent.pos) / max(1e-5, float(np.linalg.norm(fp[0] - start_ent.pos))) if (axis_u is None and fp) else None
        bp, bn, ba = _grow(-1.0, b_init)
        full_p = list(reversed(bp)) + [start_ent.pos] + fp
        full_n = list(reversed(bn)) + [start_ent.free_normal] + fn
        full_a = list(reversed(ba)) + [start_ent.concave_angle_deg] + fa
        if len(full_p) < 4:
            return None
        wp = np.asarray(full_p, dtype=np.float64)
        wn = np.asarray(full_n, dtype=np.float64); wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-8)
        if len(wp) >= 6:
            dm = np.linalg.norm(wp[:, None, :] - wp[None, :, :], axis=2)
            idx_m = np.arange(len(wp))
            if np.any(dm[np.abs(idx_m[:, None] - idx_m[None, :]) >= 4] < 0.045):
                return None
        tot = float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1)))
        if tot < min_arc_m:
            return None
        if tot > 2.35:
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
            ci = max(4, min(len(wp), int(np.searchsorted(cum, 2.35)) + 1))
            wp, wn, full_a = wp[:ci], wn[:ci], full_a[:ci]
        eff_ang = float(np.percentile([a for a in full_a if a < 175.0], 35)) if any(a < 175.0 for a in full_a) else float(start_ent.concave_angle_deg)
        return wp, wn, -wn, eff_ang


def extract_mandatory_concave_seams(
    graph: CreaseSeamGraph,
    rng: np.random.Generator,
    max_seams: int = 36,
    reachable_hint_tree: Optional[cKDTree] = None,
    max_hint_dist_m: float = 0.85,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float, str]]:
    """提取全模型内腔六大结构走廊强制高难内凹接缝（兼容汽车白车身/工业多腔/奇异流形）。"""
    pool = [e for e in graph.concave_entries if graph.entries[e].zone in INTERIOR_ZONES]
    if len(pool) < 12:
        pool = [e for e, ent in enumerate(graph.entries) if ent.zone in INTERIOR_ZONES and not ent.is_portal_rim and (ent.dihedral_deg >= 32.0 or ent.is_concave_dihedral)]
    if not pool:
        return []
    if reachable_hint_tree is not None:
        dh, _ = reachable_hint_tree.query(np.array([graph.entries[e].pos for e in pool]))
        near = [pool[i] for i in np.nonzero(dh <= max_hint_dist_m)[0].tolist()]
        if len(near) >= 6:
            pool = near
    conc_nids = {graph.entries[e].node_id for e in pool}
    bmin, bmax, cen = graph.body_min, graph.body_max, graph.center
    hx, hy = max(0.30, 0.5 * graph.extents[0]), max(0.30, 0.5 * graph.extents[1])
    z_fl, body_h = float(bmin[2]), max(0.30, float(bmax[2] - bmin[2]))
    results, covered = [], []

    def _reg(eid, au, la, lt, tl, climb, turn, tag, min_l=0.22):
        ent = graph.entries[eid]
        tr = graph.trace_concave_corridor_chain(ent, au, la, lt, tl, rng, climb, turn, conc_nids)
        if tr is None:
            return
        wp, wn, wtz, ea = tr
        if float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1))) < min_l:
            return
        if covered:
            ex = np.vstack(covered)
            q = wp[:: max(1, len(wp) // 10)]
            if float(np.mean(np.min(np.linalg.norm(ex[None, :, :] - q[:, None, :], axis=2), axis=1) < 0.14)) > 0.52:
                return
        results.append((wp, wn, wtz, ent.zone, ea, tag))
        covered.append(wp[:: max(1, len(wp) // 12)].copy())

    def _pick(pred, mk=4):
        cs = sorted([e for e in pool if pred(graph.entries[e])], key=lambda e: (graph.entries[e].concave_angle_deg, -float(graph.comp_span[graph.entries[e].node_id])))
        pk: List[int] = []
        for e in cs:
            if all(float(np.linalg.norm(graph.entries[e].pos - graph.entries[o].pos)) >= 0.28 for o in pk):
                pk.append(e)
                if len(pk) >= mk:
                    break
        return pk

    ax_x, ax_y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    for s, tag in ((-1.0, "left"), (1.0, "right")):
        for e in _pick(lambda ent, side=s: ((ent.pos[2] - z_fl) / body_h >= 0.56) and ((ent.pos[1] - cen[1]) * side >= hy * 0.22) and ent.zone in ("interior_ceiling", "interior_side_wall"), 3):
            _reg(e, ax_x, ax_y, 0.28, 1.85, False, False, f"cant_rail_{tag}", 0.30)
        for e in _pick(lambda ent, side=s: ((ent.pos[2] - z_fl) / body_h <= 0.45) and ((ent.pos[1] - cen[1]) * side >= hy * 0.26) and ent.zone in ("interior_floor_corner", "interior_side_wall"), 4):
            _reg(e, ax_x, ax_y, 0.26, 2.05, True, False, f"floor_sill_{tag}", 0.30)
    for e in _pick(lambda ent: ((ent.pos[0] - cen[0]) >= hx * 0.20) and ent.zone in ("interior_front_rear", "interior_floor_corner", "interior_side_wall"), 4):
        _reg(e, ax_y, ax_x, 0.34, 1.35, False, True, "front_firewall", 0.24)
    for e in _pick(lambda ent: ((ent.pos[0] - cen[0]) <= -hx * 0.24) and ent.zone in ("interior_floor_corner", "interior_front_rear", "interior_side_wall"), 4):
        _reg(e, ax_y, ax_x, 0.42, 1.65, False, True, "rear_trunk_u", 0.24)
    for e in _pick(lambda ent: abs(ent.pos[0] - cen[0]) <= hx * 0.55 and ((ent.pos[2] - z_fl) / body_h <= 0.52), 4):
        _reg(e, ax_y, ax_x, 0.26, 1.35, False, True, "transverse_rib", 0.22)
    for e in sorted(pool, key=lambda e: (graph.entries[e].concave_angle_deg, -float(graph.comp_span[graph.entries[e].node_id]))):
        if len(results) >= max_seams:
            break
        if covered and float(np.min(np.linalg.norm(np.vstack(covered) - graph.entries[e].pos[None, :], axis=1))) < 0.20:
            continue
        _reg(e, None, None, 0.50, 1.15, False, True, "acute_concave_valley", 0.20)
    return results[:max_seams]
