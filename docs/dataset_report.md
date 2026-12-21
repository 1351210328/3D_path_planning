# MP3D-Synth v1 虚拟数据集质量审计报告（Dataset Audit Report）

本报告记录阶段一正式虚拟数据集 **`MP3D-Synth v1`**（服务器端路径：`/mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v1`）的全量构建结果、统计分布与独立零信任物理终检指标。

---

## 一、总体规模与零信任验收结论

| 核心指标 | 实测数值 |
| :--- | :--- |
| 总场景数（`train / val / test`） | **600**（`480 / 60 / 60`） |
| 独立零信任终检通过率（Disk-Reload Zero-Trust Verification） | **600 / 600（100.00%）** |
| 机械臂-工件碰撞帧 / 臂间互碰帧 / 单臂自碰帧 | **0 / 0 / 0** |
| 关节限位越界 / 关节速度超限 | **0 / 0** |
| 目标路径覆盖率（所有场景最低值） | **100.00%** |
| 全集最差 6-DoF 末端位置误差 / 姿态旋转误差 | **1.50 mm / 11.90 mrad（< 0.68°）** |
| 异构固定底座 6 轴机械臂实例总数 | **2,529 台** |
| 6-DoF 目标加工路径总数 | **12,484 条**（累计 **432,551** 路点，总长 **10,424.3 m**） |
| 实际换臂分段协同路径数（Path Splitting / Handoff） | **3,384 条（占总路径 27.1%）** |
| 服务器端数据集总磁盘体积 | **391 MB**（单样本均值约 0.65 MB） |

---

## 二、难度分层梯度统计（Difficulty Stratification）

三个难度档位各严格包含 **200 个场景**，在机械臂密度、路径规模、换臂分段频次、最小工件净空（窄通道紧致度）及见证总完工时间上呈现单调清晰梯度：

| 难度等级 | 场景数 | 通过率 | 平均机械臂数 | 平均路径数 | 平均换臂分段路径数 | 平均多臂可达路径数 | 平均最小工件净空 | 平均见证 Makespan | 最差位置误差 | 最差姿态误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | 200 | 100% | 2.49 | 11.31 | 1.38 | 7.69 | **77.8 mm** | 34.1 s | 1.49 mm | 10.92 mrad |
| **Medium** | 200 | 100% | 3.93 | 19.45 | 4.29 | 17.24 | **56.4 mm** | 46.4 s | 1.47 mm | 11.67 mrad |
| **Hard** | 200 | 100% | 6.23 | 31.67 | 11.25 | 30.83 | **42.7 mm** | 63.4 s | 1.50 mm | 11.90 mrad |

---

## 三、几何拓扑、异构机械臂与路径多样性分布

### 1. 三大拓扑谱系与 12 种子类型（精准配比且全子类型均衡）
- **类汽车白模 `automotive_biw`（210 场景，35.0%）**：
  `sedan_biw` (54)、`suv_biw` (52)、`hatchback_biw` (52)、`van_frame` (52)
- **通用工业 CSG `industrial_csg`（180 场景，30.0%）**：
  `multi_bay_cabinet` (46)、`space_truss` (46)、`ribbed_housing` (44)、`pipe_rack` (44)
- **奇异高亏格拓扑 `exotic_topology`（210 场景，35.0%）**：
  `gyroid_tpms` (54)、`twisted_pipe_net` (52)、`metaball_cavern` (52)、`eccentric_cage` (52)

### 2. 异构 6R 机械臂结构、安装形态与工位布局（总计 2,529 台）
- **运动学构型家族**：`industrial_spherical`（1,223）、`offset_wrist`（664）、`compact_bent_elbow`（642）
- **安装底座姿态**：`floor` 地面立装（2,249）、`ceiling` 顶部龙门倒挂（138）、`tilted` 斜台底座（127）、`wall` 侧壁挂装（15）
- **刚体末端工具（TCP）**：`straight_gun`（858）、`angled_gun`（837）、`l_bracket_tool`（834）
- **场景工位布局**：`bilateral_line`（237）、`ceiling_floor_mix`（126）、`asymmetric_cluster`（117）、`ring_surround`（106）、`wall_tilted_mix`（14）

### 3. 目标 6-DoF 路径类型构成（总计 12,484 条）
- `surface_seam`（工艺离缝表面路径）：**5,352 条**（42.9%）
- `free_space_curve`（3D 自由空间曲线）：**3,961 条**（31.7%）
- `long_handoff_seam`（跨臂展换臂分段长路径）：**3,171 条**（25.4%）

---

## 四、可视化抽检产物

服务器端 `/mnt/sdc/ubuntu/zbw/3D_path_planning/renders/mp3d_v1_showcase/` 保留了覆盖全部 12 种拓扑子类型的代表场景四视图高清 PNG 与自包含交互式 Plotly 3D 动画 HTML，随时可用于演示与算法结果对比。
