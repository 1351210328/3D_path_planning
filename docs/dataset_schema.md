# 数据集统一规范（MP3D-Synth v2 Data Schema）

本文档定义 **3D 多机械臂协同路径规划虚拟数据集（MP3D-Synth v2, `schema_version="2.0"`）** 的数学契约、坐标系约定、磁盘目录布局、孔洞语义及零信任校验规范，确保阶段一（虚拟数据集构建）与阶段二（多机协同路径规划算法）无缝对接。

---

## 一、物理量纲与坐标系约定（Units & Coordinate System）

| 规范项 | 约定标准 | 说明 |
| :--- | :--- | :--- |
| 坐标系类型 | 全局右手笛卡尔坐标系（Right-Handed World Frame） | `+Z` 竖直向上，`Z = 0` 为工站地面平面 |
| 长度单位 | 米（`m`） | 工件中心大致位于 `(0, 0, z_center)`，尺寸约 `2.6~3.8 m` |
| 角度单位 | 弧度（`rad`） | 关节角、角速度 `rad/s`、角加速度 `rad/s^2` |
| 时间单位 | 秒（`s`） | 轨迹时间戳（默认 `dt = 0.025 s`）与总完工时间（Makespan） |
| 四元数顺序 | `[qx, qy, qz, qw]`（单位四元数，标量在后） | 与 `scipy.spatial.transform.Rotation` 及 `Pinocchio XYZQUAT` 严格一致 |

---

## 二、问题数学定义（Problem Formulation）

给定一个 v2 全高难场景样本 $\mathcal{S} = (\mathcal{W}, \mathcal{H}, \{\mathcal{R}_0, \dots, \mathcal{R}_{N-1}\}, \{P_0, \dots, P_{M-1}\})$：

1. **巨型封闭多腔带窄洞工件 $\mathcal{W} \subset \mathbb{R}^3$ 与孔洞语义集 $\mathcal{H}$**：
   - 流形视觉网格（`workpiece_visual.obj`）与精确零封洞凸分解碰撞体集合 $\mathcal{W}_{\text{col}} = \{H_1, \dots, H_C\}$（`workpiece_collision.npz`）；
   - 显式孔洞元数据列表 $\mathcal{H} = \{\text{Portal}_0, \dots, \text{Portal}_{K-1}\}$（`portals.json`），记录每个贯通孔洞的形状（`rect` / `circle`）、中心坐标、指向外部的单位法向、切向基底、口径宽高、壁厚与内腔包围盒。
2. **2~5 台粗壮实体异构固定底座 6 轴串联臂集合 $\{\mathcal{R}_i\}_{i=0}^{N-1}$（$2 \le N \le 5$）**：
   - 每台臂具有固定基座位姿 $T^{\text{world}}_{\text{base},i} \in SE(3)$、6 个旋转关节 $q_i(t) \in [q_{i,\min}, q_{i,\max}] \subset \mathbb{R}^6$、关节速度与加速度上限 $|\dot{q}_i(t)| \le \dot{q}_{i,\max}$、$|\ddot{q}_i(t)| \le \ddot{q}_{i,\max}$、与真实工业体态 1:1 对齐的粗壮实体连杆碰撞胶囊体集合及固定刚体末端工具变换 $T^{\text{flange}}_{\text{tcp},i}$。
   - 全部底座间静态无重叠且与工件严格保持安全净空；每台臂在 $t=0$ 从无碰初始待机姿 $q_{i,\text{home}}$ 出发，完成全部任务后返回 $q_{i,\text{home}}$。
3. **6-DoF 目标加工路径集合 $\{P_k\}_{k=0}^{M-1}$**：
   - 每条路径按弧长等间距采样为 `[x, y, z, qx, qy, qz, qw, s]`，按工艺语义分为三类：
     - `portal_interior_seam`：深入封闭腔室内部、需经紧致孔洞探入加工的 6-DoF 路径（`is_interior = true`，绑定 `portal_id`）；
     - `portal_rim_seam`：紧贴门窗框/圆孔边缘工艺离缝的涂胶/焊缝/打磨路径；
     - `cross_portal_handoff_seam`：跨越巨型工件外轮廓/顶框/侧围的跨臂展换臂分段长路径。
   - **双向与换臂分段覆盖条件（Bidirectional & Splittable Coverage）**：
     - 路径 $P_k$ 可拆分为 $r_k \ge 1$ 个连续索引区间 $\{[a_m, b_m]\}_{m=1}^{r_k}$，区间并集完整覆盖 $[0, L_k - 1]$；
     - 每段可由任意机械臂沿正向或反向连续跟踪，要求全程末端 TCP 与目标路点位置误差 $\le 2\text{ mm}$、姿态旋转角误差 $\le 0.015\text{ rad}$、且加工进给速度不超过 $v_{\max,k}$。
4. **阶段一见证解约束与阶段二算法优化目标的区别（关键设计契约）**：
   - **阶段一保底见证解（`witness_solution.npz`）**：严格证明“每台臂均存在从 `home_q` 出发绕障进洞、低前三轴摆幅覆盖全路径再安全退洞回 `home_q` 的**臂-工件绝对零碰撞、单臂零自碰、底座零静态重叠**可行解”；刻意允许并行多臂之间存在合理的动态臂间干涉（记录在 `inter_robot_conflict_frames` 中），避免人为错峰掩盖多机协调难度。
   - **阶段二协同路径规划算法目标**：在满足**臂-工件零碰撞 + 单臂零自碰 + 机械臂间动态零互碰（Inter-Robot Collision Avoidance）**与 100% 路径覆盖的前提下，联合优化任务分配、分段换臂点、遍历方向与无碰时空轨迹，最小化总完工时间 $\min T_{\text{makespan}}$。

---

## 三、单样本磁盘目录与文件格式

```text
datasets/mp3d_v2/
├── dataset_index.json                # 全局索引（train 400 / val 50 / test 50 汇总）
├── verification_report.json          # 独立零信任 500/500 全量核验审计报告
├── train/ (以及 val/、test/)
│   └── scene_00000/
│       ├── metadata.json             # 场景级连续复杂度指标与零信任质检摘要
│       ├── workpiece_visual.obj      # 流形三角网格（米为单位）
│       ├── workpiece_collision.npz   # 精确零封洞凸分解碰撞体集合
│       ├── portals.json              # 规整孔洞位置、法向、口径与内腔定义
│       ├── robots/
│       │   ├── robots.json           # 全部 2~5 台粗壮异构机械臂完整参数 JSON
│       │   ├── robot_0.urdf          # 标准 URDF（胶囊体碰撞严格 1:1 等价）
│       │   └── ...
│       ├── paths.npz                 # 全部 6-DoF 目标路径数值数组
│       ├── paths_meta.json           # 路径类型、孔洞绑定、双向与分段元数据
│       └── witness_solution.npz      # 单臂-工件绝对无碰完整进出洞见证轨迹
```

### 关键新增字段说明（Schema v2.0）

- **`metadata.json`**：
  - `schema_version`: `"2.0"`；`difficulty`: 统一为 `"hard"`（全高难标准）；
  - `num_portals`: 工件上的规整贯通孔洞总数；
  - `num_interior_paths`: 真正深入腔室内部需穿洞加工的路径数；
  - `workpiece_extents_m`: 工件 `[Lx, Ly, Lz]` 物理包围盒三轴尺寸（m）；
  - `avg_j123_work_range_rad`: 全场加工段前三轴（J1/J2/J3）平均角位移幅度（rad）；
  - `inter_robot_conflict_frames`: 并行见证解中的动态臂间冲突帧数（用于量化阶段二多机协同难度）。
- **`verification`（零信任核验摘要）**：
  - 硬红线：`workpiece_collisions == 0`、`self_collisions == 0`、`static_base_collisions == 0`、`joint_limit_violations == 0`、`vel_limit_violations == 0`、`home_to_start_verified == true`、`path_coverage_ratio >= 0.9999`；
  - 统计项：`min_workpiece_clearance_m`、`inter_robot_collisions`、`min_inter_robot_clearance_m`、`avg_j123_work_range_rad`、`max_j123_work_range_rad`。
