# 数据集统一规范（MP3D-Synth v1 Data Schema）

本文档定义 **3D 多机械臂协同路径规划虚拟数据集（MP3D-Synth v1）** 的数学契约、坐标系约定、磁盘目录布局与字段规范，确保阶段一（数据生成）与阶段二（协同路径规划算法）无缝衔接。

---

## 一、物理量纲与坐标系约定（Units & Coordinate System）

| 规范项 | 约定标准 | 说明 |
| :--- | :--- | :--- |
| 坐标系类型 | 全局右手笛卡尔坐标系（Right-Handed World Frame） | `+Z` 竖直向上，`Z = 0` 为默认地面参考平面 |
| 长度单位 | 米（`m`） | 工件中心大致位于 `(0, 0, z_center)` |
| 角度单位 | 弧度（`rad`） | 关节角、角速度 `rad/s`、角加速度 `rad/s^2` |
| 时间单位 | 秒（`s`） | 轨迹时间戳与总完工时间（Makespan） |
| 四元数顺序 | `[qx, qy, qz, qw]`（单位四元数，标量在后） | 与 `scipy.spatial.transform.Rotation` 及 `Pinocchio XYZQUAT` 严格一致 |

---

## 二、问题数学定义（Problem Formulation）

给定一个场景样本 $\mathcal{S} = (\mathcal{W}, \{\mathcal{R}_0, \dots, \mathcal{R}_{N-1}\}, \{P_0, \dots, P_{M-1}\})$：

1. **复杂 3D 工件与障碍物 $\mathcal{W} \subset \mathbb{R}^3$**：
   - 以轻量化视觉三角网格（`workpiece_visual.obj`）与 CoACD 凸分解碰撞代理集 $\mathcal{W}_{\text{col}} = \{H_1, \dots, H_C\}$（`workpiece_collision.npz`）表示。
2. **异构固定底座 6 轴串联臂集合 $\{\mathcal{R}_i\}_{i=0}^{N-1}$**：
   - 每台臂具有固定基座位姿 $T^{\text{world}}_{\text{base},i} \in SE(3)$、6 个旋转关节 $q_i(t) \in [q_{i,\min}, q_{i,\max}] \subset \mathbb{R}^6$、关节速度与加速度上限 $|\dot{q}_i(t)| \le \dot{q}_{i,\max}$、$|\ddot{q}_i(t)| \le \ddot{q}_{i,\max}$、连杆碰撞胶囊体集合及固定末端工具中心点（Tool Center Point, TCP）变换 $T^{\text{flange}}_{\text{tcp},i}$。
   - 每台臂在时刻 $t=0$ 从初始安全位姿 $q_{i,\text{home}}$ 出发，完成全部任务后返回 $q_{i,\text{home}}$。
3. **6-DoF 目标加工路径集合 $\{P_k\}_{k=0}^{M-1}$**：
   - 每条路径 $P_k$ 由 $L_k \ge 2$ 个按弧长均匀采样的 6-DoF 路点构成：
     $$P_k = \big\{(p_{k,j} \in \mathbb{R}^3,\; q_{k,j} \in \mathbb{S}^3,\; s_{k,j} \in [0, S_k])\big\}_{j=0}^{L_k-1}$$
   - **双向与换臂分段覆盖条件（Bidirectional & Splittable Coverage）**：
     - 路径 $P_k$ 可拆分为 $r_k \ge 1$ 个连续索引区间 $\{[a_m, b_m]\}_{m=1}^{r_k}$（$0 \le a_m < b_m \le L_k - 1$），且所有区间的并集完整覆盖全部相邻微元区间 $[0, L_k - 1]$；
     - 每个子区间可由**任意一台机械臂**沿**正向**（$a_m \to b_m$）或**反向**（$b_m \to a_m$）连续跟踪，要求全程末端 TCP 与目标路点满足位置误差 $\le 2\text{ mm}$、姿态旋转角误差 $\le 0.01\text{ rad}$、且加工进给速度不超过 $v_{\max,k}$。
4. **碰撞约束与优化目标**：
   - 对任意时刻 $t \in [0, T_{\text{makespan}}]$：
     - 任意机械臂与工件凸包集合无碰撞；
     - 任意两台不同机械臂之间无互碰撞（Inter-Robot Collision Avoidance）；
     - 任意单台机械臂非相邻连杆之间无自碰撞（Self-Collision Avoidance）。
   - 优化目标：最小化总完工时间 $\min T_{\text{makespan}}$。

---

## 三、单样本磁盘目录与文件格式

```text
datasets/mp3d_v1/
├── dataset_index.json
├── train/ (或 val/、test/)
│   └── scene_00001/
│       ├── metadata.json             # 场景级元信息与质检摘要
│       ├── workpiece_visual.obj      # 流形三角网格（米为单位）
│       ├── workpiece_collision.npz   # CoACD 凸分解碰撞体集合
│       ├── robots/
│       │   ├── robots.json           # 全部异构机械臂完整参数 JSON
│       │   ├── robot_0.urdf          # 标准 URDF（与 Pinocchio/PyBullet/MuJoCo 兼容）
│       │   └── ...
│       ├── paths.npz                 # 全部目标路径数值数组
│       ├── paths_meta.json           # 路径语义与覆盖属性元数据
│       └── witness_solution.npz      # 构造期保底可行见证解（存在性证明与参考上界）
```

### 关键文件内容规范

1. **`workpiece_collision.npz`**：
   - `num_hulls`: 标量整数 $C$；
   - `hull_{c}_vertices`: `float64 (V_c, 3)` 凸包顶点；
   - `hull_{c}_faces`: `int32 (F_c, 3)` 凸包三角面索引。
2. **`paths.npz`**：
   - `num_paths`: 标量整数 $M$；
   - `path_{k}_positions`: `float64 (L_k, 3)` 末端 TCP 位置 `[x, y, z]`；
   - `path_{k}_quaternions`: `float64 (L_k, 4)` 单位四元数 `[qx, qy, qz, qw]`；
   - `path_{k}_arc_lengths`: `float64 (L_k,)` 累计弧长 `s`（米）。
3. **`witness_solution.npz`**：
   - `timestamps`: `float64 (T,)` 统一同步采样时间轴（步长 $\le 0.02\text{ s}$）；
   - `joint_trajectories`: `float64 (N, T, 6)` 所有机械臂的同步连续关节角轨迹；
   - `assignments_json`: UTF-8 字符串，记录每条路径的分段起止索引、执行机械臂 ID、遍历方向（`+1`/`-1`）与起止时间窗；
   - `witness_makespan`: `float64` 标量，见证解总完工时间上界。
