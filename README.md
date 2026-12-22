# 3D 多机械臂协同路径规划（Multi-Robot 3D Path Planning）

本项目面向工业制造（汽车白模涂胶、焊接、滚边、打磨）及更广泛通用 3D 复杂多腔几何场景，研发通用的 **3D 空间多机械臂协同路径规划算法（Multi-Robot 3D Path Planning Algorithm）**。

项目分两阶段推进：
- **阶段一（已完成正式版交付）**：构建 100% 构造级保证可解（Feasibility by Construction）、采用 **Blender 5.2.6 LTS** 实体可视化审验的全高难封闭多腔窄洞虚拟数据集 **`MP3D-Synth v2`**（500 场景，`Train 400 / Val 50 / Test 50`）。
- **阶段二（后续推进）**：基于该数据集研发最小化总完工时间（Makespan）的多机械臂无碰撞协同路径规划与任务分配算法。

---

## 一、数据集核心特征（MP3D-Synth v2）

1. **全高难统一标准（All-Hard Only）**：
   - 取消 `Easy / Medium / Hard` 人为分级，全部 500 个场景均保持高难度紧致穿洞拓扑，通过连续物理指标（孔洞数、洞内路径数、最小工件净空、前三轴平均摆幅、动态臂间冲突帧数等）量化刻画复杂度。
2. **2~5 台粗壮实体异构固定底座 6 轴串联臂（Heterogeneous Solid 6-DoF Manipulators）**：
   - 机械臂数量严格控制在 $2 \sim 5$ 台，按真实工业机器人比例配置粗壮实体体态（底座半径 `0.155~0.185 m`、大臂直径约 `19 cm`、前臂直径约 `13 cm`、直枪/折角枪/L 型刚体工具），视觉体积与碰撞胶囊体（Capsule）1:1 严格一致；
   - 覆盖 3 种工业运动学构型家族（`industrial_spherical` / `offset_wrist` / `compact_bent_elbow`）与 4 类工位布局（`bilateral_line` / `asymmetric_cluster` / `ceiling_floor_mix` / `ring_surround`），均导出标准 `URDF` 文件。
3. **巨型封闭厚壁多腔带紧致孔洞 3D 工件（Full-Scale Closed-Shell Multi-Cavity Workpieces）**：
   - 物理尺寸放大至真实大件级（均值 **`3.14 m × 1.86 m × 1.72 m`**），彻底告别底板搭积木形态，每个工件拥有完整封闭外墙/顶盖、深空腔与平均 **`7.85` 个**规整紧致孔洞（门窗框、天窗、真圆形检修/减重孔、凸出法兰套筒、高亏格贯通隧道）；
   - 覆盖三大拓扑谱系共 **12 种子类型**：
     - **类汽车白车身 `automotive_biw`（35%）**：`sedan_biw`、`suv_biw`、`hatchback_biw`、`van_frame`；
     - **通用工业多腔体 `industrial_csg`（30%）**：`fuselage_bulkhead`、`multi_chamber_vault`、`flanged_pressure_hull`、`cellular_box_girder`；
     - **奇异高亏格洞窟 `exotic_topology`（35%）**：`gyroid_monolith`、`torus_knot_vault`、`swiss_cavern`、`nested_geodesic_cage`。
4. **6-DoF 穿洞加工路径 + RCM 前三轴幅度抑制 + 全程 Home 无碰可达**：
   - 涵盖深腔钻洞路径（`portal_interior_seam`）、孔缘轮廓路径（`portal_rim_seam`）与跨洞换臂分段长路径（`cross_portal_handoff_seam`），均支持正反双向遍历与中途换臂分段；
   - 洞内加工启用远心枢轴定向（Remote Center of Motion, RCM）与前三轴加权抑制（Min-J123），将作业前三轴平均摆幅压缩至 **`36.5°`**；
   - 每一台机械臂均通过 **Reverse-Retract + 双向关节空间 Bi-RRT-Connect** 验证了从 `home_q` 出发绕障进洞到路径起点、加工完安全退洞返回 `home_q` 的完整无碰轨迹。
5. **严守臂-工件零碰撞，刻意解耦并保留动态臂间冲突场景**：
   - 500/500 场景经独立磁盘重载零信任核验：**臂-工件碰撞 = 0、单臂自碰 = 0、静态底座重叠 = 0、Home 连通率 = 100%**，中位最小工件净空收紧至 **`20.7 mm`**；
   - 不在数据生成阶段人为消解多臂之间的动态干涉，80.8% 的场景自然包含多机动态冲突（均值 `380.6` 冲突帧/场景），为阶段二多臂协同避碰与调度算法提供真实的高价值冲突基准。
6. **统一 3D 实体可视化管线（Blender 5.2.6 LTS）**：
   - 内置 `Blender 5.2.6 LTS` 自动化 `bpy` 脚本，支持在服务器 GPU（Cycles OPTIX/CUDA）一键导出带 30 fps 关键帧动画的自包含 `.blend` 工程文件与四视角高清审图合图（含 X-Ray 透视与近距钻洞特写）。

---

## 二、目录结构

```text
3D_path_planning/
├── configs/                  # 数据集生成 YAML 配置文件（v2 原型 / v2 500 场景全量）
├── docs/                     # 中文规范文档、生成原理与 v2 质量审计报告
├── scripts/                  # 数据集构建、零信任全量核验、Blender 5.2.6 渲染与 GitHub 同步脚本
├── src/mp3d_dataset/         # 核心 Python 包（机械臂/路径/封闭孔洞壳体/Bi-RRT/见证解/Blender/加载器）
├── tests/                    # pytest 全量自动化单元测试套件（10 项测试）
└── datasets/                 # 生成的虚拟数据集（仅保存在服务器端，已被 .gitignore 忽略）
```

---

## 三、快速使用（服务器端隔离环境）

服务器端所有脚本统一通过项目内专属 Conda 环境执行，并将所有运行缓存严格隔离在 `.cache/` 内：

```bash
PROJ=/mnt/sdc/ubuntu/zbw/3D_path_planning
export PYTHONPATH="$PROJ/src"
export TMPDIR="$PROJ/.cache/tmp"
export MPLCONFIGDIR="$PROJ/.cache/matplotlib"
export XDG_CACHE_HOME="$PROJ/.cache/xdg_cache"
export XDG_CONFIG_HOME="$PROJ/.cache/xdg_config"
export HOME="$PROJ/.cache/home"

# 1. 运行全量单元测试（10 项）
"$PROJ/.conda_env/bin/pytest" -v "$PROJ/tests"

# 2. 生成 MP3D-Synth v2 全量数据集（500 场景）
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/generate_dataset.py" \
  --config "$PROJ/configs/v2_dataset_full.yaml" --workers 72

# 3. 独立零信任全量复核
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/verify_dataset.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v2" --workers 72

# 4. 使用 Blender 5.2.6 LTS 导出自包含 .blend 动画工程与 Cycles GPU 四视角高清图
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/export_blender.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v2" \
  --output_dir "$PROJ/renders/mp3d_v2_showcase" \
  --max_scenes 12 --samples 48
```

### 在阶段二算法代码中加载数据集

```python
from mp3d_dataset.pipeline.loader import MP3DDataset

dataset = MP3DDataset("/mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v2", split="train")
sample = dataset.load_scene(0, include_witness=False)
print(
    sample.metadata.scene_id,
    sample.metadata.topology_subtype,
    len(sample.robots),
    len(sample.portals),
    len(sample.paths),
)
kins = sample.build_kinematics()
wp_collider = sample.build_workpiece_collider()
```
