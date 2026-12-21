# 3D 多机械臂协同路径规划（Multi-Robot 3D Path Planning）

本项目面向工业制造（汽车白模涂胶、焊接、滚边、打磨）及更广泛通用 3D 复杂几何场景，研发通用的 **3D 空间多机械臂协同路径规划算法（Multi-Robot 3D Path Planning Algorithm）**。

项目分两阶段推进：
- **阶段一（当前已完成框架与数据集）**：构建 100% 构造级保证可解（Feasibility by Construction）的大规模虚拟数据集 **`MP3D-Synth v1`**。
- **阶段二（后续推进）**：基于该数据集研发最小化总完工时间（Makespan）的多机械臂无碰撞协同路径规划与任务分配算法。

---

## 一、数据集核心特征（MP3D-Synth v1）

1. **异构固定底座 6 轴串联臂（Heterogeneous Fixed-Base 6-DoF Manipulators）**：
   - 场景内包含 $2 \sim 8$ 台机械臂，涵盖 3 种工业运动学构型家族（球形腕工业臂 `industrial_spherical`、偏置腕臂 `offset_wrist`、紧凑折臂 `compact_bent_elbow`），连杆尺寸、连杆半径、关节限位、速度/加速度上限及末端工具刚体（直枪/折角枪/L 型工具）全异构随机化；
   - 支持 5 类多形态工位布局（双侧产线、环形围合、非对称混排、地面+顶置倒挂、地面+侧壁/斜台）；每台臂均导出标准 `URDF` 资产。
2. **完整 6-DoF 固定位姿、双向、可换臂分段的目标路径**：
   - 每条路径均以弧长等间距采样为 `[x, y, z, qx, qy, qz, qw, s]`，涵盖工件工艺离缝表面路径（Standoff Surface Seams）、自由空间 3D 曲线（Free-Space Curves）与跨臂展必换臂分段长路径（Long Handoff Seams）。
3. **逆向“先解后建 + 去烙印”三大复杂拓扑谱系**：
   - **类汽车白模（`automotive_biw`）**：底盘纵横梁、立柱、车顶框、门窗开洞、内舱隔板与加强筋；
   - **通用工业 CSG（`industrial_csg`）**：空间桁架、多舱机箱、带肋机壳与管廊支架（基于 `manifold3d` 流形布尔）；
   - **奇异高亏格拓扑（`exotic_topology`）**：TPMS 三周期极小曲面（Gyroid / Schwarz P）、扭曲环面管网、融球有机洞窟与偏心多孔笼架（自带大量诱饵通道）。
4. **100% 零信任磁盘重载终检**：
   - 每个样本均在落盘后通过独立的 `Pinocchio + coal` 碰撞与运动学引擎重新加载并回放见证轨迹，确保 **0 工件碰撞、0 臂间互碰、0 自碰撞、100% 6-DoF 覆盖达标**。

---

## 二、目录结构

```text
3D_path_planning/
├── configs/                  # 数据集生成 YAML 配置文件（原型 / 正式全量）
├── docs/                     # 中文设计规范文档与数据集质量审计报告
├── scripts/                  # 生成、独立全量验证、可视化渲染与 GitHub 辅助脚本
├── src/mp3d_dataset/         # 核心 Python 包（机械臂/路径/见证解/扫掠包络/拓扑/管线/加载器）
├── tests/                    # pytest 自动化单元测试套件
└── datasets/                 # 生成的虚拟数据集（仅保存在服务器端，已被 .gitignore 忽略）
```

---

## 三、快速使用（服务器端隔离环境）

服务器端所有脚本统一通过项目内专属 Conda 环境执行，并将运行缓存定向至 `.cache/`：

```bash
PROJ=/mnt/sdc/ubuntu/zbw/3D_path_planning
export PYTHONPATH="$PROJ/src"
export TMPDIR="$PROJ/.cache/tmp"
export MPLCONFIGDIR="$PROJ/.cache/matplotlib"
export XDG_CACHE_HOME="$PROJ/.cache/xdg"

# 1. 运行单元测试
"$PROJ/.conda_env/bin/pytest" -v "$PROJ/tests"

# 2. 生成原型或完整数据集
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/generate_dataset.py" \
  --config "$PROJ/configs/default_dataset.yaml"

# 3. 独立零信任全量验证
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/verify_dataset.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v1" --workers 32

# 4. 渲染抽检场景多视角图与交互式 3D HTML
"$PROJ/.conda_env/bin/python" "$PROJ/scripts/render_samples.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v1" --output_dir "$PROJ/renders/preview" --num_per_group 2
```

### 在算法代码中加载数据集

```python
from mp3d_dataset.pipeline.loader import MP3DDataset

dataset = MP3DDataset("/mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v1", split="train")
sample = dataset[0]
print(sample.metadata.scene_id, sample.metadata.topology_family, len(sample.robots), len(sample.paths))
```
