# 3D 多机械臂协同路径规划（Multi-Robot 3D Path Planning）

本项目面向工业制造（汽车白模涂胶、焊接、滚边、打磨）及更广泛通用 3D 复杂多腔几何场景，研发通用的 **3D 空间多机械臂协同路径规划算法（Multi-Robot 3D Path Planning Algorithm）**。

项目分两阶段推进：
- **阶段一（当前处于 `MP3D-Synth v4.1` 里程碑：涂装工站实测标定 + 结构折痕图与四级多尺度多臂接力路径引擎，12 例全类别原型已通过零信任验收与逐图视觉审阅）**：构建融合真实工业机器人 CAD、真实/公开汽车白车身（Body-in-White, BIW）与弹性多孔通用复杂拓扑、单场景 ≥ 100 条 6-DoF 多尺度折痕/接缝目标加工路径、100% 构造级保证可解（Feasibility by Construction）的虚拟基准数据集。
- **阶段二（后续推进）**：基于该数据集研发最小化总完工时间（Makespan）的多机械臂无碰撞协同路径规划与任务分配算法。

---

## 一、MP3D-Synth v4.1 核心架构与指标升级

1. **真实工业机器人 CAD 混合池 + 涂装工站标定比例（~70% Real Isaac CAD + ~30% 参数化 6R）**：
   - 机械臂数量严格控制在 2~5 台（固定底座 6 轴串联臂，不含第 7 轴滑轨），约 70% 直接实例化来自 Isaac Sim 6.0 工业资产库的真实多品牌 6-DoF 工业机器人（Fanuc M-710iC/20M & 12L、Fanuc R-2000iD/210FH、Fanuc M-20iD、KUKA KR210 L150、Comau N-220-2.7、Kawasaki RS080N、Yaskawa NEX35、UR20），附带真实多连杆铸件 CAD 与精确拟合胶囊碰撞体；
   - 全系标配对标 `涂装工站` 蔚来 F2 级细长折角/L 型/直杆点胶长枪（总长 `0.45~0.58 m`）与落地工业增高钢底座（Pedestal Riser），采用对标产线实测站位的 `pedestal_bilateral` / `ceiling_floor_mix` / `ring_surround` 工位布局。
2. **真实/公开多车型汽车白车身 + 弹性多孔工业与奇异拓扑**：
   - **汽车白车身 `automotive_biw`**：直接纳入 4 款真实全尺寸白车身（本地授权 SUV 白车身 + 公开 DrivAer 溜背跑车 + CCSA Toyota Yaris 掀背 + CCSA Toyota Camry 轿车，经降面清洗与门窗标定，仅存于服务器端 `assets/public_biw/`，绝不上传 GitHub）及程序化全尺寸 `sports_coupe_biw` / `sedan_biw` / `suv_biw` / `van_frame`；
   - **弹性多孔工业大件 `industrial_csg` 与密封弹性奇异体 `exotic_topology`**：严守单孔面积/跨度上限与 3D 体素大开口审计门禁（奇异体单口 ≤ `0.66 m`，杜绝大豁口），同时放宽孔洞总数（2~11 弹性取值）与相邻孔洞实心壁柱净距（10~38 cm 弹性取值）。
3. **涂装工站标定的通用结构折痕图（`CreaseSeamGraph`）+ 四级帕累托多尺度长短路径 + 1~3 臂接力拼接（v4.1 核心突破）**：
   - **全拓扑通用结构接缝提取（`CreaseSeamGraph`）**：通过 `4 mm` 拓扑焊点合并、锐二面角折痕边（`≥ 22°`）、T 型板件三通边、开放翻边边界与长边细分，以及面向光滑奇异 SDF 曲面的离散曲率/法向散度谷脊图，彻底摒弃“平坦板中央短直巧克力棒”，让 **69%~94%**（真实白车身 **92%~94%**）目标路径紧密贴合车底板-门槛梁接缝、门窗框立柱、顶盖导水槽、横梁折角、CSG 隔板棱角与奇异体凹谷；
   - **四级帕累托多尺度总长度标定**：全尺寸汽车白车身总路径长 **33.8~46.3 m**（均值 `39.2 m`），紧凑工业/奇异体 **24.9~29.7 m**，全部场景严格 ≥ 100 条路径；涵盖 `L4_backbone`（`1.00~2.29 m` 贯通主干长缝，占总长 `28.6%`）、`L3_long`（`0.45~1.00 m`，占 `21.7%`）、`L2_medium`（`0.18~0.45 m`）与 `L1_short`（`0.06~0.18 m` 角落短封口）；
   - **真实工业多弯形态与六分区全覆盖**：`L_bend` / `U_or_Z_bend` / `smooth_arc` / `multi_bend_3D` 非直线弯曲形态按长度占比达 **81.9%**（旧版 v4 仅 `4.8%`）；六大语义表面区（内天花板、内侧板、内前后板、内底板折角、外天花板折槽、简单外路径）均衡覆盖，内腔路径占比稳定 **78%~84%**，简单外路径封顶 **≤ 10%**。
4. **精确三角网格 BVH 零误差碰撞 + 平行输运姿态 + 1~3 臂贪心区间覆盖接力**：
   - 碰撞引擎基于 `coal.BVHModelOBBRSS` 实现原始三角网格零封洞、零弦误差精确检测（约 `45 μs/次`）；
   - 规划器新增沿弯曲折痕的平行输运（Parallel Transport）自然喷嘴姿态、通用 **1~3 臂多窗口贪心区间覆盖接力拼接（Greedy Interval Cover Handoff）** 与走廊锚定 `CreaseSeamGraph` 快速采缝；全部 12 例原型经独立磁盘重载零信任核验：**12/12（100.0%）通过，臂-工件碰撞 = 0、单臂自碰 = 0、静态底座重叠 = 0、6-DoF 全覆盖 = 100.0%、Home-to-Home 连通 = 100%、最差位姿误差 `1.43 mm / 11.3 mrad`**。
5. **统一 Blender 5.2.6 LTS 实体可视化管线**：
   - 支持直接加载真实 Isaac Sim 多连杆 `.obj` CAD 铸件与工业钢制增高底座，并对 `L4 ≥ 1.0 m` 主干长路径采用加粗发光管视觉区分，输出自包含 30 fps 关键帧动画 `.blend` 工程与深蓝工业展厅四视角 Cycles 高清审图合图。

---

## 二、目录结构

```text
3D_path_planning/
├── configs/                  # 数据集生成 YAML 配置文件（v4_1_prototype_12.yaml 等）
├── docs/                     # 中文规范文档、生成原理与 v4.1/v2 质量审计报告
├── scripts/                  # 数据集构建、资产提取、零信任核验、Blender 5.2.6 渲染与 GitHub 同步脚本
├── src/mp3d_dataset/         # 核心 Python 包（真实CAD/参数化机械臂、CreaseSeamGraph 折痕路径、BVH碰撞、多臂接力规划、Blender）
├── tests/                    # pytest 全量自动化单元测试套件（18 项测试）
├── assets/                   # 真实机器人 CAD 与真实白车身资产（仅保存在服务器端，已被 .gitignore 严格忽略）
└── datasets/                 # 生成的虚拟数据集（仅保存在服务器端，已被 .gitignore 严格忽略）
```

---

## 三、快速使用（服务器端隔离环境）

服务器端所有脚本统一通过项目内专属 Conda 环境执行，并将所有运行缓存严格隔离在 `.cache/` 内：

```bash
PROJ=/mnt/sdc/ubuntu/zbw/3D_path_planning
export PYTHONPATH="$PROJ/src"
export LD_LIBRARY_PATH="$PROJ/.conda_env/lib:${LD_LIBRARY_PATH:-}"
export TMPDIR="$PROJ/.cache/tmp"
export MPLCONFIGDIR="$PROJ/.cache/matplotlib"
export XDG_CACHE_HOME="$PROJ/.cache/xdg_cache"
export XDG_CONFIG_HOME="$PROJ/.cache/xdg_config"
export HOME="$PROJ/.cache/home"

# 1. 运行全量单元测试（18 项）
"$PROJ/.conda_env/bin/pytest" -v "$PROJ/tests" --basetemp="$PROJ/.cache/tmp/pytest_v41"

# 2. 生成 MP3D-Synth v4.1 里程碑：12 个待审阅原型
"$PROJ/.conda_env/bin/python" -u "$PROJ/scripts/generate_dataset.py" \
  --config "$PROJ/configs/v4_1_prototype_12.yaml" --workers 4

# 3. 独立零信任物理核验
"$PROJ/.conda_env/bin/python" -u "$PROJ/scripts/verify_dataset.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v4_1_prototype_12"

# 4. 使用 Blender 5.2.6 LTS 导出自包含 .blend 动画工程与 Cycles 四视角高清图
CUDA_VISIBLE_DEVICES=2 "$PROJ/.conda_env/bin/python" -u "$PROJ/scripts/export_blender.py" \
  --dataset_dir "$PROJ/datasets/mp3d_v4_1_prototype_12" \
  --output_dir "$PROJ/datasets/mp3d_v4_1_prototype_12_renders" \
  --all_scenes --workers 1 --samples 40 --res_x 960 --res_y 640
```

### 在阶段二算法代码中加载数据集

```python
from mp3d_dataset.pipeline.loader import MP3DDataset

dataset = MP3DDataset("/mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v4_1_prototype_12", split="train")
sample = dataset.load_scene(0, include_witness=False)
print(
    sample.metadata.scene_id,
    sample.metadata.schema_version,       # "4.1"
    sample.metadata.topology_subtype,
    len(sample.robots),
    len(sample.paths),
    round(sample.metadata.total_path_length_m, 2),
    sample.metadata.length_tier_counts,   # {"L1_short": ..., "L2_medium": ..., "L3_long": ..., "L4_backbone": ...}
    sample.metadata.shape_class_counts,   # {"straight": ..., "smooth_arc": ..., "L_bend": ..., "U_or_Z_bend": ..., "multi_bend_3D": ...}
)
kins = sample.build_kinematics()
wp_collider = sample.build_workpiece_collider(collision_mode="bvh")
```
