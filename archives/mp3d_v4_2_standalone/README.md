# MP3D-Synth v4.2 独立封存备选版（Standalone Archived Baseline）

本目录是 **MP3D-Synth v4.2（`schema_version = "4.2"`）** 的完整、自包含、零旧版依赖封存包，作为后续高阶几何微细节迭代（v5+）的稳定兜底备选方案。

---

## 一、独立性与封存特性

1. **零旧版代码依赖**：
   - 包含完整独立的 `src/mp3d_dataset/`（24 个运行模块，无任何 v1/v2/v3 废弃源码或废弃配置），所有 CLI 脚本（`generate_dataset.py`、`verify_dataset.py`、`export_blender.py`）启动时自动将**本目录自身的 `src/`** 置于 `sys.path[0]`，将其单独复制到任意目录均可直接运行，不会误载其他版本的 `mp3d_dataset`。
2. **外部大资产与工具解耦定位**：
   - 真实机器人 CAD（`assets/robots_isaac/`）、真实汽车白车身（`assets/public_biw/`）与工具模型（`assets/tools/`）按优先级自动检索：环境变量 `MP3D_ASSETS_DIR` → 本目录 `./assets` → 向上回溯父目录 `assets/` → 服务器默认资产路径；若环境中不存在真实资产目录，自动优雅退化为 100% 参数化 6R 机械臂与程序化白车身，照常可独立跑通！
   - Blender 5.2.6 LTS 可执行文件按优先级检索：`--blender_bin` → `MP3D_BLENDER_BIN` → 本目录/父目录 `.tools/blender-5.2.6/blender` → 系统 `PATH`。
3. **内置已验收基线指标（12 例全类别原型零信任实测）**：
   - 独立零信任 BVH 校验：**12 / 12（100.0%）通过**（臂-工件/自碰/静态底座碰撞全 `0`，最差误差 `0.95 mm / 11.55 mrad`）；
   - **`L4`（`≥ 1.0 m`）内腔角落占比：`98.0%`（98/100）**，**`L3`（`0.45~1.0 m`）内腔占比：`96.7%`（208/215）**；
   - 汽车白车身均值总路径长 **`45.15 m`**，结构折痕贴合 **`90.1%`**，非直线形态占比 **`87.4%`**，加工段 `J1-J3` 均值 **`13.8°`**；
   - 单元测试套件：**`pytest 18 / 18` 全部通过**。

---

## 二、目录结构

```text
mp3d_v4_2_standalone/
├── README.md                          # 本独立封存版运行说明
├── VERSION_MANIFEST.json              # 封存版本元信息与全文件 SHA256 清单
├── pyproject.toml                     # 独立 Python 包元数据（mp3d-dataset-v4-2 == 4.2.0）
├── configs/
│   ├── v4_2_prototype_12.yaml         # 12 例全类别审阅原型配置
│   └── v4_2_dataset_full_500.yaml     # 500 例全量基准数据集开箱即用配置
├── docs/
│   └── v4_2_path_engine_and_report.md # v4.2 算法技术说明与 12 例零信任审计报告
├── scripts/
│   ├── generate_dataset.py            # 数据集批量生成入口（自动锁定本包 src/）
│   ├── verify_dataset.py              # 独立零信任物理校验入口
│   ├── export_blender.py              # Blender 5.2.6 LTS 实体动画与四视角渲染入口
│   ├── extract_isaac_robots.py        # 真实 Isaac 机器人 CAD 提取工具（按需）
│   ├── prepare_public_biw.py          # 真实/公开汽车白车身标准化工具（按需）
│   └── run_standalone_selftest.sh     # 一键隔离自检脚本（验证 100% 脱离主仓库独立运行）
├── src/mp3d_dataset/                  # 完整自包含核心包（24 模块）
└── tests/                             # 全量 18 项 pytest 单元测试
```

---

## 三、脱离主仓库独立运行命令（以服务器专属 Conda 环境为例）

```bash
ARCHIVE_DIR=/path/to/mp3d_v4_2_standalone
PY=/mnt/sdc/ubuntu/zbw/3D_path_planning/.conda_env/bin/python
export LD_LIBRARY_PATH=/mnt/sdc/ubuntu/zbw/3D_path_planning/.conda_env/lib:${LD_LIBRARY_PATH:-}
export MP3D_ASSETS_DIR=/mnt/sdc/ubuntu/zbw/3D_path_planning/assets
export MP3D_BLENDER_BIN=/mnt/sdc/ubuntu/zbw/3D_path_planning/.tools/blender-5.2.6/blender
export TMPDIR=/mnt/sdc/ubuntu/zbw/3D_path_planning/.cache/tmp

cd "$ARCHIVE_DIR"

# 1. 一键隔离自检（验证加载路径严格位于本目录，运行全部 18 项单元测试）
bash scripts/run_standalone_selftest.sh

# 2. 直接生成 12 例审阅原型（或改用 configs/v4_2_dataset_full_500.yaml 生成 500 例全量集）
"$PY" -u scripts/generate_dataset.py \
  --config configs/v4_2_prototype_12.yaml \
  --output_dir /mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v4_2_from_archive \
  --workers 6

# 3. 独立零信任物理核验
"$PY" -u scripts/verify_dataset.py \
  --dataset_dir /mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v4_2_from_archive \
  --workers 6

# 4. 导出 Blender 5.2.6 LTS 动画与四视角 Cycles 审图
CUDA_VISIBLE_DEVICES=2 "$PY" -u scripts/export_blender.py \
  --dataset_dir /mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v4_2_from_archive \
  --output_dir /mnt/sdc/ubuntu/zbw/3D_path_planning/datasets/mp3d_v4_2_from_archive_renders \
  --all_scenes --workers 1 --samples 36 --res_x 960 --res_y 640
```
