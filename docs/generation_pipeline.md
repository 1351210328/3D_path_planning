# 封闭多腔窄洞与 RCM 穿洞虚拟数据集生成管线（MP3D-Synth v2 Generation Pipeline）

本文档阐述 **`MP3D-Synth v2`** 的核心生成原理：从 v1 的“自由空间先解后搭积木”全面升级为 **“巨型封闭多腔带孔主壳体先行 → 真实主壳体避障下的 RCM Min-J123 穿洞与 Bi-RRT 进出洞见证规划 → 穿洞扫掠补集孔洞收口边框强化”** 七步闭环管线。

---

## 一、核心升级理念：如何兼顾“极难封闭多腔带窄洞”与“100% 可解”？

如果先在自由空间规划机械臂再放置障碍物，机械臂大臂大范围挥动后的扫掠包络会轻易把车顶、门框和腔壁切碎，退化为“底板搭积木”；反之，若直接随机造封闭多腔网格再盲目规划，很容易陷入死锁无解。

`MP3D-Synth v2` 采用**两阶段混合约束构造（Shell-First + Swept-Volume Collar Tightening）**彻底破解这一矛盾：

1. **Step 1：构造 2.6~3.8 m 巨型封闭厚壁多腔主壳体 $\mathcal{W}_{\text{shell}}$ 与显式孔洞列表 $\mathcal{H}$**
   - **类汽车白车身 `automotive_biw`** 与 **通用工业多腔体 `industrial_csg`**：通过严格不封洞的凸多面体面板切分算子（矩形窗洞网格剖分 + 10 扇区径向凸楔块真圆孔面板 + 斜柱/斜肩棱柱）拼接成完整封闭外壳（车顶、天窗、倾斜 A/B/C 柱、4 个闭合门窗框、三厢后备箱/SUV 密闭尾门、机舱防火墙圆孔、航空机身多圆孔隔框、凸出法兰套筒与多孔钢构箱梁），毫秒级同时输出水密流形视觉网格与 100% 精确、绝不封洞的凸包碰撞群；
   - **奇异高亏格洞窟 `exotic_topology`**：在 3D 规则体素网格上合成厚壁巨型高亏格隐式雕塑（Gyroid 巨石、外凸交织环面结、瑞士奶酪多孔洞窟、双层晶格地测笼），显式掏出中央大洞窟与 7 条平滑紧致贯通隧道，经 Marching Cubes、Taubin 平滑与 CoACD 凸分解构建真实多孔碰撞代理。
2. **Step 2：围绕主壳体布置 2~5 台粗壮实体异构 6R 机械臂**
   - 按真实工业臂加粗连杆与底座体态，确保底座胶囊体严丝合缝贴合安装面且无结构性自碰；
   - 结合孔洞朝向布置工位（双侧产线自动对准车门/检修孔，支持顶置倒挂、环形围合与非对称工站），严格校验静态底座与主壳体净空 $\ge 0.10\text{ m}$、底座间间距 $\ge 0.85\text{ m}$ 并自动校准无碰待机姿态 `home_q`。
3. **Step 3：孔洞正面锥角筛选与 RCM 导向 6-DoF 路径生成**
   - 自动筛选位于机械臂正面可达锥角内的活跃孔洞，在封闭腔室内部 `0.22~0.65 m` 深腔黄金作业区生成 `portal_interior_seam`；
   - 采用**远心枢轴射线定向（Remote Center of Motion, RCM）**使洞内工具轴线自然汇聚至孔洞外侧枢轴点，物理上大幅压缩加工期前三轴摆动；同时生成沿孔缘的 `portal_rim_seam` 与跨臂展的 `cross_portal_handoff_seam`。
4. **Step 4：真实主壳体避障下的 Min-J123 穿洞加工 + 两阶段 Bi-RRT 进出洞求解**
   - 全程依托向量化早停 `WorkpieceCoalCollider.robot_collides` 在真实主壳体碰撞约束下执行多分支穿洞 IK，洞内路径强制启用 Min-J123 抑制与单段前三轴摆幅硬上限；
   - 按“深腔 50% / 跨洞换臂 25% / 孔缘 25%”分桶均衡配额抽取路径，每一段均立刻通过 **Reverse-Retract（多策略沿孔洞中心外法向低摆幅反向抽臂）+ 外部空间 Bi-RRT-Connect + 捷径平滑** 校验并缓存 `Home <-> 洞口 <-> 加工起点/终点` 的完整无碰过渡轨线；
   - 2~5 台臂从 $t=0$ 并行拼接各自完整轨迹，刻意不人为规避臂间动态干涉，自然保留高价值多机冲突度供阶段二算法求解。
5. **Step 5：全局穿洞扫掠包络拼接 + 孔洞收口边框强化（Portal Collar Tightening）与腔内挡板增广**
   - 拼接所有机械臂全程轨迹的完整 3D 扫掠体积 $\mathcal{V}_{\text{swept}}$；
   - 严格于 $\mathbb{R}^3 \setminus \mathcal{V}_{\text{swept}}$ 补集内，沿矩形门窗洞四边合法加装规整收口衬框，并在空腔内部合法空域加装内部加强筋/隔断板（每一个增广原语均经 `coal` 精确复核），将最终穿洞最小净空精准收紧至 `20 mm` 级“机械臂恰好能伸进去”的严苛尺度。
6. **Step 6 & Step 7：标准化落盘与独立零信任终检**
   - 导出 `workpiece_visual.obj`、`workpiece_collision.npz`、`portals.json`、`robots/robot_*.urdf`、`paths.npz`、`witness_solution.npz` 与 `metadata.json`；
   - 独立模块 `verifier.py` 完全丢弃内存状态，从磁盘重新加载 URDF 与凸包群并全帧回放校验，确保 **100% 臂-工件零碰撞、单臂零自碰、底座零静态重叠、Home 首尾连通、6-DoF 精度与全覆盖达标**。

---

## 二、Blender 5.2.6 LTS 实体可视化与动画导出管线

`scripts/export_blender.py` 与 `src/mp3d_dataset/viz/blender_scene.py` 采用“Conda Pinocchio 精确运动学预计算 + Blender 5.2.6 LTS `bpy` 实体建模与 GPU Cycles 渲染”双层解耦架构：
1. 在项目 Conda 环境用 Pinocchio 计算全帧连杆端点、6 轴横置伺服减速机关节轴线与 TCP 世界坐标，并自动锁定全景高光帧（`hero_frame`）与近距穿洞特写帧（`closeup_frame`）；
2. 调用服务器便携版 Blender 5.2.6 LTS（驱动 RTX A6000 OPTIX/CUDA Cycles），构建 1:1 真实体积工业机械臂、拉丝金属/X-Ray 透视双材质工件与发光 3D 管状目标路径，写入 30 fps 关键帧动画，输出 Windows Blender 5.2.6 LTS 双击即可播放的自包含 `.blend` 文件与 2×2 四视角高清审图合图。
