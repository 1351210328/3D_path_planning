"""
MP3D-Synth v6.0 独立模块化 3D 多机械臂协同路径规划虚拟数据集引擎（零旧版依赖 + NVIDIA Warp GPU 混合加速）。

架构特性：
- 完全独立于旧版 `mp3d_dataset`，由 AST 静态依赖测试锁死 0 旧代码引用；
- 单一真相源配置（`mp3d_v6.config.constraints`）；
- 可热插拔双算力底座（`GpuWarpBackend` 大 Batch GPU 加速 + `CpuCoalBackend` 零信任精确验证）；
- 支持 2× 高密度路径预算（照顾小型紧凑件）、5–15 mm 极紧贴面、圆锥/正三角锥 5–10 mm 外延 TCP、
  工业级板件随形接缝、全谱系多尺度车型与 2–6 臂四面防拥挤立体布局；
- 面向 10,000+ 规模的分片目录 + `.glb` 压缩网格 + SQLite WAL 原子索引。
"""

__version__ = "6.0.0"
