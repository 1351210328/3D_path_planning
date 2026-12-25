"""MP3D-Synth v6.0 独立 Blender 5.2.6 LTS 多视角渲染与彩色工程导出包（Zero-Legacy）。"""

from .blender_scene_v6 import find_blender_bin, render_v6_dataset, render_v6_scene

__all__ = ["find_blender_bin", "render_v6_scene", "render_v6_dataset"]
