"""MP3D-Synth v6.0 模块化场景构建与多 GPU 并发批量调度包（Zero-Legacy）。"""

from .runner import detect_available_gpus, load_config_and_tasks, run_batch_generation
from .scene_builder import SceneTaskSpec, build_single_scene

__all__ = [
    "SceneTaskSpec",
    "build_single_scene",
    "detect_available_gpus",
    "load_config_and_tasks",
    "run_batch_generation",
]
