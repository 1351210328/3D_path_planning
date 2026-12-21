"""虚拟引导轮廓与 6-DoF 目标加工路径生成子包。"""

from .guide_manifolds import GuideWorkspace, sample_guide_workspace
from .path_generator import generate_candidate_paths

__all__ = ["GuideWorkspace", "sample_guide_workspace", "generate_candidate_paths"]
