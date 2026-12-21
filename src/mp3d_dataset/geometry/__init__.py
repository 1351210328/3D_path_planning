"""去烙印三大复杂 3D 拓扑家族（类汽车白模 / 通用工业 CSG / 奇异高亏格 SDF）与凸分解后处理子包。"""

from .automotive import generate_automotive_workpiece
from .exotic_sdf import generate_exotic_workpiece
from .industrial_csg import generate_industrial_csg_workpiece
from .mesh_postprocess import postprocess_and_decompose

__all__ = [
    "generate_automotive_workpiece",
    "generate_industrial_csg_workpiece",
    "generate_exotic_workpiece",
    "postprocess_and_decompose",
]
