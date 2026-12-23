"""v2 封闭厚壁多腔带紧致孔洞三大 3D 拓扑家族与精准凸分解子包。"""

from .automotive import generate_automotive_shell, generate_automotive_workpiece
from .exotic_sdf import generate_exotic_shell, generate_exotic_workpiece
from .industrial_csg import generate_industrial_csg_workpiece, generate_industrial_shell
from .mesh_postprocess import postprocess_and_decompose
from .portal_shells import (
    build_panel_with_circular_hole,
    build_panel_with_rect_holes,
    convex_beam_between,
    convex_prism_from_quad,
    tighten_portals_and_augment_cavities,
)

__all__ = [
    "generate_automotive_shell",
    "generate_industrial_shell",
    "generate_exotic_shell",
    "generate_automotive_workpiece",
    "generate_industrial_csg_workpiece",
    "generate_exotic_workpiece",
    "postprocess_and_decompose",
    "build_panel_with_rect_holes",
    "build_panel_with_circular_hole",
    "convex_prism_from_quad",
    "convex_beam_between",
    "tighten_portals_and_augment_cavities",
]
