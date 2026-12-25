"""v6.0 统一几何原语模块（Capsule / Cone / TriPyramid 四端严格一致）。"""

from .shapes import (
    canonical_z_align_matrix,
    export_tip_obj_mesh,
    make_tip_coal_shape,
    sample_primitive_spheres_local,
    tri_pyramid_vertices_faces,
)

__all__ = [
    "canonical_z_align_matrix",
    "export_tip_obj_mesh",
    "make_tip_coal_shape",
    "sample_primitive_spheres_local",
    "tri_pyramid_vertices_faces",
]
