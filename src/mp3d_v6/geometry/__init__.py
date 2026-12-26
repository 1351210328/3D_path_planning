"""MP3D-Synth v6.0 独立插件化 3D 复杂工件几何引擎包（Zero-Legacy）。"""

from .registry import (
    FAMILY_SUBTYPES,
    HYBRID_SUBTYPES,
    PROCEDURAL_AUTO_SUBTYPES,
    REAL_BIW_SUBTYPES,
    GuideWorkspace,
    WorkpieceBuildResult,
    generate_workpiece,
    list_registered_families,
    register_workpiece,
    sample_guide_workspace,
)
# 触发四大拓扑家族插件自动注册
from . import automotive, exotic, hybrid, industrial  # noqa: F401
from .real_biw import is_real_biw_subtype, load_real_biw_catalog

__all__ = [
    "REAL_BIW_SUBTYPES",
    "PROCEDURAL_AUTO_SUBTYPES",
    "HYBRID_SUBTYPES",
    "FAMILY_SUBTYPES",
    "GuideWorkspace",
    "WorkpieceBuildResult",
    "register_workpiece",
    "list_registered_families",
    "sample_guide_workspace",
    "generate_workpiece",
    "is_real_biw_subtype",
    "load_real_biw_catalog",
]
