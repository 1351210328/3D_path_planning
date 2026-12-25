"""
MP3D-Synth v6.0 零旧版依赖静态 AST 门禁测试（Zero-Legacy AST Static Import Gate）。

强制确保 `src/mp3d_v6/` 与所有 `scripts/v6_*.py` 在任何情况下都不导入、不依赖 `mp3d_dataset` 旧代码！
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _scan_forbidden_imports(py_files: List[Path], forbidden_prefix: str = "mp3d_dataset") -> List[Tuple[str, int, str]]:
    violations: List[Tuple[str, int, str]] = []
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == forbidden_prefix or alias.name.startswith(forbidden_prefix + "."):
                        violations.append((str(p.relative_to(ROOT)), node.lineno, f"import {alias.name}"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == forbidden_prefix or mod.startswith(forbidden_prefix + "."):
                    violations.append((str(p.relative_to(ROOT)), node.lineno, f"from {mod} import ..."))
    return violations


def test_mp3d_v6_has_zero_legacy_imports() -> None:
    v6_pkg = ROOT / "src" / "mp3d_v6"
    assert v6_pkg.exists(), "src/mp3d_v6 目录必须存在"
    files = sorted(v6_pkg.rglob("*.py"))
    scripts_dir = ROOT / "scripts"
    if scripts_dir.exists():
        files.extend(sorted(scripts_dir.glob("v6_*.py")))
    assert len(files) >= 10, f"扫描到的 v6 文件数量异常偏少: {len(files)}"
    violations = _scan_forbidden_imports(files, "mp3d_dataset")
    assert not violations, f"发现禁止的旧版 mp3d_dataset 依赖: {violations}"
