#!/usr/bin/env bash
# MP3D-Synth v4.2 独立封存包一键隔离自检脚本
# 验证将本目录单独拿出来运行（清零外部 PYTHONPATH）时，100% 加载本目录源码并顺利通过测试。

set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${MP3D_PYTHON:-/mnt/sdc/ubuntu/zbw/3D_path_planning/.conda_env/bin/python}"
PYTEST="${MP3D_PYTEST:-/mnt/sdc/ubuntu/zbw/3D_path_planning/.conda_env/bin/pytest}"

export LD_LIBRARY_PATH="/mnt/sdc/ubuntu/zbw/3D_path_planning/.conda_env/lib:${LD_LIBRARY_PATH:-}"
export TMPDIR="${TMPDIR:-/mnt/sdc/ubuntu/zbw/3D_path_planning/.cache/tmp}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$TMPDIR/mpl_v42_selftest}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$TMPDIR/xdg_v42_selftest}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

# 刻意清空外部 PYTHONPATH，仅指向本封存包自身 src/，证明零外部源码依赖！
export PYTHONPATH="$SELF_DIR/src"

echo "[SelfTest] 封存包根目录: $SELF_DIR"
"$PY" -c "
import pathlib, mp3d_dataset
pkg_path = pathlib.Path(mp3d_dataset.__file__).resolve()
self_src = pathlib.Path('$SELF_DIR/src').resolve()
assert str(pkg_path).startswith(str(self_src)), f'误加载外部包: {pkg_path}'
print(f'[SelfTest] 导入路径校验通过: {pkg_path}')
"

cd "$SELF_DIR"
"$PYTEST" -v tests --basetemp="$TMPDIR/pytest_v42_isolated"
echo "[SelfTest] MP3D-Synth v4.2 独立封存包 18/18 隔离自检全部通过！"
