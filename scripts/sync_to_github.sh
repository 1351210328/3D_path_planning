#!/usr/bin/env bash
# 服务器端 GitHub 双分支安全同步辅助脚本
# 严格遵守项目全局规则：
# 1. 仅保留 main（稳定版）与 develop（最新版）两个分支；
# 2. 每次常规更新：先将更新前的 develop 覆盖同步到 main，再将服务器最新改动提交到 develop；
# 3. 推送前强制检查不含数据集、大体积二进制文件或 GEMINI.md。

set -euo pipefail

PROJ="/mnt/sdc/ubuntu/zbw/3D_path_planning"
cd "$PROJ"

MSG="${1:-chore: 更新最新代码与文档}"

# 敏感与大文件安全拦截自检
if git status --porcelain | grep -E "GEMINI\.md|assets/|datasets/|renders/|process_files/|\.conda_env/|\.cache/|\.tools/|\.(obj|npz|glb|png|html|blend|blend1)$" >/dev/null 2>&1; then
  echo "[ERROR] 检测到严禁上传的敏感/数据集/大文件，请检查 .gitignore！"
  git status --short
  exit 1
fi

# 确认当前在 develop 分支
git checkout develop

if git rev-parse --verify main >/dev/null 2>&1; then
  # 第一步：将更新前的 develop 覆盖同步到 main（保留上一阶段稳定版）
  git branch -f main develop
fi

# 第二步：将当前最新代码与文档提交到 develop
git add -A
if ! git diff --cached --quiet; then
  git commit -m "$MSG"
else
  echo "[INFO] 工作区无新变更需要提交。"
fi

# 若 main 尚不存在（首次初始化），将 main 指向初始提交
if ! git rev-parse --verify main >/dev/null 2>&1; then
  git branch main develop
fi

# 推送双分支至 GitHub
git push -u origin main --force-with-lease
git push -u origin develop
echo "[OK] 已按双分支规范完成 GitHub 备份（main=上一稳定版, develop=最新版）。"
