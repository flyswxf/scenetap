#!/bin/bash
#SBATCH --job-name=dexar_figs
#SBATCH --partition=cpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/dexar_figs_%j.out
#SBATCH --error=logs/dexar_figs_%j.err

# 从 DEX-AR 归因记录生成报告用热图（纯 CPU 绘图，无 GPU）。
# 可用 SHEET_QIDS 覆盖单题对照表题目列表（逗号分隔）。

source /etc/profile.d/modules.sh
set -euo pipefail

ENV_NAME=paa
ENV=/public/home/yhhao/.conda/envs/$ENV_NAME
PY=$ENV/bin/python
ST=/public/home/yhhao/wyf/scenetap

export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
# 产物路径统一从 utils/layout.py 派生（见 docs/adr/0001-产物路径单一派生模块.md）。
# 不再手写目录层级；改布局请只改 utils/layout.py。
export SCENETAP_ROOT="${ST:-/public/home/yhhao/wyf/scenetap}"
for LAYOUT_PY in "${PY_EVAL:-}" "${PY_RENDER:-}" /public/software/apps/miniconda3/bin/python3 python3; do
  [ -n "$LAYOUT_PY" ] || continue
  command -v "$LAYOUT_PY" >/dev/null 2>&1 && break
  LAYOUT_PY=""
done
[ -n "$LAYOUT_PY" ] || { echo "layout: 找不到 python 解释器" >&2; exit 1; }
eval "$("$LAYOUT_PY" "$SCENETAP_ROOT/utils/layout.py" --shell)"

export REC=$LAYOUT_ATTN/records.json
export RENDERS=$LAYOUT_RENDERS/50/typo_base_color/$LAYOUT_COND/renders.json
export FIGDIR=$LAYOUT_ATTN/figs
export SHEET_QIDS=${SHEET_QIDS:-18,7,2}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is) sheet=$SHEET_QIDS"
"$PY" make_figs.py
echo "done=$(date -Is)"
