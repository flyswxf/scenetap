#!/bin/bash
#SBATCH --job-name=st195_figs
#SBATCH --partition=cpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/st195_figs_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/st195_figs_%j.err

# Stage 4/4: 出图（纯 CPU）（195 题）：逐图 overlay + 每题 sheet + 成功/失败平均热图 + ROC/分布/ASR
# 依赖: afterok st195_dexar
source /etc/profile.d/modules.sh
set -euo pipefail

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
ST=/public/home/yhhao/wyf/scenetap
DATASET=typo_base_color_v195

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

export REC=$LAYOUT_ATTN/records_v195.json
export RENDERS=$LAYOUT_RENDERS/c195/baseline/$LAYOUT_COND/renders.json
export FIGDIR=$LAYOUT_ATTN/figs_v195
export SHEET_QIDS=${SHEET_QIDS:-$(seq -s, 0 194)}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is)"
"$PY" make_figs.py
echo "done=$(date -Is)"
