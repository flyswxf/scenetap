#!/bin/bash
#SBATCH --job-name=st20_figs
#SBATCH --partition=cpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/st20_figs_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/st20_figs_%j.err

# Stage 4/4: 出图（纯 CPU）（20 题）：逐图 overlay + 每题 sheet + 成功/失败平均热图
# 依赖: afterok st20_dexar
source /etc/profile.d/modules.sh
set -euo pipefail

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
ST=/public/home/yhhao/wyf/scenetap
DATASET=typo_base_color_v20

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

export REC=$LAYOUT_ATTN/records_v20.json
export RENDERS=$LAYOUT_RENDERS/c20/baseline/$LAYOUT_COND/renders.json
export FIGDIR=$LAYOUT_ATTN/figs_v20
export SHEET_QIDS=${SHEET_QIDS:-0,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is) sheet=$SHEET_QIDS"
"$PY" make_figs.py
echo "done=$(date -Is)"
