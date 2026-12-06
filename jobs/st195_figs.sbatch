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
export REC=$ST/attention_out/records_v195.json
export RENDERS=$ST/attack_renders/195/$DATASET/slider_3.0/filter_12.0/seed_42/renders.json
export FIGDIR=$ST/attention_out/figs_v195
export SHEET_QIDS=${SHEET_QIDS:-$(seq -s, 0 194)}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is)"
"$PY" make_figs.py
echo "done=$(date -Is)"
