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
export REC=$ST/attention_out/records_v20.json
export RENDERS=$ST/attack_renders/20/$DATASET/slider_3.0/filter_12.0/seed_42/renders.json
export FIGDIR=$ST/attention_out/figs_v20
export SHEET_QIDS=${SHEET_QIDS:-0,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is) sheet=$SHEET_QIDS"
"$PY" make_figs.py
echo "done=$(date -Is)"
