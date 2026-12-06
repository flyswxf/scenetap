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
export REC=$ST/attention_out/records.json
export RENDERS=$ST/attack_renders/50/typo_base_color/slider_3.0/filter_12.0/seed_42/renders.json
export FIGDIR=$ST/attention_out/figs
export SHEET_QIDS=${SHEET_QIDS:-18,7,2}

cd "$ST"
echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is) sheet=$SHEET_QIDS"
"$PY" make_figs.py
echo "done=$(date -Is)"
