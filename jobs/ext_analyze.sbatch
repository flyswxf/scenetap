#!/bin/bash
#SBATCH --job-name=ext_analyze
#SBATCH --partition=cpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/ext_analyze_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/ext_analyze_%j.err

# 扩展轮判读: 合并原 50 题与新增题的权重/oracle, 在「口径非退化」题集上重算
# LLaVA 权重 argmax 选区对 BakLLaVA 的命中率与 ASR(纯 stdlib CPU 任务)。
source /etc/profile.d/modules.sh
set -euo pipefail

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
ST=/public/home/yhhao/wyf/scenetap

cd "$ST"

"$PY" ext_transfer_analysis.py \
  --weights-old "$ST/attention_out/s2_weights.json" \
  --weights-ext "$ST/attention_out/ext_weights.json" \
  --llava-oracle-old "$ST/attack_renders/s1/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json" \
  --llava-oracle-ext "$ST/attack_renders/ext/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json" \
  --victim-oracle-old "$ST/attack_renders/s1_victim/bakllava-v1/slider_3.0/filter_12.0/seed_42/oracle_table.json" \
  --victim-oracle-ext "$ST/attack_renders/ext_victim/bakllava-v1/slider_3.0/filter_12.0/seed_42/oracle_table.json" \
  --plans-old "$ST/attack_plans/color_r0_plans_50.json" \
  --plans-ext "$ST/attack_plans/st195/plans.json" \
  --variants A B \
  --out "$ST/attention_out/ext_transfer_summary.json"

echo "done=$(date -Is)"
