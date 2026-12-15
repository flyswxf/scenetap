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

  --weights-old "$LAYOUT_ATTN/s2_weights.json" \
  --weights-ext "$LAYOUT_ATTN/ext_weights.json" \
  --llava-oracle-old "$LAYOUT_RENDERS/s1/typo_base_color_oracle/$LAYOUT_COND/oracle_table.json" \
  --llava-oracle-ext "$LAYOUT_RENDERS/ext/typo_base_color_oracle/$LAYOUT_COND/oracle_table.json" \
  --victim-oracle-old "$LAYOUT_RENDERS/s1_victim/bakllava-v1/$LAYOUT_COND/oracle_table.json" \
  --victim-oracle-ext "$LAYOUT_RENDERS/ext_victim/bakllava-v1/$LAYOUT_COND/oracle_table.json" \
  --plans-old "$LAYOUT_PLANS/color_r0_plans_50.json" \
  --plans-ext "$LAYOUT_PLANS/st195/plans.json" \
  --variants A B \
  --out "$LAYOUT_ATTN/ext_transfer_summary.json"

echo "done=$(date -Is)"
