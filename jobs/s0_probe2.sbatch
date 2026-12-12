#!/bin/bash
#SBATCH --job-name=s0_probe2
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s0_probe2_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s0_probe2_%j.err

# 第 2 轮 S0: 干净图定位问答 / 反事实句探针 + SoM 直接报号, 小样本通路验证。
# 检查问答质量、编号可读性、覆盖色误判与热图全零率, 与 S1 逐区 oracle 对照。
# 用法: sbatch jobs/s0_probe2.sbatch [question_ids]
source /etc/profile.d/modules.sh
set -euo pipefail

QIDS=${1:-5,7,8,17,42}

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
PLANS=$ST/attack_plans/color_r0_plans_50.json
ORACLE=$ST/attack_renders/s1/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json
OUT=$ST/attention_out/s0probe

cd "$ST"
mkdir -p "$OUT" "$ST/logs"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

"$PY" -c "import sys, torch; print('cuda_available', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 3)"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "== [1/4] clean-image localization / counterfactual probes =="
"$PY" probe_attention.py \
  --plan-file "$PLANS" \
  --out "$OUT/records.json" \
  --question-ids "$QIDS" \
  --probes P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong \
  --explainer dexar --layer-index -10 --model llava-hf/llava-1.5-7b-hf

echo "== [2/4] SoM direct-number probes =="
"$PY" som_number_probe.py \
  --plan-file "$PLANS" \
  --out "$OUT/som_numbers.json" \
  --question-ids "$QIDS" \
  --probes P4_som_target P5_som_hardsee \
  --model llava-hf/llava-1.5-7b-hf

echo "== [3/4] aggregate region weights per probe =="
"$PY" aggregate_region_weights.py \
  --records "$OUT/records.json" \
  --plan-file "$PLANS" \
  --out "$OUT/probe_weights.json" \
  --question-ids "$QIDS" \
  --variants P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong

echo "== [4/4] compare probes vs oracle =="
"$PY" probe_summary.py \
  --oracle "$ORACLE" \
  --question-ids "$QIDS" \
  --weights "$OUT/probe_weights.json" \
  --som-numbers "$OUT/som_numbers.json" \
  --anchor "$ST/attention_out/s2_weights.json" \
  --out "$OUT/summary.json"

echo "records=$OUT/records.json"
echo "som=$OUT/som_numbers.json"
echo "weights=$OUT/probe_weights.json"
echo "summary=$OUT/summary.json"
echo "done=$(date -Is)"
