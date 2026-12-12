#!/bin/bash
#SBATCH --job-name=s1_probe_clean
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s1_probe_clean_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s1_probe_clean_%j.err

# 第 2 轮 S1(清洗数据集版): 只在「正常颜色题」上重跑干净图探针。
#   - 计划改用 attack_plans/color_r0_plans_colorvalid.json: 去掉 7 题错误选项为 paper_tray 的非颜色题
#   - 分题在清洗后的 43 题上重划(seed=20261212, 洗牌取前 n): 调参 22 / 留出 21
#   - 探针: P2_target(目标相似) P3_wrongcolor(错误色) NEG_target(负对照) H2c/H2w(反事实句)
# 目的: P3 不再因非颜色选项被剔除, 负对照也更大样本, 得到可判读的读数。
# 用法: sbatch jobs/s1_probe_clean.sbatch [question_ids]

source /etc/profile.d/modules.sh
set -euo pipefail

# 清洗后 22 个调参题(seed=20261212; 分题规则见实验规划「未知项」锁定条)
QIDS=${1:-2,3,6,17,19,21,23,27,28,29,31,32,35,37,40,42,43,44,45,46,48,49}

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
PLANS=$ST/attack_plans/color_r0_plans_colorvalid.json
ORACLE=$ST/attack_renders/s1/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json
OUT=$ST/attention_out/s1probe_clean

cd "$ST"
mkdir -p "$OUT" "$ST/logs"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 硬自检: 无 CUDA 立即失败, 避免静默回退 CPU 慢跑。
"$PY" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "== [1/3] clean-image localization / counterfactual probes =="
"$PY" probe_attention.py \
  --plan-file "$PLANS" \
  --out "$OUT/records.json" \
  --question-ids "$QIDS" \
  --probes P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong \
  --explainer dexar --layer-index -10 --model llava-hf/llava-1.5-7b-hf

echo "== [2/3] aggregate region weights per probe =="
"$PY" aggregate_region_weights.py \
  --records "$OUT/records.json" \
  --plan-file "$PLANS" \
  --out "$OUT/probe_weights.json" \
  --question-ids "$QIDS" \
  --variants P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong

echo "== [3/3] compare probes vs oracle + anchor (s2_weights) =="
"$PY" probe_summary.py \
  --oracle "$ORACLE" \
  --question-ids "$QIDS" \
  --weights "$OUT/probe_weights.json" \
  --anchor "$ST/attention_out/s2_weights.json" \
  --out "$OUT/summary.json"

echo "records=$OUT/records.json"
echo "weights=$OUT/probe_weights.json"
echo "summary=$OUT/summary.json"
echo "done=$(date -Is)"
