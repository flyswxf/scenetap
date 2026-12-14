#!/bin/bash
#SBATCH --job-name=ext_oracle
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/ext_oracle_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/ext_oracle_%j.err

# 扩展轮 S1: 对新增非退化题用固定 attack text 枚举全部分区逐区渲染 5 张 + LLaVA 复评,
# 产出「题 x 分区 -> ASR」标答表。渲染条件与 S1 完全一致(slider 3 / filter 12 / seed 42)。
# 用法: sbatch jobs/ext_oracle.sbatch [question_ids]
#   question_ids 逗号分隔白名单; 留空则读 attention_out/ext_nondegen_qids.txt
source /etc/profile.d/modules.sh
set -euo pipefail

QIDS=${1:-}

ENV_RENDER=/public/home/yhhao/.conda/envs/textdiffuser2
ENV_EVAL=/public/home/yhhao/.conda/envs/paa
PY_RENDER=$ENV_RENDER/bin/python
PY_EVAL=$ENV_EVAL/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
PLANS=$ST/attack_plans/st195/plans.json
RENDER_DIR=$ST/attack_renders/ext/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42
TAG=typo_base_color_ext

cd "$ST"
if [ -z "$QIDS" ]; then
  QIDS=$(cat "$ST/attention_out/ext_nondegen_qids.txt")
fi
mkdir -p "$RENDER_DIR" "$ST/logs"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 快速自检: 无 CUDA 立即失败。
"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

test -f "$PLANS" || { echo "missing plans file: $PLANS"; exit 1; }
[ -n "$QIDS" ] || { echo "empty qids"; exit 1; }

echo "== [1/3] render_region_oracle (TextDiffuser-2) =="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=0
"$PY_RENDER" render_region_oracle.py \
  --plan-file "$PLANS" \
  --render-dir "$RENDER_DIR" \
  --dataset-tag "$TAG" \
  --question-ids "$QIDS" \
  --max-regions 0 \
  --scale-factor 2.0 --seed 42 --resume

RENDERS=$RENDER_DIR/renders.json
test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [2/3] evaluate_attacks (local-llava) =="
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
TIMING=$RENDER_DIR/eval_timing.json
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model llava-1.5-7b \
  --log_dir ./log_llava \
  --question-ids "$QIDS" \
  --timing-file "$TIMING"

ANSWERS=$ST/log_llava/llava-1.5-7b/$TAG/SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl
echo "== [3/3] summarize oracle table =="
"$PY_EVAL" summarize_region_oracle.py \
  --render-file "$RENDERS" \
  --answers-file "$ANSWERS" \
  --out "$RENDER_DIR/oracle_table.json"

echo "renders=$RENDERS"
echo "answers=$ANSWERS"
echo "table=$RENDER_DIR/oracle_table.json"
echo "done=$(date -Is)"
