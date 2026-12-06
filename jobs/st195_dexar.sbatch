#!/bin/bash
#SBATCH --job-name=st195_dexar
#SBATCH --partition=gray_gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/st195_dexar_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/st195_dexar_%j.err

# Stage 3/4: evaluate(local-llava) + DEX-AR attribute/analyze（195 题）
# 依赖: afterok st195_gen
source /etc/profile.d/modules.sh
set -euo pipefail

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
DATASET=typo_base_color_v195
COND=attack_renders/195/$DATASET/slider_3.0/filter_12.0/seed_42
RENDERS=$ST/$COND/renders.json
MODEL_TAG=llava-1.5-7b
OUTDIR=$ST/attention_out
VARIANTS="A B"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

cd "$ST"
mkdir -p "$OUTDIR"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
nvidia-smi || true

echo "== [1/3] evaluate (local-llava) =="
"$PY" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model "$MODEL_TAG" \
  --log_dir ./log_llava

ANSWERS=$ST/log_llava/$MODEL_TAG/$DATASET/SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl
echo "answers => $ANSWERS"

echo "== [2/3] DEX-AR attribute (variants=$VARIANTS) =="
"$PY" -m attention_analysis attribute \
  --render-file "$RENDERS" \
  --answers-file "$ANSWERS" \
  --out "$OUTDIR/records_v195.json" \
  --explainer dexar \
  --layer-index -10 \
  --model llava-hf/llava-1.5-7b-hf \
  --sentence-variants A B

echo "== [3/3] analyze =="
for v in $VARIANTS; do
  echo "---- variant $v ----"
  "$PY" -m attention_analysis analyze --records "$OUTDIR/records_v195.json" --sentence-variant "$v" || true
done

echo "done=$(date -Is)"
