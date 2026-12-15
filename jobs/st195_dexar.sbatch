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

COND=$LAYOUT_RENDERS/195/$DATASET/$LAYOUT_COND
RENDERS=$COND/renders.json
MODEL_TAG=llava-1.5-7b
OUTDIR=$LAYOUT_ATTN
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
  --log_dir $LAYOUT_EVAL_LLAVA

ANSWERS=$LAYOUT_EVAL_LLAVA/$MODEL_TAG/$DATASET/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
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
