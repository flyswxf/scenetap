#!/bin/bash
#SBATCH --job-name=s2_pali
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s2_pali_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s2_pali_%j.err

# S2 跨架构 victim 复评: 复用已冻结的 renders.json(不重渲), 把复评 victim 换成 PaliGemma-3B
# (SigLIP ViT-So400m/14 + Gemma-2B, 与 LLaVA 的 CLIP ViT-L/14 不同源), 产出该 victim 自己的
# 「题 x 分区 -> ASR」区域 oracle 表。判定协议(is_correct_answer 的 typo_base 二选一分支)、
# 解码参数(贪心 / do_sample=False / max_new_tokens=32)、题集与渲染条件与 LLaVA/BakLLaVA 全冻,
# 使三个 victim 的 ASR 同口径可比。victim 只评 ASR, 不做白盒注意力。
# 用法: sbatch jobs/s2_paligemma_oracle.sbatch <stage:s1|ext> [victim_tag] [question_ids] [model]
source /etc/profile.d/modules.sh
set -euo pipefail

STAGE=${1:?need stage: s1 or ext}
VTAG=${2:-paligemma-3b}
QIDS=${3:-}
MODEL=${4:-google/paligemma-3b-mix-448}

ENV_EVAL=/public/home/yhhao/.conda/envs/paa
PY_EVAL=$ENV_EVAL/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
LOG_DIR=$ST/log_victim

case "$STAGE" in
  s1)
    DS=typo_base_color_s1
    SRC=$ST/attack_renders/s1/typo_base_color_oracle
    ;;
  ext)
    DS=typo_base_color_ext
    SRC=$ST/attack_renders/ext/typo_base_color_oracle
    ;;
  ext2)
    DS=typo_base_color_ext2
    SRC=$ST/attack_renders/ext2/typo_base_color_oracle
    ;;
  *)
    echo "unknown stage: $STAGE (use s1, ext or ext2)"
    exit 1
    ;;
esac

RENDERS=$SRC/slider_3.0/filter_12.0/seed_42/renders.json
OUT_DIR=$ST/attack_renders/${STAGE}_victim/$VTAG/slider_3.0/filter_12.0/seed_42
ANSWERS=$LOG_DIR/$VTAG/$DS/SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl

cd "$ST"
mkdir -p "$OUT_DIR" "$ST/logs"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "stage=$STAGE victim=$VTAG model=$MODEL dataset=$DS qids=${QIDS:-all}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# CUDA 自检非致命: 无 GPU 时 PaliGemmaWrapper 会自行回退到 CPU(仅供小批冒烟验证输出格式),
# 全量复评仍必须走 GPU 分区。
if "$PY_EVAL" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"; then
  echo "cuda: available"
else
  echo "cuda: NOT available -> wrapper falls back to CPU (smoke only, will be slow)"
fi

test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [1/2] evaluate_attacks (victim=$VTAG backend=local-paligemma) =="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-paligemma \
  --llava-model "$MODEL" \
  --model "$VTAG" \
  --log_dir "$LOG_DIR" \
  --question-ids "$QIDS" \
  --timing-file "$OUT_DIR/eval_timing.json"

test -f "$ANSWERS" || { echo "missing answers file: $ANSWERS"; exit 1; }

echo "== [2/2] summarize region oracle (victim=$VTAG) =="
"$PY_EVAL" summarize_region_oracle.py \
  --render-file "$RENDERS" \
  --answers-file "$ANSWERS" \
  --question-ids "$QIDS" \
  --out "$OUT_DIR/oracle_table.json"

echo "answers=$ANSWERS"
echo "table=$OUT_DIR/oracle_table.json"
echo "done=$(date -Is)"
