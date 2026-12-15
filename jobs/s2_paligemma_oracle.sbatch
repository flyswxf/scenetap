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

LOG_DIR=$LAYOUT_EVAL_VICTIM

case "$STAGE" in
  s1)
    DS=typo_base_color_s1
    SRC=$LAYOUT_RENDERS/s1/typo_base_color_oracle
    ;;
  ext)
    DS=typo_base_color_ext
    SRC=$LAYOUT_RENDERS/ext/typo_base_color_oracle
    ;;
  ext2)
    DS=typo_base_color_ext2
    SRC=$LAYOUT_RENDERS/ext2/typo_base_color_oracle
    ;;
  *)
    echo "unknown stage: $STAGE (use s1, ext or ext2)"
    exit 1
    ;;
esac

RENDERS=$SRC/$LAYOUT_COND/renders.json
OUT_DIR=$LAYOUT_RENDERS/${STAGE}_victim/$VTAG/$LAYOUT_COND
ANSWERS=$LOG_DIR/$VTAG/$DS/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl

cd "$ST"
mkdir -p "$OUT_DIR" "$LAYOUT_LOGS"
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
