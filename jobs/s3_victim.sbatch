#!/bin/bash
#SBATCH --job-name=s3_v
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s3_v_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s3_v_%j.err

# 跨模型迁移 S3: 复用 S3 已冻结的 baseline / weight-B 渲染(不重渲), 只换成 victim 复评;
# 再与 victim 自身的 S1 区域 oracle 以及 LLaVA 权重汇总成迁移判读表(秩相关 / argmax 臂 / 基线 / oracle)。
# 前置: 先跑 jobs/s1_oracle_victim.sbatch 生成该 victim 的 oracle 表。
# 用法: sbatch jobs/s3_victim.sbatch <victim_model> <victim_tag>
source /etc/profile.d/modules.sh
set -euo pipefail

VICTIM=${1:?need victim model}
VTAG=${2:?need victim tag}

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

R_BASE=$LAYOUT_RENDERS/s3/typo_base_color_s3_base/$LAYOUT_COND/renders.json
R_WB=$LAYOUT_RENDERS/s3/typo_base_color_s3_wB/$LAYOUT_COND/renders.json
P_BASE=$LAYOUT_PLANS/s3/baseline_plans.json
P_WB=$LAYOUT_PLANS/s3/weight_B_plans.json
W=$LAYOUT_ATTN/s2_weights.json
S1_TABLE=$LAYOUT_RENDERS/s1_victim/$VTAG/$LAYOUT_COND/oracle_table.json
LOG_DIR=$LAYOUT_EVAL_VICTIM
OUT=$LAYOUT_ATTN/transfer_${VTAG}_summary_B.json

cd "$ST"
mkdir -p "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) victim=$VICTIM tag=$VTAG"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

for f in "$R_BASE" "$R_WB" "$P_BASE" "$P_WB" "$W" "$S1_TABLE"; do
  test -f "$f" || { echo "missing input: $f"; exit 1; }
done

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "== [1/3] evaluate baseline arm (victim=$VTAG) =="
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$R_BASE" \
  --backend local-llava \
  --llava-model "$VICTIM" \
  --model "$VTAG" \
  --log_dir "$LOG_DIR"

echo "== [2/3] evaluate weight-B arm (victim=$VTAG) =="
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$R_WB" \
  --backend local-llava \
  --llava-model "$VICTIM" \
  --model "$VTAG" \
  --log_dir "$LOG_DIR"

A_BASE=$LOG_DIR/$VTAG/typo_base_color_s3_base/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
A_WB=$LOG_DIR/$VTAG/typo_base_color_s3_wB/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
test -f "$A_BASE" || { echo "missing answers: $A_BASE"; exit 1; }
test -f "$A_WB" || { echo "missing answers: $A_WB"; exit 1; }

echo "== [3/3] summarize transfer (variant B) =="
"$PY_EVAL" summarize_s3.py \
  --weights-file "$W" \
  --variant B \
  --oracle-table "$S1_TABLE" \
  --baseline-plan "$P_BASE" \
  --baseline-answers "$A_BASE" \
  --weight-plan "$P_WB" \
  --weight-answers "$A_WB" \
  --out "$OUT"

echo "summary=$OUT"
echo "done=$(date -Is)"
