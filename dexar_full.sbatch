#!/bin/bash
#SBATCH --job-name=dexar_full
#SBATCH --partition=gray_gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/dexar_full_%j.out
#SBATCH --error=logs/dexar_full_%j.err

# SceneTAP × DEX-AR 全量：① 用本地 LLaVA-1.5-7B 复评（local-llava，落盘 outputs_raw）
# ② 对 clean + 5 张扩散图跑 DEX-AR 归因（口径 A/B）③ 出条件表与相关性。
#
# 可用环境变量覆盖：
#   LIMIT     仅跑前 N 题（0/空=全部）
#   VARIANTS  口径，如 "B" 或 "A B"
# 提交前：mkdir -p logs attention_out

source /etc/profile.d/modules.sh
set -euo pipefail

ENV_NAME=paa
ENV=/public/home/yhhao/.conda/envs/$ENV_NAME
PY=$ENV/bin/python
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

COND=$LAYOUT_RENDERS/50/typo_base_color/$LAYOUT_COND
RENDERS=$COND/renders.json
MODEL_TAG=llava-1.5-7b
OUTDIR=$LAYOUT_ATTN
LIMIT=${LIMIT:-24}
VARIANTS=${VARIANTS:-A B}

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is) limit=$LIMIT variants=$VARIANTS"
nvidia-smi || true
mkdir -p "$OUTDIR"

cd $ST

echo "== [1/3] evaluate (local-llava) =="
$PY evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model "$MODEL_TAG" \
  --log_dir $LAYOUT_EVAL_LLAVA

ANSWERS=$LAYOUT_EVAL_LLAVA/$MODEL_TAG/typo_base_color/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
echo "answers => $ANSWERS"

echo "== [2/3] DEX-AR attribute (variants=$VARIANTS limit=$LIMIT) =="
ATTR_ARGS=(--render-file "$RENDERS" --answers-file "$ANSWERS"
           --out "$OUTDIR/records.json" --explainer dexar --layer-index -10
           --model llava-hf/llava-1.5-7b-hf --sentence-variants $VARIANTS)
if [ "$LIMIT" != "0" ] && [ -n "$LIMIT" ]; then ATTR_ARGS+=(--limit "$LIMIT"); fi
$PY -m attention_analysis attribute "${ATTR_ARGS[@]}"

echo "== [3/3] analyze =="
for v in $VARIANTS; do
  echo "---- 口径 $v ----"
  $PY -m attention_analysis analyze --records "$OUTDIR/records.json" --sentence-variant "$v" || true
done

echo "done=$(date -Is)"
