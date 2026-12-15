#!/bin/bash
#SBATCH --job-name=s3_layer
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s3_layer_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s3_layer_%j.err

# 第 2 轮 S3 层消融: 在若干 layer_index 上重跑 P2_target 干净图探针并聚合区域权重。
#   默认层集围绕第 1 轮固定的 -10 向早期/晚期展开; 每题只跑单个探针, 成本远低于 S1。
# 用法: sbatch jobs/s3_layer_ablation.sbatch ["-4 -8 -14 -20"]
source /etc/profile.d/modules.sh
set -euo pipefail

LAYERS=${1:-"-4 -8 -14 -20"}
QIDS=2,3,6,17,19,21,23,27,28,29,31,32,35,37,40,42,43,44,45,46,48,49

ENV=/public/home/yhhao/.conda/envs/paa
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

PLANS=$LAYOUT_PLANS/color_r0_plans_colorvalid.json
ROOT=$LAYOUT_ATTN/s3_layer

cd "$ST"
mkdir -p "$ROOT" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) layers=$LAYERS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
"$PY" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

for L in $LAYERS; do
  OUT=$ROOT/L${L}
  mkdir -p "$OUT"
  echo "== layer_index=$L =="
  "$PY" probe_attention.py \
    --plan-file "$PLANS" \
    --out "$OUT/records.json" \
    --question-ids "$QIDS" \
    --probes P2_target \
    --explainer dexar --layer-index "$L" --model llava-hf/llava-1.5-7b-hf
  "$PY" aggregate_region_weights.py \
    --records "$OUT/records.json" \
    --plan-file "$PLANS" \
    --out "$OUT/weights.json" \
    --question-ids "$QIDS" \
    --variants P2_target --agg mean
  echo "layer $L done $(date -Is)"
done

echo "all layers done $(date -Is)"
