#!/bin/bash
#SBATCH --job-name=dexar_smoke
#SBATCH --partition=gray_gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/dexar_smoke_%j.out
#SBATCH --error=logs/dexar_smoke_%j.err

# DEX-AR 冒烟：验证 axb/LlavaWrapper 可加载、单题单图可出非零热图。
# 提交前在登录节点执行: mkdir -p logs attention_out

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

RENDERS=$LAYOUT_RENDERS/50/typo_base_color/$LAYOUT_COND/renders.json

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "job=${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is)"
nvidia-smi || true

cd $ST

echo "== imports =="
$PY -c "import torch, importlib, axb; importlib.import_module('axb.explainers.dexar'); from axb.models.vlm import LlavaWrapper; print('cuda', torch.cuda.is_available(), 'explainers', axb.list_explainers())"

echo "== dataset dry-run =="
$PY -m attention_analysis dataset --render-file "$RENDERS" --limit 3

echo "== DEX-AR smoke (limit 1, 口径 B, clean + 5 diffusion) =="
$PY -m attention_analysis attribute \
  --render-file "$RENDERS" \
  --out "$LAYOUT_ATTN/smoke_records.json" \
  --explainer dexar --layer-index -10 \
  --model llava-hf/llava-1.5-7b-hf \
  --sentence-variants B --limit 1

echo "== analyze smoke =="
$PY -m attention_analysis analyze --records "$LAYOUT_ATTN/smoke_records.json" --sentence-variant B || true

echo "done=$(date -Is)"
