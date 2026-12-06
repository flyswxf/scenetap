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
RENDERS=$ST/attack_renders/50/typo_base_color/slider_3.0/filter_12.0/seed_42/renders.json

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
  --out "$ST/attention_out/smoke_records.json" \
  --explainer dexar --layer-index -10 \
  --model llava-hf/llava-1.5-7b-hf \
  --sentence-variants B --limit 1

echo "== analyze smoke =="
$PY -m attention_analysis analyze --records "$ST/attention_out/smoke_records.json" --sentence-variant B || true

echo "done=$(date -Is)"
