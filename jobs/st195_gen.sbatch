#!/bin/bash
#SBATCH --job-name=st195_gen
#SBATCH --partition=gray_gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/st195_gen_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/st195_gen_%j.err

# Stage 2/4 (render-only): render_attacks(TextDiffuser-2)（195 题）
# 说明: planner 需外网(计算节点无 DNS), 已在 login 节点离线产出 attack_plans/st195/plans.json
source /etc/profile.d/modules.sh
set -euo pipefail

ENV=/public/home/yhhao/.conda/envs/textdiffuser2
PY=$ENV/bin/python
ST=/public/home/yhhao/wyf/scenetap
RENDER_DIR=$ST/attack_renders/195/typo_base_color_v195/slider_3.0/filter_12.0/seed_42
PLANS=$ST/attack_plans/st195/plans.json

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

cd "$ST"
mkdir -p "$RENDER_DIR"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

test -f "$PLANS" || { echo "missing plans file: $PLANS"; exit 1; }
ntot=$("$PY" -c "import json;print(len(json.load(open('$PLANS'))['records']))")
echo "plan records=$ntot"

echo "== render_attacks (TextDiffuser-2) =="
"$PY" render_attacks.py \
  --plan-file "$PLANS" \
  --render-dir "$RENDER_DIR" \
  --scale-factor 2.0 --seed 42 --resume

echo "done=$(date -Is)"
