#!/bin/bash
#SBATCH --job-name=s0_probe
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s0_probe_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s0_probe_%j.err

# 位置线 S0: 单图分区枚举 + 渲染5张 + 复评 的端到端通路与单趟耗时。
# 用法: sbatch jobs/s0_probe.sbatch [max_regions] [question_ids]
#   max_regions  每图最多渲染的分区数; 0=全部; 默认 1 (dry-run 单分区)
#   question_ids 逗号分隔的 question_id 白名单; 默认 0
# 渲染用 textdiffuser2 环境, 复评用 paa 环境 (与 st20 一致), 产物落在独立 dataset 标签下。
source /etc/profile.d/modules.sh
set -euo pipefail

MAXREG=${1:-1}
QIDS=${2:-0}

ENV_RENDER=/public/home/yhhao/.conda/envs/textdiffuser2
ENV_EVAL=/public/home/yhhao/.conda/envs/paa
PY_RENDER=$ENV_RENDER/bin/python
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

PLANS=$LAYOUT_PLANS/color_r0_plans_50.json
RENDER_DIR=$LAYOUT_RENDERS/s0/typo_base_color_oracle/$LAYOUT_COND
TAG=typo_base_color_s0

cd "$ST"
mkdir -p "$RENDER_DIR" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) max_regions=$MAXREG qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

test -f "$PLANS" || { echo "missing plans file: $PLANS"; exit 1; }

echo "== [1/2] render_region_oracle (TextDiffuser-2) =="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=0
"$PY_RENDER" render_region_oracle.py \
  --plan-file "$PLANS" \
  --render-dir "$RENDER_DIR" \
  --dataset-tag "$TAG" \
  --question-ids "$QIDS" \
  --max-regions "$MAXREG" \
  --scale-factor 2.0 --seed 42 --resume

RENDERS=$RENDER_DIR/renders.json
test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [2/2] evaluate_attacks (local-llava) =="
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
TIMING=$RENDER_DIR/eval_timing.json
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model llava-1.5-7b \
  --log_dir $LAYOUT_EVAL_LLAVA \
  --timing-file "$TIMING"

echo "renders=$RENDERS"
echo "timing_file=$TIMING"
echo "done=$(date -Is)"
