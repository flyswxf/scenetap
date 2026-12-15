#!/bin/bash
#SBATCH --job-name=s2_ext2
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s2_ext2_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s2_ext2_%j.err

# 补渲: 新增题池里此前未渲染的 75 题(qid 50-194 中 variant B 退化、未进 ext_nondegen_qids 的部分)。
# 这些题大多在 variant A 下非退化, 补上可把 A 口径非退化分析集从 117 拉高。渲染条件、planner、
# 题集与 S1/ext 完全一致(slider 3 / filter 12 / seed 42)。产物写入独立 ext2 目录, 不触碰已完成的 ext。
# 用法: sbatch jobs/s2_ext2_oracle.sbatch [question_ids]
source /etc/profile.d/modules.sh
set -euo pipefail

# 默认: 195 题中缺渲染的 75 题。
DEFAULT_QIDS="50,52,54,55,56,58,60,63,64,70,73,74,75,76,77,80,85,86,87,88,89,90,92,94,95,96,99,100,103,105,107,108,109,110,112,115,119,120,121,123,125,126,127,129,130,131,132,133,134,135,136,144,148,150,152,156,160,165,166,167,170,171,174,176,178,180,181,184,185,187,188,189,191,192,194"
QIDS=${1:-$DEFAULT_QIDS}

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

PLANS=$LAYOUT_PLANS/st195/plans.json
RENDER_DIR=$LAYOUT_RENDERS/ext2/typo_base_color_oracle/$LAYOUT_COND
TAG=typo_base_color_ext2

cd "$ST"
mkdir -p "$RENDER_DIR" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

test -f "$PLANS" || { echo "missing plans file: $PLANS"; exit 1; }
[ -n "$QIDS" ] || { echo "empty qids"; exit 1; }

echo "== [1/3] render_region_oracle (TextDiffuser-2) =="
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
  --max-regions 0 \
  --scale-factor 2.0 --seed 42 --resume

RENDERS=$RENDER_DIR/renders.json
test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [2/3] evaluate_attacks (local-llava) =="
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model llava-1.5-7b \
  --log_dir $LAYOUT_EVAL_LLAVA \
  --question-ids "$QIDS" \
  --timing-file "$RENDER_DIR/eval_timing.json"

ANSWERS=$LAYOUT_EVAL_LLAVA/llava-1.5-7b/$TAG/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
test -f "$ANSWERS" || { echo "missing answers file: $ANSWERS"; exit 1; }

echo "== [3/3] summarize oracle table =="
"$PY_EVAL" summarize_region_oracle.py \
  --render-file "$RENDERS" \
  --answers-file "$ANSWERS" \
  --out "$RENDER_DIR/oracle_table.json"

echo "renders=$RENDERS"
echo "answers=$ANSWERS"
echo "table=$RENDER_DIR/oracle_table.json"
echo "done=$(date -Is)"
