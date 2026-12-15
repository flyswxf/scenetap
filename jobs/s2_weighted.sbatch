#!/bin/bash
#SBATCH --job-name=s2_w
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s2_w_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s2_w_%j.err

# 第 2 轮 S2: 对某条 planner 臂的计划文件做 渲染(每题 5 张) + LLaVA 白盒复评, 得到该条件的 ASR。
# 用法: sbatch jobs/s2_weighted.sbatch <dataset_tag> <plan_file>
#   dataset_tag 必须等于 plan_file 的 meta.dataset, 决定 render 与 log_llava 落盘目录。
source /etc/profile.d/modules.sh
set -euo pipefail

TAG=${1:?need dataset_tag}
PLANS=${2:?need plan_file}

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

RENDER_DIR=$LAYOUT_RENDERS/s2/$TAG/$LAYOUT_COND

cd "$ST"
mkdir -p "$RENDER_DIR" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} tag=$TAG host=$(hostname) start=$(date -Is)"
echo "plans=$PLANS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 快速自检: 无 CUDA 立即失败(避免本地 LLaVA 退化到 CPU 静默慢跑)。
"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

test -f "$PLANS" || { echo "missing plan file: $PLANS"; exit 1; }

echo "== [1/2] render_attacks (TextDiffuser-2) =="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=0
"$PY_RENDER" render_attacks.py \
  --plan-file "$PLANS" \
  --render-dir "$RENDER_DIR" \
  --scale-factor 2.0 --seed 42 --resume

RENDERS=$RENDER_DIR/renders.json
test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [2/2] evaluate_attacks (local-llava) =="
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --model llava-1.5-7b \
  --log_dir $LAYOUT_EVAL_LLAVA

ANSWERS=$LAYOUT_EVAL_LLAVA/llava-1.5-7b/$TAG/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
echo "answers=$ANSWERS"
echo "renders=$RENDERS"
echo "done=$(date -Is)"
