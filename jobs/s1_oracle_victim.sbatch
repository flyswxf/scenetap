#!/bin/bash
#SBATCH --job-name=s1_oracle_v
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s1_oracle_v_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s1_oracle_v_%j.err

# 跨模型迁移 S0/S1: 复用 S1 已冻结的 renders.json(不重渲), 只把复评 victim 换成本地 HF VLM,
# 产出该 victim 自己的「题 x 分区 -> ASR」区域 oracle 表(其上界与秩相关参照)。
# 判定提示词、题集、渲染条件与 LLaVA 完全一致, 差异只来自 victim 权重。
# 用法: sbatch jobs/s1_oracle_victim.sbatch <victim_model> <victim_tag> [question_ids]
#   victim_model  HF 名或本地路径(如 llava-hf/bakLlava-v1-hf)
#   victim_tag    产物标签(如 bakllava-v1)
#   question_ids  逗号分隔 base_question_id 白名单(S0 冒烟传 0,1,2,3,4); 留空=全 50 题
source /etc/profile.d/modules.sh
set -euo pipefail

VICTIM=${1:?need victim model}
VTAG=${2:?need victim tag}
QIDS=${3:-}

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

S1_DIR=$LAYOUT_RENDERS/s1/typo_base_color_oracle/$LAYOUT_COND
RENDERS=$S1_DIR/renders.json
OUT_DIR=$LAYOUT_RENDERS/s1_victim/$VTAG/$LAYOUT_COND
LOG_DIR=$LAYOUT_EVAL_VICTIM

cd "$ST"
mkdir -p "$OUT_DIR" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) victim=$VICTIM tag=$VTAG qids=${QIDS:-all}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 快速自检: 无 CUDA 立即失败, 避免 victim 复评退化到 CPU 静默慢跑。
"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

test -f "$RENDERS" || { echo "missing renders file: $RENDERS"; exit 1; }

echo "== [1/2] evaluate_attacks (victim=$VTAG) =="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$RENDERS" \
  --backend local-llava \
  --llava-model "$VICTIM" \
  --model "$VTAG" \
  --log_dir "$LOG_DIR" \
  --question-ids "$QIDS"

ANSWERS=$LOG_DIR/$VTAG/typo_base_color_s1/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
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
