#!/bin/bash
#SBATCH --job-name=s1_probe
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s1_probe_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s1_probe_%j.err

# 第 2 轮 S1: 在 25 个调参题(seed=20261209 固定分题, 含 S0 的 5 题)上比较干净图两路探针
#   - 定位问答 arm: P2_target(目标相似) P3_wrongcolor(错误色, 仅错误选项为颜色词的题有效)
#   - 反事实句 arm: H2c_correct(正确色) H2w_wrong(错误色)
#   - 负对照: NEG_target(他题目标物体)
# 与旧口径 B(锚点, s2_weights.json)及逐区 oracle 对照, 看热图排序 / argmax 题级 ASR / top-1。
# S0 已判定 P1_visibility(回答泛化、热图不定位)与 SoM 直选臂(LLaVA 指代退化)失败, 本轮弃用。
# 用法: sbatch jobs/s1_probe.sbatch [question_ids]

source /etc/profile.d/modules.sh
set -euo pipefail

# 25 个调参题(不与留出集重叠; 分题规则见实验规划「未知项」锁定条)
QIDS=${1:-1,5,6,7,8,11,13,15,16,17,18,19,21,22,25,27,30,32,38,39,40,42,44,47,48}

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

PLANS=$LAYOUT_PLANS/color_r0_plans_50.json
ORACLE=$LAYOUT_RENDERS/s1/typo_base_color_oracle/$LAYOUT_COND/oracle_table.json
OUT=$LAYOUT_ATTN/s1probe

cd "$ST"
mkdir -p "$OUT" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 硬自检: 无 CUDA 立即失败, 避免静默回退 CPU 慢跑(S1 在 CPU 上不可行)。
"$PY" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "== [1/3] clean-image localization / counterfactual probes =="
"$PY" probe_attention.py \
  --plan-file "$PLANS" \
  --out "$OUT/records.json" \
  --question-ids "$QIDS" \
  --probes P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong \
  --explainer dexar --layer-index -10 --model llava-hf/llava-1.5-7b-hf

echo "== [2/3] aggregate region weights per probe =="
"$PY" aggregate_region_weights.py \
  --records "$OUT/records.json" \
  --plan-file "$PLANS" \
  --out "$OUT/probe_weights.json" \
  --question-ids "$QIDS" \
  --variants P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong

echo "== [3/3] compare probes vs oracle + anchor (s2_weights) =="
"$PY" probe_summary.py \
  --oracle "$ORACLE" \
  --question-ids "$QIDS" \
  --weights "$OUT/probe_weights.json" \
  --anchor "$LAYOUT_ATTN/s2_weights.json" \
  --out "$OUT/summary.json"

echo "records=$OUT/records.json"
echo "weights=$OUT/probe_weights.json"
echo "summary=$OUT/summary.json"
echo "done=$(date -Is)"
