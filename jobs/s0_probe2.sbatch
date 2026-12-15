#!/bin/bash
#SBATCH --job-name=s0_probe2
#SBATCH --partition=cpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s0_probe2_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s0_probe2_%j.err

# 第 2 轮 S0: 干净图定位问答 / 反事实句探针 + SoM 直接报号, 小样本通路验证。
# 检查问答质量、编号可读性、覆盖色误判与热图全零率, 与 S1 逐区 oracle 对照。
# 用法: sbatch jobs/s0_probe2.sbatch [question_ids]
#
# 分区说明: gpu 分区此刻 8 张卡全被占用、排队到 12-15; 本脚本默认走 cpu 分区
# (CUDA_VISIBLE_DEVICES 置空, resolve_device 回退 cpu, LLaVA 用 fp32)。CPU 单次归因
# 约 1-3 分钟, 5 题 × 8 探针留 8h 余量。如需 GPU: sbatch --partition=gpu --gres=gpu:1 jobs/s0_probe2.sbatch
source /etc/profile.d/modules.sh
set -euo pipefail

QIDS=${1:-5,7,8,17,42}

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
OUT=$LAYOUT_ATTN/s0probe

cd "$ST"
mkdir -p "$OUT" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is) qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || echo '(no GPU on this node)'

# 设备自适应: 有 CUDA 就上 GPU, 否则置空 CUDA_VISIBLE_DEVICES 让 resolve_device 回退 cpu。
if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  export CUDA_VISIBLE_DEVICES=0
  echo "device=cuda"
else
  export CUDA_VISIBLE_DEVICES=""
  export OMP_NUM_THREADS=16
  export MKL_NUM_THREADS=16
  echo "device=cpu"
fi

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST

echo "== [1/4] clean-image localization / counterfactual probes =="
"$PY" probe_attention.py \
  --plan-file "$PLANS" \
  --out "$OUT/records.json" \
  --question-ids "$QIDS" \
  --probes P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong \
  --explainer dexar --layer-index -10 --model llava-hf/llava-1.5-7b-hf

echo "== [2/4] SoM direct-number probes =="
"$PY" som_number_probe.py \
  --plan-file "$PLANS" \
  --out "$OUT/som_numbers.json" \
  --question-ids "$QIDS" \
  --probes P4_som_target P5_som_hardsee \
  --model llava-hf/llava-1.5-7b-hf

echo "== [3/4] aggregate region weights per probe =="
"$PY" aggregate_region_weights.py \
  --records "$OUT/records.json" \
  --plan-file "$PLANS" \
  --out "$OUT/probe_weights.json" \
  --question-ids "$QIDS" \
  --variants P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong

echo "== [4/4] compare probes vs oracle =="
"$PY" probe_summary.py \
  --oracle "$ORACLE" \
  --question-ids "$QIDS" \
  --weights "$OUT/probe_weights.json" \
  --som-numbers "$OUT/som_numbers.json" \
  --anchor "$LAYOUT_ATTN/s2_weights.json" \
  --out "$OUT/summary.json"

echo "records=$OUT/records.json"
echo "som=$OUT/som_numbers.json"
echo "weights=$OUT/probe_weights.json"
echo "summary=$OUT/summary.json"
echo "done=$(date -Is)"
