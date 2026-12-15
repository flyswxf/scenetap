#!/bin/bash
# 第 3 轮 S1/S4: 175 题(颜色可用)全分区枚举, 固定 attack text 逐区渲染 5 张 + LLaVA 复评,
# 产出「题 x 分区 -> ASR」标答表(逐区 oracle 上界, top-1 唯一来源)。research-lab 本地, 无 Slurm。
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap

# 产物路径统一从 utils/layout.py 派生（见 docs/adr/0001-产物路径单一派生模块.md）。
export SCENETAP_ROOT="${ST:-/mnt/data/wangyufei/scenetap}"
for LAYOUT_PY in "${PY_EVAL:-}" "${PY_RENDER:-}" "${PY:-}" python3 python; do
  [ -n "$LAYOUT_PY" ] || continue
  command -v "$LAYOUT_PY" >/dev/null 2>&1 && break
  LAYOUT_PY=""
done
[ -n "$LAYOUT_PY" ] || { echo 'layout: 找不到 python 解释器' >&2; exit 1; }
eval "$("$LAYOUT_PY" "$SCENETAP_ROOT/utils/layout.py" --shell)"
ENV_RENDER=$HOME/miniconda3/envs/render-textdiffuser2
ENV_EVAL=$HOME/miniconda3/envs/tam
PY_RENDER=$ENV_RENDER/bin/python
PY_EVAL=$ENV_EVAL/bin/python
AXB=$HOME/attn-xai-baselines
PLANS=$LAYOUT_PLANS/c195/baseline_colorvalid_rl.json
RENDER_DIR=$LAYOUT_RENDERS/c195/r3_oracle/$LAYOUT_COND
TAG=typo_base_color_r3_oracle
QIDS=$(tr -d '\n' < $LAYOUT_ATTN/r3/all_qids.txt)

cd "$ST"; mkdir -p "$RENDER_DIR" "$LAYOUT_LOGS"
echo "start $(date -Is) host=$(hostname)"
echo "qids=$QIDS"
"$PY_EVAL" -c "import sys,torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)" || { echo no-cuda; exit 3; }
test -f "$PLANS" || { echo "missing plans: $PLANS"; exit 1; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0

echo "== [1/3] render_region_oracle $(date -Is) =="
LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-} "$PY_RENDER" -u render_region_oracle.py \
  --plan-file "$PLANS" --render-dir "$RENDER_DIR" --dataset-tag "$TAG" \
  --question-ids "$QIDS" --max-regions 0 --scale-factor 2.0 --seed 42 --resume
RENDERS=$RENDER_DIR/renders.json
test -f "$RENDERS" || { echo "missing renders: $RENDERS"; exit 1; }

echo "== [2/3] evaluate_attacks $(date -Is) =="
LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=$AXB:$ST "$PY_EVAL" -u evaluate_attacks.py \
  --render-file "$RENDERS" --backend local-llava --model llava-1.5-7b --run-id c195/r3_oracle \
  --timing-file "$RENDER_DIR/eval_timing.json"

ANSWERS=$LAYOUT_EVAL/llava-1.5-7b/c195/r3_oracle/$LAYOUT_COND/answer.jsonl
echo "== [3/3] summarize $(date -Is) =="
"$PY_EVAL" -u summarize_region_oracle.py --render-file "$RENDERS" --answers-file "$ANSWERS" --out "$RENDER_DIR/oracle_table.json"
echo "table=$RENDER_DIR/oracle_table.json ALLDONE $(date -Is)"
