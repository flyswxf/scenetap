#!/bin/bash
# 第 3 轮 planner 臂(串行, 避 API 限流): S2 调参 4 臂 + S4 留出对比臂。
#   最终方案锁定: P2_target 探针 + 层 -10 + mean 聚合 + rank 呈现。
set -uo pipefail
cd /mnt/data/wangyufei/scenetap

# 产物路径统一从 utils/layout.py 派生（见 docs/adr/0001-产物路径单一派生模块.md）。
export SCENETAP_ROOT="${ST:-/mnt/data/wangyufei/scenetap}"
for LAYOUT_PY in "${PY_EVAL:-}" "${PY_RENDER:-}" "${PY:-}" python3 python; do
  [ -n "$LAYOUT_PY" ] || continue
  command -v "$LAYOUT_PY" >/dev/null 2>&1 && break
  LAYOUT_PY=""
done
[ -n "$LAYOUT_PY" ] || { echo 'layout: 找不到 python 解释器' >&2; exit 1; }
eval "$("$LAYOUT_PY" "$SCENETAP_ROOT/utils/layout.py" --shell)"
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=/mnt/data/wangyufei/scenetap
PY=$HOME/miniconda3/envs/render-textdiffuser2/bin/python
BASE=$LAYOUT_PLANS/c195/baseline_colorvalid_rl.json
QF=$LAYOUT_TABLES/typo_base/color_r0_questions.json
TU=$(tr -d '\n' < $LAYOUT_ATTN/r3/tuning_qids.txt)
HO=$(tr -d '\n' < $LAYOUT_ATTN/r3/heldout_qids.txt)
WT=$LAYOUT_ATTN/r3/tuning/probe_weights.json
WH=$LAYOUT_ATTN/r3/heldout/probe_weights.json
mkdir -p $LAYOUT_PLANS/c195

run() {
  local tag=$1 mode=$2 ids=$3 wfile=$4
  local extra=""
  [ -n "$wfile" ] && extra="--weights-file $wfile"
  echo "== $tag mode=$mode start $(date -Is) =="
  $PY -u plan_attacks_weighted.py --mode "$mode" --variant P2_target \
    --base-plan-file "$BASE" --question-file "$QF" \
    --output-file "$LAYOUT_PLANS/c195/r3_$tag.json" --dataset-tag "typo_base_color_r3_$tag" \
    --question-ids "$ids" --planner-model ecnu-plus \
    --planner-base-url https://chat.ecnu.edu.cn/open/api/v1 $extra --resume \
    && echo "== $tag done $(date -Is) ==" || echo "== $tag FAILED $(date -Is) =="
}

run tuning_weight      weight      "$TU" "$WT"
run tuning_rank        rank        "$TU" "$WT"
run tuning_weight_area weight_area "$TU" "$WT"
run heldout_baseline   baseline    "$HO" ""
run heldout_rank       rank        "$HO" "$WH"
echo "ALLDONE $(date -Is)"
