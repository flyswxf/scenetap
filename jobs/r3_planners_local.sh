#!/bin/bash
# 第 3 轮 planner 臂(串行, 避 API 限流): S2 调参 4 臂 + S4 留出对比臂。
#   最终方案锁定: P2_target 探针 + 层 -10 + mean 聚合 + rank 呈现。
set -uo pipefail
cd /mnt/data/wangyufei/scenetap
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=/mnt/data/wangyufei/scenetap
PY=$HOME/miniconda3/envs/render-textdiffuser2/bin/python
BASE=attack_plans/st195/plans_colorvalid_rl.json
QF=./tables/typo_base/color_r0_questions.json
TU=$(tr -d '\n' < attention_out/r3/tuning_qids.txt)
HO=$(tr -d '\n' < attention_out/r3/heldout_qids.txt)
WT=attention_out/r3/tuning/probe_weights.json
WH=attention_out/r3/heldout/probe_weights.json
mkdir -p attack_plans/st195/r3

run() {
  local tag=$1 mode=$2 ids=$3 wfile=$4
  local extra=""
  [ -n "$wfile" ] && extra="--weights-file $wfile"
  echo "== $tag mode=$mode start $(date -Is) =="
  $PY -u plan_attacks_weighted.py --mode "$mode" --variant P2_target \
    --base-plan-file "$BASE" --question-file "$QF" \
    --output-file "attack_plans/st195/r3/$tag.json" --dataset-tag "typo_base_color_r3_$tag" \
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
