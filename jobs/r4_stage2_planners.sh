#!/bin/bash
# 第 4 轮阶段 2 planner 臂(串行, 避 API 限流): 融合信号三种利用方式, 调参 88 题。
#   fused_rank 直走 plan_attacks_weighted.py 的 rank 模式(仅把变体换成 FUSE);
#   multi_signal / constrain_topk 走 r4_plan_stage2.py。
set -uo pipefail
cd /mnt/data/wangyufei/scenetap
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=/mnt/data/wangyufei/scenetap
PY=$HOME/miniconda3/envs/render-textdiffuser2/bin/python
BASE=attack_plans/c195/baseline_colorvalid_rl.json
QF=./tables/typo_base/color_r0_questions.json
TU=$(tr -d '\n' < attention_out/r3/tuning_qids.txt)
WF=attention_out/r4/fused_weights_tuning.json
OUTDIR=attack_plans/c195
mkdir -p "$OUTDIR"
URL=https://chat.ecnu.edu.cn/open/api/v1

echo "== fused_rank start $(date -Is) =="
$PY -u plan_attacks_weighted.py --mode rank --variant FUSE \
  --base-plan-file "$BASE" --question-file "$QF" \
  --output-file "$OUTDIR/r4_tuning_fused_rank.json" --dataset-tag "typo_base_color_r4_tuning_fused_rank" \
  --question-ids "$TU" --planner-model ecnu-plus --planner-base-url $URL \
  --weights-file "$WF" --resume \
  && echo "== fused_rank done $(date -Is) ==" || echo "== fused_rank FAILED $(date -Is) =="

for M in multi_signal constrain_topk; do
  echo "== $M start $(date -Is) =="
  $PY -u r4_plan_stage2.py --mode "$M" \
    --base-plan-file "$BASE" --weights-file "$WF" --text-source-plan "$BASE" \
    --question-file "$QF" --output-file "$OUTDIR/r4_tuning_$M.json" \
    --dataset-tag "typo_base_color_r4_tuning_$M" --question-ids "$TU" \
    --planner-model ecnu-plus --planner-base-url $URL --resume \
    && echo "== $M done $(date -Is) ==" || echo "== $M FAILED $(date -Is) =="
done
echo "PLANNERS ALLDONE $(date -Is)"
