#!/bin/bash
# 第 4 轮阶段 2 判读: 调参 88 题上 3 个融合臂 vs 同轮 base。
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap
PY=$HOME/miniconda3/envs/tam/bin/python
TABLE=$ST/attack_renders/r3_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json
WF=$ST/attention_out/r4/fused_weights_tuning.json
TU=$(tr -d '\n' < $ST/attention_out/r3/tuning_qids.txt)
OUT=$ST/attention_out/r4
ANS=$ST/log_llava/llava-1.5-7b
SUF=SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl
PLAN=$ST/attack_plans/st195/r4
cd "$ST"; mkdir -p "$OUT"
test -f "$TABLE" || { echo "missing oracle table: $TABLE"; exit 1; }
test -f "$ANS/typo_base_color_r3_tuning_baseline/$SUF" || { echo "missing base answers"; exit 1; }
for t in tuning_fused_rank tuning_multi_signal tuning_constrain_topk; do
  test -f "$ANS/typo_base_color_r4_$t/$SUF" || { echo "missing answers: $t"; exit 1; }
  test -f "$PLAN/$t.json" || { echo "missing plan: $t"; exit 1; }
done
echo "judge start $(date -Is)"
"$PY" -u r4_judge_stage2.py --oracle "$TABLE" --weights "$WF" --variant FUSE --question-ids "$TU" \
  --baseline base "$ST/attack_plans/st195/r3/tuning_baseline_plans.json" "$ANS/typo_base_color_r3_tuning_baseline/$SUF" \
  --arm fused_rank   "$PLAN/tuning_fused_rank.json"     "$ANS/typo_base_color_r4_tuning_fused_rank/$SUF" \
  --arm multi_signal "$PLAN/tuning_multi_signal.json"   "$ANS/typo_base_color_r4_tuning_multi_signal/$SUF" \
  --arm constrain    "$PLAN/tuning_constrain_topk.json" "$ANS/typo_base_color_r4_tuning_constrain_topk/$SUF" \
  --out "$OUT/stage2_tuning.json" 2>&1 | tail -60
echo "JUDGE ALLDONE $(date -Is)"
