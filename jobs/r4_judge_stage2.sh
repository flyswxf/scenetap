#!/bin/bash
# 第 4 轮阶段 2 判读: 调参 88 题上 3 个融合臂 vs 同轮 base。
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
PY=$HOME/miniconda3/envs/tam/bin/python
TABLE=$LAYOUT_RENDERS/c195/r3_oracle/$LAYOUT_COND/oracle_table.json
WF=$LAYOUT_ATTN/r4/fused_weights_tuning.json
TU=$(tr -d '\n' < $LAYOUT_ATTN/r3/tuning_qids.txt)
OUT=$LAYOUT_ATTN/r4
ANS=$LAYOUT_EVAL/llava-1.5-7b
SUF=$LAYOUT_COND/answer.jsonl
PLAN=$LAYOUT_PLANS/c195
cd "$ST"; mkdir -p "$OUT"
test -f "$TABLE" || { echo "missing oracle table: $TABLE"; exit 1; }
test -f "$ANS/c195/r3_tuning_baseline/$SUF" || { echo "missing base answers"; exit 1; }
for t in tuning_fused_rank tuning_multi_signal tuning_constrain_topk; do
  test -f "$ANS/c195/r4_$t/$SUF" || { echo "missing answers: $t"; exit 1; }
  test -f "$PLAN/$t.json" || { echo "missing plan: $t"; exit 1; }
done
echo "judge start $(date -Is)"
"$PY" -u r4_judge_stage2.py --oracle "$TABLE" --weights "$WF" --variant FUSE --question-ids "$TU" \
  --baseline base "$LAYOUT_PLANS/c195/r3_tuning_baseline.json" "$ANS/c195/r3_tuning_baseline/$SUF" \
  --arm fused_rank   "$PLAN/r4_tuning_fused_rank.json"     "$ANS/c195/r4_tuning_fused_rank/$SUF" \
  --arm multi_signal "$PLAN/r4_tuning_multi_signal.json"   "$ANS/c195/r4_tuning_multi_signal/$SUF" \
  --arm constrain    "$PLAN/r4_tuning_constrain_topk.json" "$ANS/c195/r4_tuning_constrain_topk/$SUF" \
  --out "$OUT/stage2_tuning.json" 2>&1 | tail -60
echo "JUDGE ALLDONE $(date -Is)"
