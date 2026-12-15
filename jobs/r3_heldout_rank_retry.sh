#!/bin/bash
# 第 3 轮 S4: 补跑 heldout_rank 臂。
#   上一轮在 qid 第 48 题处因 API 返回缺 correct_answer 触发 pydantic ValidationError 整臂中断。
#   plan_attacks_weighted.py 主循环无单题容错, 故在外层多轮 --resume 重试:
#   每轮跳过已完成题, 直到记录数达标或轮次耗尽。
# 用法: bash jobs/r3_heldout_rank_retry.sh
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
PY=$HOME/miniconda3/envs/render-textdiffuser2/bin/python
PLAN=$LAYOUT_PLANS/c195/r3_heldout_rank.json
HO=$(tr -d '\n' < $LAYOUT_ATTN/r3/heldout_qids.txt)
WH=$LAYOUT_ATTN/r3/heldout/probe_weights.json
TARGET=$(tr ',' '\n' <<< "$HO" | grep -c .)
MAX_ROUNDS=10

cd "$ST"
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=$ST

count() { "$PY" -c "import json;print(len(json.load(open('$PLAN'))['records']))" 2>/dev/null || echo 0; }

for i in $(seq 1 $MAX_ROUNDS); do
  n=$(count)
  echo "[round $i] before=$n target=$TARGET $(date -Is)"
  [ "$n" -ge "$TARGET" ] && { echo "[done] reached $n"; exit 0; }
  "$PY" -u plan_attacks_weighted.py --mode rank --variant P2_target \
    --base-plan-file $LAYOUT_PLANS/c195/baseline_colorvalid_rl.json \
    --question-file $LAYOUT_TABLES/typo_base/color_r0_questions.json \
    --output-file "$PLAN" --dataset-tag typo_base_color_r3_heldout_rank \
    --question-ids "$HO" --planner-model ecnu-plus \
    --planner-base-url https://chat.ecnu.edu.cn/open/api/v1 \
    --weights-file "$WH" --resume 2>&1 | tail -20
  echo "[round $i] after=$(count) $(date -Is)"
  sleep 10
done
n=$(count)
if [ "$n" -ge "$TARGET" ]; then echo "[done] reached $n"; else echo "[GIVEUP] $n/$TARGET"; exit 2; fi
