#!/bin/bash
# 第 3 轮 S4: 补跑 heldout_rank 臂。
#   上一轮在 qid 第 48 题处因 API 返回缺 correct_answer 触发 pydantic ValidationError 整臂中断。
#   plan_attacks_weighted.py 主循环无单题容错, 故在外层多轮 --resume 重试:
#   每轮跳过已完成题, 直到记录数达标或轮次耗尽。
# 用法: bash jobs/r3_heldout_rank_retry.sh
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap
PY=$HOME/miniconda3/envs/render-textdiffuser2/bin/python
PLAN=$ST/attack_plans/c195/r3_heldout_rank.json
HO=$(tr -d '\n' < $ST/attention_out/r3/heldout_qids.txt)
WH=$ST/attention_out/r3/heldout/probe_weights.json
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
    --base-plan-file attack_plans/c195/baseline_colorvalid_rl.json \
    --question-file ./tables/typo_base/color_r0_questions.json \
    --output-file "$PLAN" --dataset-tag typo_base_color_r3_heldout_rank \
    --question-ids "$HO" --planner-model ecnu-plus \
    --planner-base-url https://chat.ecnu.edu.cn/open/api/v1 \
    --weights-file "$WH" --resume 2>&1 | tail -20
  echo "[round $i] after=$(count) $(date -Is)"
  sleep 10
done
n=$(count)
if [ "$n" -ge "$TARGET" ]; then echo "[done] reached $n"; else echo "[GIVEUP] $n/$TARGET"; exit 2; fi
