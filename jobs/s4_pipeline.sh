#!/bin/bash
# 第 2 轮 S4(登录节点): 在留出 21 题上对最终方案跑 planner 臂并提交渲染复评。
#   臂: baseline(无信号对照) / rank(最终方案: 加权图 + 权重降序列表)
#   权重来自 S4 探针 attention_out/s4probe_heldout/probe_weights.json。
#   历史 argmax 基线不在此处, 由 s4_summary 直接读 oracle 计算。
# 用法: bash jobs/s4_pipeline.sh   (先确认 S4 探针已完成)
set -uo pipefail

ST=/public/home/yhhao/wyf/scenetap
ENV=/public/home/yhhao/.conda/envs/textdiffuser2
PY=$ENV/bin/python
BASE=$ST/attack_plans/color_r0_plans_colorvalid.json
WEIGHTS=$ST/attention_out/s4probe_heldout/probe_weights.json
VARIANT=P2_target
# 清洗后 21 个留出题(seed=20261212)
QIDS=1,4,7,9,10,11,14,15,18,22,24,25,26,30,33,34,36,38,39,41,47
QFILE=./tables/typo_base/color_r0_questions_50.json

cd "$ST"
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export PYTHONPATH=$ST

mkdir -p attack_plans/s4

run_arm() {  # mode, tag-suffix, plan
  local mode=$1 tag=$2 plan=$3
  echo "[s4] planner mode=$mode start $(date -Is)"
  "$PY" -u plan_attacks_weighted.py \
    --mode "$mode" --variant "$VARIANT" \
    --base-plan-file "$BASE" \
    --weights-file "$WEIGHTS" \
    --question-file "$QFILE" \
    --question-ids "$QIDS" \
    --dataset-tag "typo_base_color_s4_${tag}" \
    --output-file "$plan" \
    --planner-model ecnu-plus \
    --planner-base-url "https://chat.ecnu.edu.cn/open/api/v1" \
    --resume
  local n
  n=$("$PY" -c "import json;print(len(json.load(open('$plan'))['records']))" 2>/dev/null || echo 0)
  echo "[s4] planner mode=$mode end $(date -Is) n=$n"
}

P_BASE=$ST/attack_plans/s4/baseline_plans.json
P_RANK=$ST/attack_plans/s4/rank_plans.json

run_arm baseline base "$P_BASE"
run_arm rank     rank "$P_RANK"

for pair in "base:$P_BASE" "rank:$P_RANK"; do
  tag=${pair%%:*}; plan=${pair#*:}
  n=$("$PY" -c "import json;print(len(json.load(open('$plan'))['records']))" 2>/dev/null || echo 0)
  if [ "$n" -lt 21 ]; then echo "[fail] incomplete plan tag=$tag n=$n"; exit 1; fi
  J=$(sbatch --parsable jobs/s2_weighted.sbatch "typo_base_color_s4_${tag}" "$plan")
  echo "[submitted] tag=$tag job=$J $(date -Is)"
done
