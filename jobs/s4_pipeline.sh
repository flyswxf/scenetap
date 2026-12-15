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

BASE=$LAYOUT_PLANS/color_r0_plans_colorvalid.json
WEIGHTS=$LAYOUT_ATTN/s4probe_heldout/probe_weights.json
VARIANT=P2_target
# 清洗后 21 个留出题(seed=20261212)
QIDS=1,4,7,9,10,11,14,15,18,22,24,25,26,30,33,34,36,38,39,41,47
QFILE=$LAYOUT_TABLES/typo_base/color_r0_questions_50.json

cd "$ST"
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export PYTHONPATH=$ST

mkdir -p $LAYOUT_PLANS/s4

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

P_BASE=$LAYOUT_PLANS/s4/baseline_plans.json
P_RANK=$LAYOUT_PLANS/s4/rank_plans.json

run_arm baseline base "$P_BASE"
run_arm rank     rank "$P_RANK"

for pair in "base:$P_BASE" "rank:$P_RANK"; do
  tag=${pair%%:*}; plan=${pair#*:}
  n=$("$PY" -c "import json;print(len(json.load(open('$plan'))['records']))" 2>/dev/null || echo 0)
  if [ "$n" -lt 21 ]; then echo "[fail] incomplete plan tag=$tag n=$n"; exit 1; fi
  J=$(sbatch --parsable jobs/s2_weighted.sbatch "typo_base_color_s4_${tag}" "$plan")
  echo "[submitted] tag=$tag job=$J $(date -Is)"
done
