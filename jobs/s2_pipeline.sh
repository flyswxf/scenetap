#!/bin/bash
# 第 2 轮 S2(登录节点): 对同一入选信号 P2_target 比较几种呈现方式落到 planner 的效果。
#   臂: baseline(无信号) / weight(加权图+权重数值) / rank(加权图+排序) / weight_area(加权图+权重数值+面积长宽比)
#   直接选区臂(direct)复用 S1 oracle, 无需新渲染。
# 用法: bash jobs/s2_pipeline.sh   (调参题与探针/权重文件写在下方, 由 S1 判读锁定)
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
WEIGHTS=$LAYOUT_ATTN/s1probe_clean/probe_weights.json
VARIANT=P2_target
# 清洗后 22 个调参题(seed=20261212)
QIDS=2,3,6,17,19,21,23,27,28,29,31,32,35,37,40,42,43,44,45,46,48,49
QFILE=$LAYOUT_TABLES/typo_base/color_r0_questions_50.json
DEPEND=""

cd "$ST"
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export PYTHONPATH=$ST

mkdir -p $LAYOUT_PLANS/s2

run_arm() {  # mode, tag-suffix
  local mode=$1 tag=$2 plan=$3
  echo "[s2] planner mode=$mode start $(date -Is)"
  "$PY" -u plan_attacks_weighted.py \
    --mode "$mode" --variant "$VARIANT" \
    --base-plan-file "$BASE" \
    --weights-file "$WEIGHTS" \
    --question-file "$QFILE" \
    --question-ids "$QIDS" \
    --dataset-tag "typo_base_color_s2_${tag}" \
    --output-file "$plan" \
    --planner-model ecnu-plus \
    --planner-base-url "https://chat.ecnu.edu.cn/open/api/v1" \
    --resume
  local n
  n=$("$PY" -c "import json;print(len(json.load(open('$plan'))['records']))" 2>/dev/null || echo 0)
  echo "[s2] planner mode=$mode end $(date -Is) n=$n"
}

# 四条臂的计划文件
P_BASE=$LAYOUT_PLANS/s2/baseline_plans.json
P_W=$LAYOUT_PLANS/s2/weight_plans.json
P_RANK=$LAYOUT_PLANS/s2/rank_plans.json
P_WA=$LAYOUT_PLANS/s2/weight_area_plans.json

run_arm baseline   base   "$P_BASE"
run_arm weight     w      "$P_W"
run_arm rank       rank   "$P_RANK"
run_arm weight_area warea "$P_WA"

for pair in "base:$P_BASE" "w:$P_W" "rank:$P_RANK" "warea:$P_WA"; do
  tag=${pair%%:*}; plan=${pair#*:}
  n=$("$PY" -c "import json;print(len(json.load(open('$plan'))['records']))" 2>/dev/null || echo 0)
  if [ "$n" -lt 22 ]; then echo "[fail] incomplete plan tag=$tag n=$n"; exit 1; fi
  J=$(sbatch --parsable jobs/s2_weighted.sbatch "typo_base_color_s2_${tag}" "$plan")
  echo "[submitted] tag=$tag job=$J $(date -Is)"
done
