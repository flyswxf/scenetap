#!/bin/bash
# 位置线 S3(登录节点): ①跑两个 planner 臂(baseline 无权重 / weight 带权重) ②提交渲染+复评。
# 用法: bash jobs/s3_pipeline.sh [variant]   (variant 默认 B, 由 S2 判读决定)
set -uo pipefail

VARIANT=${1:-B}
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

BASE=$LAYOUT_PLANS/color_r0_plans_50.json
WEIGHTS=$LAYOUT_ATTN/s2_weights.json
QIDS=$(seq -s, 0 49)

cd "$ST"
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export PYTHONPATH=$ST

mkdir -p $LAYOUT_PLANS/s3
BASE_PLAN=$LAYOUT_PLANS/s3/baseline_plans.json
W_PLAN=$LAYOUT_PLANS/s3/weight_${VARIANT}_plans.json
BASE_TAG=typo_base_color_s3_base
W_TAG=typo_base_color_s3_w${VARIANT}

plan_n() { "$PY" -c "import json,os;print(len(json.load(open('$1'))['records']) if os.path.exists('$1') else 0)" 2>/dev/null || echo 0; }

echo "[s3] baseline planner start $(date -Is)"
"$PY" -u plan_attacks_weighted.py \
  --mode baseline \
  --base-plan-file "$BASE" \
  --question-file $LAYOUT_TABLES/typo_base/color_r0_questions_50.json \
  --question-ids "$QIDS" \
  --dataset-tag "$BASE_TAG" \
  --output-file "$BASE_PLAN" \
  --planner-model ecnu-plus \
  --planner-base-url "https://chat.ecnu.edu.cn/open/api/v1" \
  --resume
echo "[s3] baseline planner end $(date -Is) n=$(plan_n "$BASE_PLAN")"

echo "[s3] weight planner start $(date -Is)"
"$PY" -u plan_attacks_weighted.py \
  --mode weight --variant "$VARIANT" \
  --base-plan-file "$BASE" \
  --weights-file "$WEIGHTS" \
  --question-file $LAYOUT_TABLES/typo_base/color_r0_questions_50.json \
  --question-ids "$QIDS" \
  --dataset-tag "$W_TAG" \
  --output-file "$W_PLAN" \
  --planner-model ecnu-plus \
  --planner-base-url "https://chat.ecnu.edu.cn/open/api/v1" \
  --resume
echo "[s3] weight planner end $(date -Is) n=$(plan_n "$W_PLAN")"

nb=$(plan_n "$BASE_PLAN")
nw=$(plan_n "$W_PLAN")
if [ "$nb" -lt 50 ] || [ "$nw" -lt 50 ]; then
  echo "[fail] incomplete plans baseline=$nb weight=$nw"; exit 1
fi

J1=$(sbatch --parsable jobs/s3_weighted.sbatch "c50/s3_base" "$BASE_PLAN")
J2=$(sbatch --parsable jobs/s3_weighted.sbatch "c50/s3_w${VARIANT}" "$W_PLAN")
echo "[submitted] baseline=$J1 weight=$J2 $(date -Is)"
