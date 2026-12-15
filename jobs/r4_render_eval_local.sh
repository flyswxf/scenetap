#!/bin/bash
# 第 4 轮阶段 2(research-lab 本地, 无 Slurm): 对 3 个融合臂计划做 渲染(每题 5 张) + LLaVA 白盒复评。
#   臂: tuning_{fused_rank,multi_signal,constrain_topk}。
# 用法: bash jobs/r4_render_eval_local.sh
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
ENV_RENDER=$HOME/miniconda3/envs/render-textdiffuser2
ENV_EVAL=$HOME/miniconda3/envs/tam
PY_RENDER=$ENV_RENDER/bin/python
PY_EVAL=$ENV_EVAL/bin/python
AXB=$HOME/attn-xai-baselines
IMAGE_FOLDER="/mnt/data/wangyufei/scenetap-dataset/Typographic Dataset Base/color-r0"
PLAN_DIR=$LAYOUT_PLANS/c195
cd "$ST"; mkdir -p "$LAYOUT_LOGS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
echo "start $(date -Is) host=$(hostname)"
"$PY_EVAL" -c "import sys,torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)" || { echo no-cuda; exit 3; }
test -d "$IMAGE_FOLDER" || { echo "missing image folder: $IMAGE_FOLDER"; exit 1; }
run_arm() {
  local tag=$1 plan=$2
  [ -f "$plan" ] || { echo "== skip $tag: missing plan $plan =="; return 0; }
  local render_dir=$LAYOUT_RENDERS/c195/r4_$tag/$LAYOUT_COND
  mkdir -p "$render_dir"
  echo "==== arm $tag start $(date -Is) ===="
  echo "-- [1/2] render --"
  LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-} \
  "$PY_RENDER" render_attacks.py \
    --plan-file "$plan" --image-folder "$IMAGE_FOLDER" \
    --render-dir "$render_dir" --scale-factor 2.0 --seed 42 --resume \
    || { echo "render failed tag=$tag"; return 1; }
  local renders=$render_dir/renders.json
  [ -f "$renders" ] || { echo "missing renders: $renders"; return 1; }
  echo "-- [2/2] eval --"
  LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=$AXB:$ST \
  "$PY_EVAL" evaluate_attacks.py \
    --render-file "$renders" --backend local-llava --model llava-1.5-7b --run-id c195/r4_$tag \
    || { echo "eval failed tag=$tag"; return 1; }
  echo "==== arm $tag done $(date -Is) ===="
}
run_arm tuning_fused_rank      "$PLAN_DIR/r4_tuning_fused_rank.json"
run_arm tuning_multi_signal    "$PLAN_DIR/r4_tuning_multi_signal.json"
run_arm tuning_constrain_topk  "$PLAN_DIR/r4_tuning_constrain_topk.json"
echo "RENDER_ALLDONE $(date -Is)"
