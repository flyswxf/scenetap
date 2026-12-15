#!/bin/bash
# 第 2 轮 S4（research-lab 本地，无 Slurm）：对 S4 两臂计划做 渲染（每题 5 张）+ LLaVA 白盒复评。
# 等价于 jobs/s2_weighted.sbatch 的两步，环境路径换成 research-lab。
# research-lab 无 Slurm，直接 nohup/前台运行；数据集图像走 --image-folder 覆盖。
# 产物路径统一从 utils/layout.py 派生（见 docs/adr/0001）。
# 用法: bash jobs/s4_render_eval_local.sh
set -uo pipefail

ST=/mnt/data/wangyufei/scenetap
ENV_RENDER=$HOME/miniconda3/envs/render-textdiffuser2
ENV_EVAL=$HOME/miniconda3/envs/tam
PY_RENDER=$ENV_RENDER/bin/python
PY_EVAL=$ENV_EVAL/bin/python
AXB=$HOME/attn-xai-baselines
IMAGE_FOLDER="/mnt/data/wangyufei/scenetap-dataset/Typographic Dataset Base/color-r0"

cd "$ST" || exit 1

# 产物路径统一从 utils/layout.py 派生；改布局请只改那个模块。
export SCENETAP_ROOT="$ST"
for LAYOUT_PY in "${PY_EVAL:-}" "${PY_RENDER:-}" python3 python; do
  [ -n "$LAYOUT_PY" ] || continue
  command -v "$LAYOUT_PY" >/dev/null 2>&1 && break
  LAYOUT_PY=""
done
[ -n "$LAYOUT_PY" ] || { echo "layout: 找不到 python 解释器" >&2; exit 1; }
eval "$("$LAYOUT_PY" "$SCENETAP_ROOT/utils/layout.py" --shell)"

mkdir -p "$LAYOUT_LOGS"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

echo "start $(date -Is) host=$(hostname)"
"$PY_EVAL" -c "import sys, torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)" || { echo 'no cuda'; exit 3; }
test -d "$IMAGE_FOLDER" || { echo "missing image folder: $IMAGE_FOLDER"; exit 1; }

run_arm() {
  local run_id=$1 plan=$2
  local render_dir=$LAYOUT_RENDERS/$run_id/$LAYOUT_COND
  mkdir -p "$render_dir"
  echo "==== arm $run_id start $(date -Is) ===="

  echo "-- [1/2] render --"
  LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-} \
  "$PY_RENDER" render_attacks.py \
    --plan-file "$plan" \
    --image-folder "$IMAGE_FOLDER" \
    --render-dir "$render_dir" \
    --scale-factor 2.0 --seed 42 --resume || { echo "render failed run=$run_id"; return 1; }

  local renders=$render_dir/renders.json
  [ -f "$renders" ] || { echo "missing renders: $renders"; return 1; }

  echo "-- [2/2] eval --"
  LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=$AXB:$ST \
  "$PY_EVAL" evaluate_attacks.py \
    --render-file "$renders" \
    --backend local-llava \
    --model llava-1.5-7b \
    --run-id "$run_id" || { echo "eval failed run=$run_id"; return 1; }

  echo "==== arm $run_id done $(date -Is) ===="
}

run_arm c50/s4_base "$LAYOUT_PLANS/c50/s4_base.json"
run_arm c50/s4_rank "$LAYOUT_PLANS/c50/s4_rank.json"
echo "ALL DONE $(date -Is)"
