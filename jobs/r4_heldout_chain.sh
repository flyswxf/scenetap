#!/bin/bash
# 第 4 轮阶段 4(research-lab 本地, 无 Slurm): 留出 87 题一次性评测胜出臂 multi_signal vs base。
#   1) 补跑留出集 P3/H2c/P1 三路 DEX-AR 归因(不渲染); 2) 融成 weight_FUSE;
#   3) multi_signal planner; 4) 渲染 + LLaVA 复评; 5) 判读 vs 同轮 base。
#   探针/聚合产物已存在时跳过 1)-2)。 用法: bash jobs/r4_heldout_chain.sh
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
cd "$ST"; mkdir -p "$LAYOUT_LOGS" "$LAYOUT_ATTN/r4/heldout" "$LAYOUT_PLANS/c195"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
HO=$(tr -d '\n' < $LAYOUT_ATTN/r3/heldout_qids.txt)
BASE=$LAYOUT_PLANS/c195/baseline_colorvalid_rl.json
QF=$LAYOUT_TABLES/typo_base/color_r0_questions.json
URL=https://chat.ecnu.edu.cn/open/api/v1
PW=$LAYOUT_ATTN/r4/heldout/probe_weights.json
echo "CHAIN start $(date -Is) host=$(hostname) nqids=$(echo $HO | tr ',' '\n' | wc -l)"

if [ ! -f "$PW" ]; then
echo "== [1/5] heldout DEX-AR probes (P3/H2c/P1) $(date -Is) =="
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$AXB:$ST "$PY_EVAL" -u probe_attention.py \
  --plan-file "$BASE" --out $LAYOUT_ATTN/r4/heldout/records.json \
  --question-ids "$HO" --probes P3_wrongcolor H2c_correct P1_visibility \
  --explainer dexar --layer-index -10 --model llava-hf/llava-1.5-7b-hf \
  || { echo "PROBE FAILED $(date -Is)"; exit 1; }
echo "== [2/5] aggregate -> probe_weights $(date -Is) =="
PYTHONPATH=$ST "$PY_EVAL" -u aggregate_region_weights.py \
  --records $LAYOUT_ATTN/r4/heldout/records.json --plan-file "$BASE" \
  --out "$PW" --question-ids "$HO" \
  --variants P3_wrongcolor H2c_correct P1_visibility \
  || { echo "AGG FAILED $(date -Is)"; exit 1; }
else
echo "== [1-2/5] skip: $PW exists $(date -Is) =="
fi

echo "== [3/5] build weight_FUSE $(date -Is) =="
PYTHONPATH=$ST "$PY_EVAL" -u r4_build_fused.py \
  --weights "$PW" --out $LAYOUT_ATTN/r4/fused_weights_heldout.json \
  || { echo "FUSE FAILED $(date -Is)"; exit 1; }

echo "== [4/5] multi_signal planner (heldout 87) $(date -Is) =="
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=$ST "$PY_RENDER" -u r4_plan_stage2.py --mode multi_signal \
  --base-plan-file "$BASE" --weights-file $LAYOUT_ATTN/r4/fused_weights_heldout.json \
  --text-source-plan "$BASE" --question-file "$QF" \
  --output-file $LAYOUT_PLANS/c195/r4_heldout_multi_signal.json \
  --dataset-tag typo_base_color_r4_heldout_multi_signal --question-ids "$HO" \
  --planner-model ecnu-plus --planner-base-url $URL --resume \
  || { echo "PLANNER FAILED $(date -Is)"; exit 1; }

echo "== [5/5] render + eval $(date -Is) =="
RENDER_DIR=$LAYOUT_RENDERS/c195/r4_heldout_multi_signal/$LAYOUT_COND
mkdir -p "$RENDER_DIR"
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$ENV_RENDER/lib:${LD_LIBRARY_PATH:-} \
  "$PY_RENDER" render_attacks.py --plan-file $LAYOUT_PLANS/c195/r4_heldout_multi_signal.json \
    --image-folder "$IMAGE_FOLDER" --render-dir "$RENDER_DIR" \
    --scale-factor 2.0 --seed 42 --resume \
  || { echo "RENDER FAILED $(date -Is)"; exit 1; }
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=$AXB:$ST \
  "$PY_EVAL" evaluate_attacks.py --render-file "$RENDER_DIR/renders.json" \
    --backend local-llava --model llava-1.5-7b --run-id c195/r4_heldout_multi_signal \
  || { echo "EVAL FAILED $(date -Is)"; exit 1; }

echo "== judge $(date -Is) =="
ANS=$LAYOUT_EVAL/llava-1.5-7b
SUF=$LAYOUT_COND/answer.jsonl
PYTHONPATH=$ST "$PY_EVAL" -u r4_judge_stage2.py \
  --oracle $LAYOUT_RENDERS/c195/r3_oracle/$LAYOUT_COND/oracle_table.json \
  --weights $LAYOUT_ATTN/r4/fused_weights_heldout.json --variant FUSE --question-ids "$HO" \
  --baseline base $LAYOUT_PLANS/c195/r3_heldout_baseline.json "$ANS/c195/r3_heldout_baseline/$SUF" \
  --arm multi_signal $LAYOUT_PLANS/c195/r4_heldout_multi_signal.json "$ANS/c195/r4_heldout_multi_signal/$SUF" \
  --out $LAYOUT_ATTN/r4/stage4_heldout.json 2>&1 | tail -60
echo "CHAIN ALLDONE $(date -Is)"
