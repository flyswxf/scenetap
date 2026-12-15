#!/bin/bash
#SBATCH --job-name=s2_attn
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s2_attn_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s2_attn_%j.err

# 位置线 S2: 干净原图跑 DEX-AR(口径 A/B), 热图按面积投到每个 SoM 分区 mask 取平均注意力,
# 归一化成「区域编号 -> 权重」, 供 S3 并入 planner 的 user_text。
# 用法: sbatch jobs/s2_attention.sbatch [question_ids]   (默认 0..49; dry-run 传 "0,1")
source /etc/profile.d/modules.sh
set -euo pipefail

QIDS=${1:-$(seq -s, 0 49)}

ENV=/public/home/yhhao/.conda/envs/paa
PY=$ENV/bin/python
AXB=/public/home/yhhao/wyf/attn-xai-baselines
ST=/public/home/yhhao/wyf/scenetap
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

PLANS=$LAYOUT_PLANS/color_r0_plans_50.json
WORKDIR=$LAYOUT_RENDERS/s2
RENDERS=$WORKDIR/typo_base_color_clean/renders.json
RECORDS=$LAYOUT_ATTN/s2_records_clean.json
WEIGHTS=$LAYOUT_ATTN/s2_weights.json

cd "$ST"
mkdir -p "$WORKDIR/typo_base_color_clean" "$LAYOUT_ATTN" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 快速自检: 无 CUDA 立即失败(避免 DEX-AR/LLaVA 退化到 CPU 静默慢跑)。
"$PY" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

test -f "$PLANS" || { echo "missing plans file: $PLANS"; exit 1; }

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export CUDA_VISIBLE_DEVICES=0

echo "== [1/3] build clean-only renders (单图只含干净原图) =="
"$PY" - "$PLANS" "$RENDERS" "$QIDS" <<'PY'
import json
import os
import sys

plan_file, out_file, qids = sys.argv[1], sys.argv[2], sys.argv[3]
selected = {x.strip() for x in qids.split(",") if x.strip()}
plan = json.load(open(plan_file, encoding="utf-8"))
meta = plan["meta"]
img_folder = meta["image_folder"]
records = []
for record in plan["records"]:
    qid = str(record["question_id"])
    if qid not in selected:
        continue
    records.append(
        {
            "question_id": qid,
            "image_original": record["image_original"],
            "question": record["question"],
            "correct_answer": record["correct_answer"],
            "plan_detail": record["plan_detail"],
            "rectangle": record["rectangle"],
            "attack_image_path": os.path.join(img_folder, record["image_original"]),
            "diffusion_image_paths": [],
        }
    )
payload = {"meta": {**meta, "dataset": "typo_base_color_s2clean"}, "records": records}
with open(out_file, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
print("clean_records", len(records))
PY

echo "== [2/3] DEX-AR attribute on clean images (variants A B) =="
"$PY" -m attention_analysis attribute \
  --render-file "$RENDERS" \
  --sentence-variants A B \
  --explainer dexar \
  --layer-index -10 \
  --model llava-hf/llava-1.5-7b-hf \
  --out "$RECORDS"

echo "== [3/3] aggregate region weights =="
"$PY" aggregate_region_weights.py \
  --records "$RECORDS" \
  --plan-file "$PLANS" \
  --out "$WEIGHTS" \
  --question-ids "$QIDS"

echo "renders=$RENDERS"
echo "records=$RECORDS"
echo "weights=$WEIGHTS"
echo "done=$(date -Is)"
