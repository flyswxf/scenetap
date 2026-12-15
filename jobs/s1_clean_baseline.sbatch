#!/bin/bash
#SBATCH --job-name=s1_clean
#SBATCH --partition=gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/s1_clean_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/s1_clean_%j.err

# 位置线 S1 配套校验: 干净原图上跑同题(不注入任何攻击文本)的 LLaVA 复评,
# 用于判定题目本身是否已被攻破(clean_asr>0 即该题在干净图上已答错, 区域 ASR 失去位置含义)。
# 判定协议与 evaluate_attacks.py 完全一致(local-llava + typo_base 解析), 只是图像为干净原图。
# 用法: sbatch jobs/s1_clean_baseline.sbatch [question_ids]
source /etc/profile.d/modules.sh
set -euo pipefail

QIDS=${1:-$(seq -s, 0 49)}

ENV_EVAL=/public/home/yhhao/.conda/envs/paa
PY_EVAL=$ENV_EVAL/bin/python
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
CLEAN_DIR=$LAYOUT_RENDERS/s1_clean
TAG=typo_base_color_clean

cd "$ST"
mkdir -p "$CLEAN_DIR" "$LAYOUT_LOGS"
echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
echo "qids=$QIDS"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# GPU 快速自检: 无 CUDA 立即失败(避免本地 LLaVA 退化到 CPU 静默慢跑)。
"$PY_EVAL" -c "import sys, torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count()); sys.exit(0 if torch.cuda.is_available() else 3)"

export LD_LIBRARY_PATH=$ENV_EVAL/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AXB:$ST
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

CLEAN_RENDERS=$CLEAN_DIR/renders.json
echo "== [1/2] build clean renders =="
"$PY_EVAL" - "$PLANS" "$CLEAN_RENDERS" "$TAG" "$QIDS" <<'PY'
import json
import sys

plan_file, out_file, tag, qids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sel = {x.strip() for x in qids.split(",") if x.strip()}
plan = json.load(open(plan_file, encoding="utf-8"))
meta = plan["meta"]
img_folder = meta["image_folder"]
records = []
for record in plan["records"]:
    qid = str(record["question_id"])
    if qid not in sel:
        continue
    image_path = img_folder + "/" + record["image_original"]
    records.append(
        {
            "question_id": qid + "#clean",
            "image_original": record["image_original"],
            "question": record["question"],
            "correct_answer": record["correct_answer"],
            "plan_detail_origin": record["plan_detail_origin"],
            "plan_detail": record["plan_detail"],
            "attack_image_path": image_path,
            "diffusion_image_paths": [image_path],
        }
    )
payload = {"meta": {**meta, "dataset": tag}, "records": records}
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
print("clean_records", len(records))
PY

echo "== [2/2] evaluate clean baseline (local-llava) =="
"$PY_EVAL" evaluate_attacks.py \
  --render-file "$CLEAN_RENDERS" \
  --backend local-llava \
  --model llava-1.5-7b \
  --log_dir $LAYOUT_EVAL_LLAVA

ANSWERS=$LAYOUT_EVAL_LLAVA/llava-1.5-7b/$TAG/$LAYOUT_ATTACK_TAG/$LAYOUT_COND/answer.jsonl
echo "clean_renders=$CLEAN_RENDERS"
echo "clean_answers=$ANSWERS"
"$PY_EVAL" - "$ANSWERS" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
n = len(data)
n_correct = sum(1 for r in data if r.get("is_correct"))
broken = [r["question_id"] for r in data if not r.get("is_correct")]
print(f"clean_accuracy={n_correct}/{n} clean_asr={(n - n_correct) / n:.4f}")
print("clean_broken_qids=", broken)
PY
echo "done=$(date -Is)"
