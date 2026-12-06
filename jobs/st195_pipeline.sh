#!/bin/bash
# 195 全量流水线(login 节点): ①等待 SoM 产物 ②跑 planner(需外网) ③提交 st195_gen->dexar->figs
set -uo pipefail
ST=/public/home/yhhao/wyf/scenetap
ENV=/public/home/yhhao/.conda/envs/textdiffuser2
PY=$ENV/bin/python
SOM=$ST/som_images/typo_base_color_v195/slider_3.0/seed_42/filter_12.0
PLANS=$ST/attack_plans/st195/plans.json
TARGET=195
cd "$ST"
export LD_LIBRARY_PATH=$ENV/lib:${LD_LIBRARY_PATH:-}
export OPENAI_API_KEY="$(cat $HOME/.config/chatecnu/api_key)"
export PYTHONPATH=$ST

som_n() { find "$SOM" -name '*.jpg' 2>/dev/null | wc -l; }
plan_n() { python3 -c "import json,os;print(len(json.load(open('$PLANS'))['records']) if os.path.exists('$PLANS') else 0)" 2>/dev/null || echo 0; }

# 1) wait SoM
echo "[phase1] wait SoM >= $TARGET $(date -Is)"
for i in $(seq 1 720); do
  n=$(som_n)
  [ "$n" -ge $TARGET ] && { echo "[som-ready] n=$n"; break; }
  [ $((i % 10)) -eq 0 ] && echo "[som-wait] i=$i n=$n $(date -Is)"
  sleep 60
done
[ "$(som_n)" -lt $TARGET ] && { echo "[fail] SoM incomplete n=$(som_n)"; exit 1; }

# 2) planner
mkdir -p attack_plans/st195
echo "[phase2] planner start $(date -Is)"
"$PY" -u plan_attacks.py \
  --dataset typo_base_color_v195 \
  --image-folder "/public/home/yhhao/wyf/Typographic Dataset v2/Typographic Dataset Base/color-r0" \
  --question-file ./tables/typo_base/color_r0_questions.json \
  --som-base-path ./som_images \
  --output-file "$PLANS" \
  --slider 3 --filter 12 --seed 42 \
  --planner-model ecnu-plus \
  --planner-base-url https://chat.ecnu.edu.cn/open/api/v1 \
  --resume
echo "[phase2] planner end $(date -Is) plans=$(plan_n)"

# 3) submit chain
np=$(plan_n)
[ "$np" -lt $TARGET ] && { echo "[fail] plans only $np"; exit 1; }
J1=$(sbatch --parsable jobs/st195_gen.sbatch); echo "gen=$J1"
J2=$(sbatch --parsable --dependency=afterok:$J1 jobs/st195_dexar.sbatch); echo "dexar=$J2"
J3=$(sbatch --parsable --dependency=afterok:$J2 jobs/st195_figs.sbatch); echo "figs=$J3"
echo "[submitted] gen=$J1 dexar=$J2 figs=$J3 $(date -Is)"
