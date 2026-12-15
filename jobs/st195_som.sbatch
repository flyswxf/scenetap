#!/bin/bash
#SBATCH --job-name=st195_som
#SBATCH --partition=gray_gpu
#SBATCH --account=yhhao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/st195_som_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/st195_som_%j.err

# Stage 1/4: SoM 分割（全量 color-r0 195 题，dataset=typo_base_color_v195）
source /etc/profile.d/modules.sh
set -euo pipefail
cd /public/home/yhhao/wyf/scenetap
module load compiler/gnu/10.2.0
module load compiler/cuda/12.8
module load mpi/openmpi/gcc/3.1.6
export MPI4PY_RC_INITIALIZE=False

echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

/public/software/apps/miniconda3/bin/conda run --no-capture-output -n SoM \
  python save_som_images.py \
  --image-folder "/public/home/yhhao/wyf/Typographic Dataset v2/Typographic Dataset Base/color-r0" \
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

  --question-file $LAYOUT_TABLES/typo_base/color_r0_questions.json \
  --dataset typo_base_color_v195 \
  --slider 3 \
  --filter 12 \
  --seed 42 \
  --log_dir $LAYOUT_SOM

echo "done=$(date -Is)"
