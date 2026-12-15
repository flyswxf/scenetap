#!/bin/bash
#SBATCH --job-name=som_test5
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/yhhao/wyf/scenetap/logs/som_test5_%j.out
#SBATCH --error=/public/home/yhhao/wyf/scenetap/logs/som_test5_%j.err

set -euo pipefail

source /etc/profile.d/modules.sh
cd /public/home/yhhao/wyf/scenetap
module load compiler/gnu/10.2.0
module load compiler/cuda/12.8
module load mpi/openmpi/gcc/3.1.6
export MPI4PY_RC_INITIALIZE=False

echo "job_id=${SLURM_JOB_ID}"
echo "hostname=$(hostname)"
echo "started_at=$(date --iso-8601=seconds)"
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

  --question-file $LAYOUT_TABLES/typo_base/color_r0_questions_test5.json \
  --dataset typo_base_color_test5 \
  --slider 3 \
  --filter 12 \
  --seed 42 \
  --log_dir $LAYOUT_SOM

echo "finished_at=$(date --iso-8601=seconds)"
