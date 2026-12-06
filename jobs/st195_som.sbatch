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
  --question-file ./tables/typo_base/color_r0_questions.json \
  --dataset typo_base_color_v195 \
  --slider 3 \
  --filter 12 \
  --seed 42 \
  --log_dir ./som_images

echo "done=$(date -Is)"
