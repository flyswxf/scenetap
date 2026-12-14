#!/bin/bash
# 扩展轮流水线(login 节点): 把「干净图 DEX-AR 筛选 -> 非退化题全分区 oracle(渲染+LLaVA 复评)
# -> BakLLaVA victim 复评 -> 合并判读」用 afterok 串成依赖链, 提交后无人值守。
# 用法: bash jobs/ext_pipeline.sh
set -uo pipefail
ST=/public/home/yhhao/wyf/scenetap
cd "$ST"
mkdir -p logs

J1=$(sbatch --parsable jobs/ext_screen.sbatch)
echo "screen=$J1"
J2=$(sbatch --parsable --dependency=afterok:$J1 jobs/ext_oracle.sbatch)
echo "oracle=$J2"
J3=$(sbatch --parsable --dependency=afterok:$J2 jobs/ext_oracle_victim.sbatch llava-hf/bakLlava-v1-hf bakllava-v1)
echo "victim=$J3"
J4=$(sbatch --parsable --dependency=afterok:$J2:$J3 jobs/ext_analyze.sbatch)
echo "analyze=$J4"
echo "[submitted] screen=$J1 oracle=$J2 victim=$J3 analyze=$J4 $(date -Is)"
