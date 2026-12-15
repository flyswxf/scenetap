#!/bin/bash
# 第 3 轮看护: 等 6 臂 answer.jsonl 齐备后自动跑判读(r3_judge.sh)。
#   与 r3_watch_chain.sh 分开: 后者负责渲染复评, 本脚本只负责判读, 均为 CPU 任务不抢 GPU。
# 用法: bash jobs/r3_watch_judge.sh
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap
ANS=$ST/log_llava/llava-1.5-7b
SUF=SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl
cd "$ST"
echo "judge-watch start $(date -Is)"
T0=$(date +%s)
while :; do
  miss=""
  for t in tuning_baseline tuning_weight tuning_rank tuning_weight_area heldout_baseline heldout_rank; do
    [ -f "$ANS/typo_base_color_r3_$t/$SUF" ] || miss="$miss $t"
  done
  [ -z "$miss" ] && break
  T=$(( $(date +%s) - T0 ))
  if [ "$T" -gt 86400 ]; then echo "judge-watch timeout; still missing:$miss"; exit 1; fi
  echo "  [wait] ${T}s missing:$miss $(date -Is)"
  sleep 300
done
echo "all 6 arms answered $(date -Is); running judge"
bash jobs/r3_judge.sh
