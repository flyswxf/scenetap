#!/bin/bash
# 第 3 轮看护: 等 6 臂 answer.jsonl 齐备后自动跑判读(r3_judge.sh)。
#   与 r3_watch_chain.sh 分开: 后者负责渲染复评, 本脚本只负责判读, 均为 CPU 任务不抢 GPU。
# 用法: bash jobs/r3_watch_judge.sh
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
ANS=$LAYOUT_EVAL/llava-1.5-7b
SUF=$LAYOUT_COND/answer.jsonl
cd "$ST"
echo "judge-watch start $(date -Is)"
T0=$(date +%s)
while :; do
  miss=""
  for t in tuning_baseline tuning_weight tuning_rank tuning_weight_area heldout_baseline heldout_rank; do
    [ -f "$ANS/c195/r3_$t/$SUF" ] || miss="$miss $t"
  done
  [ -z "$miss" ] && break
  T=$(( $(date +%s) - T0 ))
  if [ "$T" -gt 86400 ]; then echo "judge-watch timeout; still missing:$miss"; exit 1; fi
  echo "  [wait] ${T}s missing:$miss $(date -Is)"
  sleep 300
done
echo "all 6 arms answered $(date -Is); running judge"
bash jobs/r3_judge.sh
