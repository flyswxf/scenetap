#!/bin/bash
# 第 4 轮看护: 等 3 个 planner 臂计划齐备(各 88 条), 再自动接上渲染复评。
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap
PLANDIR=$ST/attack_plans/c195
cd "$ST"
echo "watch start $(date -Is); waiting for planners to finish"
T0=$(date +%s)
while pgrep -f 'plan_attacks_weighted.py|r4_plan_stage2.py' >/dev/null 2>&1; do
  sleep 60
  T=$(( $(date +%s) - T0 ))
  if [ "$T" -gt 21600 ]; then echo "watch timeout after ${T}s"; exit 1; fi
done
echo "planners stopped $(date -Is); verifying plan counts"
python3 - <<'PY'
import json, sys
exp = {
  "r4_tuning_fused_rank.json": 88,
  "r4_tuning_multi_signal.json": 88,
  "r4_tuning_constrain_topk.json": 88,
}
base = "/mnt/data/wangyufei/scenetap/attack_plans/c195/"
bad = []
for f, n in exp.items():
    try:
        d = json.load(open(base + f))
        r = d["records"] if isinstance(d, dict) else d
        print(f"  {f}: {len(r)}/{n}")
        if len(r) < n:
            bad.append(f"{f}({len(r)}<{n})")
    except Exception as e:
        print(f"  {f}: ERROR {e}")
        bad.append(f"{f}(missing)")
sys.exit(1 if bad else 0)
PY
RC=$?
if [ "$RC" -ne 0 ]; then echo "ABORT: incomplete plans, render not started"; exit 2; fi
echo "all plans complete $(date -Is); launching render+eval"
bash jobs/r4_render_eval_local.sh
echo "watch ALLDONE $(date -Is)"
