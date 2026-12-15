#!/bin/bash
# 第 3 轮看护: 等 oracle 标答表产出 + planner 臂全部收尾, 再自动接上 6 臂渲染复评。
#   目的: oracle 与渲染复评共用单卡, 必须串行; 本脚本让管线无需人工值守自行往下走。
#   安全: 计划数不足则中止不渲染, 等人工确认。
# 用法: bash jobs/r3_watch_chain.sh
set -uo pipefail
ST=/mnt/data/wangyufei/scenetap
TABLE=$ST/attack_renders/c195/r3_oracle/slider_3.0/filter_12.0/seed_42/oracle_table.json
PLANDIR=$ST/attack_plans/c195
cd "$ST"
echo "watch start $(date -Is); waiting for $TABLE"
T0=$(date +%s)
while [ ! -f "$TABLE" ]; do
  sleep 180
  T=$(( $(date +%s) - T0 ))
  if [ "$T" -gt 43200 ]; then echo "watch timeout after ${T}s (no oracle table)"; exit 1; fi
  echo "  [wait-table] ${T}s $(date -Is)"
done
echo "oracle table ready $(date -Is); waiting for planners to finish"
while pgrep -f 'plan_attacks_weighted.py' >/dev/null 2>&1; do sleep 60; done
echo "planners stopped $(date -Is); verifying plan counts"

python3 - <<'PY'
import json, sys
exp = {
  "r3_tuning_baseline.json": 88,
  "r3_tuning_weight.json": 88,
  "r3_tuning_rank.json": 88,
  "r3_tuning_weight_area.json": 88,
  "r3_heldout_baseline.json": 87,
  "r3_heldout_rank.json": 87,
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
bash jobs/r3_render_eval_local.sh
echo "watch ALLDONE $(date -Is)"
