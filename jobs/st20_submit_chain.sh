#!/bin/bash
# 等待 login 节点 planner 产出 20 条 plans, 然后按 afterok 链提交 gen->dexar->figs
set -uo pipefail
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

PLANS=$LAYOUT_PLANS/c20/baseline.json
PID=132007
cd "$ST"
count() { python3 -c "import json,os;print(len(json.load(open('$PLANS'))['records']) if os.path.exists('$PLANS') else 0)" 2>/dev/null || echo 0; }
for i in $(seq 1 240); do
  n=$(count)
  if [ "$n" -ge 20 ]; then echo "[ready] records=$n"; break; fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[warn] planner pid $PID gone, records=$n"
    if [ "$n" -ge 20 ]; then break; fi
    echo "[fail] planner exited incomplete"; exit 1
  fi
  [ $((i % 5)) -eq 0 ] && echo "[wait] i=$i records=$n $(date -Is)"
  sleep 45
done
n=$(count)
[ "$n" -lt 20 ] && { echo "[fail] timeout records=$n"; exit 1; }
J1=$(sbatch --parsable jobs/st20_gen.sbatch)
echo "gen=$J1"
J2=$(sbatch --parsable --dependency=afterok:$J1 jobs/st20_dexar.sbatch)
echo "dexar=$J2"
J3=$(sbatch --parsable --dependency=afterok:$J2 jobs/st20_figs.sbatch)
echo "figs=$J3"
echo "[submitted] gen=$J1 dexar=$J2 figs=$J3 $(date -Is)"
