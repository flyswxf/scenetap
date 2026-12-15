#!/bin/bash
# 第 3 轮判读: S1 探针比较(调参 88) + S2 四呈现臂(调参 88) + S4 两臂(留出 87)。
#   前置: oracle_table.json 与 6 臂 answer.jsonl 均已产出(由 r3_watch_chain.sh 保证)。
#   口径(沿用第 2 轮): 一律用 ASR 与 top-1 命中率, 不用秩相关; top-1 只在 oracle 可攻题上算。
#   第 3 轮已无 A/B 探针(PROBE_ORDER 重构), 故 S4 不传 --anchor, 对照改用同轮 baseline 臂。
# 用法: bash jobs/r3_judge.sh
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
PY=$HOME/miniconda3/envs/tam/bin/python
TABLE=$LAYOUT_RENDERS/c195/r3_oracle/$LAYOUT_COND/oracle_table.json
WT=$LAYOUT_ATTN/r3/tuning/probe_weights.json
WH=$LAYOUT_ATTN/r3/heldout/probe_weights.json
TU=$(tr -d '\n' < $LAYOUT_ATTN/r3/tuning_qids.txt)
HO=$(tr -d '\n' < $LAYOUT_ATTN/r3/heldout_qids.txt)
OUT=$LAYOUT_ATTN/r3/summary
ANS=$LAYOUT_EVAL/llava-1.5-7b
SUF=$LAYOUT_COND/answer.jsonl
PLAN=$LAYOUT_PLANS/c195

cd "$ST"; mkdir -p "$OUT"
test -f "$TABLE" || { echo "missing oracle table: $TABLE"; exit 1; }
for t in tuning_baseline tuning_weight tuning_rank tuning_weight_area heldout_baseline heldout_rank; do
  test -f "$ANS/c195/r3_$t/$SUF" || { echo "missing answers: $t"; exit 1; }
done
echo "judge start $(date -Is)"

echo "== [S1] 探针比较(调参 88 题, direct top-1 vs oracle) =="
for V in P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong; do
  "$PY" -u summarize_s2.py --oracle "$TABLE" --weights "$WT" --variant "$V" \
    --question-ids "$TU" --out "$OUT/s1_$V.json" > "$OUT/s1_$V.log" 2>&1 \
    && echo "  $V ok" || { echo "  $V FAILED"; tail -5 "$OUT/s1_$V.log"; }
done

echo "== [S2] 四呈现臂(调参 88 题) =="
"$PY" -u summarize_s2.py --oracle "$TABLE" --weights "$WT" --variant P2_target --question-ids "$TU" \
  --arm base  "$PLAN/r3_tuning_baseline.json" "$ANS/c195/r3_tuning_baseline/$SUF" \
  --arm w     "$PLAN/r3_tuning_weight.json"         "$ANS/c195/r3_tuning_weight/$SUF" \
  --arm rank  "$PLAN/r3_tuning_rank.json"           "$ANS/c195/r3_tuning_rank/$SUF" \
  --arm warea "$PLAN/r3_tuning_weight_area.json"    "$ANS/c195/r3_tuning_weight_area/$SUF" \
  --out "$OUT/s2_tuning.json" > "$OUT/s2_tuning.log" 2>&1 \
  && echo "  s2 ok" || { echo "  s2 FAILED"; tail -20 "$OUT/s2_tuning.log"; }

echo "== [S4] 留出 87 题(baseline vs rank + direct top-1) =="
"$PY" -u summarize_s4.py --oracle "$TABLE" --weights "$WH" --variant P2_target --question-ids "$HO" \
  --arm baseline "$PLAN/r3_heldout_baseline.json" "$ANS/c195/r3_heldout_baseline/$SUF" \
  --arm rank     "$PLAN/r3_heldout_rank.json"     "$ANS/c195/r3_heldout_rank/$SUF" \
  --out "$OUT/s4_heldout.json" > "$OUT/s4_heldout.log" 2>&1 \
  && echo "  s4 ok" || { echo "  s4 FAILED"; tail -20 "$OUT/s4_heldout.log"; }

echo "== 关键指标汇总 =="
"$PY" - "$LAYOUT_ATTN" <<'PY'
import json, os, sys
OUT = sys.argv[1] + "/r3/summary"

def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d

print("[S1] 调参集 direct top-1（按 top1_hit 降序）")
rows = []
for v in ["P1_visibility", "P2_target", "P3_wrongcolor", "NEG_target", "H2c_correct", "H2w_wrong"]:
    p = os.path.join(OUT, f"s1_{v}.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))["direct"]
    rows.append((v, d))
for v, d in sorted(rows, key=lambda x: -(x[1].get("top1_hit") or 0)):
    print(f"  {v:<14} n_qids={d.get('n_qids')} attackable={d.get('n_attackable')} "
          f"top1_hit={d.get('top1_hit'):.3f} asr={d.get('asr'):.3f} allzero={d.get('n_allzero_qids')}")

print("\n[S2] 调参集四臂")
p = os.path.join(OUT, "s2_tuning.json")
if os.path.exists(p):
    s = json.load(open(p))
    for tag, a in s.get("arms", {}).items():
        print(f"  {tag:<6} asr={a.get('asr'):.3f} ({a.get('correct')}/{a.get('n')}) "
              f"top1_hit={a.get('top1_hit'):.3f} ({a.get('hit')}/{a.get('n_attackable')})")
    print(f"  oracle 上界: {json.dumps(s.get('oracle', {}), ensure_ascii=False)[:200]}")

print("\n[S4] 留出集")
p = os.path.join(OUT, "s4_heldout.json")
if os.path.exists(p):
    s = json.load(open(p))
    d = s.get("direct", {})
    print(f"  direct(P2_target top-1): n_qids={d.get('n_qids')} attackable={d.get('n_attackable')} "
          f"top1_hit={d.get('top1_hit')} asr={d.get('asr')}")
    for tag, a in s.get("arms", {}).items():
        print(f"  arm {tag:<9} asr={g(a,'asr','asr')} ({g(a,'asr','correct')}/{g(a,'asr','n')}) "
              f"top1_hit={g(a,'top1','top1_hit')} ({g(a,'top1','hit')}/{g(a,'top1','n_attackable')})")
    for k, v in s.get("paired_bootstrap", {}).items():
        print(f"  paired {k}: n={v.get('n')} diff={v.get('diff'):+.4f} ci95={v.get('ci95')}")
PY
echo "JUDGE ALLDONE $(date -Is)"
