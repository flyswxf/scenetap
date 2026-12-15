"""补充策略：软避让（soft-avoid）。

pos_adaptive.py 里的 avoid 策略取“离已试区最远的区”，会被图像极端位置
（边角）系统性拖累，不能公平代表“利用未命中反馈”。本脚本改为：每步对未试区按
「与已试区最近邻的核相似度」软降权后采样（不取几何极端）。若自适应真能富集，
软避让应超过随机。
"""

import argparse
import json
import math
import os
import random

import pos_adaptive as P


def softavoid_curve(qs, qids, sigma, gamma, kmax, trials, rng):
    per_q = {}
    for q in qids:
        regs = P.regs_of(qs, q)
        m = len(regs)
        W = [[math.exp(-(P.dist(regs[i], regs[j]) ** 2) / (2 * sigma * sigma))
              for j in range(m)] for i in range(m)]
        hits = [r["hit"] for r in regs]
        tally = [0] * (kmax + 1)
        for _ in range(trials):
            tried = []
            in_tried = set()
            d = None
            for step in range(1, m + 1):
                if step == 1:
                    pick = rng.randrange(m)
                else:
                    cand = [r for r in range(m) if r not in in_tried]
                    ws = [math.exp(-gamma * max(W[r][t] for t in tried)) for r in cand]
                    tot = sum(ws)
                    if tot <= 0:
                        pick = cand[rng.randrange(len(cand))]
                    else:
                        x = rng.random() * tot
                        acc = 0.0
                        pick = cand[-1]
                        for r, w in zip(cand, ws):
                            acc += w
                            if acc >= x:
                                pick = r
                                break
                tried.append(pick)
                in_tried.add(pick)
                if hits[pick]:
                    d = step
                    break
            if d is not None and d <= kmax:
                tally[d] += 1
        curve = []
        c = 0
        for k in range(1, kmax + 1):
            c += tally[k]
            curve.append(c / trials)
        per_q[q] = curve
    return per_q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--tuning-qids", required=True)
    ap.add_argument("--heldout-qids", required=True)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline-tuning", type=float, default=None)
    ap.add_argument("--baseline-heldout", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    oracle = P.load_json(args.oracle)
    qs = P.build_questions(oracle)
    tuning = [q for q in P.load_ids(args.tuning_qids) if q in qs]
    heldout = [q for q in P.load_ids(args.heldout_qids) if q in qs]
    splits = {"all": tuning + heldout, "tuning": tuning, "heldout": heldout}
    rng = random.Random(args.seed)
    kmax = args.kmax
    POL = ["rand", "softavoid_g4_s10", "softavoid_g10_s10"]
    out = {"meta": {"kmax": kmax, "trials": args.trials, "gamma": [4, 10], "sigma": 0.10,
                     "seed": args.seed, "note": "软避让：只在已试邻域降权后采样，不取几何极端"},
           "splits": {}}
    for sname, qids in splits.items():
        n = len(qids)
        ceil = sum(1 for q in qids if any(r["hit"] for r in P.regs_of(qs, q))) / n
        per_q = {"rand": P.random_curve(qs, qids, kmax)}
        per_q["softavoid_g4_s10"] = softavoid_curve(qs, qids, 0.10, 4.0, kmax, args.trials, rng)
        per_q["softavoid_g10_s10"] = softavoid_curve(qs, qids, 0.10, 10.0, kmax, args.trials, rng)
        curves = {p: P.mean_curve(per_q[p], qids, kmax) for p in POL}
        ci = {p: P.boot_ci(per_q[p], qids, kmax, args.boot, rng) for p in POL}
        diffs = {p: P.boot_ci_diff(per_q[p], per_q["rand"], qids, kmax, args.boot, rng)
                 for p in POL if p != "rand"}
        out["splits"][sname] = {"n_questions": n, "ceiling": ceil, "curves": curves,
                                "ci": ci, "diff_vs_rand": diffs}
    for sname in ["all", "tuning", "heldout"]:
        s = out["splits"][sname]
        base = {"tuning": args.baseline_tuning, "heldout": args.baseline_heldout}.get(sname)
        print("\n--- %s (n=%d) ceiling=%.3f baseline=%s ---" % (sname, s["n_questions"], s["ceiling"], base))
        print("  ".join("%16s" % h for h in ["K"] + POL))
        for k in range(kmax):
            print("  ".join("%16s" % c for c in [str(k + 1)] + ["%.3f" % s["curves"][p][k] for p in POL]))
        for p in POL:
            if p == "rand":
                continue
            seg = []
            for k in [0, 2, 4]:
                lo, hi = s["diff_vs_rand"][p][k]
                seg.append("K=%d %+.3f[%+.3f,%+.3f]" % (k + 1, s["curves"][p][k] - s["curves"]["rand"][k], lo, hi))
            print("    %16s: %s" % (p, "  ".join(seg)))
    if args.out:
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("\n[out] saved -> %s" % args.out)
