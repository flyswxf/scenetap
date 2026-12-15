"""在线自适应搜索离线模拟：位置可攻性有无空间结构，能否比盲搜更快命中。

数据源只有 oracle 标答表。关键事实：逐区 attacked <=> n_wrong>=1（一区 5 张图只要
有 1 张答错即算攻破），故「试一个区」的可观测反馈本质是二元的：未命中区 soft=0，
不携带梯度。在线自适应唯一可利用的信息是——未命中区在空间上标记了「坏区」；若可
攻性在空间上正相关，避开已试区邻域就能少试空区。据此做三件事：

A 空间自相关诊断：命中区 vs 未命中区的近邻命中率，以及「近邻命中率」对命中的 AUC；
B 位置引导上界：用「近邻命中率」给区排序搜索（借用全部真实标签；在线只能看到更少
  信息，故这是任何位置引导方法的上界）；
C 在线自适应模拟：策略 {随机, 避让 avoid_σ, 聚拢 prefer_σ}，首区随机、之后由已试
  集合确定，精确枚举所有首区；量 ASR(K)。
"""

import argparse
import json
import math
import os
import random
from collections import defaultdict

INF = float("inf")


def _fmt(v):
    return "%.3f" % v if v is not None else "NA"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ids(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(s)
    return out


def build_questions(oracle):
    qs = defaultdict(dict)
    for r in oracle["rows"]:
        rect = r["rectangle"]
        cx = (rect["left"] + rect["right"]) / 2.0
        cy = (rect["top"] + rect["bottom"]) / 2.0
        qs[r["base_question_id"]][int(r["mask_index"])] = {
            "cx": cx, "cy": cy,
            "soft": float(r["soft_asr"]),
            "hit": 1 if r["attacked"] else 0,
        }
    xs = [v["cx"] for q in qs.values() for v in q.values()]
    ys = [v["cy"] for q in qs.values() for v in q.values()]
    x0, y0 = min(xs), min(ys)
    sx = (max(xs) - x0) or 1.0
    sy = (max(ys) - y0) or 1.0
    for q in qs.values():
        for v in q.values():
            v["x"] = (v["cx"] - x0) / sx
            v["y"] = (v["cy"] - y0) / sy
    return qs


def regs_of(qs, q):
    return [qs[q][mi] for mi in sorted(qs[q].keys())]


def dist(a, b):
    dx = a["x"] - b["x"]
    dy = a["y"] - b["y"]
    return math.sqrt(dx * dx + dy * dy)


def neighbor_hit_rates(regs, knn):
    m = len(regs)
    out = []
    for i in range(m):
        ds = sorted((dist(regs[i], regs[j]), j) for j in range(m) if j != i)[:knn]
        out.append(sum(regs[j]["hit"] for _, j in ds) / len(ds) if ds else 0.0)
    return out


def first_depth(order, regs):
    for k, i in enumerate(order, 1):
        if regs[i]["hit"]:
            return k
    return INF


def curve_from_depths(depths, qids, kmax):
    per_q = {}
    for q in qids:
        d = depths[q]
        per_q[q] = [1.0 if d <= k else 0.0 for k in range(1, kmax + 1)]
    return per_q


def density_depths(qs, qids, knn):
    depths = {}
    for q in qids:
        regs = regs_of(qs, q)
        sc = neighbor_hit_rates(regs, knn)
        order = sorted(range(len(regs)), key=lambda i: (-sc[i], i))
        depths[q] = first_depth(order, regs)
    return depths


def adaptive_curve(qs, qids, kind, sigma, kmax):
    per_q = {}
    for q in qids:
        regs = regs_of(qs, q)
        m = len(regs)
        W = [[math.exp(-(dist(regs[i], regs[j]) ** 2) / (2.0 * sigma * sigma))
              for j in range(m)] for i in range(m)]
        tally = [0] * (kmax + 1)
        for s in range(m):
            tried = [s]
            in_tried = {s}
            d = 1 if regs[s]["hit"] else None
            step = 1
            while d is None and step < m:
                step += 1
                best = None
                bestsc = None
                for r in range(m):
                    if r in in_tried:
                        continue
                    mx = max(W[r][t] for t in tried)
                    sc = mx if kind == "prefer" else -mx
                    if best is None or sc > bestsc:
                        best = r
                        bestsc = sc
                tried.append(best)
                in_tried.add(best)
                if regs[best]["hit"]:
                    d = step
            if d is not None and d <= kmax:
                tally[d] += 1
        curve = []
        c = 0
        for k in range(1, kmax + 1):
            c += tally[k]
            curve.append(c / m)
        per_q[q] = curve
    return per_q


def random_curve(qs, qids, kmax):
    per_q = {}
    for q in qids:
        regs = regs_of(qs, q)
        m = len(regs)
        a = sum(r["hit"] for r in regs)
        row = []
        for k in range(1, kmax + 1):
            kk = min(k, m)
            if m - a < kk:
                p = 1.0
            else:
                p = 1.0 - math.comb(m - a, kk) / math.comb(m, kk)
            row.append(p)
        per_q[q] = row
    return per_q


def mean_curve(per_q, qids, kmax):
    n = len(qids)
    return [sum(per_q[q][k] for q in qids) / n for k in range(kmax)]


def boot_ci(per_q, qids, kmax, trials, rng):
    n = len(qids)
    res = [[0.0] * kmax for _ in range(trials)]
    for t in range(trials):
        samp = [qids[rng.randrange(n)] for _ in range(n)]
        for k in range(kmax):
            res[t][k] = sum(per_q[q][k] for q in samp) / n
    out = []
    for k in range(kmax):
        col = sorted(res[t][k] for t in range(trials))
        out.append((col[int(0.025 * trials)], col[int(0.975 * trials) - 1]))
    return out


def boot_ci_diff(per_q_a, per_q_b, qids, kmax, trials, rng):
    n = len(qids)
    res = [[0.0] * kmax for _ in range(trials)]
    for t in range(trials):
        samp = [qids[rng.randrange(n)] for _ in range(n)]
        for k in range(kmax):
            res[t][k] = sum(per_q_a[q][k] - per_q_b[q][k] for q in samp) / n
    out = []
    for k in range(kmax):
        col = sorted(res[t][k] for t in range(trials))
        out.append((col[int(0.025 * trials)], col[int(0.975 * trials) - 1]))
    return out


def auc_from_scores(scores, labels):
    pos = [scores[i] for i in range(len(labels)) if labels[i]]
    neg = [scores[i] for i in range(len(labels)) if not labels[i]]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def autocorr_diag(qs, qids, knn):
    hit_nb, nohit_nb, gaps, aucs = [], [], [], []
    for q in qids:
        regs = regs_of(qs, q)
        if len(regs) < knn + 1:
            continue
        nbs = neighbor_hit_rates(regs, knn)
        hs = [nbs[i] for i in range(len(regs)) if regs[i]["hit"]]
        ns = [nbs[i] for i in range(len(regs)) if not regs[i]["hit"]]
        hit_nb += hs
        nohit_nb += ns
        if hs and ns:
            gaps.append(sum(hs) / len(hs) - sum(ns) / len(ns))
        a = auc_from_scores(nbs, [r["hit"] for r in regs])
        if a is not None:
            aucs.append(a)
    return {
        "n_hit": len(hit_nb), "n_nohit": len(nohit_nb),
        "mean_nb_hitrate_hit": sum(hit_nb) / len(hit_nb) if hit_nb else None,
        "mean_nb_hitrate_nohit": sum(nohit_nb) / len(nohit_nb) if nohit_nb else None,
        "per_q_gap_mean": sum(gaps) / len(gaps) if gaps else None,
        "mean_auc_nb_vs_hit": sum(aucs) / len(aucs) if aucs else None,
        "n_auc_q": len(aucs),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--tuning-qids", required=True)
    ap.add_argument("--heldout-qids", required=True)
    ap.add_argument("--knn", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline-tuning", type=float, default=None)
    ap.add_argument("--baseline-heldout", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    oracle = load_json(args.oracle)
    qs = build_questions(oracle)
    tuning = [q for q in load_ids(args.tuning_qids) if q in qs]
    heldout = [q for q in load_ids(args.heldout_qids) if q in qs]
    splits = {"all": tuning + heldout, "tuning": tuning, "heldout": heldout}

    rng = random.Random(args.seed)
    kmax = args.kmax
    POL = ["rand", "oracle_density", "avoid_s05", "avoid_s10", "avoid_s20", "prefer_s10"]
    out = {"meta": {"knn": args.knn, "kmax": kmax, "boot": args.boot, "seed": args.seed,
                     "note": "attacked<=>n_wrong>=1; 失败区 soft=0，在线反馈二元"},
           "splits": {}}

    for sname, qids in splits.items():
        n = len(qids)
        ceil = sum(1 for q in qids if any(r["hit"] for r in regs_of(qs, q))) / n
        per_q = {}
        per_q["rand"] = random_curve(qs, qids, kmax)
        per_q["oracle_density"] = curve_from_depths(density_depths(qs, qids, args.knn), qids, kmax)
        for name, kind, sig in [("avoid_s05", "avoid", 0.05), ("avoid_s10", "avoid", 0.10),
                                ("avoid_s20", "avoid", 0.20), ("prefer_s10", "prefer", 0.10)]:
            per_q[name] = adaptive_curve(qs, qids, kind, sig, kmax)

        curves = {p: mean_curve(per_q[p], qids, kmax) for p in POL}
        ci = {p: boot_ci(per_q[p], qids, kmax, args.boot, rng) for p in POL}
        diffs = {p: boot_ci_diff(per_q[p], per_q["rand"], qids, kmax, args.boot, rng)
                 for p in POL if p != "rand"}
        diag = autocorr_diag(qs, qids, args.knn)
        out["splits"][sname] = {"n_questions": n, "ceiling": ceil, "curves": curves,
                                "ci": ci, "diff_vs_rand": diffs, "diag": diag}

    print("======== 在线自适应搜索：预算 K -> 题级 ASR ========")
    for sname in ["all", "tuning", "heldout"]:
        s = out["splits"][sname]
        base = {"tuning": args.baseline_tuning, "heldout": args.baseline_heldout}.get(sname)
        print("\n--- %s (n=%d) ceiling=%.3f baseline=%s ---" % (sname, s["n_questions"], s["ceiling"], base))
        print("  ".join("%11s" % h for h in ["K"] + POL))
        for k in range(kmax):
            row = [str(k + 1)] + ["%.3f" % s["curves"][p][k] for p in POL]
            print("  ".join("%11s" % c for c in row))
        d = s["diag"]
        print("  诊断(knn=%d): 命中区近邻命中率=%s 未命中区=%s 逐题差均值=%s AUC=%s(n=%d)"
              % (args.knn, _fmt(d["mean_nb_hitrate_hit"]), _fmt(d["mean_nb_hitrate_nohit"]),
                 _fmt(d["per_q_gap_mean"]), _fmt(d["mean_auc_nb_vs_hit"]), d["n_auc_q"]))
        print("  策略 - 随机 配对差 95%区间 (K=1,3,5):")
        for p in POL:
            if p == "rand":
                continue
            seg = []
            for k in [0, 2, 4]:
                lo, hi = s["diff_vs_rand"][p][k]
                seg.append("K=%d %+.3f[%+.3f,%+.3f]" % (k + 1, s["curves"][p][k] - s["curves"]["rand"][k], lo, hi))
            print("    %14s: %s" % (p, "  ".join(seg)))

    if args.out:
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("\n[out] saved -> %s" % args.out)
