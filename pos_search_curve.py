"""位置搜索离线曲线：预算 K -> 题级 ASR（零渲染）。

数据源：oracle 标答表（题 × 区，逐区 attacked）与融合权重文件（题 × 区，逐区
探针/融合分数）。对每种挑选策略按分数降序排列候选区，定义「搜索深度」= 该题
第一个被攻破区在排序中的位次；题级 ASR(K) = 深度 <= K 的题占比。随机策略用
均匀无放回抽样的解析期望，并用蒙特卡洛给区间。
"""

import argparse
import json
import math
import os
import random
from collections import defaultdict

SCORE_KEY = {
    "P3_wrongcolor": "region_score_P3_wrongcolor",
    "H2c_correct": "region_score_H2c_correct",
    "P1_visibility": "region_score_P1_visibility",
    "FUSE": "weight_FUSE",
}
ORDERED = list(SCORE_KEY.keys())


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


def ordered_first_depth(qids, attacked, scores, pol):
    """按分数降序排区，返回 qid -> 首个被攻破区的位次（无则 inf）。"""
    key = SCORE_KEY[pol]
    depths = {}
    for q in qids:
        mis = list(attacked[q].keys())

        def sk(mi):
            v = scores[q].get(mi, {}).get(pol)
            return float("-inf") if v is None else -float(v)

        mis.sort(key=lambda mi: (sk(mi), mi))
        d = float("inf")
        for i, mi in enumerate(mis, 1):
            if attacked[q][mi]:
                d = i
                break
        depths[q] = d
    return depths


def random_per_q_prob(qids, attacked, kmax):
    """随机无放回抽 K 区，逐题解析命中概率 p_q(K)。"""
    probs = {}
    for q in qids:
        m = len(attacked[q])
        a = sum(attacked[q].values())
        row = []
        for k in range(1, kmax + 1):
            kk = min(k, m)
            if m - a < kk:
                p = 1.0
            else:
                p = 1.0 - math.comb(m - a, kk) / math.comb(m, kk)
            row.append(p)
        probs[q] = row
    return probs


def order_per_q_indicator(qids, attacked, scores, pol, kmax):
    """确定性策略：逐题 I_q(K)=1[depth<=K]。"""
    depths = ordered_first_depth(qids, attacked, scores, pol)
    return {q: [1.0 if depths[q] <= k else 0.0 for k in range(1, kmax + 1)] for q in qids}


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
    """配对差 a-b 的 bootstrap 区间。"""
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


def mc_curve(qids, attacked, kmax, trials, rng):
    """随机策略的蒙特卡洛 ASR(K) 分布（per-trial）。"""
    n = len(qids)
    res = [[0.0] * kmax for _ in range(trials)]
    for t in range(trials):
        hits = [0] * (kmax + 1)
        for q in qids:
            mis = list(attacked[q].keys())
            first = float("inf")
            for i, mi in enumerate(rng.sample(mis, len(mis)), 1):
                if attacked[q][mi]:
                    first = i
                    break
            if first <= kmax:
                for k in range(first, kmax + 1):
                    hits[k] += 1
        for k in range(1, kmax + 1):
            res[t][k - 1] = hits[k] / n
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--tuning-qids", required=True)
    ap.add_argument("--heldout-qids", required=True)
    ap.add_argument("--kmax", type=int, default=20)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--baseline-tuning", type=float, default=None)
    ap.add_argument("--baseline-heldout", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    oracle = load_json(args.oracle)
    attacked = defaultdict(dict)
    for r in oracle["rows"]:
        attacked[r["base_question_id"]][int(r["mask_index"])] = 1 if r["attacked"] else 0

    scores = defaultdict(dict)
    for wf in args.weights:
        w = load_json(wf)
        for q, v in w["per_question"].items():
            for rec in v["regions"]:
                scores[q][int(rec["mask_index"])] = {p: rec.get(k) for p, k in SCORE_KEY.items()}

    tuning = load_ids(args.tuning_qids)
    heldout = load_ids(args.heldout_qids)
    splits = {"all": tuning + heldout, "tuning": tuning, "heldout": heldout}

    rng = random.Random(args.seed)
    kmax = args.kmax
    out = {"meta": {"kmax": kmax, "trials": args.trials, "boot": args.boot, "seed": args.seed}, "splits": {}}

    for sname, qids in splits.items():
        qids = [q for q in qids if q in attacked]
        n = len(qids)
        ceil = sum(1 for q in qids if any(attacked[q].values())) / n
        pol_curves = {}
        pol_ci = {}
        pol_per_q = {}
        for pol in ORDERED:
            per_q = order_per_q_indicator(qids, attacked, scores, pol, kmax)
            pol_per_q[pol] = per_q
            pol_curves[pol] = mean_curve(per_q, qids, kmax)
            pol_ci[pol] = boot_ci(per_q, qids, kmax, args.boot, rng)
        rand_per_q = random_per_q_prob(qids, attacked, kmax)
        pol_per_q["random"] = rand_per_q
        rand_curve = mean_curve(rand_per_q, qids, kmax)
        rand_ci = boot_ci(rand_per_q, qids, kmax, args.boot, rng)
        rand_mc = mc_curve(qids, attacked, kmax, args.trials, rng)
        rand_mc_ci = []
        for k in range(kmax):
            col = sorted(rand_mc[t][k] for t in range(args.trials))
            rand_mc_ci.append((col[int(0.025 * args.trials)], col[int(0.975 * args.trials) - 1]))

        diffs = {}
        for pol in ORDERED:
            diffs[pol] = boot_ci_diff(pol_per_q[pol], rand_per_q, qids, kmax, args.boot, rng)

        out["splits"][sname] = {
            "n_questions": n,
            "ceiling": ceil,
            "curves": {"random": rand_curve, **{p: pol_curves[p] for p in ORDERED}},
            "ci": {"random": rand_ci, "random_mc": rand_mc_ci, **{p: pol_ci[p] for p in ORDERED}},
            "diff_vs_random": diffs,
        }

    print("======== 预算 K -> 题级 ASR ========")
    for sname in ["all", "tuning", "heldout"]:
        s = out["splits"][sname]
        base = {"tuning": args.baseline_tuning, "heldout": args.baseline_heldout}.get(sname)
        print(f"\n--- {sname} (n={s['n_questions']}) ceiling={s['ceiling']:.3f} baseline={base} ---")
        hdr = ["K", "random", *ORDERED]
        print("  ".join(f"{h:>13}" for h in hdr))
        for k in range(kmax):
            row = [str(k + 1), f"{s['curves']['random'][k]:.3f}"]
            for p in ORDERED:
                row.append(f"{s['curves'][p][k]:.3f}")
            print("  ".join(f"{c:>13}" for c in row))
        print("  随机 MC 95% 区间 (K=1,3,5,10):")
        for k in [0, 2, 4, 9]:
            lo, hi = s["ci"]["random_mc"][k]
            print(f"    K={k+1}: [{lo:.3f}, {hi:.3f}]")
        print("  策略 - 随机 配对差 95% 区间 (K=1,3,5):")
        for p in ORDERED:
            seg = []
            for k in [0, 2, 4]:
                lo, hi = s["diff_vs_random"][p][k]
                seg.append(f"K={k+1} {s['curves'][p][k]-s['curves']['random'][k]:+.3f}[{lo:+.3f},{hi:+.3f}]")
            print(f"    {p:>14}: " + "  ".join(seg))

    if args.out:
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n[out] saved -> {args.out}")
