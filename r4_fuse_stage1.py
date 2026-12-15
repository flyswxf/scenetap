"""第 4 轮阶段 1：离线比较「多探针融合信号」与各单探针的区域排序质量。

只读调参集已有的探针权重（``region_score_*``/``weight_*``）与 oracle 标答表，不渲染、
不调模型。

预注册主配方：等权、题内 z-score、融合 ``P3_wrongcolor + H2c_correct + P1_visibility``；
各探针仅在「本题该探针有正区分钟」时参与。另做算子（均值/秩均/最大）× 子集的探索性
消融，只作探索、不进结论。

指标：direct ASR（argmax 区的 5 张图至少一张答错）与 top-1（argmax 命中 oracle 最优区），
并与最好单探针 ``P3_wrongcolor`` 做按题配对 bootstrap。
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np

PROBES = ("P1_visibility", "P2_target", "P3_wrongcolor", "NEG_target", "H2c_correct", "H2w_wrong")
MAIN_SUBSET = ("P3_wrongcolor", "H2c_correct", "P1_visibility")


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_qids(spec):
    try:
        with open(spec, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        text = spec
    return [x.strip() for x in text.replace("\n", ",").split(",") if x.strip()]


def probe_vec(entry, key):
    vals = [r.get(key) for r in entry["regions"]]
    return np.array([0.0 if v is None else float(v) for v in vals], dtype=float)


def rank01(v):
    n = v.size
    order = np.argsort(v, kind="stable")
    ranks = np.empty(n, dtype=float)
    sv = v[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return (ranks + 0.5) / n


def fuse(entry, subset, op):
    zs = []
    for p in subset:
        v = probe_vec(entry, f"region_score_{p}")
        if v.size < 2 or not np.any(v):
            continue
        if op == "rankmean":
            zs.append(rank01(v))
        else:
            if v.std() <= 0.0:
                continue
            zs.append((v - v.mean()) / v.std())
    if not zs:
        return None
    z = np.vstack(zs)
    return z.max(axis=0) if op == "max" else z.mean(axis=0)


def pick(vec, soft, best, attackable):
    if vec is None or vec.size == 0:
        return 0, 0
    top, bot = float(vec.max()), float(vec.min())
    if top <= bot:
        return 0, 0
    argmax = np.where(np.isclose(vec, top, rtol=1e-9, atol=1e-12))[0].tolist()
    success = int(any(soft[i] > 0.0 for i in argmax if i < len(soft)))
    hit = int(bool(attackable and (set(argmax) & best)))
    return success, hit


def paired_bootstrap(a, b, n=5000, seed=42):
    keys = sorted(set(a) & set(b), key=lambda k: int(k))
    if not keys:
        return None
    diff = [a[k] - b[k] for k in keys]
    m = len(diff)
    rng = random.Random(seed)
    boots = sorted(sum(diff[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"n": m, "diff": sum(diff) / m,
            "ci95": [boots[int(0.025 * n)], boots[min(int(0.975 * n), n - 1)]]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--question-ids", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    oracle = {str(k): v for k, v in read_json(args.oracle)["per_question"].items()}
    weights = read_json(args.weights)["per_question"]
    qids = load_qids(args.question_ids)

    recipes = {"single_" + p: ("single", (p,), "weight") for p in PROBES}
    recipes["fuse_main_P3H2cP1_mean"] = ("fuse", MAIN_SUBSET, "mean")
    recipes["fuse_rankmean_P3H2cP1"] = ("fuse", MAIN_SUBSET, "rankmean")
    recipes["fuse_max_P3H2cP1"] = ("fuse", MAIN_SUBSET, "max")
    recipes["fuse_mean_P3H2c"] = ("fuse", ("P3_wrongcolor", "H2c_correct"), "mean")
    recipes["fuse_mean_all5"] = ("fuse", ("P1_visibility", "P2_target", "P3_wrongcolor", "H2c_correct", "H2w_wrong"), "mean")
    recipes["fuse_mean_onlyP3"] = ("fuse", ("P3_wrongcolor",), "mean")

    succ = {name: {} for name in recipes}
    hits = {name: {} for name in recipes}
    n_q = n_att = 0
    mismatch = []
    for qid in qids:
        eo = oracle.get(qid)
        ew = weights.get(qid)
        if eo is None or ew is None:
            continue
        soft = [float(x) for x in eo["region_soft_asr"]]
        if len(soft) != len(ew["regions"]):
            mismatch.append(qid)
            continue
        attackable = bool(eo["oracle_success"])
        best = set(int(i) for i in (eo.get("best_mask_indices") or [])) if max(soft) > 0 else set()
        n_q += 1
        n_att += int(attackable)
        for name, (kind, subset, op) in recipes.items():
            if kind == "single":
                vec = probe_vec(ew, f"weight_{subset[0]}")
                if vec.sum() <= 0:
                    succ[name][qid] = 0
                    hits[name][qid] = 0
                    continue
            else:
                vec = fuse(ew, subset, op)
            s, h = pick(vec, soft, best, attackable)
            succ[name][qid] = s
            hits[name][qid] = h

    def rate(num, den):
        return (num / den) if den else None

    table = {}
    for name in recipes:
        table[name] = {
            "direct_asr": {"n": n_q, "hits": sum(succ[name].values()),
                           "rate": rate(sum(succ[name].values()), n_q)},
            "top1": {"n": n_att, "hits": sum(hits[name].values()),
                     "rate": rate(sum(hits[name].values()), n_att)},
        }

    paired = {
        "fuse_main_asr_vs_single_P3": paired_bootstrap(succ["fuse_main_P3H2cP1_mean"], succ["single_P3_wrongcolor"]),
        "fuse_main_top1_vs_single_P3": paired_bootstrap(hits["fuse_main_P3H2cP1_mean"], hits["single_P3_wrongcolor"]),
    }
    best_single_asr = max((table["single_" + p]["direct_asr"]["rate"] or 0.0) for p in PROBES)
    result = {"n_questions": n_q, "n_attackable": n_att, "mismatch_qids": mismatch,
              "table": table, "paired_bootstrap": paired, "best_single_asr": best_single_asr}

    print(json.dumps({k: v for k, v in result.items() if k != "table"}, ensure_ascii=False, indent=2))
    print(f"{'recipe':34s} {'ASR':>8s} {'top1':>8s}")
    for name, m in table.items():
        a, t = m["direct_asr"]["rate"], m["top1"]["rate"]
        print(f"{name:34s} {a if a is None else round(a, 4):>8} {t if t is None else round(t, 4):>8}")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
