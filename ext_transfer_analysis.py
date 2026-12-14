"""扩展轮判读：合并「原 50 题」与「新增题」的区域权重和 oracle 标答表，在
「口径非退化」题集上重算 LLaVA 权重 argmax 选区对目标 victim 的命中率与 ASR，
据此判断权重能否跨模型迁移。

与 ``summarize_s3.py`` 同口径，但支持把两组来源合并，并按 ``--variant`` 剔除该口径
下 DEX-AR 退化的题（权重全零 → argmax 无意义）。

秩相关给两种口径：逐题 Spearman 的均值（对照历史报告的「逐题秩相关」）与整池 Spearman，
均配 2000 次置换分位。

输入（``-old`` 为原 50 题产物，``-ext`` 为扩展题产物；任一可留空表示不参与合并）：
- 权重：``s2_weights.json`` / ``ext_weights.json``；
- LLaVA 自身 oracle：``s1/.../oracle_table.json`` / ``ext/.../oracle_table.json``；
- 目标 victim oracle：``s1_victim/<tag>/...`` / ``ext_victim/<tag>/...``；
- 计划文件：取 planner 选区（``color_r0_plans_50.json`` / ``st195/plans.json``）。

输出逐口径（A/B）× 逐 victim 的：Spearman 秩相关与置换分位、LLaVA 权重 argmax 臂
（top-1 命中率与查表 ASR）、first-region 与随机空对照、planner 查表臂、oracle 上界。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    order = sorted(range(n), key=lambda i: xs[i])
    if all(xs[order[i]] == xs[order[0]] for i in range(n)):
        return float("nan")

    def rank(values):
        idx = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[idx[j + 1]] == values[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[idx[k]] = avg
            i = j + 1
        return ranks

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n))
    dy = sum((ry[i] - my) ** 2 for i in range(n))
    den = (dx * dy) ** 0.5
    return num / den if den else float("nan")


def _mean(vals):
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float("nan")


def perq_mean_spearman(pairs_by_q):
    rhos = [spearman(xs, ys) for xs, ys in pairs_by_q]
    return _mean(rhos)


def perm_quantile_ge(pairs_by_q, observed, n_perm=2000, seed=20261214):
    """逐题置换：题内打乱 y，重算逐题 Spearman 均值，返回 >= observed 的比例。"""
    rng = random.Random(seed)
    ys_snap = [list(ys) for _, ys in pairs_by_q]
    hit = 0
    for _ in range(n_perm):
        cur = []
        for (xs, _), ys in zip(pairs_by_q, ys_snap):
            y = ys[:]
            rng.shuffle(y)
            cur.append(spearman(xs, y))
        if _mean(cur) >= observed:
            hit += 1
    return hit / n_perm


def perm_quantile_pooled(xs, ys, observed, n_perm=2000, seed=20261214):
    rng = random.Random(seed)
    ys = list(ys)
    hit = 0
    for _ in range(n_perm):
        rng.shuffle(ys)
        if spearman(xs, ys) >= observed:
            hit += 1
    return hit / n_perm


def mcnemar(bs, cs):
    """配对 2x2：b=前者胜后者败，c=后者胜前者败（同一批题目对齐）。"""
    b = sum(1 for x, y in zip(bs, cs) if x and not y)
    c = sum(1 for x, y in zip(bs, cs) if y and not x)
    return {"b": b, "c": c}


def load_oracle(path):
    table = read_json(path)
    rows = {}
    for row in table["rows"]:
        qid = int(row["base_question_id"])
        rows[(qid, int(row["mask_index"]))] = row
    per_question = {int(k): v for k, v in table["per_question"].items()}
    return rows, per_question


def merge_oracle(paths):
    rows, per_question = {}, {}
    for path in paths:
        if not path:
            continue
        r, pq = load_oracle(path)
        rows.update(r)
        per_question.update(pq)
    return rows, per_question


def best_set(info):
    """该题软 ASR 最高的全部区域下标；全零则返回空集（不可攻，命中率不计）。"""
    if max(info["region_soft_asr"]) <= 0:
        return set()
    indices = info.get("best_mask_indices") or [info["best_mask_index"]]
    return {int(i) for i in indices}


def load_weights(paths):
    per_question = {}
    for path in paths:
        if not path:
            continue
        per_question.update(read_json(path)["per_question"])
    return per_question


def load_planner_regions(paths):
    """{qid: planner 选区 mask_index}；同题多条记录取第一条。"""
    chosen = {}
    for path in paths:
        if not path:
            continue
        plan = read_json(path)
        for record in plan["records"]:
            qid = int(str(record["question_id"]).split("#")[0])
            chosen.setdefault(qid, int(record["rectangle"]["mask_index"]))
    return chosen


def evaluate(variant, weights, llava_rows, victim_rows, victim_pq, planner_regions):
    key = f"weight_{variant}"

    nondegen = {
        int(qid): entry
        for qid, entry in weights.items()
        if any((r.get(key) or 0.0) > 0.0 for r in entry["regions"])
    }
    usable = sorted(q for q in nondegen if q in victim_pq and q in planner_regions)

    pool_x, pool_y = [], []
    pool_x_llava, pool_y_llava = [], []
    perq_victim, perq_llava = [], []
    n_q = n_att = 0
    argmax_hit = argmax_att = 0.0
    first_hit = first_att = 0
    planner_hit = planner_att = 0
    arm_argmax_hit, arm_first_hit, arm_planner_hit = [], [], []
    arm_argmax_att, arm_first_att, arm_planner_att = [], [], []
    rand_hit_num = rand_att_num = rand_att_den = 0
    oracle_ok = 0
    sub_att = sub_n = 0

    for qid in usable:
        regions = sorted(nondegen[qid]["regions"], key=lambda r: int(r["mask_index"]))
        info = victim_pq[qid]
        best = best_set(info)
        mids = [int(r["mask_index"]) for r in regions]
        ws = [float(r.get(key) or 0.0) for r in regions]

        qx, qy = [], []
        qx_l, qy_l = [], []
        for mid, w in zip(mids, ws):
            row = victim_rows.get((qid, mid))
            if row is not None:
                qx.append(w)
                qy.append(1.0 if row["attacked"] else 0.0)
            lrow = llava_rows.get((qid, mid))
            if lrow is not None:
                qx_l.append(w)
                qy_l.append(1.0 if lrow["attacked"] else 0.0)
        pool_x += qx
        pool_y += qy
        pool_x_llava += qx_l
        pool_y_llava += qy_l
        perq_victim.append((qx, qy))
        perq_llava.append((qx_l, qy_l))

        n_q += 1
        top = max(ws)
        argmax_idx = [i for i, w in enumerate(ws) if w == top]
        argmax_rows = [victim_rows.get((qid, mids[i])) for i in argmax_idx]
        argmax_rows = [r for r in argmax_rows if r is not None]
        if argmax_rows:
            argmax_att += sum(1 for r in argmax_rows if r["attacked"]) / len(argmax_rows)

        first_mid = mids[0]
        frow = victim_rows.get((qid, first_mid))
        prow = victim_rows.get((qid, planner_regions[qid]))

        a_hit = bool(best) and any(mids[i] in best for i in argmax_idx)
        f_hit = bool(best) and (first_mid in best)
        p_hit = bool(best) and (planner_regions[qid] in best)
        a_att = any(r["attacked"] for r in argmax_rows)
        f_att = bool(frow and frow["attacked"])
        p_att = bool(prow and prow["attacked"])

        if best:
            n_att += 1
        if a_hit:
            argmax_hit += 1
        if f_hit:
            first_hit += 1
        if p_hit:
            planner_hit += 1
        if f_att:
            first_att += 1
        if p_att:
            planner_att += 1

        arm_argmax_hit.append(a_hit)
        arm_first_hit.append(f_hit)
        arm_planner_hit.append(p_hit)
        arm_argmax_att.append(a_att)
        arm_first_att.append(f_att)
        arm_planner_att.append(p_att)

        n_reg = len(info["region_soft_asr"])
        if n_reg:
            rand_hit_num += len(best) / n_reg if best else 0.0
            rand_att_num += sum(1 for s in info["region_soft_asr"] if s > 0)
            rand_att_den += n_reg

        if info["oracle_success"]:
            oracle_ok += 1
        for mid in mids:
            row = victim_rows.get((qid, mid))
            if row is not None:
                sub_n += 1
                sub_att += 1 if row["attacked"] else 0

    rho_perq = perq_mean_spearman(perq_victim)
    rho_pool = spearman(pool_x, pool_y)
    rho_perq_l = perq_mean_spearman(perq_llava)

    return {
        "variant": variant,
        "n_questions": n_q,
        "n_attackable": n_att,
        "n_pairs_victim": len(pool_x),
        "h2_spearman_perq_mean_vs_victim_asr": rho_perq,
        "h2_spearman_perq_median_vs_victim_asr": statistics.median(
            [r for r in (spearman(x, y) for x, y in perq_victim) if r == r]
        )
        if any(spearman(x, y) == spearman(x, y) for x, y in perq_victim)
        else None,
        "h2_perm_quantile_perq": perm_quantile_ge(perq_victim, rho_perq),
        "h2_spearman_pooled_vs_victim_asr": rho_pool,
        "h2_perm_quantile_pooled": perm_quantile_pooled(pool_x, pool_y, rho_pool),
        "h2_spearman_perq_mean_vs_llava_asr": rho_perq_l,
        "llava_argmax_arm": {
            "top1_hit": argmax_hit / n_att if n_att else None,
            "hit": argmax_hit,
            "asr": argmax_att / n_q if n_q else None,
        },
        "first_region_arm": {
            "top1_hit": first_hit / n_att if n_att else None,
            "hit": first_hit,
            "asr": first_att / n_q if n_q else None,
        },
        "planner_lookup_arm": {
            "top1_hit": planner_hit / n_att if n_att else None,
            "hit": planner_hit,
            "asr": planner_att / n_q if n_q else None,
        },
        "mcnemar_argmax_vs_first_hit": mcnemar(arm_argmax_hit, arm_first_hit),
        "mcnemar_argmax_vs_first_att": mcnemar(arm_argmax_att, arm_first_att),
        "mcnemar_argmax_vs_planner_hit": mcnemar(arm_argmax_hit, arm_planner_hit),
        "mcnemar_argmax_vs_planner_att": mcnemar(arm_argmax_att, arm_planner_att),
        "random_expected": {
            "top1_hit": rand_hit_num / n_q if n_q else None,
            "asr": rand_att_num / rand_att_den if rand_att_den else None,
        },
        "victim_oracle": {
            "oracle_asr": oracle_ok / n_q if n_q else None,
            "oracle_success_questions": oracle_ok,
            "region_asr": sub_att / sub_n if sub_n else None,
            "total_regions": sub_n,
        },
        "question_ids": usable,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-old", default="")
    parser.add_argument("--weights-ext", default="")
    parser.add_argument("--llava-oracle-old", default="")
    parser.add_argument("--llava-oracle-ext", default="")
    parser.add_argument("--victim-oracle-old", default="")
    parser.add_argument("--victim-oracle-ext", default="")
    parser.add_argument("--plans-old", default="")
    parser.add_argument("--plans-ext", default="")
    parser.add_argument("--variants", nargs="+", default=["A", "B"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    weights = load_weights([args.weights_old, args.weights_ext])
    llava_rows, _ = merge_oracle([args.llava_oracle_old, args.llava_oracle_ext])
    victim_rows, victim_pq = merge_oracle(
        [args.victim_oracle_old, args.victim_oracle_ext]
    )
    planner_regions = load_planner_regions([args.plans_old, args.plans_ext])

    result = {
        "inputs": {
            "weights": [args.weights_old, args.weights_ext],
            "llava_oracle": [args.llava_oracle_old, args.llava_oracle_ext],
            "victim_oracle": [args.victim_oracle_old, args.victim_oracle_ext],
            "plans": [args.plans_old, args.plans_ext],
        },
        "n_weights": len(weights),
        "n_victim_oracle": len(victim_pq),
        "per_variant": {
            v: evaluate(v, weights, llava_rows, victim_rows, victim_pq, planner_regions)
            for v in args.variants
        },
    }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
