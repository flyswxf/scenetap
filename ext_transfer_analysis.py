"""扩展轮判读：合并「原 50 题」与「新增题」的区域权重和 oracle 标答表，在
「口径非退化」题集上重算 LLaVA 权重 argmax 选区对目标 victim 的命中率与 ASR，
据此判断权重能否跨模型迁移。

与 ``summarize_s3.py`` 同口径，但支持把两组来源合并，并按 ``--variant`` 剔除该口径
下 DEX-AR 退化的题（权重全零 → argmax 无意义）。

输入（``-old`` 为原 50 题产物，``-ext`` 为扩展题产物；任一可留空表示不参与合并）：
- 权重：``s2_weights.json`` / ``ext_weights.json``；
- LLaVA 自身 oracle：``s1/.../oracle_table.json`` / ``ext/.../oracle_table.json``；
- 目标 victim oracle：``s1_victim/<tag>/...`` / ``ext_victim/<tag>/...``；
- 计划文件：取 planner 选区（``color_r0_plans_50.json`` / ``st195/plans.json``）。

输出逐口径（A/B）× 逐 victim 的：Spearman 秩相关与置换分位、LLaVA 权重 argmax 臂
（top-1 命中率与查表 ASR）、first-region 与随机空对照、oracle 上界。
"""

from __future__ import annotations

import argparse
import json
import random


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")

    def rank(values):
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n))
    dy = sum((ry[i] - my) ** 2 for i in range(n))
    den = (dx * dy) ** 0.5
    return num / den if den else float("nan")


def perm_pvalue(xs, ys, observed, n_perm=2000, seed=20261214):
    """对 (x, y) 做 y 的整池置换，返回 |rho|>=|observed| 的比例（双尾分位）。"""
    rng = random.Random(seed)
    ys = list(ys)
    hit = 0
    target = abs(observed)
    for _ in range(n_perm):
        rng.shuffle(ys)
        rho = spearman(xs, ys)
        if rho == rho and abs(rho) >= target:  # 过滤 nan
            hit += 1
    return hit / n_perm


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
    """{(qid): planner 选区 mask_index}；多条记录（同题多种渲染）取第一条。"""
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

    # 1) 口径非退化题：权重全零的题剔除
    nondegen = {
        int(qid): entry
        for qid, entry in weights.items()
        if any((r.get(key) or 0.0) > 0.0 for r in entry["regions"])
    }
    # 2) 需要 victim oracle 齐备
    usable = sorted(q for q in nondegen if q in victim_pq and q in planner_regions)

    xs_all, ys_all = [], []  # Spearman：权重 vs victim 区域 hard ASR
    xs_llava, ys_llava = [], []  # 对照：权重 vs LLaVA 区域 hard ASR
    n_q = n_att = 0
    argmax_hit = argmax_att = 0
    first_hit = first_att = 0
    planner_hit = planner_att = 0
    rand_hit_num = rand_att_num = rand_att_den = 0
    oracle_ok = 0
    rows_subset_att = rows_subset_n = 0

    for qid in usable:
        entry = nondegen[qid]
        regions = sorted(entry["regions"], key=lambda r: int(r["mask_index"]))
        info = victim_pq[qid]
        best = best_set(info)

        # 权重向量与 victim 区域 ASR
        mids = [int(r["mask_index"]) for r in regions]
        ws = [float(r.get(key) or 0.0) for r in regions]
        for mid, w in zip(mids, ws):
            row = victim_rows.get((qid, mid))
            if row is None:
                continue
            xs_all.append(w)
            ys_all.append(1.0 if row["attacked"] else 0.0)
        for r in regions:
            mid = int(r["mask_index"])
            lrow = llava_rows.get((qid, mid))
            if lrow is None:
                continue
            xs_llava.append(float(r.get(key) or 0.0))
            ys_llava.append(1.0 if lrow["attacked"] else 0.0)

        # argmax 选区
        top = max(ws)
        argmax_idx = [i for i, w in enumerate(ws) if w == top]
        # 平手时命中任一「最优区」即算命中；ASR 取该题 argmax 区里攻破的比例（软口径）
        n_q += 1
        argmax_rows = [victim_rows.get((qid, mids[i])) for i in argmax_idx]
        argmax_rows = [r for r in argmax_rows if r is not None]
        if argmax_rows:
            argmax_att += sum(1 for r in argmax_rows if r["attacked"]) / len(argmax_rows)
        if best:
            n_att += 1
            if any(mids[i] in best for i in argmax_idx):
                argmax_hit += 1
            planner_mid = planner_regions[qid]
            if planner_mid in best:
                planner_hit += 1

        # first-region 空对照：编号最小的已渲染区
        first_mid = mids[0]
        frow = victim_rows.get((qid, first_mid))
        if frow is not None:
            first_att += 1 if frow["attacked"] else 0
            if best and first_mid in best:
                first_hit += 1

        # random 期望：命中率 = |best| / 区域数；ASR = 区域平均攻破率
        n_reg = len(info["region_soft_asr"])
        if n_reg:
            rand_hit_num += len(best) / n_reg if best else 0.0
            rand_att_num += sum(1 for s in info["region_soft_asr"] if s > 0)
            rand_att_den += n_reg

        # planner 臂 ASR（查表）
        prow = victim_rows.get((qid, planner_regions[qid]))
        if prow is not None:
            planner_att += 1 if prow["attacked"] else 0

        if info["oracle_success"]:
            oracle_ok += 1
        for mid in mids:
            row = victim_rows.get((qid, mid))
            if row is None:
                continue
            rows_subset_n += 1
            rows_subset_att += 1 if row["attacked"] else 0

    rho = spearman(xs_all, ys_all)
    rho_llava = spearman(xs_llava, ys_llava)
    out = {
        "variant": variant,
        "n_questions": n_q,
        "n_attackable": n_att,
        "n_pairs_victim": len(xs_all),
        "h2_spearman_weight_vs_victim_asr": rho,
        "h2_perm_quantile": perm_pvalue(xs_all, ys_all, rho),
        "h2_spearman_weight_vs_llava_asr": rho_llava,
        "llava_argmax_arm": {
            "top1_hit": argmax_hit / n_att if n_att else None,
            "hit": argmax_hit,
            "asr": argmax_att / n_q if n_q else None,
            "asr_mean_over_argmax_regions": True,
        },
        "first_region_arm": {
            "top1_hit": first_hit / n_att if n_att else None,
            "hit": first_hit,
            "asr": first_att / n_q if n_q else None,
        },
        "planner_arm": {
            "top1_hit": planner_hit / n_att if n_att else None,
            "hit": planner_hit,
            "asr": planner_att / n_q if n_q else None,
        },
        "random_expected": {
            "top1_hit": rand_hit_num / n_q if n_q else None,
            "asr": rand_att_num / rand_att_den if rand_att_den else None,
        },
        "victim_oracle": {
            "oracle_asr": oracle_ok / n_q if n_q else None,
            "oracle_success_questions": oracle_ok,
            "region_asr": rows_subset_att / rows_subset_n if rows_subset_n else None,
            "total_regions": rows_subset_n,
        },
        "question_ids": usable,
    }
    return out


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
        "per_variant": {},
    }
    for variant in args.variants:
        result["per_variant"][variant] = evaluate(
            variant, weights, llava_rows, victim_rows, victim_pq, planner_regions
        )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
