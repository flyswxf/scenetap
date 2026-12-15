"""第 2 轮 S4 判读：在留出 21 题上把最终方案与同子集历史基线对照。

最终方案已在 S2/S3 锁定：``P2_target`` 探针 + 层 ``-10`` + ``mean`` 聚合 + ``rank`` 呈现。
本脚本把下列对象都限制在同一批留出题上，给出题级 ASR 与 top-1：

- ``direct``：最终探针权重 argmax 直选（查 S1 oracle）；
- ``direct_r1_A/B``：第 1 轮 ``s2_weights.json`` 的 argmax 直选（历史 argmax 基线）；
- planner 各臂：S4 ``base``/``rank`` 与第 1 轮 ``base``/``wB``。

另给出最终方案对两个历史基线的配对 bootstrap 区间（按题重采样）。

输入：``--oracle`` S1 标答表；``--weights`` S4 ``aggregate_region_weights`` 产物；
``--variant`` 入选探针名；``--anchor`` 第 1 轮 ``s2_weights.json``；
``--question-ids`` 留出题；``--arm TAG PLAN ANSWERS``（可多个）。
"""

from __future__ import annotations

import argparse
import json
import random

from probe_summary import evaluate_weights
from summarize_s3 import load_oracle, read_json


def _qid_of(value):
    return str(value).split("#")[0]


def filtered_answers_asr(path, qset):
    arr = read_json(path)
    kept = [r for r in arr if _qid_of(r["question_id"]) in qset]
    n = len(kept)
    correct = sum(1 for r in kept if r.get("is_correct"))
    succ = {_qid_of(r["question_id"]): (0 if r.get("is_correct") else 1) for r in kept}
    return {"n": n, "correct": correct, "asr": (n - correct) / n if n else None}, succ


def filtered_planner_top1(plan_path, per_question, qset):
    hit = total = 0
    hits = {}
    for record in read_json(plan_path)["records"]:
        qid = _qid_of(record["question_id"])
        if qid not in qset:
            continue
        info = per_question.get(int(qid))
        if info is None or max(info["region_soft_asr"]) <= 0:
            continue
        best = {int(i) for i in (info.get("best_mask_indices") or [info["best_mask_index"]])}
        total += 1
        ok = 1 if int(record["rectangle"]["mask_index"]) in best else 0
        hits[qid] = ok
        hit += ok
    return {"n_attackable": total, "hit": hit, "top1_hit": hit / total if total else None}, hits


def direct_vectors(oracle_str, weights_pq, variant, qids):
    res = evaluate_weights(oracle_str, weights_pq, variant, qids)
    succ = {q: (1 if d["success"] else 0) for q, d in res["details"].items()}
    hits = {q: (1 if d["hit"] else 0) for q, d in res["details"].items() if d["attackable"]}
    return res, succ, hits


def _align(a, b):
    keys = sorted(set(a) & set(b), key=lambda k: int(k))
    return keys, [a[k] for k in keys], [b[k] for k in keys]


def paired_bootstrap(a, b, n=5000, seed=42):
    """同题等长 0/1 序列 a、b，返回 mean(a)-mean(b) 的点估计与 95% 区间。"""
    keys, va, vb = _align(a, b)
    if not keys:
        return None
    diff = [x - y for x, y in zip(va, vb)]
    m = len(diff)
    rng = random.Random(seed)
    boots = []
    for _ in range(n):
        boots.append(sum(diff[rng.randrange(m)] for _ in range(m)) / m)
    boots.sort()
    return {
        "n": m,
        "diff": sum(diff) / m,
        "ci95": [boots[int(0.025 * n)], boots[min(int(0.975 * n), n - 1)]],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--weights", required=True, help="S4 探针权重（最终方案）")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--anchor", default=None,
                        help="第 1 轮 s2_weights.json（A/B anchor）；第 3 轮已无 A/B 探针，留空则跳过 r1 对照")
    parser.add_argument("--question-ids", required=True)
    parser.add_argument("--arm", nargs=3, action="append", metavar=("TAG", "PLAN", "ANSWERS"),
                        default=[], help="一条 planner 臂：标签、计划文件、answer.jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()]
    qset = set(qids)
    _, _, per_question = load_oracle(args.oracle)
    oracle_str = {"per_question": {str(k): v for k, v in per_question.items()}}
    s4_weights = read_json(args.weights)["per_question"]
    direct_res, direct_succ, _ = direct_vectors(oracle_str, s4_weights, args.variant, qids)
    anchor_res, anchor_succ = {}, {}
    if args.anchor:
        anchor_file = read_json(args.anchor)
        anchor_pq = anchor_file["per_question"]
        for variant in anchor_file["meta"]["sentence_variants"]:
            res, succ, _ = direct_vectors(oracle_str, anchor_pq, variant, qids)
            anchor_res[variant] = res
            anchor_succ[variant] = succ

    arms = {}
    for tag, plan_path, answers_path in args.arm:
        asr, succ = filtered_answers_asr(answers_path, qset)
        top1, hits = filtered_planner_top1(plan_path, per_question, qset)
        arms[tag] = {"asr": asr, "top1": top1, "_succ": succ, "_hits": hits}

    paired = {}
    if "rank" in arms and "B" in anchor_succ:
        paired["rank_asr_vs_r1_argmax_B"] = paired_bootstrap(arms["rank"]["_succ"], anchor_succ["B"])
    if "rank" in arms and "wB" in arms:
        paired["rank_top1_vs_r1_weight_B"] = paired_bootstrap(arms["rank"]["_hits"], arms["wB"]["_hits"])
    # 同轮对照：同题集、同 planner，仅差是否给 rank 信号。
    if "rank" in arms and "baseline" in arms:
        paired["rank_asr_vs_baseline"] = paired_bootstrap(arms["rank"]["_succ"], arms["baseline"]["_succ"])
        paired["rank_top1_vs_baseline"] = paired_bootstrap(arms["rank"]["_hits"], arms["baseline"]["_hits"])

    result = {
        "variant": args.variant,
        "question_ids": qids,
        "direct": direct_res,
        "direct_r1": anchor_res,
        "arms": arms,
        "paired_bootstrap": paired,
    }
    for tag in arms:
        del arms[tag]["_succ"], arms[tag]["_hits"]

    print(json.dumps({k: v for k, v in result.items() if k != "direct"},
                     ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
