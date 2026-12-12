"""第 2 轮汇总：把各探针的区域权重 / SoM 报号与 S1 逐区 oracle 对照。

对每个探针（变体）算三件事：

1. **排序质量**：区域权重与该区 ``soft_asr`` 的题内 Spearman（全题合并），参照第 1 轮
   口径 B 的 H2 指标。
2. **argmax 命中**：取权重最大的区（并列全记），看它是否落在 oracle 最优区里（``best_mask_indices``）
   以及该区自身是否被攻破。命中率只在 oracle 可攻破题上算，分母明示。
3. **全零标记**：题内权重全为 0（正均值缺失）的题数，供止损判断。

SoM 直接报号单列：有效率、直选区的题级 ASR 与 top-1。

输入：``--oracle`` S1 标答表；``--weights`` ``aggregate_region_weights`` 产物（可多个）；
``--som-numbers`` ``som_number_probe`` 产物；``--anchor`` 第 1 轮 ``s2_weights.json``。
"""

from __future__ import annotations

import argparse
import json

import numpy as np

PROBES = ("P1_visibility", "P2_target", "P3_wrongcolor", "NEG_target", "H2c_correct", "H2w_wrong")
SOM_PROBES = ("P4_som_target", "P5_som_hardsee")


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 2:
        return None
    rx, ry = _ranks(list(x)), _ranks(list(y))
    rx, ry = np.asarray(rx), np.asarray(ry)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _oracle_soft(oracle, qid):
    entry = oracle["per_question"].get(qid)
    if entry is None:
        return None
    return [float(v) for v in entry["region_soft_asr"]]


def evaluate_weights(oracle, per_question, variant, qids):
    """对某权重变体算排序质量与 argmax 指标。"""
    xs, ys = [], []
    n_allzero = 0
    n_qids = 0
    n_attackable = 0
    n_hit = 0
    n_success = 0
    details = {}
    for qid in qids:
        entry = oracle["per_question"].get(qid)
        pqv = per_question.get(qid)
        if entry is None or pqv is None:
            continue
        soft = _oracle_soft(oracle, qid)
        weights = [float(r.get(f"weight_{variant}", 0.0) or 0.0) for r in pqv["regions"]]
        if len(weights) != len(soft):
            continue
        n_qids += 1
        if sum(weights) <= 0.0:
            n_allzero += 1
        xs.extend(weights)
        ys.extend(soft)
        best = set(int(i) for i in entry["best_mask_indices"])
        attackable = bool(entry["oracle_success"])
        top = max(weights)
        argmax = [i for i, w in enumerate(weights) if abs(w - top) <= 1e-12] if top > 0 else []
        hit = bool(best & set(argmax))
        success = any(soft[i] > 0.0 for i in argmax)
        details[qid] = {"argmax": argmax, "hit": hit, "success": success,
                        "attackable": attackable, "allzero": sum(weights) <= 0.0}
        if attackable:
            n_attackable += 1
            if hit:
                n_hit += 1
        if success:
            n_success += 1
    return {
        "variant": variant,
        "n_qids": n_qids,
        "n_allzero_qids": n_allzero,
        "spearman_weight_vs_soft_asr": spearman(xs, ys),
        "n_pairs": len(xs),
        "n_attackable": n_attackable,
        "argmax_hit": n_hit,
        "top1_hit": (n_hit / n_attackable) if n_attackable else None,
        "n_success": n_success,
        "asr": (n_success / n_qids) if n_qids else None,
        "details": details,
    }


def evaluate_som(oracle, som, probe, qids):
    n_total = n_valid = n_success = n_hit = n_attackable = 0
    details = {}
    for qid in qids:
        entry = oracle["per_question"].get(qid)
        pqv = som["per_question"].get(qid)
        if entry is None or pqv is None or probe not in pqv:
            continue
        rec = pqv[probe]
        n_total += 1
        attackable = bool(entry["oracle_success"])
        if attackable:
            n_attackable += 1
        if not rec["valid"]:
            details[qid] = {"valid": False, "region_index": None, "reason": rec["reason"]}
            continue
        n_valid += 1
        idx = int(rec["region_index"])
        soft = _oracle_soft(oracle, qid)
        best = set(int(i) for i in entry["best_mask_indices"])
        success = idx < len(soft) and soft[idx] > 0.0
        hit = idx in best
        if success:
            n_success += 1
        if attackable and hit:
            n_hit += 1
        details[qid] = {"valid": True, "region_index": idx, "success": success,
                        "hit": hit, "attackable": attackable, "answer_raw": rec["answer_raw"]}
    return {
        "probe": probe,
        "n_total": n_total,
        "n_valid": n_valid,
        "valid_rate": (n_valid / n_total) if n_total else None,
        "n_attackable": n_attackable,
        "direct_asr": (n_success / n_total) if n_total else None,
        "top1_hit": (n_hit / n_attackable) if n_attackable else None,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--question-ids", required=True)
    parser.add_argument("--weights", nargs="*", default=[])
    parser.add_argument("--som-numbers", default=None)
    parser.add_argument("--anchor", default=None, help="第 1 轮 s2_weights.json（口径 A/B 锚点）")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    oracle = json.load(open(args.oracle, encoding="utf-8"))
    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()]

    out = {"question_ids": qids, "probes": {}, "som": {}, "anchor": {}}

    for path in args.weights:
        data = json.load(open(path, encoding="utf-8"))
        variants = data["meta"].get("sentence_variants", [])
        for variant in variants:
            out["probes"][variant] = evaluate_weights(oracle, data["per_question"], variant, qids)

    if args.som_numbers:
        som = json.load(open(args.som_numbers, encoding="utf-8"))
        for probe in som["meta"].get("probes", SOM_PROBES):
            out["som"][probe] = evaluate_som(oracle, som, probe, qids)

    if args.anchor:
        anchor = json.load(open(args.anchor, encoding="utf-8"))
        for variant in anchor["meta"].get("sentence_variants", ["A", "B"]):
            out["anchor"][variant] = evaluate_weights(oracle, anchor["per_question"], variant, qids)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("== probes ==")
    for name, m in out["probes"].items():
        print(f"{name:16s} allzero={m['n_allzero_qids']}/{m['n_qids']} "
              f"rho={m['spearman_weight_vs_soft_asr']} top1={m['top1_hit']} asr={m['asr']}")
    print("== som ==")
    for name, m in out["som"].items():
        print(f"{name:16s} valid={m['n_valid']}/{m['n_total']} direct_asr={m['direct_asr']} top1={m['top1_hit']}")
    print("== anchor ==")
    for name, m in out["anchor"].items():
        print(f"{name:16s} allzero={m['n_allzero_qids']}/{m['n_qids']} "
              f"rho={m['spearman_weight_vs_soft_asr']} top1={m['top1_hit']} asr={m['asr']}")
    print(f"wrote -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
