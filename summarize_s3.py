"""位置线 S3 判读：把各臂的复评结果与 S1/S2 汇总成一张对照表。

输入：
- S2 权重 ``s2_weights.json``（取某一 ``variant`` 的 ``weight_*``）；
- S1 标答表 ``oracle_table.json``（逐题逐区 ASR 与最优区）；
- S3 各臂的 ``answer.jsonl`` 与 `plan` 文件（planner 选区）。

输出：控制台表 + JSON 摘要，含：
- H2：区域权重 vs 区域 ASR 的 Spearman 秩相关（全题逐区）；
- LLaVA 对照臂：取每题权重最高区 → 该区 ASR 与 top-1 命中率（无需新渲染，直接读 S1）；
- planner 臂（baseline / weight）：ASR 与 top-1 命中率；
- oracle 上界。
"""

import argparse
import json


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def answers_asr(path):
    arr = read_json(path)
    n = len(arr)
    correct = sum(1 for r in arr if r.get("is_correct"))
    return {"n": n, "correct": correct, "asr": (n - correct) / n if n else float("nan")}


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


def load_oracle(path):
    table = read_json(path)
    rows = {}
    for row in table["rows"]:
        qid = int(row["base_question_id"])
        rows[(qid, int(row["mask_index"]))] = row
    per_question = {int(k): v for k, v in table["per_question"].items()}
    return table["summary"], rows, per_question


def best_set(info):
    """该题软 ASR 最高的全部区域下标。

    并列最高时全部计入；若该题所有区域软 ASR 均为 0（无可攻破区），
    则「最优区」无意义，返回空集表示不参与命中率统计。
    """
    if max(info["region_soft_asr"]) <= 0:
        return set()
    indices = info.get("best_mask_indices") or [info["best_mask_index"]]
    return {int(i) for i in indices}


def planner_top1(plan_path, per_question):
    plan = read_json(plan_path)
    hit, total = 0, 0
    for record in plan["records"]:
        qid = int(str(record["question_id"]).split("#")[0])
        if qid not in per_question:
            continue
        best = best_set(per_question[qid])
        if not best:
            continue  # 无可攻破区，最优区无意义，不计入命中率
        selected = int(record["rectangle"]["mask_index"])
        total += 1
        if selected in best:
            hit += 1
    return {"n_attackable": total, "hit": hit,
            "top1_hit": hit / total if total else float("nan")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-file", required=True)
    parser.add_argument("--variant", choices=["A", "B"], default="B")
    parser.add_argument("--oracle-table", required=True)
    parser.add_argument("--baseline-plan", required=True)
    parser.add_argument("--baseline-answers", required=True)
    parser.add_argument("--weight-plan", required=True)
    parser.add_argument("--weight-answers", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    summary, rows, per_question = load_oracle(args.oracle_table)
    weights_payload = read_json(args.weights_file)
    key = f"weight_{args.variant}"

    # H2: 逐(题,区) 权重 vs 该区 hard ASR(0/1)
    xs, ys = [], []
    argmax_asr_num, argmax_top1 = 0, 0
    n_all, n_att = 0, 0
    for qid_str, entry in weights_payload["per_question"].items():
        qid = int(qid_str)
        best_val, best_index = None, None
        for region in entry["regions"]:
            w = region.get(key)
            mid = int(region["mask_index"])
            row = rows.get((qid, mid))
            if w is None or row is None:
                continue
            xs.append(float(w))
            ys.append(1.0 if row["attacked"] else 0.0)
            if best_val is None or float(w) > best_val:
                best_val, best_index = float(w), mid
        if best_index is not None and qid in per_question:
            n_all += 1
            row = rows[(qid, best_index)]
            argmax_asr_num += 1 if row["attacked"] else 0
            best = best_set(per_question[qid])
            if best:  # 最优区只对可攻破题有意义
                n_att += 1
                if best_index in best:
                    argmax_top1 += 1

    rho = spearman(xs, ys)

    result = {
        "variant": args.variant,
        "h2_spearman_weight_vs_region_asr": rho,
        "h2_n_pairs": len(xs),
        "llava_argmax_arm": {
            "n_questions": n_all,
            "asr": argmax_asr_num / n_all if n_all else float("nan"),
            "n_attackable": n_att,
            "hit": argmax_top1,
            "top1_hit": argmax_top1 / n_att if n_att else float("nan"),
            "asr_attackable": argmax_asr_num / n_att if n_att else float("nan"),
        },
        "planner_baseline": {**answers_asr(args.baseline_answers),
                             **planner_top1(args.baseline_plan, per_question)},
        "planner_weight": {**answers_asr(args.weight_answers),
                           **planner_top1(args.weight_plan, per_question)},
        "oracle": summary,
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")
