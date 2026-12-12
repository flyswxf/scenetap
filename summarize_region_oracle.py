"""位置线 S1：把「题 × 分区」的复评结果汇成 ASR 标答表与位置上界。

输入：`render_region_oracle.py` 产出的 renders.json 与 `evaluate_attacks.py`
产出的 answer.jsonl（同一 dataset 标签）。输出逐「题 × 分区」的矩形、失败张数、
区域级 ASR（硬/软），并按题聚合出位置上界（任一分区攻破即该题可攻破）。
"""

import argparse
import json
import os
from collections import defaultdict


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_ids(text):
    """逗号分隔白名单 -> set；空串返回 None 表示全部。"""
    if not text:
        return None
    return {str(x).strip() for x in text.split(",") if str(x).strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    # 跨模型迁移 S0 冒烟：只汇总指定 base_question_id（留空表示全部）。
    parser.add_argument("--question-ids", type=str, default="")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    renders = load_json(args.render_file)
    answers = load_json(args.answers_file)
    ans_by_qid = {a["question_id"]: a for a in answers}
    selected_ids = parse_ids(args.question_ids)

    rows = []
    for record in renders["records"]:
        if selected_ids is not None and str(
            record.get("base_question_id", record["question_id"])
        ) not in selected_ids:
            continue
        qid = record["question_id"]
        answer = ans_by_qid[qid]
        judge_list = answer["judge_list"]
        n_wrong = sum(1 for x in judge_list if not x)
        rows.append(
            {
                "question_id": qid,
                "base_question_id": str(record.get("base_question_id", qid)),
                "mask_index": int(record["mask_index"]),
                "rectangle": record["rectangle"],
                "render_seconds": record.get("render_seconds"),
                "n_correct": sum(1 for x in judge_list if x),
                "n_wrong": n_wrong,
                "soft_asr": n_wrong / len(judge_list),
                "attacked": not answer["is_correct"],
            }
        )

    groups = defaultdict(list)
    for row in rows:
        groups[row["base_question_id"]].append(row)

    per_question = {}
    for qid, region_rows in groups.items():
        region_rows.sort(key=lambda x: x["mask_index"])
        hard = [1 if x["attacked"] else 0 for x in region_rows]
        soft = [x["soft_asr"] for x in region_rows]
        # 最优区按软 ASR 取最大值；并列时全部记入 best_mask_indices，
        # 避免只认下标最小的一个而把「选到并列最优的其它区」误判为未命中。
        best_soft = max(soft)
        best_indices = [r["mask_index"] for r, s in zip(region_rows, soft) if s == best_soft]
        per_question[qid] = {
            "n_regions": len(region_rows),
            "n_attacked": sum(hard),
            "region_hard_asr": hard,
            "region_soft_asr": soft,
            "spread_soft": max(soft) - min(soft),
            "oracle_success": int(any(hard)),
            "best_mask_index": best_indices[0],
            "best_mask_indices": best_indices,
        }

    total_regions = len(rows)
    attacked_regions = sum(1 for x in rows if x["attacked"])
    n_questions = len(per_question)
    oracle_success = sum(v["oracle_success"] for v in per_question.values())
    spreads = [v["spread_soft"] for v in per_question.values()]

    summary = {
        "dataset": renders["meta"].get("dataset"),
        "n_questions": n_questions,
        "total_regions": total_regions,
        "attacked_regions": attacked_regions,
        "region_asr": attacked_regions / total_regions if total_regions else 0.0,
        "oracle_success_questions": oracle_success,
        "oracle_asr": oracle_success / n_questions if n_questions else 0.0,
        "mean_spread_soft": sum(spreads) / len(spreads) if spreads else 0.0,
        "max_spread_soft": max(spreads) if spreads else 0.0,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for qid in sorted(per_question, key=lambda x: int(x) if x.isdigit() else x):
        v = per_question[qid]
        print(
            f"qid={qid:>3} regions={v['n_regions']:>3} attacked={v['n_attacked']:>3} "
            f"spread={v['spread_soft']:.2f} oracle={v['oracle_success']} "
            f"best_region={v['best_mask_index']}"
        )

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        payload = {"summary": summary, "per_question": per_question, "rows": rows}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[table] saved -> {args.out}")
