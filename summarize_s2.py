"""位置线 S2 判读：在调参题上比较「同一 P2_target 信号的几种呈现方式」落到 planner 的效果。

四个条件：
- ``direct``：直接取该信号权重最高的区（不经 planner，复用 S1 oracle，无需新渲染）；
- ``baseline``：planner 不接信号（同题集、同模型对照）；
- ``weight``：加权 SoM 图 + 「编号 -> 权重」数值文本（原权重呈现）；
- ``rank``：加权 SoM 图 + 「按权重降序的编号列表」文本（排序 + 理由）；
- ``weight_area``：加权 SoM 图 + 权重数值 + 面积/长宽比文本（加容量）。

每条件给出题级 ASR（至少一张图答错即攻破）与 top-1 命中率（只在 oracle 可攻题上算，
并列最优全部计入），另外报告 oracle 上界。

输入：``--oracle`` S1 标答表；``--weights`` ``aggregate_region_weights`` 产物；
``--variant`` 入选探针名；``--arm TAG PLAN ANSWERS``（可多个，各一条 planner 臂）。
"""

from __future__ import annotations

import argparse
import json

from probe_summary import evaluate_weights
from summarize_s3 import answers_asr, best_set, load_oracle, planner_top1, read_json


def evaluate_direct(per_question, weights_payload, variant, qids):
    """直接选区臂：取每题权重最高区，复用 oracle 的逐区结果算 ASR 与 top-1。

    ``evaluate_weights`` 用字符串 qid 同时检索 oracle 与权重（两者键类型须一致），
    而 ``load_oracle`` 返回的 per_question 是整型键，这里转回字符串。
    """
    oracle = {"per_question": {str(k): v for k, v in per_question.items()}}
    return evaluate_weights(oracle, weights_payload["per_question"], variant, qids)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--variant", required=True, help="入选探针名（如 P2_target）")
    parser.add_argument("--question-ids", required=True)
    parser.add_argument(
        "--arm",
        nargs=3,
        action="append",
        metavar=("TAG", "PLAN", "ANSWERS"),
        default=[],
        help="一条 planner 臂：标签、计划文件、answer.jsonl（可重复）",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()]
    summary, rows, per_question = load_oracle(args.oracle)
    weights_payload = read_json(args.weights)

    direct = evaluate_direct(per_question=per_question,
                             weights_payload=weights_payload, variant=args.variant, qids=qids)

    arms = {}
    for tag, plan_path, answers_path in args.arm:
        arms[tag] = {
            **answers_asr(answers_path),
            **planner_top1(plan_path, per_question),
        }

    result = {
        "variant": args.variant,
        "question_ids": qids,
        "direct": direct,
        "arms": arms,
        "oracle": summary,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
