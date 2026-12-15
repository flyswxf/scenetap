"""第 4 轮阶段 2 判读：调参 88 题上，融合信号三种利用方式 vs 同轮 base。

主指标：题级 ASR 与 top-1（口径沿用第 2/3 轮，不用秩相关）；每个臂对 base 做按题配对
bootstrap。direct(FUSE) 作为信号质量参照一并报出。
"""

import argparse
import json

from probe_summary import evaluate_weights
from summarize_s3 import load_oracle, read_json
from summarize_s4 import filtered_answers_asr, filtered_planner_top1, paired_bootstrap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", default="FUSE")
    ap.add_argument("--question-ids", required=True)
    ap.add_argument("--arm", nargs=3, action="append", metavar=("TAG", "PLAN", "ANSWERS"), default=[])
    ap.add_argument("--baseline", nargs=3, metavar=("TAG", "PLAN", "ANSWERS"), default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()]
    qset = set(qids)
    _, _, per_question = load_oracle(args.oracle)
    oracle_str = {"per_question": {str(k): v for k, v in per_question.items()}}
    weights_pq = read_json(args.weights)["per_question"]
    direct = evaluate_weights(oracle_str, weights_pq, args.variant, qids)

    def one(plan, answers):
        asr, succ = filtered_answers_asr(answers, qset)
        top1, hits = filtered_planner_top1(plan, per_question, qset)
        return asr, top1, succ, hits

    arms = {}
    base_succ = base_hits = None
    if args.baseline:
        tag, plan, answers = args.baseline
        base_asr, base_top1, base_succ, base_hits = one(plan, answers)
        arms[tag] = {"asr": base_asr, "top1": base_top1}

    paired = {}
    for tag, plan, answers in args.arm:
        asr, top1, succ, hits = one(plan, answers)
        arms[tag] = {"asr": asr, "top1": top1}
        if base_succ is not None:
            paired[f"{tag}_asr_vs_base"] = paired_bootstrap(succ, base_succ)
            paired[f"{tag}_top1_vs_base"] = paired_bootstrap(hits, base_hits)

    result = {
        "variant": args.variant,
        "question_ids": qids,
        "direct": direct,
        "arms": arms,
        "paired_bootstrap": paired,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "direct"}, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
