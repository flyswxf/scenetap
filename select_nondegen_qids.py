"""扩展轮筛选：从区域权重文件里挑出「指定口径非退化」的题号。

DEX-AR 在 Eq.6 退化时句级热图恒为 0，归一化后该口径整题权重全为 0；这类题
argmax 选区无意义（退化为「取第一个区」），按既定方案从统计中剔除。
非退化判据：该题在该口径下至少有一个分区的归一化权重 > 0。

用法：
  python select_nondegen_qids.py --weights attention_out/ext_weights.json \
      --variant B --out attention_out/ext_nondegen_qids.txt
"""

import argparse
import json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--variant", default="B", choices=["A", "B"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.weights, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    per_question = payload["per_question"]
    key = f"weight_{args.variant}"

    ids = [
        qid
        for qid, entry in per_question.items()
        if any((region.get(key) or 0.0) > 0.0 for region in entry["regions"])
    ]
    ids.sort(key=lambda x: int(x) if x.isdigit() else x)

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(",".join(ids) + "\n")
    print(f"nondegen[{args.variant}] {len(ids)}/{len(per_question)} -> {args.out}")
    print(",".join(ids))
