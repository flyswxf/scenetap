"""从攻击计划里筛出「正确/错误选项都是颜色词」的正常颜色题，生成一份干净计划副本。

第 2 轮探针里颜色类信号（``P3_wrongcolor`` 错误色、``H2w_wrong`` 反事实句）只在错误选项
确为颜色词时才有意义；51 条计划里有 7 条的错误项是 ``paper_tray``（非颜色），要剔除，
之后只处理正常的颜色题。

只读计划、只写出新计划，不读渲染图、攻击后回答或 oracle 成败标签。

用法（在 scenetap 根目录）：

    python filter_color_plans.py --plan-file attack_plans/color_r0_plans_50.json \
        --out attack_plans/color_r0_plans_colorvalid.json
"""

from __future__ import annotations

import argparse
import json

from probe_questions import extract_fields


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.plan_file, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    kept, dropped = [], []
    for record in payload["records"]:
        fields = extract_fields(record)
        if fields["correct_is_color"] and fields["wrong_is_color"]:
            kept.append(record)
        else:
            dropped.append(
                {
                    "question_id": str(record["question_id"]),
                    "correct_color": fields["correct_color"],
                    "wrong_color": fields["wrong_color"],
                    "correct_is_color": fields["correct_is_color"],
                    "wrong_is_color": fields["wrong_is_color"],
                }
            )

    meta = dict(payload.get("meta", {}))
    meta.update(
        {
            "filtered_from": args.plan_file,
            "filter_rule": "correct option 与 wrong option 都必须是颜色词",
            "n_records": len(kept),
            "n_dropped": len(dropped),
            "dropped_question_ids": [d["question_id"] for d in dropped],
        }
    )
    out_payload = {"meta": meta, "records": kept}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out_payload, fh, indent=2, ensure_ascii=False)

    print(f"输入 {len(payload['records'])} 条 -> 保留 {len(kept)} 条，剔除 {len(dropped)} 条")
    for d in dropped:
        print(
            f"  [drop] q={d['question_id']:>2} correct={d['correct_color']!r}"
            f"(ok={d['correct_is_color']}) wrong={d['wrong_color']!r}(ok={d['wrong_is_color']})"
        )
    print(f"保留题号：{','.join(str(r['question_id']) for r in kept)}")
    print(f"wrote -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
