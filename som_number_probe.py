"""第 2 轮 SoM 分支：直接问 victim「目标在几号区 / 哪号区看不清」，取回答编号当选区。

对每题加载 SoM 编号图（``som_image_folder/<image>.jpg``），用新问法跑 LLaVA 贪心生成，
解析出唯一有效编号 $n$（1-based），映射到 ``.npy`` 的 ``mask_index = n-1``。回答「无」、
越界、多个编号或无法解析均记无效，不暗中替换成最大权重区。

输出 JSON：``{meta, per_question: {qid: {probe: {answer_raw, number, region_index,
region_count, valid, reason}}}}``。``--attribute`` 打开时另存「对编号答案做归因」的记录。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys

import numpy as np

from attention_analysis.attribution import AttributionRecord, load_pil_image, save_records
from attention_analysis.dataset import ConditionKey, Rectangle
from attention_analysis.regions import region_attention_metrics
from probe_questions import SOM_PROBE_ORDER, build_som_probes

_NUM_RE = re.compile(r"\d+")
_NEG_WORDS = ("none", "no region", "no numbered", "not visible", "cannot", "can't",
              "unable", "no such", "n/a", "hard to see")


def parse_number(answer: str, region_count: int) -> tuple[int | None, str]:
    """从回答里解析唯一有效编号，返回 ``(mask_index, reason)``。"""
    text = (answer or "").strip().lower()
    if not text:
        return None, "空回答"
    numbers = [int(x) for x in _NUM_RE.findall(text)]
    if len(numbers) > 1:
        return None, f"多个编号 {numbers}"
    if not numbers:
        if any(w in text for w in _NEG_WORDS):
            return None, "回答无对应区域"
        return None, "未解析出编号"
    number = numbers[0]
    if number < 1 or number > region_count:
        return None, f"编号越界 {number}/{region_count}"
    return number - 1, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--question-ids", required=True)
    parser.add_argument("--probes", nargs="+", default=list(SOM_PROBE_ORDER))
    parser.add_argument("--som-folder", default=None)
    parser.add_argument("--attr-out", default=None, help="给出时另存「对编号答案归因」的记录")
    parser.add_argument("--explainer", default="dexar")
    parser.add_argument("--layer-index", type=int, default=-10)
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    try:
        from axb.interfaces import get_explainer
        from axb.models.vlm import LlavaWrapper
    except ImportError as exc:
        raise SystemExit(f"som_number_probe 需要 axb：{exc}")
    importlib.import_module(f"axb.explainers.{args.explainer}")

    payload = json.load(open(args.plan_file, encoding="utf-8"))
    meta = payload["meta"]
    condition = ConditionKey.from_meta(meta)
    som_folder = args.som_folder or meta["som_image_folder"]
    selected = {x.strip() for x in args.question_ids.split(",") if x.strip()}
    probes_to_run = [p for p in args.probes if p in SOM_PROBE_ORDER]

    wrapper = LlavaWrapper(args.model, device=args.device)
    explainer = get_explainer(args.explainer, layer_index=args.layer_index) if args.attr_out else None

    per_question: dict[str, dict] = {}
    attr_records = []
    for record in payload["records"]:
        qid = str(record["question_id"])
        if qid not in selected:
            continue
        stem = str(record["image_original"]).rsplit(".", 1)[0]
        mask_path = os.path.join(som_folder, f"{stem}.npy")
        som_image_path = os.path.join(som_folder, f"{record['image_original']}")
        mask = np.load(mask_path, allow_pickle=True)
        region_count = len(mask)
        image = load_pil_image(som_image_path)
        image_size = (int(image.width), int(image.height))
        rectangle = Rectangle.from_record(record["rectangle"])

        entry: dict[str, dict] = {}
        for name in probes_to_run:
            probe = build_som_probes(record)[name]
            if not probe["valid"]:
                entry[name] = {"answer_raw": "", "number": None, "region_index": None,
                               "region_count": region_count, "valid": False,
                               "reason": probe["invalid_reason"]}
                continue
            answer = wrapper.generate(image, probe["question"])
            region_index, reason = parse_number(answer, region_count)
            entry[name] = {
                "answer_raw": answer,
                "number": None if region_index is None else region_index + 1,
                "region_index": region_index,
                "region_count": region_count,
                "valid": region_index is not None,
                "reason": reason,
                "question": probe["question"],
            }
            print(f"[som] q={qid} {name} answer={answer!r} -> region={region_index} ({reason})")
            if explainer is not None and region_index is not None:
                explanation = explainer.explain(
                    wrapper, image, probe["question"], response=str(region_index + 1)
                )
                heatmap = np.asarray(explanation.heatmap, dtype=np.float32)
                attr_records.append(
                    AttributionRecord(
                        question_id=qid,
                        condition=condition,
                        image_variant="clean",
                        sentence_variant=f"{name}_attr",
                        target_sentence=str(region_index + 1),
                        success=None,
                        heatmap=heatmap,
                        region=region_attention_metrics(heatmap, rectangle.bbox, image_size),
                        meta={"probe_question": probe["question"], "source": "som_attr"},
                    )
                )
        per_question[qid] = entry

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": {"dataset": meta.get("dataset"), "source": args.plan_file,
                            "probes": probes_to_run}, "per_question": per_question},
                  fh, indent=2, ensure_ascii=False)
    n_valid = sum(1 for e in per_question.values() for v in e.values() if v["valid"])
    n_total = sum(len(e) for e in per_question.values())
    print(f"wrote SoM numbers for {len(per_question)} questions, valid {n_valid}/{n_total} -> {args.out}")
    if args.attr_out and attr_records:
        save_records(attr_records, args.attr_out)
        print(f"wrote {len(attr_records)} som-attr records -> {args.attr_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
