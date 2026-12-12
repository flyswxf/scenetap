"""第 2 轮：在**干净原图**上跑定位问答 / 反事实句探针，产出与 S2 同格式的归因记录。

流程：读攻击计划 → 逐题用 :mod:`probe_questions` 生成探针问法（干净图分支）→ 对干净原图
调 DEX-AR（``response=None`` 时由 wrapper 现场生成，``response`` 给定时为 teacher forcing）
→ 得 $(gh,gw)$ 句级热图 → 存成 ``attention_analysis`` 记录格式，字段 ``sentence_variant``
直接写探针名，便于 :mod:`aggregate_region_weights` 复用。

用法（在 scenetap 根目录、paa 环境）：

    python probe_attention.py --plan-file attack_plans/color_r0_plans_50.json \
        --out attention_out/s0probe/records.json --question-ids 5,7,8,17,42 \
        --probes P1_visibility P2_target P3_wrongcolor NEG_target H2c_correct H2w_wrong
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import numpy as np

from attention_analysis.attribution import (
    AttributionRecord,
    load_pil_image,
    save_records,
)
from attention_analysis.dataset import ConditionKey, Rectangle
from attention_analysis.regions import region_attention_metrics
from probe_questions import PROBE_ORDER, build_probes


def _selected_ids(text: str) -> set[str]:
    return {x.strip() for x in text.split(",") if x.strip()}


def _neg_objects(records: list[dict], selected: set[str]) -> dict[str, str]:
    """给每道题指定一个「别人的目标物体」作负对照（按选中题序循环取下一题）。"""
    ordered = [r for r in records if str(r["question_id"]) in selected]
    fields = [build_probes(r)["_fields"]["object"] for r in ordered]
    mapping: dict[str, str] = {}
    n = len(ordered)
    for i, record in enumerate(ordered):
        other = next((fields[(i + k) % n] for k in range(1, n) if fields[(i + k) % n]), None)
        if other:
            mapping[str(record["question_id"])] = other
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--question-ids", required=True, help="逗号分隔白名单")
    parser.add_argument("--probes", nargs="+", default=list(PROBE_ORDER))
    parser.add_argument("--image-folder", default=None)
    parser.add_argument("--explainer", default="dexar")
    parser.add_argument("--layer-index", type=int, default=-10)
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    try:
        from axb.interfaces import get_explainer
        from axb.models.vlm import LlavaWrapper
    except ImportError as exc:
        raise SystemExit(f"probe_attention 需要 axb：{exc}")
    importlib.import_module(f"axb.explainers.{args.explainer}")

    payload = json.load(open(args.plan_file, encoding="utf-8"))
    meta = payload["meta"]
    condition = ConditionKey.from_meta(meta)
    image_folder = args.image_folder or meta["image_folder"]
    selected = _selected_ids(args.question_ids)
    probes_to_run = [p for p in args.probes if p in PROBE_ORDER]
    neg_map = _neg_objects(payload["records"], selected)

    wrapper = LlavaWrapper(args.model, device=args.device)
    explainer = get_explainer(args.explainer, layer_index=args.layer_index)

    records = []
    skipped = []
    for record in payload["records"]:
        qid = str(record["question_id"])
        if qid not in selected:
            continue
        probes = build_probes(record, neg_object=neg_map.get(qid))
        image_path = os.path.join(image_folder, record["image_original"])
        image = load_pil_image(image_path)
        image_size = (int(image.width), int(image.height))
        rectangle = Rectangle.from_record(record["rectangle"])
        for name in probes_to_run:
            probe = probes[name]
            if not probe["valid"]:
                skipped.append({"question_id": qid, "probe": name, "reason": probe["invalid_reason"]})
                print(f"[skip] q={qid} {name}: {probe['invalid_reason']}")
                continue
            # response=None 的探针：先贪心生成一次拿到回答文本（与 explain 内部生成同口径，
            # 因为解码参数固定为贪心），再以 teacher forcing 送入 explain。
            if probe["response"] is None:
                answer = wrapper.generate(image, probe["question"])
                response_to_use = answer
            else:
                answer = probe["response"]
                response_to_use = probe["response"]
            explanation = explainer.explain(
                wrapper, image, probe["question"], response=response_to_use
            )
            heatmap = np.asarray(explanation.heatmap, dtype=np.float32)
            region = region_attention_metrics(heatmap, rectangle.bbox, image_size)
            records.append(
                AttributionRecord(
                    question_id=qid,
                    condition=condition,
                    image_variant="clean",
                    sentence_variant=name,
                    target_sentence=response_to_use,
                    success=None,
                    heatmap=heatmap,
                    region=region,
                    meta={
                        "probe_question": probe["question"],
                        "probe_response": response_to_use,
                        "generated": (probe["response"] is None),
                    },
                )
            )
            zero = bool(np.allclose(heatmap, 0.0))
            print(f"[ok] q={qid} {name} zero={zero} answer={answer[:80]!r}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_records(records, args.out)
    with open(args.out.replace(".json", "_skipped.json"), "w", encoding="utf-8") as fh:
        json.dump(skipped, fh, indent=2, ensure_ascii=False)
    print(f"wrote {len(records)} records -> {args.out}  (skipped {len(skipped)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
