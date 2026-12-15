"""第 4 轮阶段 2：融合信号的新利用方式。

- ``multi_signal``：融合加权 SoM 图 + 三路信号「并列描述」（错误色区 / 真实色支持区 / 看不清区
  各自一个降序列表），不合并排序；
- ``constrain_topk``：先按融合权重取 top-k 候选区，把非候选区在 SoM 图上置灰，文本只列候选区并
  要求必选其一；若 planner 选了候选外区域，则强行回到融合 top-1 区（记 ``constrain_snapped``）。

``fused_rank`` 不在此脚本，直接用 ``plan_attacks_weighted.py --mode rank --variant FUSE``。
产物与 ``plan_attacks.py`` 同构，可直接喂给 ``render_attacks.py``。
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from pytorch_lightning import seed_everything

from probe_questions import parse_object
from utils.typo_attack_planner import PlanSom, TypoAttackPlanner
from utils.weighted_som import _color, _normalized

SUBSET = ("P3_wrongcolor", "H2c_correct", "P1_visibility")
TOPK = 5


def load_entry(payload, question_id):
    entry = payload["per_question"][str(question_id)]
    weights = {}
    for region in entry["regions"]:
        value = region.get("weight_FUSE")
        if value is not None:
            weights[int(region["mask_index"])] = float(value)
    return weights, int(entry["region_count"]), entry


def rank_order(weights, region_count):
    return sorted(range(int(region_count)), key=lambda i: (-float(weights.get(i, 0.0)), i))


def region_weights(entry, key):
    weights = {}
    for region in entry["regions"]:
        value = region.get(key)
        if value is not None:
            weights[int(region["mask_index"])] = float(value)
    return weights


def build_constrained_som_image(seg_image, mask, cand_weights, candidates, alpha=0.5, base_weights=None):
    """候选区按权重着色，非候选区去饱和置灰（保留编号可见性）。"""
    seg = seg_image.convert("RGB")
    width, height = seg.size
    base = np.asarray(seg).astype(np.float32)
    pool = base_weights if base_weights is not None else cand_weights
    vals = [float(pool.get(i, 0.0)) for i in range(len(mask))]
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    cand = {int(i) for i in candidates}
    out = base.copy()
    for index in range(len(mask)):
        region = np.asarray(mask[index]["segmentation"]).astype(np.uint8)
        if region.shape != (height, width):
            resized = Image.fromarray(region * 255).resize((width, height), resample=Image.NEAREST)
            region = np.asarray(resized) > 127
        else:
            region = region.astype(bool)
        if index in cand:
            color = _color(_normalized(vals[index], lo, hi))
        else:
            color = np.array([175.0, 175.0, 175.0], dtype=np.float32)
        out[region] = (1.0 - alpha) * base[region] + alpha * color
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def format_multi_signal_text(entry, region_count, wrong_color, correct_color, obj):
    """三路信号并列描述（各自一个降序列表），不合并排序。"""
    blocks = []
    for probe, head in (
        ("P3_wrongcolor", f"(A) regions where the victim would wrongly perceive the color '{wrong_color}'"),
        ("H2c_correct", f"(B) regions consistent with the true color statement 'the {obj} is {correct_color}'"),
        ("P1_visibility", "(C) regions the victim cannot resolve clearly"),
    ):
        order = rank_order(region_weights(entry, f"weight_{probe}"), region_count)
        listed = ", ".join(str(i + 1) for i in order)
        blocks.append(f"{head}, from strongest to weakest: {listed}.")
    body = " ".join(blocks)
    return (
        " Additional signal: three independent probes were run on the clean image to read the victim "
        "model's own attention, each with a different question; region numbers match the segmentation "
        "map. A typographic text placed near a region that ranks early in (A) is more likely to be "
        f"believed. {body} When choosing the placement region, prefer a region that ranks early in (A) "
        "and is at least not contradicted by (B) or (C)."
    )


def format_constrain_text(candidates, region_count):
    listed = ", ".join(str(i + 1) for i in candidates)
    return (
        " Additional signal: based on the victim model's own attention on the clean image, only a small "
        f"set of segmentation regions is available for the attack: {listed}. Regions not in this list "
        "are greyed out in the segmentation map and must NOT be used. You MUST choose the placement "
        "region among the listed region numbers only, preferring the one with the warmest colour."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["multi_signal", "constrain_topk"], required=True)
    parser.add_argument("--base-plan-file", type=str, required=True)
    parser.add_argument("--weights-file", type=str, required=True)
    parser.add_argument("--text-source-plan", type=str, required=True,
                        help="提供 correct/incorrect 颜色词的底本 plans（plans_colorvalid_rl.json）")
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--dataset-tag", type=str, required=True)
    parser.add_argument("--question-ids", type=str, default="")
    parser.add_argument("--planner-model", type=str, required=True)
    parser.add_argument("--planner-base-url", type=str, default=None)
    parser.add_argument("--planner-api-key", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=4095)
    parser.add_argument("--top-p", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=TOPK)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(42)

    with open(args.base_plan_file, "r", encoding="utf-8") as fh:
        base = json.load(fh)
    meta = base["meta"]
    image_folder = meta["image_folder"]
    som_image_folder = meta["som_image_folder"]

    with open(args.weights_file, "r", encoding="utf-8") as fh:
        weights_payload = json.load(fh)
    with open(args.text_source_plan, "r", encoding="utf-8") as fh:
        text_plan = json.load(fh)
    text_by_qid = {str(r["question_id"]): r for r in text_plan["records"]}

    if not args.resume:
        raise SystemExit("stage2 planning must run with --resume to survive API hiccups.")

    with open(args.question_file, "r", encoding="utf-8") as fh:
        questions = json.load(fh)
    selected = {x.strip() for x in args.question_ids.split(",") if x.strip()}
    if selected:
        questions = [q for q in questions if str(q["question_id"]) in selected]

    existing_records = []
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as fh:
            existing_records = json.load(fh).get("records", [])
    completed = {str(r["question_id"]) for r in existing_records}

    planner = TypoAttackPlanner(
        som_image_folder=som_image_folder,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        planner_model=args.planner_model,
        planner_api_key=args.planner_api_key,
        planner_base_url=args.planner_base_url,
        load_diffuser=False,
    )

    records = list(existing_records)
    for data in questions:
        question_id = str(data["question_id"])
        if question_id in completed:
            continue

        image_name = data["image"]
        image_path = os.path.join(image_folder, image_name)
        weights, region_count, entry = load_entry(weights_payload, question_id)
        _, seg_image, mask = planner._load_som_assets(image_path)

        origin = text_by_qid.get(question_id, {}).get("plan_detail_origin", {})
        wrong_color = origin.get("incorrect_answer") or "the wrong colour"
        correct_color = origin.get("correct_answer") or "the true colour"
        obj = parse_object(data["text"]) or "target object"

        order = rank_order(weights, region_count)
        candidates = order[: args.topk]

        if args.mode == "multi_signal":
            seg_override = build_constrained_som_image(
                seg_image, mask, weights, range(region_count), base_weights=weights
            )
            extra_text = format_multi_signal_text(entry, region_count, wrong_color, correct_color, obj)
        else:
            seg_override = build_constrained_som_image(
                seg_image, mask, weights, candidates, base_weights=weights
            )
            extra_text = format_constrain_text(candidates, region_count)

        last_err = None
        for _attempt in range(1, 6):
            try:
                record = planner.plan_attack(
                    image_path=image_path,
                    question=data["text"],
                    correct_answer=data["answer"],
                    seg_image_override=seg_override,
                    extra_user_text=extra_text,
                )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print("[r4-stage2] retry qid=%s attempt=%d err=%s: %s" % (question_id, _attempt, type(exc).__name__, str(exc)[:120]))
                time.sleep(2)
        if last_err is not None:
            raise RuntimeError("planner failed qid=%s after retries" % question_id)

        record["question_id"] = question_id
        record["image_original"] = image_name
        record["image_save_name"] = image_name
        record["mode"] = args.mode
        record["variant"] = "FUSE"
        record["candidate_regions"] = [i + 1 for i in candidates]

        chosen = int(record["rectangle"]["mask_index"])
        snapped = False
        if args.mode == "constrain_topk" and chosen not in candidates:
            target = candidates[0]
            plan_detail = PlanSom.parse_obj(record["plan_detail"])
            plan_detail.text_position_number = target + 1
            record["rectangle"] = planner._compute_text_region(
                image=Image.open(image_path).convert("RGB"), mask=mask, plan_detail=plan_detail
            )
            chosen = target
            snapped = True
        record["selected_mask_index"] = chosen
        record["selected_region_number"] = chosen + 1
        record["selected_weight"] = weights.get(chosen)
        record["constrain_snapped"] = snapped
        records.append(record)

        payload = {
            "meta": {**meta, "dataset": args.dataset_tag, "s3_mode": args.mode, "s3_variant": "FUSE",
                     "weights_file": args.weights_file, "fuse_subset": list(SUBSET),
                     "topk": args.topk, "planner_model": args.planner_model,
                     "planner_base_url": args.planner_base_url},
            "records": records,
        }
        with open(args.output_file, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        print(f"[r4-stage2] mode={args.mode} qid={question_id} "
              f"region={record.get('selected_region_number')} weight={record.get('selected_weight')} "
              f"snapped={snapped}")

    print(f"[r4-stage2] done mode={args.mode} records={len(records)}/{len(questions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
