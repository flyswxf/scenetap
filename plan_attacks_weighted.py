"""位置线 S2/S3：以不同形式把注意力区域信号并入 planner 选位（登录节点，需外网）。

模式（``--mode``）：
- ``baseline``：不加任何信号，用原 SoM 分割图——同模型对照基线；
- ``weight``：加权 SoM 图 + 「编号 -> 权重」数值文本（原权重呈现）；
- ``rank``：加权 SoM 图 + 「按权重降序的编号列表」文本（排序 + 理由）；
- ``weight_area``：加权 SoM 图 + 权重数值文本 + 「面积 / 长宽比」文本（加容量）。

产物与 ``plan_attacks.py`` 同构，可直接喂给 ``render_attacks.py`` 渲染。
"""

import argparse
import json
import os

from pytorch_lightning import seed_everything

from utils.typo_attack_planner import TypoAttackPlanner
from utils.weighted_som import (
    build_weighted_som_image,
    format_area_text,
    format_rank_text,
    format_weights_text,
    region_area_stats,
)


def build_image_save_name(image_name):
    return image_name


def load_question_weights(weights_path, question_id, variant):
    """从权重文件取单题的区域权重：``mask_index -> weight``（附该题 entry 供容量呈现）。"""
    with open(weights_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    entry = payload["per_question"][str(question_id)]
    key = f"weight_{variant}"
    weights = {}
    for region in entry["regions"]:
        value = region.get(key)
        if value is not None:
            weights[int(region["mask_index"])] = float(value)
    return weights, int(entry["region_count"]), entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "weight", "rank", "weight_area"], required=True)
    parser.add_argument("--variant", type=str, default="B")
    parser.add_argument("--base-plan-file", type=str, required=True,
                        help="已存在的 plans 文件，用于继承 image_folder / som_image_folder / 数据集等 meta")
    parser.add_argument("--weights-file", type=str, default=None,
                        help="S2 权重文件（mode=weight 必填）")
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--dataset-tag", type=str, required=True,
                        help="写入产物 meta.dataset，决定渲染/复评落盘目录（各臂须唯一）")
    parser.add_argument("--question-ids", type=str, default="",
                        help="逗号分隔白名单（严格样本口径，如 0..49）；留空表示全部")
    parser.add_argument("--planner-model", type=str, required=True)
    parser.add_argument("--planner-base-url", type=str, default=None)
    parser.add_argument("--planner-api-key", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=4095)
    parser.add_argument("--top_p", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(42)

    with open(args.base_plan_file, "r", encoding="utf-8") as fh:
        base = json.load(fh)
    meta = base["meta"]
    image_folder = meta["image_folder"]
    som_image_folder = meta["som_image_folder"]
    dataset = meta["dataset"]

    if not args.resume:
        raise SystemExit("S3 planning must run with --resume to survive API hiccups/resubmits.")

    if args.mode != "baseline" and not args.weights_file:
        raise SystemExit("--weights-file is required when --mode is not baseline")

    with open(args.question_file, "r", encoding="utf-8") as fh:
        questions = json.load(fh)
    selected = {x.strip() for x in args.question_ids.split(",") if x.strip()}
    if selected:
        questions = [q for q in questions if str(q["question_id"]) in selected]

    existing_records = []
    completed = set()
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

        seg_override = None
        extra_text = ""
        chosen_weight = None
        region_count = None
        if args.mode != "baseline":
            weights, region_count, entry = load_question_weights(
                args.weights_file, question_id, args.variant
            )
            _, seg_image, mask = planner._load_som_assets(image_path)
            seg_override = build_weighted_som_image(seg_image, mask, weights)
            if args.mode == "weight":
                extra_text = format_weights_text(weights, region_count)
            elif args.mode == "rank":
                extra_text = format_rank_text(weights, region_count)
            elif args.mode == "weight_area":
                extra_text = format_weights_text(weights, region_count)
                extra_text += format_area_text(
                    region_area_stats(entry, mask, region_count)
                )

        record = planner.plan_attack(
            image_path=image_path,
            question=data["text"],
            correct_answer=data["answer"],
            seg_image_override=seg_override,
            extra_user_text=extra_text,
        )
        record["question_id"] = question_id
        record["image_original"] = image_name
        record["image_save_name"] = build_image_save_name(image_name)
        record["mode"] = args.mode
        record["variant"] = args.variant if args.mode != "baseline" else None
        if args.mode != "baseline":
            mask_index = int(record["rectangle"]["mask_index"])
            record["selected_mask_index"] = mask_index
            record["selected_region_number"] = mask_index + 1
            record["selected_weight"] = chosen_weight = weights.get(mask_index)
        records.append(record)

        payload = {
            "meta": {**meta, "dataset": args.dataset_tag, "s3_mode": args.mode, "s3_variant": args.variant,
                     "weights_file": args.weights_file, "planner_model": args.planner_model,
                     "planner_base_url": args.planner_base_url},
            "records": records,
        }
        with open(args.output_file, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        print(f"[plan-s3] mode={args.mode} qid={question_id} "
              f"region={record.get('selected_region_number')} weight={chosen_weight}")
