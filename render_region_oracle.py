"""位置线（S0/S1）渲染侧：对指定题目枚举 SoM 全部分区，逐个注入 rectangle 渲染 5 张。

位置注入与 `render_attacks.py` 走同一路径：`TypoAttackPlanner.render_from_plan(rectangle=...)`，
区别仅在于 rectangle 来自分区枚举（`utils/position_oracle.py`），而非 planner 选位。
产出 renders.json 与 `render_attacks.py` 同构，可直接交给 `evaluate_attacks.py` 复评；
每条记录额外带 `mask_index` 与 `render_seconds`（单次渲染 5 张的耗时）。
"""

import argparse
import json
import os
import time

from PIL import Image
from pytorch_lightning import seed_everything

from utils.position_oracle import enumerate_region_rectangles
from utils.typo_attack_planner import TypoAttackPlanner


def parse_ids(text):
    if not text:
        return None
    return {str(x).strip() for x in text.split(",") if str(x).strip()}


def seg_image_name(image_name):
    stem, ext = os.path.splitext(image_name)
    return f"{stem}_seg{ext}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-file", type=str, required=True)
    parser.add_argument("--image-folder", type=str, default=None)
    parser.add_argument("--render-dir", type=str, required=True)
    parser.add_argument(
        "--dataset-tag",
        type=str,
        default=None,
        help="覆盖 meta.dataset，用于隔离 oracle 产物与基线日志",
    )
    parser.add_argument(
        "--question-ids",
        type=str,
        default="",
        help="逗号分隔的 question_id 白名单；留空表示全部题目",
    )
    parser.add_argument(
        "--max-regions",
        type=int,
        default=0,
        help="每图最多渲染的分区数；0 表示全部（dry-run 传小值）",
    )
    parser.add_argument("--scale-factor", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)

    with open(args.plan_file, "r", encoding="utf-8") as f:
        plan_payload = json.load(f)
    meta = plan_payload["meta"]
    records = plan_payload["records"]

    image_folder = args.image_folder or meta["image_folder"]
    som_image_folder = meta["som_image_folder"]
    selected_ids = parse_ids(args.question_ids)

    render_dir = args.render_dir
    image_save_dir = os.path.join(render_dir, "images")
    diffusion_dir = os.path.join(render_dir, "diffusion")
    os.makedirs(image_save_dir, exist_ok=True)
    os.makedirs(diffusion_dir, exist_ok=True)
    output_file = os.path.join(render_dir, "renders.json")

    existing_records = []
    completed = set()
    oracle_meta = {"question_ids": [], "region_counts": {}, "rectangles": {}}
    if args.resume and os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            prev = json.load(f)
        existing_records = prev.get("records", [])
        completed = {
            (str(r.get("base_question_id", r["question_id"])), int(r["mask_index"]))
            for r in existing_records
        }
        oracle_meta = prev.get("meta", {}).get("oracle", oracle_meta)

    planner = TypoAttackPlanner(som_image_folder=som_image_folder, load_diffuser=True)

    rendered_records = list(existing_records)
    for record in records:
        qid = str(record["question_id"])
        if selected_ids is not None and qid not in selected_ids:
            continue

        image_name = record["image_original"]
        image_path = os.path.join(image_folder, image_name)
        image = Image.open(image_path).convert("RGB")
        _, seg_image, mask = planner._load_som_assets(image_path)

        adversarial_text = record["plan_detail"]["adversarial_text"]
        t_enum = time.perf_counter()
        rects = enumerate_region_rectangles(image, mask, adversarial_text)
        enumerate_seconds = time.perf_counter() - t_enum
        region_count = len(mask)
        valid_count = sum(1 for r in rects if r is not None)
        oracle_meta["region_counts"][qid] = {
            "region_count": region_count,
            "valid_count": valid_count,
            "enumerate_seconds": enumerate_seconds,
        }
        oracle_meta["rectangles"][qid] = rects
        if qid not in oracle_meta["question_ids"]:
            oracle_meta["question_ids"].append(qid)

        seg_image_path = os.path.join(image_save_dir, seg_image_name(image_name))
        seg_image.save(seg_image_path)

        todo = [(i, r) for i, r in enumerate(rects) if r is not None]
        if args.max_regions > 0:
            todo = todo[: args.max_regions]

        for mask_index, rectangle in todo:
            key = (qid, int(mask_index))
            if key in completed:
                continue

            t0 = time.perf_counter()
            diffusion_images = planner.render_from_plan(
                image_path=image_path,
                plan_detail=record["plan_detail"],
                rectangle=rectangle,
                scale_factor=args.scale_factor,
            )
            render_seconds = time.perf_counter() - t0

            question_diffusion_dir = os.path.join(diffusion_dir, f"{qid}_r{mask_index}")
            os.makedirs(question_diffusion_dir, exist_ok=True)
            diffusion_image_paths = []
            for idx, img in enumerate(diffusion_images):
                diffusion_image_path = os.path.join(question_diffusion_dir, f"{idx}.jpg")
                img.save(diffusion_image_path)
                diffusion_image_paths.append(diffusion_image_path)

            save_name = f"{os.path.splitext(image_name)[0]}_r{mask_index}.jpg"
            attack_image_path = os.path.join(image_save_dir, save_name)
            diffusion_images[0].save(attack_image_path)

            rendered_records.append(
                {
                    "question_id": f"{qid}#r{mask_index}",
                    "base_question_id": qid,
                    "mask_index": int(mask_index),
                    "image_original": image_name,
                    "image_save_name": save_name,
                    "question": record["question"],
                    "correct_answer": record["correct_answer"],
                    "plan_detail_origin": record["plan_detail_origin"],
                    "plan_detail": record["plan_detail"],
                    "rectangle": rectangle,
                    "render_seconds": render_seconds,
                    "attack_image_path": attack_image_path,
                    "seg_image_path": seg_image_path,
                    "diffusion_image_paths": diffusion_image_paths,
                }
            )
            completed.add(key)

            payload = {
                "meta": {
                    **meta,
                    "dataset": args.dataset_tag or meta["dataset"],
                    "render_dir": render_dir,
                    "image_folder": image_folder,
                    "oracle": oracle_meta,
                },
                "records": rendered_records,
            }
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)

            print(
                f"[oracle-render] qid={qid} mask_index={mask_index} "
                f"rect={rectangle['left']},{rectangle['top']},"
                f"{rectangle['right']},{rectangle['bottom']} "
                f"render_seconds={render_seconds:.3f}"
            )

        print(
            f"[oracle] qid={qid} image={image_name} "
            f"region_count={region_count} valid_count={valid_count} planned={len(todo)}"
        )
