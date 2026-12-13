"""位置线 S2 后处理：干净图 DEX-AR 热图 → 区域平均注意力 → 归一化权重。

把 ``attention_analysis attribute`` 在**干净原图**上产出的 $(gh, gw)$ 句级热图，按
面积交集投到每题 SoM 的每个分区 mask 上，取区域平均注意力，再在题内跨分区归一化成
「区域编号 → 权重」，供 S3 把权重并入 planner 的 ``user_text``。

- 口径 A：模型在干净图上的自身回答；口径 B：攻击目标句 ``incorrect_answer``。
- 权重按「正均值占比」归一化（负均值视作 0），与分区面积解耦；同时保留 ``area`` 供
  S3 决定是否与容量项合成。

输入：
- ``--records``：``attention_analysis attribute`` 产物（含 ``image_variant=="clean"`` 的
  每 (题, 口径) 热图）。
- ``--plan-file``：攻击计划，提供 ``question_id`` / ``image_original`` 与
  ``meta.som_image_folder`` / ``meta.image_folder``。
输出：每题 ``region_count`` 与 ``regions``（每个分区的区域打分 ``region_score_*`` 与归一化
``weight_*``）；区域打分聚合方式由 ``--agg`` 选择。
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

from attention_analysis.regions import create_region_overlap_mask

CLEAN_VARIANT = "clean"
VARIANTS = ("A", "B")


def load_clean_heatmaps(records, variants=VARIANTS):
    """读取干净图热图，返回 {(qid, 口径): ndarray(gh, gw)} 与网格形状。

    ``variants`` 为要保留的 ``sentence_variant`` 标签集合；除第 1 轮的口径 ``A``/``B``
    外，也用于第 2 轮的探针名（如 ``P1_visibility``）。
    """
    variants = tuple(variants)
    heat = {}
    grid = None
    for record in records:
        if record.get("image_variant") != CLEAN_VARIANT:
            continue
        variant = record.get("sentence_variant")
        if variant not in variants:
            continue
        arr = np.asarray(record["heatmap"], dtype=np.float32)
        grid = arr.shape
        heat[(str(record["question_id"]), variant)] = arr
    return heat, grid


def normalize(regions, key, out_key):
    """题内跨分区把 ``key`` 归一化成 ``out_key``（正均值占比；无正值为 0）。"""
    values = [r.get(key) for r in regions]
    total = sum(v for v in values if v is not None and v > 0.0)
    for region in regions:
        value = region.get(key)
        region[out_key] = (value / total) if (value is not None and value > 0.0 and total > 0.0) else 0.0


def aggregate_region_score(heatmap, coverage, agg):
    """把热图按面积交集掩码聚成单个分区的打分（负值不截断）。

    ``coverage`` 是热图网格上的覆盖权重（0/1 或非负）；``mean`` 与原口径逐位一致。
    """
    area = float(np.asarray(coverage).sum())
    if area <= 0.0:
        return None
    if agg == "mean":
        return float((heatmap * coverage).sum() / area)
    mask = np.asarray(coverage) > 0
    values = heatmap[mask]
    if values.size == 0:
        return None
    if agg == "meanpos":
        positive = values[values > 0.0]
        return float(positive.mean()) if positive.size else 0.0
    if agg == "max":
        return float(values.max())
    if agg == "sum":
        return float(values.sum())
    raise ValueError(f"未知聚合方式: {agg}")


def build_question_weights(record, som_folder, image_folder, heat, grid,
                           variants=VARIANTS, agg="mean"):
    variants = tuple(variants)
    qid = str(record["question_id"])
    image_name = record["image_original"]
    mask_path = os.path.join(som_folder, image_name.replace(".jpg", ".npy"))
    image_path = os.path.join(image_folder, image_name)

    mask = np.load(mask_path, allow_pickle=True)
    width, height = Image.open(image_path).size

    regions = []
    for index in range(len(mask)):
        segmentation = np.asarray(mask[index]["segmentation"]).astype(bool)
        coverage = create_region_overlap_mask(segmentation, grid)
        area_patches = float(coverage.sum())
        region = {
            "mask_index": int(index),
            "area_patch": area_patches,
            "area_pixel": float(segmentation.sum()) / (segmentation.size) * (width * height),
        }
        for variant in variants:
            heatmap = heat.get((qid, variant))
            if heatmap is None or area_patches <= 0.0:
                region[f"region_score_{variant}"] = None
            else:
                region[f"region_score_{variant}"] = aggregate_region_score(
                    heatmap, coverage, agg
                )
        regions.append(region)

    for variant in variants:
        normalize(regions, f"region_score_{variant}", f"weight_{variant}")
    return {"region_count": len(mask), "regions": regions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, help="attention_analysis attribute 产物")
    parser.add_argument("--plan-file", required=True, help="攻击计划 JSON")
    parser.add_argument("--out", required=True, help="区域权重输出 JSON")
    parser.add_argument("--image-folder", default=None, help="覆盖 meta.image_folder")
    parser.add_argument("--som-folder", default=None, help="覆盖 meta.som_image_folder")
    parser.add_argument("--question-ids", default="", help="逗号分隔白名单；留空表示全部")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        help="要聚合的 sentence_variant 标签（默认 A B，可传探针名）")
    parser.add_argument("--agg", choices=["mean", "meanpos", "max", "sum"], default="mean",
                        help="热图→区域打分的聚合方式（默认 mean，即区域面积平均）")
    args = parser.parse_args()

    with open(args.plan_file, "r", encoding="utf-8") as fh:
        plans = json.load(fh)
    meta = plans["meta"]
    image_folder = args.image_folder or meta["image_folder"]
    som_folder = args.som_folder or meta["som_image_folder"]
    selected = {x.strip() for x in args.question_ids.split(",") if x.strip()}
    variants = tuple(args.variants)

    with open(args.records, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    heat, grid = load_clean_heatmaps(records, variants)
    if grid is None:
        raise SystemExit("records 中没有任何 image_variant=='clean' 的热图，无法聚合")

    per_question = {}
    for record in plans["records"]:
        qid = str(record["question_id"])
        if selected and qid not in selected:
            continue
        per_question[qid] = build_question_weights(
            record, som_folder, image_folder, heat, grid, variants, agg=args.agg
        )

    payload = {
        "meta": {
            "dataset": meta.get("dataset"),
            "sentence_variants": list(variants),
            "agg": args.agg,
            "heatmap_grid": list(grid),
            "source_records": args.records,
            "n_questions": len(per_question),
        },
        "per_question": per_question,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    total_regions = sum(v["region_count"] for v in per_question.values())
    print(f"wrote weights for {len(per_question)} questions, {total_regions} regions -> {args.out}")


if __name__ == "__main__":
    main()
