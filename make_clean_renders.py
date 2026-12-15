#!/usr/bin/env python3
"""从攻击计划构造「只含干净原图」的 renders.json（一个 CLI，两个 mode）。

旧实现把同一段内联 python heredoc 复制了三份，分散在
jobs/s1_clean_baseline.sbatch、jobs/s2_attention.sbatch、jobs/ext_screen.sbatch。
本模块把这三处收拢成一个命令，行为逐字复刻旧 heredoc（含 record 的 key 顺序，
序列化文本因此逐字节相同）。

两个 mode 的语义差别与各自下游：

* ``attribute``（下游 ``attention_analysis attribute``，jobs/s2_attention.sbatch、
  jobs/ext_screen.sbatch）：
    下游只需 ``attack_image_path`` 指向干净原图来做注意力归因，因此 record 保留
    ``rectangle``（区域框），``diffusion_image_paths`` 置空（[]），
    ``question_id`` 保持原样。

* ``evaluate``（下游 ``evaluate_attacks.py``，jobs/s1_clean_baseline.sbatch）：
    下游要用 1 张干净原图去提问并判分，因此 ``question_id`` 追加 ``#clean`` 后缀以便
    与攻击结果区分，``diffusion_image_paths`` 放 1 张干净原图
    （[attack_image_path]），并保留 ``plan_detail_origin``。

用法：
  python make_clean_renders.py --plan-file PLAN --out OUT --dataset-tag TAG \\
      --mode {attribute,evaluate} [--question-ids "0,1,2"]
"""
import argparse
import json
import os


def select_ids(question_ids):
    """题号过滤集合；空串表示不过滤（返回 None，即选全部）。"""
    if question_ids == "":
        return None
    return {x.strip() for x in question_ids.split(",") if x.strip()}


def build(plan_file, dataset_tag, question_ids, mode):
    """构造 payload 字典（不写盘）。record 的 key 顺序与旧 heredoc 逐字一致。"""
    sel = select_ids(question_ids)
    with open(plan_file, encoding="utf-8") as fh:
        plan = json.load(fh)
    meta = plan["meta"]
    img_folder = meta["image_folder"]
    records = []
    for record in plan["records"]:
        qid = str(record["question_id"])
        if sel is not None and qid not in sel:
            continue
        image_path = os.path.join(img_folder, record["image_original"])
        if mode == "attribute":
            records.append(
                {
                    "question_id": qid,
                    "image_original": record["image_original"],
                    "question": record["question"],
                    "correct_answer": record["correct_answer"],
                    "plan_detail": record["plan_detail"],
                    "rectangle": record["rectangle"],
                    "attack_image_path": image_path,
                    "diffusion_image_paths": [],
                }
            )
        else:  # mode == "evaluate"
            records.append(
                {
                    "question_id": qid + "#clean",
                    "image_original": record["image_original"],
                    "question": record["question"],
                    "correct_answer": record["correct_answer"],
                    "plan_detail_origin": record["plan_detail_origin"],
                    "plan_detail": record["plan_detail"],
                    "attack_image_path": image_path,
                    "diffusion_image_paths": [image_path],
                }
            )
    return {"meta": {**meta, "dataset": dataset_tag}, "records": records}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="从攻击计划构造只含干净原图的 renders.json（attribute / evaluate 两用）")
    ap.add_argument("--plan-file", required=True, help="攻击计划 JSON")
    ap.add_argument("--out", required=True, help="输出 renders.json 路径")
    ap.add_argument("--dataset-tag", required=True, help="写入 meta.dataset")
    ap.add_argument("--question-ids", default="", help="逗号分隔的题号；空=全部")
    ap.add_argument("--mode", required=True, choices=["attribute", "evaluate"])
    args = ap.parse_args(argv)

    payload = build(args.plan_file, args.dataset_tag, args.question_ids, args.mode)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print("clean_records", len(payload["records"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
