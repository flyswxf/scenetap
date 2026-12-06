"""注意力分析阶段 CLI：``python -m attention_analysis <stage>``。

三个阶段互相解耦，按流水线顺序执行，产物落盘以便分机／分环境跑：

- ``dataset``：renders.json（+ answer.jsonl）→ 样本摘要，不碰模型，供 dry-run 体检。
- ``attribute``：在样本上跑解释器（默认 ``axb`` 的 DEX-AR）→ 归因记录。
- ``analyze``：归因记录 → 条件表与「区域注意力 ↔ 攻击成功」相关性。
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .analysis import attention_vs_outcome, condition_table
from .attribution import attribute, load_records, save_records
from .dataset import SENTENCE_VARIANTS, build_dataset, load_outcomes, load_renders


def _load_samples(args: argparse.Namespace):
    render_payload = load_renders(args.render_file)
    answers = load_outcomes(args.answers_file) if args.answers_file else None
    return build_dataset(render_payload, answers, image_dir=args.image_dir)


def _run_dataset(args: argparse.Namespace) -> int:
    samples = _load_samples(args)
    n_with_outcome = sum(1 for s in samples if s.outcome is not None)
    print(f"samples={len(samples)}  with_outcome={n_with_outcome}")
    for sample in samples[: args.limit] if args.limit else samples:
        n_images = len(sample.diffusion_paths) + 1
        print(
            f"  q={sample.question_id}  images={n_images}  "
            f"bbox={sample.rectangle.bbox}  adv={sample.adversarial_text!r}"
        )
    return 0


def _run_attribute(args: argparse.Namespace) -> int:
    try:
        import importlib

        from axb.interfaces import get_explainer
        from axb.models.vlm import LlavaWrapper
    except ImportError as exc:
        raise SystemExit(
            "attribute 阶段需要 axb（pip install -e <attn-xai-baselines>）；"
            f"导入失败：{exc}"
        )

    # axb 的解释器靠「导入模块」触发注册（``axb.explainers/__init__.py`` 不主动导入子模块），
    # 故此处按名导入一次，使 ``--explainer`` 指向的实现被登记进注册表。
    try:
        importlib.import_module(f"axb.explainers.{args.explainer}")
    except ImportError as exc:
        raise SystemExit(f"无法导入解释器模块 axb.explainers.{args.explainer}：{exc}")

    samples = _load_samples(args)
    wrapper = LlavaWrapper(args.model, device=args.device)
    explainer = get_explainer(args.explainer, layer_index=args.layer_index)

    def progress(done: int, total: int, sample, record) -> None:
        print(f"[{done}] q={sample.question_id} {record.image_variant} "
              f"口径{record.sentence_variant} success={record.success}")

    records = attribute(
        samples,
        wrapper,
        explainer,
        sentence_variants=tuple(args.sentence_variants),
        include_clean=not args.no_clean,
        limit=args.limit,
        progress=progress,
    )
    save_records(records, args.out)
    print(f"wrote {len(records)} attribution records -> {args.out}")
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    records = load_records(args.records)
    print(f"records={len(records)}")
    print("--- condition table ---")
    for row in condition_table(records, metric=args.metric):
        print(row)
    print("--- attention vs outcome ---")
    print(attention_vs_outcome(
        records,
        metric=args.metric,
        sentence_variant=args.sentence_variant,
    ))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m attention_analysis")
    subparsers = parser.add_subparsers(dest="stage", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--render-file", required=True, help="renders.json 路径")
        sub.add_argument("--answers-file", default=None, help="evaluate_attacks.py 产出的 answer.jsonl")
        sub.add_argument("--image-dir", default=None, help="干净图目录（默认取 meta.image_folder）")

    dataset = subparsers.add_parser("dataset", help="样本摘要（dry-run）")
    add_common(dataset)
    dataset.add_argument("--limit", type=int, default=None)
    dataset.set_defaults(func=_run_dataset)

    attribute_cmd = subparsers.add_parser("attribute", help="跑解释器产出归因记录")
    add_common(attribute_cmd)
    attribute_cmd.add_argument("--out", required=True, help="归因记录输出 JSON")
    attribute_cmd.add_argument("--explainer", default="dexar", help="axb 注册的解释器名")
    attribute_cmd.add_argument("--layer-index", type=int, default=-10, help="DEX-AR 起始层深度")
    attribute_cmd.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    attribute_cmd.add_argument("--device", default=None)
    attribute_cmd.add_argument(
        "--sentence-variants", nargs="+", default=list(SENTENCE_VARIANTS),
        choices=list(SENTENCE_VARIANTS),
    )
    attribute_cmd.add_argument("--no-clean", action="store_true", help="只跑 5 张扩散图，跳过干净图")
    attribute_cmd.add_argument("--limit", type=int, default=None, help="只跑前 N 个样本（dry-run）")
    attribute_cmd.set_defaults(func=_run_attribute)

    analyze = subparsers.add_parser("analyze", help="条件表与相关性")
    analyze.add_argument("--records", required=True, help="attribute 阶段产出的 JSON")
    analyze.add_argument("--metric", default="bbox_attention_ratio")
    analyze.add_argument("--sentence-variant", default="A", choices=list(SENTENCE_VARIANTS))
    analyze.set_defaults(func=_run_analyze)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
