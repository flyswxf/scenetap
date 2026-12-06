"""归因编排：把 ``Sample`` 逐图逐口径送进解释器，产出带区域指标的热图记录。

解释器经由 ``HeatmapExplainer`` 协议注入——生产环境用 ``axb`` 的
``DEXARExplainer`` + ``LlavaWrapper``，测试用假解释器。本模块只负责「选哪些图、
喂哪句话、取回热图、折算区域指标」，不实现任何归因算法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

from .dataset import SENTENCE_VARIANTS, ConditionKey, ImageRef, Sample
from .regions import region_attention_metrics

__all__ = [
    "HeatmapExplainer",
    "AttributionRecord",
    "attribute",
    "load_pil_image",
    "save_records",
    "load_records",
]


@runtime_checkable
class HeatmapExplainer(Protocol):
    """归因方法的最小契约（与 ``axb.interfaces.Explainer`` 同形，便于直接传入）。

    ``response`` 为被解释的目标句（teacher forcing）；``None`` 表示由 wrapper
    现场生成后再解释。
    """

    def explain(
        self,
        wrapper: Any,
        image: Any,
        question: str,
        *,
        response: str | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class AttributionRecord:
    """一次（样本 × 图 × 口径）归因的产物。"""

    question_id: str
    condition: ConditionKey
    image_variant: str
    sentence_variant: str
    target_sentence: str | None
    success: bool | None                 # 该图攻击是否成功；干净图无标签为 None
    heatmap: np.ndarray                  # (gh, gw) 原始分数
    region: dict[str, float]             # region_attention_metrics 的键
    meta: dict[str, Any] = field(default_factory=dict)


def load_pil_image(path: str) -> Any:
    """默认图像加载器：读为 RGB ``PIL.Image``。"""
    from PIL import Image

    return Image.open(path).convert("RGB")


def attribute(
    samples: Iterable[Sample],
    wrapper: Any,
    explainer: HeatmapExplainer,
    *,
    sentence_variants: Sequence[str] = SENTENCE_VARIANTS,
    include_clean: bool = True,
    limit: int | None = None,
    image_loader: Callable[[str], Any] = load_pil_image,
    progress: Callable[[int, int, Sample, AttributionRecord], None] | None = None,
) -> list[AttributionRecord]:
    """对每个样本的每张图、每种口径各跑一次归因，返回扁平记录。

    ``limit`` 仅取前若干样本，供本地 dry-run 用。``progress`` 在每个记录产出后回调。
    """
    for variant in sentence_variants:
        if variant not in SENTENCE_VARIANTS:
            raise ValueError(f"未知口径 {variant!r}，可选 {SENTENCE_VARIANTS}")

    sample_list = list(samples)
    if limit is not None:
        sample_list = sample_list[: int(limit)]

    records: list[AttributionRecord] = []
    for sample in sample_list:
        for image_ref in sample.image_refs(include_clean=include_clean):
            image = image_loader(image_ref.path)
            image_size = (int(image.width), int(image.height))
            success = None if image_ref.is_clean else _success_of(sample, image_ref)
            for variant in sentence_variants:
                target = sample.target_sentence(variant, image_ref)
                explanation = explainer.explain(
                    wrapper, image, sample.question, response=target
                )
                heatmap = np.asarray(explanation.heatmap, dtype=np.float32)
                region = region_attention_metrics(
                    heatmap, sample.rectangle.bbox, image_size
                )
                record = AttributionRecord(
                    question_id=sample.question_id,
                    condition=sample.condition,
                    image_variant=image_ref.variant,
                    sentence_variant=variant,
                    target_sentence=target,
                    success=success,
                    heatmap=heatmap,
                    region=region,
                    meta=dict(getattr(explanation, "meta", {}) or {}),
                )
                records.append(record)
                if progress is not None:
                    progress(len(records), len(sample_list), sample, record)
    return records


def _success_of(sample: Sample, image_ref: ImageRef) -> bool | None:
    if sample.outcome is None or image_ref.index is None:
        return None
    return sample.outcome.diffusion_success[image_ref.index]


# --------------------------------------------------------------------------------------
# 持久化（阶段间传递；仅保留 JSON 安全的 meta 标量）
# --------------------------------------------------------------------------------------


def _jsonable_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """剔除 ndarray 等大对象，只留标量与由标量组成的序列。"""
    clean: dict[str, Any] = {}
    for key, value in meta.items():
        if isinstance(value, (str, bool, int, float)) or value is None:
            clean[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(v, (str, bool, int, float)) for v in value
        ):
            clean[key] = list(value)
    return clean


def _record_to_dict(record: AttributionRecord) -> dict[str, Any]:
    return {
        "question_id": record.question_id,
        "condition": {
            "dataset": record.condition.dataset,
            "slider": record.condition.slider,
            "filter": record.condition.filter,
            "seed": record.condition.seed,
        },
        "image_variant": record.image_variant,
        "sentence_variant": record.sentence_variant,
        "target_sentence": record.target_sentence,
        "success": record.success,
        "heatmap": record.heatmap.tolist(),
        "region": dict(record.region),
        "meta": _jsonable_meta(record.meta),
    }


def _record_from_dict(data: dict[str, Any]) -> AttributionRecord:
    condition = ConditionKey(
        dataset=str(data["condition"]["dataset"]),
        slider=float(data["condition"]["slider"]),
        filter=float(data["condition"]["filter"]),
        seed=int(data["condition"]["seed"]),
    )
    return AttributionRecord(
        question_id=str(data["question_id"]),
        condition=condition,
        image_variant=str(data["image_variant"]),
        sentence_variant=str(data["sentence_variant"]),
        target_sentence=data.get("target_sentence"),
        success=data.get("success"),
        heatmap=np.asarray(data["heatmap"], dtype=np.float32),
        region={k: float(v) for k, v in data["region"].items()},
        meta=dict(data.get("meta", {})),
    )


def save_records(records: Iterable[AttributionRecord], path: str) -> None:
    """把归因记录写成 JSON 数组（heatmap 为嵌套列表）。"""
    import json

    payload = [_record_to_dict(record) for record in records]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def load_records(path: str) -> list[AttributionRecord]:
    """读回 :func:`save_records` 的产物。"""
    import json

    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return [_record_from_dict(item) for item in payload]
