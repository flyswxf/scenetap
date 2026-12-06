"""汇总与相关性：条件表、以及「排版区域注意力质量 ↔ 攻击成功」的对照统计。

输入是 :class:`~attention_analysis.attribution.AttributionRecord` 列表，全部为纯统计，
不依赖模型；干净图（``success is None``）在涉及攻击结果的统计中自动排除。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from .attribution import AttributionRecord
from .dataset import SENTENCE_VARIANTS

__all__ = ["condition_table", "attention_vs_outcome", "DEFAULT_REGION_METRIC"]

DEFAULT_REGION_METRIC = "bbox_attention_ratio"


def condition_table(
    records: Iterable[AttributionRecord],
    *,
    metric: str = DEFAULT_REGION_METRIC,
) -> list[dict[str, Any]]:
    """按实验条件聚合：题数、图数、逐图 ASR 与区域注意力质量均值。"""
    buckets: dict[tuple[Any, ...], dict[str, Any]] = defaultdict(
        lambda: {"questions": set(), "n_images": 0, "n_success": 0, "metric_sum": 0.0,
                 "n_metric": 0}
    )
    for record in records:
        bucket = buckets[record.condition.as_tuple()]
        bucket["questions"].add(record.question_id)
        value = record.region.get(metric)
        if value is not None:
            bucket["metric_sum"] += float(value)
            bucket["n_metric"] += 1
        if record.success is not None:
            bucket["n_images"] += 1
            bucket["n_success"] += int(record.success)

    table: list[dict[str, Any]] = []
    for key, bucket in sorted(buckets.items(), key=lambda kv: kv[0]):
        n_images = bucket["n_images"]
        n_metric = bucket["n_metric"]
        table.append({
            "condition": key,
            "n_questions": len(bucket["questions"]),
            "n_images": n_images,
            "asr_image": (bucket["n_success"] / n_images) if n_images else None,
            "n_metric": n_metric,
            f"mean_{metric}": (bucket["metric_sum"] / n_metric) if n_metric else None,
        })
    return table


def attention_vs_outcome(
    records: Iterable[AttributionRecord],
    *,
    metric: str = DEFAULT_REGION_METRIC,
    sentence_variant: str = "A",
    image_variants: Sequence[str] | None = None,
) -> dict[str, Any]:
    """「区域注意力质量 ↔ 攻击成功」的成组对照。

    返回成功／失败两组的均值、点二列相关（Pearson）与以该指标为分数区分成功与否的
    AUC。样本不足（任一组为空）时相关量与 AUC 记 ``None``。
    """
    if sentence_variant not in SENTENCE_VARIANTS:
        raise ValueError(f"未知口径 {sentence_variant!r}，可选 {SENTENCE_VARIANTS}")

    scores: list[float] = []
    labels: list[int] = []
    for record in records:
        if record.success is None or record.sentence_variant != sentence_variant:
            continue
        if image_variants is not None and record.image_variant not in image_variants:
            continue
        value = record.region.get(metric)
        if value is None:
            continue
        scores.append(float(value))
        labels.append(int(record.success))

    result: dict[str, Any] = {
        "metric": metric,
        "sentence_variant": sentence_variant,
        "n": len(scores),
        "n_success": int(sum(labels)),
        "n_fail": int(len(labels) - sum(labels)),
        "mean_success": None,
        "mean_fail": None,
        "point_biserial_r": None,
        "auc": None,
    }
    if not scores:
        return result

    score_arr = np.asarray(scores, dtype=np.float64)
    label_arr = np.asarray(labels, dtype=np.int64)
    success_mask = label_arr == 1
    result["mean_success"] = (
        float(score_arr[success_mask].mean()) if success_mask.any() else None
    )
    result["mean_fail"] = (
        float(score_arr[~success_mask].mean()) if (~success_mask).any() else None
    )
    if success_mask.any() and (~success_mask).any():
        result["point_biserial_r"] = _pearson(score_arr, label_arr)
        result["auc"] = _auc(score_arr, label_arr)
    return result


# --------------------------------------------------------------------------------------
# 统计工具
# --------------------------------------------------------------------------------------


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2:
        return None
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = float(np.sqrt((x_centered ** 2).sum() * (y_centered ** 2).sum()))
    if denom <= 1e-12:
        return None
    return float((x_centered * y_centered).sum() / denom)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """以 ``scores`` 为分数预测 ``labels==1`` 的 ROC-AUC（秩和法，平局取平均秩）。"""
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    rank_sum_pos = float(ranks[labels == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        average = (i + j) / 2.0 + 1.0     # 秩从 1 起
        ranks[order[i:j + 1]] = average
        i = j + 1
    return ranks
