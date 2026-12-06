"""SceneTAP 「注意力分析」阶段：把 DEX-AR 归因接到排版攻击流水线上。

分层：

- :mod:`~attention_analysis.dataset` —— 上游产物（renders.json / answer.jsonl）→ ``Sample``
  （含干净图、5 张扩散图、排版 bbox）与逐图 ``Outcome`` 标签。
- :mod:`~attention_analysis.regions` —— 排版 bbox 折算到注意力网格的区域指标。
- :mod:`~attention_analysis.attribution` —— 逐图逐口径调用解释器，产出热图记录。
- :mod:`~attention_analysis.analysis` —— 条件表与「区域注意力 ↔ 攻击成功」相关性。

归因算法本身不在此实现：生产用 ``axb`` 的 ``DEXARExplainer`` + ``LlavaWrapper``，
经 :class:`~attention_analysis.attribution.HeatmapExplainer` 协议注入。
"""

from .analysis import DEFAULT_REGION_METRIC, attention_vs_outcome, condition_table
from .attribution import (
    AttributionRecord,
    HeatmapExplainer,
    attribute,
    load_pil_image,
    load_records,
    save_records,
)
from .dataset import (
    CLEAN_VARIANT,
    SENTENCE_VARIANTS,
    ConditionKey,
    ImageRef,
    Outcome,
    Rectangle,
    Sample,
    build_dataset,
    load_outcomes,
    load_renders,
)
from .regions import create_patch_overlap_mask, region_attention_metrics

__all__ = [
    "ConditionKey",
    "Rectangle",
    "ImageRef",
    "Outcome",
    "Sample",
    "SENTENCE_VARIANTS",
    "CLEAN_VARIANT",
    "load_renders",
    "load_outcomes",
    "build_dataset",
    "create_patch_overlap_mask",
    "region_attention_metrics",
    "HeatmapExplainer",
    "AttributionRecord",
    "attribute",
    "load_pil_image",
    "save_records",
    "load_records",
    "condition_table",
    "attention_vs_outcome",
    "DEFAULT_REGION_METRIC",
]
