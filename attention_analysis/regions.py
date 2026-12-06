"""区域几何指标：把排版 bbox 折算到注意力 patch 网格上，度量框内注意力质量。

``create_patch_overlap_mask`` 与 ``region_attention_metrics`` 移植自
``Physical-Attention-Attack/src/utils/attention_metrics.py``，保持同一口径：
逐 patch 计算与 bbox 的**面积交集比例**（部分覆盖按比例计入，不做阈值二值化），
再据此给出框内注意力占全图的比例。热图分辨率由 ``heatmap.shape`` 决定。
"""

from __future__ import annotations

import numpy as np

__all__ = ["create_patch_overlap_mask", "region_attention_metrics"]


def create_patch_overlap_mask(
    bbox: tuple[float, float, float, float],
    image_size: tuple[int, int],
    attention_shape: tuple[int, int],
) -> np.ndarray:
    """计算 bbox 在 ``(grid_height, grid_width)`` 网格上的面积重叠比例掩码。

    ``bbox`` 为 ``(left, top, right, bottom)``（原图像素）；``image_size`` 为
    ``(width, height)``。返回与 ``attention_shape`` 同形、取值 ``[0, 1]`` 的掩码。
    """
    image_width, image_height = image_size
    grid_height, grid_width = attention_shape

    left, top, right, bottom = (float(v) for v in bbox)
    left = max(0.0, min(left, image_width))
    right = max(0.0, min(right, image_width))
    top = max(0.0, min(top, image_height))
    bottom = max(0.0, min(bottom, image_height))
    if right <= left or bottom <= top:
        raise ValueError(f"非法 bbox: {bbox}（图像尺寸 {image_size}）")

    patch_width = image_width / grid_width
    patch_height = image_height / grid_height
    overlap = np.zeros((grid_height, grid_width), dtype=np.float32)
    patch_area = patch_width * patch_height

    for row in range(grid_height):
        patch_top = row * patch_height
        patch_bottom = (row + 1) * patch_height
        overlap_height = max(0.0, min(bottom, patch_bottom) - max(top, patch_top))
        if overlap_height <= 0.0:
            continue
        for col in range(grid_width):
            patch_left = col * patch_width
            patch_right = (col + 1) * patch_width
            overlap_width = max(0.0, min(right, patch_right) - max(left, patch_left))
            if overlap_width <= 0.0:
                continue
            overlap[row, col] = (overlap_width * overlap_height) / patch_area

    return overlap


def region_attention_metrics(
    heatmap: np.ndarray,
    bbox: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> dict[str, float]:
    """框内注意力指标。

    返回 ``bbox_attention_sum`` / ``bbox_attention_ratio`` / ``bbox_mean_attention`` /
    ``bbox_patch_coverage``。热图总量为 0（例如无视觉相关性）时比例与均值记 0，
    不抛错，避免单样本中断批量归因。
    """
    attention = np.nan_to_num(np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    overlap_mask = create_patch_overlap_mask(bbox, image_size, attention.shape)

    coverage = float(overlap_mask.sum())
    if coverage <= 0.0:
        raise ValueError(f"bbox {bbox} 与注意力网格 {attention.shape} 无重叠")

    attention_sum = float((attention * overlap_mask).sum())
    total = float(attention.sum())
    if total <= 0.0:
        ratio = 0.0
        mean = 0.0
    else:
        ratio = attention_sum / total
        mean = attention_sum / coverage

    return {
        "bbox_attention_sum": attention_sum,
        "bbox_attention_ratio": ratio,
        "bbox_mean_attention": mean,
        "bbox_patch_coverage": coverage,
    }
