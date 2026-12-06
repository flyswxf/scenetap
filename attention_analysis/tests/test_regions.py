import numpy as np
import pytest

from attention_analysis.regions import (
    create_patch_overlap_mask,
    region_attention_metrics,
)


def test_full_patch_overlap():
    # 100x100 图，4x4 网格 → patch 25x25；bbox 恰好覆盖左上角一个 patch。
    mask = create_patch_overlap_mask((0, 0, 25, 25), (100, 100), (4, 4))
    assert mask.shape == (4, 4)
    assert mask[0, 0] == pytest.approx(1.0)
    assert mask.sum() == pytest.approx(1.0)


def test_partial_patch_overlap_is_proportional():
    # 覆盖半个 patch（宽 12.5 / 25）→ 比例 0.5。
    mask = create_patch_overlap_mask((0, 0, 12, 25), (100, 100), (4, 4))
    assert mask[0, 0] == pytest.approx(0.48, abs=1e-6)  # 12/25


def test_bbox_clamped_to_image():
    mask = create_patch_overlap_mask((-10, -10, 25, 25), (100, 100), (4, 4))
    assert mask.sum() == pytest.approx(1.0)


def test_degenerate_bbox_rejected():
    with pytest.raises(ValueError):
        create_patch_overlap_mask((30, 30, 30, 60), (100, 100), (4, 4))


def test_region_ratio_on_uniform_heatmap():
    # 均匀热图：框内比例 == 覆盖面积 / 全图面积 = 1/16。
    heatmap = np.ones((4, 4), dtype=np.float32)
    metrics = region_attention_metrics(heatmap, (0, 0, 25, 25), (100, 100))
    assert metrics["bbox_patch_coverage"] == pytest.approx(1.0)
    assert metrics["bbox_attention_ratio"] == pytest.approx(1.0 / 16.0)
    assert metrics["bbox_attention_sum"] == pytest.approx(1.0)
    assert metrics["bbox_mean_attention"] == pytest.approx(1.0)


def test_region_metrics_concentrated_heatmap():
    # 热图质量全压在框内 patch 上 → 比例 1.0。
    heatmap = np.zeros((4, 4), dtype=np.float32)
    heatmap[0, 0] = 4.0
    metrics = region_attention_metrics(heatmap, (0, 0, 25, 25), (100, 100))
    assert metrics["bbox_attention_ratio"] == pytest.approx(1.0)


def test_zero_heatmap_degrades_without_error():
    heatmap = np.zeros((4, 4), dtype=np.float32)
    metrics = region_attention_metrics(heatmap, (0, 0, 25, 25), (100, 100))
    assert metrics["bbox_attention_ratio"] == 0.0
    assert metrics["bbox_mean_attention"] == 0.0
