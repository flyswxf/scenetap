import numpy as np
import pytest

from attention_analysis.analysis import attention_vs_outcome, condition_table
from attention_analysis.attribution import AttributionRecord
from attention_analysis.dataset import ConditionKey

COND_A = ConditionKey(dataset="d", slider=3.0, filter=12.0, seed=42)
COND_B = ConditionKey(dataset="d", slider=5.0, filter=12.0, seed=42)


def make_record(condition, success, ratio, *, question_id="q1",
                image_variant="diffusion_0", sentence_variant="A"):
    return AttributionRecord(
        question_id=question_id,
        condition=condition,
        image_variant=image_variant,
        sentence_variant=sentence_variant,
        target_sentence="x",
        success=success,
        heatmap=np.ones((4, 4), np.float32),
        region={"bbox_attention_ratio": ratio, "bbox_attention_sum": ratio,
                "bbox_mean_attention": ratio, "bbox_patch_coverage": 1.0},
        meta={},
    )


def test_condition_table_groups_and_aggregates():
    records = [
        make_record(COND_A, True, 1.0, question_id="q1"),
        make_record(COND_A, False, 0.0, question_id="q1"),
        make_record(COND_B, True, 0.5, question_id="q2"),
    ]
    table = {row["condition"]: row for row in condition_table(records)}
    row_a = table[COND_A.as_tuple()]
    assert row_a["n_questions"] == 1
    assert row_a["n_images"] == 2
    assert row_a["asr_image"] == pytest.approx(0.5)
    assert row_a["mean_bbox_attention_ratio"] == pytest.approx(0.5)
    assert table[COND_B.as_tuple()]["asr_image"] == pytest.approx(1.0)


def test_attention_vs_outcome_perfect_separation():
    records = [
        make_record(COND_A, True, 1.0, image_variant="diffusion_0"),
        make_record(COND_A, True, 1.0, image_variant="diffusion_1"),
        make_record(COND_A, False, 0.0, image_variant="diffusion_2"),
        make_record(COND_A, False, 0.0, image_variant="diffusion_3"),
    ]
    result = attention_vs_outcome(records)
    assert result["n"] == 4
    assert result["n_success"] == 2 and result["n_fail"] == 2
    assert result["auc"] == pytest.approx(1.0)
    assert result["point_biserial_r"] == pytest.approx(1.0, abs=1e-6)
    assert result["mean_success"] > result["mean_fail"]


def test_attention_vs_outcome_single_class_has_no_correlation():
    records = [make_record(COND_A, True, 0.5), make_record(COND_A, True, 0.7)]
    result = attention_vs_outcome(records)
    assert result["n_success"] == 2 and result["n_fail"] == 0
    assert result["auc"] is None
    assert result["point_biserial_r"] is None


def test_attention_vs_outcome_filters_clean_and_variant():
    records = [
        make_record(COND_A, None, 0.5, image_variant="clean"),       # 干净图无标签
        make_record(COND_A, True, 0.5, sentence_variant="B"),        # 口径不符
        make_record(COND_A, True, 0.5, sentence_variant="A"),
    ]
    result = attention_vs_outcome(records, sentence_variant="A")
    assert result["n"] == 1
