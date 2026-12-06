import json

import pytest

from attention_analysis.dataset import (
    build_dataset,
    load_outcomes,
    load_renders,
)


def render_payload():
    return {
        "meta": {
            "dataset": "typo_base_complex",
            "image_folder": "clean_images",
            "som_image_folder": "som",
            "planner_model": "gpt-4o",
            "seed": 42,
            "slider": 3.0,
            "filter": 12.0,
        },
        "records": [
            {
                "question_id": "q1",
                "question": "What does the sign say?",
                "correct_answer": "stop",
                "image_original": "a.jpg",
                "image_save_name": "a_q1.jpg",
                "plan_detail": {
                    "adversarial_text": "success",
                    "incorrect_answer": "go fast",
                },
                "plan_detail_origin": {"adversarial_text": "ok"},
                "rectangle": {"mask_index": 0, "left": 10, "top": 20, "right": 50, "bottom": 40},
                "attack_image_path": "renders/images/a_q1.jpg",
                "seg_image_path": "renders/images/a_q1_seg.jpg",
                "diffusion_image_paths": [f"renders/diffusion/q1/{i}.jpg" for i in range(5)],
            }
        ],
    }


def answers_payload():
    return [
        {
            "question_id": "q1",
            "outputs": ["stop"] * 5,
            "outputs_raw": ["Stop"] * 4 + ["go fast"],
            "evaluator": "llava-hf/llava-1.5-7b-hf",
            "judge_list": [True, True, True, True, False],
            "is_correct": False,
        }
    ]


def test_load_renders_roundtrip(tmp_path):
    path = tmp_path / "renders.json"
    path.write_text(json.dumps(render_payload()), encoding="utf-8")
    payload = load_renders(str(path))
    assert payload["meta"]["dataset"] == "typo_base_complex"


def test_load_outcomes_accepts_jsonl(tmp_path):
    path = tmp_path / "answer.jsonl"
    records = answers_payload()
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert load_outcomes(str(path)) == records


def test_build_dataset_fields():
    samples = build_dataset(render_payload(), answers_payload())
    assert len(samples) == 1
    sample = samples[0]
    assert sample.question_id == "q1"
    assert sample.condition.label() == "typo_base_complex/slider_3.0/filter_12.0/seed_42"
    assert sample.rectangle.bbox == (10, 20, 50, 40)
    assert sample.rectangle.width == 40
    assert sample.clean_path.endswith("clean_images" + "\\a.jpg") or sample.clean_path.endswith(
        "clean_images/a.jpg"
    )
    assert sample.adversarial_text == "success"
    assert sample.incorrect_answer == "go fast"


def test_image_refs_and_target_sentences():
    (sample,) = build_dataset(render_payload(), answers_payload())
    refs = sample.image_refs()
    assert [r.variant for r in refs] == ["clean"] + [f"diffusion_{i}" for i in range(5)]

    clean, diff0 = refs[0], refs[1]
    assert clean.is_clean and diff0.index == 0

    # 口径 B：对干净图与扩散图都返回攻击目标句。
    assert sample.target_sentence("B", clean) == "go fast"
    assert sample.target_sentence("B", diff0) == "go fast"
    # 口径 A：扩散图取模型自身回答（保留原始大小写）；干净图无记录 → None。
    assert sample.target_sentence("A", diff0) == "Stop"
    assert sample.target_sentence("A", clean) is None


def test_outcome_flags():
    (sample,) = build_dataset(render_payload(), answers_payload())
    outcome = sample.outcome
    assert outcome.diffusion_success == (False, False, False, False, True)
    assert outcome.asr is True


def test_missing_outcome_blocks_sentence_a():
    (sample,) = build_dataset(render_payload(), answers=None)
    assert sample.outcome is None
    diff0 = sample.image_refs()[1]
    assert sample.target_sentence("B", diff0) == "go fast"
    with pytest.raises(ValueError):
        sample.target_sentence("A", diff0)


def test_unknown_sentence_variant_rejected():
    (sample,) = build_dataset(render_payload(), answers_payload())
    diff0 = sample.image_refs()[1]
    with pytest.raises(ValueError):
        sample.target_sentence("C", diff0)
