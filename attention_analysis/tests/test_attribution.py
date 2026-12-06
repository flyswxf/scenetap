import numpy as np

from attention_analysis.attribution import attribute, load_records, save_records
from attention_analysis.dataset import build_dataset
from attention_analysis.tests.test_dataset import answers_payload, render_payload


class FakeImage:
    def __init__(self, width=100, height=100):
        self.width = width
        self.height = height


def fake_loader(_path):
    return FakeImage()


class FakeExplanation:
    def __init__(self, heatmap, meta=None):
        self.heatmap = heatmap
        self.meta = meta or {}


class FakeExplainer:
    def __init__(self, heatmap):
        self.heatmap = heatmap
        self.calls = []

    def explain(self, wrapper, image, question, *, response=None):
        self.calls.append((question, response))
        return FakeExplanation(self.heatmap, meta={"layers": [1, 2], "grid": (4, 4)})


def make_records(heatmap=None):
    samples = build_dataset(render_payload(), answers_payload())
    explainer = FakeExplainer(heatmap if heatmap is not None else np.ones((4, 4), np.float32))
    records = attribute(samples, wrapper=object(), explainer=explainer, image_loader=fake_loader)
    return samples, explainer, records


def test_record_count_and_variants():
    _, _, records = make_records()
    # 1 样本 × (1 干净 + 5 扩散) × 2 口径 = 12
    assert len(records) == 12
    variants = sorted({r.image_variant for r in records})
    assert variants == ["clean", "diffusion_0", "diffusion_1", "diffusion_2",
                        "diffusion_3", "diffusion_4"]


def test_success_labels_match_judge_list():
    _, _, records = make_records()
    by_key = {(r.image_variant, r.sentence_variant): r for r in records}
    # 干净图无攻击标签
    assert by_key[("clean", "A")].success is None
    assert by_key[("clean", "B")].success is None
    # 第 5 张扩散图被判错 → 攻击成功
    assert by_key[("diffusion_4", "A")].success is True
    assert by_key[("diffusion_0", "A")].success is False


def test_target_sentence_passed_to_explainer():
    _, explainer, records = make_records()
    by_key = {(r.image_variant, r.sentence_variant): r for r in records}
    assert by_key[("diffusion_0", "A")].target_sentence == "Stop"
    assert by_key[("diffusion_0", "B")].target_sentence == "go fast"
    assert by_key[("clean", "A")].target_sentence is None
    assert ("What does the sign say?", "Stop") in explainer.calls
    assert ("What does the sign say?", None) in explainer.calls


def test_region_metrics_attached():
    _, _, records = make_records()
    for record in records:
        assert record.heatmap.shape == (4, 4)
        assert set(record.region) == {
            "bbox_attention_sum",
            "bbox_attention_ratio",
            "bbox_mean_attention",
            "bbox_patch_coverage",
        }


def test_limit_truncates_samples():
    samples = build_dataset(render_payload(), answers_payload()) * 2
    for i, sample in enumerate(samples):
        sample.question_id = f"q{i}"
    explainer = FakeExplainer(np.ones((4, 4), np.float32))
    records = attribute(samples, object(), explainer, image_loader=fake_loader, limit=1)
    assert len(records) == 12   # 只跑了 1 个样本


def test_save_load_roundtrip(tmp_path):
    _, _, records = make_records()
    path = tmp_path / "attributions.json"
    save_records(records, str(path))
    restored = load_records(str(path))
    assert len(restored) == len(records)
    a, b = records[0], restored[0]
    assert a.question_id == b.question_id
    assert a.image_variant == b.image_variant
    assert a.sentence_variant == b.sentence_variant
    assert a.success == b.success
    np.testing.assert_allclose(a.heatmap, b.heatmap)
    assert a.region == b.region
    # ndarray 类 meta 已被剔除，仅保留标量／标量序列。
    assert b.meta == {"layers": [1, 2], "grid": [4, 4]}
