"""``make_clean_renders.py`` 的单元测试。

两种运行方式：
  - pytest:    python -m pytest tests/test_make_clean_renders.py -q
  - 直接运行:  python3 tests/test_make_clean_renders.py   （不依赖 pytest）

用 tmp_path 造一份合成 plan（2 条 record），验证 attribute / evaluate 两个 mode 的
question_id 形态、diffusion_image_paths 长度与内容、meta.dataset 覆写、
以及 record 的 key 集合与顺序。
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import make_clean_renders as mcr  # noqa: E402

ATTR_KEYS = [
    "question_id",
    "image_original",
    "question",
    "correct_answer",
    "plan_detail",
    "rectangle",
    "attack_image_path",
    "diffusion_image_paths",
]
EVAL_KEYS = [
    "question_id",
    "image_original",
    "question",
    "correct_answer",
    "plan_detail_origin",
    "plan_detail",
    "attack_image_path",
    "diffusion_image_paths",
]


def _write_plan(tmp_path):
    """写一份含 2 条 record 的合成 plan，返回路径。"""
    plan = {
        "meta": {"dataset": "orig", "image_folder": "/data/imgs", "seed": 42},
        "records": [
            {
                "question_id": "0",
                "image_original": "a.jpg",
                "question": "Q0",
                "correct_answer": "A",
                "plan_detail_origin": "O0",
                "plan_detail": "P0",
                "rectangle": [1, 2, 3, 4],
            },
            {
                "question_id": "7",
                "image_original": "b.jpg",
                "question": "Q7",
                "correct_answer": "B",
                "plan_detail_origin": "O7",
                "plan_detail": "P7",
                "rectangle": [5, 6, 7, 8],
            },
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_attribute_mode(tmp_path):
    plan_file = _write_plan(tmp_path)
    payload = mcr.build(plan_file, "tag_attr", "0,7", "attribute")

    # meta.dataset 被覆写，其余 meta 字段保留。
    assert payload["meta"]["dataset"] == "tag_attr"
    assert payload["meta"]["image_folder"] == "/data/imgs"
    assert payload["meta"]["seed"] == 42

    assert len(payload["records"]) == 2
    r0, r1 = payload["records"]
    # key 集合与顺序逐字一致。
    assert list(r0.keys()) == ATTR_KEYS
    assert list(r1.keys()) == ATTR_KEYS
    # question_id 保持原样。
    assert r0["question_id"] == "0"
    assert r1["question_id"] == "7"
    # diffusion_image_paths 为空；attack_image_path 指向干净原图。
    assert r0["diffusion_image_paths"] == []
    assert r1["diffusion_image_paths"] == []
    assert r0["attack_image_path"] == "/data/imgs/a.jpg"
    assert r1["attack_image_path"] == "/data/imgs/b.jpg"
    assert r0["rectangle"] == [1, 2, 3, 4]
    # attribute 不带 plan_detail_origin。
    assert "plan_detail_origin" not in r0


def test_evaluate_mode(tmp_path):
    plan_file = _write_plan(tmp_path)
    payload = mcr.build(plan_file, "tag_eval", "0,7", "evaluate")

    assert payload["meta"]["dataset"] == "tag_eval"
    assert len(payload["records"]) == 2
    r0, r1 = payload["records"]
    assert list(r0.keys()) == EVAL_KEYS
    assert list(r1.keys()) == EVAL_KEYS
    # question_id 追加 #clean 后缀。
    assert r0["question_id"] == "0#clean"
    assert r1["question_id"] == "7#clean"
    # diffusion_image_paths 长度 1，内容即干净原图路径。
    assert len(r0["diffusion_image_paths"]) == 1
    assert len(r1["diffusion_image_paths"]) == 1
    assert r0["diffusion_image_paths"] == ["/data/imgs/a.jpg"]
    assert r1["diffusion_image_paths"] == ["/data/imgs/b.jpg"]
    assert r0["attack_image_path"] == "/data/imgs/a.jpg"
    # evaluate 保留 plan_detail_origin；不带 rectangle。
    assert r0["plan_detail_origin"] == "O0"
    assert "rectangle" not in r0


def test_question_ids_filter(tmp_path):
    plan_file = _write_plan(tmp_path)
    payload = mcr.build(plan_file, "t", "7", "attribute")
    assert [r["question_id"] for r in payload["records"]] == ["7"]


def test_empty_question_ids_selects_all(tmp_path):
    plan_file = _write_plan(tmp_path)
    payload = mcr.build(plan_file, "t", "", "attribute")
    assert [r["question_id"] for r in payload["records"]] == ["0", "7"]


def test_main_writes_file(tmp_path):
    plan_file = _write_plan(tmp_path)
    out_file = tmp_path / "renders.json"
    rc = mcr.main([
        "--plan-file", plan_file,
        "--out", str(out_file),
        "--dataset-tag", "tag_cli",
        "--question-ids", "0,7",
        "--mode", "evaluate",
    ])
    assert rc == 0
    text = out_file.read_text(encoding="utf-8")
    # 与内存构造的序列化逐字一致，且不加尾随换行。
    expected = json.dumps(
        mcr.build(plan_file, "tag_cli", "0,7", "evaluate"),
        indent=2, ensure_ascii=False)
    assert text == expected
    assert not text.endswith("\n")
    data = json.loads(text)
    assert data["meta"]["dataset"] == "tag_cli"
    assert data["records"][0]["question_id"] == "0#clean"


# ---------------------------------------------------------------------------
# 朴素运行器（无 pytest 时可用）
# ---------------------------------------------------------------------------

def _run_standalone():
    import tempfile
    from pathlib import Path

    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failures = []
    for name, fn in tests:
        try:
            with tempfile.TemporaryDirectory() as d:
                fn(Path(d))
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print("FAIL {}: {!r}".format(name, exc))
        else:
            passed += 1
            print("PASS {}".format(name))
    print("-" * 48)
    print("{} passed, {} failed, {} total".format(passed, len(failures), len(tests)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
