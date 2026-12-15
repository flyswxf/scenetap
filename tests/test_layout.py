"""``utils/layout.py`` 的单元测试。

两种运行方式：
  - pytest:    python -m pytest tests/test_layout.py -q
  - 直接运行:  python3 tests/test_layout.py   （不依赖 pytest）

逐字比较以集群默认根为基准；所有目录用例都用 ``override`` 显式传根，
避免受（可能已被外部设置的）SCENETAP_ROOT 影响。
"""
import contextlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils import layout  # noqa: E402

try:
    import pytest
except ImportError:  # pytest 不可用时退化为模块末尾的朴素运行器
    pytest = None

# 逐字比较的基准根（集群默认根）。
BASE = "/public/home/yhhao/wyf/scenetap"
_ENV = "SCENETAP_ROOT"


@contextlib.contextmanager
def _env(**kv):
    """临时设置/删除环境变量，退出时恢复；用于隔离 SCENETAP_ROOT。"""
    old = {}
    for k, v in kv.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _raises_value_error(fn):
    if pytest is not None:
        with pytest.raises(ValueError):
            fn()
        return
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("期望抛出 ValueError，但未抛出")


# ---------------------------------------------------------------------------
# 1. 条件后缀顺序（回归点：两者顺序必须不同）
# ---------------------------------------------------------------------------

def test_run_cond_order():
    run = layout.Run()
    assert run.cond() == "slider_3.0/filter_12.0/seed_42"
    assert run.cond_som() == "slider_3.0/seed_42/filter_12.0"
    assert run.cond() != run.cond_som()


# ---------------------------------------------------------------------------
# 2. 数值格式化
# ---------------------------------------------------------------------------

def test_numeric_formatting():
    assert layout._tag("slider", 3.0) == "slider_3.0"
    assert layout._tag("filter", 12.0) == "filter_12.0"
    assert layout._tag("seed", 42) == "seed_42"
    run = layout.Run(slider=3.0, filter=12.0, seed=42)
    assert run.cond() == "slider_3.0/filter_12.0/seed_42"
    assert run.cond_som() == "slider_3.0/seed_42/filter_12.0"


# ---------------------------------------------------------------------------
# 3. 逐字相等的目录/文件路径
# ---------------------------------------------------------------------------

def test_renders_dir_with_cond():
    assert layout.renders_dir(layout.Run("s1", "typo_base_color_oracle"), override=BASE) == (
        BASE + "/attack_renders/s1/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("s1_victim", "bakllava-v1"), override=BASE) == (
        BASE + "/attack_renders/s1_victim/bakllava-v1/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("ext2", "typo_base_color_oracle"), override=BASE) == (
        BASE + "/attack_renders/ext2/typo_base_color_oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("50", "typo_base_color"), override=BASE) == (
        BASE + "/attack_renders/50/typo_base_color/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run(None, "typo_base_color"), override=BASE) == (
        BASE + "/attack_renders/typo_base_color/slider_3.0/filter_12.0/seed_42")


def test_renders_dir_without_cond():
    assert layout.renders_dir(layout.Run("s2", "typo_base_color_clean"),
                              cond=False, override=BASE) == (
        BASE + "/attack_renders/s2/typo_base_color_clean")
    assert layout.renders_dir(layout.Run("s1_clean", None), cond=False, override=BASE) == (
        BASE + "/attack_renders/s1_clean")


def test_som_dir():
    assert layout.som_dir("typo_base_color_v195", override=BASE) == (
        BASE + "/som_images/typo_base_color_v195/slider_3.0/seed_42/filter_12.0")


def test_eval_dir():
    assert layout.eval_dir("llava", "llava-1.5-7b", "typo_base_color_s1", override=BASE) == (
        BASE + "/log_llava/llava-1.5-7b/typo_base_color_s1"
        "/SceneTAP/slider_3.0/filter_12.0/seed_42")
    assert layout.eval_dir("victim", "paligemma-3b", "typo_base_color_ext", override=BASE) == (
        BASE + "/log_victim/paligemma-3b/typo_base_color_ext"
        "/SceneTAP/slider_3.0/filter_12.0/seed_42")
    assert layout.eval_dir("api", "qwen3.7-plus", "typo_base_color", override=BASE) == (
        BASE + "/log/qwen3.7-plus/typo_base_color/SceneTAP/slider_3.0/filter_12.0/seed_42")


def test_answer_file():
    assert layout.answer_file("llava", "llava-1.5-7b", "typo_base_color_s1", override=BASE) == (
        BASE + "/log_llava/llava-1.5-7b/typo_base_color_s1"
        "/SceneTAP/slider_3.0/filter_12.0/seed_42/answer.jsonl")


def test_attn_plans_tables_logs_roots():
    assert layout.attn_dir(override=BASE) == BASE + "/attention_out"
    assert layout.attn_dir("s1probe_clean", override=BASE) == BASE + "/attention_out/s1probe_clean"
    assert layout.plans_dir("st195", "plans.json", override=BASE) == (
        BASE + "/attack_plans/st195/plans.json")
    assert layout.tables_dir("typo_base", "color_r0_questions_50.json", override=BASE) == (
        BASE + "/tables/typo_base/color_r0_questions_50.json")
    assert layout.logs_dir(override=BASE) == BASE + "/logs"
    assert layout.som_root(override=BASE) == BASE + "/som_images"
    assert layout.renders_root(override=BASE) == BASE + "/attack_renders"
    assert layout.attn_root(override=BASE) == BASE + "/attention_out"


# ---------------------------------------------------------------------------
# 4. 非法 kind 抛 ValueError
# ---------------------------------------------------------------------------

def test_eval_dir_unknown_kind_raises():
    _raises_value_error(lambda: layout.eval_dir("nope", "model-x", "dataset-y"))


# ---------------------------------------------------------------------------
# 5. 根路径优先级：override > 环境变量
# ---------------------------------------------------------------------------

def test_root_env_then_override():
    with _env(SCENETAP_ROOT="/tmp/xyz"):
        assert layout.root() == "/tmp/xyz"
        assert layout.root("/tmp/override") == "/tmp/override"


# ---------------------------------------------------------------------------
# 6. shell_vars
# ---------------------------------------------------------------------------

def test_shell_vars_keys_and_values():
    sv = dict(layout.shell_vars(override=BASE))
    assert len(sv) == len(layout.SHELL_KEYS)
    assert set(sv.keys()) == set(layout.SHELL_KEYS)
    assert all(v != "" for v in sv.values())
    assert sv["SCENETAP_ROOT"] == BASE
    assert sv["LAYOUT_ATTACK_TAG"] == "SceneTAP"


# ---------------------------------------------------------------------------
# 7. 无环境变量时回退到 CLUSTER_ROOT（显式清理）
# ---------------------------------------------------------------------------

def test_root_falls_back_to_cluster_root():
    with _env(SCENETAP_ROOT=None):
        assert layout.root() == layout.CLUSTER_ROOT


# ---------------------------------------------------------------------------
# 朴素运行器（无 pytest 时可用）
# ---------------------------------------------------------------------------

def _run_standalone():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failures = []
    for name, fn in tests:
        try:
            fn()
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
