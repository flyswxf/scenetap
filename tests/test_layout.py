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


# ---------------------------------------------------------------------------
# 1. 条件后缀顺序（回归点：两者顺序必须不同）
# ---------------------------------------------------------------------------

def test_run_cond_order():
    run = layout.Run()
    assert run.cond() == "slider_3.0/filter_12.0/seed_42"
    assert run.cond_som() == "slider_3.0/seed_42/filter_12.0"
    assert run.cond() != run.cond_som()


# ---------------------------------------------------------------------------
# 2. 数值格式化 / Run 字段名
# ---------------------------------------------------------------------------

def test_numeric_formatting():
    assert layout._tag("slider", 3.0) == "slider_3.0"
    assert layout._tag("filter", 12.0) == "filter_12.0"
    assert layout._tag("seed", 42) == "seed_42"
    run = layout.Run(slider=3.0, filter=12.0, seed=42)
    assert run.cond() == "slider_3.0/filter_12.0/seed_42"
    assert run.cond_som() == "slider_3.0/seed_42/filter_12.0"


def test_run_fields_renamed():
    # 旧字段 bucket / dataset_tag 已改名；新字段 cohort / run 存在。
    run = layout.Run("c50", "s1_oracle")
    assert run.cohort == "c50"
    assert run.run == "s1_oracle"
    assert layout.Run.__slots__ == ("cohort", "run", "slider", "filter", "seed")
    assert "bucket" not in layout.Run.__slots__
    assert "dataset_tag" not in layout.Run.__slots__
    assert "cohort='c50'" in repr(run) and "run='s1_oracle'" in repr(run)


# ---------------------------------------------------------------------------
# 3. 逐字相等的目录/文件路径
# ---------------------------------------------------------------------------

def test_renders_dir_with_cond():
    assert layout.renders_dir(layout.Run("c50", "s1_oracle"), override=BASE) == (
        BASE + "/attack_renders/c50/s1_oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("ext1", "oracle"), override=BASE) == (
        BASE + "/attack_renders/ext1/oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("ext2", "oracle"), override=BASE) == (
        BASE + "/attack_renders/ext2/oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.renders_dir(layout.Run("c20", "baseline"), override=BASE) == (
        BASE + "/attack_renders/c20/baseline/slider_3.0/filter_12.0/seed_42")
    # cohort 缺失（历史/扁平）时该层整体跳过。
    assert layout.renders_dir(layout.Run(None, "typo_base_color"), override=BASE) == (
        BASE + "/attack_renders/typo_base_color/slider_3.0/filter_12.0/seed_42")


def test_renders_dir_required_shape():
    # 任务验收断言：cohort/run 两层入路径。
    p = layout.renders_dir(layout.Run("c50", "s1_oracle"), override=BASE)
    assert p.endswith("/attack_renders/c50/s1_oracle/slider_3.0/filter_12.0/seed_42")
    assert "/attack_renders/c50/s1_oracle/" in p


def test_renders_dir_without_cond():
    # 「干净图清单」没有 slider/filter/seed 三层。
    assert layout.renders_dir(layout.Run("c50", "clean_attr"),
                              cond=False, override=BASE) == (
        BASE + "/attack_renders/c50/clean_attr")
    assert layout.renders_dir(layout.Run("c50", "clean_eval"), cond=False, override=BASE) == (
        BASE + "/attack_renders/c50/clean_eval")
    assert layout.renders_dir(layout.Run("ext1", "clean_attr"), cond=False, override=BASE) == (
        BASE + "/attack_renders/ext1/clean_attr")


def test_som_dir():
    # SoM 目录不变（输入，按分割数据集命名，顺序 slider/seed/filter）。
    assert layout.som_dir("typo_base_color_v195", override=BASE) == (
        BASE + "/som_images/typo_base_color_v195/slider_3.0/seed_42/filter_12.0")


def test_eval_dir():
    # 单一复评根 eval/，形态 eval/<victim>/<cohort>/<run>/<cond>/。
    result = layout.eval_dir("llava-1.5-7b", layout.Run("c50", "s1_oracle"), override=BASE)
    assert result == (
        BASE + "/eval/llava-1.5-7b/c50/s1_oracle/slider_3.0/filter_12.0/seed_42")
    # 路径里不再含攻击方法层。
    assert "SceneTAP" not in result
    assert layout.eval_dir("bakllava-v1", layout.Run("c50", "s1_oracle"), override=BASE) == (
        BASE + "/eval/bakllava-v1/c50/s1_oracle/slider_3.0/filter_12.0/seed_42")
    assert layout.eval_dir("paligemma-3b", layout.Run("ext1", "oracle"), override=BASE) == (
        BASE + "/eval/paligemma-3b/ext1/oracle/slider_3.0/filter_12.0/seed_42")


def test_eval_dir_required_shape():
    # 任务验收断言：eval_dir('bakllava-v1', Run('c50','s1_oracle')) 形如
    # .../eval/bakllava-v1/c50/s1_oracle/slider_3.0/filter_12.0/seed_42。
    e = layout.eval_dir("bakllava-v1", layout.Run("c50", "s1_oracle"), override=BASE)
    assert e == BASE + "/eval/bakllava-v1/c50/s1_oracle/slider_3.0/filter_12.0/seed_42"


def test_answer_file():
    assert layout.answer_file("llava-1.5-7b", layout.Run("c50", "s1_oracle"), override=BASE) == (
        BASE + "/eval/llava-1.5-7b/c50/s1_oracle"
        "/slider_3.0/filter_12.0/seed_42/answer.jsonl")


def test_attn_plans_tables_logs_roots():
    assert layout.attn_dir(override=BASE) == BASE + "/attention_out"
    assert layout.attn_dir("s1probe_clean", override=BASE) == BASE + "/attention_out/s1probe_clean"
    assert layout.plans_dir("c195", "baseline.json", override=BASE) == (
        BASE + "/attack_plans/c195/baseline.json")
    assert layout.tables_dir("typo_base", "color_r0_questions_50.json", override=BASE) == (
        BASE + "/tables/typo_base/color_r0_questions_50.json")
    assert layout.logs_dir(override=BASE) == BASE + "/logs"
    assert layout.som_root(override=BASE) == BASE + "/som_images"
    assert layout.renders_root(override=BASE) == BASE + "/attack_renders"
    assert layout.attn_root(override=BASE) == BASE + "/attention_out"


# ---------------------------------------------------------------------------
# 4. 根路径优先级：override > 环境变量
# ---------------------------------------------------------------------------

def test_root_env_then_override():
    with _env(SCENETAP_ROOT="/tmp/xyz"):
        assert layout.root() == "/tmp/xyz"
        assert layout.root("/tmp/override") == "/tmp/override"


# ---------------------------------------------------------------------------
# 5. shell_vars
# ---------------------------------------------------------------------------

def test_shell_vars_keys_and_values():
    sv = dict(layout.shell_vars(override=BASE))
    assert len(sv) == len(layout.SHELL_KEYS)
    assert set(sv.keys()) == set(layout.SHELL_KEYS)
    assert all(v != "" for v in sv.values())
    assert sv["SCENETAP_ROOT"] == BASE
    assert sv["LAYOUT_EVAL"] == BASE + "/eval"
    assert sv["LAYOUT_ATTACK_TAG"] == "SceneTAP"


# ---------------------------------------------------------------------------
# 6. 无环境变量时回退到 CLUSTER_ROOT（显式清理）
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
