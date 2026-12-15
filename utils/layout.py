"""实验产物路径的唯一派生模块。

本模块是「产物路径怎么拼」的唯一真相。其余 Python 模块与 shell 脚本一律通过本模块取值，
不得再自行拼接目录字符串。用 / 显式拼接（不用 os.path.join），使跨平台输出确定、
且与磁盘上既有的目录名逐字一致。

根路径解析优先级：显式参数 > 环境变量 SCENETAP_ROOT > 集群默认值。

产物一级键是**单一 cohort 轴**（见 docs/adr/0003-attack_renders按cohort单轴重组.md）：
  - 渲染：  <root>/attack_renders/<cohort>/<run>/[<cond>/]
  - 复评：  <root>/eval/<victim>/<cohort>/<run>/<cond>/
`<cohort>` 是题集（c50 / c20 / c195 / ext1 / ext2），`<run>` 是轮次/条件名
（如 s1_oracle / baseline / s2_w）。`renders.json` 的 `meta.dataset` 不再是路径维度，
只作溯源标签。

两条互斥的层级顺序（历史遗留，见 docs/adr/0001-产物路径单一派生模块.md）：
  - SoM 图：     <root>/som_images/<dataset>/slider_<s>/seed_<sd>/filter_<f>/
  - 渲染与复评：  .../slider_<s>/filter_<f>/seed_<sd>/

复评产物收拢为单一根 eval/（见 docs/adr/0002-复评根收拢为单一eval.md）：
路径不再含攻击方法层；SceneTAP 仅作为常量 ATTACK_TAG 保留，不参与路径拼接。
"""
from __future__ import annotations

import argparse

# ---------------------------------------------------------------------------
# 根路径
# ---------------------------------------------------------------------------

# 集群（centos7-lab）默认根。
CLUSTER_ROOT = "/public/home/yhhao/wyf/scenetap"
# research-lab 本地根（jobs/s4_render_eval_local.sh 使用，无 Slurm）。
LOCAL_ROOT = "/mnt/data/wangyufei/scenetap"

_ENV_ROOT = "SCENETAP_ROOT"


def root(override=None):
    """产物根目录。override > 环境变量 SCENETAP_ROOT > 集群默认值。"""
    if override:
        return override
    import os
    return os.environ.get(_ENV_ROOT, CLUSTER_ROOT)


# ---------------------------------------------------------------------------
# 目录根名（唯一真相）
# ---------------------------------------------------------------------------

DIR_RENDERS = "attack_renders"
DIR_SOM = "som_images"
DIR_ATTN = "attention_out"
DIR_PLANS = "attack_plans"
DIR_TABLES = "tables"
DIR_LOGS = "logs"

# 复评根：只有一个。所有 victim 的复评答案都落在 <root>/eval/ 下。
DIR_EVAL = "eval"

# 攻击方法标签。仅作常量保留（供调用方的 --attack 参数使用）；
# 不再参与任何路径拼接——复评路径里没有攻击方法这一层。
ATTACK_TAG = "SceneTAP"

# 默认渲染条件。
DEFAULT_SLIDER = 3.0
DEFAULT_FILTER = 12.0
DEFAULT_SEED = 42


def _tag(prefix, value):
    """3.0 -> 'slider_3.0'；42 -> 'seed_42'。与磁盘上的命名逐字一致。"""
    return "{}".format(prefix) + "_" + str(value)


def _p(*parts):
    """用 / 拼接非空片段；空片段（None 或 ''）整体跳过。"""
    return "/".join(str(p) for p in parts if p)


# ---------------------------------------------------------------------------
# 运行身份
# ---------------------------------------------------------------------------

class Run(object):
    """一次渲染/复评的运行身份。

    cohort  题集轴（一级键的唯一轴），如 c50 / c20 / c195 / ext1 / ext2。
            None 表示无 cohort 层（旧默认与扁平产物）。
    run     轮次/条件名，如 s0_oracle / s1_oracle / baseline / s2_w / clean_attr。
            None 表示无 run 层。

    slider / filter / seed 为该次运行的渲染条件三件套。
    """

    __slots__ = ("cohort", "run", "slider", "filter", "seed")

    def __init__(self, cohort=None, run=None, slider=DEFAULT_SLIDER,
                 filter=DEFAULT_FILTER, seed=DEFAULT_SEED):
        self.cohort = cohort
        self.run = run
        self.slider = slider
        self.filter = filter
        self.seed = seed

    def cond(self):
        """渲染/复评的层级后缀：slider / filter / seed。"""
        return _p(_tag("slider", self.slider),
                  _tag("filter", self.filter),
                  _tag("seed", self.seed))

    def cond_som(self):
        """SoM 图的层级后缀：slider / seed / filter（顺序与渲染不同）。"""
        return _p(_tag("slider", self.slider),
                  _tag("seed", self.seed),
                  _tag("filter", self.filter))

    def __repr__(self):
        return "Run(cohort={!r}, run={!r}, slider={!r}, filter={!r}, seed={!r})".format(
            self.cohort, self.run, self.slider, self.filter, self.seed)


# ---------------------------------------------------------------------------
# 各层路径
# ---------------------------------------------------------------------------

def renders_dir(run, cond=True, override=None):
    """渲染产物目录。

    <root>/attack_renders/<cohort>/<run>/[<cond>/]

    cond=False 用于「扁平的干净图清单」（如 attack_renders/c50/clean_attr/、
    attack_renders/c50/clean_eval/），它们不带 slider/filter/seed 三层。
    """
    return _p(root(override), DIR_RENDERS, run.cohort, run.run,
              run.cond() if cond else None)


def som_dir(dataset_tag, run=None, override=None):
    """SoM 分割图目录（顺序为 slider / seed / filter）。

    仍按分割数据集命名（som_images/ 是输入，不随 cohort 轴重组）。
    """
    run = run or Run()
    return _p(root(override), DIR_SOM, dataset_tag, run.cond_som())


def eval_dir(victim, run, override=None):
    """复评答案目录。

    <root>/eval/<victim>/<cohort>/<run>/<cond>/

    victim 为 victim 标签（进目录名，如 llava-1.5-7b / bakllava-v1 / paligemma-3b），
    cohort/run 取自 Run。路径里没有攻击方法层。
    """
    return _p(root(override), DIR_EVAL, victim, run.cohort, run.run, run.cond())


def answer_file(victim, run, override=None):
    """复评答案文件（answer.jsonl）。注意文件名是 .jsonl，内容实为 JSON 数组。"""
    return _p(eval_dir(victim, run, override=override), "answer.jsonl")


def attn_dir(*parts, **kw):
    """归因产物目录（扁平，不按渲染条件分层）。

    attn_dir() -> <root>/attention_out
    attn_dir('s1probe_clean') -> <root>/attention_out/s1probe_clean
    """
    return _p(root(kw.get("override")), DIR_ATTN, *parts)


def plans_dir(*parts, **kw):
    """planner 计划目录。"""
    return _p(root(kw.get("override")), DIR_PLANS, *parts)


def tables_dir(*parts, **kw):
    """题集与元数据表目录。"""
    return _p(root(kw.get("override")), DIR_TABLES, *parts)


def logs_dir(override=None):
    """Slurm stdout/stderr 日志目录。"""
    return _p(root(override), DIR_LOGS)


def som_root(override=None):
    return _p(root(override), DIR_SOM)


def renders_root(override=None):
    return _p(root(override), DIR_RENDERS)


def attn_root(override=None):
    return _p(root(override), DIR_ATTN)


# ---------------------------------------------------------------------------
# shell 侧取值
# ---------------------------------------------------------------------------

SHELL_KEYS = (
    "SCENETAP_ROOT",
    "LAYOUT_RENDERS",
    "LAYOUT_SOM",
    "LAYOUT_ATTN",
    "LAYOUT_PLANS",
    "LAYOUT_TABLES",
    "LAYOUT_LOGS",
    "LAYOUT_EVAL",
    "LAYOUT_ATTACK_TAG",
    "LAYOUT_COND",
    "LAYOUT_COND_SOM",
)


def shell_vars(override=None):
    """shell 侧可 eval 的 KEY=value 列表。

    用法：eval "$(python3 -m utils.layout --shell)"
    之后用 "$LAYOUT_RENDERS/c50/s1_oracle/$LAYOUT_COND" 这类形式拼接。
    """
    r = root(override)
    d = Run()
    return [
        ("SCENETAP_ROOT", r),
        ("LAYOUT_RENDERS", _p(r, DIR_RENDERS)),
        ("LAYOUT_SOM", _p(r, DIR_SOM)),
        ("LAYOUT_ATTN", _p(r, DIR_ATTN)),
        ("LAYOUT_PLANS", _p(r, DIR_PLANS)),
        ("LAYOUT_TABLES", _p(r, DIR_TABLES)),
        ("LAYOUT_LOGS", _p(r, DIR_LOGS)),
        ("LAYOUT_EVAL", _p(r, DIR_EVAL)),
        ("LAYOUT_ATTACK_TAG", ATTACK_TAG),
        ("LAYOUT_COND", d.cond()),
        ("LAYOUT_COND_SOM", d.cond_som()),
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv=None):
    ap = argparse.ArgumentParser(description="实验产物路径的唯一派生模块")
    ap.add_argument("--root", default=None, help="覆盖根目录（默认 SCENETAP_ROOT 或集群路径）")
    ap.add_argument("--shell", action="store_true", help="输出 shell 可 eval 的 KEY=value")
    sub = ap.add_subparsers(dest="what")

    p = sub.add_parser("renders", help="渲染产物目录")
    p.add_argument("cohort", nargs="?", default=None)
    p.add_argument("run", nargs="?", default=None)
    p.add_argument("--no-cond", action="store_true", help="不带 slider/filter/seed 三层")

    p = sub.add_parser("som", help="SoM 分割图目录")
    p.add_argument("dataset_tag")

    p = sub.add_parser("eval", help="复评答案目录")
    p.add_argument("model")
    p.add_argument("run_id", help="形如 cohort/run，按第一个 / 切分")

    p = sub.add_parser("attn", help="归因产物目录")
    p.add_argument("parts", nargs="*")

    p = sub.add_parser("plans", help="计划文件目录")
    p.add_argument("parts", nargs="*")

    p = sub.add_parser("tables", help="题集目录")
    p.add_argument("parts", nargs="*")

    p = sub.add_parser("logs", help="Slurm 日志目录")

    args = ap.parse_args(argv)

    if args.shell:
        for k, v in shell_vars(args.root):
            print("{}={}".format(k, v))
        return 0

    if args.what == "renders":
        print(renders_dir(Run(args.cohort, args.run), cond=not args.no_cond,
                          override=args.root))
    elif args.what == "som":
        print(som_dir(args.dataset_tag, override=args.root))
    elif args.what == "eval":
        cohort, _, run_name = args.run_id.partition("/")
        print(eval_dir(args.model, Run(cohort, run_name), override=args.root))
    elif args.what == "attn":
        print(attn_dir(*args.parts, override=args.root))
    elif args.what == "plans":
        print(plans_dir(*args.parts, override=args.root))
    elif args.what == "tables":
        print(tables_dir(*args.parts, override=args.root))
    elif args.what == "logs":
        print(logs_dir(override=args.root))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
