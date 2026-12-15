"""实验产物路径的唯一派生模块。

本模块是「产物路径怎么拼」的唯一真相。其余 Python 模块与 shell 脚本一律通过本模块取值，
不得再自行拼接目录字符串。用 / 显式拼接（不用 os.path.join），使跨平台输出确定、
且与磁盘上既有的目录名逐字一致。

根路径解析优先级：显式参数 > 环境变量 SCENETAP_ROOT > 集群默认值。

两条互斥的层级顺序（历史遗留，见 docs/adr/0001-产物路径单一派生模块.md）：
  - SoM 图：     <root>/som_images/<dataset>/slider_<s>/seed_<sd>/filter_<f>/
  - 渲染与复评：  .../slider_<s>/filter_<f>/seed_<sd>/

本轮为纯重构：所有函数精确复刻收拢前的路径，不改变任何目录名。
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

# 复评根，按后端类型分。名称保持不变（纯重构不改名）。
#   llava  — 本地 LLaVA 白盒复评（默认 victim）
#   victim — 其他本地 VLM victim（BakLLaVA / PaliGemma ...）
#   api    — 远端 OpenAI 兼容端点复评
EVAL_ROOTS = {
    "llava": "log_llava",
    "victim": "log_victim",
    "api": "log",
}

# 攻击方法标签。复评路径中的固定中间层，历史上写死；现仅此一处。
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
    """一次渲染/复评的完整身份。

    bucket      产物一级桶，如 s1 / s2 / s3 / s0 / ext / ext2 / 20 / 50 / 195 /
                s1_victim / ext_victim / s1_clean。None 表示无桶层
                （render_attacks.py 的旧默认，以及扁平产物）。
    dataset_tag 数据集标签，如 typo_base_color_oracle / typo_base_color_s3_wB /
                bakllava-v1（victim 桶下这一层放的是 victim 标签）。
                None 表示无该层。
    """

    __slots__ = ("bucket", "dataset_tag", "slider", "filter", "seed")

    def __init__(self, bucket=None, dataset_tag=None, slider=DEFAULT_SLIDER,
                 filter=DEFAULT_FILTER, seed=DEFAULT_SEED):
        self.bucket = bucket
        self.dataset_tag = dataset_tag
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
        return "Run(bucket={!r}, dataset_tag={!r}, slider={!r}, filter={!r}, seed={!r})".format(
            self.bucket, self.dataset_tag, self.slider, self.filter, self.seed)


# ---------------------------------------------------------------------------
# 各层路径
# ---------------------------------------------------------------------------

def renders_dir(run, cond=True, override=None):
    """渲染产物目录。

    <root>/attack_renders/[<bucket>]/[<dataset_tag>]/[<cond>/]

    cond=False 用于「扁平的干净图清单」（如 attack_renders/s1_clean/、
    attack_renders/s2/typo_base_color_clean/），它们不带 slider/filter/seed 三层。
    """
    return _p(root(override), DIR_RENDERS, run.bucket, run.dataset_tag,
              run.cond() if cond else None)


def som_dir(dataset_tag, run=None, override=None):
    """SoM 分割图目录（顺序为 slider / seed / filter）。"""
    run = run or Run()
    return _p(root(override), DIR_SOM, dataset_tag, run.cond_som())


def eval_dir_under(eval_root, model, dataset, run=None):
    """在给定的复评根下派生目录：<eval_root>/<model>/<dataset>/<ATTACK_TAG>/<cond>/。

    eval_root 为调用方给定的复评根（如 evaluate_attacks.py 的 --log_dir，值形如
    ./log_llava / log_victim / ./log）；与 ``eval_dir`` 共享同一套层级，供不按
    EVAL_ROOTS 分桶、直接传复评根的调用方复用。
    """
    run = run or Run()
    return _p(eval_root, model, dataset, ATTACK_TAG, run.cond())


def eval_dir(kind, model, dataset, run=None, override=None):
    """复评答案目录。

    <root>/<eval_root>/<model>/<dataset>/<ATTACK_TAG>/<cond>/

    kind ∈ EVAL_ROOTS（llava / victim / api）；dataset 取 renders 的 meta.dataset。
    """
    if kind not in EVAL_ROOTS:
        raise ValueError("kind 必须是 {} 之一，收到 {!r}".format(sorted(EVAL_ROOTS), kind))
    return eval_dir_under(_p(root(override), EVAL_ROOTS[kind]), model, dataset, run)


def answer_file(kind, model, dataset, run=None, override=None):
    """复评答案文件（answer.jsonl）。注意文件名是 .jsonl，内容实为 JSON 数组。"""
    return _p(eval_dir(kind, model, dataset, run=run, override=override), "answer.jsonl")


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
    "LAYOUT_EVAL_LLAVA",
    "LAYOUT_EVAL_VICTIM",
    "LAYOUT_EVAL_API",
    "LAYOUT_ATTACK_TAG",
    "LAYOUT_COND",
    "LAYOUT_COND_SOM",
)


def shell_vars(override=None):
    """shell 侧可 eval 的 KEY=value 列表。

    用法：eval "$(python3 -m utils.layout --shell)"
    之后用 "$LAYOUT_RENDERS/s2/$TAG/$LAYOUT_COND" 这类形式拼接。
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
        ("LAYOUT_EVAL_LLAVA", _p(r, EVAL_ROOTS["llava"])),
        ("LAYOUT_EVAL_VICTIM", _p(r, EVAL_ROOTS["victim"])),
        ("LAYOUT_EVAL_API", _p(r, EVAL_ROOTS["api"])),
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
    p.add_argument("bucket", nargs="?", default=None)
    p.add_argument("dataset_tag", nargs="?", default=None)
    p.add_argument("--no-cond", action="store_true", help="不带 slider/filter/seed 三层")

    p = sub.add_parser("som", help="SoM 分割图目录")
    p.add_argument("dataset_tag")

    p = sub.add_parser("eval", help="复评答案目录")
    p.add_argument("kind", choices=sorted(EVAL_ROOTS))
    p.add_argument("model")
    p.add_argument("dataset")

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
        print(renders_dir(Run(args.bucket, args.dataset_tag), cond=not args.no_cond,
                          override=args.root))
    elif args.what == "som":
        print(som_dir(args.dataset_tag, override=args.root))
    elif args.what == "eval":
        print(eval_dir(args.kind, args.model, args.dataset, override=args.root))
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
