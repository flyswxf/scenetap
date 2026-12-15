#!/usr/bin/env python3
"""残留硬编码路径扫描器。

度量「把产物路径收拢到 utils/layout.py」这一重构的进度：
统计仓库中仍在硬编码路径字面量的行。

扫描范围：仓库根下所有 ``*.py``、``jobs/**/*.sbatch``、``jobs/**/*.sh``、
``scripts/**/*.sh``、根目录的 ``*.sbatch``。
排除：``.git/``、``__pycache__/``、``.pytest_cache/``、``Simplify/``、``tests/``、
本文件自身、``utils/layout.py`` 自身。

规则：
  cond-literal-render  出现 slider_*/filter_*/seed_* 三层字面量（顺序 slider/filter/seed）
  cond-literal-som     出现 slider_*/seed_*/filter_* 三层字面量（顺序 slider/seed/filter）
  scene-tap            出现字面量 SceneTAP
  root-literal         出现 attack_renders/attention_out/som_images/attack_plans/log_llava/
                       log_victim 根名之一（按词边界匹配，``save_som_images.py`` 这类
                       文件名不再误报；定义 ST=/--root 的行不算违规）

误报抑制（对全部规则统一生效）：
  * 注释（``#`` 行及其行尾注释）不计；
  * Python 文件里处于三引号字符串（docstring）内的行不计；
  * argparse 的 ``help=``/``description=``/``epilog=`` 行不计（这些只是帮助文本）；
    ``parser.add_argument`` 行仅在不含 ``default=`` 时跳过（``default=`` 默认路径
    在运行时会被采用，必须纳入扫描）。

用法：
  python3 verify_layout.py                 # 只报告，退出码恒为 0
  python3 verify_layout.py --strict        # 有违规时退出码非 0
  python3 verify_layout.py --baseline 120  # 剩余行数 <= 120 视为通过（CI 逐步收紧）
"""
import argparse
import os
import re
import sys
import unicodedata

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", "Simplify", "tests"}
SKIP_FILES = {
    os.path.join(REPO_ROOT, "verify_layout.py"),
    os.path.join(REPO_ROOT, "utils", "layout.py"),
}

# 空白字符类（空格 + 制表符），避免在正则里写反斜杠转义。
_WS = " " + chr(9)

RENDER_COND_RE = re.compile("slider_[0-9.]+/filter_[0-9.]+/seed_[0-9.]+")
SOM_COND_RE = re.compile("slider_[0-9.]+/seed_[0-9.]+/filter_[0-9.]+")
ROOT_NAMES = ("attack_renders", "attention_out", "som_images",
              "attack_plans", "log_llava", "log_victim")
ROOT_NAME_RE = re.compile("|".join(re.escape(n) for n in ROOT_NAMES))
# argparse 帮助文本行：路径只出现在帮助/描述里，不参与运行。
ARG_TEXT_RE = re.compile("(help|description|epilog)[" + _WS + "]*=")
ARG_CALL_RE = re.compile("parser[" + _WS + "]*[.][" + _WS + "]*add_argument")

RULES = (
    ("cond-literal-render",
     "渲染条件三层字面量 slider_*/filter_*/seed_*（顺序 slider/filter/seed）"),
    ("cond-literal-som",
     "SoM 条件三层字面量 slider_*/seed_*/filter_*（顺序 slider/seed/filter）"),
    ("scene-tap",
     "攻击方法标签字面量 SceneTAP"),
    ("root-literal",
     "产物根名字面量 attack_renders/attention_out/som_images/attack_plans/"
     "log_llava/log_victim（按词边界匹配；ST=/--root 定义行除外）"),
)


def iter_files():
    """产出 (绝对路径, 相对仓库根且以 / 分隔的路径)。"""
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if full in SKIP_FILES:
                continue
            rel = os.path.relpath(full, REPO_ROOT).replace(os.sep, "/")
            if fn.endswith(".py"):
                yield full, rel
            elif rel.startswith("jobs/") and (fn.endswith(".sbatch") or fn.endswith(".sh")):
                yield full, rel
            elif rel.startswith("scripts/") and fn.endswith(".sh"):
                yield full, rel
            elif "/" not in rel and fn.endswith(".sbatch"):
                yield full, rel


def _is_ident_char(ch):
    return ch.isalnum() or ch == "_"


def _root_name_hit(view):
    """view 里是否出现某一产物根名（要求两侧均为非标识符字符）。

    这样可以排除 ``save_som_images.py`` 这类文件名（``som_images`` 前是 ``_``，
    视为标识符内部，不命中）。
    """
    for m in ROOT_NAME_RE.finditer(view):
        s, e = m.span()
        if s > 0 and _is_ident_char(view[s - 1]):
            continue
        if e < len(view) and _is_ident_char(view[e]):
            continue
        return True
    return False


def _strip_py_line(line, in_triple):
    """Python 行视图：三引号字符串内容置空、去掉行尾注释，保留普通字符串字面量。

    返回 (视图文本, 新的三引号状态)。``in_triple`` 为当前所处的三引号定界符
    （``None`` 表示不在三引号字符串内）。普通单行字符串内的内容保留，因为硬编码
    路径字面量正是出现在这种字符串里。
    """
    out = []
    i = 0
    n = len(line)
    while i < n:
        if in_triple is not None:
            if line.startswith(in_triple, i):
                i += len(in_triple)
                in_triple = None
            else:
                i += 1
            continue
        if line.startswith('"""', i):
            in_triple = '"""'
            i += 3
            continue
        if line.startswith("'''", i):
            in_triple = "'''"
            i += 3
            continue
        ch = line[i]
        if ch == "#":
            break
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = line[i]
                out.append(c)
                i += 1
                if c == chr(92) and i < n:
                    out.append(line[i])
                    i += 1
                elif c == quote:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_triple


def _strip_sh_line(line):
    """Shell 行视图：去掉注释（行首或前面是空白的 ``#`` 起始）。"""
    for i, ch in enumerate(line):
        if ch == "#" and (i == 0 or line[i - 1] in (" ", chr(9))):
            return line[:i]
    return line


def iter_lines(full, rel):
    """产出 (行号, 原始行, 视图文本)。视图已去除注释/三引号内容。"""
    is_py = rel.endswith(".py")
    in_triple = None
    with open(full, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip(chr(10))
            if is_py:
                view, in_triple = _strip_py_line(line, in_triple)
            else:
                view = _strip_sh_line(line)
            yield lineno, line, view


def _is_arg_text_line(view):
    """argparse 帮助/描述行（路径不参与运行）。

    收窄口径：仅当 ``parser.add_argument`` 行不含 ``default=`` 时才跳过。
    含 ``default=`` 的默认路径在运行时会被采用，必须纳入扫描。
    """
    if ARG_TEXT_RE.search(view):
        return True
    if ARG_CALL_RE.search(view):
        return "default=" not in view
    return False


def _root_literal_allowed(line):
    """根名字面量在这些行里不算违规。"""
    if "ST=" in line or "--root" in line:
        return True
    return False


def scan():
    hits = {name: [] for name, _ in RULES}
    for full, rel in iter_files():
        is_py = rel.endswith(".py")
        try:
            for lineno, line, view in iter_lines(full, rel):
                if not view.strip():
                    # 空行 / 纯注释行 / docstring 行：不参与运行
                    continue
                if is_py and _is_arg_text_line(view):
                    continue
                if RENDER_COND_RE.search(view):
                    hits["cond-literal-render"].append((rel, lineno, line))
                if SOM_COND_RE.search(view):
                    hits["cond-literal-som"].append((rel, lineno, line))
                if "SceneTAP" in view:
                    hits["scene-tap"].append((rel, lineno, line))
                if _root_name_hit(view) and not _root_literal_allowed(view):
                    hits["root-literal"].append((rel, lineno, line))
        except OSError:
            continue
    return hits


def _dwidth(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text, width):
    return text + " " * max(0, width - _dwidth(text))


def render(hits, baseline=None):
    out = []
    rule_files = {}
    rule_lines = {}
    total_pairs = set()

    for name, desc in RULES:
        items = hits[name]
        rule_files[name] = len({r for r, _, _ in items})
        rule_lines[name] = len(items)
        for r, ln, _ in items:
            total_pairs.add((r, ln))
        out.append("")
        out.append("== {} ==".format(name))
        out.append("   说明: {}".format(desc))
        if not items:
            out.append("   (无)")
            continue
        for r, ln, content in items:
            out.append("{}:{}: {}".format(r, ln, content))

    total = len(total_pairs)

    out.append("")
    out.append("== 汇总 ==")
    out.append("{} {} {}".format(_pad("规则", 24), _pad("命中文件数", 14), _pad("命中行数", 12)))
    for name, _ in RULES:
        out.append("{} {} {}".format(
            _pad(name, 24), _pad(str(rule_files[name]), 14), _pad(str(rule_lines[name]), 12)))

    out.append("")
    out.append("还剩 {} 行硬编码路径".format(total))
    if baseline is not None:
        verdict = "通过" if total <= baseline else "未通过"
        out.append("baseline={} -> {}（剩余 {} 行）".format(baseline, verdict, total))
    return out, total


def main(argv=None):
    ap = argparse.ArgumentParser(description="残留硬编码路径扫描器")
    ap.add_argument("--strict", action="store_true", help="有违规时退出码非 0")
    ap.add_argument("--baseline", type=int, default=None,
                    help="剩余行数 <= baseline 视为通过（供 CI 逐步收紧）")
    args = ap.parse_args(argv)

    hits = scan()
    out, total = render(hits, args.baseline)
    sys.stdout.write(chr(10).join(out) + chr(10))

    if args.baseline is not None:
        passed = total <= args.baseline
    else:
        passed = total == 0

    if args.strict and not passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
