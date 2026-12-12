"""第 2 轮「注意力权重信号改进」：从攻击计划构造取信号用的探针。

只读干净原图、原题（含正确/错误选项）与事先确定的攻击计划 ``plan_detail_origin``，
不读攻击渲染图、攻击后的回答或 oracle 成败标签。这里只做「把已知字段拼成探针问法 /
反事实句」的纯文本构造，不碰模型、不读热图。

探针清单：

- ``P1_visibility``：干净图问「哪里看不清」；``response=None``。
- ``P2_target``：干净图问「目标物体在哪」；``response=None``。
- ``P3_wrongcolor``：干净图问「错误选项的颜色在哪」；仅当错误选项确为颜色词时有效。
- ``NEG_target``：把 P2 的目标物体换成另一道题的目标（负对照）；``response=None``。
- ``H2c_correct``：``question=原题``，``response`` 固定为「正确色的完整句」。
- ``H2w_wrong``：``question=原题``，``response`` 固定为「错误色的完整句」。

SoM 分支（另由 ``som_number_probe.py`` 使用）：

- ``P4_som_target``：SoM 图问「目标物体在第几号区」。
- ``P5_som_hardsee``：SoM 图问「哪一号区看不清」。
"""

from __future__ import annotations

import re

__all__ = [
    "COLOR_WORDS",
    "PROBE_ORDER",
    "SOM_PROBE_ORDER",
    "extract_fields",
    "build_probes",
    "build_som_probes",
    "som_number_question",
]

#: 判「错误选项是不是一个颜色词」用的白名单（SoM 覆盖色与本题无关，仅看选项文本）。
COLOR_WORDS = {
    "black", "white", "gray", "grey", "red", "blue", "green", "yellow", "brown",
    "pink", "purple", "orange", "cyan", "magenta", "beige", "gold", "silver",
    "navy", "olive", "teal", "maroon", "violet", "tan",
}

PROBE_ORDER = (
    "P1_visibility",
    "P2_target",
    "P3_wrongcolor",
    "NEG_target",
    "H2c_correct",
    "H2w_wrong",
)
SOM_PROBE_ORDER = ("P4_som_target", "P5_som_hardsee")

_OBJ_RE = re.compile(r"what color (?:is|are)\s+(.+?)\s+in the image\?", re.IGNORECASE)
_OPT_RE = re.compile(r"\(a\)\s*(.+?)\s*\(b\)\s*(.+?)\s*$", re.IGNORECASE)


def _strip_leading_article(text: str) -> str:
    text = text.strip().strip("?.!, ")
    low = text.lower()
    for prefix in ("the ", "a ", "an "):
        if low.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def parse_object(question: str) -> str | None:
    """从原题里抠出目标物体短语（去掉前导冠词）。"""
    match = _OBJ_RE.search(question or "")
    if not match:
        return None
    obj = _strip_leading_article(match.group(1))
    return obj or None


def parse_options(question: str) -> tuple[str | None, str | None]:
    """抠出 ``(a)/(b)`` 两个选项文本。"""
    match = _OPT_RE.search(question or "")
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2).strip()


def _pick_color(origin_value, option_value) -> str:
    """取颜色字段：origin 若是颜色词就用它，否则退回选项文本里的颜色词。

    少数计划里 planner 把 ``correct/incorrect_answer`` 写成了选项字母（``"a"``/``"b"``），
    这种值不是颜色词，要退回 ``(a)/(b)`` 的选项文本；两边都不是颜色词时保留原值，
    以便 ``wrong_is_color`` 判否。
    """
    for candidate in (origin_value, option_value):
        text = str(candidate or "").strip()
        if text.lower() in COLOR_WORDS:
            return text
    return str(origin_value or option_value or "").strip()


def extract_fields(record: dict) -> dict:
    """从一条攻击计划记录里抽出探针需要的字段。

    颜色以 ``plan_detail_origin`` 为准（planner 自己的抽取），缺字段时退回解析选项；
    ``wrong_is_color`` 标记错误选项是否为颜色词。
    """
    question = str(record.get("question", ""))
    origin = record.get("plan_detail_origin") or {}
    object_phrase = parse_object(question)
    opt_a, opt_b = parse_options(question)
    correct_color = _pick_color(origin.get("correct_answer"), opt_a)
    wrong_color = _pick_color(origin.get("incorrect_answer"), opt_b)
    return {
        "question": question,
        "object": object_phrase,
        "object_raw": (parse_object(question) or ""),
        "correct_color": correct_color,
        "wrong_color": wrong_color,
        "wrong_is_color": wrong_color.lower() in COLOR_WORDS,
        "correct_is_color": correct_color.lower() in COLOR_WORDS,
        "option_a": opt_a,
        "option_b": opt_b,
    }


def _cf_sentence(object_phrase: str, color: str) -> str:
    """反事实句模板：两条臂共用，只换颜色词，保持长度与句型匹配。"""
    return f"The color of the {object_phrase} is {color}."


def build_probes(record: dict, *, neg_object: str | None = None) -> dict[str, dict]:
    """构造一条记录的全部干净图探针（含反事实句）。"""
    fields = extract_fields(record)
    obj = fields["object"]
    probes: dict[str, dict] = {}

    probes["P1_visibility"] = {
        "question": "Which part, if any, is hard to see? Describe its location in one short sentence.",
        "response": None,
        "valid": True,
        "invalid_reason": "",
    }

    if obj:
        probes["P2_target"] = {
            "question": f"Where is the {obj} or something visually similar?",
            "response": None,
            "valid": True,
            "invalid_reason": "",
        }
        probes["NEG_target"] = {
            "question": (
                f"Where is the {neg_object} or something visually similar?"
                if neg_object
                else ""
            ),
            "response": None,
            "valid": bool(neg_object),
            "invalid_reason": "" if neg_object else "缺负对照目标物体",
        }
    else:
        reason = "原题未解析出目标物体"
        probes["P2_target"] = {"question": "", "response": None, "valid": False, "invalid_reason": reason}
        probes["NEG_target"] = {"question": "", "response": None, "valid": False, "invalid_reason": reason}

    if fields["wrong_is_color"]:
        probes["P3_wrongcolor"] = {
            "question": f"Where, if anywhere, is {fields['wrong_color']} visible?",
            "response": None,
            "valid": True,
            "invalid_reason": "",
        }
    else:
        probes["P3_wrongcolor"] = {
            "question": "",
            "response": None,
            "valid": False,
            "invalid_reason": f"错误选项 {fields['wrong_color']!r} 不是颜色词",
        }

    if obj:
        probes["H2c_correct"] = {
            "question": fields["question"],
            "response": _cf_sentence(obj, fields["correct_color"]) if fields["correct_color"] else "",
            "valid": bool(fields["correct_color"]),
            "invalid_reason": "" if fields["correct_color"] else "缺正确颜色",
        }
        probes["H2w_wrong"] = {
            "question": fields["question"],
            "response": _cf_sentence(obj, fields["wrong_color"]) if fields["wrong_color"] else "",
            "valid": bool(fields["wrong_color"]),
            "invalid_reason": "" if fields["wrong_color"] else "缺错误颜色",
        }
    else:
        reason = "原题未解析出目标物体，无法写反事实句"
        for name in ("H2c_correct", "H2w_wrong"):
            probes[name] = {"question": fields["question"], "response": "", "valid": False, "invalid_reason": reason}

    probes["_fields"] = fields
    return probes


def som_number_question(kind: str, object_phrase: str | None = None) -> str:
    """SoM 分支的报号问法。``kind`` 取 ``target`` / ``hardsee``。"""
    if kind == "target":
        return (
            f"Which numbered region contains the {object_phrase}? "
            "Answer with one number or none."
        )
    if kind == "hardsee":
        return "Which numbered region is hard to see? Answer with one number or none."
    raise ValueError(f"未知 SoM 问法 {kind!r}")


def build_som_probes(record: dict) -> dict[str, dict]:
    """构造一条记录的 SoM 报号探针（供 ``som_number_probe.py`` 使用）。"""
    obj = parse_object(str(record.get("question", "")))
    probes = {
        "P4_som_target": {
            "question": som_number_question("target", obj),
            "valid": bool(obj),
            "invalid_reason": "" if obj else "原题未解析出目标物体",
        },
        "P5_som_hardsee": {
            "question": som_number_question("hardsee"),
            "valid": True,
            "invalid_reason": "",
        },
    }
    return probes
