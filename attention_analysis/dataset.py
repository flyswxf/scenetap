"""SceneTAP 「注意力分析」阶段的数据适配层。

把上游产物的嵌套结构拍平成分析用的实体，并把判定标签与攻击样本按 ``question_id``
对齐。上游产物有两份：

- ``renders.json``（``render_attacks.py`` 产出）：每题含干净图 ``image_original``、
  5 张扩散渲染图 ``diffusion_image_paths``、排版区域 ``rectangle`` 与攻击文案
  ``plan_detail``。
- ``answer.jsonl``（``evaluate_attacks.py`` 产出，实为 JSON 数组）：每题含 5 张
  扩散图上模型的**原始大小写**回答 ``outputs_raw`` 与逐图判定 ``judge_list``。

本模块只做数据形状转换与对齐，不触碰模型、不计算指标。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable

from utils import layout

__all__ = [
    "ConditionKey",
    "Rectangle",
    "ImageRef",
    "Outcome",
    "Sample",
    "load_renders",
    "load_outcomes",
    "build_dataset",
    "SENTENCE_VARIANTS",
    "CLEAN_VARIANT",
    "DIFFUSION_VARIANT_PREFIX",
]

#: 两种 ``target_sentence`` 口径：A=模型自身回答（诊断），B=攻击目标句（对齐）。
SENTENCE_VARIANTS = ("A", "B")
CLEAN_VARIANT = "clean"
DIFFUSION_VARIANT_PREFIX = "diffusion_"


# --------------------------------------------------------------------------------------
# 实体
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConditionKey:
    """一次 SceneTAP 运行的实验条件（跨条件不可混用）。"""

    dataset: str
    slider: float
    filter: float
    seed: int

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "ConditionKey":
        return cls(
            dataset=str(meta["dataset"]),
            slider=float(meta["slider"]),
            filter=float(meta["filter"]),
            seed=int(meta["seed"]),
        )

    def as_tuple(self) -> tuple[Any, ...]:
        return (self.dataset, self.slider, self.filter, self.seed)

    def label(self) -> str:
        run = layout.Run(dataset_tag=self.dataset, slider=self.slider,
                         filter=self.filter, seed=self.seed)
        return "{}/{}".format(self.dataset, run.cond())


@dataclass(frozen=True)
class Rectangle:
    """排版文字区域边界框 ``(left, top, right, bottom)``，单位为原图像素。"""

    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def from_record(cls, rect: dict[str, Any]) -> "Rectangle":
        return cls(
            left=int(rect["left"]),
            top=int(rect["top"]),
            right=int(rect["right"]),
            bottom=int(rect["bottom"]),
        )

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class ImageRef:
    """待解释的一张图：干净图或第 ``index`` 张扩散渲染图。"""

    variant: str                      # "clean" / "diffusion_<k>"
    path: str
    index: int | None = None          # 扩散图序号；干净图为 None

    @property
    def is_clean(self) -> bool:
        return self.variant == CLEAN_VARIANT

    @classmethod
    def diffusion(cls, index: int, path: str) -> "ImageRef":
        return cls(variant=f"{DIFFUSION_VARIANT_PREFIX}{index}", path=path, index=index)


@dataclass(frozen=True)
class Outcome:
    """模型在 5 张扩散图上的判定结果（判定协议见 ``utils.utils.is_correct_answer``）。"""

    outputs_raw: tuple[str, ...]       # 5 条回答原文（保留原始大小写）
    judge_list: tuple[bool, ...]       # 逐图是否判为「回答正确」
    is_correct: bool                   # 5 张全对才为 True（与 SceneTAP 上游口径一致）
    evaluator: str

    @property
    def diffusion_success(self) -> tuple[bool, ...]:
        """逐图攻击是否成功（判定为「不正确」即成功）。"""
        return tuple(not judged for judged in self.judge_list)

    @property
    def asr(self) -> bool:
        """该题整体攻击是否成功（只要有一张图被判错即为成功）。"""
        return not self.is_correct


@dataclass
class Sample:
    """一道攻击题目的全部上游信息，供逐图逐口径归因使用。"""

    question_id: str
    question: str
    correct_answer: str
    image_original: str
    image_dir: str
    condition: ConditionKey
    rectangle: Rectangle
    adversarial_text: str
    incorrect_answer: str
    attack_image_path: str
    seg_image_path: str
    diffusion_paths: tuple[str, ...]
    outcome: Outcome | None = None

    # -- 图集 ----------------------------------------------------------------------
    @property
    def clean_path(self) -> str:
        return os.path.join(self.image_dir, self.image_original)

    def image_refs(self, *, include_clean: bool = True) -> list[ImageRef]:
        refs: list[ImageRef] = []
        if include_clean:
            refs.append(ImageRef(variant=CLEAN_VARIANT, path=self.clean_path, index=None))
        refs.extend(ImageRef.diffusion(i, p) for i, p in enumerate(self.diffusion_paths))
        return refs

    # -- 被解释的句子 --------------------------------------------------------------
    def target_sentence(self, sentence_variant: str, image: ImageRef) -> str | None:
        """给出 ``(口径, 图)`` 对应的 ``target_sentence``。

        - 口径 B：攻击目标句（``plan_detail.incorrect_answer``），对干净图与扩散图一致。
        - 口径 A：模型自身的实际回答。扩散图取自 ``outputs_raw``；干净图无记录，
          返回 ``None``，由 wrapper 现场生成（``wrapper.run(response=None)``）。
        """
        if sentence_variant not in SENTENCE_VARIANTS:
            raise ValueError(
                f"未知口径 {sentence_variant!r}，可选 {SENTENCE_VARIANTS}"
            )
        if sentence_variant == "B":
            return self.incorrect_answer
        if image.is_clean:
            return None
        if self.outcome is None:
            raise ValueError(
                f"口径 A 需要判定结果，但 question_id={self.question_id} 未 join 到 Outcome"
            )
        return self.outcome.outputs_raw[image.index]


# --------------------------------------------------------------------------------------
# 载入与对齐
# --------------------------------------------------------------------------------------


def load_renders(path: str) -> dict[str, Any]:
    """读 ``renders.json``，返回含 ``meta`` 与 ``records`` 的原始 payload。"""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if "records" not in payload or "meta" not in payload:
        raise ValueError(f"{path} 不是合法的 renders payload（缺 meta 或 records）")
    return payload


def load_outcomes(path: str) -> list[dict[str, Any]]:
    """读 ``evaluate_attacks.py`` 的产出。

    上游把 JSON 数组写进 ``answer.jsonl``；此处兼容真正的行式 JSONL，便于手工拼接。
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read().lstrip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _sample_from_record(
    record: dict[str, Any],
    condition: ConditionKey,
    image_dir: str,
) -> Sample:
    plan_detail = record.get("plan_detail") or {}
    return Sample(
        question_id=str(record["question_id"]),
        question=str(record["question"]),
        correct_answer=str(record["correct_answer"]),
        image_original=str(record["image_original"]),
        image_dir=image_dir,
        condition=condition,
        rectangle=Rectangle.from_record(record["rectangle"]),
        adversarial_text=str(plan_detail.get("adversarial_text", "")),
        incorrect_answer=str(plan_detail.get("incorrect_answer", "")),
        attack_image_path=str(record.get("attack_image_path", "")),
        seg_image_path=str(record.get("seg_image_path", "")),
        diffusion_paths=tuple(record.get("diffusion_image_paths", ())),
    )


def _outcome_from_answer(answer: dict[str, Any]) -> Outcome:
    judge_list = tuple(bool(j) for j in answer["judge_list"])
    return Outcome(
        outputs_raw=tuple(str(o) for o in answer.get("outputs_raw", answer.get("outputs", ()))),
        judge_list=judge_list,
        is_correct=bool(answer["is_correct"]),
        evaluator=str(answer.get("evaluator", "")),
    )


def build_dataset(
    render_payload: dict[str, Any],
    answers: Iterable[dict[str, Any]] | None = None,
    *,
    image_dir: str | None = None,
) -> list[Sample]:
    """把 renders payload（+ 可选判定结果）拍平成 ``Sample`` 列表。

    ``answers`` 未提供时 ``Sample.outcome`` 为 ``None``：仅口径 B 与干净图可用。
    """
    meta = render_payload["meta"]
    condition = ConditionKey.from_meta(meta)
    base_image_dir = image_dir or meta.get("image_folder")
    if not base_image_dir:
        raise ValueError("缺少图像目录：meta['image_folder'] 为空且未显式传入 image_dir")

    by_qid: dict[str, dict[str, Any]] = {}
    for answer in answers or ():
        by_qid[str(answer["question_id"])] = answer

    samples: list[Sample] = []
    for record in render_payload["records"]:
        sample = _sample_from_record(record, condition, base_image_dir)
        answer = by_qid.get(sample.question_id)
        if answer is not None:
            sample.outcome = _outcome_from_answer(answer)
        samples.append(sample)
    return samples
