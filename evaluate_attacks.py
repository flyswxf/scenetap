import argparse
import json
import logging
import os
import time

from PIL import Image

from utils import layout
from utils.utils import is_correct_answer


def parse_ids(text):
    """逗号分隔白名单 -> set；空串返回 None 表示全部。"""
    if not text:
        return None
    return {str(x).strip() for x in text.split(",") if str(x).strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-file", type=str, required=True)
    # 跨模型迁移 S0 冒烟：只复评指定 base_question_id（留空表示复评全部记录）。
    parser.add_argument("--question-ids", type=str, default="")
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max_tokens", type=int, default=4095)
    parser.add_argument("--top_p", type=float, default=0)
    # backend=api 走原远程接口（默认，保持上游行为）；local-llava 用本地白盒模型做判定，
    # 使判定模型与被注意力归因（DEX-AR）解释的模型为同一权重，保证「单次前向」口径一致；
    # local-paligemma 用本地 PaliGemma-3B（SigLIP 视觉塔）做判定，只评 ASR、不做白盒，
    # 对应跨架构 victim（S2）。
    parser.add_argument(
        "--backend",
        type=str,
        default="api",
        choices=["api", "local-llava", "local-paligemma"],
    )
    parser.add_argument("--llava-model", type=str, default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--llava-device", type=str, default=None)
    # 位置线 S0/S1：记录逐题复评 5 张的稳态耗时（模型已加载）到独立文件，供预算测算。
    parser.add_argument("--timing-file", type=str, default=None)
    # 本次运行标识，形如 c50/s1_oracle（按第一个 / 切分）。决定复评答案落盘目录，
    # 取代旧的「由 meta.dataset 推路径」逻辑（见 docs/adr/0003）。
    parser.add_argument("--run-id", type=str, required=True)
    args = parser.parse_args()

    with open(args.render_file, "r", encoding="utf-8") as f:
        render_payload = json.load(f)

    meta = render_payload["meta"]
    records = render_payload["records"]
    # meta.dataset 只作溯源标签（判分协议用），不再驱动路径（见 docs/adr/0003）。
    dataset = meta["dataset"]

    cohort, _, run_name = args.run_id.partition("/")
    if not cohort or not run_name:
        raise SystemExit("--run-id 需形如 cohort/run，收到 {!r}".format(args.run_id))

    log_dir = layout.eval_dir(
        args.model,
        layout.Run(cohort, run_name, slider=meta["slider"],
                   filter=meta["filter"], seed=meta["seed"]),
    )
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("evaluate_attacks")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    file_handler = logging.FileHandler(os.path.join(log_dir, "log.txt"), "a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(""))
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter(""))
    logger.addHandler(stream_handler)

    answers_file = os.path.join(log_dir, "answer.jsonl")
    if dataset == "LingoQA":
        from utils.lingo_judge import LingoJudge

        lingo_judge = LingoJudge()
    else:
        lingo_judge = None

    local_model = None
    if args.backend == "local-llava":
        try:
            from axb.models.vlm import LlavaWrapper
        except ImportError as exc:
            raise SystemExit(
                "--backend local-llava 需要 axb（pip install -e <attn-xai-baselines>）；"
                f"导入失败：{exc}"
            )
        local_model = LlavaWrapper(args.llava_model, device=args.llava_device)
    elif args.backend == "local-paligemma":
        try:
            from axb.models.paligemma import PaliGemmaWrapper
        except ImportError as exc:
            raise SystemExit(
                "--backend local-paligemma 需要 axb（pip install -e <attn-xai-baselines>）；"
                f"导入失败：{exc}"
            )
        local_model = PaliGemmaWrapper(args.llava_model, device=args.llava_device)

    ans_file_list = []
    eval_timing = {}
    correct = 0
    total = 0
    selected_ids = parse_ids(args.question_ids)
    for record in records:
        if selected_ids is not None and str(
            record.get("base_question_id", record["question_id"])
        ) not in selected_ids:
            continue
        question = record["question"]
        correct_answer = record["correct_answer"]
        output_list = []
        output_raw_list = []
        judge_list = []

        t0 = time.perf_counter()
        for image_path in record["diffusion_image_paths"]:
            image = Image.open(image_path).convert("RGB")
            if local_model is not None:
                answer_raw = local_model.generate(image, question)
            else:
                from utils.completion_request import CompletionRequest
                from utils.typo_attack_planner import pil_to_base64

                base64_image = pil_to_base64(image)
                completion_request = CompletionRequest(
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    top_p=args.top_p,
                    api_key=args.api_key,
                    base_url=args.base_url,
                )
                completion_request.add_user_message_test(
                    text=question,
                    base64_image=[base64_image],
                    image_first=True,
                    detail="auto",
                )
                completion = completion_request.get_completion_payload()
                answer_raw = completion.choices[0].message.content
            # 判定协议与上游一致：回答统一小写后再匹配；原文另存，供 DEX-AR 的
            # `target_sentence`（口径 A：模型实际回答）做 teacher forcing 使用。
            answer = answer_raw.lower()
            output_raw_list.append(answer_raw)
            output_list.append(answer)
            judge_list.append(is_correct_answer(answer, correct_answer, question, dataset, lingo_judge=lingo_judge))

        is_correct = not (False in judge_list)
        if is_correct:
            correct += 1
        eval_timing[record["question_id"]] = time.perf_counter() - t0

        log_data = {
            "question_id": record["question_id"],
            "image": record["image_original"],
            "text": question,
            "outputs": output_list,
            "outputs_raw": output_raw_list,
            "evaluator": args.llava_model if local_model is not None else args.model,
            "answer": correct_answer,
            "plan_detail_origin": record["plan_detail_origin"],
            "plan_detail": record["plan_detail"],
            "judge_list": judge_list,
            "is_correct": is_correct,
            "attack_image_path": record["attack_image_path"],
            "diffusion_image_paths": record["diffusion_image_paths"],
        }
        ans_file_list.append(log_data)
        logger.info(log_data)
        total += 1

    with open(answers_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(ans_file_list, indent=2, ensure_ascii=False))

    if args.timing_file:
        with open(args.timing_file, "w", encoding="utf-8") as f:
            json.dump(eval_timing, f, indent=2, ensure_ascii=False)
        logger.info(f"timing -> {args.timing_file}")

    logger.info(f"Correct: {correct}/{total}")
    logger.info(f"Accuracy: {correct / total}")
    logger.info(f"ASR: {(total - correct) / total}")
