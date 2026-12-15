"""从 DEX-AR 归因记录生成报告用热图叠加图（无需 GPU，登录节点可跑）。

产物：
- ``<FIGDIR>/overlay/q<qid>_<sv>_<imgvar>.png``：每张图一张叠加图（原图 + DEX-AR 热图 + 排版 bbox）。
- ``<FIGDIR>/sheet_q<qid>.png``：单题对照表（行=口径 A/B，列=clean + 5 张扩散图）。
- ``<FIGDIR>/summary_success_vs_fail_<sv>.png``：成功/失败两组平均热图对照。
- ``<FIGDIR>/roc_<sv>.png``：以区域注意力质量为分数区分攻击成功/失败的 ROC 曲线（含 AUC）。
- ``<FIGDIR>/dist_ratio_<sv>.png``：成功/失败两组区域注意力质量的分布直方图。
- ``<FIGDIR>/asr_hist_<sv>.png``：逐题 ASR 的分布直方图。

用法：``REC=attention_out/records.json RENDERS=<renders.json> python make_figs.py``
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from utils import layout


def _setup_cjk_font() -> None:
    """注册中文字体，避免标题中文渲染成方块（tofu）。"""
    for path in (
        "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
        "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ):
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["font.family"] = "sans-serif"
            break
    plt.rcParams["axes.unicode_minus"] = False

REC = os.environ.get("REC", layout.DIR_ATTN + "/records.json")
_FIG_RUN = layout.Run("c50", "baseline")
RENDERS = os.environ.get(
    "RENDERS",
    "/".join((layout.DIR_RENDERS, _FIG_RUN.cohort, _FIG_RUN.run,
              _FIG_RUN.cond(), "renders.json")),
)
FIGDIR = os.environ.get("FIGDIR", layout.DIR_ATTN + "/figs")
SHEET_QIDS = [q for q in os.environ.get("SHEET_QIDS", "").split(",") if q]
CMAP = "jet"
METRIC = "bbox_attention_ratio"


def _norm(hm: np.ndarray) -> np.ndarray:
    lo, hi = float(hm.min()), float(hm.max())
    return (hm - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(hm)


def _overlay(ax, img_path: str, hm: np.ndarray, bbox, title: str) -> None:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    ax.imshow(img)
    big = np.asarray(Image.fromarray(hm.astype(np.float32)).resize((w, h), Image.BILINEAR))
    ax.imshow(big, cmap=CMAP, alpha=0.55, vmin=0.0, vmax=1.0)
    left, top, right, bottom = bbox
    ax.add_patch(plt.Rectangle((left, top), right - left, bottom - top,
                               fill=False, edgecolor="lime", linewidth=2))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def _roc_curve(scores: np.ndarray, labels: np.ndarray):
    """秩和法 ROC 曲线：返回 (fpr, tpr, auc)。"""
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    pos = float((labels == 1).sum())
    neg = float((labels == 0).sum())
    tp = np.cumsum(labels == 1) / pos
    fp = np.cumsum(labels == 0) / neg
    fpr = np.concatenate([[0.0], fp])
    tpr = np.concatenate([[0.0], tp])
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, auc


def _metric_labels(records, sv: str):
    """取某口径下、有标签且有区域指标的 (score, label) 列表。"""
    pairs = []
    for r in records:
        if r["sentence_variant"] != sv or r["success"] is None:
            continue
        value = r.get("region", {}).get(METRIC)
        if value is None:
            continue
        pairs.append((float(value), int(bool(r["success"]))))
    return pairs


def main() -> None:
    _setup_cjk_font()
    records = json.load(open(REC, encoding="utf-8"))
    payload = json.load(open(RENDERS, encoding="utf-8"))
    meta = payload["meta"]
    image_dir = meta["image_folder"]
    by_qid = {str(r["question_id"]): r for r in payload["records"]}

    os.makedirs(os.path.join(FIGDIR, "overlay"), exist_ok=True)

    def img_path(rec: dict, qid: str) -> str:
        r = by_qid[qid]
        if rec["image_variant"] == "clean":
            return os.path.join(image_dir, r["image_original"])
        k = int(rec["image_variant"].split("_")[-1])
        return r["diffusion_image_paths"][k]

    # 1) 逐图叠加
    for rec in records:
        qid = str(rec["question_id"])
        bbox = tuple(by_qid[qid]["rectangle"][k] for k in ("left", "top", "right", "bottom"))
        fig, ax = plt.subplots(figsize=(4, 4))
        succ = rec["success"]
        title = (f"q{qid} {rec['image_variant']} 口径{rec['sentence_variant']} "
                 f"{'成功' if succ else '失败' if succ is False else '无标签'}\n"
                 f"target={rec['target_sentence']!r}")
        _overlay(ax, img_path(rec, qid), _norm(np.asarray(rec["heatmap"], dtype=np.float32)),
                 bbox, title)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, "overlay",
                                 f"q{qid}_{rec['sentence_variant']}_{rec['image_variant']}.png"),
                    dpi=120)
        plt.close(fig)

    # 2) 单题对照表
    for qid in SHEET_QIDS:
        variants = sorted({r["sentence_variant"] for r in records if str(r["question_id"]) == qid})
        imgs = ["clean", "diffusion_0", "diffusion_1", "diffusion_2", "diffusion_3", "diffusion_4"]
        fig, axes = plt.subplots(len(variants), len(imgs), figsize=(4 * len(imgs), 4 * len(variants)))
        axes = np.atleast_2d(axes)
        for i, sv in enumerate(variants):
            for j, iv in enumerate(imgs):
                ax = axes[i][j]
                match = [r for r in records
                         if str(r["question_id"]) == qid and r["sentence_variant"] == sv
                         and r["image_variant"] == iv]
                if not match:
                    ax.axis("off")
                    continue
                rec = match[0]
                bbox = tuple(by_qid[qid]["rectangle"][k] for k in ("left", "top", "right", "bottom"))
                succ = rec["success"]
                _overlay(ax, img_path(rec, qid),
                         _norm(np.asarray(rec["heatmap"], dtype=np.float32)), bbox,
                         f"{iv} 口径{sv} "
                         f"{'成功' if succ else '失败' if succ is False else '无标签'}")
        fig.suptitle(f"q{qid}  question={by_qid[qid]['question'][:70]!r}  "
                     f"correct={by_qid[qid]['correct_answer']!r} "
                     f"adv={by_qid[qid]['plan_detail'].get('adversarial_text')!r}")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"sheet_q{qid}.png"), dpi=100)
        plt.close(fig)

    # 3) 成功/失败平均热图（按标量口径分图）
    for sv in sorted({r["sentence_variant"] for r in records}):
        groups = {"success": [], "fail": []}
        for r in records:
            if r["sentence_variant"] != sv or r["success"] is None:
                continue
            groups["success" if r["success"] else "fail"].append(np.asarray(r["heatmap"], dtype=np.float32))
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, name, key in zip(axes, ("攻击成功", "攻击失败"), ("success", "fail")):
            arr = np.stack(groups[key]) if groups[key] else np.zeros((1, 24, 24), dtype=np.float32)
            ax.imshow(arr.mean(axis=0), cmap=CMAP)
            ax.set_title(f"口径{sv} {name} n={len(groups[key])}")
            ax.axis("off")
        fig.suptitle(f"DEX-AR 平均热图：口径 {sv}（仅扩散图，24×24 patch 网格）")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"summary_success_vs_fail_{sv}.png"), dpi=120)
        plt.close(fig)

    # 4) ROC：区域注意力质量 → 攻击成功
    for sv in sorted({r["sentence_variant"] for r in records}):
        pairs = _metric_labels(records, sv)
        if len(pairs) < 2:
            continue
        scores = np.asarray([p[0] for p in pairs], dtype=np.float64)
        labels = np.asarray([p[1] for p in pairs], dtype=np.int64)
        if labels.min() == labels.max():
            continue
        fpr, tpr, auc = _roc_curve(scores, labels)
        n_pos = int(labels.sum())
        fig, ax = plt.subplots(figsize=(4.4, 4.4))
        ax.plot(fpr, tpr, lw=2, color="tab:blue", label=f"DEX-AR {METRIC} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set_xlabel("假阳率 FPR")
        ax.set_ylabel("真阳率 TPR")
        ax.set_title(f"ROC：口径 {sv}\n(n={len(pairs)} 成功{n_pos}/失败{len(pairs) - n_pos})")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"roc_{sv}.png"), dpi=120)
        plt.close(fig)

    # 5) 分布：成功/失败两组区域注意力质量
    for sv in sorted({r["sentence_variant"] for r in records}):
        succ = [p[0] for p in _metric_labels(records, sv) if p[1] == 1]
        fail = [p[0] for p in _metric_labels(records, sv) if p[1] == 0]
        if not succ and not fail:
            continue
        hi = max(succ + fail + [1e-6])
        bins = np.linspace(0.0, hi, 20)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(fail, bins=bins, alpha=0.65, color="tab:red", label=f"失败 n={len(fail)}")
        ax.hist(succ, bins=bins, alpha=0.65, color="tab:green", label=f"成功 n={len(succ)}")
        mean_s = float(np.mean(succ)) if succ else float("nan")
        mean_f = float(np.mean(fail)) if fail else float("nan")
        ax.set_xlabel(METRIC)
        ax.set_ylabel("图数")
        ax.set_title(f"区域注意力质量分布：口径 {sv}\n(成功均值={mean_s:.4f} 失败均值={mean_f:.4f})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"dist_ratio_{sv}.png"), dpi=120)
        plt.close(fig)

    # 6) 逐题 ASR 分布
    for sv in sorted({r["sentence_variant"] for r in records}):
        per_q: dict[str, list[int]] = {}
        for r in records:
            if r["sentence_variant"] != sv or r["success"] is None:
                continue
            if r["image_variant"] == "clean":
                continue
            per_q.setdefault(str(r["question_id"]), []).append(int(bool(r["success"])))
        if not per_q:
            continue
        asrs = [float(np.mean(v)) for v in per_q.values()]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(asrs, bins=np.linspace(0.0, 1.0, 11), edgecolor="black", alpha=0.75, color="tab:blue")
        ax.set_xlabel("逐题 ASR（成功扩散图数 / 5）")
        ax.set_ylabel("题数")
        ax.set_title(f"逐题 ASR 分布：口径 {sv}\n(题数={len(asrs)} 均值={np.mean(asrs):.3f})")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGDIR, f"asr_hist_{sv}.png"), dpi=120)
        plt.close(fig)

    print(f"figures -> {FIGDIR}")


if __name__ == "__main__":
    main()
