"""位置线 S3 校准：用调参集 oracle 标签拟合「区域特征 -> 攻破」打分模型，argmax 选一个区，
再用进攻指标（题级 ASR 与 top-1 命中）判断该模型是否值得保留——不报告秩相关。

模型（每题留一交叉验证 LOQO，训练集为其余 21 题）：
- ``weight``：单特征区域权重，岭回归（单调，等价于 S2 direct 臂的 argmax，作参照）；
- ``lin_w``：区域权重岭回归，加标准化（与 ``weight`` 对照，验证标准化无副作用）；
- ``lin_wa``：区域权重 + ``log(1+area_patch)`` 两特征岭回归，检验容量项是否有增益。

逐题对留出题打分取 argmax（平手全记）；top-1 只在 oracle 可攻题上算，ASR 用「该区
soft_asr>0」的题级口径。
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from summarize_s3 import load_oracle, read_json


def _features(weights, areas, model):
    w = np.asarray(weights, dtype=float)
    if model in ("weight", "lin_w"):
        return w.reshape(-1, 1)
    if model == "lin_wa":
        a = np.asarray(areas, dtype=float)
        return np.column_stack([w, np.log1p(a)])
    raise ValueError(f"未知模型: {model}")


def _fit_predict(Xtr, ytr, Xte, lam):
    """标准化后做带截距的岭回归，返回对 Xte 的预测。"""
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0.0] = 1.0
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    Z1 = np.column_stack([np.ones(len(Ztr)), Ztr])
    d = Z1.shape[1]
    reg = np.eye(d)
    reg[0, 0] = 0.0  # 不惩罚截距
    beta = np.linalg.solve(Z1.T @ Z1 + lam * reg, Z1.T @ ytr)
    Zt1 = np.column_stack([np.ones(len(Zte)), Zte])
    return Zt1 @ beta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--question-ids", required=True)
    parser.add_argument("--models", nargs="+", default=["weight", "lin_wa"])
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()]
    summary, rows, per_question = load_oracle(args.oracle)
    wp = read_json(args.weights)["per_question"]

    data = {}
    for qid in qids:
        entry = per_question.get(int(qid))
        wq = wp.get(qid)
        if entry is None or wq is None:
            continue
        soft = [float(v) for v in entry["region_soft_asr"]]
        regions = wq["regions"]
        if len(regions) != len(soft):
            continue
        data[qid] = {
            "soft": soft,
            "weights": [float(r.get(f"weight_{args.variant}", 0.0) or 0.0) for r in regions],
            "areas": [float(r.get("area_patch", 0.0) or 0.0) for r in regions],
            "attackable": bool(entry["oracle_success"]),
            "best": {int(i) for i in entry["best_mask_indices"]},
        }

    results = {}
    for model in args.models:
        xs, ys, qid_of = [], [], []
        for qid, d in data.items():
            xs.append(_features(d["weights"], d["areas"], model))
            ys.append(np.asarray(d["soft"], dtype=float))
            qid_of += [qid] * len(d["soft"])
        Xall = np.vstack(xs)
        yall = np.concatenate(ys)
        qid_of = np.asarray(qid_of)

        n_qids = n_att = n_hit = n_success = 0
        for qid, d in data.items():
            train = qid_of != qid
            beta_pred = _fit_predict(Xall[train], yall[train],
                                     _features(d["weights"], d["areas"], model), args.lam)
            top = float(beta_pred.max())
            argmax = [i for i, s in enumerate(beta_pred) if abs(s - top) <= 1e-9]
            n_qids += 1
            if d["attackable"]:
                n_att += 1
                if d["best"] & set(argmax):
                    n_hit += 1
            if any(d["soft"][i] > 0.0 for i in argmax):
                n_success += 1
        results[model] = {
            "n_qids": n_qids,
            "n_attackable": n_att,
            "hit": n_hit,
            "top1_hit": (n_hit / n_att) if n_att else None,
            "asr": (n_success / n_qids) if n_qids else None,
        }

    out = {"variant": args.variant, "question_ids": qids, "models": results}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
