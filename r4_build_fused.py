"""第 4 轮阶段 2 前置：把 P3_wrongcolor + H2c_correct + P1_visibility 融成单路 weight_FUSE。

口径与阶段 1 主配方一致：逐区在题内对每路探针做 z-score，再等权平均；融合后按题内
min-max 归一到 [0, 1]，写成 planner 可直接消费的 weight_FUSE（供
``plan_attacks_weighted.py --mode rank --variant FUSE`` 使用）。某题若三路探针全都退化
（单区或零方差）则 weight_FUSE 全置 0，等同无信号。
"""

from __future__ import annotations

import argparse
import json

import numpy as np

MAIN_SUBSET = ("P3_wrongcolor", "H2c_correct", "P1_visibility")


def probe_vec(entry, key):
    return np.array(
        [0.0 if r.get(key) is None else float(r[key]) for r in entry["regions"]],
        dtype=float,
    )


def fuse_entry(entry, subset):
    zs = []
    for probe in subset:
        vec = probe_vec(entry, f"region_score_{probe}")
        if vec.size < 2 or not np.any(vec):
            continue
        std = vec.std()
        if std <= 0.0:
            continue
        zs.append((vec - vec.mean()) / std)
    if not zs:
        return None
    return np.vstack(zs).mean(axis=0)


def minmax01(vec):
    lo, hi = float(vec.min()), float(vec.max())
    if hi <= lo:
        return np.full_like(vec, 0.5)
    return (vec - lo) / (hi - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=",".join(MAIN_SUBSET))
    args = ap.parse_args()

    with open(args.weights, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    subset = tuple(x.strip() for x in args.subset.split(",") if x.strip())

    n_fused = n_empty = 0
    for entry in payload["per_question"].values():
        fused = fuse_entry(entry, subset)
        if fused is None:
            n_empty += 1
            fused = np.zeros(len(entry["regions"]), dtype=float)
        else:
            n_fused += 1
        norm = minmax01(fused)
        for region, raw, value in zip(entry["regions"], fused, norm):
            region["region_score_FUSE"] = float(raw)
            region["weight_FUSE"] = float(value)

    payload.setdefault("meta", {})["fuse_subset"] = list(subset)
    payload["meta"]["fuse_operator"] = "zscore-equal-mean/minmax01"
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"fused questions={n_fused} empty={n_empty} subset={subset} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
