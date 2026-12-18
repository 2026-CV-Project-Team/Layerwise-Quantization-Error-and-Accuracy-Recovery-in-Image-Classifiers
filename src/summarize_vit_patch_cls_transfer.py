"""Summarize paired CLS policy comparisons across ImageNet and CIFAR models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAIRS = [
    ("late6_all_a8", "early6_all_a8"),
    ("a8", "late6_all_a8"),
    ("selected41_a8", "a4"),
    ("selected41_a8", "control34_a8"),
    ("c202_b6_8_9_10_a8", "c41_b6_8_9_10_a8"),
    ("c256_b7to10_a8", "selected41_a8"),
]

LABELS = {
    "deit_tiny_test10k": "DeiT Tiny / ImageNet",
    "augreg_small_test5k": "AugReg Small / ImageNet",
    "deit_small_test5k": "DeiT Small / ImageNet",
    "cifar10_test10k": "AugReg Tiny / CIFAR-10",
    "cifar100_test10k": "AugReg Tiny / CIFAR-100",
    "deit_tiny_cifar10_test10k": "DeiT Tiny / CIFAR-10",
}


def summarize(folder: Path) -> list[dict]:
    frame = pd.read_csv(folder / "per_image_predictions.csv")
    y = frame.label.to_numpy()
    rows = []
    patches = sorted({int(col.split("_cls_")[0].replace("patch", ""))
                      for col in frame.columns if col.startswith("patch")})
    for patch in patches:
        for left, right in PAIRS:
            a, b = f"patch{patch}_cls_{left}", f"patch{patch}_cls_{right}"
            if a not in frame or b not in frame:
                continue
            left_ok, right_ok = frame[a].to_numpy() == y, frame[b].to_numpy() == y
            delta = left_ok.astype(np.float64) - right_ok.astype(np.float64)
            mean = 100 * delta.mean()
            margin = 196 * delta.std(ddof=1) / np.sqrt(len(delta))
            rows.append({"patch_bits": patch, "left": left, "right": right,
                         "difference_pp": mean, "ci95_low_pp": mean-margin,
                         "ci95_high_pp": mean+margin,
                         "left_only_correct": int((left_ok & ~right_ok).sum()),
                         "right_only_correct": int((~left_ok & right_ok).sum()),
                         "images": len(y)})
    pd.DataFrame(rows).to_csv(folder / "paired_comparisons.csv", index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    combined = []
    plot_rows = []
    for folder in args.folders:
        rows = summarize(folder)
        combined.extend({"experiment": folder.name, **row} for row in rows)
        summary = pd.read_csv(folder / "summary.csv")
        for policy in ("a4", "late6_all_a8", "early6_all_a8", "a8"):
            key = f"patch6_cls_{policy}"
            match = summary[summary.policy == key]
            if not match.empty:
                plot_rows.append({"experiment": LABELS.get(folder.name, folder.name), "policy": policy,
                                  "top1_pct": float(match.top1_pct.iloc[0])})
    pd.DataFrame(combined).to_csv(args.out / "paired_all.csv", index=False)
    plot = pd.DataFrame(plot_rows)
    pivot = plot.pivot(index="experiment", columns="policy", values="top1_pct")
    pivot = pivot[[col for col in ("a4", "early6_all_a8", "late6_all_a8", "a8")
                   if col in pivot]]
    ax = pivot.plot(kind="bar", figsize=(12, 5.5), width=.82,
                    color=["#64748b", "#94a3b8", "#ea580c", "#16a34a"][:len(pivot.columns)])
    ax.set(ylabel="Top-1 accuracy (%)", xlabel="", ylim=(0, 100),
           title="Patch A6: CLS precision policies across models and datasets")
    ax.grid(axis="y", alpha=.2)
    ax.legend(title="CLS policy", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(args.out / "cross_model_policy_accuracy.png", dpi=180)
    plt.close()
    print(pd.DataFrame(combined).to_string(index=False))


if __name__ == "__main__":
    main()
