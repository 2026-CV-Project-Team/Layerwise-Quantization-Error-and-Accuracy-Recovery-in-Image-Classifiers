"""Paired comparisons of block/channel CLS policies with quantized patches."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COMPARISONS = [
    ("late4_all_a8", "early4_all_a8"),
    ("late6_all_a8", "early6_all_a8"),
    ("a8", "late6_all_a8"),
    ("late4_all_a8", "late4_four_channels_a8"),
    ("late4_four_channels_a8", "selected41_a8"),
    ("late4_all_a8", "a8"),
]


def run(groups: Path, reference: Path) -> None:
    a = pd.read_csv(groups / "per_image_predictions.csv")
    b = pd.read_csv(reference / "per_image_predictions.csv")
    if not a.image_index.equals(b.image_index) or not a.label.equals(b.label):
        raise ValueError("Group and reference predictions use different images or labels")
    table = a.merge(b.drop(columns=["label", "fp32"]), on="image_index",
                    validate="one_to_one")
    rows = []
    for patch in (4, 6):
        for left, right in COMPARISONS:
            left_ok = table[f"patch{patch}_cls_{left}"].to_numpy() == table.label.to_numpy()
            right_ok = table[f"patch{patch}_cls_{right}"].to_numpy() == table.label.to_numpy()
            delta = left_ok.astype(np.float64) - right_ok.astype(np.float64)
            mean = delta.mean() * 100
            margin = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) * 100
            rows.append({"patch_bits": patch, "left": left, "right": right,
                         "difference_pp": mean, "ci95_low_pp": mean - margin,
                         "ci95_high_pp": mean + margin,
                         "left_only_correct": int((left_ok & ~right_ok).sum()),
                         "right_only_correct": int((~left_ok & right_ok).sum()),
                         "images": len(delta)})
    result = pd.DataFrame(rows)
    result.to_csv(groups / "paired_with_reference.csv", index=False)
    group_summary = pd.read_csv(groups / "summary.csv")
    ref_summary = pd.read_csv(reference / "summary.csv")
    policy_order = ["a4", "selected41_a8", "late4_four_channels_a8",
                    "early6_all_a8", "late4_all_a8", "late6_all_a8", "a8"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, patch in zip(axes, (4, 6)):
        accuracies = []
        for policy in policy_order:
            source = group_summary if policy in group_summary.cls_policy.values else ref_summary
            row = source[(source.patch_bits == patch) & (source.cls_policy == policy)]
            accuracies.append(float(row.top1_pct.iloc[0]))
        colors = ["#64748b", "#2563eb", "#38bdf8", "#94a3b8",
                  "#f59e0b", "#ea580c", "#16a34a"]
        ax.bar(range(len(policy_order)), accuracies, color=colors)
        ax.set(title=f"Patch A{patch}", xticks=range(len(policy_order)),
               xticklabels=["CLS A4", "4 positions", "4 ch × 4 blocks", "early 6",
                            "late 4", "late 6", "CLS A8"], ylim=(0, 80))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("ImageNet top-1 accuracy (%)")
    fig.tight_layout()
    fig.savefig(groups / "group_policy_accuracy.png", dpi=180)
    plt.close(fig)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    run(args.groups, args.reference)
