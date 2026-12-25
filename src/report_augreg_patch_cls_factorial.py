"""Summarize paired ImageNet patch/CLS factorial experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def paired(frame: pd.DataFrame, patch: int, left: str, right: str) -> dict:
    labels = frame.label.to_numpy()
    a = frame[f"patch{patch}_cls_{left}"].to_numpy() == labels
    b = frame[f"patch{patch}_cls_{right}"].to_numpy() == labels
    delta = (a.astype(np.int8) - b.astype(np.int8)).astype(np.float64)
    mean = delta.mean() * 100
    margin = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) * 100
    return {"patch_bits": patch, "comparison": f"{left} minus {right}",
            "difference_pp": mean, "ci95_low_pp": mean - margin,
            "ci95_high_pp": mean + margin,
            "left_only_correct": int((a & ~b).sum()),
            "right_only_correct": int((~a & b).sum()), "images": len(delta)}


def analyze(folder: Path) -> None:
    summary = pd.read_csv(folder / "summary.csv")
    frame = pd.read_csv(folder / "per_image_predictions.csv")
    patches = sorted(int(x) for x in summary.patch_bits.unique() if x != 32)
    checks = [("selected41_a8", "a4"), ("selected41_a8", "control34_a8"),
              ("a8", "selected41_a8"), ("fp32", "a8")]
    comparisons = [paired(frame, p, a, b) for p in patches for a, b in checks]
    pd.DataFrame(comparisons).to_csv(folder / "paired_comparisons.csv", index=False)
    subset = summary[summary.patch_bits.isin(patches)].copy()
    colors = {"a4": "#64748b", "selected41_a8": "#2563eb",
              "control34_a8": "#94a3b8", "a8": "#ea580c", "fp32": "#16a34a"}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for cls in ["a4", "control34_a8", "selected41_a8", "a8", "fp32"]:
        rows = subset[subset.cls_policy == cls].sort_values("patch_bits")
        ax.plot(rows.patch_bits, rows.top1_pct, marker="o", label=cls, color=colors[cls])
    ax.set(xlabel="Patch output bits", ylabel="ImageNet top-1 accuracy (%)",
           xticks=patches, ylim=(0, 80), title="AugReg Tiny: patch and CLS precision at block outputs")
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "accuracy_by_patch_bits.png", dpi=180)
    plt.close(fig)
    print(subset[["policy", "top1_pct", "block_output_packed_bytes_per_image"]].to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
