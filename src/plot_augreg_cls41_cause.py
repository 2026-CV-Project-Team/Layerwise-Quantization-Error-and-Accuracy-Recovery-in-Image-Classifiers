"""Plot the controlled CLS41 error-path and equal-error comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot(repair_path: Path, equal_path: Path, out: Path):
    repair = pd.read_csv(repair_path)
    equal = pd.read_csv(equal_path)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ax = axes[0]
    colors = {"cls41": "#e07a2f", "cls_other": "#3274b3",
              "all_cls": "#26965b", "patch": "#777777"}
    for condition in ("cls41", "cls_other", "all_cls", "patch"):
        subset = repair[repair.condition == condition].sort_values("target_block")
        ax.plot(subset.target_block, subset.top1_pct, "o-", label=condition,
                color=colors[condition])
    baseline = float(equal.baseline_top1_pct.iloc[0])
    corrupt = float(repair[repair.condition == "corrupt"].top1_pct.iloc[0])
    ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label="FP32")
    ax.axhline(corrupt, color="#ae3d3d", linestyle=":", linewidth=1, label="corrupt")
    ax.set(xlabel="Repair at block output", ylabel="Top-1 accuracy (%)",
           title="Where block-7 error flows")
    ax.set_xticks([8, 9, 10, 11])
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    for channel in (41, 34, 39, 52):
        subset = equal[(equal.channel == channel) & (equal["shift"] == 10)].sort_values("block")
        ax.plot(subset.block, subset.drop_pp, "o-", label=f"channel {channel}")
    ax.set(xlabel="Injection block", ylabel="Top-1 drop (pp)",
           title="Same +10 error in different channels")
    ax.set_xticks([7, 8, 9, 10, 11])
    ax.legend(fontsize=7)

    ax = axes[2]
    subset = equal[(equal.channel == 41) & (equal["shift"] == 1)].sort_values("block")
    ax.plot(subset.block, subset.mean_logit_nmse, "o-", color="#3274b3")
    ax.set(xlabel="Injection block", ylabel="Mean logit NMSE",
           title="Same +1 error in channel 41")
    ax.set_xticks([7, 8, 9, 10, 11])

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repair", type=Path,
                   default=Path("results/augreg_cls41_repair_path/summary.csv"))
    p.add_argument("--equal", type=Path,
                   default=Path("results/augreg_equal_cls_error/summary.csv"))
    p.add_argument("--out", type=Path,
                   default=Path("results/augreg_cls41_cause/cls41_cause.png"))
    args = p.parse_args()
    plot(args.repair, args.equal, args.out)


if __name__ == "__main__":
    main()
