"""Pairwise intervals and a mechanism figure for isolated channel-41 block sweeps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def interval(delta, rng, repeats=3000):
    estimates = []
    for start in range(0, repeats, 200):
        count = min(200, repeats - start)
        samples = rng.integers(0, len(delta), (count, len(delta)))
        estimates.extend(delta[samples].mean(axis=1) * 100)
    return np.quantile(estimates, [.025, .975])


def run(args):
    per_image = pd.read_csv(args.input / "per_image.csv")
    table = per_image.pivot(index="image_index", columns="condition", values="correct")
    if len(table) != 10000 or table.isna().any().any():
        raise ValueError("Expected complete ten-thousand-image predictions")
    rng = np.random.default_rng(20261211)
    rows = []
    for block in range(6, 12):
        shared = table[f"block{block}_shared4"].to_numpy()
        separate = table[f"block{block}_separate4"].to_numpy()
        before = table.baseline.to_numpy()
        lo, hi = interval(separate - shared, rng)
        rows.append({"block": block, "shared4_top1_pct": shared.mean() * 100,
                     "separate4_top1_pct": separate.mean() * 100,
                     "fp32_top1_pct": before.mean() * 100,
                     "separate_minus_shared_pp": (separate - shared).mean() * 100,
                     "bootstrap_95_lower_pp": lo, "bootstrap_95_upper_pp": hi,
                     "shared_wrong_separate_correct": int(((shared == 0) & (separate == 1)).sum()),
                     "shared_correct_separate_wrong": int(((shared == 1) & (separate == 0)).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.input / "paired_comparisons.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    trajectory = pd.read_csv(args.trajectory).set_index("block").loc[6:11]
    ranges = pd.read_csv(args.ranges)
    ranges = ranges.loc[ranges.bit == 4].groupby("block").shared_cls_zero_fraction.agg(["min", "max"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(trajectory.index, trajectory.median_max_abs_patch, "o-", label="Largest patch value (median)")
    ax.plot(trajectory.index, trajectory.median_abs_cls, "s-", label="CLS value (median)")
    ax.set_yscale("log")
    ax.set_xlabel("Block output")
    ax.set_ylabel("|Channel 41 value| (log scale)")
    ax.set_xticks(range(6, 12))
    ax.legend(loc="upper left", fontsize=8)
    ax.axvline(6.5, color="0.5", linestyle=":")
    ax.text(6.6, 200, "Outlier appears\nafter block 7 MLP", fontsize=9)
    ax2 = axes[1]
    ax2.axhline(summary.fp32_top1_pct.iloc[0], color="0.4", linestyle="--", label="FP32 75.19%")
    ax2.plot(summary.block, summary.shared4_top1_pct, "o-", label="Shared 4-bit range")
    ax2.plot(summary.block, summary.separate4_top1_pct, "s-", label="CLS-specific 4-bit range")
    ax2.set_xlabel("Quantized block output (only channel 41)")
    ax2.set_ylabel("ImageNet Top-1 accuracy (%)")
    ax2.set_xticks(range(6, 12))
    ax2.set_ylim(15, 80)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.annotate("CLS rounds to 0 in\nall 10k images, 5 seeds", xy=(8, 35.65), xytext=(7.15, 53),
                 arrowprops={"arrowstyle": "->"}, fontsize=8)
    fig.suptitle("ViT-Tiny AugReg: outlier onset and position-dependent effect of CLS collapse")
    fig.tight_layout()
    fig.savefig(args.input / "mechanism_sweep.png", dpi=180)
    plt.close(fig)
    if not ((ranges.loc[6, "max"] == 0) and (ranges.loc[7:11, "min"] == 1).all()):
        raise ValueError("Unexpected zero-fraction pattern across calibration seeds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/augreg_channel41_block_sweep_20261211"))
    parser.add_argument("--trajectory", type=Path,
                        default=Path("results/augreg_outlier_trajectory_20261211/trajectory.csv"))
    parser.add_argument("--ranges", type=Path, default=Path("results/augreg_channel41_ranges_20261211.csv"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
