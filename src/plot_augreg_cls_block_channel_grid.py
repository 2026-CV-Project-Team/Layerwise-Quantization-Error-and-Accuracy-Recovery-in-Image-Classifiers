"""Plot same-channel, different-block CLS A4 experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = {41: "#dc2626", 34: "#2563eb", 39: "#16a34a", 52: "#ca8a04"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/augreg_cls_block_channel_grid_a4"))
    args = p.parse_args()
    rank = pd.read_csv(args.root / "rank_summary.csv")
    test = pd.read_csv(args.root / "test_summary.csv")
    rank = rank.loc[rank["mode"] == "shared4"]
    test = test.loc[test["mode"] == "shared4"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for channel, color in COLORS.items():
        r = rank.loc[rank.channel == channel].sort_values("block")
        t = test.loc[test.channel == channel].sort_values("block")
        for ax in axes[0]:
            ax.plot(r.block, r.drop_pp, linestyle="--", color=color, alpha=.35, linewidth=1)
            ax.plot(t.block, t.drop_pp, marker="o", markersize=4, color=color,
                    label=f"CLS ch {channel}")
        axes[1, 0].plot(t.block, t.mean_cls_abs_error, marker="o", markersize=4,
                        color=color, label=f"CLS ch {channel}")
        axes[1, 1].plot(t.block, t.cls_zero_pct, marker="o", markersize=4,
                        color=color, label=f"CLS ch {channel}")
    axes[0, 0].set(title="A. Top-1 accuracy loss", ylabel="Loss vs FP32 (pp)")
    axes[0, 1].set(title="B. Accuracy loss, zoom", ylim=(-2, 5))
    axes[1, 0].set(title="C. Mean CLS value change", ylabel="Mean absolute error")
    axes[1, 1].set(title="D. CLS values rounded to zero", ylabel="Percent (%)", ylim=(-2, 102))
    for ax in axes.flat:
        ax.set_xticks(range(12))
        ax.axhline(0, color="black", linewidth=.5)
        ax.axvline(7, color="#64748b", linewidth=.8, linestyle=":")
        ax.grid(alpha=.2)
    for ax in axes[1]:
        ax.set_xlabel("Block index (0 to 11)")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("ViT-Tiny AugReg: one CLS channel quantized at one block at a time\n"
                 "solid = test 10,000; dashed = rank 5,000", fontsize=13)
    fig.tight_layout()
    output = args.root / "block_channel_grid.png"
    fig.savefig(output, dpi=170)
    print(output)


if __name__ == "__main__":
    main()
