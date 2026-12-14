"""Visualize the all-block, all-CLS-channel AugReg screen and confirmations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder: Path):
    rank = pd.read_csv(folder / "rank_summary.csv")
    test = pd.read_csv(folder / "test_summary.csv")
    matrix = rank.pivot(index="block", columns="channel", values="drop_pp")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                   gridspec_kw={"width_ratios": [2.0, 1.0]})
    limit = max(1, float(np.nanmax(matrix.to_numpy())))
    heat = ax1.imshow(matrix, aspect="auto", interpolation="nearest", cmap="YlOrRd",
                      vmin=0, vmax=limit)
    ax1.axvline(41, color="royalblue", linewidth=1.2, linestyle="--")
    ax1.set(xlabel="CLS channel", ylabel="Transformer block", title="All-channel screen (rank)")
    ax1.set_yticks(range(12))
    ax1.set_xticks([0, 41, 80, 120, 160, 191])
    fig.colorbar(heat, ax=ax1, label="Top-1 accuracy drop (percentage points)")

    others = test.loc[test.channel != 41]
    channel41 = test.loc[test.channel == 41]
    ax2.scatter(others.block, others.drop_pp, color="gray", alpha=.65,
                s=24, label="Other selected channels")
    ax2.plot(channel41.block, channel41.drop_pp, "o-", color="royalblue",
             linewidth=1.5, markersize=5, label="Channel 41")
    ax2.axhline(0, color="black", linewidth=.7)
    ax2.set(xlabel="Transformer block", ylabel="Top-1 accuracy drop (pp)",
            title="Independent confirmation (test)")
    ax2.set_xticks(range(12))
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "all_cls_channels_by_block.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path,
                   default=Path("results/augreg_all_cls_channels_by_block"))
    plot(p.parse_args().folder)


if __name__ == "__main__":
    main()
