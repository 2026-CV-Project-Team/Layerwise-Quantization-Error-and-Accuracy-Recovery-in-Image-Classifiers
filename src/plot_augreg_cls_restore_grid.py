"""Plot single-position A8 restoration gains across candidate CLS channels and blocks."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


SOURCE = Path("results/augreg_cls_restore_grid_rank500_candidates/summary.csv")
OUTPUT = Path("results/augreg_cls_joint_policies/restore_grid_heatmap.png")


def main():
    table = pd.read_csv(SOURCE)
    channels = [41, 34, 39, 52, 77, 6, 20, 86, 113, 115, 10, 21, 53, 72, 92, 166]
    matrix = table.pivot(index="block", columns="channel", values="gain_pp").loc[
        range(12), channels]
    values = matrix.to_numpy()
    norm = TwoSlopeNorm(vmin=min(-2, float(values.min())), vcenter=0,
                        vmax=max(5.2, float(values.max())))
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    image = ax.imshow(values, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(len(channels)), channels)
    ax.set_yticks(range(12), range(12))
    ax.set(xlabel="CLS channel", ylabel="Block output", title="One-position A8 restoration gain on rank 500")
    fig.colorbar(image, ax=ax, label="Top-1 gain over all-CLS-A4 (pp)")
    for block, channel in ((7, 41), (6, 10), (8, 41), (6, 115)):
        column = channels.index(channel)
        ax.text(column, block, f"{values[block, column]:.1f}", ha="center", va="center",
                fontsize=8, fontweight="bold", color="white")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
