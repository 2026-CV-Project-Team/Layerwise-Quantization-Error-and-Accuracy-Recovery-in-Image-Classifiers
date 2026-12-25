"""Plot error size and classification effect for DeiT-Small CLS channel 256."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.summary)
    table = table[table.channel == 256].sort_values("block")
    if table.empty:
        raise ValueError("Channel 256 is absent")
    x = table.block.to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    axes[0].plot(x, table.mean_cls_abs_error, color="#2477a5", marker="o")
    axes[0].set_ylabel("Mean CLS absolute error")
    axes[1].plot(x, table.cls_zero_pct, color="#a55a18", marker="o")
    axes[1].set_ylabel("CLS rounded to zero (%)")
    axes[2].bar(x, table.drop_pp, color="#7056a0")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_ylabel("Top-1 drop (pp)")
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xlabel("Block")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("DeiT-Small, CLS channel 256: local 4-bit intervention (1,000 images)")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
