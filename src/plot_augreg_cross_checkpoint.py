"""Plot where channel outliers occur in two AugReg checkpoints.

The input CSVs are per-image diagnostics from qualitative_augreg_outlier and
qualitative_augreg_small_outlier, each sampled with seed 20261211.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), constrained_layout=True)
    for ax, path, title in zip(
        axes,
        (args.tiny, args.small),
        ("ViT-Tiny AugReg · block 9, channel 41", "ViT-Small AugReg · block 6, channel 202"),
    ):
        rows = pd.read_csv(path)
        positions = rows.top_patch_row.to_numpy() * 14 + rows.top_patch_col.to_numpy()
        counts = np.bincount(positions, minlength=196).reshape(14, 14)
        image = ax.imshow(counts, cmap="magma", vmin=0, vmax=counts.max())
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Patch column")
        ax.set_ylabel("Patch row")
        ax.set_xticks([0, 3, 6, 9, 13])
        ax.set_yticks([0, 3, 6, 9, 13])
        fig.colorbar(image, ax=ax, label="Images with largest |value| at patch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
