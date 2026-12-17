"""Plot matched CLS block-policy gains across three additional ViT checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def gain(path: Path, baseline: str, policy: str) -> float:
    table = pd.read_csv(path).set_index("policy")
    return float(table.loc[policy, "top1_pct"] - table.loc[baseline, "top1_pct"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/vit_cross_joint"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = ["DeiT-Tiny", "AugReg Small", "DeiT-Small"]
    local = [
        (args.root / "deit_policies/test10k/summary.csv", "cross_top4"),
        (args.root / "small_policies/test5k/summary.csv", "cross_anchor"),
        (args.root / "deit_small_selected/test5k/summary.csv", "cross_top4"),
    ]
    full = [
        args.root / "deit_full_test10k/summary.csv",
        args.root / "small_full_test5k/summary.csv",
        args.root / "deit_small_full_test5k/summary.csv",
    ]
    local_values = np.array([
        [gain(path, "all_cls4", selected),
         gain(path, "all_cls4", "cross_early4_all"),
         gain(path, "all_cls4", "cross_late4_all"),
         gain(path, "all_cls4", "all_cls8")]
        for path, selected in local
    ])
    full_values = np.array([
        [gain(path, "w4a4_shared", "cross_early4_all" if index < 2 else "early4_all"),
         gain(path, "w4a4_shared", "cross_late4_all" if index < 2 else "late4_all"),
         gain(path, "w4a4_shared", "a8_all_cls")]
        for index, path in enumerate(full)
    ])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(models))
    for axis, values, labels, colors in [
        (axes[0], local_values,
         ["Selected 4 positions", "First 4 blocks", "Last 4 blocks", "All CLS A8"],
         ["#a86640", "#639bc2", "#355f9c", "#4a4a4a"]),
        (axes[1], full_values,
         ["First 4 blocks", "Last 4 blocks", "All CLS A8"],
         ["#639bc2", "#355f9c", "#4a4a4a"]),
    ]:
        width = 0.78 / len(labels)
        for index, (label, color) in enumerate(zip(labels, colors)):
            axis.bar(x - 0.39 + width * (index + 0.5), values[:, index],
                     width=width, label=label, color=color)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, models, rotation=15)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8, loc="upper left")
    axes[0].set_title("CLS-only fake quantization")
    axes[1].set_title("Full W4A4 fake quantization")
    axes[0].set_ylabel("Top-1 gain over all-CLS A4 baseline (pp)")
    fig.suptitle("Precision allocation: selected channels versus block range")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
