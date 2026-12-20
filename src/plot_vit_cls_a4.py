"""Plot the CLS-only AugReg-Tiny channel-41 block trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def run(summary: Path, ranges: Path, out: Path) -> None:
    frame = pd.read_csv(summary)
    table = frame.pivot(index="block", columns="mode", values="top1_pct").sort_index()
    diagnostic = pd.read_csv(ranges)
    diagnostic = diagnostic[(diagnostic["bit"] == 4) & (diagnostic["seed"] == 0)]
    if diagnostic.duplicated("block").any():
        diagnostic = diagnostic.drop_duplicates("block")
    zeros = diagnostic.set_index("block").reindex(table.index).shared_cls_zero_fraction * 100
    if zeros.isna().any():
        raise ValueError("Missing CLS-zero fraction")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mode, color in (("shared4", "#d55e00"), ("separate4", "#0072b2"), ("zero", "#333333")):
        ax.plot(table.index, table[mode], marker="o", linewidth=2, color=color,
                label={"shared4": "Shared-range A4", "separate4": "CLS-range A4", "zero": "Forced zero"}[mode])
    ax.axhline(float(frame.baseline_top1_pct.iloc[0]), linestyle=":", color="gray", label="FP32 baseline")
    ax.set_xlabel("Block (zero-indexed)")
    ax.set_ylabel("ImageNet top-1 accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=.2)
    other = ax.twinx()
    other.bar(table.index, zeros, width=.5, alpha=.12, color="#d55e00", label="Shared A4 CLS=0")
    other.set_ylim(0, 105)
    other.set_ylabel("Shared A4: quantized CLS value = 0 (%)")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = other.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="lower left", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.summary, args.ranges, args.out)
