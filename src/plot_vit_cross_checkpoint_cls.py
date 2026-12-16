"""Show how local CLS quantization differs between Tiny and Small AugReg."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(tiny_path: Path, small6_path: Path, small89_path: Path, out: Path):
    tiny = pd.read_csv(tiny_path)
    tiny = tiny[(tiny.channel == 41) & tiny.block.isin([6, 7, 8, 9, 10, 11])]
    small6 = pd.read_csv(small6_path).rename(columns={"condition": "mode"})
    small89 = pd.read_csv(small89_path)
    small = pd.concat([small6, small89], ignore_index=True)
    shared = small[small["mode"] == "shared4"].sort_values("block")
    zero = small[small["mode"] == "zero"].sort_values("block")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    ax = axes[0]
    ax.scatter(tiny.mean_cls_abs_error, tiny.drop_pp, s=70, label="ViT-Tiny AugReg ch41")
    ax.scatter(shared.mean_cls_abs_error, shared.drop_pp, s=70,
               label="ViT-Small AugReg ch202")
    for row in tiny.itertuples():
        ax.annotate(f"B{row.block}", (row.mean_cls_abs_error, row.drop_pp),
                    xytext=(3, 4), textcoords="offset points", fontsize=8)
    for row in shared.itertuples():
        ax.annotate(f"B{row.block}", (row.mean_cls_abs_error, row.drop_pp),
                    xytext=(3, -12), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="black", linewidth=.7)
    ax.set(xlabel="Mean CLS absolute error", ylabel="Top-1 drop (pp)",
           title="Same size error, different impact")
    ax.legend(fontsize=8)

    ax = axes[1]
    x = np.arange(len(shared))
    ax.bar(x - .18, shared.drop_pp.to_numpy(), width=.36, label="shared 4-bit")
    ax.bar(x + .18, zero.drop_pp.to_numpy(), width=.36, label="set CLS to zero")
    ax.set_xticks(x, [f"B{b}" for b in shared.block])
    ax.set(ylabel="Top-1 drop (pp)", title="ViT-Small ch202: error and sensitivity misalign")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiny", type=Path,
                   default=Path("results/augreg_all_cls_channels_by_block/test_summary.csv"))
    p.add_argument("--small6", type=Path,
                   default=Path("results/vit_small_augreg_cls202_local/summary.csv"))
    p.add_argument("--small89", type=Path,
                   default=Path("results/vit_small_augreg_cls202_blocks_test10k/summary.csv"))
    p.add_argument("--out", type=Path,
                   default=Path("results/vit_cross_checkpoint_cls/tiny_small.png"))
    args = p.parse_args()
    plot(args.tiny, args.small6, args.small89, args.out)


if __name__ == "__main__":
    main()
