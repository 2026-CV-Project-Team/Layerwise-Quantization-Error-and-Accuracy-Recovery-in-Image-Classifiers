"""Plot block-9 CLS channel diagnostics from saved sweep tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/augreg_cls_channel_sweep"))
    args = p.parse_args()
    rank = pd.read_csv(args.root / "rank_all_channels.csv")
    test = pd.read_csv(args.root / "test_selected_channels.csv")
    zero_path = args.root / "test_zero_selected_channels.csv"
    has_zero = zero_path.exists()
    fig, axes = plt.subplots(1, 3 if has_zero else 2, figsize=(14 if has_zero else 10, 4))

    ax = axes[0]
    ax.scatter(rank.channel, rank.drop_pp, s=12, color="#64748b", alpha=.75)
    special = rank.loc[rank.channel == 41].iloc[0]
    ax.scatter([41], [special.drop_pp], s=70, color="#dc2626", zorder=3)
    ax.annotate("ch 41: +12.22 pp loss", (41, special.drop_pp), xytext=(55, 10),
                arrowprops={"arrowstyle": "->", "color": "#dc2626"}, fontsize=9)
    ax.axhline(0, color="black", linewidth=.6)
    ax.set(xlabel="CLS channel", ylabel="Top-1 loss (pp)",
           title="A. 192-channel rank screen (5,000 images)")
    ax.grid(alpha=.2)

    ax = axes[1]
    ax.scatter(test.mean_cls_abs_error, test.drop_pp, s=30, color="#2563eb")
    r = test.loc[test.channel == 41].iloc[0]
    ax.annotate("ch 41", (r.mean_cls_abs_error, r.drop_pp),
                xytext=(-48, -18), textcoords="offset points", fontsize=9)
    ax.axhline(0, color="black", linewidth=.6)
    ax.set(xlabel="Mean absolute CLS change", ylabel="Top-1 loss (pp)",
           title="B. Held-out A4 check (10,000 images)")
    ax.grid(alpha=.2)
    zoom = ax.inset_axes([.40, .42, .56, .48])
    zoom.scatter(test.mean_cls_abs_error, test.drop_pp, s=20, color="#2563eb")
    zoom.set(xlim=(0, 1.1), ylim=(-.28, .48))
    zoom.text(.02, .98, "Other selected channels", transform=zoom.transAxes,
              va="top", fontsize=8)
    zoom.tick_params(labelsize=7)
    zoom.grid(alpha=.2)
    for ch, offset in ((34, (-32, 5)), (39, (4, -12))):
        row = test.loc[test.channel == ch].iloc[0]
        zoom.annotate(f"ch {ch}", (row.mean_cls_abs_error, row.drop_pp),
                      xytext=offset, textcoords="offset points", fontsize=7)

    if has_zero:
        zero = pd.read_csv(zero_path)
        ax = axes[2]
        ax.scatter(zero.mean_removed_abs_value, zero.drop_pp, s=30, color="#16a34a")
        r = zero.loc[zero.channel == 41].iloc[0]
        ax.annotate("ch 41", (r.mean_removed_abs_value, r.drop_pp),
                    xytext=(-48, -18), textcoords="offset points", fontsize=9)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(xlabel="Mean absolute value removed", ylabel="Top-1 loss (pp)",
               title="C. Held-out zero ablation (10,000 images)")
        ax.grid(alpha=.2)
        zoom = ax.inset_axes([.40, .42, .56, .48])
        zoom.scatter(zero.mean_removed_abs_value, zero.drop_pp, s=20, color="#16a34a")
        zoom.set(xlim=(0, 1.9), ylim=(-.3, 1.15))
        zoom.text(.02, .98, "Other selected channels", transform=zoom.transAxes,
                  va="top", fontsize=8)
        zoom.tick_params(labelsize=7)
        zoom.grid(alpha=.2)
        for ch, offset in ((52, (-25, 5)), (34, (5, 5)), (39, (5, -12))):
            row = zero.loc[zero.channel == ch].iloc[0]
            zoom.annotate(f"ch {ch}", (row.mean_removed_abs_value, row.drop_pp),
                          xytext=offset, textcoords="offset points", fontsize=7)

    fig.tight_layout()
    output = args.root / "channel_sweep.png"
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
