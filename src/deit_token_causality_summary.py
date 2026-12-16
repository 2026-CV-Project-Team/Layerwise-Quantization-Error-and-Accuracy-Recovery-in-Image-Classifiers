"""Build paired summaries and a figure for the DeiT token intervention experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .exp_imagenet import ROOT

EARLY_SOURCES = ("patch_embed", "block0")
NATURAL = ("both", "patch_only", "cls_only")
LABELS = {"both": "All token errors", "patch_only": "Patch errors only", "cls_only": "CLS error only"}
COLORS = {"both": "#3c526b", "patch_only": "#d06c21", "cls_only": "#287e80"}


def paired_interval(values, seed=71):
    rng = np.random.default_rng(seed)
    means = np.empty(2000)
    for start in range(0, len(means), 50):
        selection = rng.integers(0, len(values), size=(50, len(values)))
        means[start:start + 50] = values[selection].mean(axis=1)
    return np.quantile(means, (0.025, 0.975))


def paired_table(primary, destination):
    per_image = pd.read_csv(primary / "per_image.csv")
    rows = []
    pairs = (
        ("patch_only", "cls_only"),
        ("matched_patches", "matched_cls"),
        ("random_one_patch", "random_cls"),
    )
    for source, group in per_image.groupby("source", sort=False):
        values = group.pivot(index="image_index" if "image_index" in group else "rank_index", columns="condition", values="logit_nmse")
        for a, b in pairs:
            if a not in values or b not in values:
                continue
            diff = (values[a] - values[b]).to_numpy()
            low, high = paired_interval(diff)
            rows.append({
                "source": source, "a": a, "b": b, "images": len(diff),
                "nmse_a_minus_b": diff.mean(), "bootstrap_lo": low, "bootstrap_hi": high,
            })
    pd.DataFrame(rows).to_csv(destination / "paired_nmse.csv", index=False)


def figure(primary, destination):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    summary, trajectory = (pd.read_csv(primary / f"{name}.csv") for name in ("summary", "trajectory"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    pivot = summary.pivot(index="source", columns="condition", values="logit_nmse")
    order = ["patch_embed", "block0", "block4", "block8", "block11"]
    pivot = pivot.reindex(order)
    pivot.loc["patch_embed", "patch_only"] = pivot.loc["patch_embed", "both"]
    indexes, width = np.arange(len(order)), 0.24
    for j, name in enumerate(NATURAL):
        axes[0].bar(indexes + (j - 1) * width, pivot[name], width, color=COLORS[name], label=LABELS[name])
    axes[0].set(xticks=indexes, xticklabels=["Patch embed", "Block 0", "Block 4", "Block 8", "Block 11"],
                ylabel="Final logit NMSE", title="A. Which starting error changes the logits?")
    axes[0].legend(frameon=False, loc="upper left")

    for source, color in zip(EARLY_SOURCES, ("#b85e1d", "#287e80")):
        group = trajectory.query("source == @source and token == 'cls'")
        group = group[group.condition == ("both" if source == "patch_embed" else "patch_only")].copy()
        group["block"] = group["at"].str.removeprefix("block").astype(int)
        group = group.sort_values("block")
        axes[1].plot(group.block, group.nmse, marker="o", ms=3.5, lw=2, color=color,
                     label="Patch embed" if source == "patch_embed" else "Block 0 (patch only)")
    axes[1].set(xticks=range(12), xlabel="Block at which CLS error is measured",
                ylabel="CLS token NMSE", title="B. Where does early patch error reach CLS?")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", color="#e6e9ef", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("DeiT-Tiny • ImageNet rank 2,000 • W5A5 • calibration seed 0", fontsize=11, fontweight="bold")
    fig.savefig(destination / "fig_deit_token_paths.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=ROOT / "results/deit_token_causality/w5a5_seed0_rank2000")
    parser.add_argument("--out", type=Path, default=ROOT / "results/deit_token_causality/summary")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paired_table(args.primary, args.out)
    figure(args.primary, args.out)


if __name__ == "__main__":
    main()
