"""Summarize CLS location sweeps without selecting locations on test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import pandas as pd


def run(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.zero / "summary.csv")
    if len(frame) != frame.block.nunique() * frame.channel.nunique():
        raise ValueError("Expected a full block/channel sweep")
    frame = frame.sort_values(["block", "channel"])
    selected = frame.sort_values(["drop_pp", "block", "channel"],
                                 ascending=[False, True, True])
    selected.head(20).to_csv(args.zero / "top20.csv", index=False)
    selected.head(args.top).loc[:, ["block", "channel"]].to_csv(
        args.zero / f"selected_top{args.top}.csv", index=False)
    frame.groupby("block", as_index=False).drop_pp.mean().rename(
        columns={"drop_pp": "mean_drop_pp"}).to_csv(args.zero / "block_mean_drop.csv", index=False)
    score_column = f"{args.label}_drop_pp"
    merged = frame.loc[:, ["block", "channel", "drop_pp", "mean_abs_cls_calibration"]].rename(
        columns={"drop_pp": score_column})
    correlations = {f"{args.label}_vs_calibration_abs_spearman": float(
        merged[score_column].corr(merged.mean_abs_cls_calibration, method="spearman"))}
    for label, path in (("shared4", args.shared), ("separate4", args.separate)):
        if path is None:
            continue
        other = pd.read_csv(path).loc[:, ["block", "channel", "drop_pp"]].rename(
            columns={"drop_pp": f"{label}_drop_pp"})
        merged = merged.merge(other, on=["block", "channel"], validate="one_to_one")
        correlations[f"{args.label}_vs_{label}_spearman"] = float(
            merged[score_column].corr(merged[f"{label}_drop_pp"], method="spearman"))
    if {"shared4_drop_pp", "separate4_drop_pp"}.issubset(merged.columns):
        correlations["shared4_vs_separate4_spearman"] = float(
            merged.shared4_drop_pp.corr(merged.separate4_drop_pp, method="spearman"))
    merged.to_csv(args.zero / "location_maps_joined.csv", index=False)
    values = frame.drop_pp.to_numpy()
    summary = {"locations": len(frame), "images": int(frame.images.iloc[0]),
               "max_drop_pp": float(values.max()), "median_drop_pp": float(np.median(values)),
               "exact_zero_pct": float(100 * np.mean(np.isclose(values, 0))),
               "abs_drop_le_0_2_pct": float(100 * np.mean(np.abs(values) <= 0.20001)),
               "correlations": correlations}
    (args.zero / "map_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    blocks = sorted(frame.block.unique())
    channels = sorted(frame.channel.unique())
    heat = frame.pivot(index="block", columns="channel", values="drop_pp").loc[blocks, channels].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    bound = max(1, float(np.max(np.abs(values))))
    im = axes[0].imshow(heat, aspect="auto", cmap="coolwarm",
                        norm=SymLogNorm(linthresh=.2, vmin=-bound, vmax=bound))
    axes[0].set(xlabel="CLS channel", ylabel="Block (0-based)", title=f"{args.label} drop (pp)")
    fig.colorbar(im, ax=axes[0], label="Top-1 drop (pp)")
    axes[1].plot(blocks, frame.groupby("block").drop_pp.mean().loc[blocks], marker="o")
    axes[1].set(xlabel="Block (0-based)", ylabel="Mean drop (pp)", title="Block mean")
    axes[1].grid(alpha=.25)
    axes[2].scatter(frame.mean_abs_cls_calibration, frame.drop_pp, s=7, alpha=.28)
    axes[2].set(xlabel="Calibration mean |CLS channel|", ylabel="Top-1 drop (pp)",
                title=f"Size vs drop, Spearman {correlations[f'{args.label}_vs_calibration_abs_spearman']:.3f}")
    axes[2].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(args.zero / "location_map.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--shared", type=Path)
    parser.add_argument("--separate", type=Path)
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--label", default="zero")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
