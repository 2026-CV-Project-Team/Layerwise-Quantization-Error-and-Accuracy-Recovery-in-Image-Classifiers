"""Summarize calibration repeats and plot the AugReg Small CLS interaction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def seed_run(seed: int, root: Path) -> Path:
    if seed == 0:
        return Path("results/vit_cls_full_sweep/augreg_small_b5_pair_tail5k")
    if seed == 1:
        return root / "augreg_small_seed1_with_b6_tail5k"
    return root / f"augreg_small_seed{seed}_tail5k"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/vit_cls_extended"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(5):
        folder = seed_run(seed, args.out)
        summary = pd.read_csv(folder / "summary.csv").set_index("policy")
        interaction = json.loads((folder / "interaction.json").read_text(encoding="utf-8"))
        baseline = float(summary.loc["all_cls4", "top1_pct"])
        b5 = float(summary.loc["b5_c202_a8", "top1_pct"])
        b6 = float(summary.loc["b6_c202_a8", "top1_pct"])
        joint = float(summary.loc["b5_b6_c202_a8", "top1_pct"])
        calculated = joint - b5 - b6 + baseline
        if abs(calculated - interaction["joint_minus_additive_pp"]) > 1e-8:
            raise AssertionError("Interaction does not match source predictions")
        rows.append({"calibration_seed": seed, "test_images": int(summary.loc["all_cls4", "images"]),
                     "all_cls4_top1_pct": baseline, "b5_a8_top1_pct": b5,
                     "b6_a8_top1_pct": b6, "b5_b6_a8_top1_pct": joint,
                     "b5_minus_all4_pp": b5-baseline,
                     "b5_b6_minus_all4_pp": joint-baseline,
                     "joint_minus_additive_pp": calculated})
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "calibration_seed_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axhline(0, color="0.5", linewidth=1)
    ax.plot(table.calibration_seed, table.b5_minus_all4_pp, "o-", color="#b23a48",
            linewidth=2, label="block 5, channel 202 A8")
    ax.plot(table.calibration_seed, table.b5_b6_minus_all4_pp, "o-", color="#2563a6",
            linewidth=2, label="blocks 5+6, channel 202 A8")
    ax.set_xticks(table.calibration_seed)
    ax.set_xlabel("Calibration seed (disjoint sets of 2,048 images)")
    ax.set_ylabel("Top-1 change from all-CLS-A4 (percentage points)")
    ax.set_title("AugReg ViT-Small: channel precision depends on the next block")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(args.out / "calibration_seed_effect.png", dpi=180)
    plt.close(fig)

    base = pd.read_csv(args.out / "augreg_small_b6_trace_baseline_tail5k" / "per_image_values.csv")
    changed = pd.read_csv(args.out / "augreg_small_b6_trace_b5a8_tail5k" / "per_image_values.csv")
    predictions = pd.read_csv(Path("results/vit_cls_full_sweep/augreg_small_b5_pair_tail5k")
                              / "per_image_predictions.csv")
    data = base.merge(changed, on="image_index", suffixes=("_base", "_b5_a8"),
                      validate="one_to_one").merge(predictions, on="image_index",
                                                   validate="one_to_one")
    harmed = (data.all_cls4 == data.label) & (data.b5_c202_a8 != data.label)
    threshold = -float(json.loads((args.out / "augreg_small_b6_trace_baseline_tail5k"
                                   / "summary.json").read_text(encoding="utf-8"))["a4_step"]) / 2
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.scatter(data.loc[~harmed, "pre_quant_base"], data.loc[~harmed, "pre_quant_b5_a8"],
               s=5, alpha=0.12, color="#68758a", label="other images")
    ax.scatter(data.loc[harmed, "pre_quant_base"], data.loc[harmed, "pre_quant_b5_a8"],
               s=7, alpha=0.35, color="#b23a48", label="all-A4 correct, b5-A8 wrong")
    ax.axvline(threshold, color="#1f6a57", linestyle="--", linewidth=1)
    ax.axhline(threshold, color="#1f6a57", linestyle="--", linewidth=1,
               label=f"block-6 A4 boundary {threshold:.2f}")
    ax.set_xlabel("Block-6 CLS channel 202 before A4: all-A4 path")
    ax.set_ylabel("Block-6 CLS channel 202 before A4: block-5 A8 path")
    ax.set_title("A8 at block 5 moves values across the next A4 boundary")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(args.out / "block6_boundary_crossing.png", dpi=180)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
