"""Paired accuracy intervals for the constant-CLS-channel diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(args):
    data = pd.read_csv(args.input / "per_image.csv")
    correct = data.pivot(index="image_index", columns="condition", values="correct")
    predictions = data.pivot(index="image_index", columns="condition", values="prediction")
    if len(correct) != 10000 or correct.isna().any().any():
        raise ValueError("Expected 10,000 complete paired cases")
    base = correct.baseline.to_numpy()
    rng = np.random.default_rng(20261211)
    rows = []
    for condition in ("zero", "calibration_mean", "shuffled", "mean_minus_one", "mean_plus_one"):
        changed = correct[condition].to_numpy()
        delta = changed - base
        draws = []
        for _ in range(20):
            index = rng.integers(0, len(delta), (250, len(delta)))
            draws.extend(delta[index].mean(1) * 100)
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append({"condition": condition, "test_images": len(base),
                     "baseline_top1_pct": base.mean() * 100,
                     "condition_top1_pct": changed.mean() * 100,
                     "condition_minus_baseline_pp": delta.mean() * 100,
                     "bootstrap_95_lower_pp": lo, "bootstrap_95_upper_pp": hi,
                     "baseline_wrong_condition_correct": int(((base == 0) & (changed == 1)).sum()),
                     "baseline_correct_condition_wrong": int(((base == 1) & (changed == 0)).sum()),
                     "prediction_changed": int((predictions.baseline != predictions[condition]).sum())})
    result = pd.DataFrame(rows)
    result.to_csv(args.input / "paired_comparisons.csv", index=False)
    print(result.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/augreg_cls41_constant_20261211"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
