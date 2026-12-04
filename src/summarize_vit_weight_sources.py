"""Aggregate paired restoration of ViT weight regions, units, and final Q/K/V slices."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")


def interval(values, rng, draws=3000):
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    estimates = values[indices].mean(axis=1) * 100
    return values.mean() * 100, *np.quantile(estimates, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    best = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                frame = pd.read_csv(args.input / f"weightsource_{model}_{mode}_s{seed}" / "per_image.csv")
                correct = frame.pivot(index="image_index", columns="condition", values="correct").astype(float)
                assert len(correct) == 1000 and not correct.isna().any().any()
                baseline = correct.baseline.to_numpy()
                for condition in correct.columns:
                    point, low, high = interval(correct[condition].to_numpy() - baseline, rng)
                    rows.append(dict(model=model, seed=seed, mode=mode, condition=condition,
                                     baseline_accuracy_pct=100 * baseline.mean(),
                                     accuracy_pct=100 * correct[condition].mean(), gain_pp=point,
                                     ci_low_pp=low, ci_high_pp=high))
                candidates = [name for name in correct if name.startswith("weights_unit_")]
                top = max(candidates, key=lambda name: correct[name].mean())
                best.append(dict(model=model, seed=seed, mode=mode, best_unit=top,
                                 best_unit_accuracy_pct=100 * correct[top].mean(),
                                 baseline_accuracy_pct=100 * baseline.mean(),
                                 all_blocks_accuracy_pct=100 * correct.weights_all_blocks_restored.mean()))
    pd.DataFrame(rows).to_csv(args.output / "weight_source_gain.csv", index=False)
    pd.DataFrame(best).to_csv(args.output / "weight_source_best_unit.csv", index=False)


if __name__ == "__main__":
    main()
