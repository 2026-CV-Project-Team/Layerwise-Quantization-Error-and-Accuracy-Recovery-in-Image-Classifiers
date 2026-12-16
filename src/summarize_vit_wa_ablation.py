"""Summarize weight-only and activation-only rounding under matched ViT policies."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")
POLICIES = ("fp32", "weights_only", "activations_only", "baseline")


def interval(values, rng, draws=4000):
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
    data = {}
    rows = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                frame = pd.read_csv(args.input / f"wa_{model}_{mode}_s{seed}" / "per_image.csv")
                correct = frame.pivot(index="image_index", columns="condition", values="correct").astype(float)
                assert len(correct) == 1000 and all(name in correct for name in POLICIES)
                data[model, seed, mode] = correct
                for policy in POLICIES:
                    rows.append(dict(model=model, seed=seed, mode=mode, policy=policy,
                                     accuracy_pct=100 * correct[policy].mean()))
    pd.DataFrame(rows).to_csv(args.output / "wa_accuracy.csv", index=False)
    contrasts = []
    for seed in (0, 1):
        for policy in ("weights_only", "activations_only", "baseline"):
            differences = {}
            for model in MODELS:
                floor = data[model, seed, "floor"][policy].to_numpy()
                trunc = data[model, seed, "trunc_zero"][policy].to_numpy()
                differences[model] = floor - trunc
                point, low, high = interval(differences[model], rng)
                contrasts.append(dict(seed=seed, policy=policy, model=model,
                                      floor_minus_trunc_pp=point, ci_low_pp=low, ci_high_pp=high))
            interaction = differences["vit_tiny"] - differences["deit3_small"]
            point, low, high = interval(interaction, rng)
            contrasts.append(dict(seed=seed, policy=policy, model="model_interaction",
                                  floor_minus_trunc_pp=point, ci_low_pp=low, ci_high_pp=high))
    pd.DataFrame(contrasts).to_csv(args.output / "wa_floor_trunc_interaction.csv", index=False)


if __name__ == "__main__":
    main()
