"""Aggregate paired CLS/patch restoration under fully quantized ViT models."""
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
    return (values.mean() * 100, *np.quantile(estimates, (0.025, 0.975)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    arrays = {}
    gains = []
    local = []
    token_pairs = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                folder = args.input / f"repair_{model}_{mode}_s{seed}"
                frame = pd.read_csv(folder / "per_image.csv")
                correct = frame.pivot(index="image_index", columns="condition", values="correct").astype(float)
                error = frame.pivot(index="image_index", columns="condition", values="logit_nmse")
                assert len(correct) == 1000 and not correct.isna().any().any()
                arrays[model, seed, mode] = correct
                for condition in correct.columns:
                    gain = correct[condition].to_numpy() - correct.baseline.to_numpy()
                    reduction = error.baseline.to_numpy() - error[condition].to_numpy()
                    point, low, high = interval(gain, rng)
                    gains.append(dict(model=model, seed=seed, mode=mode, condition=condition,
                                      baseline_accuracy_pct=100 * correct.baseline.mean(),
                                      accuracy_pct=100 * correct[condition].mean(), gain_pp=point,
                                      gain_ci_low_pp=low, gain_ci_high_pp=high,
                                      baseline_logit_nmse=error.baseline.mean(),
                                      logit_nmse=error[condition].mean(), nmse_reduction=reduction.mean()))
                for label, first, second in (
                    ("block8_patch_minus_cls", "block8_patch_restored", "block8_cls_restored"),
                    ("block0_patch_minus_cls", "block0_patch_restored", "block0_cls_restored"),
                ):
                    point, low, high = interval(correct[first].to_numpy() - correct[second].to_numpy(), rng)
                    token_pairs.append(dict(model=model, seed=seed, mode=mode, contrast=label,
                                            gain_pp=point, ci_low_pp=low, ci_high_pp=high))
                local_frame = pd.read_csv(folder / "local_error_per_image.csv").rename(
                    columns={"local_nmse": "activation_nmse_vs_fp32"}
                )
                local.extend(local_frame.assign(model=model, seed=seed, mode=mode).groupby(
                    ["model", "seed", "mode", "block", "tokens"], sort=False)["activation_nmse_vs_fp32"].mean().reset_index().to_dict("records"))
    pd.DataFrame(gains).to_csv(args.output / "repair_gain.csv", index=False)
    pd.DataFrame(local).to_csv(args.output / "local_error.csv", index=False)
    pd.DataFrame(token_pairs).to_csv(args.output / "token_repair_pairs.csv", index=False)

    interactions = []
    for seed in (0, 1):
        conditions = list(arrays[MODELS[0], seed, MODES[0]].columns)
        for condition in conditions:
            contrasts = {}
            for model in MODELS:
                floor = arrays[model, seed, "floor"][condition].to_numpy()
                trunc = arrays[model, seed, "trunc_zero"][condition].to_numpy()
                contrasts[model] = floor - trunc
            interaction = contrasts["vit_tiny"] - contrasts["deit3_small"]
            point, low, high = interval(interaction, rng)
            interactions.append(dict(seed=seed, condition=condition,
                                     augreg_floor_minus_trunc_pp=100 * contrasts["vit_tiny"].mean(),
                                     deit3_floor_minus_trunc_pp=100 * contrasts["deit3_small"].mean(),
                                     model_interaction_pp=point, ci_low_pp=low, ci_high_pp=high))
    pd.DataFrame(interactions).to_csv(args.output / "mode_interaction_after_repair.csv", index=False)


if __name__ == "__main__":
    main()
