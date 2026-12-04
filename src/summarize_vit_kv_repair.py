"""Summarize paired CLS-query patch K/V repair under full-model ViT quantization."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")


def interval(values, rng, draws=4000):
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    estimates = values[indices].mean(axis=1) * 100
    return values.mean() * 100, *np.quantile(estimates, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="kv", choices=("kv", "kvcomp", "qcontrol"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    correct_by_run = {}
    gains = []
    component_pairs = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                folder = args.input / f"{args.prefix}_{model}_{mode}_s{seed}"
                frame = pd.read_csv(folder / "per_image.csv")
                correct = frame.pivot(index="image_index", columns="condition", values="correct").astype(float)
                nmse = frame.pivot(index="image_index", columns="condition", values="logit_nmse")
                assert len(correct) == 1000 and not correct.isna().any().any()
                assert np.array_equal(correct.index.to_numpy(), np.arange(9000, 10000))
                correct_by_run[model, seed, mode] = correct
                for condition in correct.columns:
                    gain = correct[condition].to_numpy() - correct.baseline.to_numpy()
                    point, low, high = interval(gain, rng)
                    gains.append(dict(model=model, seed=seed, mode=mode, condition=condition,
                                      baseline_accuracy_pct=100 * correct.baseline.mean(),
                                      accuracy_pct=100 * correct[condition].mean(), gain_pp=point,
                                      ci_low_pp=low, ci_high_pp=high,
                                      baseline_logit_nmse=nmse.baseline.mean(),
                                      logit_nmse=nmse[condition].mean(),
                                      nmse_reduction=nmse.baseline.mean() - nmse[condition].mean()))
                if args.prefix == "kvcomp":
                    for label, first, second in (
                        ("block11_kv_minus_v", "block11_patch_kv_restored", "block11_patch_v_restored"),
                        ("block11_v_minus_k", "block11_patch_v_restored", "block11_patch_k_restored"),
                        ("late_kv_minus_v", "late_patch_kv_restored", "late_patch_v_restored"),
                    ):
                        point, low, high = interval(correct[first].to_numpy() - correct[second].to_numpy(), rng)
                        component_pairs.append(dict(model=model, seed=seed, mode=mode, contrast=label,
                                                    gain_pp=point, ci_low_pp=low, ci_high_pp=high))
    gain_frame = pd.DataFrame(gains)
    label = {"kv": "kv", "kvcomp": "kv_component", "qcontrol": "cls_query_control"}[args.prefix]
    gain_frame.to_csv(args.output / f"{label}_repair_gain.csv", index=False)
    if component_pairs:
        pd.DataFrame(component_pairs).to_csv(args.output / "kv_component_pairs.csv", index=False)

    interactions = []
    attenuation = []
    for seed in (0, 1):
        baseline_gap = (
            correct_by_run["vit_tiny", seed, "floor"].baseline.to_numpy()
            - correct_by_run["vit_tiny", seed, "trunc_zero"].baseline.to_numpy()
            - correct_by_run["deit3_small", seed, "floor"].baseline.to_numpy()
            + correct_by_run["deit3_small", seed, "trunc_zero"].baseline.to_numpy()
        )
        for condition in correct_by_run[MODELS[0], seed, MODES[0]].columns:
            differences = {}
            for model in MODELS:
                floor = correct_by_run[model, seed, "floor"][condition].to_numpy()
                trunc = correct_by_run[model, seed, "trunc_zero"][condition].to_numpy()
                differences[model] = floor - trunc
            interaction = differences["vit_tiny"] - differences["deit3_small"]
            point, low, high = interval(interaction, rng)
            interactions.append(dict(seed=seed, condition=condition,
                                     augreg_floor_minus_trunc_pp=100 * differences["vit_tiny"].mean(),
                                     deit3_floor_minus_trunc_pp=100 * differences["deit3_small"].mean(),
                                     model_interaction_pp=point, ci_low_pp=low, ci_high_pp=high))
            if condition != "baseline":
                reduction, low_reduction, high_reduction = interval(baseline_gap - interaction, rng)
                attenuation.append(dict(seed=seed, condition=condition,
                                        interaction_reduction_pp=reduction,
                                        ci_low_pp=low_reduction, ci_high_pp=high_reduction))
    pd.DataFrame(interactions).to_csv(args.output / f"{label}_mode_interaction.csv", index=False)
    pd.DataFrame(attenuation).to_csv(args.output / f"{label}_interaction_reduction.csv", index=False)


if __name__ == "__main__":
    main()
