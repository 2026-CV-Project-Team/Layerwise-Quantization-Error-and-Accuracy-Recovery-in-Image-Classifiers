"""Paired accuracy checks and fixed-seed image examples for the AugReg channel-41 experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torchvision.models import ResNet18_Weights

from .imagenet_data import load_split


PAIRS = (
    ("shared4", "separate4"),
    ("shared4", "cls_shared4"),
    ("shared4", "patch_shared4"),
    ("shared4", "cls_separate4"),
    ("shared6", "separate6"),
    ("baseline", "separate4"),
)


def paired_interval(delta, rng, repeats=5000):
    estimates = []
    for _ in range(0, repeats, 250):
        index = rng.integers(0, len(delta), (min(250, repeats - len(estimates)), len(delta)))
        estimates.extend(delta[index].mean(axis=1) * 100)
    return tuple(np.quantile(estimates, [.025, .975]))


def short(name):
    return name[:23] + "..." if len(name) > 26 else name


def run(args):
    source = pd.read_csv(args.input)
    expected = sorted(set(source.condition))
    if any(a not in expected or b not in expected for a, b in PAIRS):
        raise ValueError(f"Missing condition from {expected}")
    correct = source.pivot(index="image_index", columns="condition", values="correct")
    predictions = source.pivot(index="image_index", columns="condition", values="prediction")
    if len(correct) != 10000 or correct.isna().any().any():
        raise ValueError("Expected ten thousand complete paired predictions")
    rng = np.random.default_rng(20261211)
    rows = []
    for before, after in PAIRS:
        b, a = correct[before].to_numpy(), correct[after].to_numpy()
        delta = a - b
        lower, upper = paired_interval(delta, rng)
        rows.append({"before": before, "after": after,
                     "before_top1_pct": b.mean() * 100, "after_top1_pct": a.mean() * 100,
                     "difference_pp": delta.mean() * 100,
                     "bootstrap_95_lower_pp": lower, "bootstrap_95_upper_pp": upper,
                     "wrong_to_correct": int(((b == 0) & (a == 1)).sum()),
                     "correct_to_wrong": int(((b == 1) & (a == 0)).sum()),
                     "prediction_changed": int((predictions[before] != predictions[after]).sum())})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "paired_comparisons.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)

    recovered = correct.index[(correct.shared4 == 0) & (correct.separate4 == 1)].to_numpy()
    lost = correct.index[(correct.shared4 == 1) & (correct.separate4 == 0)].to_numpy()
    chosen = np.concatenate((rng.choice(recovered, 8, replace=False),
                             rng.choice(lost, min(4, len(lost)), replace=False)))
    images, labels = load_split("deit_tiny", "test")
    categories = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    fig, axes = plt.subplots(3, 4, figsize=(17, 12))
    for ax, index in zip(axes.flat, chosen):
        ax.imshow(images[int(index)].permute(1, 2, 0).numpy())
        true = categories[int(labels[int(index)])]
        before = categories[int(predictions.loc[index, "shared4"])]
        after = categories[int(predictions.loc[index, "separate4"])]
        kind = "RECOVERED" if index in recovered else "LOST"
        ax.set_title(f"#{index} {kind}\ntrue: {short(true)}\nshared: {short(before)}\nseparate: {short(after)}", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Block 9 channel 41: shared versus separate CLS range\n"
                 "Examples sampled with fixed seed from all changed-correctness cases", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out / "paired_examples.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("results/augreg_channel41_propagation_20261211/per_image.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("results/augreg_channel41_propagation_20261211"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
