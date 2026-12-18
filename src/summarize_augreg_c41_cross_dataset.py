"""Summarize AugReg ViT-Tiny channel-41 effects across ImageNet and CIFAR tasks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path("results/augreg_c41_cross_dataset")
BLOCKS = range(6, 12)


def paired(table, reference, candidate):
    label = table.label.to_numpy()
    a = table[reference].to_numpy() == label
    b = table[candidate].to_numpy() == label
    n = len(table)
    gain = int((b & ~a).sum())
    loss = int((a & ~b).sum())
    difference = (gain-loss)/n
    discordant = (gain+loss)/n
    se = np.sqrt(max(0, discordant-difference**2)/n)
    return {"reference": reference, "candidate": candidate, "images": n,
            "difference_pp": 100*difference,
            "difference_95pct_normal_ci_pp": [100*(difference-1.96*se),
                                                 100*(difference+1.96*se)],
            "candidate_only_correct": gain, "reference_only_correct": loss,
            "mcnemar_exact_two_sided_p": (binomtest(gain,gain+loss,0.5).pvalue
                                            if gain+loss else 1.0)}


def main():
    original = pd.read_csv("results/augreg_mechanism/summary/block_sweep.csv").set_index("condition")
    rows = []
    for dataset in ("imagenet1k", "cifar10", "cifar100"):
        if dataset == "imagenet1k":
            summary = original
            baseline = float(summary.loc["baseline", "top1_pct"])
        else:
            folder = ROOT / dataset / "eval"
            summary = pd.read_csv(folder / "summary.csv").set_index("policy")
            baseline = float(summary.loc["baseline", "top1_pct"])
            predictions = pd.read_csv(folder / "per_image_predictions.csv")
            comparisons = {}
            for block in (7, 8, 9, 11):
                for reference, candidate in (("baseline", f"block{block}_shared4"),
                                             (f"block{block}_shared4", f"block{block}_separate4")):
                    comparisons[f"{reference}_vs_{candidate}"] = paired(predictions, reference, candidate)
            (folder / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        for block in BLOCKS:
            for mode in ("shared4", "separate4"):
                name = f"block{block}_{mode}"
                top1 = float(summary.loc[name, "top1_pct"])
                rows.append({"dataset": dataset, "block": block, "mode": mode,
                             "baseline_top1_pct": baseline, "top1_pct": top1,
                             "drop_pp": baseline-top1})
    table = pd.DataFrame(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"imagenet1k": "#b23248", "cifar10": "#1c6ba8", "cifar100": "#168567"}
    labels = {"imagenet1k": "ImageNet-1k fine-tuned", "cifar10": "CIFAR-10 fine-tuned",
              "cifar100": "CIFAR-100 fine-tuned"}
    for dataset in colors:
        subset = table[(table.dataset == dataset) & (table["mode"] == "shared4")]
        ax.plot(subset.block, subset.drop_pp, marker="o", linewidth=2.5,
                color=colors[dataset], label=labels[dataset])
    ax.axhline(0, color="#555", linewidth=1)
    ax.set_xticks(list(BLOCKS))
    ax.set_xlabel("Block whose CLS channel 41 alone is A4")
    ax.set_ylabel("Top-1 drop from each model's FP32 baseline (pp)")
    ax.set_title("Same channel and quantizer, different fine-tuning datasets")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / "cross_dataset_block_effect.png", dpi=170)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
