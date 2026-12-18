"""Paired held-out comparisons and figure for published ViT channel controls."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path("results/published_vit_cls_outliers")


def main():
    rows = []
    for model in ("deit_tiny", "deit3_small"):
        folder = ROOT / model
        summary = pd.read_csv(folder / "summary.csv").set_index("policy")
        rank = pd.read_csv(folder / "channel_rank.csv").set_index(["block", "channel"])
        predictions = pd.read_csv(folder / "per_image_predictions.csv")
        label = predictions.label.to_numpy()
        original = predictions.baseline.to_numpy() == label
        n = len(original)
        for name in summary.index:
            if name == "baseline":
                continue
            parts = name.split("_")
            block = int(parts[0][1:])
            channel = int(parts[1][1:])
            mode = parts[2]
            changed = predictions[name].to_numpy() == label
            gain = int((changed & ~original).sum())
            loss = int((original & ~changed).sum())
            delta = (gain-loss)/n
            discordance = (gain+loss)/n
            se = np.sqrt(max(0, discordance-delta**2)/n)
            ranked = rank.loc[(block,channel)]
            rows.append({"model": model, "block": block, "channel": channel,
                         "mode": mode, "test_images": n,
                         "baseline_top1_pct": float(summary.loc["baseline", "top1_pct"]),
                         "top1_pct": float(summary.loc[name, "top1_pct"]),
                         "drop_pp": -100*delta,
                         "drop_95pct_normal_ci_low_pp": -100*(delta+1.96*se),
                         "drop_95pct_normal_ci_high_pp": -100*(delta-1.96*se),
                         "reference_only_correct": loss, "candidate_only_correct": gain,
                         "mcnemar_exact_two_sided_p": (binomtest(gain,gain+loss,0.5).pvalue
                                                       if gain+loss else 1.0),
                         "test_cls_zero_pct": float(summary.loc[name, "cls_zero_pct"]),
                         "test_mean_abs_cls_error": float(summary.loc[name, "mean_abs_cls_error"]),
                         "test_prediction_changed_pct": float(summary.loc[name, "prediction_changed_pct"]),
                         "rank_mean_abs_cls_error": float(ranked.rank_mean_abs_cls_error),
                         "rank_cls_zero_pct": float(ranked.rank_cls_zero_pct)})
    table = pd.DataFrame(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "paired_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8,5))
    colors = {"deit_tiny":"#2a6db4", "deit3_small":"#178369"}
    labels = {"deit_tiny":"DeiT-Tiny", "deit3_small":"DeiT III-Small"}
    for model in colors:
        subset = table[(table.model==model)&(table["mode"]=="shared4")]
        ax.scatter(subset.test_mean_abs_cls_error,subset.drop_pp, color=colors[model],
                   s=55,alpha=.8,label=labels[model])
    target = table[(table.model=="deit3_small")&(table.block==10)&
                   (table.channel==332)&(table["mode"]=="shared4")].iloc[0]
    ax.annotate("DeiT III B10 c332\n95% CLS zeros",
                (target.test_mean_abs_cls_error,target.drop_pp), xytext=(-155,35),
                textcoords="offset points", arrowprops={"arrowstyle":"->"})
    ax.axhline(0,color="#555",linewidth=1)
    ax.set_xlabel("Test-set mean absolute CLS quantization error")
    ax.set_ylabel("Held-out top-1 drop (percentage points)")
    ax.set_title("Large local CLS error need not lower classification accuracy")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / "error_vs_accuracy.png",dpi=170)
    plt.close(fig)
    print(table[(table["mode"]=="shared4") & (
        ((table.block==7)&(table.channel==41)) |
        ((table.block==10)&(table.channel==332)))][
        ["model","block","channel","test_mean_abs_cls_error","test_cls_zero_pct",
         "test_prediction_changed_pct","drop_pp","drop_95pct_normal_ci_low_pp",
         "drop_95pct_normal_ci_high_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
