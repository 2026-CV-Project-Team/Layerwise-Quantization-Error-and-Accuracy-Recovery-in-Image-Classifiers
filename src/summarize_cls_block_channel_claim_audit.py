"""Summarize matched-budget block/channel controls across calibration seeds."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


ROOT = Path("results/cls_block_channel_claim_audit")
POLICIES = ("all_cls4", "a8_b7to10_c41", "sameblocks_c34", "sameblocks_c39",
            "sameblocks_c52", "shift_c41_b6to9", "late_c41_b8to11",
            "early_c41_b0to3")


def paired(table, reference, candidate, seed):
    y = table.label.to_numpy()
    a = table[reference].to_numpy() == y
    b = table[candidate].to_numpy() == y
    n = len(table)
    gain = int((b & ~a).sum())
    loss = int((a & ~b).sum())
    delta = (gain-loss)/n
    discordant = (gain+loss)/n
    se = np.sqrt(max(0,discordant-delta**2)/n)
    return {"calibration_seed": seed, "reference": reference, "candidate": candidate,
            "images": n, "candidate_minus_reference_pp": 100*delta,
            "difference_95pct_normal_ci_low_pp": 100*(delta-1.96*se),
            "difference_95pct_normal_ci_high_pp": 100*(delta+1.96*se),
            "candidate_only_correct": gain, "reference_only_correct": loss,
            "mcnemar_exact_two_sided_p": (binomtest(gain,gain+loss,.5).pvalue
                                          if gain+loss else 1.0)}


def main():
    summaries = []
    pairs = []
    for seed in range(3):
        folder = ROOT / f"seed{seed}_holdout4500"
        data = pd.read_csv(folder / "summary.csv").set_index("policy")
        pred = pd.read_csv(folder / "per_image_predictions.csv")
        late_folder = folder if seed == 2 else ROOT / f"seed{seed}_late_control"
        late_data = pd.read_csv(late_folder / "summary.csv").set_index("policy")
        late_pred = (pred if seed == 2 else
                     pd.read_csv(late_folder / "per_image_predictions.csv"))
        for policy in ("all_cls4", "a8_b7to10_c41"):
            if abs(data.loc[policy,"top1_pct"]-late_data.loc[policy,"top1_pct"])>1e-8:
                raise ValueError(f"Inconsistent repeat for seed {seed}, {policy}")
        for policy in POLICIES:
            row = (late_data if policy == "late_c41_b8to11" else data).loc[policy]
            summaries.append({"calibration_seed": seed, "policy": policy,
                              "images": int(row.images), "top1_pct": float(row.top1_pct),
                              "cls_packed_bytes_per_image": int(row.cls_packed_bytes_per_image)})
        for control in POLICIES:
            if control in ("all_cls4", "a8_b7to10_c41"):
                continue
            source = late_pred if control == "late_c41_b8to11" else pred
            pairs.append(paired(source, control, "a8_b7to10_c41", seed))
        pairs.append(paired(pred, "all_cls4", "a8_b7to10_c41", seed))
    table = pd.DataFrame(summaries)
    table.to_csv(ROOT / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(ROOT / "paired.csv", index=False)
    fresh_rows, fresh_pairs = [], []
    for seed in (0, 1):
        folder = ROOT / f"seed{seed}_fresh5000"
        fresh = pd.read_csv(folder / "summary.csv").set_index("policy")
        predictions = pd.read_csv(folder / "per_image_predictions.csv")
        for policy in POLICIES:
            row = fresh.loc[policy]
            fresh_rows.append({"calibration_seed": seed, "policy": policy,
                               "images": int(row.images), "top1_pct": float(row.top1_pct),
                               "cls_packed_bytes_per_image": int(row.cls_packed_bytes_per_image)})
            if policy != "a8_b7to10_c41":
                fresh_pairs.append(paired(predictions, policy, "a8_b7to10_c41", seed))
    pd.DataFrame(fresh_rows).to_csv(ROOT / "fresh_summary.csv", index=False)
    pd.DataFrame(fresh_pairs).to_csv(ROOT / "fresh_paired.csv", index=False)
    fig, ax = plt.subplots(figsize=(10,5))
    colors = {"all_cls4":"#777", "a8_b7to10_c41":"#b33148",
              "sameblocks_c34":"#3985af", "sameblocks_c39":"#5594b5",
              "sameblocks_c52":"#79abc4", "shift_c41_b6to9":"#be8741",
              "late_c41_b8to11":"#238b68", "early_c41_b0to3":"#8b75a8"}
    labels = {"all_cls4":"all CLS A4", "a8_b7to10_c41":"B7–10 c41 A8",
              "sameblocks_c34":"B7–10 c34 A8", "sameblocks_c39":"B7–10 c39 A8",
              "sameblocks_c52":"B7–10 c52 A8", "shift_c41_b6to9":"B6–9 c41 A8",
              "late_c41_b8to11":"B8–11 c41 A8", "early_c41_b0to3":"B0–3 c41 A8"}
    for policy in POLICIES:
        subset = table[table.policy==policy]
        ax.plot(subset.calibration_seed,subset.top1_pct,marker="o",linewidth=2,
                color=colors[policy],label=labels[policy])
    ax.set_xticks([0,1,2])
    ax.set_xlabel("Disjoint calibration set (2,048 images each)")
    ax.set_ylabel("Top-1 on the same held-out 4,500 images (%)")
    ax.set_title("Block and channel both matter under the same four-position budget")
    ax.grid(alpha=.2)
    ax.legend(ncol=2,fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "matched_budget_controls.png",dpi=170)
    plt.close(fig)
    print(table.pivot(index="policy",columns="calibration_seed",values="top1_pct").to_string())


if __name__ == "__main__":
    main()
