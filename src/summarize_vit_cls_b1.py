"""Compare joint top-k damage, random controls, and additive rank-map estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def run(joint: Path, zero: Path, shared: Path, out: Path) -> None:
    summary = pd.read_csv(joint)
    z = pd.read_csv(zero).sort_values(["drop_pp", "block", "channel"],
                                      ascending=[False, True, True]).reset_index(drop=True)
    s = pd.read_csv(shared)
    s = s.rename(columns={"drop_pp": "shared_drop_pp"})
    merged = z[["block", "channel", "drop_pp"]].merge(
        s[["block", "channel", "shared_drop_pp"]], on=["block", "channel"], validate="one_to_one")
    if len(merged) != len(z):
        raise ValueError("Shared map missing locations")
    rows = []
    for mode in ("zero", "shared4"):
        additive_column = "drop_pp" if mode == "zero" else "shared_drop_pp"
        for k in KS:
            top = summary.loc[summary.policy == f"top{k}_{mode}"]
            random = summary[summary.policy.str.fullmatch(rf"random\d+_k{k}_{mode}")]
            if len(top) != 1 or len(random) != 5:
                raise ValueError(f"Missing policies {mode}, k={k}")
            rows.append({"mode": mode, "k": k,
                         "top_actual_drop_pp": float(top.drop_pp.iloc[0]),
                         "top_ci95_low_pp": float(top.drop_ci95_low_pp.iloc[0]),
                         "top_ci95_high_pp": float(top.drop_ci95_high_pp.iloc[0]),
                         "random_mean_drop_pp": float(random.drop_pp.mean()),
                         "random_min_drop_pp": float(random.drop_pp.min()),
                         "random_max_drop_pp": float(random.drop_pp.max()),
                         "additive_rank500_predicted_drop_pp": float(merged.head(k)[additive_column].sum()),
                         "additive_minus_actual_pp": float(merged.head(k)[additive_column].sum() -
                                                           top.drop_pp.iloc[0])})
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "joint_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, mode in zip(axes, ("zero", "shared4")):
        sub = frame[frame["mode"] == mode]
        ax.plot(sub.k, sub.top_actual_drop_pp, marker="o", label="Top-k joint")
        ax.plot(sub.k, sub.random_mean_drop_pp, marker="s", label="Random-5 mean")
        ax.fill_between(sub.k, sub.random_min_drop_pp, sub.random_max_drop_pp, alpha=.15)
        ax.plot(sub.k, sub.additive_rank500_predicted_drop_pp, linestyle="--",
                label="Sum of rank500 single effects")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Perturbed CLS locations (k)")
        ax.set_title(mode)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Top-1 drop (percentage points)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "joint_curves.png", dpi=180)
    plt.close(fig)
    (out / "report.json").write_text(json.dumps({"test_images": int(summary.images.iloc[0]),
        "additive_reference": "individual effects from rank500, not same-test single-location effects",
        "random_repeats": 5, "policies": len(summary)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.joint, args.zero, args.shared, args.out)
