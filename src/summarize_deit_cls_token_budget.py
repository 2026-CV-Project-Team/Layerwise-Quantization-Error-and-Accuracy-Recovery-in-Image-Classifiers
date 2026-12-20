"""Summarize CLS FP32 versus CLS A8 and one-patch FP32 controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exp_deit_cls_token_budget import PATCH_CONTROLS


def paired(frame, left, right, rng):
    table = frame.pivot(index="image_index", columns="condition", values="correct")
    delta = table[left].to_numpy(dtype=float) - table[right].to_numpy(dtype=float)
    samples = rng.integers(0, len(delta), size=(2000, len(delta)))
    lo, hi = np.percentile(100 * delta[samples].mean(axis=1), (2.5, 97.5))
    return 100 * delta.mean(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--mechanism-input", type=Path, required=True)
    args = parser.parse_args()
    output = args.input / "summary"
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26012632)
    rows, gains, controls, manifest = [], [], [], []
    expected = {"baseline", "cls8", "cls_fp32",
                *(f"patch{i}_fp32" for i in PATCH_CONTROLS)}
    for seed in (0, 1):
        folder = args.input / f"seed{seed}"
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        assert (meta["model"], meta["weight_bit"], meta["patch_activation_bit"],
                meta["calib_seed"], meta["images"], meta["image_offset"],
                meta["device"], tuple(meta["patch_controls"])) == (
                    "deit_tiny", 5, 5, seed, 1000, 9000, "cuda", PATCH_CONTROLS)
        frame = pd.read_csv(folder / "per_image.csv")
        assert set(frame.condition) == expected
        assert frame.groupby("condition").size().eq(1000).all()
        assert set(frame.image_index) == set(range(9000, 10000))
        mechanism = pd.read_csv(args.mechanism_input / f"seed{seed}" / "per_image.csv")
        for condition, previous in (("baseline", "baseline"), ("cls8", "all_cls8")):
            a = frame[frame.condition == condition].sort_values("image_index")
            b = mechanism[mechanism.condition == previous].sort_values("image_index")
            assert np.array_equal(a.prediction.to_numpy(), b.prediction.to_numpy())
        summary = pd.read_csv(folder / "summary.csv")
        for row in summary.itertuples():
            rows.append({"seed": seed, "condition": row.condition,
                         "accuracy_pct": row.accuracy_pct,
                         "mean_block_activation_bits": row.mean_block_activation_bits,
                         "logit_nmse": row.logit_nmse})
        comparisons = (("cls8", "baseline"), ("cls_fp32", "baseline"),
                       ("cls_fp32", "cls8"),
                       *((f"patch{i}_fp32", "baseline") for i in PATCH_CONTROLS))
        for left, right in comparisons:
            gain, lo, hi = paired(frame, left, right, rng)
            gains.append({"seed": seed, "condition": left, "reference": right,
                          "gain_pp": gain, "ci_low_pp": lo, "ci_high_pp": hi})
        patch_acc = summary[summary.condition.str.startswith("patch")].accuracy_pct
        controls.append({"seed": seed, "n_patch_positions": len(patch_acc),
                         "patch_accuracy_min_pct": patch_acc.min(),
                         "patch_accuracy_max_pct": patch_acc.max(),
                         "patch_accuracy_mean_pct": patch_acc.mean()})
        manifest.append({"seed": seed, "images": meta["images"],
                         "seconds": meta["seconds"], "device": meta["device"]})
    pd.DataFrame(rows).to_csv(output / "accuracy.csv", index=False)
    pd.DataFrame(gains).to_csv(output / "paired_gains.csv", index=False)
    pd.DataFrame(controls).to_csv(output / "patch_controls.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "manifest.csv", index=False)
    print("Verified four exact baseline/CLS8 prediction matches against mechanism runs")


if __name__ == "__main__":
    main()
