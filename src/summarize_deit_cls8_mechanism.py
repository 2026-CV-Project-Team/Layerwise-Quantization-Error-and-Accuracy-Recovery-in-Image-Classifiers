"""Validate and summarize the PR #26 DeiT-Tiny CLS-only A8 mechanism runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PAIRS = (("all_cls8", "baseline"), ("early_cls8", "baseline"),
         ("middle_cls8", "baseline"), ("late_cls8", "baseline"),
         ("late_patch99_8", "baseline"),
         ("baseline_kv11", "baseline"), ("all_cls8_kv11", "baseline_kv11"),
         ("baseline_patch8", "baseline"), ("all_cls8_patch8", "baseline_patch8"))


def paired(frame, left, right, rng):
    a = frame[frame.condition == left].sort_values("image_index")
    b = frame[frame.condition == right].sort_values("image_index")
    assert np.array_equal(a.image_index.to_numpy(), b.image_index.to_numpy())
    delta = a.correct.to_numpy(dtype=float) - b.correct.to_numpy(dtype=float)
    draws = rng.integers(0, len(delta), (2000, len(delta)))
    lo, hi = np.percentile(100 * delta[draws].mean(axis=1), (2.5, 97.5))
    return 100 * delta.mean(), lo, hi


def interaction(frame, rescue, rng):
    table = frame.pivot(index="image_index", columns="condition", values="correct")
    high = "all_cls8"
    base = "baseline"
    high_rescue = f"all_cls8_{rescue}"
    base_rescue = f"baseline_{rescue}"
    delta = (table[high].to_numpy(dtype=float) - table[base].to_numpy(dtype=float)
             - table[high_rescue].to_numpy(dtype=float)
             + table[base_rescue].to_numpy(dtype=float))
    draws = rng.integers(0, len(delta), (2000, len(delta)))
    lo, hi = np.percentile(100 * delta[draws].mean(axis=1), (2.5, 97.5))
    return 100 * delta.mean(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--policy-input", type=Path, required=True)
    args = parser.parse_args()
    out = args.input / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2601268)
    accuracy, gains, interactions, state_change, source_change, manifest = [], [], [], [], [], []
    for seed in (0, 1):
        full_dir = args.input / f"seed{seed}"
        source_dir = args.input / f"source_s{seed}"
        full = json.loads((full_dir / "run.json").read_text(encoding="utf-8"))
        source_run = json.loads((source_dir / "run.json").read_text(encoding="utf-8"))
        assert (full["model"], full["bit"], full["cls_high_bit"], full["rounding"],
                full["calib_seed"], full["images"], full["image_offset"], full["device"]) == (
                    "deit_tiny", 5, 8, "round", seed, 1000, 9000, "cuda")
        assert (source_run["model"], source_run["source_weight_bit"],
                source_run["source_activation_bit"], source_run["cls_high_bit"],
                source_run["calib_seed"], source_run["images"], source_run["device"]) == (
                    "deit_tiny", 5, 5, 8, seed, 1000, "cuda")
        frame = pd.read_csv(full_dir / "per_image.csv")
        assert frame.groupby("condition").size().eq(1000).all()
        assert set(frame.image_index) == set(range(9000, 10000))
        exact_ranges = args.policy_input / f"ranges_s{seed}.json"
        if exact_ranges.exists():
            ranges = json.loads(exact_ranges.read_text(encoding="utf-8"))
            assert (ranges["model"], ranges["bit"], ranges["calib_seed"],
                    ranges["calibration_batch"], ranges["range_source"]) == (
                        "deit_tiny", 5, seed, 256,
                        "PR26 exp_deit_tokens.collect + ranges(cls_mixed)")
            assert full["policy_range_json"] == source_run["policy_range_json"]
        else:
            with np.load(args.policy_input / f"policy_round_s{seed}" / "policy_predictions.npz") as p:
                for condition, key in (("baseline", "cls_minmax_patch_percentile_all"),
                                       ("fp32", "fp32")):
                    actual = frame[frame.condition == condition].sort_values("image_index").prediction.to_numpy()
                    assert np.array_equal(actual, p[key]), (seed, condition)
        for condition, group in frame.groupby("condition", sort=False):
            accuracy.append({"seed": seed, "condition": condition,
                             "accuracy_pct": 100 * group.correct.mean(),
                             "logit_nmse": group.logit_nmse.mean()})
        for left, right in PAIRS:
            gain, lo, hi = paired(frame, left, right, rng)
            gains.append({"seed": seed, "condition": left, "reference": right,
                          "gain_pp": gain, "ci_low_pp": lo, "ci_high_pp": hi})
        for rescue in ("kv11", "patch8"):
            reduction, lo, hi = interaction(frame, rescue, rng)
            interactions.append({"seed": seed, "rescue": rescue,
                                 "cls8_gain_reduction_pp": reduction,
                                 "ci_low_pp": lo, "ci_high_pp": hi})
        states = pd.read_csv(full_dir / "states_per_image.csv")
        assert states.groupby(["condition", "block", "tokens"]).size().eq(1000).all()
        for (block, tokens), part in states.groupby(["block", "tokens"], sort=False):
            base = part[part.condition == "baseline"]
            high = part[part.condition == "all_cls8"]
            state_change.append({"seed": seed, "block": block, "tokens": tokens,
                                 "local_nmse_a5": base.local_nmse.mean(),
                                 "local_nmse_cls8": high.local_nmse.mean(),
                                 "cumulative_nmse_a5": base.cumulative_nmse.mean(),
                                 "cumulative_nmse_cls8": high.cumulative_nmse.mean()})
        path = pd.read_csv(source_dir / "per_image.csv")
        assert path.groupby(["source", "cls_bit"]).size().eq(1000).all()
        for block, group in path.groupby("source", sort=False):
            a = group[group.cls_bit == 5].sort_values("image_index")
            b = group[group.cls_bit == 8].sort_values("image_index")
            assert np.array_equal(a.image_index.to_numpy(), b.image_index.to_numpy())
            local_a, local_b = a.local_nmse.mean(), b.local_nmse.mean()
            output_a, output_b = a.logit_nmse.mean(), b.logit_nmse.mean()
            source_change.append({"seed": seed, "source": block,
                                  "local_nmse_a5": local_a, "local_nmse_cls8": local_b,
                                  "local_cls_nmse_a5": a.local_cls_nmse.mean(),
                                  "local_cls_nmse_cls8": b.local_cls_nmse.mean(),
                                  "local_patch_nmse_a5": a.local_patch_nmse.mean(),
                                  "local_patch_nmse_cls8": b.local_patch_nmse.mean(),
                                  "final_cls_nmse_a5": a.final_cls_nmse.mean(),
                                  "final_cls_nmse_cls8": b.final_cls_nmse.mean(),
                                  "logit_nmse_a5": output_a, "logit_nmse_cls8": output_b,
                                  "amplification_a5": output_a / local_a,
                                  "amplification_cls8": output_b / local_b,
                                  "accuracy_a5_pct": 100 * a.correct.mean(),
                                  "accuracy_cls8_pct": 100 * b.correct.mean()})
        for family, run in (("full", full), ("source", source_run)):
            manifest.append({"family": family, "seed": seed, "images": run["images"],
                             "seconds": run["seconds"], "device": run["device"]})
    pd.DataFrame(accuracy).to_csv(out / "accuracy.csv", index=False)
    pd.DataFrame(gains).to_csv(out / "paired_gains.csv", index=False)
    pd.DataFrame(interactions).to_csv(out / "interaction.csv", index=False)
    pd.DataFrame(state_change).to_csv(out / "state_change.csv", index=False)
    pd.DataFrame(source_change).to_csv(out / "source_change.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    print("Verified policy metadata, complete paired predictions, and paired source states")


if __name__ == "__main__":
    main()
