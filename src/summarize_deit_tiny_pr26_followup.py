"""Summarize paired DeiT-Tiny W5A5 interventions using the PR #26 checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("round", "floor", "trunc_zero")
CONTRASTS = (
    "block0_patch_restored", "block4_patch_restored", "block8_patch_restored",
    "block8_cls_restored", "block11_patch_kv_restored", "block11_patch_v_restored",
    "weights_patch_embed_restored", "weights_early_restored", "weights_all_blocks_restored",
)


def paired_gain(frame: pd.DataFrame, condition: str, rng: np.random.Generator) -> dict:
    baseline = frame[frame.condition == "baseline"].sort_values("image_index")
    changed = frame[frame.condition == condition].sort_values("image_index")
    assert np.array_equal(baseline.image_index.to_numpy(), changed.image_index.to_numpy())
    delta = changed.correct.to_numpy(dtype=float) - baseline.correct.to_numpy(dtype=float)
    samples = rng.integers(0, len(delta), size=(2000, len(delta)))
    bounds = np.percentile(100 * delta[samples].mean(axis=1), [2.5, 97.5])
    return {"condition": condition, "gain_pp": 100 * delta.mean(),
            "ci_low_pp": bounds[0], "ci_high_pp": bounds[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    output = args.input / "summary"
    output.mkdir(parents=True, exist_ok=True)
    policy_rows, accuracy_rows, gain_rows, stage_rows, manifest = [], [], [], [], []
    rng = np.random.default_rng(260126)
    for seed in (0, 1):
        policy_runs = []
        for mode in MODES:
            policy_dir = args.input / f"policy_{mode}_s{seed}"
            repair_dir = args.input / f"repair_{mode}_s{seed}"
            policy = json.loads((policy_dir / "run.json").read_text(encoding="utf-8"))
            repair = json.loads((repair_dir / "run.json").read_text(encoding="utf-8"))
            assert (policy["model"], policy["bit"], policy["percentile"], policy["images"],
                    policy["image_offset"], policy["calib_seed"], policy["rounding"]) == (
                        "deit_tiny", 5, 99.99, 1000, 9000, seed, mode)
            assert (repair["model"], repair["bit"], repair["images"], repair["image_offset"],
                    repair["calib_seed"], repair["rounding"], repair["device"]) == (
                        "deit_tiny", 5, 1000, 9000, seed, mode, "cuda")
            policy_runs.append(policy)
            policy_table = pd.read_csv(policy_dir / "policy_summary.csv")
            selected = policy_table[policy_table.condition.isin((
                "fp32", "uniform", "cls_minmax_patch_percentile_all"))]
            for row in selected.itertuples():
                policy_rows.append({"seed": seed, "mode": mode, "condition": row.condition,
                                    "accuracy_pct": row.top1_pct})
            frame = pd.read_csv(repair_dir / "per_image.csv")
            assert set(frame.image_index) == set(range(9000, 10000))
            with np.load(policy_dir / "policy_predictions.npz") as stored:
                for condition, key in (("baseline", "cls_minmax_patch_percentile_all"),
                                       ("fp32", "fp32")):
                    predictions = frame[frame.condition == condition].sort_values("image_index")
                    assert np.array_equal(predictions.prediction.to_numpy(), stored[key])
            for condition, part in frame.groupby("condition", sort=False):
                accuracy_rows.append({"seed": seed, "mode": mode, "condition": condition,
                                      "accuracy_pct": 100 * part.correct.mean()})
            for condition in CONTRASTS:
                gain_rows.append({"seed": seed, "mode": mode,
                                  **paired_gain(frame, condition, rng)})
            for family, run in (("policy", policy), ("repair", repair)):
                manifest.append({"family": family, "seed": seed, "mode": mode,
                                 "seconds": run["seconds"], "device": run.get("device", "auto")})
            if mode in ("floor", "trunc_zero"):
                stage_dir = args.input / f"stages_{mode}_s{seed}"
                stage_run = json.loads((stage_dir / "run.json").read_text(encoding="utf-8"))
                stage = pd.read_csv(stage_dir / "per_image.csv")
                assert (stage_run["model"], stage_run["bit"], stage_run["images"],
                        stage_run["image_offset"], stage_run["device"]) == (
                            "deit_tiny", 5, 1000, 9000, "cuda")
                for condition in ("baseline", "fp32"):
                    a = frame[frame.condition == condition].sort_values("image_index")
                    b = stage[stage.condition == condition].sort_values("image_index")
                    assert np.array_equal(a.prediction.to_numpy(), b.prediction.to_numpy())
                for block in range(12):
                    for tokens in ("cls", "patch"):
                        condition = f"block{block}_{tokens}_restored"
                        part = stage[stage.condition == condition]
                        assert len(part) == 1000
                        stage_rows.append({"seed": seed, "mode": mode, "block": block,
                                           "tokens": tokens, "accuracy_pct": 100 * part.correct.mean()})
                manifest.append({"family": "stages", "seed": seed, "mode": mode,
                                 "seconds": stage_run["seconds"], "device": stage_run["device"]})
        for key in ("group_ranges_cls_patch", "patch_percentile_ranges"):
            assert all(p[key] == policy_runs[0][key] for p in policy_runs[1:])
    pd.DataFrame(policy_rows).to_csv(output / "policy_accuracy.csv", index=False)
    pd.DataFrame(accuracy_rows).to_csv(output / "repair_accuracy.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(output / "paired_gains.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(output / "stage_accuracy.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "manifest.csv", index=False)
    print("Verified 12 policy and 8 stage baseline/FP32 prediction matches; identical ranges across modes")
    print(f"Wrote {len(manifest)} run records to {output}")


if __name__ == "__main__":
    main()
