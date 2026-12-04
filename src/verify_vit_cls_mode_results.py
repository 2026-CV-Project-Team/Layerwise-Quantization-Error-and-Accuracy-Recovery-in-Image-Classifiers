"""Check paired predictions and calibration controls across the ViT mechanism runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")
PREFIXES = ("repair", "kv", "kvcomp", "wa", "weightsource", "qcontrol")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()
    checks = 0
    manifest = []
    for model in MODELS:
        for seed in (0, 1):
            policies = []
            for mode in MODES:
                policy_folder = args.input / f"full_{model}_{mode}_s{seed}"
                policy = json.loads((policy_folder / "run.json").read_text(encoding="utf-8"))
                policies.append(policy)
                with np.load(policy_folder / "policy_predictions.npz") as stored:
                    baseline = stored["cls_minmax_patch_percentile_all"].copy()
                    reference = stored["fp32"].copy()
                for prefix in PREFIXES:
                    folder = args.input / f"{prefix}_{model}_{mode}_s{seed}"
                    frame = pd.read_csv(folder / "per_image.csv")
                    assert set(frame.image_index) == set(range(9000, 10000))
                    for condition, expected in (("baseline", baseline), ("fp32", reference)):
                        actual = frame.loc[frame.condition == condition].sort_values("image_index").prediction.to_numpy()
                        assert np.array_equal(actual, expected), (prefix, model, seed, mode, condition)
                        checks += 1
                path = json.loads((args.input / f"path_{model}_{mode}_s{seed}" / "run.json").read_text(encoding="utf-8"))
                assert (path["model"], path["calib_seed"], path["rounding"], path["images"], path["image_offset"]) == (
                    model, seed, mode, 1000, 9000)
                for family in ("full", "path", *PREFIXES):
                    run = json.loads((args.input / f"{family}_{model}_{mode}_s{seed}" / "run.json").read_text(encoding="utf-8"))
                    assert (run["model"], run["calib_seed"], run["rounding"], run["images"], run["image_offset"]) == (
                        model, seed, mode, 1000, 9000)
                    manifest.append(dict(family=family, model=model, seed=seed, mode=mode,
                                         images=run["images"], image_offset=run["image_offset"],
                                         seconds=run["seconds"], device=run.get("device", "")))
            for key in ("group_ranges_cls_patch", "patch_percentile_ranges"):
                assert all(policy[key] == policies[0][key] for policy in policies[1:]), (model, seed, key)
    print(f"Verified {checks} exact prediction matches, 12 source-path metadata sets, and 8 identical range comparisons")
    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(manifest).to_csv(args.manifest_out, index=False)
        print(f"Wrote {len(manifest)} complete runs to {args.manifest_out}")


if __name__ == "__main__":
    main()
