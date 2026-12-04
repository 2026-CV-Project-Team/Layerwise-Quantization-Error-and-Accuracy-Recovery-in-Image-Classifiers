"""Compare mode-specific single-source patch errors and late CLS attention rescue."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")
SOURCES = ("patch_embed", "block0", "block8")


def interval(values, rng, draws=3000):
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    estimates = values[indices].mean(axis=1)
    return values.mean(), *np.quantile(estimates, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    matched_rows = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                per_image = pd.read_csv(args.input / f"path_{model}_{mode}_s{seed}" / "per_image.csv")
                for source in SOURCES:
                    block = per_image[per_image.source == source]
                    baseline_name = "both" if source == "patch_embed" else "patch_only"
                    baseline = block[block.condition == baseline_name].sort_values("image_index")
                    repaired = block[block.condition == "patch_only_clean_kv_late"].sort_values("image_index")
                    assert len(baseline) == len(repaired) == 1000
                    assert np.array_equal(baseline.image_index.to_numpy(), repaired.image_index.to_numpy())
                    reduction = baseline.logit_nmse.to_numpy() - repaired.logit_nmse.to_numpy()
                    gain = repaired.accuracy.astype(float).to_numpy() - baseline.accuracy.astype(float).to_numpy()
                    point, low, high = interval(reduction, rng)
                    accuracy_point, accuracy_low, accuracy_high = interval(gain, rng)
                    rows.append(dict(model=model, seed=seed, mode=mode, source=source,
                                     patch_only_input_nmse=baseline.input_nmse.mean(),
                                     patch_only_logit_nmse=baseline.logit_nmse.mean(),
                                     late_kv_logit_nmse=repaired.logit_nmse.mean(),
                                     late_kv_nmse_reduction=point,
                                     reduction_ci_low=low, reduction_ci_high=high,
                                     late_kv_accuracy_gain_pp=100 * accuracy_point,
                                     accuracy_ci_low_pp=100 * accuracy_low,
                                     accuracy_ci_high_pp=100 * accuracy_high))
                    if source != "patch_embed":
                        cls = block[block.condition == "matched_cls"].sort_values("image_index")
                        patch = block[block.condition == "matched_patches"].sort_values("image_index")
                        assert np.array_equal(cls.image_index.to_numpy(), patch.image_index.to_numpy())
                        matched_rows.append(dict(model=model, seed=seed, mode=mode, source=source,
                                                 matched_cls_logit_nmse=cls.logit_nmse.mean(),
                                                 matched_patch_logit_nmse=patch.logit_nmse.mean(),
                                                 cls_to_patch_sensitivity_ratio=(cls.logit_nmse.mean() /
                                                                                     max(patch.logit_nmse.mean(), 1e-12))))
    pd.DataFrame(rows).to_csv(args.output / "late_kv_rescue.csv", index=False)
    pd.DataFrame(matched_rows).to_csv(args.output / "matched_token_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
