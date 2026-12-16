"""Pair selective FP32 restoration accuracy with packed storage costs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp_deit_token_causality import load_vit_checkpoint


def weight_storage(model, units):
    parameters = list(model.parameters())
    total_elements = sum(p.numel() for p in parameters)
    packed, fp32, quantized_elements = {}, {}, 0
    seen = set()
    for unit in units:
        packed_bytes = fp32_bytes = 0
        for module in unit.weights:
            weight = module.weight
            if id(weight) in seen:
                raise ValueError("Duplicate quantized weight")
            seen.add(id(weight))
            output_channels = weight.shape[0]
            row_elements = weight.numel() // output_channels
            packed_bytes += (output_channels * math.ceil(row_elements * 5 / 8)
                             + output_channels * 4)  # FP32 channel scales
            fp32_bytes += weight.numel() * 4
            quantized_elements += weight.numel()
        packed[unit.name] = packed_bytes
        fp32[unit.name] = fp32_bytes
    other_bytes = (total_elements - quantized_elements) * 4
    baseline = other_bytes + sum(packed.values())
    return total_elements * 4, baseline, packed, fp32


def storage_for(condition, fp32_model, w5_model, packed, fp32):
    channels, patches, blocks = 192, 196, 12
    patch_embed_a5 = math.ceil(patches * channels * 5 / 8)
    patch_embed_fp32 = patches * channels * 4
    block_a5 = math.ceil((patches + 1) * channels * 5 / 8)
    block_cls8 = math.ceil(patches * channels * 5 / 8) + channels
    block_cls_fp32 = math.ceil(patches * channels * 5 / 8) + channels * 4
    block_fp32 = (patches + 1) * channels * 4
    block_cls_only_a5 = patches * channels * 4 + math.ceil(channels * 5 / 8)
    if condition == "fp32":
        model_bytes = fp32_model
        activation_bytes = patch_embed_fp32 + blocks * block_fp32
    elif condition == "w5_only":
        model_bytes = w5_model
        activation_bytes = patch_embed_fp32 + blocks * block_fp32
    elif condition == "cls_only_a5":
        model_bytes = fp32_model
        activation_bytes = patch_embed_fp32 + blocks * block_cls_only_a5
    elif condition == "patch_only_a5":
        model_bytes = fp32_model
        activation_bytes = patch_embed_fp32 + blocks * block_cls_fp32
    else:
        model_bytes = w5_model
        activation_bytes = patch_embed_a5 + blocks * block_a5
        if condition == "cls8":
            activation_bytes += blocks * (block_cls8 - block_a5)
        elif condition == "cls_fp32":
            activation_bytes += blocks * (block_cls_fp32 - block_a5)
        elif condition.startswith("restore_"):
            unit = condition.removeprefix("restore_")
            model_bytes += fp32[unit] - packed[unit]
            if unit == "patch_embed":
                activation_bytes += patch_embed_fp32 - patch_embed_a5
            elif unit.startswith("block"):
                activation_bytes += block_fp32 - block_a5
        elif condition != "all_a5":
            raise ValueError(condition)
    return model_bytes, activation_bytes


def paired(table, left, right, rng, replicates=2000):
    delta = table[left].to_numpy(dtype=float) - table[right].to_numpy(dtype=float)
    draws = rng.integers(0, len(delta), (replicates, len(delta)))
    lo, hi = np.percentile(100 * delta[draws].mean(axis=1), (2.5, 97.5))
    return 100 * delta.mean(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--budget-input", type=Path, required=True)
    args = parser.parse_args()
    out = args.input / "summary"
    out.mkdir(parents=True, exist_ok=True)
    model, units = load_vit_checkpoint("deit_tiny", torch.device("cpu"))
    fp32_model, w5_model, packed, fp32 = weight_storage(model, units)
    names = tuple(unit.name for unit in units)
    conditions = ("fp32", "w5_only", "cls_only_a5", "patch_only_a5",
                  "all_a5", "cls8", "cls_fp32", *(f"restore_{n}" for n in names))
    fp32_activation = storage_for("fp32", fp32_model, w5_model, packed, fp32)[1]
    rng = np.random.default_rng(260127)
    results, gains, manifest = [], [], []
    fulltest_accuracy, fulltest_gains = [], []
    for seed in (0, 1):
        folder = args.input / f"seed{seed}"
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        assert (run["model"], run["bit"], run["rounding"], run["calib_seed"],
                run["images"], run["image_offset"], run["device"],
                tuple(run["conditions"])) == (
                    "deit_tiny", 5, "round", seed, 1000, 9000, "cuda", conditions)
        frame = pd.read_csv(folder / "per_image.csv")
        assert frame.groupby("condition").size().eq(1000).all()
        assert set(frame.image_index) == set(range(9000, 10000))
        previous = pd.read_csv(args.budget_input / f"seed{seed}" / "per_image.csv")
        for condition, old in (("all_a5", "baseline"), ("cls8", "cls8"),
                               ("cls_fp32", "cls_fp32")):
            a = frame[frame.condition == condition].sort_values("image_index")
            b = previous[previous.condition == old].sort_values("image_index")
            assert np.array_equal(a.prediction.to_numpy(), b.prediction.to_numpy())
        table = frame.pivot(index="image_index", columns="condition", values="correct")
        for condition in conditions:
            part = frame[frame.condition == condition]
            model_bytes, activation_bytes = storage_for(condition, fp32_model, w5_model,
                                                        packed, fp32)
            results.append({
                "seed": seed, "condition": condition,
                "accuracy_pct": 100 * part.correct.mean(),
                "logit_nmse": part.logit_nmse.mean(),
                "packed_model_parameter_bytes": model_bytes,
                "model_bytes_saved_vs_fp32": fp32_model - model_bytes,
                "materialized_activation_bytes_per_image": activation_bytes,
                "activation_bytes_saved_vs_fp32_per_image": fp32_activation - activation_bytes,
                "model_plus_materialized_activation_bytes_per_image": model_bytes + activation_bytes,
                "model_plus_materialized_activation_bytes_batch32": model_bytes + 32 * activation_bytes,
            })
        for condition in conditions:
            if condition in ("all_a5", "fp32"):
                continue
            gain, lo, hi = paired(table, condition, "all_a5", rng)
            gains.append({"seed": seed, "condition": condition,
                          "reference": "all_a5", "gain_pp": gain,
                          "ci_low_pp": lo, "ci_high_pp": hi})
        for left, right in (("patch_only_a5", "cls_only_a5"),
                            ("cls8", "cls_fp32"),
                            ("restore_patch_embed", "cls_fp32")):
            gain, lo, hi = paired(table, left, right, rng)
            gains.append({"seed": seed, "condition": left,
                          "reference": right, "gain_pp": gain,
                          "ci_low_pp": lo, "ci_high_pp": hi})
        manifest.append({"seed": seed, "images": run["images"],
                         "seconds": run["seconds"], "device": run["device"]})
        full_dir = args.input / f"fulltest_s{seed}"
        full_run = json.loads((full_dir / "run.json").read_text(encoding="utf-8"))
        assert (full_run["model"], full_run["calib_seed"], full_run["images"],
                full_run["image_offset"], tuple(full_run["conditions"])) == (
                    "deit_tiny", seed, 10000, 0,
                    ("fp32", "cls_only_a5", "patch_only_a5"))
        full = pd.read_csv(full_dir / "per_image.csv")
        assert full.groupby("condition").size().eq(10000).all()
        assert set(full.image_index) == set(range(10000))
        full_table = full.pivot(index="image_index", columns="condition", values="correct")
        for condition, group in full.groupby("condition", sort=False):
            fulltest_accuracy.append({"seed": seed, "condition": condition,
                                      "accuracy_pct": 100 * group.correct.mean()})
        for left, right in (("cls_only_a5", "fp32"),
                            ("patch_only_a5", "fp32"),
                            ("patch_only_a5", "cls_only_a5")):
            gain, lo, hi = paired(full_table, left, right, rng, replicates=1000)
            fulltest_gains.append({"seed": seed, "condition": left,
                                   "reference": right, "gain_pp": gain,
                                   "ci_low_pp": lo, "ci_high_pp": hi})
        manifest.append({"seed": seed, "images": full_run["images"],
                         "seconds": full_run["seconds"], "device": full_run["device"]})
    pd.DataFrame(results).to_csv(out / "accuracy_storage_frontier.csv", index=False)
    pd.DataFrame(gains).to_csv(out / "paired_gains.csv", index=False)
    pd.DataFrame(fulltest_accuracy).to_csv(out / "fulltest_token_accuracy.csv", index=False)
    pd.DataFrame(fulltest_gains).to_csv(out / "fulltest_token_paired.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    (out / "weight_unit_storage.json").write_text(json.dumps({
        "fp32_model_parameter_bytes": fp32_model,
        "w5_model_parameter_bytes": w5_model,
        "per_unit_w5_bytes": packed,
        "per_unit_fp32_bytes": fp32,
        "fp32_materialized_activation_bytes_per_image": fp32_activation,
    }, indent=2), encoding="utf-8")
    print("Verified six exact predictions across prior runs; summarized model and activation storage")


if __name__ == "__main__":
    main()
