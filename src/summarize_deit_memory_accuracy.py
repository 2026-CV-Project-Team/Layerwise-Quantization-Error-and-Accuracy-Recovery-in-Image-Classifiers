"""Pair DeiT-Tiny accuracy with packed-parameter and block-output byte budgets."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp_deit_token_causality import load_vit_checkpoint


CONDITIONS = ("shared_a5", "separate_a5", "separate_cls8", "separate_cls_fp32")


def packed_weight_storage(model, units):
    all_parameters = list(model.parameters())
    all_elements = sum(p.numel() for p in all_parameters)
    quantized = {}
    for unit in units:
        for module in unit.weights:
            weight = module.weight
            if id(weight) in quantized:
                raise ValueError("A weight appears in more than one quantization unit")
            quantized[id(weight)] = weight
    quantized_elements = sum(w.numel() for w in quantized.values())
    row_packed = sum(w.shape[0] * math.ceil((w.numel() // w.shape[0]) * 5 / 8)
                     for w in quantized.values())
    scale_bytes = sum(w.shape[0] * 4 for w in quantized.values())
    unquantized_bytes = (all_elements - quantized_elements) * 4
    return {"total_parameter_elements": all_elements,
            "quantized_weight_elements": quantized_elements,
            "fp32_parameter_bytes": all_elements * 4,
            "w5_packed_model_parameter_bytes": row_packed + scale_bytes + unquantized_bytes,
            "w5_packed_weight_bytes": row_packed,
            "w5_weight_scale_bytes": scale_bytes,
            "other_fp32_parameter_bytes": unquantized_bytes}


def paired(table, left, right, rng):
    delta = table[left].to_numpy(dtype=float) - table[right].to_numpy(dtype=float)
    draws = rng.integers(0, len(delta), (2000, len(delta)))
    lo, hi = np.percentile(100 * delta[draws].mean(axis=1), (2.5, 97.5))
    return 100 * delta.mean(), lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-input", type=Path, required=True)
    parser.add_argument("--separate-input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model, units = load_vit_checkpoint("deit_tiny", torch.device("cpu"))
    model_storage = packed_weight_storage(model, units)
    channels = model.embed_dim
    patches = model.patch_embed.num_patches
    blocks = len(model.blocks)
    assert (channels, patches, blocks) == (192, 196, 12)
    storage_rows = []
    for condition in CONDITIONS:
        cls_bits = 5 if condition.endswith("a5") else 8 if condition.endswith("cls8") else 32
        if condition == "shared_a5":
            block_bytes = math.ceil((patches + 1) * channels * 5 / 8)
            range_metadata_bytes = blocks * 2 * 4
        else:
            block_bytes = (math.ceil(patches * channels * 5 / 8)
                           + math.ceil(channels * cls_bits / 8))
            # One (scale, zero) pair per quantized group, stored as FP32 scalars.
            range_metadata_bytes = blocks * (1 if cls_bits == 32 else 2) * 2 * 4
        storage_rows.append({
            "condition": condition, "weight_bit": 5, "patch_activation_bit": 5,
            "cls_activation_bit": cls_bits,
            "packed_model_parameter_bytes": model_storage["w5_packed_model_parameter_bytes"],
            "one_block_output_bytes_per_image": block_bytes,
            "twelve_block_outputs_bytes_per_image": blocks * block_bytes,
            "block_range_metadata_bytes": range_metadata_bytes,
            "mean_block_output_bits_per_token": (patches * 5 + cls_bits) / (patches + 1),
        })
    rng = np.random.default_rng(2601265)
    accuracy_rows, gains, manifests = [], [], []
    for seed in (0, 1):
        shared_dir = args.shared_input / f"shared_s{seed}"
        separate_dir = args.separate_input / f"seed{seed}"
        shared_run = json.loads((shared_dir / "run.json").read_text(encoding="utf-8"))
        separate_run = json.loads((separate_dir / "run.json").read_text(encoding="utf-8"))
        assert (shared_run["model"], shared_run["bit"], shared_run["calib_seed"],
                shared_run["calibration"], shared_run["calibration_batch"],
                shared_run["images"], shared_run["image_offset"]) == (
                    "deit_tiny", 5, seed, "tensor_minmax", 256, 1000, 9000)
        assert (separate_run["model"], separate_run["weight_bit"],
                separate_run["patch_activation_bit"], separate_run["calib_seed"],
                separate_run["images"], separate_run["image_offset"]) == (
                    "deit_tiny", 5, 5, seed, 1000, 9000)
        shared = pd.read_csv(shared_dir / "per_image.csv").assign(condition="shared_a5")
        separated = pd.read_csv(separate_dir / "per_image.csv")
        separated = separated[separated.condition.isin(("baseline", "cls8", "cls_fp32"))]
        separated = separated.replace({"condition": {
            "baseline": "separate_a5", "cls8": "separate_cls8",
            "cls_fp32": "separate_cls_fp32"}})
        frame = pd.concat((shared, separated), ignore_index=True)
        assert set(frame.condition) == set(CONDITIONS)
        assert frame.groupby("condition").size().eq(1000).all()
        assert set(frame.image_index) == set(range(9000, 10000))
        table = frame.pivot(index="image_index", columns="condition", values="correct")
        for condition in CONDITIONS:
            subset = frame[frame.condition == condition]
            accuracy_rows.append({"seed": seed, "condition": condition,
                                  "accuracy_pct": 100 * subset.correct.mean(),
                                  "logit_nmse": subset.logit_nmse.mean()})
        for left, right in (("separate_a5", "shared_a5"),
                            ("separate_cls8", "separate_a5"),
                            ("separate_cls_fp32", "separate_a5"),
                            ("separate_cls_fp32", "separate_cls8")):
            gain, lo, hi = paired(table, left, right, rng)
            gains.append({"seed": seed, "condition": left, "reference": right,
                          "gain_pp": gain, "ci_low_pp": lo, "ci_high_pp": hi})
        for family, run in (("shared", shared_run), ("separate", separate_run)):
            manifests.append({"family": family, "seed": seed,
                              "images": run["images"], "device": run["device"],
                              "seconds": run["seconds"]})
    storage_frame = pd.DataFrame(storage_rows)
    accuracy_frame = pd.DataFrame(accuracy_rows)
    storage_frame.to_csv(args.out / "storage_budget.csv", index=False)
    accuracy_frame.to_csv(args.out / "accuracy.csv", index=False)
    accuracy_frame.merge(storage_frame, on="condition", validate="many_to_one").to_csv(
        args.out / "accuracy_memory_tradeoff.csv", index=False)
    pd.DataFrame(gains).to_csv(args.out / "paired_gains.csv", index=False)
    pd.DataFrame(manifests).to_csv(args.out / "manifest.csv", index=False)
    (args.out / "model_storage.json").write_text(json.dumps(model_storage, indent=2), encoding="utf-8")
    print("Verified paired accuracy on 1,000 images per seed and calculated packed byte budgets")


if __name__ == "__main__":
    main()
