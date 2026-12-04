"""Compare keeping CLS FP32 against A8 and one-patch FP32 controls."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import imagenet_data as imagenet_data_mod
from .exp_deit_token_causality import checkpoint_input, load_vit_checkpoint, nmse
from .exp_imagenet import pick_device
from .exp_vit_full_token_repair import group_bounds
from .imagenet_data import load_split, set_calib_seed
from .quant import units as units_mod
from .quant.quantizer import act_qparams
from .quant.units import UnitQuantizer


PATCH_CONTROLS = (1, 29, 57, 85, 112, 140, 168, 196)


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
    assert (policy["model"], policy["bit"], policy["calib_seed"], policy["rounding"],
            policy["percentile"], policy["range_source"]) == (
                "deit_tiny", 5, args.calib_seed, "round", 99.99,
                "PR26 exp_deit_tokens.collect + ranges(cls_mixed)")
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint("deit_tiny", device)
    names = tuple(f"block{i}" for i in range(12))
    ids = {unit.name: i for i, unit in enumerate(units)}
    bits, off = [5] * len(units), [None] * len(units)
    acts = bits.copy()
    for name in names:
        acts[ids[name]] = None
    quantizer = UnitQuantizer(model, units, bits=(5,))
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if not 0 <= args.offset < args.offset + args.n <= len(images):
        raise ValueError("Invalid ImageNet test interval")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    conditions = (("baseline", "none", None), ("cls8", "cls8", None),
                  ("cls_fp32", "cls_fp32", None),
                  *((f"patch{index}_fp32", "patch_fp32", index) for index in PATCH_CONTROLS))
    rows = []

    def activation(base, high, kind, patch_index):
        def apply(_module, _inputs, output):
            quantized = units_mod.fake_quant_act(output, *base)
            if kind == "cls8":
                quantized[:, :1] = units_mod.fake_quant_act(output[:, :1], *high)
            elif kind == "cls_fp32":
                quantized[:, :1] = output[:, :1]
            elif kind == "patch_fp32":
                quantized[:, patch_index:patch_index + 1] = output[:, patch_index:patch_index + 1]
            return quantized
        return apply

    try:
        def batches():
            return (checkpoint_input(calibration[i:i + args.batch], device, "deit_tiny")
                    for i in range(0, len(calibration), args.batch))

        quantizer.calibrate(batches())
        base_params = {name: group_bounds(policy, name, 5, device,
                                          model.patch_embed.num_patches) for name in names}
        cls_high = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 8) for name in names}
        for start in range(0, args.n, args.batch):
            end = min(start + args.batch, args.n)
            x = checkpoint_input(images[start:end], device, "deit_tiny")
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            quantizer.apply(off, off)
            reference = model(x)
            quantizer.apply(bits, acts)
            for label, kind, patch_index in conditions:
                with ExitStack() as hooks:
                    for name in names:
                        hooks.callback(units[ids[name]].out.register_forward_hook(
                            activation(base_params[name], cls_high[name], kind,
                                       patch_index)).remove)
                    logits = model(x)
                rows.append(pd.DataFrame({
                    "image_index": indices, "condition": label,
                    "correct": logits.argmax(1).eq(y).cpu().numpy(),
                    "prediction": logits.argmax(1).cpu().numpy(),
                    "logit_nmse": nmse(reference, logits).cpu().numpy(),
                }))
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"seed{args.calib_seed}: {end}/{args.n}", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(args.out / "per_image.csv", index=False)
        summary = frame.groupby("condition", sort=False)[["correct", "logit_nmse"]].mean().reset_index()
        summary["accuracy_pct"] = 100 * summary.correct
        summary["mean_block_activation_bits"] = summary.condition.map(
            lambda label: 5 if label == "baseline" else (196 * 5 + (8 if label == "cls8" else 32)) / 197)
        summary.to_csv(args.out / "summary.csv", index=False)
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_tiny", "weight_bit": 5, "patch_activation_bit": 5,
            "rounding": "round", "calib_seed": args.calib_seed,
            "images": args.n, "image_offset": args.offset,
            "calibration_images": len(calibration), "device": str(device),
            "patch_controls": PATCH_CONTROLS, "seconds": time.perf_counter() - started,
            "policy_range_json": str(args.policy_range_json),
        }, indent=2), encoding="utf-8")
    finally:
        quantizer.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--offset", type=int, default=9000)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--policy-range-json", type=Path, required=True)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
