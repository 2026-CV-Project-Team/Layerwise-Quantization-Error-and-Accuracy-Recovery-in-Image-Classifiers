"""Compare CLS preservation with restoring each DeiT-Tiny quantization unit."""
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


def conditions(unit_names):
    return ("fp32", "w5_only", "cls_only_a5", "patch_only_a5",
            "all_a5", "cls8", "cls_fp32",
            *(f"restore_{name}" for name in unit_names))


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
    assert (policy["model"], policy["bit"], policy["calib_seed"],
            policy["rounding"], policy["range_source"]) == (
                "deit_tiny", 5, args.calib_seed, "round",
                "PR26 exp_deit_tokens.collect + ranges(cls_mixed)")
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint("deit_tiny", device)
    unit_names = tuple(unit.name for unit in units)
    block_names = tuple(f"block{i}" for i in range(12))
    ids = {unit.name: i for i, unit in enumerate(units)}
    bits, off = [5] * len(units), [None] * len(units)
    acts = bits.copy()
    for name in block_names:
        acts[ids[name]] = None
    quantizer = UnitQuantizer(model, units, bits=(5,))
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if not 0 <= args.offset < args.offset + args.n <= len(images):
        raise ValueError("Invalid ImageNet test interval")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    rows = []
    selected_conditions = (tuple(args.conditions) if args.conditions else conditions(unit_names))
    if not set(selected_conditions).issubset(conditions(unit_names)):
        raise ValueError("Unknown condition requested")

    def activation(base, cls5, cls8, patch5, kind):
        def apply(_module, _inputs, output):
            if kind == "cls_only_a5":
                result = output.clone()
                result[:, :1] = units_mod.fake_quant_act(output[:, :1], *cls5)
                return result
            if kind == "patch_only_a5":
                result = output.clone()
                result[:, 1:] = units_mod.fake_quant_act(output[:, 1:], *patch5)
                return result
            result = units_mod.fake_quant_act(output, *base)
            if kind == "cls8":
                result[:, :1] = units_mod.fake_quant_act(output[:, :1], *cls8)
            elif kind == "cls_fp32":
                result[:, :1] = output[:, :1]
            return result
        return apply

    try:
        quantizer.calibrate(checkpoint_input(calibration[i:i + 256], device, "deit_tiny")
                            for i in range(0, len(calibration), 256))
        base = {name: group_bounds(policy, name, 5, device,
                                   model.patch_embed.num_patches) for name in block_names}
        cls5 = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 5)
            for name in block_names}
        cls8 = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 8)
            for name in block_names}
        patch5 = {name: act_qparams(*torch.tensor(
            policy["patch_percentile_ranges"][name], device=device), 5)
            for name in block_names}
        for start in range(0, args.n, args.batch):
            end = min(start + args.batch, args.n)
            x = checkpoint_input(images[start:end], device, "deit_tiny")
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            quantizer.apply(off, off)
            reference = model(x)
            for condition in selected_conditions:
                if condition == "fp32":
                    weights, activations = off, off
                elif condition == "w5_only":
                    weights, activations = bits, off
                elif condition in ("cls_only_a5", "patch_only_a5"):
                    weights, activations = off, off
                else:
                    weights, activations = bits.copy(), acts.copy()
                    if condition.startswith("restore_"):
                        name = condition.removeprefix("restore_")
                        weights[ids[name]] = None
                        activations[ids[name]] = None
                quantizer.apply(weights, activations)
                with ExitStack() as hooks:
                    if condition not in ("fp32", "w5_only"):
                        for name in block_names:
                            if condition == f"restore_{name}":
                                continue
                            hooks.callback(units[ids[name]].out.register_forward_hook(
                                activation(base[name], cls5[name], cls8[name],
                                           patch5[name], condition)).remove)
                    logits = model(x)
                rows.append(pd.DataFrame({
                    "image_index": indices, "condition": condition,
                    "prediction": logits.argmax(1).cpu().numpy(),
                    "correct": logits.argmax(1).eq(y).cpu().numpy(),
                    "logit_nmse": nmse(reference, logits).cpu().numpy(),
                }))
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"seed{args.calib_seed}: {end}/{args.n}", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(args.out / "per_image.csv", index=False)
        summary = frame.groupby("condition", sort=False)[["correct", "logit_nmse"]].mean().reset_index()
        summary["accuracy_pct"] = 100 * summary.correct
        summary.to_csv(args.out / "summary.csv", index=False)
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_tiny", "bit": 5, "rounding": "round",
            "calib_seed": args.calib_seed, "images": args.n,
            "image_offset": args.offset, "calibration_images": len(calibration),
            "calibration_batch": 256, "device": str(device),
            "conditions": selected_conditions, "seconds": time.perf_counter() - started,
        }, indent=2), encoding="utf-8")
    finally:
        quantizer.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--offset", type=int, default=9000)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--conditions", nargs="+", help="Subset of the built-in conditions")
    parser.add_argument("--policy-range-json", type=Path, required=True)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
