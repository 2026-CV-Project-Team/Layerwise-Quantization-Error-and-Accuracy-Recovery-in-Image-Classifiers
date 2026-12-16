"""Measure single-block W5A5 error transfer before and after CLS-only A8."""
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


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
    assert (policy["model"], policy["bit"], policy["calib_seed"], policy["rounding"],
            policy["percentile"], policy["images"], policy["image_offset"]) == (
                "deit_tiny", 5, args.calib_seed, "round", 99.99, args.n, args.offset)
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint("deit_tiny", device)
    names = tuple(f"block{i}" for i in range(12))
    ids = {unit.name: i for i, unit in enumerate(units)}
    off = [None] * len(units)
    quantizer = UnitQuantizer(model, units, bits=(5,))
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if not 0 <= args.offset < args.offset + args.n <= len(images):
        raise ValueError("Invalid ImageNet test interval")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    rows = []

    def capture(state, key):
        def observe(_module, _inputs, output):
            state[key] = output.detach()
        return observe

    def quantize(base, high, use_high):
        def apply(_module, _inputs, output):
            quantized = units_mod.fake_quant_act(output, *base)
            if use_high:
                quantized[:, :1] = units_mod.fake_quant_act(output[:, :1], *high)
            return quantized
        return apply

    try:
        def batches():
            return (checkpoint_input(calibration[i:i + args.batch], device, "deit_tiny")
                    for i in range(0, len(calibration), args.batch))

        quantizer.calibrate(batches())
        base = {name: group_bounds(policy, name, 5, device, model.patch_embed.num_patches)
                for name in names}
        high = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 8) for name in names}
        for start in range(0, args.n, args.batch):
            end = min(start + args.batch, args.n)
            x = checkpoint_input(images[start:end], device, "deit_tiny")
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            clean = {}
            quantizer.apply(off, off)
            with ExitStack() as hooks:
                for name in names:
                    hooks.callback(units[ids[name]].out.register_forward_hook(
                        capture(clean, name)).remove)
                reference = model(x)
            for name in names:
                for cls_bit in (5, 8):
                    weights = off.copy()
                    weights[ids[name]] = 5
                    quantizer.apply(weights, off)
                    states = {}
                    with ExitStack() as hooks:
                        hooks.callback(units[ids[name]].out.register_forward_hook(
                            quantize(base[name], high[name], cls_bit == 8)).remove)
                        hooks.callback(units[ids[name]].out.register_forward_hook(
                            capture(states, "source")).remove)
                        if name != "block11":
                            hooks.callback(units[ids["block11"]].out.register_forward_hook(
                                capture(states, "last")).remove)
                        logits = model(x)
                    last = states.get("last", states["source"])
                    rows.append(pd.DataFrame({
                        "image_index": indices, "source": name, "cls_bit": cls_bit,
                        "correct": logits.argmax(1).eq(y).cpu().numpy(),
                        "local_nmse": nmse(clean[name], states["source"]).cpu().numpy(),
                        "local_cls_nmse": nmse(clean[name][:, :1],
                                               states["source"][:, :1]).cpu().numpy(),
                        "local_patch_nmse": nmse(clean[name][:, 1:],
                                                 states["source"][:, 1:]).cpu().numpy(),
                        "final_cls_nmse": nmse(clean["block11"][:, :1],
                                               last[:, :1]).cpu().numpy(),
                        "logit_nmse": nmse(reference, logits).cpu().numpy(),
                    }))
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"seed{args.calib_seed}: {end}/{args.n}", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(args.out / "per_image.csv", index=False)
        summary = frame.groupby(["source", "cls_bit"], sort=False)[[
            "correct", "local_nmse", "local_cls_nmse", "local_patch_nmse",
            "final_cls_nmse", "logit_nmse"]].mean().reset_index()
        summary["amplification"] = summary.logit_nmse / summary.local_nmse
        summary.to_csv(args.out / "summary.csv", index=False)
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_tiny", "source_weight_bit": 5, "source_activation_bit": 5,
            "cls_high_bit": 8, "rounding": "round", "calib_seed": args.calib_seed,
            "images": args.n, "image_offset": args.offset,
            "calibration_images": len(calibration), "device": str(device),
            "seconds": time.perf_counter() - started,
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
