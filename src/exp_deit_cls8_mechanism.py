"""Test why CLS-only A8 helps the PR #26 DeiT-Tiny W5A5 policy."""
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
from .exp_vit_full_token_repair import group_bounds, install_cls_patch_kv_restore, repair_token
from .imagenet_data import load_split, set_calib_seed
from .quant import units as units_mod
from .quant.quantizer import act_qparams
from .quant.units import UnitQuantizer


def conditions():
    cases = [("baseline", (), (), False, False),
             ("all_cls8", tuple(range(12)), (), False, False),
             ("early_cls8", tuple(range(4)), (), False, False),
             ("middle_cls8", tuple(range(4, 8)), (), False, False),
             ("late_cls8", tuple(range(8, 12)), (), False, False),
             ("late_patch99_8", (), tuple(range(8, 12)), False, False),
             ("baseline_kv11", (), (), True, False),
             ("all_cls8_kv11", tuple(range(12)), (), True, False),
             ("baseline_patch8", (), (), False, True),
             ("all_cls8_patch8", tuple(range(12)), (), False, True)]
    cases.extend((f"block{i}_cls8", (i,), (), False, False) for i in range(12))
    return cases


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
    rows, state_rows = [], []

    def capture(state, name):
        def observe(_module, _inputs, output):
            state[name] = output.detach()
        return observe

    def quantize_block(base, cls_high, patch_high, promote_cls, promote_patch):
        def apply(_module, _inputs, output):
            quantized = units_mod.fake_quant_act(output, *base)
            if promote_cls:
                quantized[:, :1] = units_mod.fake_quant_act(output[:, :1], *cls_high)
            if promote_patch:
                quantized[:, 99:100] = units_mod.fake_quant_act(output[:, 99:100], *patch_high)
            return quantized
        return apply

    try:
        def batches():
            return (checkpoint_input(calibration[i:i + args.batch], device, "deit_tiny")
                    for i in range(0, len(calibration), args.batch))

        quantizer.calibrate(batches())
        base_params = {name: group_bounds(policy, name, 5, device, model.patch_embed.num_patches)
                       for name in names}
        cls_high = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 8) for name in names}
        patch_high = {name: act_qparams(*torch.tensor(
            policy["patch_percentile_ranges"][name], device=device), 8) for name in names}
        for start in range(0, args.n, args.batch):
            end = min(start + args.batch, args.n)
            x = checkpoint_input(images[start:end], device, "deit_tiny")
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            clean, clean_qkv = {}, {}
            quantizer.apply(off, off)
            with ExitStack() as hooks:
                for name in names:
                    hooks.callback(units[ids[name]].out.register_forward_hook(
                        capture(clean, name)).remove)
                hooks.callback(model.blocks[11].attn.qkv.register_forward_hook(
                    capture(clean_qkv, "block11")).remove)
                reference = model(x)
            rows.append(pd.DataFrame({"image_index": indices, "condition": "fp32",
                                      "correct": reference.argmax(1).eq(y).cpu().numpy(),
                                      "prediction": reference.argmax(1).cpu().numpy(),
                                      "logit_nmse": np.zeros(len(y))}))
            quantizer.apply(bits, acts)
            for label, cls_blocks, patch_blocks, kv11, patch8 in conditions():
                pre, post = {}, {}
                with ExitStack() as hooks:
                    if kv11:
                        install_cls_patch_kv_restore(model.blocks[11], clean_qkv["block11"], hooks)
                    for index, name in enumerate(names):
                        if label in ("baseline", "all_cls8"):
                            hooks.callback(units[ids[name]].out.register_forward_hook(
                                capture(pre, name)).remove)
                        hooks.callback(units[ids[name]].out.register_forward_hook(
                            quantize_block(base_params[name], cls_high[name], patch_high[name],
                                           index in cls_blocks, index in patch_blocks)).remove)
                        if label in ("baseline", "all_cls8"):
                            hooks.callback(units[ids[name]].out.register_forward_hook(
                                capture(post, name)).remove)
                        if patch8 and index == 8:
                            hooks.callback(units[ids[name]].out.register_forward_hook(
                                repair_token(clean[name], "patch")).remove)
                    logits = model(x)
                rows.append(pd.DataFrame({"image_index": indices, "condition": label,
                                          "correct": logits.argmax(1).eq(y).cpu().numpy(),
                                          "prediction": logits.argmax(1).cpu().numpy(),
                                          "logit_nmse": nmse(reference, logits).cpu().numpy()}))
                if label in ("baseline", "all_cls8"):
                    for name in names:
                        for token_name, token_slice in (("cls", slice(0, 1)),
                                                        ("patch", slice(1, None))):
                            state_rows.append(pd.DataFrame({
                                "image_index": indices, "condition": label, "block": name,
                                "tokens": token_name,
                                "local_nmse": nmse(pre[name][:, token_slice],
                                                   post[name][:, token_slice]).cpu().numpy(),
                                "cumulative_nmse": nmse(clean[name][:, token_slice],
                                                        post[name][:, token_slice]).cpu().numpy(),
                            }))
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"seed{args.calib_seed}: {end}/{args.n}", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        states = pd.concat(state_rows, ignore_index=True)
        frame.to_csv(args.out / "per_image.csv", index=False)
        states.to_csv(args.out / "states_per_image.csv", index=False)
        frame.groupby("condition", sort=False)[["correct", "logit_nmse"]].mean().to_csv(
            args.out / "summary.csv")
        states.groupby(["condition", "block", "tokens"], sort=False)[
            ["local_nmse", "cumulative_nmse"]].mean().to_csv(args.out / "state_summary.csv")
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_tiny", "bit": 5, "cls_high_bit": 8,
            "rounding": "round", "calib_seed": args.calib_seed,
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
