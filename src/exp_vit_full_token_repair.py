"""Measure CLS/patch restoration under the same full-model W6A6 policy as the accuracy study."""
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
from .exp_deit_token_allocation import token_group_params
from .exp_deit_token_causality import MODELS, checkpoint_input, load_vit_checkpoint, nmse
from .exp_deit_small_policy import activation_hook
from .exp_imagenet import pick_device
from .exp_imagenet_propagation_rounding import quant_fns
from .imagenet_data import load_split, set_calib_seed
from .quant import units as units_mod
from .quant.quantizer import act_qparams
from .quant.units import UnitQuantizer


def group_bounds(policy, block, bit, device, patch_count):
    cls = torch.tensor(policy["group_ranges_cls_patch"][block][0], device=device)
    patch = torch.tensor(policy["patch_percentile_ranges"][block], device=device)
    return token_group_params(act_qparams(*cls, bit), act_qparams(*patch, bit), patch_count)


def repair_token(clean, group):
    def restore(_module, _inputs, output):
        if group == "cls":
            return torch.cat((clean[:, :1], output[:, 1:]), dim=1)
        return torch.cat((output[:, :1], clean[:, 1:]), dim=1)
    return restore


def install_cls_patch_kv_restore(block, clean_qkv, hooks, component="kv"):
    """Replace patch K/V for the CLS query while retaining native patch attention output."""
    attention = block.attn
    native_pass = False

    def replace_qkv(_module, _inputs, output):
        if native_pass:
            return output
        width = output.shape[-1] // 3
        result = output.clone()
        if "q" in component:
            result[:, 0, :width] = clean_qkv[:, 0, :width]
        if "k" in component:
            result[:, 1:, width:2 * width] = clean_qkv[:, 1:, width:2 * width]
        if "v" in component:
            result[:, 1:, 2 * width:] = clean_qkv[:, 1:, 2 * width:]
        return result

    def keep_native_patches(_module, inputs, output):
        nonlocal native_pass
        native_pass = True
        try:
            native = attention.forward(inputs[0])
        finally:
            native_pass = False
        return torch.cat((output[:, :1], native[:, 1:]), dim=1)

    hooks.callback(attention.qkv.register_forward_hook(replace_qkv).remove)
    hooks.callback(attention.register_forward_hook(keep_native_patches).remove)


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
    if (policy["model"] != args.model or policy["bit"] != args.bit
            or policy["calib_seed"] != args.calib_seed or policy["percentile"] not in (99.8, 99.99)):
        raise ValueError("Policy range file must match model, bit, seed and supported patch percentile")
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint(args.model, device)
    fp32_qkv_weights = ({i: model.blocks[i].attn.qkv.weight.detach().clone() for i in range(8, 12)}
                        if args.weight_slice_ablation else {})
    names = tuple(f"block{i}" for i in range(len(model.blocks)))
    selected = tuple(f"block{i}" for i in args.repair_blocks)
    kv_blocks = (8, 9, 10, 11) if args.kv_repair_late else ()
    ids = {unit.name: i for i, unit in enumerate(units)}
    bits = [args.bit] * len(units)
    acts = bits.copy()
    for name in names:
        acts[ids[name]] = None
    off = [None] * len(units)
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if not 0 <= args.offset < args.offset + args.n <= len(images):
        raise ValueError("Requested test interval is outside the cached split")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    original_quantization = units_mod.fake_quant_weight, units_mod.fake_quant_act
    units_mod.fake_quant_weight, units_mod.fake_quant_act = quant_fns(args.rounding)
    quantizer = UnitQuantizer(model, units, bits=(args.bit,))
    rows = []
    local_rows = []

    def capture(state, name):
        def observe(_module, _inputs, output):
            state[name] = output.detach()
        return observe

    def record(condition, logits, reference, y, indices):
        predictions = logits.argmax(dim=1)
        rows.append(pd.DataFrame({
            "image_index": indices, "condition": condition,
            "correct": predictions.eq(y).cpu().numpy(),
            "reference_correct": reference.argmax(dim=1).eq(y).cpu().numpy(),
            "logit_nmse": nmse(reference, logits).cpu().numpy(),
            "prediction": predictions.cpu().numpy(),
        }))

    try:
        def batches():
            return (checkpoint_input(calibration[i:i + args.batch], device, args.model)
                    for i in range(0, len(calibration), args.batch))

        quantizer.calibrate(batches())
        parameters = {name: group_bounds(policy, name, args.bit, device, model.patch_embed.num_patches)
                      for name in names}
        for start in range(0, args.n, args.batch):
            end = min(args.n, start + args.batch)
            x = checkpoint_input(images[start:end], device, args.model)
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            clean = {}
            clean_qkv = {}
            quantizer.apply(off, off)
            with ExitStack() as hooks:
                for name in selected:
                    hooks.callback(units[ids[name]].out.register_forward_hook(capture(clean, name)).remove)
                for index in kv_blocks:
                    hooks.callback(model.blocks[index].attn.qkv.register_forward_hook(
                        capture(clean_qkv, index)).remove)
                reference = model(x)
            record("fp32", reference, reference, y, indices)

            if args.wa_ablation:
                quantizer.apply(bits, off)
                record("weights_only", model(x), reference, y, indices)
                quantizer.apply(off, acts)
                with ExitStack() as activation_hooks:
                    for name in names:
                        activation_hooks.callback(units[ids[name]].out.register_forward_hook(
                            activation_hook(parameters[name], units_mod.fake_quant_act)).remove)
                    record("activations_only", model(x), reference, y, indices)

            quantizer.apply(bits, acts)
            with ExitStack() as hooks:
                for name in names:
                    hooks.callback(units[ids[name]].out.register_forward_hook(
                        activation_hook(parameters[name], units_mod.fake_quant_act)).remove)
                quantized = {}
                for name in selected:
                    hooks.callback(units[ids[name]].out.register_forward_hook(
                        capture(quantized, name)).remove)
                baseline = model(x)
                baseline_block11_patches = (quantized["block11"][:, 1:].clone()
                                            if "block11" in selected else None)
                record("baseline", baseline, reference, y, indices)
                if args.weight_slice_ablation:
                    weight_cases = (("block11_q_weight_fp32", (11,), "q"),
                                    ("block11_k_weight_fp32", (11,), "k"),
                                    ("block11_v_weight_fp32", (11,), "v"),
                                    ("block11_kv_weight_fp32", (11,), "kv"),
                                    ("late_v_weight_fp32", (8, 9, 10, 11), "v"),
                                    ("late_kv_weight_fp32", (8, 9, 10, 11), "kv"))
                    for condition, targets, components in weight_cases:
                        saved = {i: model.blocks[i].attn.qkv.weight.detach().clone() for i in targets}
                        try:
                            for index in targets:
                                weight = model.blocks[index].attn.qkv.weight
                                width = weight.shape[0] // 3
                                for component in components:
                                    position = {"q": 0, "k": 1, "v": 2}[component]
                                    sl = slice(position * width, (position + 1) * width)
                                    weight[sl].copy_(fp32_qkv_weights[index][sl])
                            record(condition, model(x), reference, y, indices)
                        finally:
                            for index, original in saved.items():
                                model.blocks[index].attn.qkv.weight.copy_(original)
                if args.weight_region_ablation or args.weight_unit_ablation:
                    regions = {
                        "patch_embed": ("patch_embed",),
                        "early": tuple(f"block{i}" for i in range(4)),
                        "middle": tuple(f"block{i}" for i in range(4, 8)),
                        "late": tuple(f"block{i}" for i in range(8, 12)),
                        "head": ("head",),
                        "all_blocks": tuple(f"block{i}" for i in range(12)),
                    }
                    candidates = (regions.items() if args.weight_region_ablation else ())
                    if args.weight_unit_ablation:
                        candidates = (*candidates, *((f"unit_{name}", (name,)) for name in ids))
                    for label, targets in candidates:
                        weights = bits.copy()
                        for name in targets:
                            weights[ids[name]] = None
                        quantizer.apply(weights, acts)
                        record(f"weights_{label}_restored", model(x), reference, y, indices)
                    quantizer.apply(bits, acts)
                for name in selected:
                    for group, token_slice in (("cls", slice(0, 1)), ("patch", slice(1, None))):
                        local_rows.append(pd.DataFrame({
                            "image_index": indices, "block": name, "tokens": group,
                            "local_nmse": nmse(clean[name][:, token_slice],
                                                quantized[name][:, token_slice]).cpu().numpy(),
                        }))
                        with units[ids[name]].out.register_forward_hook(
                                repair_token(clean[name], group)):
                            repaired = model(x)
                        record(f"{name}_{group}_restored", repaired, reference, y, indices)
                if kv_blocks:
                    repairs_to_run = [("block11_patch_kv_restored", (11,), "kv"),
                                      ("late_patch_kv_restored", kv_blocks, "kv")]
                    if args.kv_component_ablation:
                        repairs_to_run.extend((f"{name}_patch_{component}_restored", targets, component)
                                              for name, targets in (("block11", (11,)), ("late", kv_blocks))
                                              for component in ("k", "v"))
                    if args.cls_query_ablation:
                        repairs_to_run.extend((("block11_cls_q_restored", (11,), "q"),
                                               ("late_cls_q_restored", kv_blocks, "q")))
                    for condition, targets, component in repairs_to_run:
                        with ExitStack() as repairs:
                            for index in targets:
                                install_cls_patch_kv_restore(model.blocks[index], clean_qkv[index], repairs, component)
                            repaired = model(x)
                        if condition.startswith("block11_") and baseline_block11_patches is not None:
                            torch.testing.assert_close(quantized["block11"][:, 1:],
                                                       baseline_block11_patches, atol=1e-6, rtol=1e-5)
                        record(condition, repaired, reference, y, indices)
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"{args.model} {args.rounding} seed{args.calib_seed}: {end}/{args.n}", flush=True)
        predictions = pd.concat(rows, ignore_index=True)
        predictions.to_csv(args.out / "per_image.csv", index=False)
        local = pd.concat(local_rows, ignore_index=True)
        local.to_csv(args.out / "local_error_per_image.csv", index=False)
        summary = predictions.groupby("condition", sort=False)[["correct", "logit_nmse"]].mean().reset_index()
        summary["accuracy_pct"] = 100 * summary.correct
        summary.to_csv(args.out / "summary.csv", index=False)
        local.groupby(["block", "tokens"], sort=False)["local_nmse"].mean().reset_index().to_csv(
            args.out / "local_error_summary.csv", index=False)
        (args.out / "run.json").write_text(json.dumps({
            "model": args.model, "bit": args.bit, "rounding": args.rounding,
            "calib_seed": args.calib_seed, "split": "test", "image_offset": args.offset,
            "images": args.n, "calibration_images": len(calibration), "repair_blocks": args.repair_blocks,
            "kv_repair_late": args.kv_repair_late,
            "kv_component_ablation": args.kv_component_ablation,
            "cls_query_ablation": args.cls_query_ablation,
            "wa_ablation": args.wa_ablation,
            "weight_slice_ablation": args.weight_slice_ablation,
            "weight_region_ablation": args.weight_region_ablation,
            "weight_unit_ablation": args.weight_unit_ablation,
            "device": str(device), "seconds": time.perf_counter() - started,
        }, indent=2), encoding="utf-8")
    finally:
        quantizer.remove()
        units_mod.fake_quant_weight, units_mod.fake_quant_act = original_quantization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--bit", type=int, default=6, choices=(5, 6))
    parser.add_argument("--rounding", choices=("round", "floor", "trunc_zero"), required=True)
    parser.add_argument("--calib-seed", type=int, required=True)
    parser.add_argument("--offset", type=int, default=9000)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repair-blocks", nargs="+", type=int, default=(0, 8, 11), choices=range(12))
    parser.add_argument("--kv-repair-late", action="store_true",
                        help="Also restore clean patch K/V read by CLS at block11 and blocks8-11")
    parser.add_argument("--kv-component-ablation", action="store_true",
                        help="Compare K-only and V-only rescue alongside joint K/V rescue")
    parser.add_argument("--cls-query-ablation", action="store_true",
                        help="Restore the FP32 CLS query at block11 and blocks8-11")
    parser.add_argument("--wa-ablation", action="store_true",
                        help="Compare weights-only and activations-only policies using the same calibrated ranges")
    parser.add_argument("--weight-slice-ablation", action="store_true",
                        help="Restore FP32 Q/K/V projection weight slices at block11 or blocks8-11")
    parser.add_argument("--weight-region-ablation", action="store_true",
                        help="Restore FP32 weights by transformer region under the joint range policy")
    parser.add_argument("--weight-unit-ablation", action="store_true",
                        help="Restore FP32 weights one quantization unit at a time")
    parser.add_argument("--policy-range-json", type=Path, required=True)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.kv_component_ablation or args.cls_query_ablation) and not args.kv_repair_late:
        parser.error("K/V and CLS query ablations require --kv-repair-late")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
