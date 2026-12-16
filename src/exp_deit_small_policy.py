"""Evaluate token-wise calibration policies under full-model ViT quantization."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_output import output_error
from .exp_deit_token_allocation import promote_token, token_group_params
from .imagenet_data import load_split, set_calib_seed
from .exp_deit_token_causality import MODELS, checkpoint_input, load_vit_checkpoint
from .exp_imagenet_propagation_rounding import quant_fns
from .quant import units as units_mod
from .quant.quantizer import act_qparams, fake_quant_act
from .quant.units import UnitQuantizer

REGIONS = {
    "uniform": ((), "none", ()),
    "middle45_shared": ((4, 5), "shared", ()),
    "middle45_patch": ((4, 5), "patch", ()),
    "middle456_patch": ((4, 5, 6), "patch", ()),
    "late_cls8": ((), "none", (8, 9, 10, 11)),
    "middle45_patch_late_cls8": ((4, 5), "patch", (8, 9, 10, 11)),
    "all_cls8": ((), "none", tuple(range(12))),
    "all_blocks_percentile_shared": (tuple(range(12)), "shared", ()),
    "all_blocks_percentile_patch": (tuple(range(12)), "patch", ()),
}


def activation_hook(params, quantize):
    def apply(_module, _inputs, output):
        return quantize(output, *params)
    return apply


def quantized_input_ranges(model, units, quantizer, batches):
    bounds = [None] * len(units)
    counts = torch.zeros((len(units), 2), dtype=torch.int64)

    def before_quantization(i):
        def observe(_module, _inputs, output):
            lo, hi = torch.aminmax(output)
            if bounds[i] is not None:
                previous_lo, previous_hi = bounds[i]
                lo = torch.minimum(previous_lo, lo)
                hi = torch.maximum(previous_hi, hi)
            bounds[i] = torch.stack((lo, hi))
            if units[i].quant_act:
                scale, zero, maximum = quantizer.a_q[i]
                below = output < -zero * scale
                above = output > (maximum - zero) * scale
                counts[i, 0] += (below | above).count_nonzero().cpu()
                counts[i, 1] += output.numel()
        return observe

    with ExitStack() as observers:
        for i, unit in enumerate(units):
            observers.callback(unit.out.register_forward_hook(before_quantization(i), prepend=True).remove)
        for batch in batches():
            model(batch)
    return bounds, counts


@torch.inference_mode()
def run(args, quantize=fake_quant_act):
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint(args.model, device)
    quantizer_bits = {args.bit, 8, *args.compare_activation_bits, *(args.mixed_activation_bits or ())}
    if args.activation_bit_study:
        quantizer_bits.add(6)
    q = UnitQuantizer(model, units, bits=tuple(sorted(quantizer_bits)))
    ids = {unit.name: i for i, unit in enumerate(units)}
    calibration, _ = load_split("deit_tiny", "calib")
    if args.calibration_images is not None:
        if not 0 < args.calibration_images <= len(calibration):
            raise ValueError("Requested calibration count is outside the split")
        calibration = calibration[:args.calibration_images]
    images, labels = load_split("deit_tiny", args.split)
    end = len(images) if args.n is None else args.offset + args.n
    if not 0 <= args.offset < end <= len(images):
        raise ValueError("Requested image interval is outside the split")
    images, labels = images[args.offset:end], labels[args.offset:end]
    n = len(images)
    start = time.perf_counter()
    off = [None] * len(units)
    bits = [args.bit] * len(units)

    def batches():
        return (checkpoint_input(calibration[i:i + args.batch], device, args.model)
                for i in range(0, len(calibration), args.batch))

    def forward(name):
        result = []
        count = (n + args.batch - 1) // args.batch
        for k, i in enumerate(range(0, n, args.batch), start=1):
            inputs = checkpoint_input(images[i:i + args.batch], device, args.model)
            result.append(model(inputs).float().cpu())
            if k == 1 or k % 20 == 0 or k == count:
                print(f"{name}: batch {k}/{count}", flush=True)
        return torch.cat(result)

    try:
        print(f"calibration seed {args.calib_seed}, {len(calibration)} images, {device}", flush=True)
        group_minmax = {}
        blocks = tuple(f"block{i}" for i in range(len(model.blocks)))
        patch_samples = {block: [] for block in blocks}
        patch_rng = torch.Generator().manual_seed(0)

        def observe_group(block):
            def observe(_module, _inputs, output):
                current = torch.stack([torch.stack(torch.aminmax(values))
                                       for values in (output[:, :1], output[:, 1:])])
                if block in group_minmax:
                    previous = group_minmax[block]
                    current = torch.stack((torch.minimum(previous[:, 0], current[:, 0]),
                                           torch.maximum(previous[:, 1], current[:, 1])), dim=1)
                group_minmax[block] = current
                if args.combined_range_study:
                    flat = output[:, 1:].detach().flatten()
                    choice = torch.randint(flat.numel(), (12000,), generator=patch_rng).to(flat.device)
                    patch_samples[block].append(flat[choice].float().cpu())
            return observe

        with ExitStack() as observers:
            if args.group_study or args.combined_range_study:
                for block in blocks:
                    observers.callback(units[ids[block]].out.register_forward_hook(observe_group(block)).remove)
            minmax_ranges = q.calibrate(batches())
        minmax = {b: qs.copy() for b, qs in q.a_table.items()}
        percentile = None
        if any(REGIONS[name][0] for name in args.variants):
            q.calibrate_percentile(batches(), args.percentile, n_per_batch=12000)
            percentile = q.a_table[args.bit].copy()
            q.set_ranges(minmax_ranges)
        q.apply(off, off)
        reference = forward("fp32")
        results = []
        summaries = {"labels": labels.numpy(), "fp32": reference.argmax(1).numpy()}

        def add(name, scores):
            predictions = scores.argmax(dim=1)
            summaries[name] = predictions.numpy()
            err, kl = output_error(reference, scores)
            results.append({
                "model": args.model, "bit": args.bit, "seed": args.calib_seed,
                "split": args.split, "images": n, "condition": name,
                "top1_pct": 100 * float((predictions == labels).float().mean()),
                "logit_nmse": err, "logit_kl": kl,
            })

        add("fp32", reference)
        for policy in args.variants:
            middle, range_kind, cls8 = REGIONS[policy]
            act = bits.copy()
            with ExitStack() as hooks:
                for block in middle:
                    i = ids[f"block{block}"]
                    act[i] = None
                    params = percentile[i]
                    if range_kind == "patch":
                        params = token_group_params(minmax[args.bit][i], params, model.patch_embed.num_patches)
                    hooks.callback(units[i].out.register_forward_hook(activation_hook(params, quantize)).remove)
                for block in cls8:
                    i = ids[f"block{block}"]
                    act[i] = None
                    hooks.callback(units[i].out.register_forward_hook(
                        promote_token(minmax[args.bit][i], minmax[8][i], 0, quantize)).remove)
                q.apply(bits, act)
                add(policy, forward(policy))
            pd.DataFrame(results).to_csv(args.out / "policy_summary.csv", index=False)
        def range_policy(name, cls_params, patch_params):
            act = bits.copy()
            with ExitStack() as hooks:
                for block in blocks:
                    if block not in cls_params and block not in patch_params:
                        continue
                    i = ids[block]
                    shared = minmax[args.bit][i]
                    params = token_group_params(cls_params.get(block, shared), patch_params.get(block, shared),
                                                model.patch_embed.num_patches)
                    act[i] = None
                    hooks.callback(units[i].out.register_forward_hook(activation_hook(params, quantize)).remove)
                q.apply(bits, act)
                add(name, forward(name))

        cls_group = {name: act_qparams(*bounds[0], args.bit) for name, bounds in group_minmax.items()}
        if args.group_study:
            patch_group = {name: act_qparams(*bounds[1], args.bit) for name, bounds in group_minmax.items()}
            group_policies = {
                "group_cls_minmax_all": (blocks, True, False),
                "group_patch_minmax_all": (blocks, False, True),
                "group_minmax_all": (blocks, True, True),
                "group_cls_minmax_late": (blocks[8:], True, False),
                "group_minmax_middle_late": (blocks[4:], True, True),
            }
            for policy, (selected, separate_cls, separate_patch) in group_policies.items():
                cls = {name: cls_group[name] for name in selected} if separate_cls else {}
                patch = {name: patch_group[name] for name in selected} if separate_patch else {}
                range_policy(policy, cls, patch)
        patch_percentile_ranges = {}
        if args.combined_range_study:
            quantiles = torch.tensor((1.0 - args.percentile / 100.0, args.percentile / 100.0))
            patch_percentile_ranges = {
                block: torch.quantile(torch.cat(values), quantiles).to(device)
                for block, values in patch_samples.items()
            }
            patch_robust = {name: act_qparams(*bounds, args.bit) for name, bounds in patch_percentile_ranges.items()}
            robust_middle_late = {name: patch_robust[name] for name in blocks[4:]}
            cls_middle_late = {name: cls_group[name] for name in blocks[4:]}
            combined_policies = {
                "group_cls_minmax_all": (cls_group, {}),
                "patch_group_percentile_all": ({}, patch_robust),
                "cls_minmax_patch_percentile_all": (cls_group, patch_robust),
                "cls_minmax_patch_percentile_middle_late": (cls_middle_late, robust_middle_late),
                "cls_all_patch_percentile_middle_late": (cls_group, robust_middle_late),
            }
            if args.group_study:
                combined_policies.pop("group_cls_minmax_all")
            for name, (cls, patch) in combined_policies.items():
                if not args.combined_range_variants or name in args.combined_range_variants:
                    range_policy(name, cls, patch)
            if args.combined_range_start_block is not None:
                start_block = args.combined_range_start_block
                selected = blocks[start_block:]
                range_policy(f"cls_minmax_patch_percentile_from_block{start_block}",
                             {name: cls_group[name] for name in selected}, {name: patch_robust[name] for name in selected})
            for selected_idx in args.combined_range_blocks:
                selected = tuple(blocks[i] for i in selected_idx)
                name = "cls_minmax_patch_percentile_blocks" + "_".join(map(str, selected_idx))
                range_policy(name, {block: cls_group[block] for block in selected},
                             {block: patch_robust[block] for block in selected})
        early = ("patch_embed", *blocks[:4])
        middle, late = blocks[4:8], blocks[8:]
        encoder = early + middle + late
        if args.scope_study:
            all_names = tuple(ids)
            stages = {
                "weights_only_all": (all_names, ()),
                "activations_only_all": ((), encoder),
                "quantize_early": (early, early),
                "quantize_middle": (middle, middle),
                "quantize_late": (late, late),
                "quantize_early_middle": (early + middle, early + middle),
                "quantize_encoder": (encoder, encoder),
                "restore_acts_middle": (all_names, early + late),
                "restore_acts_late": (all_names, early + middle),
                "restore_acts_middle_late": (all_names, early),
                "restore_both_middle": (early + late + ("head",), early + late),
                "restore_both_late": (early + middle + ("head",), early + middle),
            }
            for name, (w_names, a_names) in stages.items():
                w = [args.bit if name in w_names else None for name in ids]
                a = [args.bit if name in a_names else None for name in ids]
                q.apply(w, a)
                add(name, forward(name))
                pd.DataFrame(results).to_csv(args.out / "policy_summary.csv", index=False)
        if args.activation_bit_study:
            promoted_regions = {
                "act6_early": early,
                "act6_middle": middle,
                "act6_late": late,
                "act6_middle_late": middle + late,
                "act6_all": encoder,
            }
            for policy, promoted in promoted_regions.items():
                activations = [6 if name in promoted else 5 for name in ids]
                q.apply(bits, activations)
                add(policy, forward(policy))
            q.apply([6] * len(units), bits)
            add("weight6_act5_all", forward("weight6_act5_all"))
        if args.mixed_activation_bits:
            lower, higher = args.mixed_activation_bits
            layouts = {
                "none": (), "early": early, "middle": middle, "late": late,
                "early_middle": early + middle, "early_late": early + late,
                "middle_late": middle + late, "all": encoder,
            }
            if args.mixed_block_ablation:
                promoted_blocks = middle + late
                layouts = {
                    "none": (), "middle_late": promoted_blocks, "all": encoder,
                    "block4_block5_block11": (blocks[4], blocks[5], blocks[11]),
                }
                for block in promoted_blocks:
                    layouts[f"middle_late_without_{block}"] = tuple(name for name in promoted_blocks if name != block)
            elif args.mixed_layout:
                layouts = {"none": (), "middle_late": middle + late, "all": encoder, **dict(args.mixed_layout)}
            for region, promoted in layouts.items():
                act = [higher if name in promoted else lower for name in ids]
                if region == "none":
                    policy = f"act{lower}_all"
                elif region == "all":
                    policy = f"act{higher}_all"
                else:
                    policy = f"act{higher}_{region}_else{lower}"
                q.apply(bits, act)
                add(policy, forward(policy))
        for bit in sorted(set(args.compare_activation_bits)):
            q.apply(bits, [bit] * len(units))
            policy = f"act{bit}_all"
            add(policy, forward(policy))
        if args.cascade_study:
            q.set_ranges(minmax_ranges)
            observations = []
            for step in range(1, 4):
                q.apply(bits, bits)
                print(f"quantized-input calibration {step}/3", flush=True)
                ranges, counts = quantized_input_ranges(model, units, q, batches)
                for unit, original, observed, (clipped, total) in zip(units, minmax_ranges, ranges, counts.tolist()):
                    if unit.quant_act:
                        observations.append({
                            "pass": step, "unit": unit.name,
                            "fp32_min": float(original[0]), "fp32_max": float(original[1]),
                            "observed_min": float(observed[0]), "observed_max": float(observed[1]),
                            "outside_previous_range_pct": 100.0 * clipped / total,
                        })
                q.set_ranges(ranges)
                if step in (1, 3):
                    q.apply(bits, bits)
                    policy = f"quantized_input_minmax_pass{step}"
                    add(policy, forward(policy))
            pd.DataFrame(observations).to_csv(args.out / "quantized_input_ranges.csv", index=False)
        pd.DataFrame(results).to_csv(args.out / "policy_summary.csv", index=False)
        np.savez_compressed(args.out / "policy_predictions.npz", **summaries)
        (args.out / "run.json").write_text(json.dumps({
            "model": args.model, "bit": args.bit, "calib_seed": args.calib_seed, "split": args.split,
            "rounding": args.rounding,
            "images": n, "image_offset": args.offset, "percentile": args.percentile, "policies": args.variants, "scope_study": args.scope_study,
            "group_study": args.group_study,
            "combined_range_study": args.combined_range_study,
            "combined_range_variants": args.combined_range_variants,
            "combined_range_start_block": args.combined_range_start_block,
            "combined_range_blocks": args.combined_range_blocks,
            "cascade_study": args.cascade_study,
            "activation_bit_study": args.activation_bit_study,
            "compare_activation_bits": args.compare_activation_bits,
            "mixed_activation_bits": args.mixed_activation_bits,
            "mixed_block_ablation": args.mixed_block_ablation,
            "mixed_layout": dict(args.mixed_layout),
            "calibration_images": len(calibration),
            "group_ranges_cls_patch": {name: bounds.cpu().tolist() for name, bounds in group_minmax.items()},
            "patch_percentile_ranges": {name: bounds.cpu().tolist() for name, bounds in patch_percentile_ranges.items()},
            "seconds": time.perf_counter() - start,
        }, indent=2), encoding="utf-8")
    finally:
        q.remove()


def parse_layout(value):
    name, separator, units = value.partition("=")
    selected = tuple(unit.strip() for unit in units.split(","))
    allowed = {"patch_embed", *(f"block{i}" for i in range(12))}
    if not separator or not name.isidentifier() or name in {"none", "middle_late", "all"}:
        raise argparse.ArgumentTypeError("Enter a distinct layout name followed by an equal sign and comma-separated blocks")
    if len(set(selected)) != len(selected) or not set(selected).issubset(allowed):
        raise argparse.ArgumentTypeError("Use each named block at most once in a layout")
    return name, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="deit_small")
    parser.add_argument("--bit", type=int, choices=(5, 6), default=5)
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--rounding", choices=("round", "trunc_zero", "floor"), default="round")
    parser.add_argument("--split", choices=("rank", "test"), default="rank")
    parser.add_argument("--n", type=int)
    parser.add_argument("--offset", type=int, default=0, help="First image index within the chosen split")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--scope-study", action="store_true")
    parser.add_argument("--cascade-study", action="store_true",
                        help="Recalibrate each layer using inputs from quantized upstream layers")
    parser.add_argument("--activation-bit-study", action="store_true",
                        help="Compare raising selected activation groups or all weights from 5 to 6 bits")
    parser.add_argument("--compare-activation-bits", nargs="+", type=int, choices=(6, 7, 8), default=(),
                        help="Evaluate these activation widths while keeping weights at the baseline width")
    parser.add_argument("--mixed-activation-bits", nargs=2, type=int, choices=(5, 6, 7, 8), metavar=("LOWER", "HIGHER"),
                        help="Try every assignment of two activation widths to the early, middle and late regions")
    parser.add_argument("--mixed-block-ablation", action="store_true",
                        help="Lower one promoted middle or late block at a time from the higher activation width")
    parser.add_argument("--combined-range-study", action="store_true",
                        help="Combine separate CLS min-max with percentiles sampled only from patch activations")
    parser.add_argument("--mixed-layout", action="append", type=parse_layout, default=[],
                        help="Compare an explicit higher-bit layout such as middle=block4,block5")
    parser.add_argument("--combined-range-variants", nargs="+", default=(),
                        choices=("group_cls_minmax_all", "patch_group_percentile_all", "cls_minmax_patch_percentile_all",
                                 "cls_minmax_patch_percentile_middle_late", "cls_all_patch_percentile_middle_late"))
    parser.add_argument("--combined-range-start-block", type=int, choices=range(12),
                        help="Also test the combined calibration only from this transformer block onward")
    parser.add_argument("--combined-range-blocks", action="append", nargs="+", type=int,
                        choices=range(12), default=[],
                        help="Also test the combined calibration on exactly these blocks; repeat for multiple sets")
    parser.add_argument("--calibration-images", type=int)
    parser.add_argument("--group-study", action="store_true",
                        help="Compare shared min-max with separate CLS and patch ranges at the same bit width")
    parser.add_argument("--variants", nargs="+", choices=REGIONS, default=list(REGIONS))
    parser.add_argument("--out", type=Path, default=ROOT / "results/deit_token_causality/small_policy")
    args = parser.parse_args()
    if args.batch < 1 or not 50 < args.percentile < 100:
        parser.error("positive batch size and percentile strictly between 50 and 100 required")
    if args.activation_bit_study and args.bit != 5:
        parser.error("The activation bit study requires the five-bit baseline")
    if args.bit in args.compare_activation_bits or (args.activation_bit_study and 6 in args.compare_activation_bits):
        parser.error("Choose activation widths that are distinct from the existing comparison conditions")
    if args.mixed_activation_bits:
        lower, higher = args.mixed_activation_bits
        if lower >= higher or args.activation_bit_study or args.compare_activation_bits:
            parser.error("Choose increasing mixed activation widths without other activation-width comparisons")
    if args.mixed_block_ablation and not args.mixed_activation_bits:
        parser.error("The block ablation requires two mixed activation widths")
    if args.mixed_layout and (not args.mixed_activation_bits or args.mixed_block_ablation
                              or len(dict(args.mixed_layout)) != len(args.mixed_layout)):
        parser.error("Explicit layouts require mixed activation widths and distinct names")
    if (args.combined_range_variants or args.combined_range_start_block is not None
            or args.combined_range_blocks) and not args.combined_range_study:
        parser.error("Combined range selections require the combined range study")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rounding == "round":
        run(args)
    else:
        original = units_mod.fake_quant_weight, units_mod.fake_quant_act
        units_mod.fake_quant_weight, units_mod.fake_quant_act = quant_fns(args.rounding)
        try:
            run(args, units_mod.fake_quant_act)
        finally:
            units_mod.fake_quant_weight, units_mod.fake_quant_act = original


if __name__ == "__main__":
    main()
