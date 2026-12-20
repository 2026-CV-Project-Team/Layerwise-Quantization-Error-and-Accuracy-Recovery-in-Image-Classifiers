"""Measure propagation and local activation rounding in fully quantized DeiT-Small."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import pandas as pd
import timm
import torch

from .exp_imagenet import ROOT, pick_device
from .imagenet_data import load_split, set_calib_seed, to_input
from .imagenet_models import deit_units
from .quant.units import UnitQuantizer


VARIANTS = {
    "weights5_only": (5, None),
    "weights5_acts6": (5, 6),
    "weights5_acts7": (5, 7),
    "weights5_acts8": (5, 8),
    "acts6_only": (None, 6),
}


def squared_norm(value):
    return value.float().flatten(1).square().sum(dim=1)


@torch.inference_mode()
def run(args):
    start_time = time.perf_counter()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model = timm.create_model("deit_small_patch16_224", pretrained=True).eval().to(device)
    units = deit_units(model)
    q = UnitQuantizer(model, units, bits=(5, 6, 7, 8))
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Requested test interval is outside the available split")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    off = [None] * len(units)
    trace_rows, prediction_rows = [], []
    raw = {}

    def capture_input_to_quantizer(name):
        def capture(_module, _inputs, output):
            raw[name] = output
        return capture

    try:
        print(f"calibrating {len(calibration)} images with seed {args.calib_seed}", flush=True)
        q.calibrate(to_input(calibration[i:i + args.batch], device)
                    for i in range(0, len(calibration), args.batch))
        with ExitStack() as hooks:
            for unit in units:
                if unit.quant_act:
                    handle = unit.out.register_forward_hook(capture_input_to_quantizer(unit.name), prepend=True)
                    hooks.callback(handle.remove)
            for start in range(0, args.n, args.batch):
                end = min(args.n, start + args.batch)
                batch = to_input(images[start:end], device)
                y = labels[start:end].to(device)
                index = range(args.offset + start, args.offset + end)
                q.apply(off, off)
                raw.clear()
                reference_logits = model(batch)
                reference = raw.copy()
                reference_prediction = reference_logits.argmax(dim=1)
                for condition, (weight_bit, activation_bit) in VARIANTS.items():
                    q.apply([weight_bit] * len(units), [activation_bit] * len(units))
                    raw.clear()
                    q.capture = []
                    logits = model(batch)
                    predictions = logits.argmax(dim=1)
                    scores_nmse = squared_norm(logits - reference_logits) / squared_norm(reference_logits).clamp_min(1e-12)
                    prediction_rows.append(pd.DataFrame({
                        "condition": condition, "image_index": index, "correct": predictions.eq(y).cpu().numpy(),
                        "reference_correct": reference_prediction.eq(y).cpu().numpy(),
                        "logit_nmse": scores_nmse.cpu().numpy(),
                    }))
                    for unit, output in zip(units, q.capture):
                        if not unit.quant_act:
                            continue
                        clean, before = reference[unit.name], raw[unit.name]
                        groups = (("patch", slice(None)),) if unit.name == "patch_embed" else (
                            ("cls", slice(0, 1)), ("patch", slice(1, None))
                        )
                        for group, token_slice in groups:
                            fp = clean[:, token_slice]
                            pre, post = before[:, token_slice], output[:, token_slice]
                            denominator = squared_norm(fp).clamp_min(1e-12)
                            trace_rows.append(pd.DataFrame({
                                "condition": condition, "unit": unit.name, "tokens": group, "image_index": index,
                                "pre_quant_nmse": (squared_norm(pre - fp) / denominator).cpu().numpy(),
                                "local_quant_nmse": (squared_norm(post - pre) / denominator).cpu().numpy(),
                                "post_quant_nmse": (squared_norm(post - fp) / denominator).cpu().numpy(),
                                "post_zero_fraction": post.eq(0).float().flatten(1).mean(dim=1).cpu().numpy(),
                            }))
                    q.capture = None
                if start == 0 or (start // args.batch + 1) % 5 == 0 or end == args.n:
                    print(f"test {end}/{args.n}, {time.perf_counter() - start_time:.0f}s", flush=True)
        trace = pd.concat(trace_rows, ignore_index=True)
        trace.to_csv(args.out / "activation_trace_per_image.csv", index=False)
        trace.drop(columns="image_index").groupby(["condition", "unit", "tokens"], sort=False).mean().reset_index().to_csv(
            args.out / "activation_trace_summary.csv", index=False
        )
        predictions = pd.concat(prediction_rows, ignore_index=True)
        predictions.to_csv(args.out / "activation_trace_predictions.csv", index=False)
        print(predictions.groupby("condition")[["correct", "reference_correct", "logit_nmse"]].mean().to_string())
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_small", "calib_seed": args.calib_seed, "images": args.n, "image_offset": args.offset,
            "split": "test", "variants": VARIANTS, "seconds": time.perf_counter() - start_time,
        }, indent=2), encoding="utf-8")
    finally:
        q.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "deit_token_causality" / "activation_trajectory")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
