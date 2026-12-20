"""Measure the PR #26 shared-range W5A5 baseline on paired test images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import imagenet_data as imagenet_data_mod
from .exp_deit_token_causality import checkpoint_input, load_vit_checkpoint, nmse
from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .quant.units import UnitQuantizer


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint("deit_tiny", device)
    quantizer = UnitQuantizer(model, units, bits=(5,))
    off, bits = [None] * len(units), [5] * len(units)
    calibration, _ = load_split("deit_tiny", "calib")
    images, labels = load_split("deit_tiny", "test")
    if not 0 <= args.offset < args.offset + args.n <= len(images):
        raise ValueError("Invalid ImageNet test interval")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    rows = []
    try:
        def batches():
            return (checkpoint_input(calibration[i:i + 256], device, "deit_tiny")
                    for i in range(0, len(calibration), 256))

        quantizer.calibrate(batches())
        for start in range(0, args.n, args.batch):
            end = min(args.n, start + args.batch)
            x = checkpoint_input(images[start:end], device, "deit_tiny")
            y = labels[start:end].to(device)
            indices = np.arange(args.offset + start, args.offset + end)
            quantizer.apply(off, off)
            reference = model(x)
            quantizer.apply(bits, bits)
            logits = model(x)
            rows.append(pd.DataFrame({
                "image_index": indices,
                "prediction": logits.argmax(1).cpu().numpy(),
                "correct": logits.argmax(1).eq(y).cpu().numpy(),
                "logit_nmse": nmse(reference, logits).cpu().numpy(),
            }))
            if start == 0 or end == args.n or (start // args.batch + 1) % 10 == 0:
                print(f"seed{args.calib_seed}: {end}/{args.n}", flush=True)
        frame = pd.concat(rows, ignore_index=True)
        frame.to_csv(args.out / "per_image.csv", index=False)
        (args.out / "summary.json").write_text(json.dumps({
            "accuracy_pct": float(100 * frame.correct.mean()),
            "logit_nmse": float(frame.logit_nmse.mean()),
        }, indent=2), encoding="utf-8")
        (args.out / "run.json").write_text(json.dumps({
            "model": "deit_tiny", "bit": 5, "calib_seed": args.calib_seed,
            "rounding": "round", "calibration": "tensor_minmax",
            "calibration_images": len(calibration), "calibration_batch": 256,
            "images": args.n, "image_offset": args.offset,
            "device": str(device), "seconds": time.perf_counter() - started,
        }, indent=2), encoding="utf-8")
    finally:
        quantizer.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--offset", type=int, default=9000)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
