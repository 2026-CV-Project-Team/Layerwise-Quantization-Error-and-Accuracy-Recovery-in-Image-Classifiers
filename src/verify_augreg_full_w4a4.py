"""Validate channel-41 CLS range repair inside the full AugReg W4A4 model.

This script is self-contained relative to main: the extra AugReg checkpoint
uses the existing DeiT unit definitions and preprocessed ImageNet arrays.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import timm
import torch

from .exp_deit_tokens import collect, ranges
from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .imagenet_models import deit_units
from .quant.units import UnitQuantizer

MODEL = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
CONDITIONS = ("shared", "cls41_late", "cls_all")


def to_model_input(images: torch.Tensor, device: torch.device, cfg: dict) -> torch.Tensor:
    x = images.to(device).float() / 255
    mean = x.new_tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = x.new_tensor(cfg["std"]).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.inference_mode()
def run_seed(seed: int, n_test: int, batch_size: int) -> list[dict]:
    set_calib_seed(seed)
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    units = deit_units(model)
    quantizer = UnitQuantizer(model, units)
    off = [None] * len(units)
    bits = [4] * len(units)
    calibration, _ = load_split("deit_tiny", "calib")
    test, labels = load_split("deit_tiny", "test")
    test, labels = test[:n_test], labels[:n_test]
    cfg = model.pretrained_cfg

    def calib_batches():
        for start in range(0, len(calibration), 256):
            yield to_model_input(calibration[start:start + 256], device, cfg)

    tensor_ranges = {"minmax": quantizer.calibrate(calib_batches())}
    stats = collect(model, units, calib_batches())
    shared = ranges("channel_minmax", stats, tensor_ranges)

    rows = []
    try:
        for condition in ("fp32",) + CONDITIONS:
            unit_ranges = []
            for index, (stat, whole) in enumerate(zip(stats, shared)):
                if condition in ("fp32", "shared") or stat["channel_cls"] is None:
                    unit_ranges.append(whole)
                    continue
                block = index - 1  # unit 0 is patch_embed
                if condition == "cls41_late" and block not in (7, 8, 9, 10):
                    unit_ranges.append(whole)
                    continue
                patch_and_cls = stat["channel"].expand(2, 1, 197, -1).clone()
                channels = [41] if condition == "cls41_late" else slice(None)
                patch_and_cls[:, :, 0, channels] = stat["channel_cls"][:, :, 0, channels]
                unit_ranges.append(patch_and_cls)
            quantizer.set_ranges(unit_ranges)
            quantizer.apply(off if condition == "fp32" else bits,
                            off if condition == "fp32" else bits)
            correct = 0
            for start in range(0, len(test), batch_size):
                logits = model(to_model_input(test[start:start + batch_size], device, cfg))
                correct += int((logits.argmax(1).cpu() == labels[start:start + batch_size]).sum())
            row = {"model": MODEL, "calib_seed": seed, "condition": condition,
                   "test_images": len(test), "correct": correct,
                   "top1_pct": 100 * correct / len(test)}
            rows.append(row)
            print(row, flush=True)
    finally:
        quantizer.remove()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n_test < 1 or args.n_test > 10_000 or args.batch_size < 1:
        parser.error("--n-test must be in 1..10000 and --batch-size positive")
    rows = []
    for seed in args.seeds:
        rows.extend(run_seed(seed, args.n_test, args.batch_size))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
