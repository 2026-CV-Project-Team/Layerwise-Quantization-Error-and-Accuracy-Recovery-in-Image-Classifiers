"""Ask whether AugReg's near-constant CLS channel 41 needs its offset or image variation."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .qualitative_augreg_outlier import BLOCK, CHANNEL, MODEL, collect, prep


CONDITIONS = ("baseline", "zero", "calibration_mean", "shuffled", "mean_minus_one", "mean_plus_one")


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    set_calib_seed(0)
    calibration, _ = load_split("deit_tiny", "calib")
    calibration_cls = collect(model, calibration, device, cfg)[:, 0]
    mean = float(calibration_cls.mean())
    images, labels = load_split("deit_tiny", "test")
    images, labels = images[:args.n], labels[:args.n]
    offset = [0]
    observed = []
    permuted = None
    baseline_logits = None
    records, summary = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    for mode in CONDITIONS:
        def hook(_module, _inputs, output):
            nonlocal permuted
            changed = output
            if mode == "baseline":
                observed.append(output[:, 0, CHANNEL].detach().float().cpu())
            else:
                changed = output.clone()
                if mode == "zero":
                    values = 0.0
                elif mode == "calibration_mean":
                    values = mean
                elif mode == "shuffled":
                    values = permuted[offset[0]:offset[0] + len(output)].to(output.device)
                elif mode == "mean_minus_one":
                    values = mean - 1
                elif mode == "mean_plus_one":
                    values = mean + 1
                changed[:, 0, CHANNEL] = values
            return changed

        handle = model.blocks[BLOCK].register_forward_hook(hook)
        outputs = []
        try:
            for start in range(0, len(images), args.batch):
                offset[0] = start
                outputs.append(model(prep(images[start:start + args.batch], device, cfg)).float().cpu())
        finally:
            handle.remove()
        logits = torch.cat(outputs)
        if mode == "baseline":
            baseline_logits = logits
            original = torch.cat(observed)
            permutation = torch.randperm(len(original), generator=torch.Generator().manual_seed(20261211))
            permuted = original[permutation]
        predictions = logits.argmax(1)
        correct = predictions.eq(labels)
        nmse = (logits - baseline_logits).square().sum(1) / baseline_logits.square().sum(1).clamp_min(1e-12)
        records.extend({"image_index": i, "condition": mode, "prediction": int(predictions[i]),
                        "correct": int(correct[i]), "logit_nmse": float(nmse[i])}
                       for i in range(len(images)))
        summary.append({"condition": mode, "test_images": len(images),
                        "top1_pct": float(correct.float().mean() * 100),
                        "mean_logit_nmse": float(nmse.mean()),
                        "prediction_agreement_pct": float(predictions.eq(baseline_logits.argmax(1)).float().mean()*100),
                        "calibration_cls_mean": mean,
                        "calibration_cls_std": float(np.std(calibration_cls)),
                        "test_cls_mean": float(original.mean()), "test_cls_std": float(original.std())})
        pd.DataFrame(records).to_csv(args.out / "per_image.csv", index=False)
        pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
        print(f"{mode}: top1={summary[-1]['top1_pct']:.2f}% "
              f"nmse={summary[-1]['mean_logit_nmse']:.6f} elapsed={time.perf_counter()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/augreg_cls41_constant_20261211"))
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1:
        parser.error("n and batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
