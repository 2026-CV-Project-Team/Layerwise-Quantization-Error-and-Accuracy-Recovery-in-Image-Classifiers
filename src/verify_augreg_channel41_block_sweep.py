"""Quantize channel 41 at one AugReg block at a time, before or after its outlier jump."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep
from .verify_augreg_channel41_propagation import make_hook


BLOCKS = tuple(range(6, 12))


@torch.inference_mode()
def run(args):
    calibration = pd.read_csv(args.ranges)
    calibration = calibration.loc[(calibration.seed == args.seed) & (calibration.bit == 4)]
    if set(calibration.block) != set(BLOCKS):
        raise ValueError("Missing block ranges")
    by_block = calibration.set_index("block")
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    images, labels = load_split("deit_tiny", "test")
    images, labels = images[:args.n], labels[:args.n]
    results, summary = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for block, mode in [(None, "baseline")] + [(b, m) for b in BLOCKS for m in ("shared4", "separate4")]:
        handle = None
        if block is not None:
            row = by_block.loc[block]
            ranges = {"shared_calibration_range": [row.shared_min, row.shared_max],
                      "cls_only_calibration_range": [row.cls_min, row.cls_max]}
            handle = model.blocks[block].register_forward_hook(make_hook(mode, ranges, device))
        chunks = []
        try:
            for start in range(0, len(images), args.batch):
                chunks.append(model(prep(images[start:start + args.batch], device, cfg)).float().cpu())
        finally:
            if handle is not None:
                handle.remove()
        logits = torch.cat(chunks)
        prediction = logits.argmax(1)
        correct = prediction.eq(labels)
        condition = mode if block is None else f"block{block}_{mode}"
        results.extend({"image_index": i, "condition": condition, "prediction": int(prediction[i]),
                        "correct": int(correct[i])} for i in range(len(images)))
        summary.append({"condition": condition, "block": block, "mode": mode,
                        "seed": args.seed, "test_images": len(images),
                        "top1_pct": float(correct.float().mean() * 100)})
        pd.DataFrame(results).to_csv(args.out / "per_image.csv", index=False)
        pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
        print(f"{condition}: {summary[-1]['top1_pct']:.2f}% "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", type=Path, default=Path("results/augreg_channel41_ranges_20261211.csv"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/augreg_channel41_block_sweep_20261211"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
