"""FP32 diagnostic: remove four corner outliers versus the small CLS value."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import timm

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep


CORNERS = (0, 13, 182, 195)
CENTERS = (90, 91, 104, 105)
CHANNEL = 41
BLOCK = 9


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def intervention(mode):
    def hook(_module, _inputs, output):
        if mode == "baseline":
            return output
        changed = output.clone()
        if mode in ("corner_replace", "center_replace"):
            patch = output[:, 1:, CHANNEL]
            noncorner = [i for i in range(196) if i not in CORNERS]
            typical = patch[:, noncorner].median(dim=1).values
            targets = CORNERS if mode == "corner_replace" else CENTERS
            changed[:, [1 + i for i in targets], CHANNEL] = typical[:, None]
        elif mode == "cls_zero":
            changed[:, 0, CHANNEL] = 0
        else:
            raise ValueError(mode)
        return changed
    return hook


@torch.inference_mode()
def run(args):
    device = pick_device()
    images, labels = load_split("deit_tiny", "test")
    images, labels = images[:args.n], labels[:args.n]
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    baseline_logits = None
    rows, summary = [], []
    for mode in ("baseline", "corner_replace", "center_replace", "cls_zero"):
        handle = model.blocks[BLOCK].register_forward_hook(intervention(mode))
        logits_all = []
        try:
            for start in range(0, len(images), 128):
                end = min(start + 128, len(images))
                logits_all.append(model(prep(images[start:end], device, cfg)).float().cpu())
        finally:
            handle.remove()
        logits = torch.cat(logits_all)
        if baseline_logits is None:
            baseline_logits = logits
        predictions = logits.argmax(1)
        correct = predictions.eq(labels)
        errors = (logits - baseline_logits).pow(2).sum(1) / baseline_logits.pow(2).sum(1).clamp(min=1e-12)
        rows.extend({"image_index": i, "policy": mode, "true_class": int(labels[i]),
                     "prediction": int(predictions[i]), "correct": int(correct[i]),
                     "logit_nmse_vs_baseline": float(errors[i])}
                    for i in range(len(images)))
        summary.append({"policy": mode, "test_images": len(images),
                        "top1_accuracy": float(correct.float().mean() * 100),
                        "prediction_agreement_with_baseline": float(predictions.eq(baseline_logits.argmax(1)).float().mean() * 100),
                        "mean_logit_nmse_vs_baseline": float(errors.mean())})
        write_csv(args.out / "per_image.csv", rows)
        write_csv(args.out / "summary.csv", summary)
        print(summary[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    run(args)


if __name__ == "__main__":
    main()
