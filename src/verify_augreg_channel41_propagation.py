"""Propagate isolated block-9 channel-41 quantization through FP32 AugReg.

All other activations and weights stay FP32. Calibration ranges are taken from
the independent 2,048-image diagnostic; evaluation uses ImageNet test images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import BLOCK, CHANNEL, MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act


CONDITIONS = (
    "baseline", "shared4", "separate4", "cls_shared4", "patch_shared4",
    "cls_separate4", "shared6", "separate6",
)


def make_hook(condition: str, ranges: dict, device: torch.device):
    if condition == "baseline":
        return lambda _module, _inputs, output: output
    bits = int(condition[-1])
    shared = tuple(ranges["shared_calibration_range"])
    own_cls = tuple(ranges["cls_only_calibration_range"])

    def params(bounds):
        return act_qparams(torch.tensor(bounds[0], device=device),
                           torch.tensor(bounds[1], device=device), bits)

    q_shared, q_cls = params(shared), params(own_cls)

    def hook(_module, _inputs, output):
        changed = output.clone()
        if condition in ("shared4", "shared6"):
            changed[:, :, CHANNEL] = fake_quant_act(output[:, :, CHANNEL], *q_shared)
        elif condition in ("separate4", "separate6"):
            changed[:, 0, CHANNEL] = fake_quant_act(output[:, 0, CHANNEL], *q_cls)
            changed[:, 1:, CHANNEL] = fake_quant_act(output[:, 1:, CHANNEL], *q_shared)
        elif condition == "cls_shared4":
            changed[:, 0, CHANNEL] = fake_quant_act(output[:, 0, CHANNEL], *q_shared)
        elif condition == "patch_shared4":
            changed[:, 1:, CHANNEL] = fake_quant_act(output[:, 1:, CHANNEL], *q_shared)
        elif condition == "cls_separate4":
            changed[:, 0, CHANNEL] = fake_quant_act(output[:, 0, CHANNEL], *q_cls)
        else:
            raise ValueError(condition)
        return changed

    return hook


@torch.inference_mode()
def run(args):
    if args.ranges.suffix.lower() == ".csv":
        rows = pd.read_csv(args.ranges)
        selected = rows.loc[(rows.seed == args.seed) & (rows.block == BLOCK) & (rows.bit == 4)]
        if len(selected) != 1:
            raise ValueError("Expected exactly one calibration row")
        selected = selected.iloc[0]
        ranges = {"model": MODEL, "block": BLOCK, "channel": CHANNEL,
                  "calibration_images": int(selected.calibration_images),
                  "shared_calibration_range": [selected.shared_min, selected.shared_max],
                  "cls_only_calibration_range": [selected.cls_min, selected.cls_max]}
    else:
        ranges = json.loads(args.ranges.read_text(encoding="utf-8"))
    assert ranges["model"] == MODEL and ranges["block"] == BLOCK
    assert ranges["channel"] == CHANNEL and ranges["calibration_images"] == 2048
    device = pick_device()
    images, labels = load_split("deit_tiny", "test")
    images, labels = images[:args.n], labels[:args.n]
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    baseline_logits = None
    started = time.perf_counter()
    for condition in args.conditions:
        hook = model.blocks[BLOCK].register_forward_hook(make_hook(condition, ranges, device))
        chunks = []
        try:
            for start in range(0, len(images), args.batch):
                logits = model(prep(images[start:start + args.batch], device, cfg))
                chunks.append(logits.float().cpu())
            logits = torch.cat(chunks)
        finally:
            hook.remove()
        if condition == "baseline":
            baseline_logits = logits
        prediction = logits.argmax(1)
        correct = prediction.eq(labels)
        error = (logits - baseline_logits).square().sum(1) / baseline_logits.square().sum(1).clamp_min(1e-12)
        records.extend({"image_index": i, "condition": condition, "label": int(labels[i]),
                        "prediction": int(prediction[i]), "correct": int(correct[i]),
                        "logit_nmse": float(error[i])} for i in range(len(images)))
        table = pd.DataFrame(records)
        table.to_csv(args.out / "per_image.csv", index=False)
        summary = table.groupby("condition", sort=False).agg(
            images=("correct", "size"), top1_pct=("correct", lambda col: col.mean() * 100),
            mean_logit_nmse=("logit_nmse", "mean")).reset_index()
        summary.to_csv(args.out / "summary.csv", index=False)
        print(f"{condition}: top1={float(correct.float().mean()*100):.2f}% "
              f"nmse={float(error.mean()):.6f} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    (args.out / "run.json").write_text(json.dumps({
        "model": MODEL, "block": BLOCK, "channel": CHANNEL,
        "test_images": len(images), "calibration_source": str(args.ranges),
        "calibration_seed": args.seed,
        "conditions": args.conditions, "all_other_values_fp32": True,
        "elapsed_seconds": time.perf_counter() - started,
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", type=Path, default=Path("results/augreg_outlier_20261211/summary.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/augreg_channel41_propagation_20261211"))
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1 or args.conditions[0] != "baseline":
        parser.error("Use positive n/batch, and baseline as the first condition")
    run(args)


if __name__ == "__main__":
    main()
