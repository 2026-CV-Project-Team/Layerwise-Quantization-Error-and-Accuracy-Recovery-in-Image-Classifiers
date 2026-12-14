"""Inject equal sized CLS-coordinate errors to separate scale from sensitivity."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    conditions = [(b, ch, shift) for b in args.blocks for ch in args.channels for shift in args.shifts]
    stats = {case: {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0,
                    "logit_nmse_sum": 0.0} for case in conditions}
    args.out.mkdir(parents=True, exist_ok=True)
    baseline_correct = 0
    started = time.perf_counter()
    for start in range(0, len(images), args.batch):
        end = min(start + args.batch, len(images))
        states, baseline = states_and_logits(model, prep(images[start:end], device, cfg))
        label = labels[start:end].to(device)
        base_pred = baseline.argmax(1)
        base_ok = base_pred.eq(label)
        baseline_correct += int(base_ok.sum())
        denom = baseline.square().sum(1).clamp_min(1e-12)
        for block in args.blocks:
            cases_at_block = [case for case in conditions if case[0] == block]
            state = states[block]
            for j in range(0, len(cases_at_block), args.group):
                group = cases_at_block[j:j + args.group]
                changed = state.unsqueeze(0).expand(len(group), -1, -1, -1).clone()
                for k, (_, channel, shift) in enumerate(group):
                    changed[k, :, 0, channel] += shift
                logits = suffix(model, block, changed.flatten(0, 1)).float().reshape(
                    len(group), end - start, -1)
                prediction = logits.argmax(2)
                correct = prediction.eq(label.unsqueeze(0))
                nmse = (logits - baseline).square().sum(2) / denom.unsqueeze(0)
                for k, case in enumerate(group):
                    row = stats[case]
                    row["correct"] += int(correct[k].sum())
                    row["c2w"] += int((base_ok & ~correct[k]).sum())
                    row["w2c"] += int((~base_ok & correct[k]).sum())
                    row["changed"] += int((prediction[k] != base_pred).sum())
                    row["logit_nmse_sum"] += float(nmse[k].sum())
        if end % args.progress_every == 0 or end == len(images):
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = []
    for (block, channel, shift), row in stats.items():
        rows.append({"block": block, "channel": channel, "shift": shift,
                     "images": len(images), "baseline_top1_pct": 100*baseline_correct/len(images),
                     "top1_pct": 100*row["correct"]/len(images),
                     "drop_pp": 100*(baseline_correct-row["correct"])/len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     "mean_logit_nmse": row["logit_nmse_sum"]/len(images)})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": MODEL, "offset": args.offset,
        "n": args.n, "blocks": args.blocks, "channels": args.channels, "shifts": args.shifts,
        "intervention": "Add fixed signed shift to one CLS coordinate; all else FP32",
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blocks", nargs="+", type=int, default=[7, 8, 9, 10, 11])
    p.add_argument("--channels", nargs="+", type=int, default=[41, 34, 39, 52, 77, 173])
    p.add_argument("--shifts", nargs="+", type=float, default=[1, 10])
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/augreg_equal_cls_error"))
    args = p.parse_args()
    if not args.blocks or not args.channels or not args.shifts:
        p.error("Blocks, channels, and shifts cannot be empty")
    run(args)


if __name__ == "__main__":
    main()
