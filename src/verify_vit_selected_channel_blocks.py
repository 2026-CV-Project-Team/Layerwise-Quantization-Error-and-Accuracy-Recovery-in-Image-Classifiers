"""Quantize one selected CLS channel at each ViT block with shared/own ranges."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


@torch.inference_mode()
def calibrate(model, images, device, cfg, channel, batch):
    rows = [[float("inf"), float("-inf"), float("inf"), float("-inf")]
            for _ in model.blocks]
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start:start + batch], device, cfg))
        for b, state in enumerate(states):
            values = state[:, :, channel]
            cls = values[:, 0]
            row = rows[b]
            row[0] = min(row[0], float(values.min()))
            row[1] = max(row[1], float(values.max()))
            row[2] = min(row[2], float(cls.min()))
            row[3] = max(row[3], float(cls.max()))
    return pd.DataFrame([{"block": b, "channel": channel,
                          "shared_min": row[0], "shared_max": row[1],
                          "cls_min": row[2], "cls_max": row[3]}
                         for b, row in enumerate(rows)])


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    if not 0 <= args.channel < model.num_features:
        raise ValueError("Invalid channel")
    blocks = sorted(set(args.blocks))
    if any(b < 0 or b >= len(model.blocks) for b in blocks):
        raise ValueError("Invalid block")
    cfg = model.pretrained_cfg
    args.out.mkdir(parents=True, exist_ok=True)
    calibration_path = args.out / "calibration_ranges.csv"
    if calibration_path.exists():
        ranges = pd.read_csv(calibration_path)
    else:
        set_calib_seed(args.calib_seed)
        calibration, _ = load_split("deit_tiny", "calib")
        ranges = calibrate(model, calibration, device, cfg, args.channel, args.batch)
        ranges.to_csv(calibration_path, index=False)
    if set(ranges.block) != set(range(len(model.blocks))) or set(ranges.channel) != {args.channel}:
        raise ValueError("Calibration table does not match model and channel")
    params = {}
    for row in ranges.itertuples():
        for name, bounds in (("shared4", (row.shared_min, row.shared_max)),
                             ("separate4", (row.cls_min, row.cls_max))):
            params[row.block, name] = act_qparams(
                torch.tensor(bounds[0], device=device), torch.tensor(bounds[1], device=device), 4)
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    stats = {(b, mode): {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0,
                         "nmse_sum": 0., "abs_error_sum": 0., "zero": 0}
             for b in blocks for mode in ("shared4", "separate4", "zero")}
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
        for block in blocks:
            state = states[block]
            original = state[:, 0, args.channel]
            for mode in ("shared4", "separate4", "zero"):
                changed = state.clone()
                quantized = (torch.zeros_like(original) if mode == "zero" else
                             fake_quant_act(original, *params[block, mode]))
                changed[:, 0, args.channel] = quantized
                logits = suffix(model, block, changed).float()
                pred = logits.argmax(1)
                ok = pred.eq(label)
                row = stats[block, mode]
                row["correct"] += int(ok.sum())
                row["c2w"] += int((base_ok & ~ok).sum())
                row["w2c"] += int((~base_ok & ok).sum())
                row["changed"] += int((pred != base_pred).sum())
                row["nmse_sum"] += float(((logits-baseline).square().sum(1)/denom).sum())
                row["abs_error_sum"] += float((quantized-original).abs().sum())
                row["zero"] += int(quantized.eq(0).sum())
        if end % args.progress_every == 0 or end == len(images):
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = []
    for (block, mode), row in stats.items():
        rows.append({"model": args.model, "block": block, "channel": args.channel,
                     "mode": mode, "images": len(images),
                     "baseline_top1_pct": 100*baseline_correct/len(images),
                     "top1_pct": 100*row["correct"]/len(images),
                     "drop_pp": 100*(baseline_correct-row["correct"])/len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     "mean_logit_nmse": row["nmse_sum"]/len(images),
                     "mean_cls_abs_error": row["abs_error_sum"]/len(images),
                     "cls_zero_pct": 100*row["zero"]/len(images)})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": args.model, "channel": args.channel,
        "blocks": blocks, "offset": args.offset, "n": args.n,
        "calibration_seed": args.calib_seed, "elapsed_seconds": time.perf_counter()-started},
        indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--channel", type=int, default=202)
    p.add_argument("--blocks", nargs="+", type=int, default=list(range(12)))
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/vit_small_augreg_cls202_blocks"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
