"""Cross four CLS channels with all 12 AugReg transformer block positions.

For each (block, channel), change only the CLS scalar after that block. All
weights, patches, and other CLS coordinates remain FP32. The two interventions
are shared-range A4 fake quantization and exact replacement with zero.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .qualitative_augreg_outlier import MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act


CHANNELS = (41, 34, 39, 52)


@torch.inference_mode()
def states_and_logits(model, image_batch):
    x = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(image_batch))))
    states = []
    for block in model.blocks:
        x = block(x)
        states.append(x)
    return states, model.forward_head(model.norm(x))


@torch.inference_mode()
def suffix(model, block_index, x):
    for block in model.blocks[block_index + 1 :]:
        x = block(x)
    return model.forward_head(model.norm(x))


@torch.inference_mode()
def calibrate(model, images, device, cfg, batch):
    blocks, channels = len(model.blocks), len(CHANNELS)
    lo = torch.full((blocks, channels), float("inf"), device=device)
    hi = torch.full((blocks, channels), -float("inf"), device=device)
    cls_lo, cls_hi = lo.clone(), hi.clone()
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start : start + batch], device, cfg))
        for b, state in enumerate(states):
            selected = state[:, :, CHANNELS]
            lo[b] = torch.minimum(lo[b], selected.amin(dim=(0, 1)))
            hi[b] = torch.maximum(hi[b], selected.amax(dim=(0, 1)))
            cls_lo[b] = torch.minimum(cls_lo[b], selected[:, 0].amin(dim=0))
            cls_hi[b] = torch.maximum(cls_hi[b], selected[:, 0].amax(dim=0))
    return lo, hi, cls_lo, cls_hi


def empty_stats():
    return {"correct": 0, "c2w": 0, "w2c": 0, "prediction_changed": 0,
            "logit_nmse_sum": 0.0, "cls_abs_error_sum": 0.0, "cls_zero": 0}


@torch.inference_mode()
def evaluate(model, images, labels, ranges, device, cfg, batch, modes, split, output):
    n = len(images)
    block_count = len(model.blocks)
    channel_count = len(CHANNELS)
    lo, hi, cls_lo, cls_hi = ranges
    scale, zero, qmax = act_qparams(lo, hi, 4)
    stats = {(b, mode, ch): empty_stats() for b in range(block_count)
             for mode in modes for ch in CHANNELS}
    baseline_correct = 0
    max_repeated_diff = 0.0
    repeated_prediction_changes = 0
    started = time.perf_counter()
    for start in range(0, n, batch):
        end = min(start + batch, n)
        count = end - start
        x = prep(images[start:end], device, cfg)
        states, baseline = states_and_logits(model, x)
        y = labels[start:end].to(device)
        base_pred = baseline.argmax(dim=1)
        base_ok = base_pred.eq(y)
        baseline_correct += int(base_ok.sum())
        if start == 0:
            reference = model(x)
            if not torch.allclose(reference, baseline, atol=1e-4, rtol=1e-5):
                raise AssertionError("Manual forward does not reproduce timm forward")
        denominator = baseline.square().sum(dim=1).clamp_min(1e-12)
        for b, state in enumerate(states):
            original = state[:, 0, CHANNELS].T.contiguous()
            if start == 0:
                repeat = state.unsqueeze(0).expand(channel_count, -1, -1, -1)
                repeat_logits = suffix(model, b, repeat.reshape(channel_count * count, *state.shape[1:]))
                repeated = baseline.unsqueeze(0).expand(channel_count, -1, -1).reshape_as(repeat_logits)
                max_repeated_diff = max(max_repeated_diff,
                                        float((repeat_logits - repeated).abs().max()))
                repeated_prediction_changes += int((repeat_logits.argmax(1) != repeated.argmax(1)).sum())
            for mode in modes:
                if mode == "shared4":
                    changed = fake_quant_act(original, scale[b, :, None], zero[b, :, None], qmax)
                elif mode == "zero":
                    changed = torch.zeros_like(original)
                else:
                    raise ValueError(mode)
                cases = state.unsqueeze(0).expand(channel_count, -1, -1, -1).clone()
                for j, ch in enumerate(CHANNELS):
                    cases[j, :, 0, ch] = changed[j]
                logits = suffix(model, b, cases.flatten(0, 1)).float().reshape(channel_count, count, -1)
                predictions = logits.argmax(dim=2)
                correct = predictions.eq(y.unsqueeze(0))
                logit_nmse = (logits - baseline).square().sum(dim=2) / denominator.unsqueeze(0)
                for j, ch in enumerate(CHANNELS):
                    target = stats[b, mode, ch]
                    target["correct"] += int(correct[j].sum())
                    target["c2w"] += int((base_ok & ~correct[j]).sum())
                    target["w2c"] += int((~base_ok & correct[j]).sum())
                    target["prediction_changed"] += int((predictions[j] != base_pred).sum())
                    target["logit_nmse_sum"] += float(logit_nmse[j].sum())
                    target["cls_abs_error_sum"] += float((changed[j] - original[j]).abs().sum())
                    target["cls_zero"] += int(changed[j].eq(0).sum())
        if end % 100 == 0 or end == n:
            print(f"{split} {end}/{n}, elapsed={time.perf_counter()-started:.1f}s", flush=True)

    if repeated_prediction_changes:
        raise AssertionError(f"Unmodified expanded batch changed {repeated_prediction_changes} predictions")
    rows = []
    base_acc = 100 * baseline_correct / n
    for (b, mode, ch), s in stats.items():
        accuracy = 100 * s["correct"] / n
        j = CHANNELS.index(ch)
        rows.append({"split": split, "block": b, "channel": ch, "mode": mode,
                     "images": n, "baseline_top1_pct": base_acc,
                     "changed_top1_pct": accuracy, "drop_pp": base_acc - accuracy,
                     "correct_to_wrong": s["c2w"], "wrong_to_correct": s["w2c"],
                     "prediction_changed": s["prediction_changed"],
                     "mean_logit_nmse": s["logit_nmse_sum"] / n,
                     "mean_cls_abs_error": s["cls_abs_error_sum"] / n,
                     "cls_zero_pct": 100 * s["cls_zero"] / n,
                     "shared_min": float(lo[b, j]), "shared_max": float(hi[b, j]),
                     "cls_min": float(cls_lo[b, j]), "cls_max": float(cls_hi[b, j])})
    pd.DataFrame(rows).to_csv(output / f"{split}_summary.csv", index=False)
    return {"split": split, "images": n, "baseline_top1_pct": base_acc,
            "max_repeated_logit_difference": max_repeated_diff,
            "unmodified_prediction_changes": repeated_prediction_changes,
            "elapsed_seconds": time.perf_counter() - started}


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    set_calib_seed(args.calib_seed)
    calibration, _ = load_split("deit_tiny", "calib")
    args.out.mkdir(parents=True, exist_ok=True)
    ranges = calibrate(model, calibration, device, cfg, args.batch)
    lo, hi, cls_lo, cls_hi = ranges
    pd.DataFrame([{"block": b, "channel": ch,
                   "shared_min": float(lo[b, j]), "shared_max": float(hi[b, j]),
                   "cls_min": float(cls_lo[b, j]), "cls_max": float(cls_hi[b, j])}
                  for b in range(len(model.blocks)) for j, ch in enumerate(CHANNELS)]).to_csv(
                      args.out / "calibration_ranges.csv", index=False)
    metadata = {"model": MODEL, "channels": CHANNELS, "blocks": len(model.blocks),
                "calibration_seed": args.calib_seed, "calibration_images": len(calibration),
                "modes": args.modes, "other_values_fp32": True, "splits": []}
    for split in args.splits:
        images, labels = load_split("deit_tiny", split)
        n = args.n_rank if split == "rank" else args.n_test
        if n > len(images):
            raise ValueError(f"{split} contains only {len(images)} images")
        result = evaluate(model, images[:n], labels[:n], ranges, device, cfg,
                          args.batch, args.modes, split, args.out)
        metadata["splits"].append(result)
        (args.out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--splits", nargs="+", choices=("rank", "test"), default=("rank", "test"))
    p.add_argument("--n-rank", type=int, default=5000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--modes", nargs="+", choices=("shared4", "zero"), default=("shared4", "zero"))
    p.add_argument("--out", type=Path, default=Path("results/augreg_cls_block_channel_grid"))
    args = p.parse_args()
    if args.n_rank < 1 or args.n_test < 1 or args.batch < 1:
        p.error("Image counts and batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
