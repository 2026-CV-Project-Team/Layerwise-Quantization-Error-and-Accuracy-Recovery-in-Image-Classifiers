"""Screen every CLS channel at each selected ViT transformer block.

The only intervention is shared-range 4-bit fake quantization of one CLS scalar
after one block. Other activations and all weights stay FP32. A small rank set
screens all channels; chosen channels are checked on separate test images.
Progress snapshots allow a long CPU run to resume after interruption.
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
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


METRICS = ("correct", "c2w", "w2c", "prediction_changed", "logit_nmse_sum",
           "cls_abs_error_sum", "cls_zero")


@torch.inference_mode()
def calibrate(model, images, device, cfg, batch):
    blocks, channels = len(model.blocks), model.num_features
    lo = torch.full((blocks, channels), float("inf"), device=device)
    hi = torch.full((blocks, channels), -float("inf"), device=device)
    cls_lo, cls_hi = lo.clone(), hi.clone()
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start:start + batch], device, cfg))
        for b, state in enumerate(states):
            lo[b] = torch.minimum(lo[b], state.amin(dim=(0, 1)))
            hi[b] = torch.maximum(hi[b], state.amax(dim=(0, 1)))
            cls_lo[b] = torch.minimum(cls_lo[b], state[:, 0].amin(dim=0))
            cls_hi[b] = torch.maximum(cls_hi[b], state[:, 0].amax(dim=0))
    return lo, hi, cls_lo, cls_hi


def ranges_table(ranges):
    lo, hi, cls_lo, cls_hi = ranges
    return pd.DataFrame([{"block": b, "channel": ch,
                          "shared_min": float(lo[b, ch]), "shared_max": float(hi[b, ch]),
                          "cls_min": float(cls_lo[b, ch]), "cls_max": float(cls_hi[b, ch])}
                         for b in range(lo.shape[0]) for ch in range(lo.shape[1])])


def load_ranges(path, blocks, channels, device):
    table = pd.read_csv(path)
    expected = {(b, ch) for b in range(blocks) for ch in range(channels)}
    if set(zip(table.block, table.channel)) != expected:
        raise ValueError("Incomplete calibration range table")
    table = table.sort_values(["block", "channel"])
    return tuple(torch.tensor(table[column].to_numpy().reshape(blocks, channels),
                              device=device, dtype=torch.float32)
                 for column in ("shared_min", "shared_max", "cls_min", "cls_max"))


def empty_stats(blocks, channels):
    return {key: np.zeros((blocks, channels), dtype=np.float64) for key in METRICS}


def save_progress(path, split, n, processed, base_correct, stats, validation_max):
    record = {"split": split, "n": n, "processed": processed,
              "baseline_correct": base_correct, "validation_max": validation_max,
              "stats": {key: value.tolist() for key, value in stats.items()}}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    temporary.replace(path)


def read_progress(path, split, n, blocks, channels):
    if not path.exists():
        return 0, 0, empty_stats(blocks, channels), 0.0
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["split"] != split or record["n"] != n:
        raise ValueError("Progress snapshot belongs to a different run")
    stats = {key: np.asarray(record["stats"][key], dtype=np.float64) for key in METRICS}
    if any(value.shape != (blocks, channels) for value in stats.values()):
        raise ValueError("Progress snapshot shape mismatch")
    return record["processed"], record["baseline_correct"], stats, record["validation_max"]


def write_summary(path, split, n, base_correct, stats, ranges, channels_by_block):
    lo, hi, cls_lo, cls_hi = ranges
    rows = []
    base_acc = 100 * base_correct / n
    for b, channels in channels_by_block.items():
        for ch in channels:
            accuracy = 100 * stats["correct"][b, ch] / n
            rows.append({"split": split, "block": b, "channel": ch, "images": n,
                         "baseline_top1_pct": base_acc, "quant_top1_pct": accuracy,
                         "drop_pp": base_acc - accuracy,
                         "correct_to_wrong": int(stats["c2w"][b, ch]),
                         "wrong_to_correct": int(stats["w2c"][b, ch]),
                         "prediction_changed": int(stats["prediction_changed"][b, ch]),
                         "mean_logit_nmse": stats["logit_nmse_sum"][b, ch] / n,
                         "mean_cls_abs_error": stats["cls_abs_error_sum"][b, ch] / n,
                         "cls_zero_pct": 100 * stats["cls_zero"][b, ch] / n,
                         "shared_min": float(lo[b, ch]), "shared_max": float(hi[b, ch]),
                         "cls_min": float(cls_lo[b, ch]), "cls_max": float(cls_hi[b, ch])})
    pd.DataFrame(rows).to_csv(path, index=False)


@torch.inference_mode()
def evaluate(model, images, labels, ranges, channels_by_block, device, cfg, args, split):
    n, blocks, width = len(images), len(model.blocks), model.num_features
    progress = args.out / f"{split}_progress.json"
    processed, base_correct, stats, validation_max = read_progress(progress, split, n, blocks, width)
    if processed == n:
        print(f"{split}: already complete", flush=True)
        summary = args.out / f"{split}_summary.csv"
        if not summary.exists():
            write_summary(summary, split, n, base_correct, stats, ranges, channels_by_block)
        return
    lo, hi, _, _ = ranges
    scale, zero, qmax = act_qparams(lo, hi, 4)
    started = time.perf_counter()
    for start in range(processed, n, args.batch):
        end = min(start + args.batch, n)
        count = end - start
        x = prep(images[start:end], device, cfg)
        states, baseline = states_and_logits(model, x)
        label = labels[start:end].to(device)
        base_pred = baseline.argmax(1)
        base_ok = base_pred.eq(label)
        base_correct += int(base_ok.sum())
        if start == 0:
            reference = model(x)
            validation_max = max(validation_max, float((reference - baseline).abs().max()))
            if not torch.equal(reference.argmax(1), base_pred) or validation_max > 1e-4:
                raise AssertionError("Split forward differs from original model")
        denominator = baseline.square().sum(1).clamp_min(1e-12)
        for b, channels in channels_by_block.items():
            state = states[b]
            for group_start in range(0, len(channels), args.group):
                chosen = channels[group_start:group_start + args.group]
                ch = torch.as_tensor(chosen, device=device)
                original = state[:, 0, ch].T.contiguous()
                quantized = fake_quant_act(original, scale[b, ch, None], zero[b, ch, None], qmax)
                cases = state.unsqueeze(0).expand(len(chosen), -1, -1, -1).clone()
                for j, channel in enumerate(chosen):
                    cases[j, :, 0, channel] = quantized[j]
                logits = suffix(model, b, cases.flatten(0, 1)).float().reshape(len(chosen), count, -1)
                predictions = logits.argmax(2)
                correct = predictions.eq(label.unsqueeze(0))
                logit_nmse = (logits - baseline).square().sum(2) / denominator.unsqueeze(0)
                for j, channel in enumerate(chosen):
                    stats["correct"][b, channel] += int(correct[j].sum())
                    stats["c2w"][b, channel] += int((base_ok & ~correct[j]).sum())
                    stats["w2c"][b, channel] += int((~base_ok & correct[j]).sum())
                    stats["prediction_changed"][b, channel] += int((predictions[j] != base_pred).sum())
                    stats["logit_nmse_sum"][b, channel] += float(logit_nmse[j].sum())
                    stats["cls_abs_error_sum"][b, channel] += float((quantized[j]-original[j]).abs().sum())
                    stats["cls_zero"][b, channel] += int(quantized[j].eq(0).sum())
        if end // args.progress_every > start // args.progress_every or end == n:
            save_progress(progress, split, n, end, base_correct, stats, validation_max)
            print(f"{split} {end}/{n}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    write_summary(args.out / f"{split}_summary.csv", split, n, base_correct, stats,
                  ranges, channels_by_block)


def select_channels(rank, blocks, top, anchor_channel):
    selected = {}
    for b in blocks:
        subset = rank.loc[rank.block == b].sort_values(
            ["drop_pp", "prediction_changed"], ascending=False)
        anchor = [] if anchor_channel is None else [anchor_channel]
        selected[b] = list(dict.fromkeys(subset.head(top).channel.astype(int).tolist() + anchor))
    return selected


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    args.out.mkdir(parents=True, exist_ok=True)
    range_path = args.ranges or args.out / "calibration_ranges.csv"
    if args.ranges is not None and not range_path.exists():
        raise FileNotFoundError(range_path)
    if range_path.exists():
        ranges = load_ranges(range_path, len(model.blocks), model.num_features, device)
    else:
        set_calib_seed(args.calib_seed)
        calibration, _ = load_split("deit_tiny", "calib")
        ranges = calibrate(model, calibration, device, cfg, args.batch)
        ranges_table(ranges).to_csv(range_path, index=False)
        print(f"calibrated {len(calibration)} images", flush=True)
    blocks = sorted(set(args.blocks))
    if any(b < 0 or b >= len(model.blocks) for b in blocks):
        raise ValueError("Invalid block index")
    rank_images, rank_labels = load_split("deit_tiny", "rank")
    screen_channels = (list(range(model.num_features)) if args.screen_channels is None
                       else sorted(set(args.screen_channels)))
    if any(channel < 0 or channel >= model.num_features for channel in screen_channels):
        raise ValueError("Invalid screen channel")
    all_channels = {b: screen_channels for b in blocks}
    evaluate(model, rank_images[:args.screen_n], rank_labels[:args.screen_n],
             ranges, all_channels, device, cfg, args, "rank")
    rank = pd.read_csv(args.out / "rank_summary.csv")
    if args.anchor_channel is not None and not 0 <= args.anchor_channel < model.num_features:
        raise ValueError("Invalid anchor channel")
    selected = select_channels(rank, blocks, args.top, args.anchor_channel)
    (args.out / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print("selected", selected, flush=True)
    if args.test_n:
        test_images, test_labels = load_split("deit_tiny", "test")
        evaluate(model, test_images[:args.test_n], test_labels[:args.test_n],
                 ranges, selected, device, cfg, args, "test")
    (args.out / "run.json").write_text(json.dumps({
        "model": args.model, "blocks": blocks, "screen_n": args.screen_n,
        "ranges": str(range_path), "screen_channels": screen_channels,
        "test_n": args.test_n, "calibration_seed": args.calib_seed,
        "bits": 4, "top_per_block": args.top,
        "anchor_channel": args.anchor_channel,
        "intervention": "one CLS channel per block, shared-range A4, other values FP32",
    }, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--ranges", type=Path,
                   help="Existing per-channel calibration table")
    p.add_argument("--blocks", nargs="+", type=int, default=list(range(12)))
    p.add_argument("--screen-channels", nargs="+", type=int,
                   help="Only screen these channels in each selected block")
    p.add_argument("--screen-n", type=int, default=500)
    p.add_argument("--test-n", type=int, default=10000)
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--anchor-channel", type=int, default=41)
    p.add_argument("--no-anchor", action="store_const", const=None, dest="anchor_channel")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--progress-every", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("results/augreg_all_cls_channels_by_block"))
    args = p.parse_args()
    if min(args.screen_n, args.batch, args.group, args.top, args.progress_every) < 1:
        p.error("Counts and sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()
