"""Screen all block-9 CLS channels under isolated shared-range A4 quantization.

Calibration uses train images, channel selection uses rank images, and selected
channels are confirmed on test images. All other model values remain FP32.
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
from .imagenet_data import load_split
from .qualitative_augreg_outlier import BLOCK, MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act


@torch.inference_mode()
def prefix(model, x):
    x = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))
    for block in model.blocks[: BLOCK + 1]:
        x = block(x)
    return x


@torch.inference_mode()
def suffix(model, x):
    for block in model.blocks[BLOCK + 1 :]:
        x = block(x)
    return model.forward_head(model.norm(x))


@torch.inference_mode()
def calibrate(model, images, device, cfg, batch):
    width = model.num_features
    lo = torch.full((width,), float("inf"), device=device)
    hi = torch.full((width,), -float("inf"), device=device)
    cls_lo, cls_hi = lo.clone(), hi.clone()
    for start in range(0, len(images), batch):
        states = prefix(model, prep(images[start : start + batch], device, cfg))
        lo = torch.minimum(lo, states.amin(dim=(0, 1)))
        hi = torch.maximum(hi, states.amax(dim=(0, 1)))
        cls_lo = torch.minimum(cls_lo, states[:, 0].amin(dim=0))
        cls_hi = torch.maximum(cls_hi, states[:, 0].amax(dim=0))
    return (lo.cpu(), hi.cpu(), cls_lo.cpu(), cls_hi.cpu())


@torch.inference_mode()
def cache_split(model, split, n, device, cfg, batch, output):
    images, labels = load_split("deit_tiny", split)
    if n > len(images):
        raise ValueError(f"{split} has only {len(images)} images")
    images, labels = images[:n], labels[:n]
    output.mkdir(parents=True, exist_ok=True)
    shape = (n, model.patch_embed.num_patches + model.num_prefix_tokens, model.num_features)
    states = np.lib.format.open_memmap(output / f"{split}_block{BLOCK}.npy", mode="w+", dtype=np.float32, shape=shape)
    baseline = np.empty((n, model.num_classes), dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, n, batch):
        end = min(start + batch, n)
        z = prefix(model, prep(images[start:end], device, cfg))
        states[start:end] = z.cpu().numpy()
        baseline[start:end] = suffix(model, z).float().cpu().numpy()
        if end % 500 == 0 or end == n:
            print(f"{split} prefix {end}/{n}, {time.perf_counter()-started:.1f}s", flush=True)
    states.flush()
    np.save(output / f"{split}_baseline_logits.npy", baseline)
    np.save(output / f"{split}_labels.npy", labels.numpy())
    return states, baseline, labels.numpy()


@torch.inference_mode()
def sweep(model, states, baseline, labels, channels, ranges, device, batch, group, split,
          mode="shared4"):
    lo, hi, cls_lo, cls_hi = (v.to(device) for v in ranges)
    base_pred = baseline.argmax(1)
    base_correct = base_pred == labels
    rows = []
    started = time.perf_counter()
    for group_start in range(0, len(channels), group):
        selected = channels[group_start : group_start + group]
        ch = torch.as_tensor(selected, device=device)
        scale, zero, qmax = act_qparams(lo[ch], hi[ch], 4)
        pred_all, err_all, abs_err_all, zero_all = [], [], [], []
        for start in range(0, len(labels), batch):
            end = min(start + batch, len(labels))
            z = torch.from_numpy(np.array(states[start:end], copy=True)).to(device)
            count = end - start
            cases = z.unsqueeze(0).expand(len(selected), -1, -1, -1).clone()
            original = z[:, 0, ch].T.contiguous()
            if mode == "shared4":
                quantized = fake_quant_act(original, scale[:, None], zero[:, None], qmax)
            elif mode == "zero":
                quantized = torch.zeros_like(original)
            else:
                raise ValueError(mode)
            for j, channel in enumerate(selected):
                cases[j, :, 0, channel] = quantized[j]
            logits = suffix(model, cases.flatten(0, 1)).float().reshape(len(selected), count, -1)
            reference = torch.from_numpy(baseline[start:end]).to(device)
            pred_all.append(logits.argmax(2).cpu().numpy())
            err_all.append(((logits - reference).square().sum(2) /
                            reference.square().sum(1).clamp_min(1e-12)).cpu().numpy())
            abs_err_all.append((quantized-original).abs().cpu().numpy())
            zero_all.append(quantized.eq(0).cpu().numpy())
        preds = np.concatenate(pred_all, axis=1)
        errors = np.concatenate(err_all, axis=1)
        abs_errors = np.concatenate(abs_err_all, axis=1)
        zeros = np.concatenate(zero_all, axis=1)
        for j, channel in enumerate(selected):
            correct = preds[j] == labels
            rows.append({
                "split": split, "channel": int(channel), "images": len(labels),
                "baseline_top1_pct": 100 * base_correct.mean(),
                "quant_top1_pct": 100 * correct.mean(),
                "drop_pp": 100 * (base_correct.mean() - correct.mean()),
                "correct_to_wrong": int((base_correct & ~correct).sum()),
                "wrong_to_correct": int((~base_correct & correct).sum()),
                "prediction_changed": int((preds[j] != base_pred).sum()),
                "mean_logit_nmse": float(errors[j].mean()),
                "mean_cls_abs_error": float(abs_errors[j].mean()),
                "cls_zero_pct": 100 * float(zeros[j].mean()),
                "shared_min": float(lo[channel]), "shared_max": float(hi[channel]),
                "cls_min": float(cls_lo[channel]), "cls_max": float(cls_hi[channel]),
            })
        print(f"{split} channels {group_start+len(selected)}/{len(channels)}, "
              f"{time.perf_counter()-started:.1f}s", flush=True)
    return pd.DataFrame(rows)


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    args.out.mkdir(parents=True, exist_ok=True)
    calibration, _ = load_split("deit_tiny", "calib")
    ranges = calibrate(model, calibration, device, cfg, args.batch)
    pd.DataFrame({"channel": np.arange(model.num_features), "shared_min": ranges[0],
                  "shared_max": ranges[1], "cls_min": ranges[2], "cls_max": ranges[3]}).to_csv(
                      args.out / "calibration_ranges.csv", index=False)

    rank_states, rank_baseline, rank_labels = cache_split(
        model, "rank", args.n_rank, device, cfg, args.batch, args.out / "cache")
    # Check that the split computation reproduces timm's unmodified forward.
    rank_images, _ = load_split("deit_tiny", "rank")
    check = model(prep(rank_images[: min(8, args.n_rank)], device, cfg)).float().cpu().numpy()
    maximum_difference = float(np.max(np.abs(check - rank_baseline[:len(check)])))
    if maximum_difference > 1e-4:
        raise AssertionError(f"split forward mismatch: {maximum_difference}")
    print(f"split forward max logit difference: {maximum_difference:.3g}", flush=True)

    rank = sweep(model, rank_states, rank_baseline, rank_labels,
                 list(range(model.num_features)), ranges, device,
                 args.batch, args.group, "rank")
    rank.to_csv(args.out / "rank_all_channels.csv", index=False)
    rank_sorted = rank.sort_values(["drop_pp", "prediction_changed"], ascending=False)
    top = rank_sorted.head(args.top).channel.astype(int).tolist()
    bottom = rank_sorted.tail(args.controls).channel.astype(int).tolist()
    selected = list(dict.fromkeys(top + bottom + [41]))
    (args.out / "selection.json").write_text(json.dumps({
        "top_by_rank_drop": top, "bottom_by_rank_drop": bottom,
        "mandatory_known_channel": 41, "selected": selected,
    }, indent=2), encoding="utf-8")

    test_states, test_baseline, test_labels = cache_split(
        model, "test", args.n_test, device, cfg, args.batch, args.out / "cache")
    test = sweep(model, test_states, test_baseline, test_labels, selected,
                 ranges, device, args.batch, args.group, "test")
    test.to_csv(args.out / "test_selected_channels.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({
        "model": MODEL, "block_index": BLOCK, "calibration_images": len(calibration),
        "rank_images": args.n_rank, "test_images": args.n_test,
        "bits": 4, "intervention": "CLS only, one channel at a time, shared channel min-max",
        "other_activations_and_weights": "FP32", "max_baseline_logit_difference": maximum_difference,
    }, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-rank", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--controls", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/augreg_cls_channel_sweep"))
    args = p.parse_args()
    if min(args.n_rank, args.n_test, args.batch, args.group, args.top) < 1:
        p.error("n, batch, group, and top must be positive")
    run(args)


if __name__ == "__main__":
    main()
