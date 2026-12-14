"""Trace and repair a block-7 CLS channel-41 quantization error downstream.

Clean activations from the same images replace selected parts of corrupted
block outputs. All model parameters and other computations remain FP32.
"""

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
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


SOURCE = 7
CHANNEL = 41
REPAIRS = ("cls41", "cls_other", "all_cls", "patch")


def repair_state(corrupted, clean, mode):
    x = corrupted.clone()
    if mode in ("cls41", "all_cls"):
        x[:, 0, CHANNEL] = clean[:, 0, CHANNEL]
    if mode in ("cls_other", "all_cls"):
        x[:, 0, :CHANNEL] = clean[:, 0, :CHANNEL]
        x[:, 0, CHANNEL + 1:] = clean[:, 0, CHANNEL + 1:]
    if mode == "patch":
        x[:, 1:] = clean[:, 1:]
    return x


def metrics(logits, baseline, labels, condition, target):
    pred = logits.argmax(1)
    clean_pred = baseline.argmax(1)
    ok = pred.eq(labels)
    clean_ok = clean_pred.eq(labels)
    denom = baseline.square().sum(1).clamp_min(1e-12)
    nmse = (logits - baseline).square().sum(1) / denom
    return [{"image_index": i, "target_block": target, "condition": condition,
             "correct": bool(ok[i]), "prediction_changed": bool(pred[i] != clean_pred[i]),
             "correct_to_wrong": bool(clean_ok[i] and not ok[i]),
             "wrong_to_correct": bool(not clean_ok[i] and ok[i]),
             "logit_nmse": float(nmse[i])} for i in range(len(labels))]


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    ranges = pd.read_csv(args.ranges)
    row = ranges.loc[(ranges.block == SOURCE) & (ranges.channel == CHANNEL)]
    if len(row) != 1:
        raise ValueError("Missing calibration range")
    row = row.iloc[0]
    qparams = act_qparams(torch.tensor(float(row.shared_min), device=device),
                            torch.tensor(float(row.shared_max), device=device), 4)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    state_rows = []
    started = time.perf_counter()
    for start in range(0, len(images), args.batch):
        end = min(start + args.batch, len(images))
        states, baseline = states_and_logits(model, prep(images[start:end], device, cfg))
        labels_batch = labels[start:end].to(device)
        damaged = states[SOURCE].clone()
        damaged[:, 0, CHANNEL] = fake_quant_act(damaged[:, 0, CHANNEL], *qparams)
        source_logits = suffix(model, SOURCE, damaged)
        for record in metrics(source_logits, baseline, labels_batch, "corrupt", SOURCE):
            record["image_index"] += args.offset + start
            records.append(record)
        for target in range(SOURCE + 1, len(model.blocks)):
            damaged = model.blocks[target](damaged)
            clean = states[target]
            delta = damaged - clean
            state_rows.append({"target_block": target, "images": end - start,
                               "cls41_abs_error": float(delta[:, 0, CHANNEL].abs().sum()),
                               "cls_other_rms_error_sum": float(delta[:, 0, :].square().sum() -
                                                                delta[:, 0, CHANNEL].square().sum()),
                               "cls_other_count": (end - start) * (model.num_features - 1),
                               "patch_squared_error_sum": float(delta[:, 1:].square().sum()),
                               "patch_count": delta[:, 1:].numel()})
            for mode in REPAIRS:
                patched = repair_state(damaged, clean, mode)
                logits = suffix(model, target, patched)
                for record in metrics(logits, baseline, labels_batch, mode, target):
                    record["image_index"] += args.offset + start
                    records.append(record)
            if start == 0:
                full = suffix(model, target, clean)
                if not torch.equal(full.argmax(1), baseline.argmax(1)):
                    raise AssertionError("Clean-state patch did not restore predictions")
        if end % args.progress_every == 0 or end == len(images):
            table = pd.DataFrame(records)
            table.to_csv(args.out / "per_image.csv", index=False)
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    table = pd.DataFrame(records)
    summary = table.groupby(["target_block", "condition"], sort=False).agg(
        images=("correct", "size"), top1_pct=("correct", lambda x: 100*x.mean()),
        changed=("prediction_changed", "sum"), correct_to_wrong=("correct_to_wrong", "sum"),
        wrong_to_correct=("wrong_to_correct", "sum"), mean_logit_nmse=("logit_nmse", "mean"),
    ).reset_index()
    summary.to_csv(args.out / "summary.csv", index=False)
    state = pd.DataFrame(state_rows).groupby("target_block").sum(numeric_only=True).reset_index()
    state["mean_cls41_abs_error"] = state.cls41_abs_error / state.images
    state["cls_other_rms_error"] = (state.cls_other_rms_error_sum / state.cls_other_count).pow(.5)
    state["patch_rms_error"] = (state.patch_squared_error_sum / state.patch_count).pow(.5)
    state.to_csv(args.out / "state_error.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": MODEL, "source_block": SOURCE,
        "source_channel": CHANNEL, "bits": 4, "calibration_ranges": str(args.ranges),
        "offset": args.offset, "n": args.n, "repairs": REPAIRS,
        "elapsed_seconds": time.perf_counter() - started}, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranges", type=Path, default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/augreg_cls41_repair_path"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
