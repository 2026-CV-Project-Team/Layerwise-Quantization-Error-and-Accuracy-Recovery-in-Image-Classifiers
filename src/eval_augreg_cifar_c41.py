"""Measure channel-41 quantization on a CIFAR-fine-tuned AugReg ViT-Tiny."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


BLOCKS = tuple(range(6, 12))
CHANNEL = 41


def get_data(dataset, split_indices, batch, workers, test_n):
    cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    root = Path("data") / dataset
    calibration = cls(root=root, train=True, download=False, transform=transform)
    test = cls(root=root, train=False, download=False, transform=transform)
    if test_n:
        test = Subset(test, list(range(min(test_n, len(test)))))
    return (DataLoader(Subset(calibration, split_indices["calibration"]), batch_size=batch,
                       shuffle=False, num_workers=workers, pin_memory=True),
            DataLoader(test, batch_size=batch, shuffle=False,
                       num_workers=workers, pin_memory=True))


@torch.inference_mode()
def calibrate(model, loader, device):
    low = torch.full((len(model.blocks),), float("inf"), device=device)
    high = torch.full_like(low, -float("inf"))
    cls_low, cls_high = low.clone(), high.clone()
    for x, _ in loader:
        states, _ = states_and_logits(model, x.to(device, non_blocking=True))
        for block in BLOCKS:
            channel = states[block][:, :, CHANNEL]
            low[block] = torch.minimum(low[block], channel.min())
            high[block] = torch.maximum(high[block], channel.max())
            cls_low[block] = torch.minimum(cls_low[block], channel[:, 0].min())
            cls_high[block] = torch.maximum(cls_high[block], channel[:, 0].max())
    return low, high, cls_low, cls_high


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--test-n", type=int, default=10000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print("loading checkpoint and CIFAR data", flush=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    dataset, classes = checkpoint["dataset"], checkpoint["classes"]
    splits = json.loads((a.checkpoint.parent / "split.json").read_text())
    calibration, test = get_data(dataset, splits, a.batch, a.workers, a.test_n)
    model = timm.create_model(checkpoint["model"], pretrained=False,
                              num_classes=classes).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    print("calibrating channel ranges", flush=True)
    ranges = calibrate(model, calibration, device)
    print("calibration complete", flush=True)
    low, high, cls_low, cls_high = ranges
    range_rows = [{"block": b, "channel": CHANNEL,
                   "shared_min": float(low[b]), "shared_max": float(high[b]),
                   "cls_min": float(cls_low[b]), "cls_max": float(cls_high[b]),
                   "shared_step_a4": float(act_qparams(low[b], high[b], 4)[0]),
                   "cls_step_a4": float(act_qparams(cls_low[b], cls_high[b], 4)[0])}
                  for b in BLOCKS]
    pd.DataFrame(range_rows).to_csv(a.out / "ranges.csv", index=False)
    policies = ["baseline"] + [f"block{b}_{mode}" for b in BLOCKS
                               for mode in ("shared4", "separate4", "zero")]
    correct = {policy: 0 for policy in policies}
    zero_count = {policy: 0 for policy in policies if policy != "baseline"}
    pred_rows = []
    started = time.time()
    processed = 0
    for x, y in test:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        states, baseline_logits = states_and_logits(model, x)
        baseline = baseline_logits.argmax(1)
        batch_predictions = {"baseline": baseline}
        for block in BLOCKS:
            source = states[block][:, 0, CHANNEL]
            for mode in ("shared4", "separate4", "zero"):
                if mode == "zero":
                    changed_value = torch.zeros_like(source)
                else:
                    lo, hi = ((low[block], high[block]) if mode == "shared4"
                              else (cls_low[block], cls_high[block]))
                    changed_value = fake_quant_act(source, *act_qparams(lo, hi, 4))
                state = states[block].clone()
                state[:, 0, CHANNEL] = changed_value
                prediction = suffix(model, block, state).argmax(1)
                name = f"block{block}_{mode}"
                batch_predictions[name] = prediction
                zero_count[name] += int(changed_value.eq(0).sum())
        for name, prediction in batch_predictions.items():
            correct[name] += int(prediction.eq(y).sum())
        y_cpu = y.cpu().tolist()
        pred_cpu = {k: v.cpu().tolist() for k, v in batch_predictions.items()}
        for i in range(len(y_cpu)):
            pred_rows.append({"image_index": processed + i, "label": y_cpu[i],
                              **{k: v[i] for k, v in pred_cpu.items()}})
        processed += len(y)
        if processed % 1000 < len(y):
            print(f"{dataset}: {processed}/{len(test.dataset)} in {time.time()-started:.1f}s", flush=True)
    pd.DataFrame(pred_rows).to_csv(a.out / "per_image_predictions.csv", index=False)
    summary = [{"policy": name, "top1_pct": 100 * correct[name] / processed,
                "drop_from_baseline_pp": 100 * (correct["baseline"] - correct[name]) / processed,
                "cls_zero_pct": (100 * zero_count[name] / processed
                                  if name != "baseline" else None), "images": processed}
               for name in policies]
    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    (a.out / "run.json").write_text(json.dumps({"checkpoint": str(a.checkpoint),
        "training_dataset": dataset, "training_seed": checkpoint["seed"],
        "training_epoch": checkpoint["epoch"], "training_validation_top1_pct": checkpoint["val_top1_pct"],
        "calibration_images": len(calibration.dataset), "test_images": processed,
        "channel": CHANNEL, "blocks": BLOCKS, "other_values": "FP32",
        "quantization": "one CLS channel, shared-range or CLS-only min-max A4 fake quantization",
        "seconds": time.time()-started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
