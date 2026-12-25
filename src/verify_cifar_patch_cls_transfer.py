"""Transfer patch/CLS block-output quantization policies to CIFAR fine-tunes.

All 196 patch tokens are quantized after each transformer block. Model weights
stay FP32. CLS precision policies match the ImageNet AugReg Tiny factorial
study, with either shared or separate CLS calibration ranges.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_patch_cls_factorial import high_positions


POLICIES = ("a4", "selected41_a8", "control34_a8", "late6_all_a8",
            "early6_all_a8", "a8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def calibrate(model, loader, device, path: Path) -> tuple[torch.Tensor, torch.Tensor,
                                                         torch.Tensor, torch.Tensor]:
    blocks, width = len(model.blocks), model.num_features
    low = torch.full((blocks, width), float("inf"), device=device)
    high = torch.full((blocks, width), -float("inf"), device=device)
    cls_low = torch.full((blocks, width), float("inf"), device=device)
    cls_high = torch.full((blocks, width), -float("inf"), device=device)
    with ExitStack() as hooks:
        for b, block in enumerate(model.blocks):
            def observe(_module, _inputs, output, index=b):
                low[index] = torch.minimum(low[index], output.amin(dim=(0, 1)))
                high[index] = torch.maximum(high[index], output.amax(dim=(0, 1)))
                cls_low[index] = torch.minimum(cls_low[index], output[:, 0, :].amin(dim=0))
                cls_high[index] = torch.maximum(cls_high[index], output[:, 0, :].amax(dim=0))
            hooks.callback(block.register_forward_hook(observe).remove)
        for x, _ in loader:
            model(x.to(device, non_blocking=True))
    rows = [{"block": b, "channel": c, "shared_min": float(low[b, c]),
             "shared_max": float(high[b, c]), "cls_min": float(cls_low[b, c]),
             "cls_max": float(cls_high[b, c])}
            for b in range(blocks) for c in range(width)]
    write_csv(path, rows)
    return low, high, cls_low, cls_high


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dataset = checkpoint["dataset"]
    if dataset not in ("cifar10", "cifar100"):
        raise ValueError("Expected CIFAR-10 or CIFAR-100 checkpoint")
    model = timm.create_model(checkpoint["model"], pretrained=False,
                              num_classes=checkpoint["classes"])
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    if len(model.blocks) != 12 or model.num_features != 192:
        raise ValueError("Expected 12-block AugReg Tiny")
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    raw = cls(root=Path("data") / dataset, train=True, download=False, transform=transform)
    test = cls(root=Path("data") / dataset, train=False, download=False, transform=transform)
    splits = json.loads((args.checkpoint.parent / "split.json").read_text(encoding="utf-8"))
    calibration = DataLoader(Subset(raw, splits["calibration"]), batch_size=args.batch,
                             shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(test, list(range(args.n))), batch_size=args.batch,
                             shuffle=False, num_workers=0)
    args.out.mkdir(parents=True, exist_ok=True)
    range_path = args.out / "calibration_ranges.csv"
    if range_path.exists():
        table = pd.read_csv(range_path).sort_values(["block", "channel"])
        if len(table) != 12 * 192:
            raise ValueError("Incomplete calibration table")
        low = torch.tensor(table.shared_min.to_numpy().reshape(12, 192),
                           device=device, dtype=torch.float32)
        high = torch.tensor(table.shared_max.to_numpy().reshape(12, 192),
                            device=device, dtype=torch.float32)
        if args.cls_range_mode == "separate":
            if not {"cls_min", "cls_max"}.issubset(table.columns):
                raise ValueError("Separate CLS range needs cls_min and cls_max columns")
            cls_low = torch.tensor(table.cls_min.to_numpy().reshape(12, 192),
                                   device=device, dtype=torch.float32)
            cls_high = torch.tensor(table.cls_max.to_numpy().reshape(12, 192),
                                    device=device, dtype=torch.float32)
    else:
        low, high, cls_low, cls_high = calibrate(model, calibration, device, range_path)
    patch_q = {bits: act_qparams(low, high, bits) for bits in (4, 6, 8)}
    if args.cls_range_mode == "shared":
        cls_q = {bits: patch_q[bits] for bits in (4, 8)}
    else:
        cls_q = {bits: act_qparams(cls_low, cls_high, bits) for bits in (4, 8)}
    combos = [(patch, policy) for patch in args.patch_bits for policy in args.policies]
    names = ["fp32"] + [f"patch{patch}_cls_{policy}" for patch, policy in combos]
    stats = {name: 0 for name in names}
    predictions = {name: [] for name in names}
    labels = []
    progress_path = args.out / "progress.json"
    processed = 0
    fingerprint = {"checkpoint": str(args.checkpoint), "dataset": dataset, "n": args.n,
                   "patch_bits": args.patch_bits, "policies": args.policies,
                   "cls_range_mode": args.cls_range_mode}
    if progress_path.exists():
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Progress file belongs to another run")
        processed, stats = saved["processed"], saved["stats"]
        predictions, labels = saved["predictions"], saved["labels"]
        if len(labels) != processed or any(len(v) != processed for v in predictions.values()):
            raise ValueError("Invalid progress length")
    started = time.perf_counter()
    for batch_index, (x, y) in enumerate(test_loader):
        batch_start = batch_index * args.batch
        if batch_start < processed:
            continue
        x, y = x.to(device), y.to(device)
        baseline = model(x).argmax(1)
        stats["fp32"] += int(baseline.eq(y).sum())
        predictions["fp32"].extend(baseline.cpu().tolist())
        labels.extend(y.cpu().tolist())
        for patch, policy in combos:
            selected = high_positions(policy, model.num_features)
            with ExitStack() as hooks:
                for b, block in enumerate(model.blocks):
                    chosen = [c for index, c in selected if index == b]
                    def change(_module, _inputs, output, index=b, keep=chosen):
                        altered = output.clone()
                        scale, zero, qmax = patch_q[patch]
                        altered[:, 1:, :] = fake_quant_act(
                            output[:, 1:, :], scale[index][None, None, :],
                            zero[index][None, None, :], qmax)
                        if policy != "fp32":
                            cls_bits = 8 if policy == "a8" else 4
                            scale, zero, qmax = cls_q[cls_bits]
                            altered[:, 0, :] = fake_quant_act(
                                output[:, 0, :], scale[index], zero[index], qmax)
                            if keep:
                                scale, zero, qmax = cls_q[8]
                                altered[:, 0, keep] = fake_quant_act(
                                    output[:, 0, keep], scale[index, keep],
                                    zero[index, keep], qmax)
                        return altered
                    hooks.callback(block.register_forward_hook(change).remove)
                pred = model(x).argmax(1)
            name = f"patch{patch}_cls_{policy}"
            stats[name] += int(pred.eq(y).sum())
            predictions[name].extend(pred.cpu().tolist())
        processed += len(y)
        if processed % args.progress_every < len(y) or processed == args.n:
            record = {"fingerprint": fingerprint, "processed": processed,
                      "stats": stats, "predictions": predictions, "labels": labels}
            temp = progress_path.with_suffix(".tmp")
            temp.write_text(json.dumps(record), encoding="utf-8")
            temp.replace(progress_path)
            print(f"{dataset} {processed}/{args.n} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = [{"policy": name, "correct": count, "images": args.n,
             "top1_pct": 100 * count / args.n} for name, count in stats.items()]
    write_csv(args.out / "summary.csv", rows)
    write_csv(args.out / "per_image_predictions.csv", [
        {"image_index": i, "label": labels[i],
         **{name: values[i] for name, values in predictions.items()}}
        for i in range(args.n)])
    (args.out / "run.json").write_text(json.dumps({**fingerprint,
        "calibration_images": len(calibration.dataset),
        "quantization": ("patch token block outputs use shared per-channel range; "
                         f"CLS uses {args.cls_range_mode} per-channel range; weights/patch embedding FP32"),
        "elapsed_seconds_after_calibration": time.perf_counter()-started}, indent=2),
        encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--patch-bits", type=int, nargs="+", choices=[4, 6], default=[4, 6])
    parser.add_argument("--policies", nargs="+", choices=[*POLICIES, "fp32"], default=list(POLICIES))
    parser.add_argument("--cls-range-mode", choices=["shared", "separate"], default="shared")
    parser.add_argument("--progress-every", type=int, default=1000)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
