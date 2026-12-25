"""Count CLS block-output values outside calibrated A4 range on ImageNet test."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    blocks, width = len(model.blocks), model.num_features
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    assert len(table) == blocks * width
    shared_low = torch.tensor(table.shared_min.to_numpy().reshape(blocks, width),
                              device=device, dtype=torch.float32)
    shared_high = torch.tensor(table.shared_max.to_numpy().reshape(blocks, width),
                               device=device, dtype=torch.float32)
    cls_low = torch.tensor(table.cls_min.to_numpy().reshape(blocks, width),
                           device=device, dtype=torch.float32)
    cls_high = torch.tensor(table.cls_max.to_numpy().reshape(blocks, width),
                            device=device, dtype=torch.float32)
    patch_q = act_qparams(shared_low, shared_high, 6)
    cls_q = act_qparams(cls_low, cls_high, 4)
    scale, zero, qmax = cls_q
    lower = -zero * scale
    upper = (qmax - zero) * scale

    images, labels = load_split("deit_tiny", args.split)
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    if len(images) != args.n:
        raise ValueError("Image interval exceeds the split")
    modes = ["fp32", "patch6_cls_fp32", "patch6_cls_a4"]
    stats = {mode: [{"below": 0, "above": 0, "total": 0,
                     "images_any": 0, "correct": 0} for _ in range(blocks)]
             for mode in modes}
    correct = {mode: 0 for mode in modes}

    for start in range(0, args.n, args.batch):
        end = min(start + args.batch, args.n)
        x = prep(images[start:end], device, model.pretrained_cfg)
        y = labels[start:end].to(device)
        for mode in modes:
            with ExitStack() as hooks:
                for b, block in enumerate(model.blocks):
                    def observe(_module, _inputs, output, index=b, name=mode):
                        values = output[:, 0, :]
                        below = values < lower[index]
                        above = values > upper[index]
                        row = stats[name][index]
                        row["below"] += int(below.sum())
                        row["above"] += int(above.sum())
                        row["total"] += values.numel()
                        row["images_any"] += int((below | above).any(dim=1).sum())
                    hooks.callback(block.register_forward_hook(observe).remove)
                    if mode != "fp32":
                        def quantize(_module, _inputs, output, index=b, name=mode):
                            changed = output.clone()
                            ps, pz, pq = patch_q
                            changed[:, 1:, :] = fake_quant_act(
                                output[:, 1:, :], ps[index][None, None, :],
                                pz[index][None, None, :], pq)
                            if name == "patch6_cls_a4":
                                cs, cz, cq = cls_q
                                changed[:, 0, :] = fake_quant_act(
                                    output[:, 0, :], cs[index], cz[index], cq)
                            return changed
                        hooks.callback(block.register_forward_hook(quantize).remove)
                correct[mode] += int(model(x).argmax(1).eq(y).sum())
        if end % args.progress_every == 0 or end == args.n:
            print(f"{end}/{args.n}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in modes:
        for b, row in enumerate(stats[mode]):
            rows.append({"mode": mode, "block": b, **row,
                         "clipped_values_pct": 100 * (row["below"] + row["above"]) / row["total"],
                         "images_any_clipped_pct": 100 * row["images_any"] / args.n})
    with (args.out / "clipping_by_block.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "run.json").write_text(json.dumps({
        "model": args.model, "ranges": str(args.ranges), "split": args.split,
        "offset": args.offset, "n": args.n, "correct": correct,
        "range_definition": "A4 representable endpoints from cls_min/max, with zero included",
        "count_point": "pre-quantization CLS block output for each policy",
        "patch_range": "unchanged shared_min/max for A6 in both quantized modes",
    }, indent=2), encoding="utf-8")
    print(json.dumps(correct), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["test", "audit_fresh"], default="test")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=1024)
    parser.add_argument("--out", type=Path,
                        default=Path("results/vit_cls_range_baseline/clipping_augreg_tiny_imagenet"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
