"""Trace CLS shared-range collapse along an already quantized patch path."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act


def run(args) -> None:
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    width = model.num_features
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    low = torch.tensor(table.shared_min.to_numpy().reshape(12, width), device=device,
                       dtype=torch.float32)
    high = torch.tensor(table.shared_max.to_numpy().reshape(12, width), device=device,
                        dtype=torch.float32)
    q = {bits: act_qparams(low, high, bits) for bits in (4, 6, 8)}
    images, _ = load_split("deit_tiny", args.split)
    images = images[:args.n]
    positions = [(b, c) for b in args.blocks for c in args.channels]
    values = {position: {"raw": [], "q4": [], "q8": [], "patch_max": []}
              for position in positions}
    with torch.inference_mode():
        for start in range(0, len(images), args.batch):
            x = prep(images[start:start+args.batch], device, cfg)
            with ExitStack() as hooks:
                for b, block in enumerate(model.blocks):
                    def quantize(_module, _inputs, output, index=b):
                        for channel in args.channels:
                            position = (index, channel)
                            if position not in values:
                                continue
                            raw = output[:, 0, channel]
                            pmax = output[:, 1:, channel].abs().amax(1)
                            scale4, zero4, qmax4 = q[4]
                            scale8, zero8, qmax8 = q[8]
                            data = values[position]
                            data["raw"].append(raw.cpu().numpy())
                            data["q4"].append(fake_quant_act(raw, scale4[index, channel],
                                                             zero4[index, channel], qmax4).cpu().numpy())
                            data["q8"].append(fake_quant_act(raw, scale8[index, channel],
                                                             zero8[index, channel], qmax8).cpu().numpy())
                            data["patch_max"].append(pmax.cpu().numpy())
                        changed = output.clone()
                        scale, zero, qmax = q[6]
                        changed[:, 1:, :] = fake_quant_act(
                            output[:, 1:, :], scale[index][None, None, :],
                            zero[index][None, None, :], qmax)
                        scale, zero, qmax = q[8 if index >= 6 else 4]
                        changed[:, 0, :] = fake_quant_act(output[:, 0, :],
                                                           scale[index], zero[index], qmax)
                        return changed
                    hooks.callback(block.register_forward_hook(quantize).remove)
                model(x)
            print(f"{min(start+args.batch,len(images))}/{len(images)}", flush=True)
    rows = []
    for (block, channel), data in values.items():
        raw, q4, q8, patch = (np.concatenate(data[key])
                              for key in ("raw", "q4", "q8", "patch_max"))
        rows.append({"model": args.model, "split": args.split, "images": len(raw),
                     "block": block, "channel": channel,
                     "shared_min": float(low[block, channel]),
                     "shared_max": float(high[block, channel]),
                     "a4_step": float(q[4][0][block, channel]),
                     "a8_step": float(q[8][0][block, channel]),
                     "cls_abs_median": float(np.median(np.abs(raw))),
                     "patch_max_abs_median": float(np.median(patch)),
                     "cls_zero_a4_pct": float(100 * np.mean(q4 == 0)),
                     "cls_zero_a8_pct": float(100 * np.mean(q8 == 0)),
                     "cls_mae_a4": float(np.mean(np.abs(raw-q4))),
                     "cls_mae_a8": float(np.mean(np.abs(raw-q8)))})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "run.json").write_text(json.dumps({"model": args.model, "split": args.split,
        "n": args.n, "ranges": str(args.ranges), "blocks": args.blocks,
        "channels": args.channels, "baseline_policy": "patch A6 all blocks; CLS A4 blocks0-5 and A8 blocks6-11",
        "observation": "raw block output before this block's fake quantization"}, indent=2),
        encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["test", "audit_fresh"], default="audit_fresh")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--blocks", type=int, nargs="+", default=[7, 8, 9, 10])
    parser.add_argument("--channels", type=int, nargs="+", default=[41, 34])
    parser.add_argument("--out", type=Path, default=Path("results/vit_cls_policy_mechanism/diagnostic"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
