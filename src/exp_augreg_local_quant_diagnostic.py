"""Compare local six-bit rounding of clean AugReg block outputs under saved ranges.

The quantized values are measured locally and are not propagated to later blocks.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from .exp_deit_token_causality import checkpoint_input, load_vit_checkpoint
from .exp_imagenet import ROOT, pick_device
from .imagenet_data import load_split
from .quant.quantizer import act_qparams, fake_quant_act

BLOCKS = range(7, 12)


@torch.inference_mode()
def run(args):
    device = pick_device()
    model, _ = load_vit_checkpoint("vit_tiny", device)
    images, _ = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images = images[args.offset:args.offset + args.n]
    ranges = {}
    for seed in (0, 1):
        path = ROOT / "results/deit_token_causality/extended" / f"augreg_w6_p99.8_token_groups_test_s{seed}/run.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["model"] == "vit_tiny" and meta["bit"] == 6 and meta["percentile"] == 99.8
        ranges[seed] = meta
    captures = {}
    def capture(i):
        def hook(_module, _inputs, output):
            captures[i] = output.detach().clone()
        return hook
    sums = defaultdict(lambda: [0.] * 8)
    with ExitStack() as hooks:
        for i in BLOCKS:
            hooks.callback(model.blocks[i].register_forward_hook(capture(i)).remove)
        for start in range(0, len(images), args.batch):
            batch = checkpoint_input(images[start:start + args.batch], device, "vit_tiny")
            captures.clear()
            model(batch)
            for i in BLOCKS:
                block = f"block{i}"
                output = captures[i]
                for seed, meta in ranges.items():
                    cls, patch = meta["group_ranges_cls_patch"][block]
                    robust = meta["patch_percentile_ranges"][block]
                    shared = [min(cls[0], patch[0]), max(cls[1], patch[1])]
                    for group, value, special in (("cls", output[:, :1], cls),
                                                  ("patch", output[:, 1:], robust)):
                        for policy, bounds in (("shared", shared), ("separate", special)):
                            lo, hi = map(float, bounds)
                            qparams = act_qparams(torch.tensor(lo, device=device),
                                                  torch.tensor(hi, device=device), 6)
                            quantized = fake_quant_act(value, *qparams)
                            row = sums[seed, block, group, policy]
                            mask = (value < lo) | (value > hi)
                            squared_error = (quantized - value).square()
                            row[0] += float(quantized.eq(0).sum())
                            row[1] += float(mask.sum())
                            row[2] += float(squared_error.sum())
                            row[3] += float(value.square().sum())
                            row[4] += value.numel()
                            row[5] += float(squared_error[mask].sum())
                            row[6] += float(squared_error[~mask].sum())
                            row[7] += float(value[~mask].square().sum())
                            ranges[seed].setdefault("_bounds", {})[(block, group, policy)] = (lo, hi, float(qparams[0]))
            print(f"test {min(start + args.batch, len(images))}/{len(images)}", flush=True)
    rows = []
    for (seed, block, group, policy), (zero, clipped, err, norm, count, clipped_err, in_err, in_norm) in sorted(sums.items()):
        lo, hi, step = ranges[seed]["_bounds"][block, group, policy]
        rows.append(dict(seed=seed, block=block, group=group, policy=policy,
                         images=len(images), image_offset=args.offset, range_width=hi-lo,
                         step=step, zero_fraction=zero/count, clipped_fraction=clipped/count,
                         local_nmse=err/max(norm, 1e-12),
                         clipped_error_share=clipped_err/max(err, 1e-12),
                         in_range_nmse=in_err/max(in_norm, 1e-12)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offset", type=int, default=3000)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", type=Path, default=ROOT / "results/deit_token_causality/summary/augreg_local_quant_diagnostic.csv")
    run(p.parse_args())


if __name__ == "__main__":
    main()
