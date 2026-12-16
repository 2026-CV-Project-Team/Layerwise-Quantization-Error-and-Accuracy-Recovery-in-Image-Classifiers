"""Audit block-wise channel-41 CLS collapse over independent calibration seeds."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .qualitative_augreg_outlier import CHANNEL, MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act


BLOCKS = tuple(range(6, 12))


def capture(model, images, device, cfg, batch):
    collected = {block: [] for block in BLOCKS}
    with ExitStack() as handles:
        for block in BLOCKS:
            def hook(_module, _inputs, output, key=block):
                collected[key].append(output[:, :, CHANNEL].detach().float().cpu())
            handles.callback(model.blocks[block].register_forward_hook(hook).remove)
        for start in range(0, len(images), batch):
            model(prep(images[start:start + batch], device, cfg))
    return {block: torch.cat(values) for block, values in collected.items()}


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    test, _ = load_split("deit_tiny", "test")
    test_values = capture(model, test[:args.n], device, cfg, args.batch)
    rows = []
    for seed in args.seeds:
        set_calib_seed(seed)
        calibration, _ = load_split("deit_tiny", "calib")
        reference = capture(model, calibration, device, cfg, args.batch)
        for block in BLOCKS:
            source, target = reference[block], test_values[block]
            shared = (source.min(), source.max())
            own = (source[:, 0].min(), source[:, 0].max())
            for bit in (4, 5, 6):
                q_shared = fake_quant_act(target[:, 0], *act_qparams(*shared, bit))
                q_cls = fake_quant_act(target[:, 0], *act_qparams(*own, bit))
                rows.append({
                    "model": MODEL, "seed": seed, "block": block, "bit": bit,
                    "calibration_images": len(calibration), "test_images": args.n,
                    "shared_min": float(shared[0]), "shared_max": float(shared[1]),
                    "cls_min": float(own[0]), "cls_max": float(own[1]),
                    "shared_step": float(act_qparams(*shared, bit)[0]),
                    "cls_step": float(act_qparams(*own, bit)[0]),
                    "shared_cls_zero_fraction": float(q_shared.eq(0).float().mean()),
                    "separate_cls_zero_fraction": float(q_cls.eq(0).float().mean()),
                    "shared_cls_mae": float((q_shared - target[:, 0]).abs().mean()),
                    "separate_cls_mae": float((q_cls - target[:, 0]).abs().mean()),
                })
        print(f"calibration seed {seed}: {len(rows)} rows", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("results/augreg_channel41_ranges_20261211.csv"))
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1:
        parser.error("n and batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
