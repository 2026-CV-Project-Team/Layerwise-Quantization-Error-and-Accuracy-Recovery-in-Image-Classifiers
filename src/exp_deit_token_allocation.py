"""Compare which DeiT blocks benefit from the same number of promoted tokens."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_output import output_error
from .imagenet_data import load_split, set_calib_seed, to_input
from .imagenet_models import load_model
from .quant.quantizer import fake_quant_act
from .quant.units import UnitQuantizer

MODEL = "deit_tiny"
REGIONS = {
    "uniform": ((), 0),
    "early_cls8": (tuple(range(4)), 0),
    "late_cls8": (tuple(range(8, 12)), 0),
    "late_patch8": (tuple(range(8, 12)), 99),
    "all_cls8": (tuple(range(12)), 0),
}


def token_group_params(cls_params, patch_params, patch_count):
    h0, z0, limit = cls_params
    hp, zp, _ = patch_params
    scale = torch.cat((h0.reshape(1), hp.expand(patch_count))).view(1, -1, 1)
    zero = torch.cat((z0.reshape(1), zp.expand(patch_count))).view(1, -1, 1)
    return scale, zero, limit


def promote_token(base, higher, index, quantize=fake_quant_act):
    def apply(_module, _inputs, output):
        quantized = quantize(output, *base)
        quantized[:, index:index + 1] = quantize(output[:, index:index + 1], *higher)
        return quantized
    return apply


@torch.inference_mode()
def run(args):
    device = pick_device()
    set_calib_seed(args.calib_seed)
    model, units = load_model(MODEL)
    model.to(device)
    q = UnitQuantizer(model, units, bits=(args.bit, 8))
    indexes = {u.name: i for i, u in enumerate(units)}
    calibration, _ = load_split(MODEL, "calib")
    x, y = load_split(MODEL, args.split)
    if args.n is not None:
        if not 0 < args.n <= len(x):
            raise ValueError("Requested sample count exceeds available images")
        x, y = x[:args.n], y[:args.n]
    bit_list = [args.bit] * len(units)
    off = [None] * len(units)
    started = time.perf_counter()
    batches = range(0, len(x), args.batch)

    def logits(label):
        outputs = []
        for batch, index in enumerate(batches, start=1):
            inputs = to_input(x[index:index + args.batch], device)
            outputs.append(model(inputs).float().cpu())
            if batch == 1 or batch % 20 == 0 or batch == len(batches):
                print(f"{label}: batch {batch}/{len(batches)}", flush=True)
        return torch.cat(outputs)

    def row(label, scores, blocks=(), token=None):
        error, kl = output_error(reference, scores)
        accuracy = float((scores.argmax(1) == y).float().mean() * 100)
        return {
            "model": MODEL, "split": args.split, "images": len(x), "bit": args.bit,
            "calib_seed": args.calib_seed, "condition": label,
            "promoted_blocks": " ".join(map(str, blocks)), "token_index": token,
            "top1_pct": accuracy, "logit_nmse": error, "logit_kl": kl,
            "block_token_mean_bits": 32 if label == "fp32" else args.bit + (8 - args.bit) * len(blocks) / (12 * 197),
        }

    try:
        print(f"{device}: calibrating {len(calibration)} images", flush=True)
        q.calibrate(to_input(calibration[i:i + args.batch], device) for i in range(0, len(calibration), args.batch))
        q.apply(off, off)
        reference = logits("fp32")
        rows = [row("fp32", reference)]
        predictions = {"labels": y.numpy(), "fp32": reference.argmax(1).numpy()}
        destination = args.out / f"{args.split}_w{args.bit}a{args.bit}_seed{args.calib_seed}.csv"
        for variant in args.variants:
            blocks, token = REGIONS[variant]
            activation = bit_list.copy()
            with ExitStack() as stack:
                for block in blocks:
                    index = indexes[f"block{block}"]
                    activation[index] = None
                    func = promote_token(q.a_table[args.bit][index], q.a_table[8][index], token)
                    stack.callback(units[index].out.register_forward_hook(func).remove)
                q.apply(bit_list, activation)
                scores = logits(variant)
                rows.append(row(variant, scores, blocks, token if blocks else None))
                predictions[variant] = scores.argmax(1).numpy()
            result = pd.DataFrame(rows)
            if "uniform" in result.condition.values:
                base = result.loc[result.condition == "uniform", "top1_pct"].iat[0]
                result["gain_over_uniform_pp"] = result.top1_pct - base
            result.to_csv(destination, index=False)
        np.savez_compressed(args.out / f"{args.split}_w{args.bit}a{args.bit}_seed{args.calib_seed}_predictions.npz", **predictions)
        print(f"{time.perf_counter()-started:.1f}s", flush=True)
        print(result[["condition", "top1_pct", "logit_nmse"]].to_string(index=False))
    finally:
        q.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("rank", "test"), default="rank")
    parser.add_argument("--n", type=int)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--bit", type=int, choices=(5, 6), default=5)
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--variants", nargs="+", choices=REGIONS, default=list(REGIONS))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "deit_token_causality" / "allocation")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
