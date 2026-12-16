"""Locate where block-7 CLS channel-41 damage spreads inside later ViT blocks."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits


SOURCE = 7
CHANNEL = 41
STAGES = ("input", "norm1", "attn", "norm2", "mlp", "output")


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    images, _ = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images = images[args.offset:args.offset + args.n]
    ranges = pd.read_csv(args.ranges)
    row = ranges.loc[(ranges.block == SOURCE) & (ranges.channel == CHANNEL)]
    if len(row) != 1:
        raise ValueError("Missing calibration range")
    row = row.iloc[0]
    qparams = act_qparams(torch.tensor(float(row.shared_min), device=device),
                            torch.tensor(float(row.shared_max), device=device), 4)
    captures = {}
    aggregates = defaultdict(lambda: {"images": 0, "cls41_abs_sum": 0.,
                                      "cls_other_sq_sum": 0., "cls_other_count": 0,
                                      "patch_sq_sum": 0., "patch_count": 0})

    def capture(block, stage):
        def hook(_module, _inputs, output):
            captures[(block, stage)] = output.detach().float().clone()
        return hook

    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ExitStack() as stack:
        for b in range(SOURCE + 1, len(model.blocks)):
            block = model.blocks[b]
            for stage in ("norm1", "attn", "norm2", "mlp"):
                stack.callback(getattr(block, stage).register_forward_hook(capture(b, stage)).remove)
        for start in range(0, len(images), args.batch):
            end = min(start + args.batch, len(images))
            states, _ = states_and_logits(model, prep(images[start:end], device, cfg))
            clean = {key: value for key, value in captures.items()}
            captures.clear()
            damaged = states[SOURCE].clone()
            damaged[:, 0, CHANNEL] = fake_quant_act(damaged[:, 0, CHANNEL], *qparams)
            for b in range(SOURCE + 1, len(model.blocks)):
                def add(stage, bad, good):
                    delta = bad - good
                    item = aggregates[b, stage]
                    item["images"] += end - start
                    item["cls41_abs_sum"] += float(delta[:, 0, CHANNEL].abs().sum())
                    item["cls_other_sq_sum"] += float(delta[:, 0, :CHANNEL].square().sum() +
                                                       delta[:, 0, CHANNEL + 1:].square().sum())
                    item["cls_other_count"] += (end - start) * (model.num_features - 1)
                    item["patch_sq_sum"] += float(delta[:, 1:].square().sum())
                    item["patch_count"] += delta[:, 1:].numel()

                add("input", damaged, states[b - 1])
                damaged = model.blocks[b](damaged)
                for stage in ("norm1", "attn", "norm2", "mlp"):
                    add(stage, captures[b, stage], clean[b, stage])
                add("output", damaged, states[b])
            captures.clear()
            if end % args.progress_every == 0 or end == len(images):
                print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = []
    for (block, stage), item in aggregates.items():
        rows.append({"block": block, "stage": stage, "images": item["images"],
                     "mean_cls41_abs_error": item["cls41_abs_sum"]/item["images"],
                     "cls_other_rms_error": (item["cls_other_sq_sum"]/item["cls_other_count"])**.5,
                     "patch_rms_error": (item["patch_sq_sum"]/item["patch_count"])**.5})
    frame = pd.DataFrame(rows)
    frame["stage"] = pd.Categorical(frame.stage, categories=STAGES, ordered=True)
    frame.sort_values(["block", "stage"]).to_csv(args.out, index=False)
    args.out.with_suffix(".json").write_text(json.dumps({"model": MODEL,
        "source_block": SOURCE, "source_channel": CHANNEL, "bits": 4,
        "offset": args.offset, "n": args.n,
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranges", type=Path, default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/augreg_cls41_stage_trajectory.csv"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
