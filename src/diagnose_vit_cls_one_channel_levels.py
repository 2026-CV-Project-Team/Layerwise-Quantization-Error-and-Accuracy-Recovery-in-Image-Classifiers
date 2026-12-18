"""Record FP32, A4, and A8 values for one CLS block-output channel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--ranges", type=Path, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--channel", type=int, required=True)
    p.add_argument("--split", choices=["rank", "test"], default="test")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--background-all4", action="store_true",
                   help="Quantize CLS at preceding blocks as in the all-CLS-A4 policy")
    p.add_argument("--restore-block", type=int,
                   help="Preceding block whose one CLS channel is A8 in the A4 background")
    p.add_argument("--restore-channel", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    device = pick_device()
    model = timm.create_model(a.model, pretrained=True).eval().to(device)
    table = pd.read_csv(a.ranges)
    row = table[(table.block == a.block) & (table.channel == a.channel)]
    if len(row) != 1:
        raise ValueError("Calibration row missing or duplicated")
    low = torch.tensor(float(row.iloc[0].shared_min), device=device)
    high = torch.tensor(float(row.iloc[0].shared_max), device=device)
    q4 = act_qparams(low, high, 4)
    q8 = act_qparams(low, high, 8)
    handles = []
    if (a.restore_block is None) != (a.restore_channel is None):
        raise ValueError("Restore block and channel must be specified together")
    if a.restore_block is not None and not a.background_all4:
        raise ValueError("Selective restoration requires --background-all4")
    if a.background_all4:
        blocks, width = len(model.blocks), model.num_features
        if len(table) != blocks * width:
            raise ValueError("Incomplete calibration table")
        if (a.restore_block is not None and
                (not 0 <= a.restore_block < a.block or not 0 <= a.restore_channel < width)):
            raise ValueError("Restore position must precede the measured block")
        ordered = table.sort_values(["block", "channel"])
        lows = torch.tensor(ordered.shared_min.to_numpy().reshape(blocks, width),
                            device=device, dtype=torch.float32)
        highs = torch.tensor(ordered.shared_max.to_numpy().reshape(blocks, width),
                             device=device, dtype=torch.float32)
        scales, zeros, qmax = act_qparams(lows, highs, 4)
        scales8, zeros8, qmax8 = act_qparams(lows, highs, 8)
        for block_id in range(a.block):
            def quantize(_module, _inputs, output, index=block_id):
                changed = output.clone()
                changed[:, 0] = fake_quant_act(output[:, 0], scales[index], zeros[index], qmax)
                if index == a.restore_block:
                    channel = a.restore_channel
                    changed[:, 0, channel] = fake_quant_act(
                        output[:, 0, channel], scales8[index, channel],
                        zeros8[index, channel], qmax8)
                return changed
            handles.append(model.blocks[block_id].register_forward_hook(quantize))
    images, _ = load_split("deit_tiny", a.split)
    if a.n < 1 or a.offset < 0 or a.offset + a.n > len(images):
        raise ValueError("Invalid image interval")
    records = []
    try:
        for start in range(a.offset, a.offset + a.n, a.batch):
            end = min(start + a.batch, a.offset + a.n)
            states, _ = states_and_logits(model, prep(images[start:end], device, model.pretrained_cfg))
            original = states[a.block][:, 0, a.channel].float()
            v4 = fake_quant_act(original, *q4)
            v8 = fake_quant_act(original, *q8)
            values = torch.stack((original, v4, v8), dim=1).cpu().numpy()
            records.extend({"image_index": i, "pre_quant": float(x), "a4": float(y), "a8": float(z),
                            "abs_error_a4": abs(float(x-y)), "abs_error_a8": abs(float(x-z))}
                           for i, (x, y, z) in zip(range(start, end), values))
            if (end - a.offset) % 512 < a.batch or end == a.offset + a.n:
                print(f"{end-a.offset}/{a.n}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    a.out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(records)
    data.to_csv(a.out / "per_image_values.csv", index=False)
    summary = {"model": a.model, "block": a.block, "channel": a.channel,
               "split": a.split, "offset": a.offset, "images": a.n,
               "background_all4": a.background_all4,
               "restore_block": a.restore_block, "restore_channel": a.restore_channel,
               "shared_min": float(low), "shared_max": float(high),
               "a4_step": float(q4[0]), "a8_step": float(q8[0]),
               "mean_abs_error_a4": float(data.abs_error_a4.mean()),
               "mean_abs_error_a8": float(data.abs_error_a8.mean()),
               "fraction_a8_closer": float((data.abs_error_a8 < data.abs_error_a4).mean()),
               "fraction_a4_a8_same": float((data.a4 == data.a8).mean()),
               "a4_levels": sorted(data.a4.unique().tolist()),
               "a8_level_count": int(data.a8.nunique())}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
