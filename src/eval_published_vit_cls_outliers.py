"""Held-out CLS-channel quantization check on independently published ViTs.

Calibrate shared and CLS-only A4 ranges on ImageNet train; screen each block's
largest CLS A4 error on rank images; evaluate selected channels on test images.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


BLOCKS = (7, 8, 9, 10, 11)


@torch.inference_mode()
def calibrate(model, images, device, cfg, batch):
    count, width = len(model.blocks), model.num_features
    low = torch.full((count, width), float("inf"), device=device)
    high = torch.full_like(low, -float("inf"))
    cls_low, cls_high = low.clone(), high.clone()
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start:start+batch], device, cfg))
        for block in BLOCKS:
            value = states[block]
            low[block] = torch.minimum(low[block], value.amin((0, 1)))
            high[block] = torch.maximum(high[block], value.amax((0, 1)))
            cls_low[block] = torch.minimum(cls_low[block], value[:, 0].amin(0))
            cls_high[block] = torch.maximum(cls_high[block], value[:, 0].amax(0))
    return low, high, cls_low, cls_high


@torch.inference_mode()
def rank_channels(model, images, ranges, device, cfg, batch):
    low, high, cls_low, cls_high = ranges
    width = model.num_features
    sums = {block: torch.zeros(width, device=device) for block in BLOCKS}
    zeros = {block: torch.zeros(width, device=device) for block in BLOCKS}
    cls_abs = {block: torch.zeros(width, device=device) for block in BLOCKS}
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start:start+batch], device, cfg))
        for block in BLOCKS:
            value = states[block][:, 0]
            quant = fake_quant_act(value, *act_qparams(low[block], high[block], 4))
            sums[block] += (quant-value).abs().sum(0)
            zeros[block] += quant.eq(0).sum(0)
            cls_abs[block] += value.abs().sum(0)
    rows = []
    for block in BLOCKS:
        shared_step = act_qparams(low[block], high[block], 4)[0]
        for channel in range(width):
            rows.append({"block": block, "channel": channel,
                         "rank_mean_abs_cls_error": float(sums[block][channel]/len(images)),
                         "rank_cls_zero_pct": float(100*zeros[block][channel]/len(images)),
                         "rank_mean_abs_cls": float(cls_abs[block][channel]/len(images)),
                         "shared_min": float(low[block, channel]),
                         "shared_max": float(high[block, channel]),
                         "cls_min": float(cls_low[block, channel]),
                         "cls_max": float(cls_high[block, channel]),
                         "shared_step_a4": float(shared_step[channel])})
    return pd.DataFrame(rows)


@torch.inference_mode()
def evaluate(model, images, labels, selections, ranges, device, cfg, batch):
    low, high, cls_low, cls_high = ranges
    policies = ["baseline"] + [f"b{b}_c{c}_{mode}"
                                for b, c in selections for mode in ("shared4", "separate4")]
    correct = {policy: 0 for policy in policies}
    zero_count = {policy: 0 for policy in policies if policy != "baseline"}
    error_sum = {policy: 0.0 for policy in policies if policy != "baseline"}
    prediction_changed = {policy: 0 for policy in policies if policy != "baseline"}
    predictions = []
    started = time.time()
    for start in range(0, len(images), batch):
        x = prep(images[start:start+batch], device, cfg)
        y = labels[start:start+batch].to(device)
        states, logits = states_and_logits(model, x)
        batch_pred = {"baseline": logits.argmax(1)}
        for block, channel in selections:
            source = states[block][:, 0, channel]
            for mode in ("shared4", "separate4"):
                lo, hi = ((low[block, channel], high[block, channel]) if mode == "shared4"
                          else (cls_low[block, channel], cls_high[block, channel]))
                changed = fake_quant_act(source, *act_qparams(lo, hi, 4))
                state = states[block].clone()
                state[:, 0, channel] = changed
                name = f"b{block}_c{channel}_{mode}"
                batch_pred[name] = suffix(model, block, state).argmax(1)
                zero_count[name] += int(changed.eq(0).sum())
                error_sum[name] += float((changed-source).abs().sum())
                prediction_changed[name] += int(batch_pred[name].ne(batch_pred["baseline"]).sum())
        for name, pred in batch_pred.items():
            correct[name] += int(pred.eq(y).sum())
        cpu = {k: v.cpu().tolist() for k, v in batch_pred.items()}
        labels_cpu = y.cpu().tolist()
        predictions.extend({"image_index": start+i, "label": labels_cpu[i],
                            **{k: v[i] for k, v in cpu.items()}}
                           for i in range(len(y)))
        if (start+len(y)) % 1000 < len(y):
            print(f"test {start+len(y)}/{len(images)}; {time.time()-started:.1f}s", flush=True)
    n = len(images)
    rows = [{"policy": name, "images": n, "top1_pct": 100*correct[name]/n,
             "drop_from_baseline_pp": 100*(correct["baseline"]-correct[name])/n,
             "cls_zero_pct": (100*zero_count[name]/n if name != "baseline" else np.nan),
             "mean_abs_cls_error": (error_sum[name]/n if name != "baseline" else np.nan),
             "prediction_changed_pct": (100*prediction_changed[name]/n
                                        if name != "baseline" else np.nan)}
            for name in policies]
    return pd.DataFrame(rows), pd.DataFrame(predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("deit_tiny_patch16_224.fb_in1k",
                                      "deit3_small_patch16_224.fb_in1k"), required=True)
    p.add_argument("--calib-n", type=int, default=2048)
    p.add_argument("--rank-n", type=int, default=500)
    p.add_argument("--test-n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(a.model, pretrained=True).to(device).eval()
    cfg = model.pretrained_cfg
    calibration, _ = load_split("deit_tiny", "calib")
    ranking, _ = load_split("deit_tiny", "rank")
    test, labels = load_split("deit_tiny", "test")
    calibration, ranking, test, labels = (calibration[:a.calib_n], ranking[:a.rank_n],
                                           test[:a.test_n], labels[:a.test_n])
    print("calibrating", a.model, flush=True)
    ranges = calibrate(model, calibration, device, cfg, a.batch)
    print("ranking all channels", flush=True)
    ranking_table = rank_channels(model, ranking, ranges, device, cfg, a.batch)
    ranking_table.to_csv(a.out / "channel_rank.csv", index=False)
    selections = {(block, 41) for block in BLOCKS}
    for block in (7, 8, 9, 10):
        top = ranking_table[ranking_table.block == block].nlargest(1, "rank_mean_abs_cls_error")
        selections.add((block, int(top.iloc[0].channel)))
    selections = sorted(selections)
    (a.out / "selection.json").write_text(json.dumps([
        {"block": b, "channel": c,
         "reason": ("fixed_channel_41" if c == 41 else "rank_max_cls_error")}
        for b, c in selections], indent=2), encoding="utf-8")
    print("held-out test selections", selections, flush=True)
    summary, predictions = evaluate(model, test, labels, selections, ranges,
                                    device, cfg, a.batch)
    summary.to_csv(a.out / "summary.csv", index=False)
    predictions.to_csv(a.out / "per_image_predictions.csv", index=False)
    (a.out / "run.json").write_text(json.dumps({"model": a.model,
        "calibration_images": len(calibration), "rank_images": len(ranking),
        "test_images": len(test), "selections": selections,
        "weights_and_other_activations": "FP32", "quantizer": "one CLS channel A4",
        "selection": "maximum mean absolute CLS A4 error on rank, by block"}, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
