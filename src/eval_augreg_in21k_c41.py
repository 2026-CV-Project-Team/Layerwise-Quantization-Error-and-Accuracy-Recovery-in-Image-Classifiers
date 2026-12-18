"""Check channel-41 quantization in ViT-Tiny AugReg before ImageNet-1k fine-tuning.

ImageNet-21k labels are unavailable here, so this reports prediction agreement
and logit changes against the original 21k model, not ImageNet-1k accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import timm
import torch

from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


MODEL = "vit_tiny_patch16_224.augreg_in21k"
BLOCKS = tuple(range(6, 12))
CHANNEL = 41


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calib-n", type=int, default=2048)
    p.add_argument("--test-n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(MODEL, pretrained=True).to(device).eval()
    cfg = model.pretrained_cfg
    calib, _ = load_split("deit_tiny", "calib")
    test, _ = load_split("deit_tiny", "test")
    calib, test = calib[:a.calib_n], test[:a.test_n]
    low = torch.full((len(model.blocks),), float("inf"), device=device)
    high = torch.full_like(low, -float("inf"))
    cls_low, cls_high = low.clone(), high.clone()
    for start in range(0, len(calib), a.batch):
        states, _ = states_and_logits(model, prep(calib[start:start+a.batch], device, cfg))
        for block in BLOCKS:
            value = states[block][:, :, CHANNEL]
            low[block] = torch.minimum(low[block], value.min())
            high[block] = torch.maximum(high[block], value.max())
            cls_low[block] = torch.minimum(cls_low[block], value[:, 0].min())
            cls_high[block] = torch.maximum(cls_high[block], value[:, 0].max())
    pd.DataFrame([{"block": b, "shared_min": float(low[b]), "shared_max": float(high[b]),
                   "cls_min": float(cls_low[b]), "cls_max": float(cls_high[b]),
                   "shared_step_a4": float(act_qparams(low[b], high[b], 4)[0])}
                  for b in BLOCKS]).to_csv(a.out / "ranges.csv", index=False)
    sums = {(b, mode): {"changed": 0, "zero": 0, "nmse": 0.0} for b in BLOCKS
            for mode in ("shared4", "separate4", "zero")}
    total = 0
    for start in range(0, len(test), a.batch):
        states, baseline = states_and_logits(model, prep(test[start:start+a.batch], device, cfg))
        original_pred = baseline.argmax(1)
        norm = baseline.square().sum(1).clamp_min(1e-12)
        for block in BLOCKS:
            source = states[block][:, 0, CHANNEL]
            for mode in ("shared4", "separate4", "zero"):
                if mode == "zero":
                    changed_value = torch.zeros_like(source)
                else:
                    lo, hi = ((low[block], high[block]) if mode == "shared4"
                              else (cls_low[block], cls_high[block]))
                    changed_value = fake_quant_act(source, *act_qparams(lo, hi, 4))
                changed = states[block].clone()
                changed[:, 0, CHANNEL] = changed_value
                logits = suffix(model, block, changed)
                row = sums[block, mode]
                row["changed"] += int(logits.argmax(1).ne(original_pred).sum())
                row["zero"] += int(changed_value.eq(0).sum())
                row["nmse"] += float(((logits-baseline).square().sum(1)/norm).sum())
        total += len(original_pred)
        if total % 500 < a.batch:
            print(f"21k checkpoint: {total}/{len(test)}", flush=True)
    rows = [{"block": b, "mode": mode, "images": total,
             "prediction_changed_pct": 100 * sums[b, mode]["changed"] / total,
             "cls_zero_pct": 100 * sums[b, mode]["zero"] / total,
             "logit_nmse": sums[b, mode]["nmse"] / total}
            for b in BLOCKS for mode in ("shared4", "separate4", "zero")]
    pd.DataFrame(rows).to_csv(a.out / "summary.csv", index=False)
    (a.out / "run.json").write_text(json.dumps({"model": MODEL,
       "training_dataset": "ImageNet-21k", "evaluation_images": "ImageNet-1k test inputs",
       "calibration_images": len(calib), "test_images": total,
       "accuracy_available": False, "other_values": "FP32",
       "intervention": "one CLS channel 41 A4 or zero"}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
