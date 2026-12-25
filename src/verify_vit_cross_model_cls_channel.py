"""Compare a selected CLS-channel quantization effect across ViT checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


CONDITIONS = ("baseline", "shared4", "separate4", "zero")


@torch.inference_mode()
def calibrate(model, images, device, cfg, block, channel, batch):
    shared_min, shared_max = float("inf"), float("-inf")
    cls_min, cls_max = float("inf"), float("-inf")
    for start in range(0, len(images), batch):
        states, _ = states_and_logits(model, prep(images[start:start + batch], device, cfg))
        values = states[block][:, :, channel]
        cls = values[:, 0]
        shared_min = min(shared_min, float(values.min()))
        shared_max = max(shared_max, float(values.max()))
        cls_min = min(cls_min, float(cls.min()))
        cls_max = max(cls_max, float(cls.max()))
    return {"shared": [shared_min, shared_max], "cls": [cls_min, cls_max],
            "calibration_images": len(images)}


def load_calibration(path, model_name, block, channel):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("model") != model_name or record.get("block") != block or record.get("channel") != channel:
        raise ValueError("Calibration file model, block, or channel does not match")
    if "shared" in record:
        return record
    return {"model": model_name, "block": block, "channel": channel,
            "shared": record["shared_calibration_range"],
            "cls": record["cls_only_calibration_range"],
            "calibration_images": record["calibration_images"]}


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    if args.block < 0 or args.block >= len(model.blocks) or args.channel < 0 or args.channel >= model.num_features:
        raise ValueError("Invalid block or channel")
    cfg = model.pretrained_cfg
    args.out.mkdir(parents=True, exist_ok=True)
    if args.calibration:
        ranges = load_calibration(args.calibration, args.model, args.block, args.channel)
    else:
        set_calib_seed(args.calib_seed)
        calibration, _ = load_split("deit_tiny", "calib")
        ranges = calibrate(model, calibration, device, cfg, args.block, args.channel, args.batch)
        ranges.update(model=args.model, block=args.block, channel=args.channel,
                      calibration_seed=args.calib_seed)
    (args.out / "calibration.json").write_text(json.dumps(ranges, indent=2), encoding="utf-8")
    qparams = {}
    for name in ("shared", "cls"):
        bounds = ranges[name]
        qparams[name] = act_qparams(torch.tensor(bounds[0], device=device),
                                   torch.tensor(bounds[1], device=device), 4)
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    stats = {name: {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0,
                    "logit_nmse_sum": 0., "cls_abs_error_sum": 0., "cls_zero": 0}
             for name in CONDITIONS}
    started = time.perf_counter()
    for start in range(0, len(images), args.batch):
        end = min(start + args.batch, len(images))
        x = prep(images[start:end], device, cfg)
        states, baseline = states_and_logits(model, x)
        if start == 0:
            reference = model(x)
            if not torch.equal(reference.argmax(1), baseline.argmax(1)):
                raise AssertionError("Split forward does not match full model")
        label = labels[start:end].to(device)
        base_pred = baseline.argmax(1)
        base_ok = base_pred.eq(label)
        denom = baseline.square().sum(1).clamp_min(1e-12)
        state = states[args.block]
        original = state[:, 0, args.channel]
        for condition in CONDITIONS:
            if condition == "baseline":
                logits = baseline
                changed_value = original
            else:
                changed = state.clone()
                if condition == "zero":
                    changed_value = torch.zeros_like(original)
                else:
                    key = "shared" if condition == "shared4" else "cls"
                    changed_value = fake_quant_act(original, *qparams[key])
                changed[:, 0, args.channel] = changed_value
                logits = suffix(model, args.block, changed)
            prediction = logits.argmax(1)
            correct = prediction.eq(label)
            row = stats[condition]
            row["correct"] += int(correct.sum())
            row["c2w"] += int((base_ok & ~correct).sum())
            row["w2c"] += int((~base_ok & correct).sum())
            row["changed"] += int((prediction != base_pred).sum())
            row["logit_nmse_sum"] += float(((logits-baseline).square().sum(1)/denom).sum())
            row["cls_abs_error_sum"] += float((changed_value-original).abs().sum())
            row["cls_zero"] += int(changed_value.eq(0).sum())
        if end % args.progress_every == 0 or end == len(images):
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    baseline_correct = stats["baseline"]["correct"]
    rows = []
    for condition, row in stats.items():
        rows.append({"model": args.model, "block": args.block, "channel": args.channel,
                     "condition": condition, "images": len(images),
                     "baseline_top1_pct": 100*baseline_correct/len(images),
                     "top1_pct": 100*row["correct"]/len(images),
                     "drop_pp": 100*(baseline_correct-row["correct"])/len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     "mean_logit_nmse": row["logit_nmse_sum"]/len(images),
                     "mean_cls_abs_error": row["cls_abs_error_sum"]/len(images),
                     "cls_zero_pct": 100*row["cls_zero"]/len(images)})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": args.model, "block": args.block,
        "channel": args.channel, "offset": args.offset, "n": args.n,
        "calibration_source": str(args.calibration) if args.calibration else "train calib",
        "calibration_seed": args.calib_seed, "elapsed_seconds": time.perf_counter()-started},
        indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["condition", "top1_pct", "drop_pp", "cls_zero_pct"]].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="vit_small_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--block", type=int, default=6)
    p.add_argument("--channel", type=int, default=202)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/vit_small_augreg_cls202_local"))
    args = p.parse_args()
    if args.calibration and not args.calibration.exists():
        p.error("Calibration file does not exist")
    run(args)


if __name__ == "__main__":
    main()
