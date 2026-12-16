"""Causally repair block-8 submodule outputs after block-7 CLS41 damage."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


SOURCE, TARGET, CHANNEL = 7, 8, 41
STAGES = ("norm1", "attn", "norm2", "mlp")
CONDITIONS = (
    "corrupt", "norm1_other", "norm1_all", "attn_other", "attn_all",
    "norm2_other", "norm2_all", "mlp_other", "mlp_all",
    "norm1_and_norm2_other", "attn_and_mlp_other", "block8_other", "block8_all",
)


def restore_cls(output, reference, scope):
    changed = output.clone()
    if scope == "all":
        changed[:, 0] = reference[:, 0]
    elif scope == "other":
        changed[:, 0, :CHANNEL] = reference[:, 0, :CHANNEL]
        changed[:, 0, CHANNEL + 1:] = reference[:, 0, CHANNEL + 1:]
    else:
        raise ValueError(scope)
    return changed


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    ranges = pd.read_csv(args.ranges)
    row = ranges.loc[(ranges.block == SOURCE) & (ranges.channel == CHANNEL)]
    if len(row) != 1:
        raise ValueError("Missing calibration range")
    row = row.iloc[0]
    qparams = act_qparams(torch.tensor(float(row.shared_min), device=device),
                            torch.tensor(float(row.shared_max), device=device), 4)
    block = model.blocks[TARGET]
    stats = {name: {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0,
                    "logit_nmse_sum": 0.} for name in CONDITIONS}
    baseline_correct = 0
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for start in range(0, len(images), args.batch):
        end = min(start + args.batch, len(images))
        clean_stages = {}
        with ExitStack() as hooks:
            for stage in STAGES:
                def capture(_module, _input, output, key=stage):
                    clean_stages[key] = output.detach().clone()
                hooks.callback(getattr(block, stage).register_forward_hook(capture).remove)
            states, baseline = states_and_logits(model, prep(images[start:end], device, cfg))
        label = labels[start:end].to(device)
        base_pred = baseline.argmax(1)
        base_ok = base_pred.eq(label)
        baseline_correct += int(base_ok.sum())
        denominator = baseline.square().sum(1).clamp_min(1e-12)
        damaged = states[SOURCE].clone()
        damaged[:, 0, CHANNEL] = fake_quant_act(damaged[:, 0, CHANNEL], *qparams)
        for condition in CONDITIONS:
            with ExitStack() as hooks:
                for stage in STAGES:
                    if condition.startswith(stage + "_") or f"and_{stage}_" in condition:
                        scope = "all" if condition.endswith("_all") else "other"
                        def patch(_module, _input, output, key=stage, scope=scope):
                            return restore_cls(output, clean_stages[key], scope)
                        hooks.callback(getattr(block, stage).register_forward_hook(patch).remove)
                output = block(damaged)
            if condition.startswith("block8_"):
                scope = condition.removeprefix("block8_")
                output = restore_cls(output, states[TARGET], scope)
            logits = suffix(model, TARGET, output).float()
            pred = logits.argmax(1)
            ok = pred.eq(label)
            row_stats = stats[condition]
            row_stats["correct"] += int(ok.sum())
            row_stats["c2w"] += int((base_ok & ~ok).sum())
            row_stats["w2c"] += int((~base_ok & ok).sum())
            row_stats["changed"] += int((pred != base_pred).sum())
            row_stats["logit_nmse_sum"] += float(((logits-baseline).square().sum(1)/denominator).sum())
        if end % args.progress_every == 0 or end == len(images):
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = []
    for name, row in stats.items():
        rows.append({"condition": name, "images": len(images),
                     "baseline_top1_pct": 100*baseline_correct/len(images),
                     "top1_pct": 100*row["correct"]/len(images),
                     "recovery_pp_from_corrupt": 100*(row["correct"]-stats["corrupt"]["correct"])/len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     "mean_logit_nmse": row["logit_nmse_sum"]/len(images)})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": MODEL,
        "source_block": SOURCE, "target_block": TARGET, "channel": CHANNEL,
        "bits": 4, "offset": args.offset, "n": args.n,
        "conditions": CONDITIONS, "elapsed_seconds": time.perf_counter()-started},
        indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["condition", "top1_pct", "recovery_pp_from_corrupt"]].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranges", type=Path, default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/augreg_cls41_block8_stage_repair"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
