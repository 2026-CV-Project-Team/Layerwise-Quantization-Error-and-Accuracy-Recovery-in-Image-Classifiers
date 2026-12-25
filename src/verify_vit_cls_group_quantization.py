"""Test whether many small CLS channel errors accumulate across ViT blocks."""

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
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    blocks_count, width = len(model.blocks), model.num_features
    expected = {(b, c) for b in range(blocks_count) for c in range(width)}
    if set(zip(table.block, table.channel)) != expected:
        raise ValueError("Calibration table must cover every block and channel")
    lo = torch.tensor(table.shared_min.to_numpy().reshape(blocks_count, width),
                      device=device, dtype=torch.float32)
    hi = torch.tensor(table.shared_max.to_numpy().reshape(blocks_count, width),
                      device=device, dtype=torch.float32)
    scale, zero, qmax = act_qparams(lo, hi, 4)
    focus = sorted(set(args.blocks))
    if any(b < 0 or b >= blocks_count for b in focus):
        raise ValueError("Invalid block")
    conditions = {"baseline": ()}
    conditions.update({f"block{b}": (b,) for b in focus})
    conditions["focus_all"] = tuple(focus)
    conditions["all_blocks"] = tuple(range(blocks_count))
    if len(conditions) != len(focus) + 3:
        raise AssertionError("Duplicate condition name")
    stats = {key: {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0,
                   "nmse_sum": 0.} for key in conditions}
    images, labels = load_split("deit_tiny", "test")
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid test interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    processed = 0
    if progress_path.exists():
        record = json.loads(progress_path.read_text(encoding="utf-8"))
        if (record["model"] != args.model or record["n"] != args.n
                or record["offset"] != args.offset or record["blocks"] != focus
                or set(record["stats"]) != set(conditions)):
            raise ValueError("Progress snapshot belongs to a different run")
        processed = record["processed"]
        stats = record["stats"]
    started = time.perf_counter()
    for start in range(processed, len(images), args.batch):
        end = min(start + args.batch, len(images))
        x = prep(images[start:end], device, cfg)
        label = labels[start:end].to(device)
        baseline = model(x).float()
        base_pred = baseline.argmax(1)
        base_ok = base_pred.eq(label)
        denominator = baseline.square().sum(1).clamp_min(1e-12)
        for name, selected in conditions.items():
            if name == "baseline":
                logits = baseline
            else:
                with ExitStack() as hooks:
                    for block in selected:
                        def quantize_cls(_module, _inputs, output, index=block):
                            changed = output.clone()
                            changed[:, 0] = fake_quant_act(
                                output[:, 0], scale[index], zero[index], qmax)
                            return changed
                        hooks.callback(model.blocks[block].register_forward_hook(quantize_cls).remove)
                    logits = model(x).float()
            pred = logits.argmax(1)
            ok = pred.eq(label)
            row = stats[name]
            row["correct"] += int(ok.sum())
            row["c2w"] += int((base_ok & ~ok).sum())
            row["w2c"] += int((~base_ok & ok).sum())
            row["changed"] += int((pred != base_pred).sum())
            row["nmse_sum"] += float(((logits-baseline).square().sum(1)/denominator).sum())
        if end % args.progress_every == 0 or end == len(images):
            record = {"model": args.model, "n": args.n, "offset": args.offset,
                      "blocks": focus, "processed": end, "stats": stats}
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            temporary.replace(progress_path)
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    baseline_correct = stats["baseline"]["correct"]
    rows = []
    for name, selected in conditions.items():
        row = stats[name]
        rows.append({"condition": name, "quantized_blocks": ",".join(map(str, selected)),
                     "images": len(images), "baseline_top1_pct": 100*baseline_correct/len(images),
                     "top1_pct": 100*row["correct"]/len(images),
                     "drop_pp": 100*(baseline_correct-row["correct"])/len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     "mean_logit_nmse": row["nmse_sum"]/len(images)})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": args.model,
        "range_source": str(args.ranges), "bits": 4,
        "intervention": "all CLS channels at selected block outputs; per-channel shared min-max; weights and patch tokens FP32",
        "focus_blocks": focus, "offset": args.offset, "n": args.n,
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["condition", "top1_pct", "drop_pp"]].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="deit_tiny_patch16_224")
    p.add_argument("--ranges", type=Path,
                   default=Path("results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv"))
    p.add_argument("--blocks", nargs="+", type=int, default=[8, 9, 10, 11])
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--progress-every", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("results/deit_tiny_cls_group_quantization"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
