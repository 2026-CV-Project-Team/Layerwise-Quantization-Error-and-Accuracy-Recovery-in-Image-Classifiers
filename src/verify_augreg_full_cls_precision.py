"""Test selective CLS A8 repair inside full AugReg W4A4 fake quantization.

All weights are W4 and block activations are A4. Selected CLS block-output
values are replaced by A8 values computed from that block's pre-A4 output.
Patch tokens remain A4. Storage figures are ideal packed estimates.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .exp_imagenet_48_sweep import row_bytes
from .imagenet_data import load_split, set_calib_seed
from .imagenet_models import deit_units, unit_param_counts
from .qualitative_augreg_outlier import prep
from .quant.quantizer import fake_quant_act
from .quant.units import UnitQuantizer


MODEL = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


def policies(width: int) -> dict[str, dict[int, list[int]]]:
    result = {
        "w4a4_shared": {},
        "a8_b7to10_all": {b: list(range(width)) for b in range(7, 11)},
        "a8_b6to11_all": {b: list(range(width)) for b in range(6, 12)},
        "a8_b0to3_all": {b: list(range(width)) for b in range(4)},
        "a8_all_cls": {b: list(range(width)) for b in range(12)},
    }
    if width > 41:
        result["a8_b7to10_c41"] = {b: [41] for b in range(7, 11)}
        result["a8_b0to3_c41"] = {b: [41] for b in range(4)}
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


@torch.inference_mode()
def run(args) -> None:
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    units = deit_units(model)
    q = UnitQuantizer(model, units)
    set_calib_seed(args.calib_seed)
    calib, _ = load_split("deit_tiny", "calib")
    if args.calibration_cache.exists():
        cached = json.loads(args.calibration_cache.read_text(encoding="utf-8"))
        if (cached["model"] != args.model or cached["seed"] != args.calib_seed
                or cached["images"] != len(calib)
                or cached.get("range_mode", "tensor") != args.range_mode):
            raise ValueError("Calibration cache belongs to another run")
        q.set_ranges([torch.tensor(bounds, device=device, dtype=torch.float32)
                      for bounds in cached["ranges"]])
    else:
        patch_min = torch.full((model.num_features,), float("inf"), device=device)
        patch_max = torch.full((model.num_features,), -float("inf"), device=device)

        def observe_patch(_module, _inputs, output):
            nonlocal patch_min, patch_max
            patch_min = torch.minimum(patch_min, output.amin(dim=(0, 1)))
            patch_max = torch.maximum(patch_max, output.amax(dim=(0, 1)))

        handle = model.patch_embed.register_forward_hook(observe_patch)
        try:
            ranges = list(q.calibrate(prep(calib[start:start + args.calib_batch], device, cfg)
                                      for start in range(0, len(calib), args.calib_batch)))
        finally:
            handle.remove()
        if args.range_mode == "channel_shared":
            table = pd.read_csv(args.channel_ranges).sort_values(["block", "channel"])
            expected = {(b, c) for b in range(12) for c in range(model.num_features)}
            if set(zip(table.block, table.channel)) != expected:
                raise ValueError("Channel calibration table is incomplete")
            low = torch.tensor(table.shared_min.to_numpy().reshape(12, model.num_features),
                               device=device, dtype=torch.float32)
            high = torch.tensor(table.shared_max.to_numpy().reshape(12, model.num_features),
                                device=device, dtype=torch.float32)
            ranges[0] = torch.stack([patch_min, patch_max]).reshape(2, 1, 1, -1)
            for b in range(12):
                ranges[b + 1] = torch.stack([low[b], high[b]]).reshape(2, 1, 1, -1)
            q.set_ranges(ranges)
        args.calibration_cache.parent.mkdir(parents=True, exist_ok=True)
        args.calibration_cache.write_text(json.dumps({"model": args.model,
            "seed": args.calib_seed, "images": len(calib), "range_mode": args.range_mode,
            "ranges": [bounds.tolist() for bounds in ranges]},
            separators=(",", ":")), encoding="utf-8")
    model_bytes = sum(row_bytes(model, units, [4] * len(units), unit_param_counts(units)))
    if args.range_mode == "channel_shared":
        model_bytes += sum((model.num_features - 1) * 8 for unit in units if unit.quant_act)
    chosen = policies(model.num_features)
    if args.policy_file is not None:
        supplied = json.loads(args.policy_file.read_text(encoding="utf-8"))
        for name, entry in supplied.items():
            if name in chosen or entry["mode"] != "mixed8":
                raise ValueError(f"Invalid custom policy: {name}")
            grouped = {}
            for block, channel in entry["positions"]:
                if not 0 <= block < 12 or not 0 <= channel < model.num_features:
                    raise ValueError(f"Invalid position in {name}: {(block, channel)}")
                grouped.setdefault(block, []).append(channel)
            if any(len(set(channels)) != len(channels) for channels in grouped.values()):
                raise ValueError(f"Duplicate position in {name}")
            chosen[name] = {block: sorted(channels) for block, channels in grouped.items()}
    if args.policies:
        unknown = set(args.policies) - set(chosen)
        if unknown:
            raise ValueError(f"Unknown policies: {sorted(unknown)}")
        chosen = {name: policy for name, policy in chosen.items() if name in args.policies}
    images, labels = load_split("deit_tiny", args.split)
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid image interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    stats = {name: {"correct": 0} for name in chosen}
    predictions = {name: [] for name in chosen} if args.save_predictions else None
    all_labels = [] if args.save_predictions else None
    processed = 0
    if progress_path.exists():
        record = json.loads(progress_path.read_text(encoding="utf-8"))
        if (record["split"] != args.split or record["offset"] != args.offset
                or record["n"] != args.n or record["calib_seed"] != args.calib_seed
                or set(record["stats"]) != set(chosen)):
            raise ValueError("Progress snapshot belongs to another run")
        processed, stats = record["processed"], record["stats"]
        if args.save_predictions:
            if "predictions" not in record or "labels" not in record:
                raise ValueError("Progress snapshot lacks per-image predictions")
            predictions, all_labels = record["predictions"], record["labels"]
            if (any(len(values) != processed for values in predictions.values())
                    or len(all_labels) != processed):
                raise ValueError("Per-image progress length does not match processed count")
    started = time.perf_counter()
    try:
        q.apply([4] * len(units), [4] * len(units))
        for start in range(processed, len(images), args.batch):
            end = min(start + args.batch, len(images))
            x = prep(images[start:end], device, cfg)
            y = labels[start:end].to(device)
            if args.save_predictions:
                all_labels.extend(y.cpu().tolist())
            for name, policy in chosen.items():
                if policy:
                    raw = {}
                    with ExitStack() as hooks:
                        for b, channels in policy.items():
                            unit = units[b + 1]

                            def capture(_module, _inputs, output, index=b):
                                raw[index] = output

                            def repair(_module, _inputs, output, index=b, selected=channels):
                                original = raw.pop(index)
                                high = q.a_table[8][index + 1]
                                if high[0].ndim:
                                    high = (high[0][0, 0, selected],
                                            high[1][0, 0, selected], high[2])
                                changed = output.clone()
                                changed[:, 0, selected] = fake_quant_act(
                                    original[:, 0, selected], *high)
                                return changed

                            hooks.callback(unit.out.register_forward_hook(capture, prepend=True).remove)
                            hooks.callback(unit.out.register_forward_hook(repair).remove)
                        pred = model(x).argmax(1)
                    if raw:
                        raise AssertionError("Unconsumed pre-A4 block output")
                else:
                    pred = model(x).argmax(1)
                stats[name]["correct"] += int(pred.eq(y).sum())
                if args.save_predictions:
                    predictions[name].extend(pred.cpu().tolist())
            if end % args.progress_every == 0 or end == len(images):
                record = {"split": args.split, "offset": args.offset, "n": args.n,
                          "calib_seed": args.calib_seed, "processed": end, "stats": stats}
                if args.save_predictions:
                    record["predictions"] = predictions
                    record["labels"] = all_labels
                temporary = progress_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(record), encoding="utf-8")
                temporary.replace(progress_path)
                print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    finally:
        q.remove()
    width = model.num_features
    total_cls = 12 * width
    full_activation_bits = (196 * width + 12 * 197 * width) * 4
    rows = []
    for name, policy in chosen.items():
        high_positions = sum(len(channels) for channels in policy.values())
        bits = 4 * (total_cls - high_positions) + 8 * high_positions
        activation_bits = full_activation_bits + 4 * high_positions
        extra_high_range_bytes = (8 * high_positions if args.range_mode == "channel_shared"
                                  else 8 * len(policy))
        rows.append({"policy": name, "split": args.split, "images": len(images),
                     "top1_pct": 100 * stats[name]["correct"] / len(images),
                     "estimated_model_bytes_w4a4": model_bytes + extra_high_range_bytes,
                     "cls_a8_positions": high_positions,
                     "cls_packed_bytes_per_image": (bits + 7) // 8,
                     "all_quantized_unit_output_bytes_per_image": (activation_bits + 7) // 8})
    write_csv(args.out / "summary.csv", rows)
    if args.save_predictions:
        write_csv(args.out / "per_image_predictions.csv", [
            {"image_index": args.offset + index, "label": all_labels[index],
             **{name: values[index] for name, values in predictions.items()}}
            for index in range(len(images))])
    (args.out / "run.json").write_text(json.dumps({"model": args.model,
        "calib_seed": args.calib_seed, "calib_images": len(calib),
        "range_mode": args.range_mode,
        "split": args.split, "offset": args.offset, "n": args.n,
        "conditions": {name: {str(b): "all" if len(channels) == width else channels
                             for b, channels in policy.items()}
                       for name, policy in chosen.items()},
        "intervention": "full W4A4; selected CLS block-output values replaced with A8 from pre-A4 output using per-tensor A8 range",
        "storage": "ideal packed model and unit-output estimates; runtime remains FP32 fake quantization",
        "saved_per_image_predictions": args.save_predictions,
        "elapsed_seconds_after_calibration": time.perf_counter() - started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["policy", "top1_pct", "estimated_model_bytes_w4a4",
                              "all_quantized_unit_output_bytes_per_image"]].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--calib-batch", type=int, default=128)
    parser.add_argument("--range-mode", choices=["tensor", "channel_shared"],
                        default="channel_shared")
    parser.add_argument("--channel-ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--calibration-cache", type=Path,
                        default=Path("results/augreg_full_cls_precision/calibration_ranges_channel_shared.json"))
    parser.add_argument("--split", choices=["rank", "test"], default="test")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=512)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--policy-file", type=Path,
                        help="JSON file of selected mixed8 block/channel positions")
    parser.add_argument("--out", type=Path, default=Path("results/augreg_full_cls_precision"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
