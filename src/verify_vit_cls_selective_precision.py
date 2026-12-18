"""Compare selective CLS-channel A4/FP32 policies at matched activation budgets.

The forward pass uses fake quantization, so runtime tensors remain FP32. Storage
columns are packed-bit estimates for CLS block-output states, not measured RAM.
Patch tokens and model weights stay FP32 in this local causal experiment.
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
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act


def policies(blocks: int, width: int) -> dict[str, dict]:
    result = {
        "fp32": {"mode": "fp32", "positions": []},
        "all_cls4": {"mode": "all4", "positions": []},
        "all_cls8": {"mode": "all8", "positions": []},
    }
    if blocks != 12 or width != 192:
        return result
    result.update({
        "quantize_b7_c41_only": {"mode": "single4", "positions": [(7, 41)]},
        "restore_b7_c41": {"mode": "all4", "positions": [(7, 41)]},
        "restore_b7to10_c41": {"mode": "all4", "positions": [(b, 41) for b in range(7, 11)]},
        "restore_b0to3_c41": {"mode": "all4", "positions": [(b, 41) for b in range(4)]},
        "restore_b7to10_c34": {"mode": "all4", "positions": [(b, 34) for b in range(7, 11)]},
        "restore_b7_all_channels": {"mode": "all4", "positions": [(7, c) for c in range(width)]},
        "a8_b7to10_c41": {"mode": "mixed8", "positions": [(b, 41) for b in range(7, 11)]},
        "a8_b7to10_all": {"mode": "mixed8", "positions": [(b, c) for b in range(7, 11) for c in range(width)]},
        "a8_b0to3_all": {"mode": "mixed8", "positions": [(b, c) for b in range(4) for c in range(width)]},
        "a8_b7to11_all": {"mode": "mixed8", "positions": [(b, c) for b in range(7, 12) for c in range(width)]},
        "a8_b6to11_all": {"mode": "mixed8", "positions": [(b, c) for b in range(6, 12) for c in range(width)]},
        "a8_b5to11_all": {"mode": "mixed8", "positions": [(b, c) for b in range(5, 12) for c in range(width)]},
        "a8_b4to11_all": {"mode": "mixed8", "positions": [(b, c) for b in range(4, 12) for c in range(width)]},
    })
    return result


def storage(policy: dict, blocks: int, width: int, model_weight_bytes: int) -> dict:
    total = blocks * width
    mode, count = policy["mode"], len(policy["positions"])
    if mode == "fp32":
        four_bit, eight_bit, fp32 = 0, 0, total
    elif mode == "single4":
        four_bit, eight_bit, fp32 = count, 0, total - count
    elif mode == "all8":
        four_bit, eight_bit, fp32 = 0, total, 0
    elif mode == "mixed8":
        four_bit, eight_bit, fp32 = total - count, count, 0
    else:
        four_bit, eight_bit, fp32 = total - count, 0, count
    bits = 4 * four_bit + 8 * eight_bit + 32 * fp32
    return {"cls_a4_positions": four_bit, "cls_a8_positions": eight_bit,
            "cls_fp32_positions": fp32,
            "cls_packed_bits_per_image": bits,
            "cls_packed_bytes_per_image": (bits + 7) // 8,
            "model_weight_bytes_fp32": model_weight_bytes}


def compact_policy(policy: dict, width: int) -> dict:
    grouped = {}
    for block, channel in policy["positions"]:
        grouped.setdefault(str(block), []).append(channel)
    return {"mode": policy["mode"],
            "blocks": {block: "all" if len(channels) == width else channels
                       for block, channels in grouped.items()}}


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
    blocks, width = len(model.blocks), model.num_features
    options = policies(blocks, width)
    if args.policy_file is not None:
        supplied = json.loads(args.policy_file.read_text(encoding="utf-8"))
        for name, entry in supplied.items():
            if name in options:
                raise ValueError(f"Policy name collides with a built-in policy: {name}")
            mode = entry["mode"]
            if mode not in ("all4", "all8", "single4", "mixed8", "fp32"):
                raise ValueError(f"Invalid policy mode: {mode}")
            if "positions" in entry:
                positions = [tuple(pair) for pair in entry["positions"]]
            else:
                positions = [(int(block), channel)
                             for block, channels in entry["blocks"].items()
                             for channel in (range(width) if channels == "all" else channels)]
            if (len(set(positions)) != len(positions)
                    or any(not 0 <= block < blocks or not 0 <= channel < width
                           for block, channel in positions)):
                raise ValueError(f"Invalid or duplicate positions in {name}")
            options[name] = {"mode": mode, "positions": positions}
    if args.policies:
        unknown = set(args.policies) - set(options)
        if unknown:
            raise ValueError(f"Unknown policies: {sorted(unknown)}")
        options = {name: policy for name, policy in options.items()
                   if name == "fp32" or name in args.policies}
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    expected = {(b, c) for b in range(blocks) for c in range(width)}
    if set(zip(table.block, table.channel)) != expected:
        raise ValueError("Calibration table must cover every block and channel")
    low = torch.tensor(table.shared_min.to_numpy().reshape(blocks, width),
                       device=device, dtype=torch.float32)
    high = torch.tensor(table.shared_max.to_numpy().reshape(blocks, width),
                        device=device, dtype=torch.float32)
    scale, zero, qmax = act_qparams(low, high, 4)
    scale8, zero8, qmax8 = act_qparams(low, high, 8)
    images, labels = load_split("deit_tiny", args.split)
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid image interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    stats = {name: {"correct": 0, "c2w": 0, "w2c": 0, "changed": 0}
             for name in options}
    predictions = {name: [] for name in options} if args.save_predictions else None
    all_labels = [] if args.save_predictions else None
    processed = 0
    if progress_path.exists():
        record = json.loads(progress_path.read_text(encoding="utf-8"))
        if (record["model"] != args.model or record["split"] != args.split
                or record["offset"] != args.offset or record["n"] != args.n
                or set(record["stats"]) != set(options)):
            raise ValueError("Progress snapshot belongs to another run")
        processed, stats = record["processed"], record["stats"]
        if args.save_predictions:
            if "predictions" not in record or "labels" not in record:
                raise ValueError("Progress snapshot lacks per-image predictions")
            predictions, all_labels = record["predictions"], record["labels"]
            if any(len(values) != processed for values in predictions.values()) or len(all_labels) != processed:
                raise ValueError("Per-image progress length does not match processed count")
    weights = sum(parameter.numel() * parameter.element_size()
                  for parameter in model.parameters())
    started = time.perf_counter()
    for start in range(processed, len(images), args.batch):
        end = min(start + args.batch, len(images))
        x = prep(images[start:end], device, cfg)
        label = labels[start:end].to(device)
        if args.save_predictions:
            all_labels.extend(label.cpu().tolist())
        baseline_logits = model(x)
        baseline_pred = baseline_logits.argmax(1)
        baseline_ok = baseline_pred.eq(label)
        for name, policy in options.items():
            if name == "fp32":
                prediction = baseline_pred
            else:
                selected = set(policy["positions"])
                with ExitStack() as hooks:
                    for b, block in enumerate(model.blocks):
                        if policy["mode"] == "single4" and not any(pos[0] == b for pos in selected):
                            continue
                        protected = [c for block_index, c in selected if block_index == b]

                        def change(_module, _inputs, output, index=b, keep=protected):
                            changed = output.clone()
                            if policy["mode"] == "single4":
                                for channel in keep:
                                    changed[:, 0, channel] = fake_quant_act(
                                        output[:, 0, channel], scale[index, channel],
                                        zero[index, channel], qmax)
                            elif policy["mode"] == "all8":
                                changed[:, 0] = fake_quant_act(
                                    output[:, 0], scale8[index], zero8[index], qmax8)
                            else:
                                changed[:, 0] = fake_quant_act(
                                    output[:, 0], scale[index], zero[index], qmax)
                                if keep:
                                    if policy["mode"] == "mixed8":
                                        changed[:, 0, keep] = fake_quant_act(
                                            output[:, 0, keep], scale8[index, keep],
                                            zero8[index, keep], qmax8)
                                    else:
                                        changed[:, 0, keep] = output[:, 0, keep]
                            return changed

                        hooks.callback(block.register_forward_hook(change).remove)
                    prediction = model(x).argmax(1)
            correct = prediction.eq(label)
            row = stats[name]
            row["correct"] += int(correct.sum())
            row["c2w"] += int((baseline_ok & ~correct).sum())
            row["w2c"] += int((~baseline_ok & correct).sum())
            row["changed"] += int((prediction != baseline_pred).sum())
            if args.save_predictions:
                predictions[name].extend(prediction.cpu().tolist())
        if end % args.progress_every == 0 or end == len(images):
            record = {"model": args.model, "split": args.split, "offset": args.offset,
                      "n": args.n, "processed": end, "stats": stats}
            if args.save_predictions:
                record["predictions"] = predictions
                record["labels"] = all_labels
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            temporary.replace(progress_path)
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    base_correct = stats["fp32"]["correct"]
    rows = []
    for name, policy in options.items():
        row = stats[name]
        rows.append({"policy": name, "split": args.split, "images": len(images),
                     "top1_pct": 100 * row["correct"] / len(images),
                     "drop_from_fp32_pp": 100 * (base_correct - row["correct"]) / len(images),
                     "correct_to_wrong": row["c2w"], "wrong_to_correct": row["w2c"],
                     "prediction_changed": row["changed"],
                     **storage(policy, blocks, width, weights)})
    write_csv(args.out / "summary.csv", rows)
    if args.save_predictions:
        write_csv(args.out / "per_image_predictions.csv", [
            {"image_index": args.offset + index, "label": all_labels[index],
             **{name: values[index] for name, values in predictions.items()}}
            for index in range(len(images))])
    (args.out / "run.json").write_text(json.dumps({"model": args.model,
        "ranges": str(args.ranges), "split": args.split, "offset": args.offset,
        "n": args.n, "bits": 4,
        "policies": {name: compact_policy(policy, width) for name, policy in options.items()},
        "weights_and_patch_tokens": "FP32", "runtime": "fake quantization, tensors FP32",
        "storage": "ideal packed CLS block-output bit volume per image; excludes quantizer metadata and patch activations",
        "saved_per_image_predictions": args.save_predictions,
        "elapsed_seconds": time.perf_counter() - started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["policy", "top1_pct", "cls_packed_bytes_per_image"]].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["rank", "test", "audit_fresh"], default="test")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=512)
    parser.add_argument("--save-predictions", action="store_true",
                        help="Write each evaluated image's label and policy predictions")
    parser.add_argument("--policies", nargs="+", help="Subset to evaluate; FP32 is always included")
    parser.add_argument("--policy-file", type=Path,
                        help="JSON mapping custom policy names to mode and positions/blocks")
    parser.add_argument("--out", type=Path, default=Path("results/augreg_cls_selective_precision"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
