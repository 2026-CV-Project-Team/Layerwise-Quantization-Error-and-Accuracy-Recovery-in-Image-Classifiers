"""Factorial patch-token and CLS-output fake quantization for AugReg Tiny.

Weights and patch embedding remain FP32. Quantization is applied at each of the
12 transformer block outputs. Patch tokens use one calibrated min/max per
block/channel; CLS can share it or use a separate calibrated range. This
isolates propagation from quantized patch outputs while testing CLS policies.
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


MODEL = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
SELECTED = {(b, 41) for b in range(7, 11)}
CONTROL = {(b, 34) for b in range(7, 11)}


def high_positions(policy: str, width: int) -> set[tuple[int, int]]:
    if policy == "selected41_a8":
        return SELECTED
    if policy == "control34_a8":
        return CONTROL
    if policy == "late4_all_a8":
        return {(b, c) for b in range(7, 11) for c in range(width)}
    if policy == "early4_all_a8":
        return {(b, c) for b in range(4) for c in range(width)}
    if policy == "late6_all_a8":
        return {(b, c) for b in range(6, 12) for c in range(width)}
    if policy.startswith("late6_except_"):
        late = {(b, c) for b in range(6, 12) for c in range(width)}
        omit = {
            "late6_except_c41_b7to10": {(b, 41) for b in range(7, 11)},
            "late6_except_c34_b7to10": {(b, 34) for b in range(7, 11)},
            "late6_except_c39_b7to10": {(b, 39) for b in range(7, 11)},
            "late6_except_c52_b7to10": {(b, 52) for b in range(7, 11)},
            "late6_except_c41_b6to9": {(b, 41) for b in range(6, 10)},
            "late6_except_c41_b8to11": {(b, 41) for b in range(8, 12)},
        }.get(policy)
        if omit is None:
            raise ValueError(f"Unknown late6 exclusion: {policy}")
        return late - omit
    if policy == "early6_all_a8":
        return {(b, c) for b in range(6) for c in range(width)}
    if policy == "late4_four_channels_a8":
        return {(b, c) for b in range(7, 11) for c in (41, 34, 39, 52)}
    if policy == "c202_b6_8_9_10_a8" and width > 202:
        return {(b, 202) for b in (6, 8, 9, 10)}
    if policy == "c41_b6_8_9_10_a8":
        return {(b, 41) for b in (6, 8, 9, 10)}
    if policy == "c256_b7to10_a8" and width > 256:
        return {(b, 256) for b in range(7, 11)}
    return set()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def quantize_cls(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                 qmax: int, *, no_clamp: bool) -> torch.Tensor:
    if no_clamp:
        # Diagnostic only: values beyond the qmax endpoints need more than the stated bit width.
        return scale * torch.round(x / scale)
    return fake_quant_act(x, scale, zero, qmax)


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    blocks, width = len(model.blocks), model.num_features
    if blocks != 12:
        raise ValueError("This study requires a ViT with 12 blocks")
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    if set(zip(table.block, table.channel)) != {(b, c) for b in range(blocks) for c in range(width)}:
        raise ValueError("Incomplete calibration ranges")
    low = torch.tensor(table.shared_min.to_numpy().reshape(blocks, width),
                          device=device, dtype=torch.float32)
    high = torch.tensor(table.shared_max.to_numpy().reshape(blocks, width),
                           device=device, dtype=torch.float32)
    patch_q = {bits: act_qparams(low, high, bits) for bits in (4, 5, 6, 8)}
    if args.cls_range_mode == "separate":
        if not {"cls_min", "cls_max"}.issubset(table.columns):
            raise ValueError("Separate CLS range needs cls_min and cls_max columns")
        cls_low = torch.tensor(table.cls_min.to_numpy().reshape(blocks, width),
                               device=device, dtype=torch.float32)
        cls_high = torch.tensor(table.cls_max.to_numpy().reshape(blocks, width),
                                device=device, dtype=torch.float32)
        if args.cls_range_factor < 1:
            raise ValueError("CLS range factor must be at least 1")
        cls_q = {bits: act_qparams(cls_low * args.cls_range_factor,
                                   cls_high * args.cls_range_factor, bits) for bits in (4, 8)}
    else:
        if args.cls_range_factor != 1:
            raise ValueError("CLS range factor applies only to separate CLS ranges")
        cls_q = {bits: patch_q[bits] for bits in (4, 8)}
    if args.cls_no_clamp and args.cls_range_mode != "separate":
        raise ValueError("No-clamp diagnostic requires separate CLS ranges")
    embed_q = {}
    if args.quantize_patch_embedding:
        cached = json.loads(args.patch_embedding_ranges.read_text(encoding="utf-8"))
        if cached["model"] != args.model or cached.get("range_mode") != "channel_shared":
            raise ValueError("Incompatible patch embedding calibration")
        bounds = torch.tensor(cached["ranges"][0], device=device, dtype=torch.float32).reshape(2, width)
        embed_q = {bits: act_qparams(bounds[0], bounds[1], bits) for bits in (4, 5, 6, 8)}
    images, labels = load_split("deit_tiny", args.split)
    if args.offset < 0 or args.n < 1 or args.offset + args.n > len(images):
        raise ValueError("Invalid image interval")
    images, labels = images[args.offset:args.offset + args.n], labels[args.offset:args.offset + args.n]
    patch_bits = args.patch_bits
    cls_policies = args.cls_policies
    combinations = [(p, c) for p in patch_bits for c in cls_policies]
    for policy in cls_policies:
        if (policy.startswith("c202_") and width <= 202) or (policy.startswith("c256_") and width <= 256):
            raise ValueError(f"Policy {policy} requires a wider CLS token than {width}")
    names = [f"patch{p}_cls_{c}" for p, c in combinations]
    if len(set(names)) != len(names):
        raise ValueError("Repeated policy")
    args.out.mkdir(parents=True, exist_ok=True)
    progress = args.out / "progress.json"
    stats = {name: 0 for name in ["fp32", *names]}
    preds = {name: [] for name in stats} if args.save_predictions else None
    all_labels = [] if args.save_predictions else None
    processed = 0
    fingerprint = {"model": args.model, "split": args.split, "offset": args.offset, "n": args.n,
                   "patch_bits": patch_bits, "cls_policies": cls_policies,
                   "ranges": str(args.ranges), "cls_range_mode": args.cls_range_mode,
                   "cls_range_factor": args.cls_range_factor,
                   "cls_no_clamp": args.cls_no_clamp,
                   "quantize_patch_embedding": args.quantize_patch_embedding}
    if progress.exists():
        previous = json.loads(progress.read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint or set(previous["stats"]) != set(stats):
            raise ValueError("Progress file belongs to a different run")
        processed, stats = previous["processed"], previous["stats"]
        if args.save_predictions:
            preds, all_labels = previous["predictions"], previous["labels"]
            if len(all_labels) != processed or any(len(x) != processed for x in preds.values()):
                raise ValueError("Invalid prediction progress length")
    started = time.perf_counter()
    for start in range(processed, len(images), args.batch):
        end = min(start + args.batch, len(images))
        x = prep(images[start:end], device, cfg)
        y = labels[start:end].to(device)
        base = model(x).argmax(1)
        stats["fp32"] += int(base.eq(y).sum())
        if args.save_predictions:
            all_labels.extend(y.cpu().tolist())
            preds["fp32"].extend(base.cpu().tolist())
        for patch, cls in combinations:
            name = f"patch{patch}_cls_{cls}"
            selected = high_positions(cls, width)
            with ExitStack() as hooks:
                if args.quantize_patch_embedding and patch != 32:
                    embed_scale, embed_zero, embed_qmax = embed_q[patch]

                    def quantize_embed(_module, _inputs, output):
                        return fake_quant_act(output, embed_scale[None, None, :],
                                              embed_zero[None, None, :], embed_qmax)

                    hooks.callback(model.patch_embed.register_forward_hook(quantize_embed).remove)
                for b, block in enumerate(model.blocks):
                    selected_channels = [c for idx, c in selected if idx == b]

                    def quantize(_module, _inputs, output, index=b, keep=selected_channels):
                        changed = output.clone()
                        if patch != 32:
                            scale, zero, qmax = patch_q[patch]
                            changed[:, 1:, :] = fake_quant_act(
                                output[:, 1:, :], scale[index][None, None, :],
                                zero[index][None, None, :], qmax)
                        if cls == "fp32":
                            pass
                        elif cls == "a8":
                            scale, zero, qmax = cls_q[8]
                            changed[:, 0, :] = quantize_cls(output[:, 0, :], scale[index], zero[index], qmax,
                                                              no_clamp=args.cls_no_clamp)
                        else:
                            scale, zero, qmax = cls_q[4]
                            changed[:, 0, :] = quantize_cls(output[:, 0, :], scale[index], zero[index], qmax,
                                                              no_clamp=args.cls_no_clamp)
                            if keep:
                                scale, zero, qmax = cls_q[8]
                                changed[:, 0, keep] = quantize_cls(
                                    output[:, 0, keep], scale[index, keep], zero[index, keep], qmax,
                                    no_clamp=args.cls_no_clamp)
                        return changed

                    hooks.callback(block.register_forward_hook(quantize).remove)
                pred = model(x).argmax(1)
            stats[name] += int(pred.eq(y).sum())
            if args.save_predictions:
                preds[name].extend(pred.cpu().tolist())
        if end % args.progress_every == 0 or end == len(images):
            record = {"fingerprint": fingerprint, "processed": end, "stats": stats}
            if args.save_predictions:
                record.update(predictions=preds, labels=all_labels)
            temporary = progress.with_suffix(".tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            temporary.replace(progress)
            print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = [{"policy": "fp32", "patch_bits": 32, "cls_policy": "fp32",
             "top1_pct": 100 * stats["fp32"] / len(images), "correct": stats["fp32"],
             "images": len(images), "block_output_packed_bytes_per_image": 12 * 197 * width * 4,
             "patch_embedding_packed_bytes_per_image": 196 * width * 4}]
    for patch, cls in combinations:
        name = f"patch{patch}_cls_{cls}"
        cls_bits = 12 * width * (32 if cls == "fp32" else 8 if cls == "a8" else 4)
        if cls not in ("fp32", "a8"):
            cls_bits += 4 * len(high_positions(cls, width))
        total_bits = 12 * 196 * width * patch + cls_bits
        rows.append({"policy": name, "patch_bits": patch, "cls_policy": cls,
                     "top1_pct": 100 * stats[name] / len(images), "correct": stats[name],
                     "images": len(images),
                     "block_output_packed_bytes_per_image": (total_bits + 7) // 8,
                     "patch_embedding_packed_bytes_per_image":
                         (196 * width * (patch if args.quantize_patch_embedding else 32) + 7) // 8})
    write_csv(args.out / "summary.csv", rows)
    if args.save_predictions:
        write_csv(args.out / "per_image_predictions.csv", [
            {"image_index": args.offset + i, "label": all_labels[i],
             **{name: values[i] for name, values in preds.items()}}
            for i in range(len(images))])
    (args.out / "run.json").write_text(json.dumps({**fingerprint,
        "runtime": "fake quantization; tensors and weights remain FP32",
        "quantization_points": "all 12 transformer block outputs; patch embedding quantized only if specified",
        "range_rule": ("FP32 calibrated shared min/max for patch; "
                       f"CLS {args.cls_range_mode} min/max per block and channel; "
                       f"CLS range factor {args.cls_range_factor}; CLS no clamp {args.cls_no_clamp}"),
        "storage_rule": ("ideal packed 12 block outputs per image; excludes range metadata and runtime buffers"
                         if not args.cls_no_clamp else
                         "diagnostic only: out-of-range CLS codes can exceed stated bit width"),
        "elapsed_seconds": time.perf_counter() - started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["policy", "top1_pct", "block_output_packed_bytes_per_image"]].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["rank", "test", "audit_fresh"], default="test")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=512)
    parser.add_argument("--patch-bits", type=int, nargs="+", choices=[4, 5, 6, 8, 32],
                        default=[4, 5, 6, 8, 32])
    parser.add_argument("--cls-policies", nargs="+",
                        choices=["a4", "selected41_a8", "control34_a8", "a8", "fp32",
                                 "late4_all_a8", "early4_all_a8", "late6_all_a8",
                                 "early6_all_a8", "late4_four_channels_a8",
                                 "c202_b6_8_9_10_a8", "c41_b6_8_9_10_a8",
                                 "c256_b7to10_a8", "late6_except_c41_b7to10",
                                 "late6_except_c34_b7to10", "late6_except_c39_b7to10",
                                 "late6_except_c52_b7to10", "late6_except_c41_b6to9",
                                 "late6_except_c41_b8to11"],
                        default=["a4", "selected41_a8", "control34_a8", "a8", "fp32"])
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--cls-range-mode", choices=["shared", "separate"], default="shared")
    parser.add_argument("--cls-range-factor", type=float, default=1.0)
    parser.add_argument("--cls-no-clamp", action="store_true",
                        help="Diagnostic: keep CLS quantization step but do not clamp out-of-range codes")
    parser.add_argument("--quantize-patch-embedding", action="store_true")
    parser.add_argument("--patch-embedding-ranges", type=Path,
                        default=Path("results/augreg_full_cls_precision/calibration_ranges_channel_shared.json"))
    parser.add_argument("--out", type=Path, default=Path("results/augreg_patch_cls_factorial"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
