"""Screen A8 restoration of each CLS block/channel in an all-CLS-A4 model.

Only CLS block-output values are fake quantized. Model weights and patch tokens
stay FP32. The one-at-a-time grid is a screen for later joint policies.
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

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits, suffix


METRICS = ("correct", "c2w", "w2c", "changed")


def read_progress(path: Path, split: str, n: int, blocks: int, width: int, channels: list[int]):
    stats = {key: np.zeros((blocks, width), dtype=np.int64) for key in METRICS}
    if not path.exists():
        return 0, 0, stats
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["split"] != split or data["n"] != n
            or data.get("channels", list(range(width))) != channels):
        raise ValueError("Progress snapshot belongs to another run")
    stats = {key: np.asarray(data["stats"][key], dtype=np.int64) for key in METRICS}
    if any(values.shape != (blocks, width) for values in stats.values()):
        raise ValueError("Progress snapshot has the wrong shape")
    return data["processed"], data["baseline_correct"], stats


def save_progress(path: Path, split: str, n: int, processed: int,
                  baseline_correct: int, stats: dict, channels: list[int]) -> None:
    data = {"split": split, "n": n, "processed": processed,
            "baseline_correct": baseline_correct, "channels": channels,
            "stats": {key: value.tolist() for key, value in stats.items()}}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    blocks, width = len(model.blocks), model.num_features
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    expected = {(b, c) for b in range(blocks) for c in range(width)}
    if set(zip(table.block, table.channel)) != expected:
        raise ValueError("Incomplete calibration table")
    low = torch.tensor(table.shared_min.to_numpy().reshape(blocks, width),
                       device=device, dtype=torch.float32)
    high = torch.tensor(table.shared_max.to_numpy().reshape(blocks, width),
                        device=device, dtype=torch.float32)
    scale4, zero4, qmax4 = act_qparams(low, high, 4)
    scale8, zero8, qmax8 = act_qparams(low, high, 8)
    channels = list(range(width)) if args.channels is None else list(dict.fromkeys(args.channels))
    if not channels or any(channel < 0 or channel >= width for channel in channels):
        raise ValueError("Invalid candidate channels")
    images, labels = load_split("deit_tiny", args.split)
    if args.n < 1 or args.n > len(images):
        raise ValueError("Invalid image count")
    images, labels = images[:args.n], labels[:args.n]
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    processed, baseline_correct, stats = read_progress(
        progress_path, args.split, args.n, blocks, width, channels)
    raw = {}
    capture_enabled = True
    handles = []
    for b, block in enumerate(model.blocks):
        def capture(_module, _inputs, output, index=b):
            if capture_enabled:
                raw[index] = output

        def quantize(_module, _inputs, output, index=b):
            changed = output.clone()
            changed[:, 0] = fake_quant_act(output[:, 0], scale4[index], zero4[index], qmax4)
            return changed

        handles.append(block.register_forward_hook(capture, prepend=True))
        handles.append(block.register_forward_hook(quantize))
    started = time.perf_counter()
    try:
        for start in range(processed, len(images), args.batch):
            end = min(start + args.batch, len(images))
            count = end - start
            x = prep(images[start:end], device, cfg)
            y = labels[start:end].to(device)
            capture_enabled = True
            states, logits = states_and_logits(model, x)
            original = [raw[b] for b in range(blocks)]
            capture_enabled = False
            baseline_pred = logits.argmax(1)
            base_ok = baseline_pred.eq(y)
            baseline_correct += int(base_ok.sum())
            if start == 0:
                direct = model(x)
                if not torch.allclose(direct, logits, atol=1e-4, rtol=1e-5):
                    raise AssertionError("Manual forward differs from timm forward")
            for b in range(blocks):
                state = states[b]
                for first in range(0, len(channels), args.group):
                    chosen = channels[first:first + args.group]
                    channel_ids = torch.as_tensor(chosen, device=device)
                    source = original[b][:, 0, channel_ids].T.contiguous()
                    restored = fake_quant_act(source, scale8[b, channel_ids, None],
                                               zero8[b, channel_ids, None], qmax8)
                    cases = state.unsqueeze(0).expand(len(chosen), -1, -1, -1).clone()
                    for j, channel in enumerate(chosen):
                        cases[j, :, 0, channel] = restored[j]
                    predictions = suffix(model, b, cases.flatten(0, 1)).float().reshape(
                        len(chosen), count, -1).argmax(2)
                    correct = predictions.eq(y.unsqueeze(0))
                    for j, channel in enumerate(chosen):
                        stats["correct"][b, channel] += int(correct[j].sum())
                        stats["c2w"][b, channel] += int((base_ok & ~correct[j]).sum())
                        stats["w2c"][b, channel] += int((~base_ok & correct[j]).sum())
                        stats["changed"][b, channel] += int((predictions[j] != baseline_pred).sum())
            if end // args.progress_every > start // args.progress_every or end == len(images):
                save_progress(progress_path, args.split, args.n, end, baseline_correct, stats,
                              channels)
                print(f"{end}/{len(images)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    baseline = 100 * baseline_correct / len(images)
    for b in range(blocks):
        for c in channels:
            rows.append({"split": args.split, "block": b, "channel": c,
                         "images": len(images), "all_cls4_top1_pct": baseline,
                         "restore_one_a8_top1_pct": 100 * stats["correct"][b, c] / len(images),
                         "gain_pp": 100 * (stats["correct"][b, c] - baseline_correct) / len(images),
                         "correct_to_wrong": int(stats["c2w"][b, c]),
                         "wrong_to_correct": int(stats["w2c"][b, c]),
                         "prediction_changed": int(stats["changed"][b, c])})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": args.model,
        "split": args.split, "images": len(images), "bits_background": 4,
        "bits_restored": 8, "positions": blocks * len(channels),
        "candidate_channels": channels,
        "range_source": str(args.ranges),
        "weights_and_patch_tokens": "FP32",
        "intervention": "one CLS channel at one block output changed from A4 to A8",
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).nlargest(12, "gain_pp")[["block", "channel", "gain_pp"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["rank", "test"], default="rank")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--channels", nargs="+", type=int,
                        help="Candidate channel indices; default scans all channels")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--out", type=Path,
                        default=Path("results/augreg_cls_restore_grid_rank500"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
