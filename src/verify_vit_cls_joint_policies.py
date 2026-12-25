"""Evaluate block-wide A4 and simultaneous CLS-location perturbations."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act


def make_policies(rank: pd.DataFrame, blocks: int, width: int, random_seeds: int,
                  reduced_deit: bool = False):
    ordered = [(int(b), int(c)) for b, c in zip(
        rank.sort_values(["drop_pp", "block", "channel"],
                         ascending=[False, True, True]).block,
        rank.sort_values(["drop_pp", "block", "channel"],
                         ascending=[False, True, True]).channel)]
    all_locations = [(b, c) for b in range(blocks) for c in range(width)]
    if set(ordered) != set(all_locations):
        raise ValueError("Rank CSV must include every location")
    policies = ([] if reduced_deit else
                [{"name": f"block{b}_{mode}", "mode": mode,
                  "locations": [[b, c] for c in range(width)]}
                 for b in range(blocks) for mode in ("shared4", "separate4")])
    ks = (1, 8, 64, 256) if reduced_deit else (1, 2, 4, 8, 16, 32, 64, 128, 256)
    modes = ("shared4",) if reduced_deit else ("zero", "shared4")
    for k in ks:
        for mode in modes:
            policies.append({"name": f"top{k}_{mode}", "mode": mode,
                             "locations": [list(x) for x in ordered[:k]]})
            for seed in range(random_seeds):
                rng = np.random.default_rng(seed * 1000 + k)
                chosen = rng.choice(len(all_locations), size=k, replace=False)
                policies.append({"name": f"random{seed}_k{k}_{mode}", "mode": mode,
                                 "locations": [list(all_locations[int(i)]) for i in chosen]})
    return policies


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    blocks, width = len(model.blocks), model.num_features
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    if len(table) != blocks * width:
        raise ValueError("Incomplete ranges")
    q = {}
    for mode, lo_col, hi_col in (("shared4", "shared_min", "shared_max"),
                                 ("separate4", "cls_min", "cls_max")):
        low = torch.tensor(table[lo_col].to_numpy().reshape(blocks, width),
                           device=device, dtype=torch.float32)
        high = torch.tensor(table[hi_col].to_numpy().reshape(blocks, width),
                            device=device, dtype=torch.float32)
        q[mode] = act_qparams(low, high, 4)
    rank = pd.read_csv(args.rank)
    policies = make_policies(rank, blocks, width, args.random_seeds, args.reduced_deit)
    (args.out / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    images, labels = load_split("deit_tiny", args.split)
    images, labels = images[:args.n], labels[:args.n]
    ids = sorted(json.loads((Path("data/splits") / f"imagenet_{args.split}.json").read_text()))[:args.n]
    (args.out / "image_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    fingerprint = {"model": args.model, "ranges": str(args.ranges), "rank": str(args.rank),
                   "split": args.split,
                   "n": args.n, "batch": args.batch, "random_seeds": args.random_seeds,
                   "reduced_deit": args.reduced_deit,
                   "policies": [p["name"] for p in policies]}
    progress_file = args.out / "progress.json"
    if progress_file.exists():
        saved = json.loads(progress_file.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Progress belongs to another run")
        processed = saved["processed"]
        baseline_correct = saved["baseline_correct"]
        correct = np.asarray(saved["correct"], dtype=np.int32)
        c2w = np.asarray(saved["c2w"], dtype=np.int32)
        w2c = np.asarray(saved["w2c"], dtype=np.int32)
        predictions = np.lib.format.open_memmap(args.out / "predictions.npy", mode="r+")
        baseline_pred = np.lib.format.open_memmap(args.out / "baseline_predictions.npy", mode="r+")
    else:
        processed = baseline_correct = 0
        correct = np.zeros(len(policies), dtype=np.int32)
        c2w = np.zeros(len(policies), dtype=np.int32)
        w2c = np.zeros(len(policies), dtype=np.int32)
        predictions = np.lib.format.open_memmap(args.out / "predictions.npy", mode="w+",
                                                dtype=np.int16, shape=(len(policies), args.n))
        baseline_pred = np.lib.format.open_memmap(args.out / "baseline_predictions.npy", mode="w+",
                                                dtype=np.int16, shape=(args.n,))
    for start in range(processed, args.n, args.batch):
        end = min(start + args.batch, args.n)
        x = prep(images[start:end], device, cfg)
        y = labels[start:end].to(device)
        base = model(x).argmax(1)
        base_ok = base.eq(y)
        baseline_correct += int(base_ok.sum())
        baseline_pred[start:end] = base.cpu().numpy().astype(np.int16)
        for j, policy in enumerate(policies):
            by_block = {}
            for b, c in policy["locations"]:
                by_block.setdefault(b, []).append(c)
            with ExitStack() as hooks:
                for b, channels in by_block.items():
                    mode = policy["mode"]
                    indices = torch.tensor(channels, device=device)
                    def change(_module, _inputs, output, index=b, ch=indices, kind=mode):
                        altered = output.clone()
                        if kind == "zero":
                            altered[:, 0, ch] = 0
                        else:
                            scale, zero, qmax = q[kind]
                            altered[:, 0, ch] = fake_quant_act(
                                output[:, 0, ch], scale[index, ch][None, :],
                                zero[index, ch][None, :], qmax)
                        return altered
                    hooks.callback(model.blocks[b].register_forward_hook(change).remove)
                pred = model(x).argmax(1)
            ok = pred.eq(y)
            correct[j] += int(ok.sum())
            c2w[j] += int((base_ok & ~ok).sum())
            w2c[j] += int((~base_ok & ok).sum())
            predictions[j, start:end] = pred.cpu().numpy().astype(np.int16)
        predictions.flush()
        baseline_pred.flush()
        saved = {"fingerprint": fingerprint, "processed": end,
                 "baseline_correct": baseline_correct,
                 "correct": correct.tolist(), "c2w": c2w.tolist(), "w2c": w2c.tolist()}
        temp = progress_file.with_suffix(".tmp")
        temp.write_text(json.dumps(saved), encoding="utf-8")
        temp.replace(progress_file)
        print(f"joint {args.model} {end}/{args.n} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = []
    for j, policy in enumerate(policies):
        delta = (c2w[j] - w2c[j]) / args.n
        variance = max(0, (c2w[j] + w2c[j]) / args.n - delta * delta)
        radius = 100 * 1.96 * np.sqrt(variance / args.n)
        rows.append({"policy": policy["name"], "locations": len(policy["locations"]),
                     "mode": policy["mode"], "images": args.n,
                     "baseline_top1_pct": 100 * baseline_correct / args.n,
                     "top1_pct": 100 * correct[j] / args.n,
                     "drop_pp": 100 * delta, "drop_ci95_low_pp": 100 * delta - radius,
                     "drop_ci95_high_pp": 100 * delta + radius,
                     "correct_to_wrong": c2w[j], "wrong_to_correct": w2c[j]})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({**fingerprint,
        "intervention": "selected CLS scalar(s) at block output; patches, weights, other CLS remain FP32",
        "prediction_order": "rows follow policies.json, columns follow image_ids.txt",
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--rank", type=Path, required=True)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--split", choices=["rank", "test"], default="test")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--random-seeds", type=int, default=5)
    parser.add_argument("--reduced-deit", action="store_true",
                        help="Only shared A4 top/random k=1,8,64,256; no block or zero policies")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
