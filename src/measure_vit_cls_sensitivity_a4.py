"""Measure local CLS error and downstream feature/logit effects for anchor channels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    model = timm.create_model(args.model, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
    blocks, width = len(model.blocks), model.num_features
    low = torch.tensor(table.shared_min.to_numpy().reshape(blocks, width),
                       device=device, dtype=torch.float32)
    high = torch.tensor(table.shared_max.to_numpy().reshape(blocks, width),
                        device=device, dtype=torch.float32)
    cls_low = torch.tensor(table.cls_min.to_numpy().reshape(blocks, width),
                           device=device, dtype=torch.float32)
    cls_high = torch.tensor(table.cls_max.to_numpy().reshape(blocks, width),
                            device=device, dtype=torch.float32)
    q = {"shared4": act_qparams(low, high, 4),
         "separate4": act_qparams(cls_low, cls_high, 4)}
    images, labels = load_split("deit_tiny", args.split)
    if args.n < 1 or args.n > len(images):
        raise ValueError("Invalid image count")
    images, labels = images[:args.n], labels[:args.n]
    points = [(b, mode) for b in args.blocks for mode in ("zero", "shared4", "separate4")]
    stats = {point: {key: 0.0 for key in (
        "correct", "c2w", "w2c", "changed", "abs_error", "relative_local_error",
        "relative_final_feature", "clean_to_perturbed_logit_kl")} for point in points}
    base_correct = 0
    fingerprint = {"model": args.model, "channel": args.channel, "blocks": args.blocks,
                   "ranges": str(args.ranges), "split": args.split, "n": args.n, "batch": args.batch}
    progress_file = args.out / "progress.json"
    processed = 0
    if progress_file.exists():
        saved = json.loads(progress_file.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Progress file belongs to another run")
        processed, base_correct = saved["processed"], saved["base_correct"]
        for b, mode in points:
            stats[(b, mode)] = saved["stats"][f"{b}:{mode}"]
    image_ids = sorted(json.loads((Path("data/splits") / f"imagenet_{args.split}.json").read_text()))[:args.n]
    (args.out / "image_ids.txt").write_text("\n".join(image_ids) + "\n", encoding="utf-8")
    for start in range(processed, args.n, args.batch):
        end = min(start + args.batch, args.n)
        x = prep(images[start:end], device, cfg)
        y = labels[start:end].to(device)
        states, clean_logits = states_and_logits(model, x)
        clean_feature = model.forward_head(model.norm(states[-1]), pre_logits=True).float()
        if start == 0:
            check = model.head(clean_feature)
            if not torch.allclose(clean_logits.float(), check.float(), atol=1e-4, rtol=1e-5):
                raise AssertionError("Head feature does not reproduce clean logits")
        clean_pred = clean_logits.argmax(1)
        clean_ok = clean_pred.eq(y)
        base_correct += int(clean_ok.sum())
        clean_logprob = F.log_softmax(clean_logits.float(), dim=1)
        for b, mode in points:
            state = states[b]
            original = state[:, 0, args.channel]
            if mode == "zero":
                changed = torch.zeros_like(original)
            else:
                scale, zero, qmax = q[mode]
                changed = fake_quant_act(original, scale[b, args.channel],
                                         zero[b, args.channel], qmax)
            altered = state.clone()
            altered[:, 0, args.channel] = changed
            for later in model.blocks[b + 1:]:
                altered = later(altered)
            feature = model.forward_head(model.norm(altered), pre_logits=True).float()
            logits = model.head(feature).float()
            pred = logits.argmax(1)
            ok = pred.eq(y)
            row = stats[(b, mode)]
            row["correct"] += int(ok.sum())
            row["c2w"] += int((clean_ok & ~ok).sum())
            row["w2c"] += int((~clean_ok & ok).sum())
            row["changed"] += int((pred != clean_pred).sum())
            delta = (original - changed).abs()
            row["abs_error"] += float(delta.sum())
            row["relative_local_error"] += float((delta / state[:, 0].float().norm(dim=1).clamp_min(1e-12)).sum())
            row["relative_final_feature"] += float(
                ((feature - clean_feature).norm(dim=1) /
                 clean_feature.norm(dim=1).clamp_min(1e-12)).sum())
            row["clean_to_perturbed_logit_kl"] += float(
                F.kl_div(F.log_softmax(logits, dim=1), clean_logprob,
                         reduction="none", log_target=True).sum(1).sum())
        if end % args.progress_every == 0 or end == args.n:
            print(f"A4 {args.model} {end}/{args.n} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        saved = {"fingerprint": fingerprint, "processed": end, "base_correct": base_correct,
                 "stats": {f"{b}:{mode}": stats[(b, mode)] for b, mode in points}}
        temporary = progress_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved), encoding="utf-8")
        temporary.replace(progress_file)
    rows = []
    for b, mode in points:
        stat = stats[(b, mode)]
        delta = (stat["c2w"] - stat["w2c"]) / args.n
        var = max(0.0, (stat["c2w"] + stat["w2c"]) / args.n - delta * delta)
        radius = 100 * 1.96 * np.sqrt(var / args.n)
        rows.append({"block": b, "channel": args.channel, "mode": mode, "images": args.n,
                     "baseline_top1_pct": 100 * base_correct / args.n,
                     "top1_pct": 100 * stat["correct"] / args.n,
                     "drop_pp": 100 * delta, "drop_ci95_low_pp": 100 * delta - radius,
                     "drop_ci95_high_pp": 100 * delta + radius,
                     "prediction_changed_pct": 100 * stat["changed"] / args.n,
                     "mean_abs_error": stat["abs_error"] / args.n,
                     "mean_abs_error_over_cls_l2": stat["relative_local_error"] / args.n,
                     "mean_final_feature_relative_l2": stat["relative_final_feature"] / args.n,
                     "mean_clean_to_perturbed_logit_kl": stat["clean_to_perturbed_logit_kl"] / args.n})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({"model": args.model, "channel": args.channel,
        "blocks": args.blocks, "ranges": str(args.ranges), "split": args.split, "n": args.n,
        "intervention": "one CLS scalar at post-residual block output, all others FP32",
        "feature": "forward_head(..., pre_logits=True), after final norm",
        "kl": "KL(softmax(clean logits) || softmax(perturbed logits))",
        "elapsed_seconds": time.perf_counter() - started}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--channel", type=int, default=41)
    parser.add_argument("--blocks", nargs="+", type=int, default=list(range(6, 12)))
    parser.add_argument("--split", choices=["rank", "test", "audit_fresh"], default="test")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--out", type=Path,
                        default=Path("results/vit_cls_sensitivity/a4_augreg_tiny_c41_test10k"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
