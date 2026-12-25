"""Screen every ViT CLS block/channel location with zero or separate-range A4."""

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
from torch.utils.data import Subset
from torchvision import datasets, transforms

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import prep
from .quant.quantizer import act_qparams, fake_quant_act
from .verify_augreg_cls_block_channel_grid import states_and_logits


def suffix_features_and_logits(model, block: int, state: torch.Tensor):
    for later in model.blocks[block + 1:]:
        state = later(state)
    feature = model.forward_head(model.norm(state), pre_logits=True).float()
    return feature, model.head(feature).float()


@torch.inference_mode()
def calibrate_magnitude(model, device, cfg, batch: int, out: Path,
                        cifar_calibration=None) -> pd.DataFrame:
    images = cifar_calibration if cifar_calibration is not None else load_split("deit_tiny", "calib")[0]
    blocks, width = len(model.blocks), model.num_features
    abs_sum = torch.zeros((blocks, width), device=device, dtype=torch.float64)
    norms: list[list[float]] = [[] for _ in range(blocks)]
    for start in range(0, len(images), batch):
        x = (torch.stack([images[i][0] for i in range(start, min(start + batch, len(images)))]).to(device)
             if cifar_calibration is not None else prep(images[start:start + batch], device, cfg))
        states, _ = states_and_logits(model, x)
        for b, state in enumerate(states):
            cls = state[:, 0, :]
            abs_sum[b] += cls.abs().double().sum(0)
            norms[b].extend(cls.float().norm(dim=1).cpu().tolist())
    means = (abs_sum / len(images)).cpu().numpy()
    ranks = np.empty_like(means, dtype=np.int32)
    for b in range(blocks):
        ranks[b, np.argsort(-means[b], kind="stable")] = np.arange(1, width + 1)
    rows = [{"block": b, "channel": c, "calibration_images": len(images),
             "mean_abs_cls": means[b, c], "mean_abs_rank_in_block": ranks[b, c]}
            for b in range(blocks) for c in range(width)]
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "calibration_cls_magnitude.csv", index=False)
    pd.DataFrame([{"block": b, "calibration_images": len(images),
                   "mean_cls_l2": float(np.mean(norms[b])),
                   "median_cls_l2": float(np.median(norms[b]))}
                  for b in range(blocks)]).to_csv(out / "calibration_cls_norm.csv", index=False)
    return frame


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    cifar = args.cifar_checkpoint is not None
    if cifar:
        checkpoint = torch.load(args.cifar_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["dataset"] != "cifar10":
            raise ValueError("CIFAR-10 checkpoint required")
        model = timm.create_model(checkpoint["model"], pretrained=False,
                                  num_classes=checkpoint["classes"]).eval().to(device)
        model.load_state_dict(checkpoint["state_dict"])
        cifar_split = json.loads((args.cifar_checkpoint.parent / "split.json").read_text())
        transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                        transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
        train_data = datasets.CIFAR10(root="data/cifar10", train=True, download=False,
                                      transform=transform)
        calibration_data = Subset(train_data, cifar_split["calibration"])
    else:
        model = timm.create_model(args.model, pretrained=True).eval().to(device)
        calibration_data = None
    cfg = model.pretrained_cfg
    blocks, width = len(model.blocks), model.num_features
    if args.mode in ("shared4", "separate4", "noise"):
        table = pd.read_csv(args.ranges).sort_values(["block", "channel"])
        if set(zip(table.block, table.channel)) != {(b, c) for b in range(blocks) for c in range(width)}:
            raise ValueError("Incomplete calibration range table")
        low_col = "shared_min" if args.mode == "shared4" else "cls_min"
        high_col = "shared_max" if args.mode == "shared4" else "cls_max"
        low = torch.tensor(table[low_col].to_numpy().reshape(blocks, width),
                           device=device, dtype=torch.float32)
        high = torch.tensor(table[high_col].to_numpy().reshape(blocks, width),
                            device=device, dtype=torch.float32)
        q = act_qparams(low, high, 4) if args.mode != "noise" else None
        noise_sigma = ((high - low).clamp_min(1e-12) / 15) if args.mode == "noise" else None
    else:
        q = None
        noise_sigma = None

    magnitude_file = args.out / "calibration_cls_magnitude.csv"
    if magnitude_file.exists() and (args.out / "calibration_cls_norm.csv").exists():
        magnitude = pd.read_csv(magnitude_file)
    else:
        magnitude = calibrate_magnitude(model, device, cfg, args.batch, args.out, calibration_data)
    calibration_ids = ([f"train:{i}" for i in cifar_split["calibration"]] if cifar else
                       sorted(json.loads(Path("data/splits/imagenet_calib.json").read_text())))
    (args.out / "calibration_image_ids.txt").write_text(
        "\n".join(calibration_ids) + "\n", encoding="utf-8")
    if args.calibration_only:
        print(f"calibration only: {args.model}, {len(magnitude)} locations", flush=True)
        return
    magnitudes = magnitude.sort_values(["block", "channel"]).mean_abs_cls.to_numpy().reshape(blocks, width)
    ranks = magnitude.sort_values(["block", "channel"]).mean_abs_rank_in_block.to_numpy().reshape(blocks, width)

    if cifar:
        if args.split == "rank":
            eval_indices = cifar_split["validation"]
            data = train_data
            id_prefix = "train"
        elif args.split == "test":
            data = datasets.CIFAR10(root="data/cifar10", train=False, download=False,
                                    transform=transform)
            eval_indices = list(range(len(data)))
            id_prefix = "test"
        else:
            raise ValueError("CIFAR-10 supports rank and test only")
        images = Subset(data, eval_indices)
        labels = torch.tensor([data.targets[i] for i in eval_indices])
        eval_ids = [f"{id_prefix}:{i}" for i in eval_indices]
    else:
        images, labels = load_split("deit_tiny", args.split)
        eval_ids = sorted(json.loads((Path("data/splits") / f"imagenet_{args.split}.json").read_text()))
    if args.n < 1 or args.offset < 0 or args.offset + args.n > len(images):
        raise ValueError("Invalid evaluation interval")
    if cifar:
        images = Subset(data, eval_indices[args.offset:args.offset + args.n])
    else:
        images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    (args.out / "image_ids.txt").write_text(
        "\n".join(eval_ids[args.offset:args.offset + args.n]) + "\n", encoding="utf-8")
    if args.selected_csv is None:
        selected = {b: list(range(width)) for b in range(blocks)}
    else:
        chosen = pd.read_csv(args.selected_csv)
        if not {"block", "channel"}.issubset(chosen.columns):
            raise ValueError("Selected CSV needs block and channel columns")
        selected = {b: sorted(set(chosen.loc[chosen.block == b, "channel"].astype(int)))
                    for b in range(blocks)}
        if not any(selected.values()) or any(c < 0 or c >= width for row in selected.values() for c in row):
            raise ValueError("Invalid selected locations")
    pd.DataFrame([{"block": b, "channel": c} for b in range(blocks) for c in selected[b]]).to_csv(
        args.out / "evaluated_locations.csv", index=False)
    fingerprint = {"model": (checkpoint["model"] if cifar else args.model),
                   "cifar_checkpoint": str(args.cifar_checkpoint) if cifar else None,
                   "mode": args.mode, "noise_seed": args.noise_seed,
                   "ranges": str(args.ranges),
                   "split": args.split, "offset": args.offset, "n": args.n,
                   "batch": args.batch, "group": args.group,
                   "selected_csv": str(args.selected_csv) if args.selected_csv is not None else None,
                   "calibration_images": 2048,
                   "intervention": "one CLS scalar after one residual block; all other values FP32"}
    progress_file = args.out / "progress.json"
    prediction_file = args.out / "predictions.npy"
    baseline_file = args.out / "baseline_predictions.npy"
    if progress_file.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress["fingerprint"] != fingerprint:
            raise ValueError("Progress file belongs to another run")
        processed = progress["processed"]
        correct = np.asarray(progress["correct"], dtype=np.int32)
        c2w = np.asarray(progress["correct_to_wrong"], dtype=np.int32)
        w2c = np.asarray(progress["wrong_to_correct"], dtype=np.int32)
        changed_count = np.asarray(progress["prediction_changed"], dtype=np.int32)
        feature_rel = np.asarray(progress["feature_rel_sum"], dtype=np.float64)
        logit_kl = np.asarray(progress["logit_kl_sum"], dtype=np.float64)
        baseline_correct = progress["baseline_correct"]
        predictions = np.lib.format.open_memmap(prediction_file, mode="r+")
        baseline_preds = np.lib.format.open_memmap(baseline_file, mode="r+")
    else:
        processed = baseline_correct = 0
        correct = np.zeros((blocks, width), dtype=np.int32)
        c2w = np.zeros_like(correct)
        w2c = np.zeros_like(correct)
        changed_count = np.zeros_like(correct)
        feature_rel = np.zeros((blocks, width), dtype=np.float64)
        logit_kl = np.zeros((blocks, width), dtype=np.float64)
        predictions = np.lib.format.open_memmap(prediction_file, mode="w+", dtype=np.int16,
                                                shape=(blocks, width, args.n))
        baseline_preds = np.lib.format.open_memmap(baseline_file, mode="w+", dtype=np.int16,
                                                   shape=(args.n,))
    if predictions.shape != (blocks, width, args.n) or baseline_preds.shape != (args.n,):
        raise ValueError("Prediction file shape mismatch")

    for start in range(processed, args.n, args.batch):
        end = min(start + args.batch, args.n)
        count = end - start
        x = (torch.stack([images[i][0] for i in range(start, end)]).to(device)
             if cifar else prep(images[start:end], device, cfg))
        states, logits = states_and_logits(model, x)
        clean_feature = model.forward_head(model.norm(states[-1]), pre_logits=True).float()
        clean_logprob = F.log_softmax(logits.float(), dim=1)
        if start == 0 and not torch.allclose(model.head(clean_feature), logits.float(), atol=1e-4, rtol=1e-5):
            raise AssertionError("Pre-head feature does not reproduce original logits")
        y = labels[start:end].to(device)
        base_pred = logits.argmax(1)
        base_ok = base_pred.eq(y)
        baseline_correct += int(base_ok.sum())
        baseline_preds[start:end] = base_pred.cpu().numpy().astype(np.int16)
        for b in range(blocks):
            state = states[b]
            block_channels = selected[b]
            for first in range(0, len(block_channels), args.group):
                channels = block_channels[first:first + args.group]
                cases = state.unsqueeze(0).expand(len(channels), -1, -1, -1).clone()
                original = state[:, 0, channels].T.contiguous()
                if args.mode == "zero":
                    changed = torch.zeros_like(original)
                elif args.mode in ("shared4", "separate4"):
                    scale, zero, qmax = q
                    ch = torch.as_tensor(channels, device=device)
                    changed = fake_quant_act(original, scale[b, ch, None], zero[b, ch, None], qmax)
                else:
                    noises = []
                    for channel in channels:
                        generator = torch.Generator(device=device)
                        generator.manual_seed(args.noise_seed * 10000019 +
                                              b * width + channel + start * 100003)
                        noises.append(torch.randn((count,), generator=generator, device=device))
                    changed = original + torch.stack(noises) * noise_sigma[b, channels, None]
                for j, channel in enumerate(channels):
                    cases[j, :, 0, channel] = changed[j]
                features, outputs = suffix_features_and_logits(model, b, cases.flatten(0, 1))
                features = features.reshape(len(channels), count, -1)
                outputs = outputs.reshape(len(channels), count, -1)
                pred = outputs.argmax(2)
                ok = pred.eq(y.unsqueeze(0))
                relative = ((features - clean_feature.unsqueeze(0)).norm(dim=2) /
                            clean_feature.norm(dim=1).clamp_min(1e-12).unsqueeze(0))
                kl = F.kl_div(F.log_softmax(outputs, dim=2), clean_logprob.unsqueeze(0).expand_as(outputs),
                              reduction="none", log_target=True).sum(2)
                for j, channel in enumerate(channels):
                    correct[b, channel] += int(ok[j].sum())
                    c2w[b, channel] += int((base_ok & ~ok[j]).sum())
                    w2c[b, channel] += int((~base_ok & ok[j]).sum())
                    changed_count[b, channel] += int((pred[j] != base_pred).sum())
                    feature_rel[b, channel] += float(relative[j].sum())
                    logit_kl[b, channel] += float(kl[j].sum())
                    predictions[b, channel, start:end] = pred[j].cpu().numpy().astype(np.int16)
        predictions.flush()
        baseline_preds.flush()
        progress = {"fingerprint": fingerprint, "processed": end,
                    "baseline_correct": baseline_correct,
                    "correct": correct.tolist(), "correct_to_wrong": c2w.tolist(),
                    "wrong_to_correct": w2c.tolist(),
                    "prediction_changed": changed_count.tolist(),
                    "feature_rel_sum": feature_rel.tolist(), "logit_kl_sum": logit_kl.tolist(),
                    "elapsed_seconds_this_process": time.perf_counter() - started}
        temporary = progress_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress), encoding="utf-8")
        temporary.replace(progress_file)
        print(f"{args.mode} {args.model} {end}/{args.n} elapsed={progress['elapsed_seconds_this_process']:.1f}s",
              flush=True)

    baseline_pct = 100 * baseline_correct / args.n
    rows = []
    for b in range(blocks):
        for c in selected[b]:
            delta = (c2w[b, c] - w2c[b, c]) / args.n
            variance = max(0, (c2w[b, c] + w2c[b, c]) / args.n - delta * delta)
            radius = 100 * 1.96 * np.sqrt(variance / args.n)
            rows.append({"block": b, "channel": c, "images": args.n,
                         "baseline_top1_pct": baseline_pct,
                         "intervention_top1_pct": 100 * correct[b, c] / args.n,
                         "drop_pp": 100 * delta,
                         "drop_ci95_low_pp": 100 * delta - radius,
                         "drop_ci95_high_pp": 100 * delta + radius,
                         "correct_to_wrong": c2w[b, c], "wrong_to_correct": w2c[b, c],
                         "prediction_changed_pct": 100 * changed_count[b, c] / args.n,
                         "mean_final_feature_relative_l2": feature_rel[b, c] / args.n,
                         "mean_clean_to_perturbed_logit_kl": logit_kl[b, c] / args.n,
                         "mean_abs_cls_calibration": magnitudes[b, c],
                         "mean_abs_rank_in_block": ranks[b, c]})
    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({**fingerprint,
        "baseline_top1_pct": baseline_pct,
        "prediction_tensor": ("predictions.npy has shape [block, channel, image] in split order; "
                              "only evaluated_locations.csv entries are valid"),
        "elapsed_seconds_this_process": time.perf_counter() - started}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--mode", choices=["zero", "shared4", "separate4", "noise"], default="zero")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--ranges", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/calibration_ranges.csv"))
    parser.add_argument("--split", choices=["rank", "test", "audit_fresh"], default="rank")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--selected-csv", type=Path,
                        help="CSV with block and channel columns; omit for all locations")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--cifar-checkpoint", type=Path,
                        help="Use a CIFAR-10 fine-tuned checkpoint and its saved train split")
    parser.add_argument("--out", type=Path, default=Path("results/vit_cls_location_maps/augreg_tiny_zero_rank500"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
