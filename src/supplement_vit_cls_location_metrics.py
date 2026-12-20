"""Add final feature change and logit KL to a completed CLS location map."""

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
from .verify_augreg_cls_block_channel_grid import states_and_logits
from .verify_vit_cls_location_maps import suffix_features_and_logits


@torch.inference_mode()
def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    source_run = json.loads((args.source / "run.json").read_text(encoding="utf-8"))
    if source_run["mode"] != "zero":
        raise ValueError("This supplement currently expects a zero map")
    device = pick_device()
    model = timm.create_model(source_run["model"], pretrained=True).eval().to(device)
    blocks, width = len(model.blocks), model.num_features
    n = source_run["n"]
    saved_predictions = np.load(args.source / "predictions.npy", mmap_mode="r")
    saved_baseline = np.load(args.source / "baseline_predictions.npy", mmap_mode="r")
    if saved_predictions.shape != (blocks, width, n) or saved_baseline.shape != (n,):
        raise ValueError("Source predictions do not cover the full map")
    images, _ = load_split("deit_tiny", source_run["split"])
    images = images[source_run["offset"]:source_run["offset"] + n]
    progress_file = args.out / "progress.json"
    fingerprint = {"source": str(args.source), "model": source_run["model"],
                   "split": source_run["split"], "offset": source_run["offset"],
                   "n": n, "batch": args.batch, "group": args.group}
    if progress_file.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress["fingerprint"] != fingerprint:
            raise ValueError("Progress belongs to another run")
        processed = progress["processed"]
        feature_sum = np.asarray(progress["feature_rel_sum"], dtype=np.float64)
        kl_sum = np.asarray(progress["logit_kl_sum"], dtype=np.float64)
    else:
        processed = 0
        feature_sum = np.zeros((blocks, width), dtype=np.float64)
        kl_sum = np.zeros((blocks, width), dtype=np.float64)
    for start in range(processed, n, args.batch):
        end = min(start + args.batch, n)
        count = end - start
        states, clean_logits = states_and_logits(
            model, prep(images[start:end], device, model.pretrained_cfg))
        clean_feature = model.forward_head(model.norm(states[-1]), pre_logits=True).float()
        clean_logprob = F.log_softmax(clean_logits.float(), dim=1)
        if not np.array_equal(clean_logits.argmax(1).cpu().numpy(), saved_baseline[start:end]):
            raise AssertionError("Baseline predictions differ from saved run")
        for b, state in enumerate(states):
            for first in range(0, width, args.group):
                channels = list(range(first, min(first + args.group, width)))
                cases = state.unsqueeze(0).expand(len(channels), -1, -1, -1).clone()
                for j, channel in enumerate(channels):
                    cases[j, :, 0, channel] = 0
                features, logits = suffix_features_and_logits(model, b, cases.flatten(0, 1))
                features = features.reshape(len(channels), count, -1)
                logits = logits.reshape(len(channels), count, -1)
                pred = logits.argmax(2).cpu().numpy()
                for j, channel in enumerate(channels):
                    if not np.array_equal(pred[j], saved_predictions[b, channel, start:end]):
                        raise AssertionError(f"Prediction mismatch at {(b, channel, start)}")
                relative = ((features - clean_feature.unsqueeze(0)).norm(dim=2) /
                            clean_feature.norm(dim=1).clamp_min(1e-12).unsqueeze(0))
                kl = F.kl_div(F.log_softmax(logits, dim=2), clean_logprob.unsqueeze(0).expand_as(logits),
                              reduction="none", log_target=True).sum(2)
                for j, channel in enumerate(channels):
                    feature_sum[b, channel] += float(relative[j].sum())
                    kl_sum[b, channel] += float(kl[j].sum())
        progress = {"fingerprint": fingerprint, "processed": end,
                    "feature_rel_sum": feature_sum.tolist(), "logit_kl_sum": kl_sum.tolist()}
        temp = progress_file.with_suffix(".tmp")
        temp.write_text(json.dumps(progress), encoding="utf-8")
        temp.replace(progress_file)
        print(f"supplement {end}/{n} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    rows = pd.read_csv(args.source / "summary.csv")
    rows["prediction_changed_pct"] = [
        100 * np.mean(saved_predictions[b, c] != saved_baseline)
        for b, c in zip(rows.block, rows.channel)]
    rows["mean_final_feature_relative_l2"] = [feature_sum[b, c] / n
                                               for b, c in zip(rows.block, rows.channel)]
    rows["mean_clean_to_perturbed_logit_kl"] = [kl_sum[b, c] / n
                                                for b, c in zip(rows.block, rows.channel)]
    rows.to_csv(args.out / "augmented_summary.csv", index=False)
    (args.out / "run.json").write_text(json.dumps({**fingerprint,
        "metrics": "feature relative L2 and KL(clean||perturbed)",
        "source_prediction_match": "all block/channel/image predictions matched exactly",
        "elapsed_seconds": time.perf_counter()-started}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(
        "results/vit_cls_sensitivity/a1_augreg_tiny_zero_rank500"))
    parser.add_argument("--out", type=Path, default=Path(
        "results/vit_cls_sensitivity/a1_augreg_tiny_supplement"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--group", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
