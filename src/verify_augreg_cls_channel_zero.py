"""Zero each block-9 CLS channel as a diagnostic control for the A4 sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .qualitative_augreg_outlier import MODEL
from .verify_augreg_cls_channel_sweep import sweep


def load_cached(root, split):
    cache = root / "cache"
    return (np.load(cache / f"{split}_block9.npy", mmap_mode="r"),
            np.load(cache / f"{split}_baseline_logits.npy"),
            np.load(cache / f"{split}_labels.npy"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/augreg_cls_channel_sweep"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--controls", type=int, default=6)
    args = p.parse_args()
    table = pd.read_csv(args.root / "calibration_ranges.csv")
    ranges = tuple(torch.tensor(table[column].to_numpy()) for column in
                   ("shared_min", "shared_max", "cls_min", "cls_max"))
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    rank = sweep(model, *load_cached(args.root, "rank"), list(range(model.num_features)),
                 ranges, device, args.batch, args.group, "rank", mode="zero")
    rank = rank.rename(columns={"quant_top1_pct": "zero_top1_pct",
                                "mean_cls_abs_error": "mean_removed_abs_value"})
    rank.to_csv(args.root / "rank_zero_all_channels.csv", index=False)
    ranked = rank.sort_values(["drop_pp", "prediction_changed"], ascending=False)
    top = ranked.head(args.top).channel.astype(int).tolist()
    bottom = ranked.tail(args.controls).channel.astype(int).tolist()
    selected = list(dict.fromkeys(top + bottom + [41, 39, 34]))
    (args.root / "zero_selection.json").write_text(json.dumps({
        "top_by_rank_drop": top, "bottom_by_rank_drop": bottom,
        "extra_controls": [41, 39, 34], "selected": selected,
    }, indent=2), encoding="utf-8")
    test = sweep(model, *load_cached(args.root, "test"), selected, ranges, device,
                 args.batch, args.group, "test", mode="zero")
    test = test.rename(columns={"quant_top1_pct": "zero_top1_pct",
                                "mean_cls_abs_error": "mean_removed_abs_value"})
    test.to_csv(args.root / "test_zero_selected_channels.csv", index=False)


if __name__ == "__main__":
    main()
