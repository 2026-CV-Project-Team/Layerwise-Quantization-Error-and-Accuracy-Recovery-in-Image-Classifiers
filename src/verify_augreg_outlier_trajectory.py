"""Trace channel-41 corner outliers across AugReg's 12 blocks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import timm

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_outlier import MODEL, prep


CORNERS = (0, 13, 182, 195)


@torch.inference_mode()
def run(args):
    indices = pd.read_csv(args.indices_csv).image_index.to_numpy()[:args.n]
    images, _ = load_split("deit_tiny", "test")
    selected = images[indices.tolist()]
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    kept = {i: [] for i in range(12)}
    handles = []
    for i, block in enumerate(model.blocks):
        def hook(_module, _inputs, output, index=i):
            kept[index].append(output[:, :, 41].detach().float().cpu())
        handles.append(block.register_forward_hook(hook))
    try:
        for start in range(0, len(selected), 64):
            model(prep(selected[start:start + 64], device, model.pretrained_cfg))
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for i in range(12):
        values = torch.cat(kept[i]).numpy()
        patch = np.abs(values[:, 1:])
        top = patch.argmax(1)
        rows.append({"block": i, "test_images": len(selected),
                     "top_corner_fraction": float(np.isin(top, CORNERS).mean()),
                     "median_max_abs_patch": float(np.median(patch.max(1))),
                     "p90_max_abs_patch": float(np.quantile(patch.max(1), .9)),
                     "median_abs_cls": float(np.median(np.abs(values[:, 0]))),
                     "patch_abs_p99": float(np.quantile(patch, .99))})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    blocks = [row["block"] for row in rows]
    ax.plot(blocks, [row["top_corner_fraction"] for row in rows], "o-", color="tab:blue")
    ax.set_ylabel("Fraction whose largest channel-41 patch is a corner", color="tab:blue")
    ax.set_ylim(-.03, 1.03)
    ax.set_xlabel("Block index")
    ax.set_xticks(blocks)
    bx = ax.twinx()
    bx.plot(blocks, [row["median_max_abs_patch"] for row in rows], "s-", color="tab:orange")
    bx.set_ylabel("Median largest |channel 41| per image", color="tab:orange")
    fig.tight_layout()
    fig.savefig(args.out / "trajectory.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices-csv", type=Path, required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    run(args)


if __name__ == "__main__":
    main()
