"""Localize the block7 channel-41 corner jump to attention or MLP."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    b = model.blocks[7]
    modules = {"block6_out": model.blocks[6], "block7_norm1": b.norm1,
               "block7_attn_out": b.attn, "block7_norm2": b.norm2,
               "block7_mlp_out": b.mlp, "block7_out": b}
    kept = {name: [] for name in modules}
    handles = []
    for name, module in modules.items():
        def hook(_module, _inputs, output, key=name):
            kept[key].append(output[:, :, 41].detach().float().cpu())
        handles.append(module.register_forward_hook(hook))
    try:
        for start in range(0, len(selected), 64):
            model(prep(selected[start:start + 64], device, model.pretrained_cfg))
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for name in modules:
        values = torch.cat(kept[name]).numpy()
        patch = np.abs(values[:, 1:])
        other = np.array([i for i in range(196) if i not in CORNERS])
        rows.append({"stage": name, "test_images": len(selected),
                     "top_corner_fraction": float(np.isin(patch.argmax(1), CORNERS).mean()),
                     "median_max_abs_patch": float(np.median(patch.max(1))),
                     "median_abs_corner": float(np.median(patch[:, CORNERS])),
                     "median_abs_noncorner": float(np.median(patch[:, other])),
                     "median_abs_cls": float(np.median(np.abs(values[:, 0])))})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "block7_stages.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = [row["stage"].replace("block7_", "") for row in rows]
    axes[0].bar(names, [row["median_max_abs_patch"] for row in rows], color="tab:orange")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Median largest |channel 41| per image (log scale)")
    axes[1].bar(names, [row["top_corner_fraction"] for row in rows], color="tab:blue")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Fraction whose largest patch is a corner")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle("ViT-Tiny AugReg: block7 corner outlier arises in the MLP")
    fig.tight_layout()
    fig.savefig(args.out / "block7_origin.png", dpi=180)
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
