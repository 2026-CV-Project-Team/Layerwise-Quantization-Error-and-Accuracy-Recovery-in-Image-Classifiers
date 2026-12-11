"""Test whether AugReg channel-202 outliers follow positional embeddings."""

from __future__ import annotations

import argparse
import csv
import json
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
from .qualitative_augreg_small_outlier import MODEL, collect


CORNERS = (0, 13, 182, 195)
CENTERS = (90, 91, 104, 105)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def top_stats(values):
    patch = np.abs(values[:, 1:])
    return patch.argmax(1), patch.max(1)


@torch.inference_mode()
def run(args):
    source = pd.read_csv(args.indices_csv)
    indices = source.image_index.to_numpy()[:args.n]
    images, _ = load_split("deit_tiny", "test")
    chosen = images[indices.tolist()]
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    original = model.pos_embed.detach().clone()
    assert original.shape[1] == 197

    baseline = collect(model, chosen, device, cfg)
    flipped = collect(model, chosen.flip(-1), device, cfg)
    swapped_pos = original.clone()
    for corner, center in zip(CORNERS, CENTERS):
        swapped_pos[:, 1 + corner] = original[:, 1 + center]
        swapped_pos[:, 1 + center] = original[:, 1 + corner]
    model.pos_embed.copy_(swapped_pos)
    swapped = collect(model, chosen, device, cfg)

    neutral_pos = original.clone()
    mean_pos = original[:, 1:].mean(dim=1)
    for corner in CORNERS:
        neutral_pos[:, 1 + corner] = mean_pos
    model.pos_embed.copy_(neutral_pos)
    neutralized = collect(model, chosen, device, cfg)
    model.pos_embed.copy_(original)

    blank = torch.full((1, 3, 224, 224), 128, dtype=torch.uint8)
    blank_values = collect(model, blank, device, cfg)
    conditions = {"baseline": baseline, "horizontal_flip": flipped,
                  "position_swap": swapped, "corner_neutralized": neutralized}
    rows = []
    summary = {"model": MODEL, "block": 6, "channel": 202, "images": len(indices),
               "corner_patch_indices": CORNERS, "center_patch_indices": CENTERS}
    for name, values in conditions.items():
        top, maximum = top_stats(values)
        summary[name] = {"top_corner_count": int(np.isin(top, CORNERS).sum()),
                         "top_center_count": int(np.isin(top, CENTERS).sum()),
                         "top_other_count": int((~np.isin(top, CORNERS + CENTERS)).sum()),
                         "median_max_abs": float(np.median(maximum)),
                         "p90_max_abs": float(np.quantile(maximum, .9))}
        rows.extend({"image_index": int(index), "condition": name,
                     "top_patch": int(t), "top_row": int(t // 14), "top_col": int(t % 14),
                     "max_abs_channel202": float(m)}
                    for index, t, m in zip(indices, top, maximum))
    blank_top, blank_max = top_stats(blank_values)
    summary["blank_gray"] = {"top_patch": int(blank_top[0]),
                             "top_is_corner": bool(blank_top[0] in CORNERS),
                             "max_abs": float(blank_max[0])}
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_image.csv", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # A fixed image from the original extreme-image selection illustrates the
    # location change; the aggregate counts above carry the main inference.
    focus = int(np.where(indices == 4752)[0][0]) if 4752 in indices else 0
    rgb = chosen[focus].permute(1, 2, 0).numpy()
    vmax = max(float(np.max(np.abs(v[focus, 1:]))) for v in conditions.values())
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    axes[0].imshow(rgb)
    axes[0].set_title(f"Original · #{indices[focus]}")
    for ax, (name, values) in zip(axes[1:], conditions.items()):
        top, _ = top_stats(values[focus:focus + 1])
        rr, cc = divmod(int(top[0]), 14)
        ax.imshow(rgb)
        ax.imshow(np.abs(values[focus, 1:]).reshape(14, 14),
                  extent=(0, 224, 224, 0), interpolation="nearest",
                  vmin=0, vmax=vmax, cmap="magma", alpha=.68)
        ax.add_patch(plt.Rectangle((cc * 16, rr * 16), 16, 16,
                                   fill=False, edgecolor="cyan", linewidth=2))
        ax.set_title(f"{name}\nmax patch ({rr},{cc})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "position_intervention.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices-csv", type=Path, required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 8:
        parser.error("--n must be at least 8")
    run(args)


if __name__ == "__main__":
    main()
