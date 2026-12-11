"""Check whether ViT-Small AugReg channel-202 outliers follow mirrored positional embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .qualitative_augreg_small_outlier import MODEL, collect


@torch.inference_mode()
def run(indices_csv: Path, out: Path) -> None:
    source = pd.read_csv(indices_csv)
    indices = source.image_index.to_numpy()
    images, _ = load_split("deit_tiny", "test")
    chosen = images[indices.tolist()]
    model = timm.create_model(MODEL, pretrained=True).eval().to(pick_device())
    original = model.pos_embed.detach().clone()
    flipped = original.clone()
    flipped[:, 1:] = original[:, 1:].reshape(1, 14, 14, -1).flip(2).reshape(1, 196, -1)
    model.pos_embed.copy_(flipped)
    values = collect(model, chosen, pick_device(), model.pretrained_cfg)
    transformed = np.abs(values[:, 1:]).argmax(axis=1)
    baseline = source.top_patch_row.to_numpy() * 14 + source.top_patch_col.to_numpy()
    mirror = baseline // 14 * 14 + (13 - baseline % 14)
    summary = {
        "model": MODEL,
        "block": 6,
        "channel": 202,
        "images": len(indices),
        "position_flip_matches_mirrored_baseline": int((transformed == mirror).sum()),
        "position_flip_matches_unchanged_baseline": int((transformed == baseline).sum()),
        "position_flip_top_corners": int(np.isin(transformed, [0, 13, 182, 195]).sum()),
        "position_flip_median_max_abs": float(np.median(np.abs(values[:, 1:]).max(axis=1))),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.indices_csv, args.out)
