"""Spatial audit of AugReg block9 channel-41 patch outliers and CLS quantization."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import timm

from .exp_imagenet import pick_device
from .imagenet_data import load_split
from .quant.quantizer import act_qparams, fake_quant_act


MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
CHANNEL = 202
BLOCK = 6


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def prep(images: torch.Tensor, device, cfg: dict) -> torch.Tensor:
    x = images.to(device).float() / 255
    mean = x.new_tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = x.new_tensor(cfg["std"]).view(1, 3, 1, 1)
    return (x - mean) / std


def contrast(images: torch.Tensor) -> np.ndarray:
    # Std of RGB pixel values within each 16x16 input patch.
    x = images.float().unfold(2, 16, 16).unfold(3, 16, 16)
    x = x.permute(0, 2, 3, 1, 4, 5).reshape(len(images), 14, 14, -1)
    return x.std(-1).cpu().numpy().reshape(len(images), 196)


@torch.inference_mode()
def collect(model, images, device, cfg, batch_size=64):
    kept = []
    def hook(_module, _inputs, output):
        kept.append(output[:, :, CHANNEL].detach().float().cpu())
    handle = model.blocks[BLOCK].register_forward_hook(hook)
    try:
        for start in range(0, len(images), batch_size):
            model(prep(images[start:start + batch_size], device, cfg))
    finally:
        handle.remove()
    return torch.cat(kept).numpy()


def quantize(values: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    t = torch.from_numpy(values.copy()).float()
    params = act_qparams(torch.tensor(lo), torch.tensor(hi), bits)
    return fake_quant_act(t, *params).numpy()


def corr_by_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ar = np.argsort(np.argsort(a, axis=1), axis=1).astype(float)
    br = np.argsort(np.argsort(b, axis=1), axis=1).astype(float)
    ar -= ar.mean(1, keepdims=True)
    br -= br.mean(1, keepdims=True)
    return (ar * br).sum(1) / np.sqrt((ar * ar).sum(1) * (br * br).sum(1))


@torch.inference_mode()
def run(args):
    device = pick_device()
    model = timm.create_model(MODEL, pretrained=True).eval().to(device)
    cfg = model.pretrained_cfg
    calibration, _ = load_split("deit_tiny", "calib")
    test, labels = load_split("deit_tiny", "test")
    rng = np.random.default_rng(args.seed)
    indices = np.sort(rng.choice(len(test), args.n_test, replace=False))

    calib_values = collect(model, calibration, device, cfg)
    test_values = collect(model, test[indices.tolist()], device, cfg)
    cls_cal, patch_cal = calib_values[:, 0], calib_values[:, 1:].reshape(-1)
    cls_test, patch_test = test_values[:, 0], test_values[:, 1:]
    shared_range = (float(calib_values.min()), float(calib_values.max()))
    cls_range = (float(cls_cal.min()), float(cls_cal.max()))
    q_shared = quantize(cls_test, *shared_range, args.bits)
    q_cls = quantize(cls_test, *cls_range, args.bits)
    patch_abs = np.abs(patch_test)
    max_abs = patch_abs.max(1)
    top_index = patch_abs.argmax(1)
    patch_contrast = contrast(test[indices.tolist()])
    correlations = corr_by_image(patch_abs, patch_contrast)
    rows = []
    for j, index in enumerate(indices):
        rows.append({"image_index": int(index), "true_class": int(labels[index]),
                     "cls_value": float(cls_test[j]),
                     "cls_quant_shared": float(q_shared[j]),
                     "cls_quant_own": float(q_cls[j]),
                     "top_patch_row": int(top_index[j] // 14),
                     "top_patch_col": int(top_index[j] % 14),
                     "top_patch_abs": float(max_abs[j]),
                     "top_patch_contrast": float(patch_contrast[j, top_index[j]]),
                     "spearman_abs_channel_vs_input_contrast": float(correlations[j])})
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_image.csv", rows)

    # Select illustrative extremes and a fixed random audit; never interpret this
    # selection as an estimate of how frequent the visual pattern is.
    extreme = np.argsort(-max_abs)[:4].tolist()
    rest = np.setdiff1d(np.arange(len(indices)), extreme)
    random_sample = rng.choice(rest, 4, replace=False).tolist()
    chosen = extreme + random_sample
    summary = {
        "model": MODEL, "block": BLOCK, "channel": CHANNEL,
        "calibration_images": len(calibration), "test_images": len(indices),
        "test_sampling_seed": args.seed, "bits": args.bits,
        "model_input_mean": cfg.get("mean"), "model_input_std": cfg.get("std"),
        "shared_calibration_range": shared_range, "cls_only_calibration_range": cls_range,
        "cls_mapped_to_zero_shared_fraction": float(np.mean(q_shared == 0)),
        "cls_mapped_to_zero_cls_only_fraction": float(np.mean(q_cls == 0)),
        "cls_mae_shared": float(np.mean(np.abs(q_shared - cls_test))),
        "cls_mae_cls_only": float(np.mean(np.abs(q_cls - cls_test))),
        "test_patch_abs_p50": float(np.quantile(patch_abs, .5)),
        "test_patch_abs_p99": float(np.quantile(patch_abs, .99)),
        "test_patch_abs_p999": float(np.quantile(patch_abs, .999)),
        "test_patch_abs_max": float(patch_abs.max()),
        "spearman_median_abs_channel_vs_input_contrast": float(np.median(correlations)),
        "selected_extreme_indices": indices[extreme].tolist(),
        "selected_random_indices": indices[random_sample].tolist(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # One common color range keeps extreme and random examples directly comparable.
    vmax = float(np.quantile(patch_abs, .999))
    fig, axes = plt.subplots(4, 4, figsize=(15, 16))
    for k, j in enumerate(chosen):
        row = k // 2
        col = (k % 2) * 2
        rgb = test[int(indices[j])].permute(1, 2, 0).numpy()
        values = patch_abs[j].reshape(14, 14)
        axes[row, col].imshow(rgb)
        axes[row, col].set_title(f"{'Extreme' if k < 4 else 'Random'} · image {indices[j]}")
        axes[row, col + 1].imshow(rgb)
        axes[row, col + 1].imshow(values, extent=(0, 224, 224, 0), cmap="magma",
                                  vmin=0, vmax=vmax, alpha=.67, interpolation="nearest")
        rr, cc = divmod(int(top_index[j]), 14)
        axes[row, col + 1].add_patch(plt.Rectangle((cc * 16, rr * 16), 16, 16,
                                                    fill=False, edgecolor="cyan", linewidth=2))
        axes[row, col + 1].set_title(f"|channel 202| · max {max_abs[j]:.1f}")
        for ax in (axes[row, col], axes[row, col + 1]):
            ax.axis("off")
    fig.suptitle("ViT-Small AugReg, block6 patch tokens: channel 202 magnitude\n"
                 "Cyan square marks the largest patch; common heatmap scale", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(args.out / "spatial_examples.png", dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(min(shared_range[0], cls_range[0]), max(shared_range[1], cls_range[1]), 100)
    ax.hist(patch_test.reshape(-1), bins=bins, alpha=.65, label="patch values", density=True)
    ax.hist(cls_test, bins=bins, alpha=.65, label="CLS values", density=True)
    ax.axvline(shared_range[0], color="black", linestyle="--", linewidth=1)
    ax.axvline(shared_range[1], color="black", linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Block9 channel 202 value")
    ax.set_ylabel("Density (log scale)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "value_distribution.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 8 <= args.n_test <= 10000 or args.bits not in (4, 5, 6, 8):
        parser.error("Expected 8 <= --n-test <= 10000 and bit in 4,5,6,8")
    run(args)


if __name__ == "__main__":
    main()
