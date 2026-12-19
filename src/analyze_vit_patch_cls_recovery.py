"""Measure accuracy recovery and image-level repair after CLS precision changes.

Reuses saved, paired predictions from completed patch-token quantization runs.
No model inference is repeated. Every row compares the same evaluation images.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("results")
OUT = ROOT / "vit_patch_cls_recovery"

STUDIES = [
    ("AugReg Tiny / ImageNet", 4, ROOT / "augreg_patch_cls_factorial/test10k",
     ROOT / "augreg_patch_cls_factorial/group_test10k"),
    ("AugReg Tiny / ImageNet", 6, ROOT / "augreg_patch_cls_factorial/test10k",
     ROOT / "augreg_patch_cls_factorial/group_test10k"),
    ("AugReg Tiny / fresh ImageNet", 6, ROOT / "augreg_patch_cls_factorial/fresh5k_seed1",
     ROOT / "augreg_patch_cls_factorial/group_fresh5k_seed1"),
    ("AugReg Tiny / embed quantized", 6, ROOT / "augreg_patch_cls_factorial/embed_test10k",
     ROOT / "augreg_patch_cls_factorial/group_embed_test10k"),
    ("DeiT Tiny / ImageNet", 4, ROOT / "vit_patch_cls_transfer/deit_tiny_test10k", None),
    ("DeiT Tiny / ImageNet", 6, ROOT / "vit_patch_cls_transfer/deit_tiny_test10k", None),
    ("AugReg Small / ImageNet", 6, ROOT / "vit_patch_cls_transfer/augreg_small_test5k", None),
    ("DeiT Small / ImageNet", 6, ROOT / "vit_patch_cls_transfer/deit_small_test5k", None),
    ("AugReg Tiny / CIFAR-10", 6, ROOT / "vit_patch_cls_transfer/cifar10_test10k", None),
    ("AugReg Tiny / CIFAR-100", 6, ROOT / "vit_patch_cls_transfer/cifar100_test10k", None),
    ("DeiT Tiny / CIFAR-10", 6, ROOT / "vit_patch_cls_transfer/deit_tiny_cifar10_test10k", None),
]


def load_paired(main: Path, extra: Path | None) -> pd.DataFrame:
    frame = pd.read_csv(main / "per_image_predictions.csv")
    if extra is not None:
        other = pd.read_csv(extra / "per_image_predictions.csv")
        if not frame.image_index.equals(other.image_index) or not frame.label.equals(other.label):
            raise ValueError(f"Image or label mismatch: {main}, {extra}")
        if not frame.fp32.equals(other.fp32):
            raise ValueError(f"FP32 predictions differ: {main}, {extra}")
        frame = frame.merge(other.drop(columns=["label", "fp32"]),
                            on="image_index", validate="one_to_one")
    return frame


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, patch, main, extra in STUDIES:
        frame = load_paired(main, extra)
        y = frame.label.to_numpy()
        ok = {"full_fp32": frame.fp32.to_numpy() == y}
        for col in frame.columns:
            prefix = f"patch{patch}_cls_"
            if col.startswith(prefix):
                ok[col[len(prefix):]] = frame[col].to_numpy() == y
        if "a4" not in ok or "a8" not in ok:
            raise ValueError(f"Missing A4 or A8 reference: {main}")
        n = len(y)
        lost = ok["full_fp32"] & ~ok["a4"]
        loss_count = int(lost.sum())
        a4_correct = int(ok["a4"].sum())
        fp32_correct = int(ok["full_fp32"].sum())
        a8_correct = int(ok["a8"].sum())
        for policy, target in ok.items():
            if policy == "full_fp32":
                continue
            target_correct = int(target.sum())
            new_correct = int((~ok["a4"] & target).sum())
            new_wrong = int((ok["a4"] & ~target).sum())
            restored = int((lost & target).sum())
            rows.append({
                "study": name, "patch_bits": patch, "policy": policy, "images": n,
                "fp32_top1_pct": 100 * fp32_correct / n,
                "a4_top1_pct": 100 * a4_correct / n,
                "a8_top1_pct": 100 * a8_correct / n,
                "policy_top1_pct": 100 * target_correct / n,
                "recovered_accuracy_pp": 100 * (target_correct-a4_correct) / n,
                "fp32_gap_pp": 100 * (fp32_correct-a4_correct) / n,
                "net_fp32_gap_recovered_pct":
                    (100 * (target_correct-a4_correct) / (fp32_correct-a4_correct)
                     if fp32_correct != a4_correct else np.nan),
                "a8_gain_recovered_pct":
                    (100 * (target_correct-a4_correct) / (a8_correct-a4_correct)
                     if a8_correct != a4_correct else np.nan),
                "a4_wrong_to_correct": new_correct,
                "a4_correct_to_wrong": new_wrong,
                "fp32_correct_a4_wrong": loss_count,
                "fp32_loss_restored": restored,
                "fp32_loss_restored_pct": 100 * restored/loss_count if loss_count else np.nan,
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "recovery_summary.csv", index=False)
    focus = result[(result.patch_bits == 6) &
                   (result.policy.isin(["selected41_a8", "c202_b6_8_9_10_a8",
                                          "late6_all_a8", "a8"])) &
                   ~result.study.str.contains("fresh|embed")]
    labels = list(dict.fromkeys(focus.study))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(labels))
    for j, (policy, color, title) in enumerate([
        ("selected41_a8", "#2563eb", "channel 41 × 4"),
        ("c202_b6_8_9_10_a8", "#38bdf8", "channel 202 × 4"),
        ("late6_all_a8", "#ea580c", "late 6 blocks"),
        ("a8", "#16a34a", "all CLS A8"),
    ]):
        values = []
        for label in labels:
            match = focus[(focus.study == label) & (focus.policy == policy)]
            values.append(float(match.net_fp32_gap_recovered_pct.iloc[0]) if len(match) else np.nan)
        ax.bar(x + (j-1.5)*.19, values, width=.18, color=color, label=title)
    ax.axhline(100, color="#475569", linewidth=1, linestyle="--")
    ax.set(ylabel="Net FP32 accuracy gap recovered (%)", xticks=x,
           xticklabels=labels, title="Recovery after patch A6 quantization")
    ax.tick_params(axis="x", rotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "recovery_rates.png", dpi=180)
    plt.close(fig)
    print(result[result.policy.isin(["selected41_a8", "c202_b6_8_9_10_a8",
                                        "late6_all_a8", "a8"])][
        ["study", "patch_bits", "policy", "net_fp32_gap_recovered_pct",
         "fp32_loss_restored_pct", "a4_wrong_to_correct", "a4_correct_to_wrong"]].to_string(index=False))


if __name__ == "__main__":
    run()
