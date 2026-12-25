"""Pair shared-range and CLS-separate-range policy predictions by image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/vit_cls_range_baseline")
CASES = {
    "augreg_tiny_imagenet": [
        Path("results/augreg_patch_cls_factorial/test10k/per_image_predictions.csv"),
        Path("results/augreg_patch_cls_factorial/group_test10k/per_image_predictions.csv")],
    "deit_tiny_imagenet": [Path("results/vit_patch_cls_transfer/deit_tiny_test10k/per_image_predictions.csv")],
    "augreg_small_imagenet": [Path("results/vit_patch_cls_transfer/augreg_small_test5k/per_image_predictions.csv")],
    "deit_small_imagenet": [Path("results/vit_patch_cls_transfer/deit_small_test5k/per_image_predictions.csv")],
    "augreg_tiny_cifar10": [Path("results/vit_patch_cls_transfer/cifar10_test10k/per_image_predictions.csv")],
    "augreg_tiny_cifar100": [Path("results/vit_patch_cls_transfer/cifar100_test10k/per_image_predictions.csv")],
    "deit_tiny_cifar10": [Path("results/vit_patch_cls_transfer/deit_tiny_cifar10_test10k/per_image_predictions.csv")],
    "augreg_tiny_fresh5k_seed1": [
        Path("results/augreg_patch_cls_factorial/fresh5k_seed1/per_image_predictions.csv"),
        Path("results/augreg_patch_cls_factorial/group_fresh5k_seed1/per_image_predictions.csv")],
}
POLICIES = ("a4", "early6_all_a8", "late6_all_a8", "a8", "fp32")
CHANNELS = {
    "augreg_tiny_imagenet": ("selected41_a8", "control34_a8"),
    "deit_tiny_imagenet": ("selected41_a8", "control34_a8"),
    "augreg_small_imagenet": ("c202_b6_8_9_10_a8", "c41_b6_8_9_10_a8"),
    "deit_small_imagenet": ("c256_b7to10_a8", "selected41_a8"),
    "augreg_tiny_cifar10": ("selected41_a8", "control34_a8"),
    "augreg_tiny_cifar100": ("selected41_a8", "control34_a8"),
    "deit_tiny_cifar10": ("selected41_a8", "control34_a8"),
}


def paired(left: np.ndarray, right: np.ndarray) -> tuple[float, float, float, int, int]:
    """Return left-right accuracy difference and paired normal 95% interval in pp."""
    d = left.astype(float) - right.astype(float)
    mean = 100 * d.mean()
    half = 196 * d.std(ddof=1) / np.sqrt(len(d))
    return mean, mean - half, mean + half, int((left & ~right).sum()), int((~left & right).sum())


def run() -> None:
    policy_rows = []
    gap_rows = []
    channel_rows = []
    for case, shared_paths in CASES.items():
        separate = pd.read_csv(ROOT / case / "per_image_predictions.csv")
        keys = ["image_index", "label"]
        shared = pd.read_csv(shared_paths[0])
        for path in shared_paths[1:]:
            additional = pd.read_csv(path)
            columns = [c for c in additional if c not in shared or c in keys]
            shared = shared.merge(additional[columns], on=keys, how="inner", validate="one_to_one")
        joined = shared.merge(separate, on=keys, how="inner", suffixes=("_shared", "_separate"),
                              validate="one_to_one")
        if len(joined) != len(separate) or len(joined) != len(shared):
            raise ValueError(f"Prediction rows differ for {case}")
        if not (joined.fp32_shared.to_numpy() == joined.fp32_separate.to_numpy()).all():
            raise ValueError(f"FP32 predictions differ for {case}")
        y = joined.label.to_numpy()
        correctness = {}
        for policy in POLICIES:
            name = f"patch6_cls_{policy}"
            if name + "_shared" not in joined:
                continue
            a = joined[name + "_shared"].to_numpy() == y
            b = joined[name + "_separate"].to_numpy() == y
            correctness[policy] = (a, b)
            diff, lo, hi, a_only, b_only = paired(b, a)
            policy_rows.append({
                "case": case, "policy": policy, "images": len(y),
                "shared_top1_pct": 100 * a.mean(), "separate_top1_pct": 100 * b.mean(),
                "separate_minus_shared_pp": diff, "ci95_low_pp": lo, "ci95_high_pp": hi,
                "separate_only_correct": a_only, "shared_only_correct": b_only,
            })
        early_shared, early_separate = correctness["early6_all_a8"]
        late_shared, late_separate = correctness["late6_all_a8"]
        _, a4_separate = correctness["a4"]
        shared_gap, shared_lo, shared_hi, *_ = paired(late_shared, early_shared)
        separate_gap, separate_lo, separate_hi, *_ = paired(late_separate, early_separate)
        delta = ((late_separate.astype(float) - early_separate.astype(float)) -
                 (late_shared.astype(float) - early_shared.astype(float)))
        delta_mean = 100 * delta.mean()
        delta_half = 196 * delta.std(ddof=1) / np.sqrt(len(delta))
        separate_a4_vs_shared_late, cross_lo, cross_hi, *_ = paired(a4_separate, late_shared)
        separate_late_vs_a4, late_a4_lo, late_a4_hi, *_ = paired(late_separate, a4_separate)
        gap_rows.append({
            "case": case, "images": len(y),
            "shared_late_minus_early_pp": shared_gap,
            "shared_ci95_low_pp": shared_lo, "shared_ci95_high_pp": shared_hi,
            "separate_late_minus_early_pp": separate_gap,
            "separate_ci95_low_pp": separate_lo, "separate_ci95_high_pp": separate_hi,
            "gap_change_separate_minus_shared_pp": delta_mean,
            "gap_change_ci95_low_pp": delta_mean - delta_half,
            "gap_change_ci95_high_pp": delta_mean + delta_half,
            "separate_a4_minus_shared_late6_pp": separate_a4_vs_shared_late,
            "separate_a4_vs_shared_late6_ci95_low_pp": cross_lo,
            "separate_a4_vs_shared_late6_ci95_high_pp": cross_hi,
            "separate_late6_minus_a4_pp": separate_late_vs_a4,
            "separate_late6_minus_a4_ci95_low_pp": late_a4_lo,
            "separate_late6_minus_a4_ci95_high_pp": late_a4_hi,
        })
        channel_path = ROOT / f"channel_{case}" / "per_image_predictions.csv"
        if channel_path.exists():
            channel = pd.read_csv(channel_path)
            one = separate.merge(channel, on=keys, how="inner", suffixes=("_main", "_channel"),
                                 validate="one_to_one")
            if len(one) != len(separate) or not (
                one.fp32_main.to_numpy() == one.fp32_channel.to_numpy()
            ).all():
                raise ValueError(f"Channel run differs for {case}")
            primary, control = CHANNELS[case]
            base_ok = one.patch6_cls_a4.to_numpy() == one.label.to_numpy()
            primary_ok = one[f"patch6_cls_{primary}"].to_numpy() == one.label.to_numpy()
            control_ok = one[f"patch6_cls_{control}"].to_numpy() == one.label.to_numpy()
            p_gain, p_lo, p_hi, *_ = paired(primary_ok, base_ok)
            c_gain, c_lo, c_hi, *_ = paired(control_ok, base_ok)
            p_minus_c, pc_lo, pc_hi, *_ = paired(primary_ok, control_ok)
            channel_rows.append({
                "case": case, "images": len(one), "base_a4_top1_pct": 100 * base_ok.mean(),
                "primary_policy": primary, "primary_top1_pct": 100 * primary_ok.mean(),
                "primary_gain_pp": p_gain, "primary_ci95_low_pp": p_lo,
                "primary_ci95_high_pp": p_hi,
                "control_policy": control, "control_top1_pct": 100 * control_ok.mean(),
                "control_gain_pp": c_gain, "control_ci95_low_pp": c_lo,
                "control_ci95_high_pp": c_hi,
                "primary_minus_control_pp": p_minus_c,
                "primary_control_ci95_low_pp": pc_lo,
                "primary_control_ci95_high_pp": pc_hi,
            })
    pd.DataFrame(policy_rows).to_csv(ROOT / "policy_paired.csv", index=False)
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(ROOT / "block_gap_paired.csv", index=False)
    if channel_rows:
        pd.DataFrame(channel_rows).to_csv(ROOT / "channel_paired.csv", index=False)
    print(gaps.to_string(index=False))
    if channel_rows:
        print(pd.DataFrame(channel_rows).to_string(index=False))


if __name__ == "__main__":
    run()
