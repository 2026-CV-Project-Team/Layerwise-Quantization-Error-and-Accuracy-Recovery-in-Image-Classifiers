"""Plot the accuracy and ideal packed-storage tradeoff of selective CLS precision."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path("results")
OUT = ROOT / "augreg_cls_selective_precision" / "accuracy_storage.png"


def main() -> None:
    local = pd.concat([
        pd.read_csv(ROOT / "augreg_cls_selective_precision_test10k" / "summary.csv"),
        pd.read_csv(ROOT / "augreg_cls_selective_precision_test10k_late_sweep" / "summary.csv"),
    ]).drop_duplicates("policy")
    full = pd.read_csv(ROOT / "augreg_full_cls_precision_channel_test10k" / "summary.csv")
    labels_local = {
        "all_cls4": "all A4", "a8_b7to10_c41": "B7–10 c41 A8",
        "a8_b7to10_all": "B7–10 A8", "a8_b0to3_all": "B0–3 A8",
        "a8_b7to11_all": "B7–11 A8", "a8_b6to11_all": "B6–11 A8",
        "a8_b5to11_all": "B5–11 A8", "all_cls8": "all A8",
    }
    labels_full = {
        "w4a4_shared": "all CLS A4", "a8_b7to10_c41": "B7–10 c41 A8",
        "a8_b7to10_all": "B7–10 A8", "a8_b0to3_all": "B0–3 A8",
        "a8_b6to11_all": "B6–11 A8", "a8_all_cls": "all CLS A8",
    }
    offsets_local = {
        "all_cls4": (5, 6), "a8_b7to10_c41": (6, 7),
        "a8_b7to10_all": (5, -15), "a8_b0to3_all": (5, 7),
        "a8_b7to11_all": (-5, 9), "a8_b6to11_all": (5, -15),
        "a8_b5to11_all": (5, 9), "all_cls8": (-5, 8),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    colors = {"a8_b0to3_all": "#d95f02", "a8_b7to10_c41": "#7570b3",
              "a8_b6to11_all": "#1b9e77", "all_cls8": "#1b9e77",
              "a8_all_cls": "#1b9e77"}
    for _, row in local.iterrows():
        if row.policy not in labels_local:
            continue
        x = row.cls_packed_bytes_per_image / 1024
        y = row.top1_pct
        axes[0].scatter(x, y, s=55, color=colors.get(row.policy, "#377eb8"))
        offset = offsets_local[row.policy]
        axes[0].annotate(labels_local[row.policy], (x, y), xytext=offset,
                         textcoords="offset points", fontsize=8,
                         ha="right" if offset[0] < 0 else "left")
    axes[0].set(xlabel="CLS block-output storage per image (KiB)",
                ylabel="ImageNet top-1 (%)", title="Local CLS activation quantization")
    for _, row in full.iterrows():
        x = (row.estimated_model_bytes_w4a4 - full.estimated_model_bytes_w4a4.min()) / 1024
        y = row.top1_pct
        axes[1].scatter(x, y, s=55, color=colors.get(row.policy, "#377eb8"))
        axes[1].annotate(labels_full[row.policy], (x, y), xytext=(5, 5),
                         textcoords="offset points", fontsize=8)
    axes[1].set(xlabel="Extra estimated model metadata over W4A4 (KiB)",
                ylabel="ImageNet top-1 (%)", title="Full W4A4 with selective CLS A8")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0, top=82)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
