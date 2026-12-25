"""Plot matched-budget block/channel CLS A8 policies on independent test images."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SOURCE = Path("results/augreg_cls_joint_policies/test10k/summary.csv")
OUTPUT = Path("results/augreg_cls_joint_policies/accuracy_by_budget.png")


def main() -> None:
    table = pd.read_csv(SOURCE).set_index("policy")
    panels = [
        ("4 A8 positions", [
            ("Top individual gain", "joint_top4"),
            ("CLS41, blocks 7–10", "a8_b7to10_c41"),
            ("Random, same blocks", "joint_random4_blockmatched"),
        ]),
        ("12 A8 positions", [
            ("Top individual gain", "joint_top12"),
            ("One per block", "joint_perblock1"),
            ("Top initial error", "joint_error12"),
            ("CLS41, all blocks", "joint_c41_all12"),
            ("Random, same blocks", "joint_error12_blockmatched"),
        ]),
        ("48 A8 positions", [
            ("Top individual gain", "joint_top48"),
            ("Four per block", "joint_perblock4"),
            ("Random, same blocks", "joint_random48_blockmatched"),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharex=True, constrained_layout=True)
    for ax, (title, choices) in zip(axes, panels):
        names = [label for label, _ in choices]
        values = [table.loc[policy, "top1_pct"] for _, policy in choices]
        colors = ["#d95f02" if "Random" in label else "#1b9e77"
                  if "CLS41" in label or "Top initial error" in label else "#377eb8"
                  for label in names]
        y = range(len(names))
        ax.barh(y, values, color=colors)
        ax.set_yticks(list(y), names, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlim(0, 82)
        ax.grid(axis="x", alpha=0.2)
        for index, value in enumerate(values):
            ax.text(value + 1, index, f"{value:.2f}%", va="center", fontsize=9)
        ax.axvline(table.loc["all_cls4", "top1_pct"], linestyle=":",
                   color="#777777", linewidth=1)
        ax.axvline(table.loc["all_cls8", "top1_pct"], linestyle="--",
                   color="#555555", linewidth=1)
    axes[0].set_xlabel("ImageNet top-1 (%)")
    axes[1].set_xlabel("ImageNet top-1 (%)")
    axes[2].set_xlabel("ImageNet top-1 (%)")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
