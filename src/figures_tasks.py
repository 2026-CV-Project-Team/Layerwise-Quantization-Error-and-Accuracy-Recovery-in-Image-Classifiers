"""과업 비교 실험 그림. tasks_summary가 만든 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.tasks_summary
    python -m src.figures_tasks     # -> results/tasks/figures/*.png

그림 목록
- fig10_tasks:  과업별로 단위 출력 오차 / 그 오차가 만든 최종 출력 오차 / 복원했을 때 줄어드는 최종 출력 오차 비율
- fig11_bits:   과업별로 비트 수에 따른 정확도 (FP32 정확도를 1로 놓은 비율)

그리는 원칙은 figures.py와 같다(축 하나, 글자는 영어).
- fig10은 fig7_mechanism과 같은 배치다. 과업끼리 크기를 비교하려고 행마다 y축을 같이 쓴다(셋 다 비율이라 단위가 같음).
- fig11은 과업마다 클래스 수가 달라서 정확도(%)를 그대로 겹치지 않고 FP32 대비 비율로 그린다.
  선이 4개라 색에만 기대지 않도록 선 끝에 과업 이름을 직접 적는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .figures import AQUA, BLUE, INK, MUTED, ORANGE  # 가져오면서 figures.py의 글꼴·축 설정도 같이 적용된다
from .figures_propagation import short

NAMES = {"imagenet": "ImageNet-1K", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "flowers102": "Flowers102"}
CLASSES = {"imagenet": 1000, "cifar10": 10, "cifar100": 100, "flowers102": 102}
# 과업 색. ImageNet은 기준이라 회색, 나머지는 figures.py에서 쓰던 세 색
COLORS = {"imagenet": MUTED, "cifar10": BLUE, "cifar100": ORANGE, "flowers102": AQUA}


def fig_tasks(units: pd.DataFrame, out: Path, bit: int = 4) -> None:
    tasks = [t for t in NAMES if ((units.task == t) & (units.bit == bit)).any()]
    rows = [("nmse_local", "Error at the unit's own output\n(NMSE, only this unit quantized)", MUTED),
            ("out_single", "Error it causes at the logits\n(NMSE, only this unit quantized)", BLUE),
            ("out_gain_ratio", "Share of logit error removed\nwhen restored to FP32", ORANGE)]
    fig, axes = plt.subplots(3, len(tasks), figsize=(2.9 * len(tasks) + 0.8, 6.2), squeeze=False, sharey="row")
    for c, task in enumerate(tasks):
        g = units[(units.task == task) & (units.bit == bit)].sort_values("unit_idx")
        names = [short(u) for u in g.unit]
        for r, (col, label, color) in enumerate(rows):
            ax = axes[r, c]
            ax.bar(range(len(g)), g[col], width=0.62, color=color)
            ax.axhline(0, color=MUTED, linewidth=0.6)
            ax.set_xticks(range(len(g)), names if r == 2 else [""] * len(g), rotation=45, ha="right")
            ax.margins(x=0.03)
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(f"{NAMES[task]} ({CLASSES[task]} classes)\nFP32 {g.acc_fp32.iloc[0]:.1f}% -> "
                             f"W{bit}A{bit} {g.acc_all.iloc[0]:.1f}%", loc="left")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout()
    fig.savefig(out / "fig10_tasks.png")
    plt.close(fig)


def fig_bits(cond: pd.DataFrame, out: Path) -> None:
    bits = [8, 6, 5, 4]
    test = cond[cond.set == "test"].set_index(["task", "condition"]).acc
    tasks = [t for t in NAMES if (t, "FP32") in test.index]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ends = []
    for task in tasks:
        ratio = [test[(task, f"W{b}A{b}")] / test[(task, "FP32")] for b in bits]
        ax.plot(range(len(bits)), ratio, color=COLORS[task], linewidth=2, marker="o", markersize=4)
        ends.append((ratio[-1], task))
    # 선 끝 이름표가 겹치지 않게 아래에서부터 최소 간격을 두고 놓는다
    y_prev = -1.0
    for value, task in sorted(ends):
        y = max(value, y_prev + 0.06)
        ax.annotate(NAMES[task], (len(bits) - 1, value), xytext=(len(bits) - 0.86, y), textcoords="data",
                    va="center", color=INK, fontsize=7.5,
                    arrowprops={"arrowstyle": "-", "color": COLORS[task], "linewidth": 0.8})
        y_prev = y
    ax.set_xticks(range(len(bits)), [f"W{b}A{b}" for b in bits])
    ax.set_xlim(-0.2, len(bits) + 0.3)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Bit width (all units)")
    ax.set_ylabel("Test accuracy relative to FP32")
    ax.set_title("ResNet-18 on four tasks: accuracy kept after quantization", loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig11_bits.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/tasks"))
    args = p.parse_args()
    summary, out = args.root / "summary", args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_tasks(pd.read_csv(summary / "units.csv"), out)
    fig_bits(pd.read_csv(summary / "conditions.csv"), out)
    print("그림 저장:", sorted(f.name for f in out.glob("*.png")))


if __name__ == "__main__":
    main()
