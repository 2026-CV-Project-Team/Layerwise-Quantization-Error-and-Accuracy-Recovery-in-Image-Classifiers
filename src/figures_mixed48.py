"""4·8비트 전수 비교 그림. exp_imagenet_mixed48이 만든 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.exp_imagenet_mixed48 --test
    python -m src.figures_mixed48     # -> results/imagenet_quantization/figures/fig12_pareto.png

그림
- fig12_pareto: 조합 1,024개의 추정 저장 용량 대 rank 정확도, rank Pareto 후보, 전 단위 동일 비트(4·5·6·8비트)

그리는 원칙은 figures.py와 같다(축 하나, 글자는 영어).
- 조합 전체는 배경이라 옅은 회색 점으로, Pareto 후보는 파란 계단선으로, 동일 비트는 주황 마름모로 그린다.
- 색에만 기대지 않도록 동일 비트 점에는 이름을 직접 적고, 세 종류는 표식 모양도 다르게 했다.
- 정확도는 조합을 고르는 데 쓴 rank 기준이다. test 값은 resnet18_pareto.csv, resnet18_same_storage.csv에 있다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .figures import BLUE, GRID, INK, MUTED, ORANGE  # 가져오면서 figures.py의 글꼴·축 설정도 같이 적용된다

MODEL = "resnet18"


def fig_pareto(table: pd.DataFrame, front: pd.DataFrame, same: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.scatter(table.bytes / 1e6, table.acc_rank, s=5, color=GRID, edgecolor=MUTED, linewidth=0.2,
               label=f"all {len(table)} assignments of 4 or 8 bits", zorder=1)
    front = front.sort_values("bytes")
    # 계단선: 용량이 늘어도 다음 후보가 나오기 전까지는 정확도가 그대로다
    ax.step(front.bytes / 1e6, front.acc_rank, where="post", color=BLUE, linewidth=1.4, zorder=2)
    ax.scatter(front.bytes / 1e6, front.acc_rank, s=16, color=BLUE, edgecolor="white", linewidth=0.6,
               label=f"Pareto set ({len(front)})", zorder=3)
    uniform = same[same.kind == "uniform"]
    ax.scatter(uniform.bytes / 1e6, uniform.acc_rank, s=34, marker="D", color=ORANGE, edgecolor="white", linewidth=0.7,
               label="same bit width in every unit", zorder=4)
    for row in uniform.itertuples():
        below = row.label == "W5A5"  # Pareto 선 아래에 있는 점이라 이름을 점 아래에 적는다
        ax.annotate(row.label, (row.bytes / 1e6, row.acc_rank), xytext=(0, -11 if below else 8),
                    textcoords="offset points", ha="center", color=INK, fontsize=7.5)
    ax.set_xlabel("Estimated model size (MB, weights + quantization metadata)")
    ax.set_ylabel("Top-1 accuracy on the rank split (%)")
    ax.set_ylim(0, 76)
    ax.set_title("ResNet-18 on ImageNet: mixed 4/8-bit vs uniform at the same size", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig12_pareto.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/imagenet_quantization"))
    args = p.parse_args()
    summary, out = args.root / "summary", args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_pareto(pd.read_csv(summary / f"{MODEL}_mixed_4_8.csv"), pd.read_csv(summary / f"{MODEL}_pareto.csv"),
               pd.read_csv(summary / f"{MODEL}_same_storage.csv"), out)
    print("그림 저장:", sorted(f.name for f in out.glob("*.png")))


if __name__ == "__main__":
    main()
