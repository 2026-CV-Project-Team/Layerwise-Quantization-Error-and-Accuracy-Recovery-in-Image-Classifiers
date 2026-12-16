"""기말 실험 그림. exp_deit_mixed48, exp_resnet_bits4568이 만든 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.figures_final     # -> results/imagenet_quantization/figures/fig13~fig15

그림
- fig13_deit_pareto:  DeiT-Tiny 4·8비트 조합의 추정 저장 용량 대 rank 정확도. cls 토큰 처리 전·후를 칸으로 나눠 그린다
- fig14_unit_effect:  단위별 주효과(그 단위가 8비트인 조합들의 평균 정확도 − 4비트인 조합들의 평균). ResNet-18, DeiT-Tiny
- fig15_bits4568:     ResNet-18에서 5·6비트까지 섞은 조합. 묶음별 Pareto 선과 전 단위 동일 비트

그리는 원칙은 figures.py와 같다(축 하나, 글자는 영어, 색에만 기대지 않게 표식 모양과 직접 적은 이름을 같이 씀).
- 정확도는 조합을 고르는 데 쓴 rank 기준이다. test 값은 각 *_same_storage.csv, *_pareto.csv에 있다.
- 결과 파일이 아직 없는 그림은 건너뛴다(실험을 일부만 돌렸을 때도 실행되게).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .exp_deit_mixed48 import unit_effect
from .exp_imagenet_mixed48 import pareto
from .exp_resnet_bits4568 import front_of, in_family
from .figures import AQUA, BLUE, GRID, INK, MUTED, ORANGE  # 가져오면서 figures.py의 글꼴·축 설정도 같이 적용된다

DEIT_PANELS = [("deit_tiny_tensor_minmax_tied", "one range per block output (default)"),
               ("deit_tiny_cls_mixed+c8_tied", "CLS token: own range, 8 bits")]
RESNET_UNITS = ["stem", "1.0", "1.1", "2.0", "2.1", "3.0", "3.1", "4.0", "4.1", "fc"]
DEIT_UNITS = ["embed", *[f"b{i}" for i in range(12)], "head"]


def step_front(ax, front: pd.DataFrame, color: str, label: str, marker: str = "o", zorder: int = 3) -> None:
    """Pareto 후보를 계단선으로. 용량이 늘어도 다음 후보가 나오기 전까지는 정확도가 그대로다."""
    front = front.sort_values("bytes")
    ax.step(front.bytes / 1e6, front.acc_rank, where="post", color=color, linewidth=1.3, zorder=zorder)
    ax.scatter(front.bytes / 1e6, front.acc_rank, s=15, marker=marker, color=color, edgecolor="white", linewidth=0.5,
               label=label, zorder=zorder + 1)


def fig_deit_pareto(summary: Path, out: Path) -> None:
    have = [(tag, title) for tag, title in DEIT_PANELS if (summary / f"{tag}_mixed_4_8.csv").exists()]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(4.6 * len(have), 3.5), sharey=True, squeeze=False)
    for ax, (tag, title) in zip(axes[0], have):
        table = pd.read_csv(summary / f"{tag}_mixed_4_8.csv")
        ax.scatter(table.bytes / 1e6, table.acc_rank, s=4, color=GRID, edgecolor=MUTED, linewidth=0.15,
                   label="one assignment of 4 or 8 bits per unit", zorder=1)
        step_front(ax, pareto(table), BLUE, "Pareto set")
        same_path = summary / f"{tag}_same_storage.csv"
        if same_path.exists():
            uniform = pd.read_csv(same_path)
            uniform = uniform[uniform.kind == "uniform"]
            ax.scatter(uniform.bytes / 1e6, uniform.acc_rank, s=32, marker="D", color=ORANGE, edgecolor="white",
                       linewidth=0.7, label="same bit width in every unit", zorder=5)
            for row in uniform.itertuples():
                # 이름은 표식의 왼쪽 위에 적는다(오른쪽 아래는 Pareto 선과 겹친다). 맨 왼쪽 W4A4만 오른쪽 위
                first = row.bytes == uniform.bytes.min()
                ax.annotate(row.label, (row.bytes / 1e6, row.acc_rank), xytext=(6, 5) if first else (-5, 5),
                            ha="left" if first else "right", textcoords="offset points", color=INK, fontsize=7.5)
        # 설정마다 평가한 조합 수가 다르다(전수 16,384개 또는 축소 범위). 칸 제목에 같이 적는다
        ax.set_title(f"{title}\n{len(table):,} assignments evaluated", loc="left", fontsize=8.5)
        ax.set_xlabel("Estimated model size (MB)")
    axes[0][0].set_ylabel("Top-1 accuracy on the rank split (%)")
    axes[0][0].set_ylim(0, 78)
    axes[0][-1].legend(loc="lower right")
    fig.suptitle("DeiT-Tiny on ImageNet: mixed 4/8-bit vs uniform at the same size", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig13_deit_pareto.png")
    plt.close(fig)


def fig_unit_effect(summary: Path, out: Path) -> None:
    """전수 표가 있는 설정만 그린다. 막대 하나 = 단위 하나."""
    panels = []
    path = summary / "resnet18_mixed_4_8.csv"
    if path.exists():
        table = pd.read_csv(path)
        panels.append(("ResNet-18", unit_effect(table, RESNET_UNITS, pareto(table)), RESNET_UNITS))
    for tag, title in DEIT_PANELS:
        path = summary / f"{tag}_mixed_4_8.csv"
        if path.exists():
            table = pd.read_csv(path)
            if len(table) == 2 ** len(DEIT_UNITS):  # 축소 범위만 돌린 설정은 주효과를 낼 수 없다
                panels.append((f"DeiT-Tiny, {title}", unit_effect(table, DEIT_UNITS, pareto(table)), DEIT_UNITS))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2), squeeze=False)
    for ax, (title, effect, names) in zip(axes[0], panels):
        x = np.arange(len(names))
        ax.bar(x, effect.effect_pp, width=0.62, color=BLUE)
        ax.axhline(0, color=INK, linewidth=0.6)
        ax.set_xticks(x, names, fontsize=6.5)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("Unit (input side on the left)")
    axes[0][0].set_ylabel("Mean accuracy gain from 8 bits\ninstead of 4 in this unit (%p)")
    fig.tight_layout()
    fig.savefig(out / "fig14_unit_effect.png")
    plt.close(fig)


def fig_bits4568(summary: Path, out: Path) -> None:
    path = summary / "resnet18_bits4568.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    rand = table[in_family(table, "random")]
    ax.scatter(rand.bytes / 1e6, rand.acc_rank, s=5, color=GRID, edgecolor=MUTED, linewidth=0.2,
               label=f"random bits per unit ({len(rand)})", zorder=1)
    step_front(ax, front_of(table[in_family(table, "back")]), MUTED, "more bits toward the output", marker="v", zorder=2)
    step_front(ax, front_of(table[in_family(table, "b48")]), AQUA, "4 or 8 bits only (all 1,024)", marker="s", zorder=3)
    step_front(ax, front_of(table[in_family(table, "front")]), BLUE, "4, 5, 6 or 8 bits, more toward the input", zorder=4)
    uniform = table[in_family(table, "uniform")]
    ax.scatter(uniform.bytes / 1e6, uniform.acc_rank, s=34, marker="D", color=ORANGE, edgecolor="white", linewidth=0.7,
               label="same bit width in every unit", zorder=6)
    for row in uniform.itertuples():
        b = row.bits.split()[0]
        ax.annotate(f"W{b}A{b}", (row.bytes / 1e6, row.acc_rank), xytext=(5, -10), textcoords="offset points",
                    color=INK, fontsize=7.5)
    ax.set_xlabel("Estimated model size (MB, weights + quantization metadata)")
    ax.set_ylabel("Top-1 accuracy on the rank split (%)")
    ax.set_ylim(0, 76)
    ax.set_title("ResNet-18 on ImageNet: adding 5 and 6 bits to the mix", loc="left")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig15_bits4568.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/imagenet_quantization"))
    args = p.parse_args()
    summary, out = args.root / "summary", args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_deit_pareto(summary, out)
    fig_unit_effect(summary, out)
    fig_bits4568(summary, out)
    print("그림 저장:", sorted(f.name for f in out.glob("*.png")))


if __name__ == "__main__":
    main()
