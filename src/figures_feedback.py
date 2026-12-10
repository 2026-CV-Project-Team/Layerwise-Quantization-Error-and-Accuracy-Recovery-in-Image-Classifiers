"""2차 발표 피드백 보완 실험 그림. exp_cross_terms, exp_jacobian이 만든 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.figures_feedback     # -> results/imagenet_quantization/figures/fig16~fig18

그림
- fig16_terms:      단위 출력에서 누적 오차 T를 넘어온 오차 P, 새로 생긴 오차 N, 교차항 C로 나눈 것 (T = P + N + C)
- fig17_jacobian:   증폭률 세 가지. 실제로 잰 값, Jacobian에 실제 양자화 오차를 곱한 값, Jacobian에 같은 크기의 무작위 방향을 곱한 값
- fig18_token_gain: DeiT-Tiny 블록 출력에서 cls 토큰 방향과 patch 토큰 방향의 Jacobian 이득

그리는 원칙은 figures.py와 같다(축 하나, 글자는 영어, 색에만 기대지 않게 표식 모양을 같이 씀).
- 선은 보정 seed 평균이고 작은 점이 seed별 값이다. seed가 2개뿐이라 구간은 그리지 않는다.
- fig17, fig18은 값이 100배 넘게 차이 나서 세로축을 로그로 그린다.
- fig18에서 마지막 블록의 patch 이득은 0이라(분류기가 cls 토큰만 읽음) 로그축에 찍지 못하고 글로 적는다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import AQUA, BLUE, INK, MUTED, ORANGE, panel, save  # 가져오면서 figures.py의 글꼴·축 설정도 같이 적용된다

PANELS = [("resnet18", "tensor_minmax", 4, "ResNet-18, W4A4"),
          ("deit_tiny", "tensor_minmax", 5, "DeiT-Tiny, W5A5, one range (default)"),
          ("deit_tiny", "cls_mixed+c8", 5, "DeiT-Tiny, W5A5, CLS own range + 8 bits")]
SHORT = {"stem": "stem", "fc": "fc", "patch_embed": "embed", "head": "head"}


def short(name: str) -> str:
    """축에 적을 짧은 단위 이름. layer4.1 -> 4.1, block11 -> b11"""
    if name in SHORT:
        return SHORT[name]
    return name.replace("layer", "") if name.startswith("layer") else name.replace("block", "b")


def pick(table: pd.DataFrame, model: str, variant: str, bit: int) -> pd.DataFrame:
    return table[(table.model == model) & (table.variant == variant) & (table.bit == bit)]


def seed_lines(ax, part: pd.DataFrame, columns: list[tuple[str, str, str, str]]) -> list[str]:
    """열마다 seed 평균은 선으로, seed별 값은 작은 점으로 그린다. 단위 이름 목록을 돌려준다."""
    names = part.sort_values("unit_idx").drop_duplicates("unit_idx")
    units = names.unit.tolist()
    for column, color, marker, label in columns:
        wide = part.pivot_table(index="unit_idx", columns="calib_seed", values=column).sort_index()
        ax.plot(wide.index, wide.mean(axis=1), color=color, linewidth=1.3, marker=marker, markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3)
        for seed in wide.columns:
            ax.scatter(wide.index, wide[seed], s=4, color=color, alpha=0.55, linewidth=0, zorder=2)
    ax.set_xticks(names.unit_idx)  # 단위 번호가 0부터가 아닐 수 있어서(블록만 골랐을 때) 번호 그대로 눈금을 둔다
    ax.set_xticklabels([short(u) for u in units], rotation=90 if len(units) > 10 else 0)
    return units


def fig_terms(table: pd.DataFrame, out: Path) -> None:
    have = [p for p in PANELS if len(pick(table, *p[:3]))]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(3.9 * len(have), 3.2), squeeze=False)
    columns = [("T", INK, "o", "T: all units up to here quantized"),
               ("P", BLUE, "s", "P: arriving error (this unit kept FP32)"),
               ("N", ORANGE, "^", "N: added by this unit"),
               ("C", AQUA, "D", "C: cross term 2<P, N>")]
    for k, (ax, (model, variant, bit, title)) in enumerate(zip(axes[0], have)):
        seed_lines(ax, pick(table, model, variant, bit), columns)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        panel(ax, "abc"[k], title)
        ax.set_ylabel("error at the unit output (NMSE)")
    axes[0][0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig16_terms")


def fig_jacobian(table: pd.DataFrame, out: Path) -> None:
    have = [p for p in PANELS if len(pick(table, *p[:3]))]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(3.9 * len(have), 3.2), sharey=True, squeeze=False)
    columns = [("amp_actual", INK, "o", "measured"),
               ("amp_linear", BLUE, "s", "Jacobian x actual quantization error"),
               ("amp_random", ORANGE, "^", "Jacobian x random direction, same size")]
    for k, (ax, (model, variant, bit, title)) in enumerate(zip(axes[0], have)):
        seed_lines(ax, pick(table, model, variant, bit), columns)
        ax.set_yscale("log")
        ax.axhline(1, color=MUTED, linewidth=0.6)
        panel(ax, "abc"[k], title)
    axes[0][0].set_ylabel("amplification (output error / unit error)")
    axes[0][0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig17_jacobian")


def fig_token_gain(table: pd.DataFrame, out: Path) -> None:
    # 토큰 종류별 이득은 양자화와 무관하게 FP32 모델에서 잰 값이라 조건 하나만 골라서 그린다
    part = table[(table.model == "deit_tiny") & table.gain_cls_tok.notna()]
    if not len(part):
        return
    first = part[["variant", "bit"]].iloc[0]
    part = part[(part.variant == first.variant) & (part.bit == first.bit)].copy()
    zero = part[part.gain_patch_tok <= 0].unit.unique().tolist()
    part.loc[part.gain_patch_tok <= 0, "gain_patch_tok"] = np.nan  # 로그축에는 0을 찍을 수 없다
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    seed_lines(ax, part, [("gain_cls_tok", BLUE, "o", "perturbation on the CLS token"),
                          ("gain_patch_tok", ORANGE, "^", "perturbation on patch tokens"),
                          ("gain_rand", MUTED, "s", "perturbation on all tokens")])
    ax.set_yscale("log")
    ax.set_ylabel("Jacobian gain  |Jv|² / |v|²")
    ax.legend(loc="lower left")
    if zero:
        ax.annotate(f"patch gain is 0 at {', '.join(short(u) for u in zero)}\n(the head reads only the CLS token)",
                    xy=(0.03, 0.97), xycoords="axes fraction", ha="left", va="top", fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig18_token_gain")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--terms", type=Path, default=Path("results/error_terms/summary/unit_terms.csv"))
    p.add_argument("--jacobian", type=Path, default=Path("results/jacobian/summary/units.csv"))
    p.add_argument("--out", type=Path, default=Path("results/imagenet_quantization/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # 결과 파일이 아직 없는 그림은 건너뛴다(실험을 일부만 돌렸을 때도 실행되게)
    if args.terms.exists():
        fig_terms(pd.read_csv(args.terms), args.out)
    if args.jacobian.exists():
        table = pd.read_csv(args.jacobian)
        fig_jacobian(table, args.out)
        fig_token_gain(table, args.out)


if __name__ == "__main__":
    main()
