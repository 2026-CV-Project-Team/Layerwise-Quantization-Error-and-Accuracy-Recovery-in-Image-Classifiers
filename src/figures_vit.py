"""ViT 5종 비교 그림. exp_vit_models, exp_jacobian, exp_vit_channels가 만든 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.figures_vit     # -> results/vit_models/figures/fig19~fig26

그림
- fig19_vit_models: 모델별 정확도. 범위 하나 / cls 범위 분리 / 채널별 / 채널별 + cls 범위 분리 (W4A4, W6A6)
- fig20_cls_levels: 범위 하나를 쓸 때 5비트 눈금 31칸 중 cls 토큰이 실제로 쓰는 칸 수 (블록별)
- fig21_local:      채널별 범위에서 블록 출력을 바로 반올림했을 때 cls 토큰과 patch 토큰의 오차 (W4A4)
- fig22_token_gain: 블록 출력에서 cls 토큰 방향과 patch 토큰 방향의 Jacobian 이득
- fig23_cls_share:  블록 출력의 양자화 오차 중 cls 토큰 자리에 있는 몫과, 그 몫이 만드는 출력(logit) 오차의 몫
- fig24_channel_clip: 채널별 범위에서 patch 극단값을 잘랐을 때와 cls 범위를 따로 줬을 때의 cls 토큰 오차 (W4A4)
- fig25_channel_top:  cls 토큰 오차 중 채널 하나에 몰린 몫과, patch 값 제곱합 중 크기가 큰 토큰에 몰린 몫
- fig26_channel_acc:  cls 오차가 큰 채널 k개에서만 cls 범위를 따로 줬을 때의 정확도

그리는 원칙은 figures.py와 같다(축 하나, 글자는 영어, 색에만 기대지 않게 표식 모양을 같이 씀).
- 모델이 5개라 한 축에 선 5개를 겹치지 않고 모델마다 칸을 나눠 그린다. 세로축은 칸끼리 같다.
- 큰 표식과 선은 보정 seed 평균이고 작은 점이 seed별 값이다.
- fig21, fig22는 값이 100배 넘게 차이 나서 세로축을 로그로 그린다.
- fig23의 출력 오차 몫은 Jacobian에 실제 양자화 오차를 곱한 1차 근사값이다. 근사가 잘 맞는 W6A6(lin_ratio 0.9~1.1)으로 그린다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import AQUA, BLUE, INK, MUTED, ORANGE, panel, save  # 가져오면서 figures.py의 글꼴·축 설정도 같이 적용된다
from .figures_feedback import seed_lines

# 왼쪽 셋은 DeiT 계열(ImageNet-1k만), 오른쪽 둘은 AugReg(ImageNet-21k 사전학습 뒤 1k 미세조정)
MODELS = [("deit_tiny", "DeiT-Tiny"), ("deit_small", "DeiT-Small"), ("deit3_small", "DeiT III-Small"),
          ("vit_tiny_augreg", "ViT-Tiny AugReg"), ("vit_small_augreg", "ViT-Small AugReg")]
SETTINGS = [("tensor_minmax", INK, "o", "one range for all tokens"),
            ("cls_minmax", BLUE, "s", "CLS token gets its own range"),
            ("channel_minmax", ORANGE, "^", "per-channel ranges"),
            ("clsch2_minmax", AQUA, "D", "per-channel ranges + CLS own range")]
LEVEL_BIT = 5  # exp_vit_models.LEVEL_BIT와 같은 값. levels_cls를 이 비트의 눈금 수로 계산해 두었다


def have(table: pd.DataFrame) -> list[tuple[str, str]]:
    return [(m, name) for m, name in MODELS if (table.model == m).any()]


def fig_models(evals: pd.DataFrame, out: Path) -> None:
    evals = evals[evals.set == "test"]
    models = have(evals)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    offsets = np.linspace(-0.27, 0.27, len(SETTINGS))
    for k, (ax, bit) in enumerate(zip(axes, (4, 6))):
        for x, (model, _) in enumerate(models):
            part = evals[(evals.model == model) & (evals.bit == bit)]
            fp32 = part.acc_fp32.mean()
            ax.hlines(fp32, x - 0.4, x + 0.4, color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)),
                      label="FP32" if x == 0 else None, zorder=2)
            for dx, (variant, color, marker, label) in zip(offsets, SETTINGS):
                acc = part[part.variant == variant].groupby("calib_seed").acc.mean()
                if not len(acc):
                    continue
                ax.scatter([x + dx] * len(acc), acc, s=5, color=color, alpha=0.55, linewidth=0, zorder=3)
                ax.scatter(x + dx, acc.mean(), s=30, color=color, marker=marker, edgecolor="white", linewidth=0.5,
                           label=label if x == 0 else None, zorder=4)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([name.replace(" ", "\n", 1) for _, name in models])
        ax.set_ylim(-3, 88)
        panel(ax, "ab"[k], f"W{bit}A{bit}")
    axes[0].set_ylabel("top-1 accuracy on test (%)")
    # 칸 안에 두면 점과 겹쳐서(W6A6의 20% 근처) 설명은 그림 아래에 한 줄로 둔다
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.06), columnspacing=1.6)
    fig.tight_layout()
    save(fig, out, "fig19_vit_models")


def small_multiples(table: pd.DataFrame, columns, ylabel: str, log: bool):
    """모델마다 한 칸씩, 블록 번호를 가로축으로 그린다."""
    models = have(table)
    fig, axes = plt.subplots(1, len(models), figsize=(2.25 * len(models), 2.9), sharey=True, squeeze=False)
    for k, (ax, (model, name)) in enumerate(zip(axes[0], models)):
        seed_lines(ax, table[table.model == model], columns)
        if log:
            ax.set_yscale("log")
        panel(ax, "abcde"[k], name)
    axes[0][0].set_ylabel(ylabel)
    return fig, axes[0]


def fig_levels(ranges: pd.DataFrame, out: Path) -> None:
    full = 2 ** LEVEL_BIT - 1
    fig, axes = small_multiples(ranges, [("levels_cls", BLUE, "o", "levels the CLS token spans")],
                                f"grid levels used by the CLS token\n(shared range, {LEVEL_BIT} bits)", log=False)
    for ax in axes:
        ax.axhline(full, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_ylim(0, full + 3)
    axes[0].annotate(f"all {full} levels", xy=(0.03, full), xycoords=("axes fraction", "data"), xytext=(0, -9),
                     textcoords="offset points", fontsize=7, color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig20_cls_levels")


def fig_local(local: pd.DataFrame, out: Path, bit: int = 4) -> None:
    local = local[local.bit == bit]
    # 표식 설명(범위 방식)을 열 이름에 담으려고 방식별 열을 따로 만든다
    wide = local.pivot_table(index=["model", "calib_seed", "unit_idx", "unit"], columns="variant",
                             values=["nmse_cls", "nmse_patch"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    columns = [("nmse_patch_channel_minmax", ORANGE, "^", "patch tokens, per-channel ranges"),
               ("nmse_cls_channel_minmax", BLUE, "s", "CLS token, per-channel ranges"),
               ("nmse_cls_clsch2_minmax", AQUA, "D", "CLS token, per-channel + own range")]
    columns = [c for c in columns if c[0] in wide.columns]
    fig, axes = small_multiples(wide, columns, f"rounding error at the block output\n(NMSE, {bit} bits)", log=True)
    axes[0].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig21_local")


def fig_token_gain(table: pd.DataFrame, out: Path) -> None:
    # 토큰 종류별 이득은 양자화와 무관하게 FP32 모델에서 잰 값이라 모델마다 조건 하나만 골라서 그린다
    table = table[table.gain_cls_tok.notna()]
    parts = []
    for model, _ in have(table):
        part = table[table.model == model]
        first = part[["variant", "bit"]].iloc[0]
        parts.append(part[(part.variant == first.variant) & (part.bit == first.bit)])
    if not parts:
        return
    part = pd.concat(parts).copy()
    part.loc[part.gain_patch_tok <= 0, "gain_patch_tok"] = np.nan  # 로그축에는 0을 찍을 수 없다(마지막 블록)
    fig, axes = small_multiples(part, [("gain_cls_tok", BLUE, "o", "perturbation on the CLS token"),
                                       ("gain_patch_tok", ORANGE, "^", "perturbation on patch tokens")],
                                "Jacobian gain  |Jv|² / |v|²", log=True)
    axes[0].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    save(fig, out, "fig22_token_gain")


def fig_cls_share(table: pd.DataFrame, out: Path, variant: str = "channel_minmax", bit: int = 6) -> None:
    part = table[(table.variant == variant) & (table.bit == bit) & table.lin_cls.notna()].copy()
    if not len(part):
        return
    # 1차 근사한 출력 오차 = cls 몫 + patch 몫 + 교차항. 교차항은 전체의 몇 % 수준이라 분모에 그대로 둔다
    part["out_share"] = 100 * part.lin_cls / (part.lin_cls + part.lin_patch + part.lin_cross)
    part["err_share"] = 100 * part.err_cls_share
    fig, axes = small_multiples(part, [("out_share", BLUE, "o", "share of the output error it causes"),
                                       ("err_share", ORANGE, "^", "share of the error sitting on the CLS token")],
                                f"CLS token share (%)\n(per-channel ranges, W{bit}A{bit})", log=False)
    for ax in axes:
        ax.set_ylim(-3, 104)
    # 선이 칸 위쪽을 다 지나가서 설명은 그림 아래에 둔다
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.07), columnspacing=1.6)
    fig.tight_layout()
    save(fig, out, "fig23_cls_share")


def fig_channel_clip(table: pd.DataFrame, out: Path, bit: int = 4) -> None:
    table = table[table.bit == bit]
    wide = table.pivot_table(index=["model", "calib_seed", "unit_idx", "unit"], columns="setting",
                             values="nmse_cls").reset_index()
    columns = [("channel", BLUE, "s", "per-channel range shared with patches"),
               ("clip99.9", ORANGE, "^", "same, patch extremes clipped (0.1% each side)"),
               ("own", AQUA, "D", "CLS own per-channel range")]
    fig, axes = small_multiples(wide, columns, f"CLS token rounding error\n(NMSE, {bit} bits)", log=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.07), columnspacing=1.6)
    fig.tight_layout()
    save(fig, out, "fig24_channel_clip")


def fig_channel_top(stats: pd.DataFrame, out: Path, bit: int = 4) -> None:
    part = stats[stats.bit == bit].copy()
    part["top"] = 100 * part.top_share
    part["big"] = 100 * part.big_energy
    fig, axes = small_multiples(part, [("top", BLUE, "o", "share of the CLS error in its worst channel"),
                                       ("big", ORANGE, "^", "share of patch energy in high-norm tokens")],
                                "share (%)", log=False)
    for ax in axes:
        ax.set_ylim(-3, 104)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.07), columnspacing=1.6)
    fig.tight_layout()
    save(fig, out, "fig25_channel_top")


def fig_channel_acc(acc: pd.DataFrame, out: Path) -> None:
    acc = acc[acc.set == "test"]
    models = have(acc)
    if not models:
        return
    order = ["0", "1", "4", "16", "all"]
    fig, axes = plt.subplots(1, len(models), figsize=(2.25 * len(models), 2.9), sharey=True, squeeze=False)
    for k, (ax, (model, name)) in enumerate(zip(axes[0], models)):
        part = acc[acc.model == model].assign(k=lambda d: d.k.astype(str))
        ax.axhline(part.acc_fp32.mean(), color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)), label="FP32")
        for bit, color, marker in ((5, ORANGE, "^"), (4, BLUE, "o")):
            wide = part[part.bit == bit].pivot_table(index="k", columns="calib_seed", values="acc").reindex(order)
            ax.plot(range(len(order)), wide.mean(axis=1), color=color, linewidth=1.3, marker=marker, markersize=4,
                    markeredgecolor="white", markeredgewidth=0.5, label=f"W{bit}A{bit}", zorder=3)
            if wide.shape[1] > 1:
                for seed in wide.columns:
                    ax.scatter(range(len(order)), wide[seed], s=4, color=color, alpha=0.55, linewidth=0, zorder=2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_ylim(-3, 88)
        panel(ax, "abcde"[k], name)
    axes[0][0].set_ylabel("top-1 accuracy on test (%)")
    fig.supxlabel("channels where the CLS token gets its own range (worst first)", fontsize=8, y=0.06)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.07), columnspacing=1.6)
    fig.tight_layout()
    save(fig, out, "fig26_channel_acc")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, default=Path("results/vit_models/summary"))
    p.add_argument("--jacobian", type=Path, default=Path("results/vit_models/jacobian/summary/units.csv"))
    p.add_argument("--out", type=Path, default=Path("results/vit_models/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # 결과 파일이 아직 없는 그림은 건너뛴다(실험을 일부만 돌렸을 때도 실행되게)
    if (args.summary / "evals.csv").exists():
        fig_models(pd.read_csv(args.summary / "evals.csv"), args.out)
    if (args.summary / "ranges.csv").exists():
        fig_levels(pd.read_csv(args.summary / "ranges.csv"), args.out)
    if (args.summary / "local.csv").exists():
        fig_local(pd.read_csv(args.summary / "local.csv"), args.out)
    if (args.summary / "channels.csv").exists():
        fig_channel_clip(pd.read_csv(args.summary / "channels.csv"), args.out)
        fig_channel_top(pd.read_csv(args.summary / "channel_stats.csv"), args.out)
    if (args.summary / "channel_acc.csv").exists():
        fig_channel_acc(pd.read_csv(args.summary / "channel_acc.csv"), args.out)
    if args.jacobian.exists():
        table = pd.read_csv(args.jacobian)
        fig_token_gain(table, args.out)
        fig_cls_share(table, args.out)


if __name__ == "__main__":
    main()
