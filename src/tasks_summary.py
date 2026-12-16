"""과업 비교 실험 집계. exp_tasks 결과를 읽고, 같은 지표로 잰 ImageNet ResNet-18 결과를 옆에 붙인다.

단위별 지표는 오차 전달 분석(propagation_summary.unit_table)과 같은 함수로 계산한다.
ImageNet 행은 results/imagenet_propagation/resnet18의 min-max 결과를 그대로 읽은 것이다(새로 돌리지 않음).

출력 (results/tasks/summary/)
- conditions.csv:  과업 x 조건별 정확도 (rank, test)
- units.csv:       과업·비트마다 단위별 지표. propagation_summary의 열에 두 개를 더했다
    recover_ratio  = gain_pp / (acc_fp32 − acc_all)   그 단위 하나를 복원해서 되찾은 정확도의 비율
    out_gain_ratio = out_gain / out_nmse_all          같은 복원에서 최종 출력 오차가 줄어든 비율
  과업마다 클래스 수와 정확도 범위가 달라서, 과업끼리는 %p 대신 이 비율과 NMSE로 비교한다.
- rank_corr.csv:   과업·비트마다 복원 이득 순위와 각 지표 순위의 Spearman ρ
- task_corr.csv:   과업 쌍마다 단위 10개의 지표 순위가 얼마나 같은지 (Spearman ρ)
- split.csv:       W만 / A만 4비트로 했을 때 단위별 최종 출력 오차

주의
- 미세조정 seed 1개, 보정 세트 1개의 결과다. 단위가 10개뿐이라 ρ 하나하나의 유의성은 약하다.
- recover_ratio는 분모(FP32 − 전부 양자화)가 작으면 불안정하다. 분모가 2%p보다 작으면 NaN으로 둔다.

사용 예:
    python -m src.tasks_summary
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .propagation_summary import rank_corr, rho, split_table, unit_table

ORDER = ["imagenet", "cifar10", "cifar100", "flowers102"]
MIN_GAP = 2.0  # recover_ratio를 계산하는 최소 정확도 하락폭(%p)
COMPARE = ["nmse_local", "amp", "out_single", "nmse_all", "gain_pp", "out_gain", "drop_pp"]


def read_tasks(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """과업 폴더의 matrix / evals / conditions를 합친다. unit_table이 model 열로 묶으므로 과업 이름을 model에 넣는다."""
    matrix, evals, cond = [], [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / "evals.csv").exists()):
        matrix.append(pd.read_csv(folder / "matrix.csv").assign(model=folder.name))
        evals.append(pd.read_csv(folder / "evals.csv").assign(model=folder.name))
        cond.append(pd.read_csv(folder / "conditions.csv"))
    return pd.concat(matrix, ignore_index=True), pd.concat(evals, ignore_index=True), pd.concat(cond, ignore_index=True)


def read_imagenet(prop: Path, base: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ImageNet ResNet-18의 기존 결과를 같은 형식으로. 없으면 빈 표."""
    folder = prop / "resnet18"
    if not (folder / "evals.csv").exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    matrix = pd.read_csv(folder / "matrix.csv")
    evals = pd.read_csv(folder / "evals.csv")
    matrix = matrix[matrix.calib == "minmax"].assign(model="imagenet")
    evals = evals[evals.calib == "minmax"].assign(model="imagenet")
    cond = pd.DataFrame()
    if (base / "summary" / "conditions.csv").exists():
        c = pd.read_csv(base / "summary" / "conditions.csv")
        c = c[c.model == "resnet18"]
        cond = pd.DataFrame({"task": "imagenet", "set": c.set, "n": c.set.map({"rank": 5000, "test": 10000}),
                             "condition": c.condition, "acc": c.acc})
    return matrix, evals, cond


def task_corr(units: pd.DataFrame) -> pd.DataFrame:
    """과업 쌍마다 단위별 지표의 순위 상관. 1에 가까우면 두 과업에서 단위 순서가 같다는 뜻."""
    rows = []
    for bit, g in units.groupby("bit", sort=False):
        tasks = [t for t in ORDER if (g.task == t).any()]
        for a, b in combinations(tasks, 2):
            ga, gb = (g[g.task == t].sort_values("unit_idx") for t in (a, b))
            row = {"bit": int(bit), "task_a": a, "task_b": b}
            for col in COMPARE:
                row[f"rho_{col}"] = rho(ga[col], gb[col])
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/tasks"))
    p.add_argument("--imagenet", type=Path, default=Path("results/imagenet_propagation"))
    p.add_argument("--imagenet-base", type=Path, default=Path("results/imagenet"))
    args = p.parse_args()
    summary = args.root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    matrix, evals, cond = read_tasks(args.root)
    im_matrix, im_evals, im_cond = read_imagenet(args.imagenet, args.imagenet_base)
    matrix = pd.concat([im_matrix, matrix], ignore_index=True)
    evals = pd.concat([im_evals, evals], ignore_index=True)
    cond = pd.concat([im_cond, cond], ignore_index=True)

    cond.to_csv(summary / "conditions.csv", index=False)
    names = ["FP32", "W8A8", "W6A6", "W5A5", "W4A4", "W4A32", "W32A4"]
    for split in ("rank", "test"):
        table = cond[(cond.set == split) & cond.condition.isin(names)].pivot_table(
            index="task", columns="condition", values="acc", sort=False)
        print(f"\n[조건별 정확도 (%), {split}]")
        print(table.reindex(index=[t for t in ORDER if t in table.index], columns=names).round(2).to_string())

    units = unit_table(matrix, evals).rename(columns={"model": "task"})
    gap = units.acc_fp32 - units.acc_all
    units["recover_ratio"] = np.where(gap >= MIN_GAP, units.gain_pp / gap, np.nan)
    units["out_gain_ratio"] = units.out_gain / units.out_nmse_all
    units = units.drop(columns=["nmse_local_cls", "nmse_local_patch"])  # DeiT 전용 열
    units.to_csv(summary / "units.csv", index=False)
    show = ["unit", "nmse_local", "out_single", "amp", "nmse_all", "own_share", "gain_pp", "recover_ratio",
            "out_gain_ratio", "drop_pp"]
    for (task, calib, bit), g in units.groupby(["task", "calib", "bit"], sort=False):
        print(f"\n-- {task} W{bit}A{bit}: FP32 {g.acc_fp32.iloc[0]:.2f}%, 전부 양자화 {g.acc_all.iloc[0]:.2f}%, "
              f"최종 출력 NMSE {g.out_nmse_all.iloc[0]:.3f}")
        print(g[show].round(3).to_string(index=False))

    corr = rank_corr(units.rename(columns={"task": "model"})).rename(columns={"model": "task"})
    corr.to_csv(summary / "rank_corr.csv", index=False)
    print("\n[과업별 순위 상관: 복원 이득 vs 각 지표]")
    print(corr[["task", "bit", "acc_all", "top_gain", "top_nmse_all"]
               + [c for c in corr.columns if c.startswith("rho_")]].round(2).to_string(index=False))

    pairs = task_corr(units)
    pairs.to_csv(summary / "task_corr.csv", index=False)
    print("\n[과업 쌍별 순위 상관: 단위 10개의 지표 순서가 두 과업에서 얼마나 같은가]")
    print(pairs.round(2).to_string(index=False))

    if (evals.kind == "single_w").any():
        split = split_table(evals).rename(columns={"model": "task"})
        split.to_csv(summary / "split.csv", index=False)
        print("\n[A만 4비트일 때의 최종 출력 오차가 차지하는 비율 a_share = out_a / (out_w + out_a)]")
        print(split.pivot_table(index="unit", columns="task", values="a_share", sort=False)
              .reindex(columns=[t for t in ORDER if (split.task == t).any()]).round(2).to_string())


if __name__ == "__main__":
    main()
