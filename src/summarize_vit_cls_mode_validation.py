"""Summarize paired ImageNet validation of rounding and token range policies."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("vit_tiny", "deit3_small")
MODES = ("round", "floor", "trunc_zero")
POLICIES = {
    "uniform": "uniform",
    "cls_only": "group_cls_minmax_all",
    "patch_only": "patch_group_percentile_all",
    "joint": "cls_minmax_patch_percentile_all",
}


def interval(values: np.ndarray, rng: np.random.Generator, draws: int = 4000):
    sample = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[sample].mean(axis=1) * 100
    return float(values.mean() * 100), *map(float, np.quantile(means, [0.025, 0.975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    data = {}
    accuracy_rows = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                folder = args.input / f"full_{model}_{mode}_s{seed}"
                with np.load(folder / "policy_predictions.npz") as loaded:
                    arrays = {key: loaded[key].copy() for key in loaded.files}
                labels = arrays["labels"]
                assert len(labels) == 1000 and all(key in arrays for key in POLICIES.values())
                data[model, seed, mode] = {name: arrays[key] == labels for name, key in POLICIES.items()}
                data[model, seed, mode]["fp32"] = arrays["fp32"] == labels
                for policy, correct in data[model, seed, mode].items():
                    accuracy_rows.append(dict(model=model, seed=seed, mode=mode, policy=policy,
                                              images=len(labels), accuracy_pct=100 * correct.mean()))
    accuracy = pd.DataFrame(accuracy_rows)
    accuracy.to_csv(args.output / "accuracy.csv", index=False)

    contrast_rows = []
    for seed in (0, 1):
        for policy in POLICIES:
            gaps = {}
            for model in MODELS:
                floor = data[model, seed, "floor"][policy].astype(float)
                trunc = data[model, seed, "trunc_zero"][policy].astype(float)
                gaps[model] = floor - trunc
                estimate, low, high = interval(gaps[model], rng)
                contrast_rows.append(dict(seed=seed, policy=policy, model=model,
                                          floor_minus_trunc_pp=estimate, ci_low_pp=low, ci_high_pp=high))
            difference = gaps["vit_tiny"] - gaps["deit3_small"]
            estimate, low, high = interval(difference, rng)
            contrast_rows.append(dict(seed=seed, policy=policy, model="model_interaction",
                                      floor_minus_trunc_pp=estimate, ci_low_pp=low, ci_high_pp=high))
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(args.output / "floor_trunc_by_policy.csv", index=False)

    synergy_rows = []
    for model in MODELS:
        for seed in (0, 1):
            for mode in MODES:
                run = data[model, seed, mode]
                interaction = (run["joint"].astype(float) - run["cls_only"].astype(float)
                               - run["patch_only"].astype(float) + run["uniform"].astype(float))
                estimate, low, high = interval(interaction, rng)
                synergy_rows.append(dict(model=model, seed=seed, mode=mode,
                                         joint_interaction_pp=estimate, ci_low_pp=low, ci_high_pp=high))
    synergy = pd.DataFrame(synergy_rows)
    synergy.to_csv(args.output / "joint_interaction.csv", index=False)

    joint = accuracy[accuracy.policy == "joint"].pivot_table(
        index=["model", "seed"], columns="mode", values="accuracy_pct"
    ).reset_index()
    report = ["# ViT 양자화 방식별 CLS·패치 보정: 새 test 1,000장",
              "", "ImageNet test 인덱스 9,000~9,999, W6A6, 보정 seed 0·1, 패치 99.8 백분위수.",
              "반올림·내림·0 방향 절삭의 모델별 정확도와 CLS/패치 보정의 상호작용을 같은 이미지에서 비교했다.",
              "", "## 결합 보정 정확도", "",
              "| 모델 | seed | 반올림 | 내림 | 0 방향 절삭 |",
              "|---|---:|---:|---:|---:|"]
    for row in joint.itertuples(index=False):
        report.append(f"| {row.model} | {row.seed} | {row.round:.2f}% | {row.floor:.2f}% | {row.trunc_zero:.2f}% |")
    report.extend(["", "## 내림−절삭의 모델 간 차이 (95% 이미지 bootstrap CI)", "",
                   "| seed | CLS·패치 보정 상태 | AugReg | DeiT III | 모델 간 차이 |",
                   "|---:|---|---:|---:|---:|"])
    for seed in (0, 1):
        for policy in POLICIES:
            rows = contrasts[(contrasts.seed == seed) & (contrasts.policy == policy)].set_index("model")
            a, d, interaction = (rows.loc[key] for key in ("vit_tiny", "deit3_small", "model_interaction"))
            report.append(f"| {seed} | {policy} | {a.floor_minus_trunc_pp:.2f} | "
                          f"{d.floor_minus_trunc_pp:.2f} | {interaction.floor_minus_trunc_pp:.2f} "
                          f"[{interaction.ci_low_pp:.2f}, {interaction.ci_high_pp:.2f}] |")
    report.extend(["", "## 해석 범위", "",
                   "각 정책의 결과는 같은 체크포인트·이미지·보정 seed에서 비교했다. "
                   "CLS 또는 패치 범위 보정의 단독 효과와 결합 효과는 비가산적일 수 있다. "
                   "이 표만으로 모델 간 정확도 역전의 원인이 CLS 경로라고 확정할 수 없다."])
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
