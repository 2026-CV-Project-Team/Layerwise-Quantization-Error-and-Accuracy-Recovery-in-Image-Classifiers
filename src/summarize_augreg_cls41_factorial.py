"""Measure non-additive accuracy effects of pairwise CLS41 A8 restoration."""

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd


ROOT = Path("results/augreg_cls_joint_policies")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path,
                        default=ROOT / "factorial_c41_test10k" / "summary.csv")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "factorial_interactions.csv")
    args = parser.parse_args()
    data = pd.read_csv(args.summary).set_index("policy")
    base = float(data.loc["all_cls4", "top1_pct"])
    singles = {block: float(data.loc[f"c41_b{block}", "top1_pct"])
               for block in (7, 8, 9, 10)}
    rows = []
    for first, second in combinations(singles, 2):
        name = f"c41_b{first}_b{second}"
        actual = float(data.loc[name, "top1_pct"])
        predicted = singles[first] + singles[second] - base
        rows.append({"blocks": f"{first},{second}", "baseline_top1_pct": base,
                     "first_only_top1_pct": singles[first],
                     "second_only_top1_pct": singles[second],
                     "additive_prediction_pct": predicted,
                     "joint_top1_pct": actual,
                     "interaction_pp": actual - predicted})
    four = float(data.loc["a8_b7to10_c41", "top1_pct"])
    predicted_four = base + sum(value - base for value in singles.values())
    rows.append({"blocks": "7,8,9,10", "baseline_top1_pct": base,
                 "first_only_top1_pct": float("nan"),
                 "second_only_top1_pct": float("nan"),
                 "additive_prediction_pct": predicted_four,
                 "joint_top1_pct": four,
                 "interaction_pp": four - predicted_four})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows)[["blocks", "additive_prediction_pct",
                              "joint_top1_pct", "interaction_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
