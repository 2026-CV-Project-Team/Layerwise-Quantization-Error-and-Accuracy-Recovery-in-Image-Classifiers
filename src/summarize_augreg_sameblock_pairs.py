"""Calculate within-block interaction contrasts for selected CLS channel pairs."""

from pathlib import Path

import pandas as pd


ROOT = Path("results/augreg_cls_joint_policies")


def main() -> None:
    current = pd.read_csv(ROOT / "sameblock_pairs_test10k" / "summary.csv")
    previous = pd.read_csv(ROOT / "factorial_c41_test10k" / "summary.csv")
    data = pd.concat([current, previous]).drop_duplicates("policy").set_index("policy")
    baseline = float(data.loc["all_cls4", "top1_pct"])
    pairs = [
        (6, 10, 115, "same_b6_c10", "same_b6_c115", "same_b6_c10_c115"),
        (7, 41, 10, "c41_b7", "same_b7_c10", "same_b7_c41_c10"),
        (8, 41, 92, "c41_b8", "same_b8_c92", "same_b8_c41_c92"),
    ]
    rows = []
    for block, first, second, first_key, second_key, pair_key in pairs:
        first_acc = float(data.loc[first_key, "top1_pct"])
        second_acc = float(data.loc[second_key, "top1_pct"])
        pair_acc = float(data.loc[pair_key, "top1_pct"])
        predicted = first_acc + second_acc - baseline
        rows.append({"block": block, "channel_a": first, "channel_b": second,
                     "baseline_top1_pct": baseline, "a_only_top1_pct": first_acc,
                     "b_only_top1_pct": second_acc,
                     "additive_prediction_pct": predicted,
                     "pair_top1_pct": pair_acc,
                     "interaction_pp": pair_acc - predicted})
    pd.DataFrame(rows).to_csv(ROOT / "sameblock_interactions.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
