"""Summarize single, pair, and joint CLS channel A8 restoration effects."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--blocks", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks = tuple(sorted(args.blocks))
    rows = pd.read_csv(args.summary).set_index("policy")
    baseline = float(rows.loc["all_cls4", "top1_pct"])

    def name(subset: tuple[int, ...]) -> str:
        return "subset_b" + "_".join(map(str, subset)) + f"_c{args.channel}"

    accuracy = {(): baseline}
    for count in range(1, len(blocks) + 1):
        for subset in combinations(blocks, count):
            accuracy[subset] = float(rows.loc[name(subset), "top1_pct"])
    singles = {block: accuracy[(block,)] - baseline for block in blocks}
    joint = accuracy[blocks] - baseline
    additive = sum(singles.values())
    pair_rows = []
    for pair in combinations(blocks, 2):
        gain = accuracy[pair] - baseline
        pair_rows.append({"blocks": ",".join(map(str, pair)),
                          "top1_pct": accuracy[pair],
                          "gain_pp": gain,
                          "additive_gain_pp": sum(singles[block] for block in pair),
                          "interaction_pp": gain - sum(singles[block] for block in pair)})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pair_rows).to_csv(args.out / "pair_interactions.csv", index=False)
    result = {"baseline_top1_pct": baseline,
              "single_gains_pp": {str(block): gain for block, gain in singles.items()},
              "all_blocks": list(blocks), "joint_top1_pct": accuracy[blocks],
              "joint_gain_pp": joint, "additive_gain_pp": additive,
              "joint_interaction_pp": joint - additive}
    (args.out / "interaction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
