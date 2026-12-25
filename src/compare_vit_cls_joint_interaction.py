"""Estimate a joint CLS policy's gain beyond the sum of single-policy gains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--joint", required=True)
    parser.add_argument("--singles", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.predictions)
    label = table.label.to_numpy()

    def correct(name: str) -> np.ndarray:
        return (table[name].to_numpy() == label).astype(float)

    base = correct(args.baseline)
    joint = correct(args.joint)
    singles = [correct(name) for name in args.singles]
    contribution = joint - sum(singles) + (len(singles) - 1) * base
    mean = float(contribution.mean())
    se = float(contribution.std(ddof=1) / np.sqrt(len(contribution)))
    result = {
        "images": len(table), "baseline": args.baseline, "joint": args.joint,
        "singles": args.singles,
        "baseline_top1_pct": 100 * float(base.mean()),
        "joint_top1_pct": 100 * float(joint.mean()),
        "single_top1_pct": {name: 100 * float(values.mean())
                            for name, values in zip(args.singles, singles)},
        "joint_minus_additive_pp": 100 * mean,
        "joint_minus_additive_95pct_normal_ci_pp": [100 * (mean - 1.96 * se),
                                                      100 * (mean + 1.96 * se)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
