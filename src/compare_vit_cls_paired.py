"""Compare two CLS policies on the same images using saved predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.predictions)
    label = table.label.to_numpy()
    ref = table[args.reference].to_numpy() == label
    candidate = table[args.candidate].to_numpy() == label
    candidate_only = int((candidate & ~ref).sum())
    reference_only = int((ref & ~candidate).sum())
    n = len(table)
    difference = (candidate_only - reference_only) / n
    discordance = (candidate_only + reference_only) / n
    se = np.sqrt(max(0.0, discordance - difference**2) / n)
    result = {
        "reference": args.reference, "candidate": args.candidate, "images": n,
        "reference_top1_pct": 100 * ref.mean(),
        "candidate_top1_pct": 100 * candidate.mean(),
        "candidate_only_correct": candidate_only,
        "reference_only_correct": reference_only,
        "difference_pp": 100 * difference,
        "difference_95pct_normal_ci_pp": [100 * (difference - 1.96 * se),
                                            100 * (difference + 1.96 * se)],
        "mcnemar_exact_two_sided_p": binomtest(
            candidate_only, candidate_only + reference_only, 0.5).pvalue
            if candidate_only + reference_only else 1.0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
