"""Compare matched-budget CLS downgrades inside a high-accuracy patch-A6 policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PAIRS = [
    ("late6_all_a8", "late6_except_c41_b7to10"),
    ("late6_all_a8", "late6_except_c34_b7to10"),
    ("late6_all_a8", "late6_except_c39_b7to10"),
    ("late6_all_a8", "late6_except_c52_b7to10"),
    ("late6_except_c34_b7to10", "late6_except_c41_b7to10"),
    ("late6_except_c41_b6to9", "late6_except_c41_b7to10"),
    ("late6_except_c41_b8to11", "late6_except_c41_b7to10"),
]


def run(folder: Path) -> None:
    frame = pd.read_csv(folder / "per_image_predictions.csv")
    y = frame.label.to_numpy()
    rows = []
    for left, right in PAIRS:
        a, b = f"patch6_cls_{left}", f"patch6_cls_{right}"
        if a not in frame or b not in frame:
            continue
        a_ok, b_ok = frame[a].to_numpy() == y, frame[b].to_numpy() == y
        d = a_ok.astype(np.float64) - b_ok.astype(np.float64)
        mean = 100 * d.mean()
        margin = 196 * d.std(ddof=1) / np.sqrt(len(d))
        rows.append({"left": left, "right": right, "images": len(d),
                     "left_top1_pct": 100 * a_ok.mean(),
                     "right_top1_pct": 100 * b_ok.mean(),
                     "difference_pp": mean, "ci95_low_pp": mean-margin,
                     "ci95_high_pp": mean+margin,
                     "left_only_correct": int((a_ok & ~b_ok).sum()),
                     "right_only_correct": int((~a_ok & b_ok).sum())})
    result = pd.DataFrame(rows)
    result.to_csv(folder / "paired_ablation.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
