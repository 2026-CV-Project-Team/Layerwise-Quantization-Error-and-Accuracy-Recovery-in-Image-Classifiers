"""Summarize four shared-A4 DeiT top-k policies against three random controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def run(summary_path: Path, zero_rank: Path, shared_rank: Path, out: Path) -> None:
    summary = pd.read_csv(summary_path)
    if len(summary) != 16:
        raise ValueError("Expected 4 top-k plus 12 random policies")
    z = pd.read_csv(zero_rank).sort_values(["drop_pp", "block", "channel"],
                                           ascending=[False, True, True]).reset_index(drop=True)
    s = pd.read_csv(shared_rank)[["block", "channel", "drop_pp"]].rename(
        columns={"drop_pp": "shared_single_rank_drop_pp"})
    z = z[["block", "channel"]].merge(s, on=["block", "channel"], validate="one_to_one")
    rows = []
    for k in (1, 8, 64, 256):
        top = summary[summary.policy == f"top{k}_shared4"]
        random = summary[summary.policy.str.fullmatch(rf"random\d+_k{k}_shared4")]
        if len(top) != 1 or len(random) != 3:
            raise ValueError(f"Missing k={k} policies")
        rows.append({"k": k, "test_images": int(top.images.iloc[0]),
                     "top_k_actual_drop_pp": float(top.drop_pp.iloc[0]),
                     "top_k_ci95_low_pp": float(top.drop_ci95_low_pp.iloc[0]),
                     "top_k_ci95_high_pp": float(top.drop_ci95_high_pp.iloc[0]),
                     "random3_mean_drop_pp": float(random.drop_pp.mean()),
                     "random3_min_drop_pp": float(random.drop_pp.min()),
                     "random3_max_drop_pp": float(random.drop_pp.max()),
                     "single_rank_additive_pp": float(z.head(k).shared_single_rank_drop_pp.sum())})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "topk_random_summary.csv", index=False)
    (out / "run.json").write_text(json.dumps({"policies": len(summary),
        "selection": "top k by forced-zero rank500 map", "perturbation": "shared-range A4",
        "additive_reference": "single-location shared A4 rank500; differs from test set"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--zero-rank", type=Path, required=True)
    parser.add_argument("--shared-rank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.summary, args.zero_rank, args.shared_rank, args.out)
