"""Select and summarize 100 random CLS channels per block in DeiT-Small."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def select(out: Path) -> None:
    rng = np.random.default_rng(20261220)
    rows = [{"block": b, "channel": int(c)} for b in range(12)
            for c in sorted(rng.choice(384, size=100, replace=False))]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "positions.csv", index=False)
    (out / "selection.json").write_text(json.dumps({"seed": 20261220,
        "blocks": 12, "channels_per_block": 100, "total": 1200,
        "population_per_block": 384}, indent=2), encoding="utf-8")


def summarize(out: Path, summary_path: Path) -> None:
    frame = pd.read_csv(summary_path)
    positions = pd.read_csv(out / "positions.csv")
    if len(frame) != 1200 or set(map(tuple, frame[["block", "channel"]].to_numpy())) != set(map(tuple, positions.to_numpy())):
        raise ValueError("Random subset result mismatch")
    frame.sort_values(["drop_pp", "block", "channel"], ascending=[False, True, True]).head(20).to_csv(
        out / "top20_sample.csv", index=False)
    by_block = frame.groupby("block", as_index=False).drop_pp.agg(["max", "median", "mean"])
    by_block.to_csv(out / "block_summary.csv", index=False)
    report = {"positions": 1200, "images": int(frame.images.iloc[0]),
              "max_drop_pp": float(frame.drop_pp.max()),
              "median_drop_pp": float(frame.drop_pp.median()),
              "exact_zero_pct": float(100 * np.mean(np.isclose(frame.drop_pp, 0))),
              "scope": "100 random channels per block; not a full DeiT-Small map"}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary is None:
        select(args.out)
    else:
        summarize(args.out, args.summary)
