"""Freeze top-20 audit candidates and audit-selected top-5 test candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def run(rank_path: Path, out: Path, audit_path: Path | None, test_path: Path | None) -> None:
    rank = pd.read_csv(rank_path)
    if not {"block", "channel", "drop_pp"}.issubset(rank.columns):
        raise ValueError("Missing rank columns")
    top20 = rank.sort_values(["drop_pp", "block", "channel"],
                             ascending=[False, True, True]).head(20)
    out.mkdir(parents=True, exist_ok=True)
    top20[["block", "channel", "drop_pp"]].to_csv(out / "audit_positions.csv", index=False)
    report = {"rank_images": int(rank.images.iloc[0]), "audit_selection": "top 20 rank500 drop",
              "rank_top20": top20[["block", "channel", "drop_pp"]].to_dict("records")}
    if audit_path is not None:
        audit = pd.read_csv(audit_path)
        if len(audit) != 20:
            raise ValueError("Audit must cover exactly 20 selected positions")
        if set(map(tuple, audit[["block", "channel"]].to_numpy())) != set(map(tuple, top20[["block", "channel"]].to_numpy())):
            raise ValueError("Audit positions differ from rank-fixed top 20")
        audit = audit.sort_values(["drop_pp", "block", "channel"], ascending=[False, True, True])
        top5 = audit.head(5)
        top5[["block", "channel", "drop_pp"]].to_csv(out / "test_positions.csv", index=False)
        report["audit_images"] = int(audit.images.iloc[0])
        report["audit_top5"] = top5[["block", "channel", "drop_pp", "drop_ci95_low_pp", "drop_ci95_high_pp"]].to_dict("records")
    if test_path is not None:
        if audit_path is None:
            raise ValueError("Audit required before test")
        test = pd.read_csv(test_path)
        if len(test) != 5 or set(map(tuple, test[["block", "channel"]].to_numpy())) != set(map(tuple, top5[["block", "channel"]].to_numpy())):
            raise ValueError("Test positions differ from audit-fixed top 5")
        report["test_images"] = int(test.images.iloc[0])
        report["test_top5"] = test.sort_values(["drop_pp", "block", "channel"], ascending=[False, True, True])[
            ["block", "channel", "drop_pp", "drop_ci95_low_pp", "drop_ci95_high_pp"]].to_dict("records")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    run(args.rank, args.out, args.audit, args.test)
