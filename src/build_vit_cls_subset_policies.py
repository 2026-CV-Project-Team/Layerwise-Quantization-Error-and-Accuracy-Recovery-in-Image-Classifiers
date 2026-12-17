"""Write every nonempty block subset for one CLS channel as A8 policies."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--blocks", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks = sorted(args.blocks)
    if len(set(blocks)) != len(blocks) or any(block < 0 for block in blocks):
        raise ValueError("Blocks must be distinct nonnegative indices")
    if args.channel < 0:
        raise ValueError("Channel must be nonnegative")
    policies = {}
    for count in range(1, len(blocks) + 1):
        for subset in combinations(blocks, count):
            name = "subset_b" + "_".join(map(str, subset)) + f"_c{args.channel}"
            policies[name] = {"mode": "mixed8",
                              "positions": [[block, args.channel] for block in subset]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(policies, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(policies)} policies to {args.out}")


if __name__ == "__main__":
    main()
