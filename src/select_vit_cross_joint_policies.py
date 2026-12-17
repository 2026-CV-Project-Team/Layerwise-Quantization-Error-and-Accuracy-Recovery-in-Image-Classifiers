"""Select matched-budget CLS block/channel policies for a second ViT checkpoint."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--ranges", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--anchor-channel", type=int, required=True)
    p.add_argument("--anchor-blocks", nargs="+", type=int, required=True)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    rank = pd.read_csv(args.grid)
    ranges = pd.read_csv(args.ranges)
    blocks, width = ranges.block.nunique(), ranges.channel.nunique()
    if len(rank) != blocks * rank.channel.nunique() or len(ranges) != blocks * width:
        raise ValueError("Incomplete grid or range table")
    if args.anchor_channel not in set(rank.channel):
        raise ValueError("Anchor channel must be in the candidate grid")
    if any(block not in set(rank.block) for block in args.anchor_blocks):
        raise ValueError("Invalid anchor block")
    rank = rank.sort_values(["gain_pp", "prediction_changed", "block", "channel"],
                            ascending=[False, False, True, True])
    pool = [tuple(pair) for pair in rank[["block", "channel"]].itertuples(index=False, name=None)]
    by_block = {b: [position for position in pool if position[0] == b]
                for b in range(blocks)}
    generator = np.random.default_rng(args.seed)

    def matched(positions):
        counts = Counter(block for block, _ in positions)
        selected = []
        for block, count in sorted(counts.items()):
            indices = generator.choice(len(by_block[block]), size=count, replace=False)
            selected.extend(by_block[block][int(index)] for index in indices)
        return sorted(selected)

    top4, top12, top48 = [pool[:count] for count in (4, 12, 48)]
    step = ranges.assign(step=(ranges.shared_max-ranges.shared_min)/15)
    step = step.merge(rank[["block", "channel"]], on=["block", "channel"])
    range12 = [tuple(row) for row in step.sort_values(
        ["step", "block", "channel"], ascending=[False, True, True])
        [["block", "channel"]].head(12).itertuples(index=False, name=None)]
    policies = {
        "cross_top4": top4,
        "cross_random4_blockmatched": matched(top4),
        "cross_top12": top12,
        "cross_perblock1": [by_block[block][0] for block in range(blocks)],
        "cross_range12": range12,
        "cross_random12_blockmatched": matched(top12),
        "cross_top48": top48,
        "cross_perblock4": [position for block in range(blocks)
                            for position in by_block[block][:4]],
        "cross_random48_blockmatched": matched(top48),
        "cross_anchor": [(block, args.anchor_channel) for block in args.anchor_blocks],
        "cross_early4_all": [(block, channel) for block in range(4)
                             for channel in range(width)],
        "cross_late4_all": [(block, channel) for block in range(blocks-4, blocks)
                            for channel in range(width)],
        "cross_late6_all": [(block, channel) for block in range(blocks-6, blocks)
                            for channel in range(width)],
    }
    output = {name: {"mode": "mixed8", "positions": sorted(set(positions))}
              for name, positions in policies.items()}
    if any(len(output[name]["positions"]) != len(positions)
           for name, positions in policies.items()):
        raise AssertionError("Duplicate position in a policy")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "policies.json").write_text(
        json.dumps(output, separators=(",", ":")), encoding="utf-8")
    pd.DataFrame([{"policy": name, "a8_positions": len(positions),
                   "cls_packed_bits_per_image": 4*blocks*width+4*len(positions),
                   "positions": " ".join(f"b{b}c{c}" for b, c in sorted(positions))}
                  for name, positions in policies.items()]).to_csv(
                      args.out / "selection.csv", index=False)
    (args.out / "selection_run.json").write_text(json.dumps({
        "grid": str(args.grid), "ranges": str(args.ranges),
        "candidate_channels": sorted(rank.channel.unique().tolist()),
        "anchor_channel": args.anchor_channel, "anchor_blocks": args.anchor_blocks,
        "random_seed": args.seed, "test_images_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame([{"policy": name, "positions": len(positions)}
                        for name, positions in policies.items()]).to_string(index=False))


if __name__ == "__main__":
    main()
