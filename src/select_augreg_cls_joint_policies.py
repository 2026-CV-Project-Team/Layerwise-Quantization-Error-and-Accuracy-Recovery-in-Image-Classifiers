"""Build matched-budget joint CLS A8 policies from a rank-only restoration grid."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=Path,
                        default=Path("results/augreg_cls_restore_grid_rank500_candidates/summary.csv"))
    parser.add_argument("--isolated-rank", type=Path,
                        default=Path("results/augreg_all_cls_channels_by_block/rank_summary.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path,
                        default=Path("results/augreg_cls_joint_policies/policies.json"))
    args = parser.parse_args()
    rank = pd.read_csv(args.rank)
    if len(rank) != 12 * rank.channel.nunique():
        raise ValueError("The rank grid must cross every candidate channel with 12 blocks")
    rank = rank.sort_values(["gain_pp", "prediction_changed", "block", "channel"],
                            ascending=[False, False, True, True])
    pool = [tuple(pair) for pair in rank[["block", "channel"]].itertuples(index=False, name=None)]
    pool_by_block = {b: [pair for pair in pool if pair[0] == b] for b in range(12)}
    generator = np.random.default_rng(args.seed)

    def random_positions(size: int):
        indices = generator.choice(len(pool), size=size, replace=False)
        return sorted(pool[int(index)] for index in indices)

    def block_matched(positions):
        counts = Counter(block for block, _ in positions)
        selected = []
        for block, count in sorted(counts.items()):
            choices = generator.choice(len(pool_by_block[block]), size=count, replace=False)
            selected.extend(pool_by_block[block][int(index)] for index in choices)
        return sorted(selected)

    top4, top12, top48 = [pool[:count] for count in (4, 12, 48)]
    per_block1 = [pool_by_block[block][0] for block in range(12)]
    per_block4 = [pair for block in range(12) for pair in pool_by_block[block][:4]]
    isolated = pd.read_csv(args.isolated_rank)
    isolated = isolated.merge(rank[["block", "channel"]], on=["block", "channel"])
    isolated = isolated.sort_values(["mean_cls_abs_error", "block", "channel"],
                                    ascending=[False, True, True])
    error12 = [tuple(pair) for pair in isolated[["block", "channel"]].head(12)
               .itertuples(index=False, name=None)]
    positions = {
        "joint_top4": top4,
        "joint_random4_blockmatched": block_matched(top4),
        "joint_top12": top12,
        "joint_perblock1": per_block1,
        "joint_error12": error12,
        "joint_c41_all12": [(b, 41) for b in range(12)],
        "joint_random12": random_positions(12),
        "joint_random12_blockmatched": block_matched(top12),
        "joint_top48": top48,
        "joint_perblock4": per_block4,
        "joint_random48": random_positions(48),
        "joint_random48_blockmatched": block_matched(top48),
        "joint_error12_blockmatched": block_matched(error12),
    }
    output = {name: {"mode": "mixed8", "positions": sorted(set(items))}
              for name, items in positions.items()}
    if any(len(output[name]["positions"]) != len(items)
           for name, items in positions.items()):
        raise AssertionError("A policy contains duplicate positions")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
    summary = [{"policy": name, "a8_positions": len(items),
                "cls_packed_bytes_per_image": 1152 + (len(items) + 1) // 2,
                "positions": " ".join(f"b{block}c{channel}" for block, channel in sorted(items))}
               for name, items in positions.items()]
    pd.DataFrame(summary).to_csv(args.out.parent / "selection.csv", index=False)
    (args.out.parent / "selection_run.json").write_text(json.dumps({
        "rank_source": str(args.rank), "isolated_rank_source": str(args.isolated_rank),
        "random_seed": args.seed, "candidate_channels": sorted(rank.channel.unique().tolist()),
        "selection_rule": "single-position A8 gain on rank; top global/per block, error and random controls",
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary)[["policy", "a8_positions", "cls_packed_bytes_per_image"]].to_string(index=False))


if __name__ == "__main__":
    main()
