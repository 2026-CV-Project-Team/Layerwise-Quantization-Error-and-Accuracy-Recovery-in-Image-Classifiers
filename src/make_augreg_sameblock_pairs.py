"""Generate A8 policies to test interactions between CLS channels within a block."""

import json
from pathlib import Path


OUT = Path("results/augreg_cls_joint_policies/sameblock_pairs_policies.json")


def main() -> None:
    pairs = ((6, 10, 115), (7, 41, 10), (8, 41, 92))
    policies = {}
    for block, first, second in pairs:
        for channels in ((first,), (second,), (first, second)):
            name = f"same_b{block}_" + "_".join(f"c{channel}" for channel in channels)
            policies[name] = {"mode": "mixed8",
                              "positions": [[block, channel] for channel in channels]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(policies, indent=2), encoding="utf-8")
    print(OUT, len(policies))


if __name__ == "__main__":
    main()
