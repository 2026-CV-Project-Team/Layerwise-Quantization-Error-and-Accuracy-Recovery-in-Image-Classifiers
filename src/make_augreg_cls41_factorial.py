"""Generate single and pairwise A8 restoration policies for CLS channel 41."""

import itertools
import json
from pathlib import Path


OUT = Path("results/augreg_cls_joint_policies/factorial_c41_policies.json")


def main() -> None:
    blocks = (7, 8, 9, 10)
    policies = {}
    for count in (1, 2):
        for chosen in itertools.combinations(blocks, count):
            name = "c41_" + "_".join(f"b{block}" for block in chosen)
            policies[name] = {"mode": "mixed8",
                              "positions": [[block, 41] for block in chosen]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(policies, indent=2), encoding="utf-8")
    print(OUT, len(policies))


if __name__ == "__main__":
    main()
