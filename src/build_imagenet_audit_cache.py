"""Build a genuinely unused ImageNet validation split for policy audit.

Select five images per class after excluding existing rank/test manifests. The
manifest is tracked; the uint8 preprocessed array stays in the ignored cache.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np

from .imagenet_data import CACHE, RAW, SPLITS, preprocess, read_samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--name", default="audit_fresh")
    a = p.parse_args()
    manifest = SPLITS / f"imagenet_{a.name}.json"
    rank = json.loads((SPLITS / "imagenet_rank.json").read_text())
    test = json.loads((SPLITS / "imagenet_test.json").read_text())
    excluded = set(rank) | set(test)
    by_class = {label: [] for label in range(1000)}
    shards = sorted(RAW.glob("imagenet1k-validation-*.tar"))
    if len(shards) != 64:
        raise ValueError(f"Expected 64 validation shards, found {len(shards)}")
    for path in shards:
        with tarfile.open(path) as tar:
            for member in tar:
                if not member.name.endswith(".cls"):
                    continue
                name = member.name[:-4]
                if name in excluded:
                    continue
                label = int(tar.extractfile(member).read())
                by_class[label].append(name)
    if any(len(names) != 35 for names in by_class.values()):
        raise ValueError("Existing rank/test lists do not leave 35 images per class")
    rng = np.random.default_rng(a.seed)
    chosen = {name: label for label, names in by_class.items()
              for name in rng.choice(sorted(names), a.per_class, replace=False)}
    if set(chosen) & excluded:
        raise AssertionError("Audit split overlaps rank or test")
    if manifest.exists() and json.loads(manifest.read_text()) != chosen:
        raise ValueError("Existing audit manifest differs")
    SPLITS.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(chosen, indent=0, sort_keys=True), encoding="utf-8")
    names = sorted(chosen)
    positions = {name: i for i, name in enumerate(names)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{a.name}_y.npy", np.asarray([chosen[name] for name in names], dtype=np.int64))
    array = np.lib.format.open_memmap(CACHE / f"deit_tiny_{a.name}_x.npy", mode="w+",
                                      dtype=np.uint8, shape=(len(names),3,224,224))
    found = set()
    for path in shards:
        with path.open("rb") as file:
            for name, label, image in read_samples(file):
                if name in positions:
                    if chosen[name] != label:
                        raise ValueError(f"Label mismatch: {name}")
                    array[positions[name]] = preprocess(image, "deit_tiny")
                    found.add(name)
        print(f"{path.name}: cached {len(found)}/{len(names)}", flush=True)
    if found != set(chosen):
        raise ValueError(f"Missing {len(set(chosen)-found)} selected images")
    array.flush()
    print(f"DONE {manifest} and {len(names)} disjoint images", flush=True)


if __name__ == "__main__":
    main()
