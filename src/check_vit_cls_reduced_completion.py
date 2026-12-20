"""Validate the reduced CLS-sensitivity deliverables before final reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/vit_cls_sensitivity")
checks = {}


def map_check(name: str, rows: int, images: int, width: int) -> None:
    folder = ROOT / name
    table = pd.read_csv(folder / "summary.csv")
    if len(table) != rows or not (table.images == images).all():
        raise AssertionError(f"{name}: row/image count mismatch")
    if len((folder / "image_ids.txt").read_text().splitlines()) != images:
        raise AssertionError(f"{name}: image IDs missing")
    preds = np.load(folder / "predictions.npy", mmap_mode="r")
    if preds.shape != (12, width, images):
        raise AssertionError(f"{name}: prediction shape {preds.shape}")
    meta = json.loads((folder / "run.json").read_text())
    checks[name] = {"rows": rows, "images": images, "mode": meta["mode"]}


map_check("a1_augreg_small_zero_rank500", 4608, 500, 384)
for short, width in (("augreg_tiny", 192), ("augreg_small", 384)):
    map_check(f"reduced_{short}_audit2000", 20, 2000, width)
    map_check(f"reduced_{short}_test10k", 5, 10000, width)
    report = json.loads((ROOT / f"reduced_candidates_{short}" / "report.json").read_text())
    if report.get("audit_images") != 2000 or report.get("test_images") != 10000:
        raise AssertionError(f"{short}: candidate report incomplete")

b1 = pd.read_csv(ROOT / "reduced_b1_deit_tiny_test10k" / "summary.csv")
if len(b1) != 16 or set(b1["mode"]) != {"shared4"} or not (b1.images == 10000).all():
    raise AssertionError("Reduced DeiT B1 policy mismatch")
checks["reduced_b1_deit_tiny_test10k"] = {"policies": 16, "images": 10000}

cifar = pd.read_csv(ROOT / "reduced_cifar10_channel41" / "summary.csv")
if len(cifar) != 19 or not (cifar.images == 10000).all():
    raise AssertionError("CIFAR comparison mismatch")
checks["reduced_cifar10_channel41"] = {"policies": 19, "images": 10000}

optional = ROOT / "reduced_deit_small_zero_rank500"
if (optional / "run.json").exists():
    map_check("reduced_deit_small_zero_rank500", 1200, 500, 384)
else:
    checks["reduced_deit_small_zero_rank500"] = "skipped"

(ROOT / "reduced_completion_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print(json.dumps(checks, indent=2))
