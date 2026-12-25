"""Compare two upstream CLS paths at a downstream quantizer and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-values", type=Path, required=True)
    p.add_argument("--changed-values", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    base = pd.read_csv(args.baseline_values)
    changed = pd.read_csv(args.changed_values)
    predictions = pd.read_csv(args.predictions)
    table = base.merge(changed, on="image_index", suffixes=("_base", "_changed"),
                       validate="one_to_one").merge(predictions, on="image_index",
                                                     validate="one_to_one")
    if len(table) != len(base) or len(table) != len(changed):
        raise ValueError("Value traces do not cover the same images")
    level_flip = ~np.isclose(table.a4_base, table.a4_changed)
    base_ok = table.all_cls4 == table.label
    changed_ok = table.b5_c202_a8 == table.label
    pair_ok = table.b5_b6_c202_a8 == table.label
    harmed = base_ok & ~changed_ok
    helped = ~base_ok & changed_ok
    repaired = ~changed_ok & pair_ok

    def count(mask):
        return int(np.asarray(mask).sum())

    summary = {
        "images": len(table),
        "baseline_b6_prequant_mean": float(table.pre_quant_base.mean()),
        "b5_a8_b6_prequant_mean": float(table.pre_quant_changed.mean()),
        "mean_abs_b6_prequant_shift": float((table.pre_quant_changed-table.pre_quant_base).abs().mean()),
        "b6_a4_level_flip_count": count(level_flip),
        "b6_a4_level_flip_pct": 100 * float(level_flip.mean()),
        "b6_a4_zero_pct_baseline": 100 * float(np.isclose(table.a4_base, 0).mean()),
        "b6_a4_zero_pct_b5_a8": 100 * float(np.isclose(table.a4_changed, 0).mean()),
        "b6_a4_negative_to_zero": count((table.a4_base < 0) & np.isclose(table.a4_changed, 0)),
        "b6_a4_zero_to_negative": count(np.isclose(table.a4_base, 0) & (table.a4_changed < 0)),
        "b5_a8_harmed_count": count(harmed),
        "b5_a8_helped_count": count(helped),
        "b5_a8_harmed_with_b6_level_flip": count(harmed & level_flip),
        "b5_a8_harmed_without_b6_level_flip": count(harmed & ~level_flip),
        "b5_a8_harmed_repaired_by_b6_a8": count(harmed & pair_ok),
        "b5_a8_harmed_level_flip_and_repaired": count(harmed & level_flip & pair_ok),
        "b5_a8_any_error_repaired_by_b6_a8": count(repaired),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
