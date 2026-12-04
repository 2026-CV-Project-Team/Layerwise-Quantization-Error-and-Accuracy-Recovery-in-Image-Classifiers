"""Export the exact PR #26 cls_mixed calibration ranges for paired mechanisms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import imagenet_data as imagenet_data_mod
from .exp_deit_token_causality import checkpoint_input, load_vit_checkpoint
from .exp_deit_tokens import PCT, collect, ranges
from .exp_imagenet import pick_device
from .imagenet_data import load_split, set_calib_seed
from .quant.units import UnitQuantizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint("deit_tiny", device)
    quantizer = UnitQuantizer(model, units, bits=(5,))
    calibration, _ = load_split("deit_tiny", "calib")

    def batches():
        return (checkpoint_input(calibration[i:i + 256], device, "deit_tiny")
                for i in range(0, len(calibration), 256))

    try:
        quantizer.calibrate_percentile(batches(), PCT)
        minmax = quantizer.calibrate(batches())
        stats = collect(model, units, batches())
        exact = ranges("cls_mixed", stats, {"minmax": minmax})
        ids = {unit.name: i for i, unit in enumerate(units)}
        cls_ranges, patch_ranges = {}, {}
        for index in range(12):
            name = f"block{index}"
            bounds = exact[ids[name]]
            cls_ranges[name] = [bounds[:, 0, 0, 0].tolist(),
                                bounds[:, 0, 1, 0].tolist()]
            patch_ranges[name] = bounds[:, 0, 1, 0].tolist()
        payload = {
            "model": "deit_tiny", "bit": 5, "calib_seed": args.calib_seed,
            "rounding": "round", "percentile": 99.99,
            "images": 1000, "image_offset": 9000,
            "calibration_images": len(calibration), "calibration_batch": 256,
            "range_source": "PR26 exp_deit_tokens.collect + ranges(cls_mixed)",
            "group_ranges_cls_patch": cls_ranges,
            "patch_percentile_ranges": patch_ranges,
            "device": str(device), "seconds": time.perf_counter() - started,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"seed{args.calib_seed}: exported PR26 cls_mixed ranges", flush=True)
    finally:
        quantizer.remove()


if __name__ == "__main__":
    main()
