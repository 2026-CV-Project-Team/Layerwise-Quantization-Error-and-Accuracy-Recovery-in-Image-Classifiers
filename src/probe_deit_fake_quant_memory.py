"""Measure CUDA allocation of this fake-quant implementation, not packed inference."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import pandas as pd
import torch

from . import imagenet_data as imagenet_data_mod
from .exp_deit_token_causality import checkpoint_input, load_vit_checkpoint
from .exp_vit_full_token_repair import group_bounds
from .imagenet_data import load_split, set_calib_seed
from .quant import units as units_mod
from .quant.quantizer import act_qparams
from .quant.units import UnitQuantizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-range-json", type=Path, required=True)
    parser.add_argument("--image-cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
    seed = policy["calib_seed"]
    assert policy["model"] == "deit_tiny" and policy["bit"] == 5
    imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    set_calib_seed(seed)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires CUDA")
    model, units = load_vit_checkpoint("deit_tiny", device)
    quantizer = UnitQuantizer(model, units, bits=(5,))
    ids = {unit.name: i for i, unit in enumerate(units)}
    names = tuple(f"block{i}" for i in range(12))
    bits = [5] * len(units)
    acts = bits.copy()
    for name in names:
        acts[ids[name]] = None
    calibration, _ = load_split("deit_tiny", "calib")
    images, _ = load_split("deit_tiny", "test")

    def activation(base, high, kind):
        def apply(_module, _inputs, output):
            result = units_mod.fake_quant_act(output, *base)
            if kind == "cls8":
                result[:, :1] = units_mod.fake_quant_act(output[:, :1], *high)
            elif kind == "cls_fp32":
                result[:, :1] = output[:, :1]
            return result
        return apply

    try:
        quantizer.calibrate(checkpoint_input(calibration[i:i + 256], device, "deit_tiny")
                            for i in range(0, len(calibration), 256))
        base = {name: group_bounds(policy, name, 5, device, model.patch_embed.num_patches)
                for name in names}
        high = {name: act_qparams(*torch.tensor(
            policy["group_ranges_cls_patch"][name][0], device=device), 8) for name in names}
        rows = []
        for batch in (1, 32):
            x = checkpoint_input(images[9000:9000 + batch], device, "deit_tiny")
            for condition, kind in (("shared_a5", "shared"),
                                    ("separate_a5", "separate"),
                                    ("separate_cls8", "cls8"),
                                    ("separate_cls_fp32", "cls_fp32")):
                if kind == "shared":
                    quantizer.apply(bits, bits)
                else:
                    quantizer.apply(bits, acts)
                with ExitStack() as hooks:
                    if kind != "shared":
                        for name in names:
                            hooks.callback(units[ids[name]].out.register_forward_hook(
                                activation(base[name], high[name], kind)).remove)
                    for _ in range(3):
                        logits = model(x)
                        del logits
                    torch.cuda.synchronize()
                    for repetition in range(3):
                        torch.cuda.reset_peak_memory_stats()
                        before = torch.cuda.memory_allocated()
                        logits = model(x)
                        torch.cuda.synchronize()
                        peak = torch.cuda.max_memory_allocated()
                        rows.append({"batch": batch, "condition": condition,
                                     "repetition": repetition,
                                     "resident_before_bytes": before,
                                     "peak_allocated_bytes": peak,
                                     "incremental_peak_bytes": peak - before,
                                     "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
                        del logits
                    print(f"batch{batch} {condition} complete", flush=True)
            del x
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    finally:
        quantizer.remove()


if __name__ == "__main__":
    main()
