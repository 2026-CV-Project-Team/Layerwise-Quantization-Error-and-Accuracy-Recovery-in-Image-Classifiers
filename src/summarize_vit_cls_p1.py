"""Create single-map reports for all P1 noise sweeps after four-map joins."""

from argparse import Namespace
from pathlib import Path

from .summarize_vit_cls_location_maps import run as summarize


ROOT = Path("results/vit_cls_sensitivity")
for short, shared in (
    ("augreg_tiny", Path("results/augreg_all_cls_channels_by_block/rank_summary.csv")),
    ("deit_tiny", Path("results/deit_tiny_all_cls_channels_by_block/rank_summary.csv")),
):
    for seed in (0, 1):
        folder = ROOT / f"a2_{short}_noise_s{seed}_rank500"
        if not (folder / "run.json").exists():
            raise RuntimeError(f"Incomplete {folder}")
        summarize(Namespace(zero=folder, shared=shared, separate=None, top=50,
                            label=f"noise_seed{seed}"))
