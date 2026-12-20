"""Join shared A4, zero, separate A4, and two-seed noise location maps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load(path: Path, label: str) -> pd.DataFrame:
    table = pd.read_csv(path)
    return table.loc[:, ["block", "channel", "drop_pp"]].rename(columns={"drop_pp": label})


def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    frame = load(args.shared, "shared4_drop_pp")
    for path, label in ((args.zero, "zero_drop_pp"),
                        (args.separate, "separate4_drop_pp"),
                        (args.noise0, "noise_seed0_drop_pp"),
                        (args.noise1, "noise_seed1_drop_pp")):
        frame = frame.merge(load(path, label), on=["block", "channel"],
                            how="inner", validate="one_to_one")
    counts = [len(pd.read_csv(p)) for p in (args.shared, args.zero, args.separate, args.noise0, args.noise1)]
    if len(set(counts)) != 1 or len(frame) != counts[0]:
        raise ValueError("Location maps do not contain the same full set of positions")
    frame["noise_mean_drop_pp"] = (frame.noise_seed0_drop_pp + frame.noise_seed1_drop_pp) / 2
    frame.to_csv(args.out / "four_maps_joined.csv", index=False)
    columns = ["shared4_drop_pp", "zero_drop_pp", "separate4_drop_pp", "noise_mean_drop_pp"]
    corr = frame[columns].corr(method="spearman")
    corr.to_csv(args.out / "spearman.csv")
    fig, ax = plt.subplots(figsize=(6, 5.4))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(4), ["Shared A4", "Zero", "CLS A4", "Noise"], rotation=30, ha="right")
    ax.set_yticks(range(4), ["Shared A4", "Zero", "CLS A4", "Noise"])
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(image, ax=ax, label="Spearman rank correlation")
    fig.tight_layout()
    fig.savefig(args.out / "four_map_correlation.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shared", "zero", "separate", "noise0", "noise1", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
