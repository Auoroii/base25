from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot effective dynamic KD layer weights from train_log.csv."
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("exp/la_ncera/train_log.csv"),
        help="Path to train_log.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/figures/dynamic_kd_weight_shift.png"),
        help="Output figure path.",
    )
    args = parser.parse_args()

    if not args.log.is_file():
        raise FileNotFoundError(f"train log not found: {args.log}")

    df = pd.read_csv(args.log)
    train_df = df[df["split"].astype(str).str.lower() == "train"].copy()
    if train_df.empty:
        raise RuntimeError("No train rows found in log.")

    layer_cols = [f"layer_weights_mean_{idx}" for idx in range(1, 13)]
    missing = [col for col in layer_cols if col not in train_df.columns]
    if missing:
        raise RuntimeError(f"Missing layer weight columns: {missing}")

    train_df["epoch"] = _to_numeric(train_df["epoch"])
    train_df["dynamic_kd_mix"] = _to_numeric(train_df["dynamic_kd_mix"])
    train_df["lambda_dyn_kd"] = _to_numeric(train_df["lambda_dyn_kd"])
    for col in layer_cols:
        train_df[col] = _to_numeric(train_df[col])

    weight_df = train_df.dropna(subset=layer_cols, how="all").copy()
    if weight_df.empty:
        raise RuntimeError("No dynamic KD layer weight values found in train rows.")

    epochs = weight_df["epoch"].to_numpy(dtype=float)
    weights = weight_df[layer_cols].to_numpy(dtype=float)

    low = np.nanmean(weights[:, 0:4], axis=1)
    mid = np.nanmean(weights[:, 4:8], axis=1)
    high = np.nanmean(weights[:, 8:12], axis=1)

    sched_df = train_df.dropna(subset=["epoch"]).copy()
    sched_epochs = sched_df["epoch"].to_numpy(dtype=float)
    dyn_mix = sched_df["dynamic_kd_mix"].to_numpy(dtype=float)
    lambda_dyn = sched_df["lambda_dyn_kd"].to_numpy(dtype=float)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.35, 1.0])

    ax_heat = fig.add_subplot(grid[0, :])
    image = ax_heat.imshow(
        weights.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
        extent=[epochs.min(), epochs.max(), 1, 12],
    )
    ax_heat.set_title("Effective Dynamic KD Layer Weights")
    ax_heat.set_xlabel("Epoch")
    ax_heat.set_ylabel("WavLM Layer")
    ax_heat.set_yticks(range(1, 13))
    cbar = fig.colorbar(image, ax=ax_heat, pad=0.01)
    cbar.set_label("Effective layer weight")

    ax_group = fig.add_subplot(grid[1, 0])
    ax_group.plot(epochs, low, marker="o", linewidth=2, label="Layers 1-4")
    ax_group.plot(epochs, mid, marker="o", linewidth=2, label="Layers 5-8")
    ax_group.plot(epochs, high, marker="o", linewidth=2, label="Layers 9-12")
    ax_group.set_title("Layer Group Weight Shift")
    ax_group.set_xlabel("Epoch")
    ax_group.set_ylabel("Mean effective weight")
    ax_group.grid(True, alpha=0.25)
    ax_group.legend(frameon=False)

    ax_sched = fig.add_subplot(grid[1, 1])
    ax_sched.plot(sched_epochs, dyn_mix, color="#2563eb", linewidth=2.5, label="dynamic_kd_mix")
    ax_sched.plot(sched_epochs, lambda_dyn, color="#dc2626", linewidth=2.5, label="lambda_dyn_kd")
    ax_sched.set_title("Dynamic KD Schedule")
    ax_sched.set_xlabel("Epoch")
    ax_sched.set_ylabel("Value")
    ax_sched.set_ylim(bottom=0)
    ax_sched.grid(True, alpha=0.25)
    ax_sched.legend(frameon=False)

    fig.suptitle(
        "base25: Dynamic Distillation Weight Evolution\n"
        "Layer weights are logged as final effective weights after fixed-prior/dynamic mixing.",
        fontsize=14,
    )
    fig.savefig(args.output, dpi=220)
    print(args.output)


if __name__ == "__main__":
    main()
