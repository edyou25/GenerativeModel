from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import build_dataset, evaluate
from ddpm.min_ddpm import DDPMConfig, train_ddpm
from flowmatch.min_flowmatch import FlowMatchConfig, train_flowmatch


def format_row(cells: list[str], widths: list[int]) -> str:
    return " | ".join(cell.ljust(width) for cell, width in zip(cells, widths))


def print_table(rows: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    print(format_row(rows[0], widths))
    print("-+-".join("-" * w for w in widths))
    for row in rows[1:]:
        print(format_row(row, widths))


def maybe_plot(
    out_path: Path,
    gt: np.ndarray,
    ddpm_pred: np.ndarray,
    fm_pred: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    plt.plot(gt[:, 0], gt[:, 1], "-o", markersize=3, label="Ground Truth")
    plt.plot(ddpm_pred[:, 0], ddpm_pred[:, 1], "-o", markersize=3, label="DDPM")
    plt.plot(fm_pred[:, 0], fm_pred[:, 1], "-o", markersize=3, label="FlowMatch")
    plt.legend()
    plt.title("Trajectory Prediction (1 test sample)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal DDPM vs Flow Matching trajectory prediction")
    parser.add_argument("--num-trajectories", type=int, default=800)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch-size", type=int, default=256)

    parser.add_argument("--ddpm-steps", type=int, default=5000)
    parser.add_argument("--ddpm-diffusion-steps", type=int, default=32)

    parser.add_argument("--flow-steps", type=int, default=5000)
    parser.add_argument("--flow-solver-steps", type=int, default=24)
    parser.add_argument("--flow-sample-count", type=int, default=4)

    parser.add_argument("--plot", action="store_true", help="Save one trajectory comparison figure")
    parser.add_argument("--plot-path", type=Path, default=Path("comparison.png"))

    args = parser.parse_args()

    dataset = build_dataset(
        num_trajectories=args.num_trajectories,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    ddpm_cfg = DDPMConfig(
        train_steps=args.ddpm_steps,
        batch_size=args.batch_size,
        diffusion_steps=args.ddpm_diffusion_steps,
    )
    fm_cfg = FlowMatchConfig(
        train_steps=args.flow_steps,
        batch_size=args.batch_size,
        solver_steps=args.flow_solver_steps,
        sample_count=args.flow_sample_count,
    )

    start = time.perf_counter()
    ddpm, ddpm_logs = train_ddpm(dataset.train, seed=args.seed, config=ddpm_cfg)
    ddpm_train_time = time.perf_counter() - start

    start = time.perf_counter()
    flowmatch, fm_logs = train_flowmatch(dataset.train, seed=args.seed + 1, config=fm_cfg)
    fm_train_time = time.perf_counter() - start

    ddpm_pred = ddpm.rollout(dataset.test)
    fm_pred = flowmatch.rollout(dataset.test)

    ddpm_metrics = evaluate(ddpm_pred, dataset.test)
    fm_metrics = evaluate(fm_pred, dataset.test)

    rows = [
        ["Model", "ADE", "FDE", "MSE", "TrainLoss", "TrainTime(s)"],
        [
            "DDPM",
            f"{ddpm_metrics['ADE']:.4f}",
            f"{ddpm_metrics['FDE']:.4f}",
            f"{ddpm_metrics['MSE']:.4f}",
            f"{ddpm_logs['loss']:.4f}",
            f"{ddpm_train_time:.2f}",
        ],
        [
            "FlowMatch",
            f"{fm_metrics['ADE']:.4f}",
            f"{fm_metrics['FDE']:.4f}",
            f"{fm_metrics['MSE']:.4f}",
            f"{fm_logs['loss']:.4f}",
            f"{fm_train_time:.2f}",
        ],
    ]
    print_table(rows)

    if args.plot:
        maybe_plot(args.plot_path, dataset.test[0], ddpm_pred[0], fm_pred[0])
        print(f"\nSaved plot: {args.plot_path}")


if __name__ == "__main__":
    main()
