from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

from ddpm.min_ddpm import DDPMConfig, train_ddpm
from flowmatch.min_flowmatch import FlowMatchConfig, train_flowmatch
import numpy as np
from common import build_dataset, evaluate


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

    if gt.ndim == 2:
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
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    groups = [
        ("Ground Truth (all test)", gt, "tab:blue"),
        ("DDPM Prediction (all test)", ddpm_pred, "tab:orange"),
        ("FlowMatch Prediction (all test)", fm_pred, "tab:green"),
    ]
    for ax, (title, trajs, color) in zip(axes, groups):
        for i in range(trajs.shape[0]):
            ax.plot(trajs[i, :, 0], trajs[i, :, 1], color=color, alpha=0.14, linewidth=1.0)
        ax.plot(trajs[0, :, 0], trajs[0, :, 1], "-o", color=color, linewidth=2.0, markersize=2.2, label="sample 0")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.grid(alpha=0.2, linestyle="--")
        ax.legend(loc="best")
    axes[0].set_ylabel("y")
    fig.suptitle("Trajectory Comparison", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="CUDA initialization: Unexpected error from cudaGetDeviceCount",
    )

    parser = argparse.ArgumentParser(description="Minimal DDPM vs Flow Matching trajectory prediction")
    parser.add_argument("--num-trajectories", type=int, default=800)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--pred-steps", type=int, default=10, help="Train with future K-step displacement target")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", help="Training device: cpu / cuda / auto")

    parser.add_argument("--train-steps", type=int, default=3000, help="Shared train steps for DDPM and FlowMatch")
    parser.add_argument("--lr", type=float, default=8e-4, help="Shared learning rate for DDPM and FlowMatch")
    parser.add_argument("--hidden-dim", type=int, default=192, help="Shared hidden size for DDPM and FlowMatch")
    parser.add_argument("--batch-size", type=int, default=256)

    parser.add_argument("--ddpm-steps", type=int, default=None, help="Optional DDPM-specific train step override")
    parser.add_argument("--ddpm-diffusion-steps", type=int, default=24)

    parser.add_argument("--flow-steps", type=int, default=None, help="Optional FlowMatch-specific train step override")
    parser.add_argument("--flow-solver-steps", type=int, default=32)
    parser.add_argument("--flow-sample-count", type=int, default=1)

    parser.add_argument("--plot", action="store_true", help="Save trajectory comparison figure")
    parser.add_argument("--plot-path", type=Path, default=Path("comparison.png"))

    args = parser.parse_args()
    if args.pred_steps >= args.horizon:
        raise ValueError(f"--pred-steps ({args.pred_steps}) must be smaller than --horizon ({args.horizon})")

    dataset = build_dataset(
        num_trajectories=args.num_trajectories,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    ddpm_train_steps = args.ddpm_steps if args.ddpm_steps is not None else args.train_steps
    flow_train_steps = args.flow_steps if args.flow_steps is not None else args.train_steps

    ddpm_cfg = DDPMConfig(
        train_steps=ddpm_train_steps,
        batch_size=args.batch_size,
        diffusion_steps=args.ddpm_diffusion_steps,
        pred_steps=args.pred_steps,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        device=args.device,
    )
    fm_cfg = FlowMatchConfig(
        train_steps=flow_train_steps,
        batch_size=args.batch_size,
        pred_steps=args.pred_steps,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        solver_steps=args.flow_solver_steps,
        sample_count=args.flow_sample_count,
        device=args.device,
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
        maybe_plot(args.plot_path, dataset.test, ddpm_pred, fm_pred)
        print(f"\nSaved plot: {args.plot_path}")


if __name__ == "__main__":
    main()
