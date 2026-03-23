from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from common import PreparedDataset, evaluate, prepare_dataset

BEST_CONFIG_VERSION = 2
MODEL_ARCH_VERSION = 4
MODEL_HISTORY_LEN = 6
MODEL_FOURIER_FEATURES = 4


@dataclass(frozen=True)
class SharedHyperParams:
    train_steps: int
    lr: float
    hidden_dim: int
    batch_size: int


@dataclass
class ModelRunResult:
    metrics: dict[str, float]
    train_loss: float
    train_time_s: float


@dataclass
class TrialResult:
    config: SharedHyperParams
    ddpm: ModelRunResult
    flowmatch: ModelRunResult
    score: float
    success: bool


@dataclass
class TrialArtifacts:
    trial: TrialResult
    ddpm_pred: np.ndarray
    fm_pred: np.ndarray
    ddpm_model: Any
    flowmatch_model: Any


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


def parse_csv_values(raw: str, cast: type[int] | type[float]) -> list[int] | list[float]:
    values: list[int] | list[float] = []
    for part in raw.split(","):
        item = part.strip()
        if item:
            values.append(cast(item))
    return values


def unique_preserve_order(values: list[int] | list[float]) -> list[int] | list[float]:
    unique: list[int] | list[float] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return unique


def round_to_multiple(value: int, multiple: int = 32) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def default_train_step_candidates(base: int) -> list[int]:
    return unique_preserve_order([base, max(base + 1000, int(base * 1.5)), base * 2, base * 3])  # type: ignore[return-value]


def default_lr_candidates(base: float) -> list[float]:
    return unique_preserve_order([base, base * 0.5, base * 0.75, min(base * 1.25, 3e-3)])  # type: ignore[return-value]


def default_hidden_dim_candidates(base: int) -> list[int]:
    return unique_preserve_order([base, round_to_multiple(int(base * 1.5)), round_to_multiple(base * 2)])  # type: ignore[return-value]


def default_batch_size_candidates(base: int) -> list[int]:
    return unique_preserve_order([base, max(64, base // 2)])  # type: ignore[return-value]


def resolve_search_values(
    raw_values: str,
    cast: type[int] | type[float],
    defaults: list[int] | list[float],
) -> list[int] | list[float]:
    if raw_values.strip():
        return unique_preserve_order(parse_csv_values(raw_values, cast))
    return defaults


def build_search_candidates(args: argparse.Namespace) -> list[SharedHyperParams]:
    train_steps = resolve_search_values(
        args.search_train_steps,
        int,
        default_train_step_candidates(args.train_steps),
    )
    lrs = resolve_search_values(
        args.search_lrs,
        float,
        default_lr_candidates(args.lr),
    )
    hidden_dims = resolve_search_values(
        args.search_hidden_dims,
        int,
        default_hidden_dim_candidates(args.hidden_dim),
    )
    batch_sizes = resolve_search_values(
        args.search_batch_sizes,
        int,
        default_batch_size_candidates(args.batch_size),
    )

    indexed = list(product(range(len(train_steps)), range(len(lrs)), range(len(hidden_dims)), range(len(batch_sizes))))
    indexed.sort(key=lambda idx: (sum(idx), idx[3], idx[2], idx[1], idx[0]))

    candidates: list[SharedHyperParams] = []
    for step_idx, lr_idx, hidden_idx, batch_idx in indexed:
        candidates.append(
            SharedHyperParams(
                train_steps=int(train_steps[step_idx]),
                lr=float(lrs[lr_idx]),
                hidden_dim=int(hidden_dims[hidden_idx]),
                batch_size=int(batch_sizes[batch_idx]),
            )
        )
    return candidates


def constant_acceleration_baseline(
    trajectories: np.ndarray,
    *,
    teacher_forcing: bool,
) -> np.ndarray:
    pred = np.zeros_like(trajectories)
    pred[:, 0, :] = trajectories[:, 0, :]

    for i in range(trajectories.shape[0]):
        for s in range(trajectories.shape[1] - 1):
            prefix = trajectories[i, : s + 1, :] if teacher_forcing else pred[i, : s + 1, :]
            if prefix.shape[0] < 2:
                velocity = np.zeros(2, dtype=np.float64)
                acceleration = np.zeros(2, dtype=np.float64)
            elif prefix.shape[0] < 3:
                velocity = prefix[-1] - prefix[-2]
                acceleration = np.zeros(2, dtype=np.float64)
            else:
                velocity = prefix[-1] - prefix[-2]
                previous_velocity = prefix[-2] - prefix[-3]
                acceleration = velocity - previous_velocity
            pred[i, s + 1, :] = prefix[-1] + velocity + acceleration
    return pred


def derive_targets(
    dataset: np.ndarray,
    target_ade: float | None,
    target_fde: float | None,
    *,
    rollout_mode: str,
) -> tuple[float, float, float]:
    step_scale = float(np.linalg.norm(dataset[:, 1:, :] - dataset[:, :-1, :], axis=-1).mean())
    end_distance = float(np.linalg.norm(dataset[:, -1, :] - dataset[:, 0, :], axis=-1).mean())
    if rollout_mode == "teacher":
        baseline_metrics = evaluate(
            constant_acceleration_baseline(dataset, teacher_forcing=True),
            dataset,
        )
        ade_default = max(0.60 * baseline_metrics["ADE"], 0.03)
        fde_default = max(0.60 * baseline_metrics["FDE"], 0.02)
    else:
        ade_default = max(3.0 * step_scale, 0.75 * end_distance, 0.10)
        fde_default = max(4.0 * step_scale, 0.90 * end_distance, 0.15)

    ade = float(target_ade if target_ade is not None else ade_default)
    fde = float(target_fde if target_fde is not None else fde_default)
    return ade, fde, step_scale


def compute_trial_score(
    ddpm_metrics: dict[str, float],
    fm_metrics: dict[str, float],
    ade_target: float,
    fde_target: float,
) -> tuple[float, bool]:
    ratios = [
        ddpm_metrics["ADE"] / ade_target,
        ddpm_metrics["FDE"] / fde_target,
        fm_metrics["ADE"] / ade_target,
        fm_metrics["FDE"] / fde_target,
    ]
    max_ratio = float(max(ratios))
    score = max_ratio + 1e-3 * float(np.mean(ratios))
    return score, max_ratio <= 1.0


def run_trial(
    train_data: np.ndarray,
    eval_data: np.ndarray,
    shared: SharedHyperParams,
    args: argparse.Namespace,
    seed: int,
    teacher_forcing: bool,
    *,
    ddpm_train_steps: int | None = None,
    flow_train_steps: int | None = None,
) -> TrialArtifacts:
    try:
        from ddpm.min_ddpm import DDPMConfig, train_ddpm
        from flowmatch.min_flowmatch import FlowMatchConfig, train_flowmatch
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise RuntimeError("Training requires `torch`. Install PyTorch first, then rerun `compare.py`.") from exc
        raise

    ddpm_cfg = DDPMConfig(
        train_steps=shared.train_steps if ddpm_train_steps is None else ddpm_train_steps,
        batch_size=shared.batch_size,
        diffusion_steps=args.ddpm_diffusion_steps,
        pred_steps=args.pred_steps,
        lr=shared.lr,
        hidden_dim=shared.hidden_dim,
        fourier_features=MODEL_FOURIER_FEATURES,
        history_len=MODEL_HISTORY_LEN,
        device=args.device,
    )
    fm_cfg = FlowMatchConfig(
        train_steps=shared.train_steps if flow_train_steps is None else flow_train_steps,
        batch_size=shared.batch_size,
        pred_steps=args.pred_steps,
        lr=shared.lr,
        hidden_dim=shared.hidden_dim,
        solver_steps=args.flow_solver_steps,
        sample_count=args.flow_sample_count,
        fourier_features=MODEL_FOURIER_FEATURES,
        history_len=MODEL_HISTORY_LEN,
        device=args.device,
    )

    start = time.perf_counter()
    ddpm_model, ddpm_logs = train_ddpm(train_data, seed=seed, config=ddpm_cfg)
    ddpm_train_time = time.perf_counter() - start

    start = time.perf_counter()
    flowmatch_model, fm_logs = train_flowmatch(train_data, seed=seed + 1, config=fm_cfg)
    fm_train_time = time.perf_counter() - start

    ddpm_pred = ddpm_model.rollout(eval_data, teacher_forcing=teacher_forcing)
    fm_pred = flowmatch_model.rollout(eval_data, teacher_forcing=teacher_forcing)

    return TrialArtifacts(
        trial=TrialResult(
            config=shared,
            ddpm=ModelRunResult(
                metrics=evaluate(ddpm_pred, eval_data),
                train_loss=float(ddpm_logs["loss"]),
                train_time_s=ddpm_train_time,
            ),
            flowmatch=ModelRunResult(
                metrics=evaluate(fm_pred, eval_data),
                train_loss=float(fm_logs["loss"]),
                train_time_s=fm_train_time,
            ),
            score=0.0,
            success=False,
        ),
        ddpm_pred=ddpm_pred,
        fm_pred=fm_pred,
        ddpm_model=ddpm_model,
        flowmatch_model=flowmatch_model,
    )


def trial_to_dict(trial_index: int, trial: TrialResult) -> dict[str, object]:
    payload = asdict(trial)
    payload["trial_index"] = trial_index
    return payload


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def print_dataset_info(prepared: PreparedDataset) -> None:
    source = "loaded from cache" if prepared.loaded_from_cache else "generated and saved"
    print(f"Dataset: {source} -> {prepared.path}")
    print(
        "Split: "
        f"train={prepared.dataset.train.shape[0]} "
        f"test={prepared.dataset.test.shape[0]} "
        f"horizon={prepared.dataset.train.shape[1]}"
    )


def print_trial_header(
    candidate_count: int,
    max_trials: int,
    ade_target: float,
    fde_target: float,
    step_scale: float,
) -> None:
    print(
        "Auto search: "
        f"{min(candidate_count, max_trials)} / {candidate_count} candidates, "
        f"target ADE<={ade_target:.4f}, FDE<={fde_target:.4f}, "
        f"mean step scale={step_scale:.4f}"
    )


def print_result_summary(title: str, trial: TrialResult) -> None:
    print(f"\n{title}")
    rows = [
        ["Model", "ADE", "FDE", "MSE", "TrainLoss", "TrainTime(s)"],
        [
            "DDPM",
            f"{trial.ddpm.metrics['ADE']:.4f}",
            f"{trial.ddpm.metrics['FDE']:.4f}",
            f"{trial.ddpm.metrics['MSE']:.4f}",
            f"{trial.ddpm.train_loss:.4f}",
            f"{trial.ddpm.train_time_s:.2f}",
        ],
        [
            "FlowMatch",
            f"{trial.flowmatch.metrics['ADE']:.4f}",
            f"{trial.flowmatch.metrics['FDE']:.4f}",
            f"{trial.flowmatch.metrics['MSE']:.4f}",
            f"{trial.flowmatch.train_loss:.4f}",
            f"{trial.flowmatch.train_time_s:.2f}",
        ],
    ]
    print_table(rows)


def print_trial_progress(trial_index: int, total_trials: int, trial: TrialResult) -> None:
    config = trial.config
    print(
        f"[trial {trial_index}/{total_trials}] "
        f"steps={config.train_steps} lr={config.lr:.6g} hidden={config.hidden_dim} batch={config.batch_size} "
        f"score={trial.score:.4f} success={trial.success}"
    )
    print(
        "  DDPM: "
        f"ADE={trial.ddpm.metrics['ADE']:.4f} "
        f"FDE={trial.ddpm.metrics['FDE']:.4f} "
        f"MSE={trial.ddpm.metrics['MSE']:.4f} "
        f"loss={trial.ddpm.train_loss:.4f}"
    )
    print(
        "  FlowMatch: "
        f"ADE={trial.flowmatch.metrics['ADE']:.4f} "
        f"FDE={trial.flowmatch.metrics['FDE']:.4f} "
        f"MSE={trial.flowmatch.metrics['MSE']:.4f} "
        f"loss={trial.flowmatch.train_loss:.4f}"
    )


def build_run_signature(prepared: PreparedDataset, args: argparse.Namespace) -> dict[str, object]:
    return {
        "architecture_version": MODEL_ARCH_VERSION,
        "dataset": {
            "cache_path": str(prepared.path.resolve()),
            "num_trajectories": args.num_trajectories,
            "horizon": args.horizon,
            "train_ratio": args.train_ratio,
            "seed": args.seed,
        },
        "model": {
            "pred_steps": args.pred_steps,
            "ddpm_diffusion_steps": args.ddpm_diffusion_steps,
            "flow_solver_steps": args.flow_solver_steps,
            "flow_sample_count": args.flow_sample_count,
            "history_len": MODEL_HISTORY_LEN,
            "fourier_features": MODEL_FOURIER_FEATURES,
            "rollout_mode": args.rollout_mode,
        },
    }


def checkpoint_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    return args.ckpt_dir / "ddpm_best.pt", args.ckpt_dir / "flowmatch_best.pt"


def persist_successful_run(
    artifacts: TrialArtifacts,
    prepared: PreparedDataset,
    args: argparse.Namespace,
    *,
    trial_index: int,
    source_mode: str,
    targets: tuple[float, float],
) -> tuple[Path, Path]:
    ddpm_ckpt_path, flow_ckpt_path = checkpoint_paths(args)
    artifacts.ddpm_model.save_checkpoint(ddpm_ckpt_path)
    artifacts.flowmatch_model.save_checkpoint(flow_ckpt_path)

    save_json(
        args.best_config_path,
        {
            "version": BEST_CONFIG_VERSION,
            "source_mode": source_mode,
            "run_signature": build_run_signature(prepared, args),
            "targets": {"ADE": targets[0], "FDE": targets[1]},
            "ddpm_checkpoint_path": str(ddpm_ckpt_path.resolve()),
            "flowmatch_checkpoint_path": str(flow_ckpt_path.resolve()),
            "best_trial": trial_to_dict(trial_index, artifacts.trial),
        },
    )
    return ddpm_ckpt_path, flow_ckpt_path


def float_field(payload: dict[str, Any], key: str, default: float = 0.0) -> float:
    return float(payload.get(key, default))


def build_loaded_trial(
    best_trial_payload: dict[str, Any],
    eval_data: np.ndarray,
    ddpm_model: Any,
    flowmatch_model: Any,
    teacher_forcing: bool,
) -> TrialArtifacts:
    config_payload = best_trial_payload["config"]
    ddpm_payload = best_trial_payload["ddpm"]
    flow_payload = best_trial_payload["flowmatch"]

    ddpm_pred = ddpm_model.rollout(eval_data, teacher_forcing=teacher_forcing)
    fm_pred = flowmatch_model.rollout(eval_data, teacher_forcing=teacher_forcing)

    return TrialArtifacts(
        trial=TrialResult(
            config=SharedHyperParams(
                train_steps=int(config_payload["train_steps"]),
                lr=float(config_payload["lr"]),
                hidden_dim=int(config_payload["hidden_dim"]),
                batch_size=int(config_payload["batch_size"]),
            ),
            ddpm=ModelRunResult(
                metrics=evaluate(ddpm_pred, eval_data),
                train_loss=float_field(ddpm_payload, "train_loss"),
                train_time_s=float_field(ddpm_payload, "train_time_s"),
            ),
            flowmatch=ModelRunResult(
                metrics=evaluate(fm_pred, eval_data),
                train_loss=float_field(flow_payload, "train_loss"),
                train_time_s=float_field(flow_payload, "train_time_s"),
            ),
            score=float_field(best_trial_payload, "score"),
            success=bool(best_trial_payload.get("success", False)),
        ),
        ddpm_pred=ddpm_pred,
        fm_pred=fm_pred,
        ddpm_model=ddpm_model,
        flowmatch_model=flowmatch_model,
    )


def try_load_saved_artifacts(
    prepared: PreparedDataset,
    args: argparse.Namespace,
) -> tuple[TrialArtifacts | None, str | None]:
    if args.force_train or not args.best_config_path.exists():
        return None, None

    try:
        payload = load_json(args.best_config_path)
    except Exception:
        return None, "Saved config is unreadable; retraining."

    if payload.get("version") != BEST_CONFIG_VERSION:
        return None, "Saved config format is outdated; retraining."

    if payload.get("run_signature") != build_run_signature(prepared, args):
        return None, "Saved ckpt does not match the current dataset or model shape; retraining."

    best_trial_payload = payload.get("best_trial")
    if not isinstance(best_trial_payload, dict) or not best_trial_payload.get("success", False):
        return None, "Saved ckpt exists, but the saved run did not reach the target; retraining."

    ddpm_ckpt_path = Path(str(payload.get("ddpm_checkpoint_path", "")))
    flow_ckpt_path = Path(str(payload.get("flowmatch_checkpoint_path", "")))
    if not ddpm_ckpt_path.exists() or not flow_ckpt_path.exists():
        return None, "Saved config exists, but checkpoint files are missing; retraining."

    try:
        from ddpm.min_ddpm import DDPMTrajectoryPredictor
        from flowmatch.min_flowmatch import FlowMatchTrajectoryPredictor
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise RuntimeError("Loading checkpoints requires `torch`. Install PyTorch first, then rerun `compare.py`.") from exc
        raise

    try:
        ddpm_model = DDPMTrajectoryPredictor.load_checkpoint(ddpm_ckpt_path, device=args.device)
        flowmatch_model = FlowMatchTrajectoryPredictor.load_checkpoint(flow_ckpt_path, device=args.device)
        artifacts = build_loaded_trial(
            best_trial_payload,
            prepared.dataset.test,
            ddpm_model,
            flowmatch_model,
            teacher_forcing=args.rollout_mode == "teacher",
        )
    except Exception:
        return None, "Saved ckpt is incompatible with the current model implementation; retraining."
    return artifacts, f"Loaded checkpoints from {args.best_config_path}."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DDPM vs Flow Matching trajectory prediction with cached data, checkpoints, and auto tuning")
    parser.add_argument("--mode", choices=["auto", "single"], default="auto", help="auto: search shared hyperparameters until both models reach the target")
    parser.add_argument("--num-trajectories", type=int, default=800)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--pred-steps", type=int, default=1, help="Train with future K-step displacement target")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", help="Training device: cpu / cuda / auto")
    parser.add_argument("--dataset-path", type=Path, default=None, help="Cached dataset path; defaults to artifacts/datasets/<derived>.npz")
    parser.add_argument("--regenerate-dataset", action="store_true", help="Ignore an existing cached dataset and regenerate once")

    parser.add_argument("--train-steps", type=int, default=12000, help="Base shared train steps for DDPM and FlowMatch")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Base shared learning rate for DDPM and FlowMatch")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Base shared hidden size for DDPM and FlowMatch")
    parser.add_argument("--batch-size", type=int, default=256)

    parser.add_argument("--ddpm-steps", type=int, default=None, help="Single mode only: optional DDPM-specific train step override")
    parser.add_argument("--ddpm-diffusion-steps", type=int, default=24)
    parser.add_argument("--flow-steps", type=int, default=None, help="Single mode only: optional FlowMatch-specific train step override")
    parser.add_argument("--flow-solver-steps", type=int, default=32)
    parser.add_argument("--flow-sample-count", type=int, default=1)

    parser.add_argument("--max-trials", type=int, default=12, help="Maximum shared hyperparameter trials in auto mode")
    parser.add_argument("--search-train-steps", type=str, default="", help="Comma-separated candidate train_steps values")
    parser.add_argument("--search-lrs", type=str, default="", help="Comma-separated candidate learning rates")
    parser.add_argument("--search-hidden-dims", type=str, default="", help="Comma-separated candidate hidden_dim values")
    parser.add_argument("--search-batch-sizes", type=str, default="", help="Comma-separated candidate batch_size values")
    parser.add_argument("--target-ade", type=float, default=None, help="Stop when both models reach ADE <= this target; default derived from data scale")
    parser.add_argument("--target-fde", type=float, default=None, help="Stop when both models reach FDE <= this target; default derived from data scale")
    parser.add_argument("--history-path", type=Path, default=Path("artifacts/search_history.json"))
    parser.add_argument("--best-config-path", type=Path, default=Path("artifacts/best_config.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--force-train", action="store_true", help="Ignore saved checkpoints/config and retrain")
    parser.add_argument("--rollout-mode", choices=["teacher", "open"], default="teacher", help="teacher: evaluate one-step prediction with ground-truth history; open: autoregressive rollout")

    parser.add_argument("--plot", action="store_true", help="Save trajectory comparison figure")
    parser.add_argument("--plot-path", type=Path, default=Path("comparison.png"))
    return parser


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="CUDA initialization: Unexpected error from cudaGetDeviceCount",
    )

    parser = build_parser()
    args = parser.parse_args()

    if args.pred_steps >= args.horizon:
        raise ValueError(f"--pred-steps ({args.pred_steps}) must be smaller than --horizon ({args.horizon})")
    if args.max_trials < 1:
        raise ValueError(f"--max-trials must be >= 1, got {args.max_trials}")

    prepared = prepare_dataset(
        num_trajectories=args.num_trajectories,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        seed=args.seed,
        dataset_path=args.dataset_path,
        regenerate=args.regenerate_dataset,
    )
    dataset = prepared.dataset
    print_dataset_info(prepared)
    print(f"Rollout mode: {args.rollout_mode}")

    loaded_artifacts, load_message = try_load_saved_artifacts(prepared, args)
    if load_message:
        print(load_message)
    if loaded_artifacts is not None:
        print_result_summary("Loaded Checkpoints", loaded_artifacts.trial)
        if args.plot:
            maybe_plot(args.plot_path, dataset.test, loaded_artifacts.ddpm_pred, loaded_artifacts.fm_pred)
            print(f"\nSaved plot: {args.plot_path}")
        return

    teacher_forcing = args.rollout_mode == "teacher"
    ade_target, fde_target, step_scale = derive_targets(
        dataset.test,
        args.target_ade,
        args.target_fde,
        rollout_mode=args.rollout_mode,
    )

    if args.mode == "single":
        ddpm_train_steps = args.ddpm_steps if args.ddpm_steps is not None else args.train_steps
        flow_train_steps = args.flow_steps if args.flow_steps is not None else args.train_steps
        shared = SharedHyperParams(
            train_steps=max(ddpm_train_steps, flow_train_steps),
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
        )
        artifacts = run_trial(
            dataset.train,
            dataset.test,
            shared,
            args,
            seed=args.seed,
            teacher_forcing=teacher_forcing,
            ddpm_train_steps=ddpm_train_steps,
            flow_train_steps=flow_train_steps,
        )
        artifacts.trial.score, artifacts.trial.success = compute_trial_score(
            artifacts.trial.ddpm.metrics,
            artifacts.trial.flowmatch.metrics,
            ade_target,
            fde_target,
        )
        if ddpm_train_steps != flow_train_steps:
            print(
                "Single mode note: "
                f"DDPM steps={ddpm_train_steps}, FlowMatch steps={flow_train_steps}; "
                "for identical training hyperparameters use --mode auto."
            )
        print_result_summary("Single Run", artifacts.trial)
        if artifacts.trial.success:
            _, _ = persist_successful_run(
                artifacts,
                prepared,
                args,
                trial_index=1,
                source_mode="single",
                targets=(ade_target, fde_target),
            )
            print(f"\nSaved config: {args.best_config_path}")
            print(f"Saved checkpoints: {args.ckpt_dir}")
        else:
            print("\nCurrent run did not reach the target, so no reusable ckpt/config was saved.")
        if args.plot:
            maybe_plot(args.plot_path, dataset.test, artifacts.ddpm_pred, artifacts.fm_pred)
            print(f"Saved plot: {args.plot_path}")
        return

    if args.ddpm_steps is not None or args.flow_steps is not None:
        print("Auto mode ignores --ddpm-steps and --flow-steps so both models share the same training hyperparameters.")

    candidates = build_search_candidates(args)
    total_trials = min(len(candidates), args.max_trials)
    print_trial_header(len(candidates), args.max_trials, ade_target, fde_target, step_scale)

    history: list[dict[str, object]] = []
    best_artifacts: TrialArtifacts | None = None
    best_trial_index = 0

    for trial_index, shared in enumerate(candidates[:total_trials], start=1):
        artifacts = run_trial(
            dataset.train,
            dataset.test,
            shared,
            args,
            seed=args.seed + 1000 * trial_index,
            teacher_forcing=teacher_forcing,
        )
        artifacts.trial.score, artifacts.trial.success = compute_trial_score(
            artifacts.trial.ddpm.metrics,
            artifacts.trial.flowmatch.metrics,
            ade_target,
            fde_target,
        )
        history.append(trial_to_dict(trial_index, artifacts.trial))
        print_trial_progress(trial_index, total_trials, artifacts.trial)

        if best_artifacts is None or artifacts.trial.score < best_artifacts.trial.score:
            best_artifacts = artifacts
            best_trial_index = trial_index

        save_json(
            args.history_path,
            {
                "mode": args.mode,
                "dataset_path": str(prepared.path),
                "dataset_loaded_from_cache": prepared.loaded_from_cache,
                "targets": {"ADE": ade_target, "FDE": fde_target},
                "trials": history,
            },
        )

        if artifacts.trial.success:
            print(f"\nReached target on trial {trial_index}.")
            break

    if best_artifacts is None:
        raise RuntimeError("Auto search did not run any trial.")

    print_result_summary("Best Shared Hyperparameters", best_artifacts.trial)
    print(f"\nTrial history saved to: {args.history_path}")

    if best_artifacts.trial.success:
        _, _ = persist_successful_run(
            best_artifacts,
            prepared,
            args,
            trial_index=best_trial_index,
            source_mode="auto",
            targets=(ade_target, fde_target),
        )
        print(f"Saved config: {args.best_config_path}")
        print(f"Saved checkpoints: {args.ckpt_dir}")
    else:
        print("Targets were not fully reached before max trials, so no reusable ckpt/config was saved.")

    if args.plot:
        maybe_plot(args.plot_path, dataset.test, best_artifacts.ddpm_pred, best_artifacts.fm_pred)
        print(f"Saved plot: {args.plot_path}")


if __name__ == "__main__":
    main()
