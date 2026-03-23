from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class Adam:
    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.t: dict[str, int] = {}

    def step(self, name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if name not in self.m:
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)
            self.t[name] = 0

        self.t[name] += 1
        self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
        self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)

        m_hat = self.m[name] / (1.0 - self.beta1 ** self.t[name])
        v_hat = self.v[name] / (1.0 - self.beta2 ** self.t[name])
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


@dataclass
class TrajectoryDataset:
    train: np.ndarray  # [N_train, H, 2]
    test: np.ndarray   # [N_test, H, 2]


@dataclass
class PreparedDataset:
    dataset: TrajectoryDataset
    path: Path
    loaded_from_cache: bool


def generate_trajectories(num_trajectories: int, horizon: int, seed: int = 0) -> np.ndarray:
    """Generate smooth 2D trajectories with sinusoidal + drift components."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, horizon)
    data = np.zeros((num_trajectories, horizon, 2), dtype=np.float64)

    for i in range(num_trajectories):
        amp = rng.uniform(0.2, 1.2, size=2)
        freq = rng.uniform(0.5, 2.5, size=2)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=2)
        drift = rng.uniform(-1.0, 1.0, size=2)
        offset = rng.uniform(-0.5, 0.5, size=2)

        x = offset[0] + drift[0] * t + amp[0] * np.sin(2.0 * np.pi * freq[0] * t + phase[0])
        y = offset[1] + drift[1] * t + amp[1] * np.cos(2.0 * np.pi * freq[1] * t + phase[1])
        data[i, :, 0] = x
        data[i, :, 1] = y

    return data


def default_dataset_cache_path(
    num_trajectories: int,
    horizon: int,
    seed: int,
    cache_dir: str | Path = "artifacts/datasets",
) -> Path:
    cache_root = Path(cache_dir)
    filename = f"trajectories_n{num_trajectories}_h{horizon}_seed{seed}.npz"
    return cache_root / filename


def save_trajectory_cache(
    path: str | Path,
    trajectories: np.ndarray,
    num_trajectories: int,
    horizon: int,
    seed: int,
) -> Path:
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        trajectories=trajectories,
        num_trajectories=np.array(num_trajectories, dtype=np.int64),
        horizon=np.array(horizon, dtype=np.int64),
        seed=np.array(seed, dtype=np.int64),
    )
    return cache_path


def load_trajectory_cache(
    path: str | Path,
    *,
    num_trajectories: int,
    horizon: int,
    seed: int,
) -> np.ndarray:
    cache_path = Path(path)
    with np.load(cache_path, allow_pickle=False) as payload:
        trajectories = payload["trajectories"]
        cached_num = int(payload["num_trajectories"])
        cached_horizon = int(payload["horizon"])
        cached_seed = int(payload["seed"])

    expected = (num_trajectories, horizon, seed)
    cached = (cached_num, cached_horizon, cached_seed)
    if cached != expected:
        raise ValueError(
            "Cached dataset metadata mismatch: "
            f"expected num/horizon/seed={expected}, got {cached} at {cache_path}"
        )
    if trajectories.shape != (num_trajectories, horizon, 2):
        raise ValueError(
            "Cached dataset shape mismatch: "
            f"expected {(num_trajectories, horizon, 2)}, got {trajectories.shape} at {cache_path}"
        )
    return trajectories


def load_or_generate_trajectories(
    num_trajectories: int,
    horizon: int,
    seed: int = 0,
    *,
    dataset_path: str | Path | None = None,
    regenerate: bool = False,
) -> tuple[np.ndarray, Path, bool]:
    cache_path = Path(dataset_path) if dataset_path is not None else default_dataset_cache_path(
        num_trajectories=num_trajectories,
        horizon=horizon,
        seed=seed,
    )

    if cache_path.exists() and not regenerate:
        trajectories = load_trajectory_cache(
            cache_path,
            num_trajectories=num_trajectories,
            horizon=horizon,
            seed=seed,
        )
        return trajectories, cache_path, True

    trajectories = generate_trajectories(num_trajectories, horizon, seed=seed)
    save_trajectory_cache(
        cache_path,
        trajectories=trajectories,
        num_trajectories=num_trajectories,
        horizon=horizon,
        seed=seed,
    )
    return trajectories, cache_path, False


def prepare_dataset(
    num_trajectories: int = 800,
    horizon: int = 25,
    train_ratio: float = 0.8,
    seed: int = 0,
    *,
    dataset_path: str | Path | None = None,
    regenerate: bool = False,
) -> PreparedDataset:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    all_data, cache_path, loaded_from_cache = load_or_generate_trajectories(
        num_trajectories=num_trajectories,
        horizon=horizon,
        seed=seed,
        dataset_path=dataset_path,
        regenerate=regenerate,
    )
    split = int(num_trajectories * train_ratio)
    if split <= 0 or split >= num_trajectories:
        raise ValueError(
            "train_ratio must leave at least one trajectory for train and test, "
            f"got split={split} for num_trajectories={num_trajectories}"
        )
    dataset = TrajectoryDataset(train=all_data[:split], test=all_data[split:])
    return PreparedDataset(dataset=dataset, path=cache_path, loaded_from_cache=loaded_from_cache)


def build_dataset(
    num_trajectories: int = 800,
    horizon: int = 25,
    train_ratio: float = 0.8,
    seed: int = 0,
    *,
    dataset_path: str | Path | None = None,
    regenerate: bool = False,
) -> TrajectoryDataset:
    return prepare_dataset(
        num_trajectories=num_trajectories,
        horizon=horizon,
        train_ratio=train_ratio,
        seed=seed,
        dataset_path=dataset_path,
        regenerate=regenerate,
    ).dataset


def trajectory_steps(
    trajs: np.ndarray,
    pred_steps: int = 1,
    history_len: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert [N, H, 2] trajectories to one-step samples.

    Args:
      pred_steps: number of future displacement steps to predict.
      history_len: number of past positions/deltas to condition on.

    Returns:
      curr_pos: [N*(H-pred_steps), 2]
      prev_delta: [N*(H-pred_steps), 2]
      step_norm: [N*(H-pred_steps), 1]
      history_pos_rel: [N*(H-pred_steps), history_len*2]
      history_delta: [N*(H-pred_steps), history_len*2]
      history_mask: [N*(H-pred_steps), history_len]
      base_future_delta_seq: [N*(H-pred_steps), pred_steps*2]
      future_step_delta_seq: [N*(H-pred_steps), pred_steps*2]
    """
    n, h, _ = trajs.shape
    if pred_steps < 1:
        raise ValueError(f"pred_steps must be >= 1, got {pred_steps}")
    if pred_steps >= h:
        raise ValueError(f"pred_steps must be < horizon ({h}), got {pred_steps}")
    if history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {history_len}")

    valid_len = h - pred_steps
    curr = trajs[:, :valid_len, :]

    one_step_delta = trajs[:, 1:, :] - trajs[:, :-1, :]
    prev_delta = np.zeros((n, valid_len, 2), dtype=np.float64)
    if valid_len > 1:
        prev_delta[:, 1:, :] = one_step_delta[:, : valid_len - 1, :]

    # Predict per-step displacement sequence:
    # [x_{t+1}-x_t, x_{t+2}-x_{t+1}, ..., x_{t+K}-x_{t+K-1}]
    future_delta = np.zeros((n, valid_len, pred_steps, 2), dtype=np.float64)
    base_future_delta = np.zeros((n, valid_len, pred_steps, 2), dtype=np.float64)
    for k in range(pred_steps):
        future_delta[:, :, k, :] = (
            trajs[:, k + 1 : k + 1 + valid_len, :] - trajs[:, k : k + valid_len, :]
        )

    for t_idx in range(valid_len):
        if t_idx == 0:
            prev = np.zeros((n, 2), dtype=np.float64)
            accel = np.zeros((n, 2), dtype=np.float64)
        elif t_idx == 1:
            prev = one_step_delta[:, t_idx - 1, :]
            accel = np.zeros((n, 2), dtype=np.float64)
        else:
            prev = one_step_delta[:, t_idx - 1, :]
            prev_prev = one_step_delta[:, t_idx - 2, :]
            accel = prev - prev_prev

        for k in range(pred_steps):
            base_future_delta[:, t_idx, k, :] = prev + (k + 1) * accel

    history_pos = np.zeros((n, valid_len, history_len, 2), dtype=np.float64)
    history_delta = np.zeros((n, valid_len, history_len, 2), dtype=np.float64)
    history_mask = np.zeros((n, valid_len, history_len), dtype=np.float64)
    for t_idx in range(valid_len):
        start = max(0, t_idx - history_len + 1)
        history = trajs[:, start : t_idx + 1, :]
        hist_len = history.shape[1]
        pad = history_len - hist_len

        history_pos[:, t_idx, pad:, :] = history - curr[:, t_idx : t_idx + 1, :]
        history_mask[:, t_idx, pad:] = 1.0

        for hist_offset, src_idx in enumerate(range(start, t_idx + 1)):
            if src_idx > 0:
                history_delta[:, t_idx, pad + hist_offset, :] = one_step_delta[:, src_idx - 1, :]

    step = np.tile(np.arange(valid_len, dtype=np.float64), n)
    step = (step / max(valid_len - 1, 1)).reshape(-1, 1)
    return (
        curr.reshape(-1, 2),
        prev_delta.reshape(-1, 2),
        step,
        history_pos.reshape(-1, history_len * 2),
        history_delta.reshape(-1, history_len * 2),
        history_mask.reshape(-1, history_len),
        base_future_delta.reshape(-1, pred_steps * 2),
        future_delta.reshape(-1, pred_steps * 2),
    )


def history_features_from_prefix(
    prefix: np.ndarray,
    history_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build history conditioning features from a trajectory prefix ending at the current position.
    """
    if history_len < 1:
        raise ValueError(f"history_len must be >= 1, got {history_len}")
    if prefix.ndim != 2 or prefix.shape[1] != 2:
        raise ValueError(f"prefix must have shape [T, 2], got {prefix.shape}")

    history_pos = np.zeros((history_len, 2), dtype=np.float32)
    history_delta = np.zeros((history_len, 2), dtype=np.float32)
    history_mask = np.zeros((history_len,), dtype=np.float32)

    start = max(0, prefix.shape[0] - history_len)
    history = prefix[start:]
    curr = prefix[-1]
    pad = history_len - history.shape[0]

    for hist_offset in range(history.shape[0]):
        slot = pad + hist_offset
        src_idx = start + hist_offset
        history_pos[slot] = history[hist_offset] - curr
        history_mask[slot] = 1.0
        if src_idx > 0:
            history_delta[slot] = prefix[src_idx] - prefix[src_idx - 1]

    return (
        history_pos.reshape(1, -1),
        history_delta.reshape(1, -1),
        history_mask.reshape(1, -1),
    )


def constant_acceleration_future_deltas(
    prefix: np.ndarray,
    pred_steps: int,
) -> np.ndarray:
    if pred_steps < 1:
        raise ValueError(f"pred_steps must be >= 1, got {pred_steps}")
    if prefix.ndim != 2 or prefix.shape[1] != 2:
        raise ValueError(f"prefix must have shape [T, 2], got {prefix.shape}")

    if prefix.shape[0] < 2:
        prev = np.zeros(2, dtype=np.float32)
        accel = np.zeros(2, dtype=np.float32)
    elif prefix.shape[0] < 3:
        prev = (prefix[-1] - prefix[-2]).astype(np.float32)
        accel = np.zeros(2, dtype=np.float32)
    else:
        prev = (prefix[-1] - prefix[-2]).astype(np.float32)
        prev_prev = (prefix[-2] - prefix[-3]).astype(np.float32)
        accel = prev - prev_prev

    future = np.stack([prev + (k + 1) * accel for k in range(pred_steps)], axis=0)
    return future.astype(np.float32)


def ade(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.linalg.norm(pred - gt, axis=-1).mean())


def fde(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.linalg.norm(pred[:, -1, :] - gt[:, -1, :], axis=-1).mean())


def mse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(((pred - gt) ** 2).mean())


def evaluate(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    return {"ADE": ade(pred, gt), "FDE": fde(pred, gt), "MSE": mse(pred, gt)}
