from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common import Adam, trajectory_steps


@dataclass
class FlowMatchConfig:
    train_steps: int = 5000
    batch_size: int = 256
    lr: float = 2e-3
    solver_steps: int = 24
    sample_count: int = 4


class FlowMatchTrajectoryPredictor:
    """Minimal conditional flow matching for autoregressive 2D trajectory prediction."""

    def __init__(self, seed: int = 0, config: FlowMatchConfig | None = None):
        self.rng = np.random.default_rng(seed)
        self.config = config or FlowMatchConfig()

        self.feature_dim = 16
        self.out_dim = 2

        scale = 0.1
        self.w = self.rng.normal(0.0, scale, size=(self.feature_dim, self.out_dim))
        self.b = np.zeros(self.out_dim, dtype=np.float64)
        self.opt = Adam(lr=self.config.lr)

    @staticmethod
    def _features(x_t: np.ndarray, t: np.ndarray, cond: np.ndarray, step: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                x_t,
                cond,
                t,
                step,
                x_t * x_t,
                cond * cond,
                x_t * cond,
                t * x_t,
                step * cond,
            ],
            axis=1,
        )

    def _predict_v(self, x_t: np.ndarray, t: np.ndarray, cond: np.ndarray, step: np.ndarray) -> np.ndarray:
        feat = self._features(x_t, t, cond, step)
        return feat @ self.w + self.b

    def fit(self, train_trajs: np.ndarray) -> dict[str, float]:
        curr, step, nxt = trajectory_steps(train_trajs)
        n = curr.shape[0]

        losses: list[float] = []
        for _ in range(self.config.train_steps):
            idx = self.rng.integers(0, n, size=self.config.batch_size)
            cond = curr[idx]
            step_b = step[idx]
            x1 = nxt[idx]

            t = self.rng.uniform(0.0, 1.0, size=(self.config.batch_size, 1))
            x0 = self.rng.normal(0.0, 1.0, size=x1.shape)
            x_t = (1.0 - t) * x0 + t * x1
            target_v = x1 - x0

            feat = self._features(x_t, t, cond, step_b)
            pred_v = feat @ self.w + self.b
            err = pred_v - target_v

            loss = float(np.mean(err * err))
            losses.append(loss)

            grad = 2.0 * err / self.config.batch_size
            grad_w = feat.T @ grad
            grad_b = grad.sum(axis=0)

            self.w = self.opt.step("w", self.w, grad_w)
            self.b = self.opt.step("b", self.b, grad_b)

        return {"loss": float(np.mean(losses[-200:]))}

    def sample_next(self, cond: np.ndarray, step: float) -> np.ndarray:
        cond = cond.reshape(1, 2)
        step_arr = np.array([[step]], dtype=np.float64)
        dt = 1.0 / self.config.solver_steps

        samples = []
        for _ in range(self.config.sample_count):
            x = self.rng.normal(0.0, 1.0, size=(1, 2))
            for i in range(self.config.solver_steps):
                t = np.array([[i / self.config.solver_steps]], dtype=np.float64)
                v = self._predict_v(x, t, cond, step_arr)
                x = x + dt * v
            samples.append(x[0])

        return np.mean(np.stack(samples, axis=0), axis=0)

    def rollout(self, trajectories: np.ndarray) -> np.ndarray:
        n, horizon, _ = trajectories.shape
        step_den = max(horizon - 2, 1)

        pred = np.zeros_like(trajectories)
        pred[:, 0, :] = trajectories[:, 0, :]

        for i in range(n):
            for s in range(horizon - 1):
                step = s / step_den
                pred[i, s + 1, :] = self.sample_next(pred[i, s, :], step)

        return pred


def train_flowmatch(
    train_trajs: np.ndarray,
    seed: int = 0,
    config: FlowMatchConfig | None = None,
) -> tuple[FlowMatchTrajectoryPredictor, dict[str, float]]:
    model = FlowMatchTrajectoryPredictor(seed=seed, config=config)
    logs = model.fit(train_trajs)
    return model, logs
