from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common import Adam, trajectory_steps


@dataclass
class DDPMConfig:
    diffusion_steps: int = 32
    train_steps: int = 5000
    batch_size: int = 256
    lr: float = 2e-3
    beta_start: float = 1e-4
    beta_end: float = 2e-2


class DDPMTrajectoryPredictor:
    """Minimal conditional DDPM for autoregressive 2D trajectory prediction."""

    def __init__(self, seed: int = 0, config: DDPMConfig | None = None):
        self.rng = np.random.default_rng(seed)
        self.config = config or DDPMConfig()

        self.feature_dim = 16
        self.out_dim = 2

        scale = 0.1
        self.w = self.rng.normal(0.0, scale, size=(self.feature_dim, self.out_dim))
        self.b = np.zeros(self.out_dim, dtype=np.float64)
        self.opt = Adam(lr=self.config.lr)

        t = self.config.diffusion_steps
        betas = np.linspace(self.config.beta_start, self.config.beta_end, t, dtype=np.float64)
        self.beta = np.concatenate([[0.0], betas])
        self.alpha = 1.0 - self.beta
        self.alpha_bar = np.cumprod(self.alpha)

    @staticmethod
    def _features(x_t: np.ndarray, t_norm: np.ndarray, cond: np.ndarray, step: np.ndarray) -> np.ndarray:
        x0 = x_t[:, [0]]
        x1 = x_t[:, [1]]
        c0 = cond[:, [0]]
        c1 = cond[:, [1]]

        return np.concatenate(
            [
                x_t,
                cond,
                t_norm,
                step,
                x_t * x_t,
                cond * cond,
                x_t * cond,
                t_norm * x_t,
                step * cond,
            ],
            axis=1,
        )

    def _predict_eps(self, x_t: np.ndarray, t_norm: np.ndarray, cond: np.ndarray, step: np.ndarray) -> np.ndarray:
        feat = self._features(x_t, t_norm, cond, step)
        return feat @ self.w + self.b

    def fit(self, train_trajs: np.ndarray) -> dict[str, float]:
        curr, step, nxt = trajectory_steps(train_trajs)
        n = curr.shape[0]
        t_max = self.config.diffusion_steps

        losses: list[float] = []
        for _ in range(self.config.train_steps):
            idx = self.rng.integers(0, n, size=self.config.batch_size)
            cond = curr[idx]
            step_b = step[idx]
            x1 = nxt[idx]

            t_idx = self.rng.integers(1, t_max + 1, size=self.config.batch_size)
            t_norm = (t_idx / t_max).reshape(-1, 1)

            a_bar = self.alpha_bar[t_idx].reshape(-1, 1)
            eps = self.rng.normal(0.0, 1.0, size=x1.shape)
            x_t = np.sqrt(a_bar) * x1 + np.sqrt(1.0 - a_bar) * eps

            feat = self._features(x_t, t_norm, cond, step_b)
            eps_pred = feat @ self.w + self.b
            err = eps_pred - eps

            loss = float(np.mean(err * err))
            losses.append(loss)

            grad = 2.0 * err / self.config.batch_size
            grad_w = feat.T @ grad
            grad_b = grad.sum(axis=0)

            self.w = self.opt.step("w", self.w, grad_w)
            self.b = self.opt.step("b", self.b, grad_b)

        return {"loss": float(np.mean(losses[-200:]))}

    def sample_next(self, cond: np.ndarray, step: float) -> np.ndarray:
        x = self.rng.normal(0.0, 1.0, size=(1, 2))
        cond = cond.reshape(1, 2)
        step_arr = np.array([[step]], dtype=np.float64)

        for t in range(self.config.diffusion_steps, 0, -1):
            t_norm = np.array([[t / self.config.diffusion_steps]], dtype=np.float64)
            eps_pred = self._predict_eps(x, t_norm, cond, step_arr)

            alpha_t = self.alpha[t]
            alpha_bar_t = self.alpha_bar[t]
            beta_t = self.beta[t]

            mean = (1.0 / np.sqrt(alpha_t)) * (
                x - ((1.0 - alpha_t) / np.sqrt(1.0 - alpha_bar_t)) * eps_pred
            )

            if t > 1:
                noise = self.rng.normal(0.0, 1.0, size=x.shape)
                x = mean + np.sqrt(beta_t) * noise
            else:
                x = mean

        return x[0]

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


def train_ddpm(train_trajs: np.ndarray, seed: int = 0, config: DDPMConfig | None = None) -> tuple[DDPMTrajectoryPredictor, dict[str, float]]:
    model = DDPMTrajectoryPredictor(seed=seed, config=config)
    logs = model.fit(train_trajs)
    return model, logs
