from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from common import trajectory_steps


@dataclass
class DDPMConfig:
    diffusion_steps: int = 32
    train_steps: int = 5000
    batch_size: int = 256
    lr: float = 1e-3
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    hidden_dim: int = 128
    deterministic_sampling: bool = True
    device: str = "cpu"


class DDPMTrajectoryPredictor:
    """PyTorch DDPM for autoregressive 2D trajectory prediction."""

    def __init__(self, seed: int = 0, config: DDPMConfig | None = None):
        self.config = config or DDPMConfig()
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.device = self._resolve_device(self.config.device)
        self.model = nn.Sequential(
            nn.Linear(8, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, 2),
        ).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)

        self.curr_mean = np.zeros((1, 2), dtype=np.float32)
        self.curr_std = np.ones((1, 2), dtype=np.float32)
        self.prev_mean = np.zeros((1, 2), dtype=np.float32)
        self.prev_std = np.ones((1, 2), dtype=np.float32)
        self.delta_mean = np.zeros((1, 2), dtype=np.float32)
        self.delta_std = np.ones((1, 2), dtype=np.float32)

        t = self.config.diffusion_steps
        betas = torch.linspace(self.config.beta_start, self.config.beta_end, t, dtype=torch.float32, device=self.device)
        self.beta = torch.cat([torch.zeros(1, dtype=torch.float32, device=self.device), betas], dim=0)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @staticmethod
    def _safe_std(x: np.ndarray) -> np.ndarray:
        return np.maximum(x.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    @staticmethod
    def _norm(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return ((x - mean) / std).astype(np.float32)

    @staticmethod
    def _denorm(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return (x * std + mean).astype(np.float32)

    @staticmethod
    def _features(
        x_t: torch.Tensor,
        t_norm: torch.Tensor,
        curr: torch.Tensor,
        prev_delta: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([x_t, curr, prev_delta, t_norm, step], dim=1)

    def _predict_eps(
        self,
        x_t: torch.Tensor,
        t_norm: torch.Tensor,
        curr: torch.Tensor,
        prev_delta: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        feat = self._features(x_t, t_norm, curr, prev_delta, step)
        return self.model(feat)

    def fit(self, train_trajs: np.ndarray) -> dict[str, float]:
        curr, prev_delta, step, next_delta = trajectory_steps(train_trajs)

        self.curr_mean = curr.mean(axis=0, keepdims=True).astype(np.float32)
        self.curr_std = self._safe_std(curr)
        self.prev_mean = prev_delta.mean(axis=0, keepdims=True).astype(np.float32)
        self.prev_std = self._safe_std(prev_delta)
        self.delta_mean = next_delta.mean(axis=0, keepdims=True).astype(np.float32)
        self.delta_std = self._safe_std(next_delta)

        curr_n = torch.from_numpy(self._norm(curr, self.curr_mean, self.curr_std)).to(self.device)
        prev_n = torch.from_numpy(self._norm(prev_delta, self.prev_mean, self.prev_std)).to(self.device)
        delta_n = torch.from_numpy(self._norm(next_delta, self.delta_mean, self.delta_std)).to(self.device)
        step_t = torch.from_numpy(step.astype(np.float32)).to(self.device)

        n = curr_n.shape[0]
        t_max = self.config.diffusion_steps

        losses: list[float] = []
        self.model.train()
        for _ in range(self.config.train_steps):
            idx = torch.randint(0, n, (self.config.batch_size,), device=self.device)
            curr_b = curr_n[idx]
            prev_b = prev_n[idx]
            step_b = step_t[idx]
            x1 = delta_n[idx]

            t_idx = torch.randint(1, t_max + 1, (self.config.batch_size,), device=self.device)
            t_norm = t_idx.float().unsqueeze(1) / float(t_max)

            a_bar = self.alpha_bar[t_idx].unsqueeze(1)
            eps = torch.randn_like(x1)
            x_t = torch.sqrt(a_bar) * x1 + torch.sqrt(1.0 - a_bar) * eps

            eps_pred = self._predict_eps(x_t, t_norm, curr_b, prev_b, step_b)
            loss = F.mse_loss(eps_pred, eps)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            losses.append(float(loss.item()))

        return {"loss": float(np.mean(losses[-200:]))}

    def sample_delta(self, curr: np.ndarray, prev_delta: np.ndarray, step: float) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            curr_n = self._norm(curr.reshape(1, 2), self.curr_mean, self.curr_std)
            prev_n = self._norm(prev_delta.reshape(1, 2), self.prev_mean, self.prev_std)

            curr_t = torch.from_numpy(curr_n).to(self.device)
            prev_t = torch.from_numpy(prev_n).to(self.device)
            step_t = torch.tensor([[step]], dtype=torch.float32, device=self.device)
            x = torch.randn((1, 2), dtype=torch.float32, device=self.device)

            t_max = self.config.diffusion_steps
            for t in range(t_max, 0, -1):
                t_norm = torch.tensor([[t / t_max]], dtype=torch.float32, device=self.device)
                eps_pred = self._predict_eps(x, t_norm, curr_t, prev_t, step_t)

                alpha_t = self.alpha[t]
                alpha_bar_t = self.alpha_bar[t]

                mean = (1.0 / torch.sqrt(alpha_t)) * (
                    x - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred
                )

                if t > 1 and not self.config.deterministic_sampling:
                    x = mean + torch.sqrt(self.beta[t]) * torch.randn_like(x)
                else:
                    x = mean

            delta = x.detach().cpu().numpy().astype(np.float32)
            delta = self._denorm(delta, self.delta_mean, self.delta_std)
            return delta[0]

    def rollout(self, trajectories: np.ndarray) -> np.ndarray:
        n, horizon, _ = trajectories.shape
        step_den = max(horizon - 2, 1)

        pred = np.zeros_like(trajectories)
        pred[:, 0, :] = trajectories[:, 0, :]

        for i in range(n):
            prev_delta = np.zeros(2, dtype=np.float32)
            for s in range(horizon - 1):
                step = s / step_den
                delta = self.sample_delta(pred[i, s, :], prev_delta, step)
                pred[i, s + 1, :] = pred[i, s, :] + delta
                prev_delta = delta

        return pred


def train_ddpm(
    train_trajs: np.ndarray,
    seed: int = 0,
    config: DDPMConfig | None = None,
) -> tuple[DDPMTrajectoryPredictor, dict[str, float]]:
    model = DDPMTrajectoryPredictor(seed=seed, config=config)
    logs = model.fit(train_trajs)
    return model, logs
