from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from common import constant_acceleration_future_deltas, history_features_from_prefix, trajectory_steps


@dataclass
class DDPMConfig:
    diffusion_steps: int = 24
    train_steps: int = 12000
    batch_size: int = 256
    pred_steps: int = 1
    lr: float = 1.5e-4
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    hidden_dim: int = 256
    deterministic_sampling: bool = True
    loss_decay: float = 0.85
    clip_scale: float = 1.2
    sample_from_zero: bool = True
    fourier_features: int = 4
    history_len: int = 6
    device: str = "cpu"


class DDPMTrajectoryPredictor:
    """PyTorch DDPM for autoregressive 2D trajectory prediction."""

    def __init__(self, seed: int = 0, config: DDPMConfig | None = None):
        self.config = config or DDPMConfig()
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.out_dim = 2 * self.config.pred_steps
        scalar_feat_dim = 1 + 2 * self.config.fourier_features
        history_feat_dim = 4 * self.config.history_len + self.config.history_len
        self.in_dim = self.out_dim + 2 + 2 + history_feat_dim + scalar_feat_dim + scalar_feat_dim

        self.device = self._resolve_device(self.config.device)
        self.model = nn.Sequential(
            nn.Linear(self.in_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.out_dim),
        ).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)

        self.curr_mean = np.zeros((1, 2), dtype=np.float32)
        self.curr_std = np.ones((1, 2), dtype=np.float32)
        self.prev_mean = np.zeros((1, 2), dtype=np.float32)
        self.prev_std = np.ones((1, 2), dtype=np.float32)
        self.history_pos_mean = np.zeros((1, 2 * self.config.history_len), dtype=np.float32)
        self.history_pos_std = np.ones((1, 2 * self.config.history_len), dtype=np.float32)
        self.history_delta_mean = np.zeros((1, 2 * self.config.history_len), dtype=np.float32)
        self.history_delta_std = np.ones((1, 2 * self.config.history_len), dtype=np.float32)
        self.delta_mean = np.zeros((1, self.out_dim), dtype=np.float32)
        self.delta_std = np.ones((1, self.out_dim), dtype=np.float32)
        self.max_step_norm = 10.0

        weights = np.array(
            [self.config.loss_decay ** i for i in range(self.config.pred_steps)],
            dtype=np.float32,
        )
        weights = weights / np.sum(weights)
        self.loss_weights = torch.from_numpy(np.repeat(weights, 2)).to(self.device).view(1, -1)

        t = self.config.diffusion_steps
        betas = torch.linspace(self.config.beta_start, self.config.beta_end, t, dtype=torch.float32, device=self.device)
        self.beta = torch.cat([torch.zeros(1, dtype=torch.float32, device=self.device), betas], dim=0)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def checkpoint_payload(self) -> dict[str, object]:
        state_dict = {
            name: tensor.detach().cpu()
            for name, tensor in self.model.state_dict().items()
        }
        return {
            "config": asdict(self.config),
            "state_dict": state_dict,
            "curr_mean": self.curr_mean,
            "curr_std": self.curr_std,
            "prev_mean": self.prev_mean,
            "prev_std": self.prev_std,
            "history_pos_mean": self.history_pos_mean,
            "history_pos_std": self.history_pos_std,
            "history_delta_mean": self.history_delta_mean,
            "history_delta_std": self.history_delta_std,
            "delta_mean": self.delta_mean,
            "delta_std": self.delta_std,
            "max_step_norm": self.max_step_norm,
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_payload(), ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | None = None,
    ) -> DDPMTrajectoryPredictor:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
        config_dict = dict(checkpoint["config"])
        if device is not None:
            config_dict["device"] = device

        model = cls(seed=0, config=DDPMConfig(**config_dict))
        model.model.load_state_dict(checkpoint["state_dict"])
        model.curr_mean = np.asarray(checkpoint["curr_mean"], dtype=np.float32)
        model.curr_std = np.asarray(checkpoint["curr_std"], dtype=np.float32)
        model.prev_mean = np.asarray(checkpoint["prev_mean"], dtype=np.float32)
        model.prev_std = np.asarray(checkpoint["prev_std"], dtype=np.float32)
        model.history_pos_mean = np.asarray(checkpoint["history_pos_mean"], dtype=np.float32)
        model.history_pos_std = np.asarray(checkpoint["history_pos_std"], dtype=np.float32)
        model.history_delta_mean = np.asarray(checkpoint["history_delta_mean"], dtype=np.float32)
        model.history_delta_std = np.asarray(checkpoint["history_delta_std"], dtype=np.float32)
        model.delta_mean = np.asarray(checkpoint["delta_mean"], dtype=np.float32)
        model.delta_std = np.asarray(checkpoint["delta_std"], dtype=np.float32)
        model.max_step_norm = float(checkpoint["max_step_norm"])
        model.model.eval()
        return model

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @staticmethod
    def _scalar_features(x: torch.Tensor, num_freqs: int) -> torch.Tensor:
        features = [x]
        for i in range(num_freqs):
            freq = (2.0 ** i) * math.pi
            features.append(torch.sin(freq * x))
            features.append(torch.cos(freq * x))
        return torch.cat(features, dim=1)

    def _time_step_features(self, t_norm: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        t_feat = self._scalar_features(t_norm, self.config.fourier_features)
        step_feat = self._scalar_features(step, self.config.fourier_features)
        return torch.cat([t_feat, step_feat], dim=1)

    @staticmethod
    def _safe_std(x: np.ndarray) -> np.ndarray:
        return np.maximum(x.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    @staticmethod
    def _norm(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return ((x - mean) / std).astype(np.float32)

    @staticmethod
    def _denorm(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return (x * std + mean).astype(np.float32)

    def _features(
        self,
        x_t: torch.Tensor,
        t_norm: torch.Tensor,
        curr: torch.Tensor,
        prev_delta: torch.Tensor,
        history_pos: torch.Tensor,
        history_delta: torch.Tensor,
        history_mask: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        time_features = self._time_step_features(t_norm, step)
        return torch.cat(
            [x_t, curr, prev_delta, history_pos, history_delta, history_mask, time_features],
            dim=1,
        )

    def _predict_eps(
        self,
        x_t: torch.Tensor,
        t_norm: torch.Tensor,
        curr: torch.Tensor,
        prev_delta: torch.Tensor,
        history_pos: torch.Tensor,
        history_delta: torch.Tensor,
        history_mask: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        feat = self._features(
            x_t,
            t_norm,
            curr,
            prev_delta,
            history_pos,
            history_delta,
            history_mask,
            step,
        )
        return self.model(feat)

    def fit(self, train_trajs: np.ndarray) -> dict[str, float]:
        (
            curr,
            prev_delta,
            step,
            history_pos,
            history_delta,
            history_mask,
            base_future_delta,
            next_delta,
        ) = trajectory_steps(
            train_trajs,
            pred_steps=self.config.pred_steps,
            history_len=self.config.history_len,
        )
        target_delta = next_delta - base_future_delta

        self.curr_mean = curr.mean(axis=0, keepdims=True).astype(np.float32)
        self.curr_std = self._safe_std(curr)
        self.prev_mean = prev_delta.mean(axis=0, keepdims=True).astype(np.float32)
        self.prev_std = self._safe_std(prev_delta)
        self.history_pos_mean = history_pos.mean(axis=0, keepdims=True).astype(np.float32)
        self.history_pos_std = self._safe_std(history_pos)
        self.history_delta_mean = history_delta.mean(axis=0, keepdims=True).astype(np.float32)
        self.history_delta_std = self._safe_std(history_delta)
        self.delta_mean = target_delta.mean(axis=0, keepdims=True).astype(np.float32)
        self.delta_std = self._safe_std(target_delta)
        step1_norm = np.linalg.norm(next_delta[:, :2], axis=1)
        self.max_step_norm = float(np.percentile(step1_norm, 99.5) * self.config.clip_scale + 1e-6)

        curr_n = torch.from_numpy(self._norm(curr, self.curr_mean, self.curr_std)).to(self.device)
        prev_n = torch.from_numpy(self._norm(prev_delta, self.prev_mean, self.prev_std)).to(self.device)
        history_pos_n = torch.from_numpy(self._norm(history_pos, self.history_pos_mean, self.history_pos_std)).to(self.device)
        history_delta_n = torch.from_numpy(self._norm(history_delta, self.history_delta_mean, self.history_delta_std)).to(self.device)
        history_mask_t = torch.from_numpy(history_mask.astype(np.float32)).to(self.device)
        delta_n = torch.from_numpy(self._norm(target_delta, self.delta_mean, self.delta_std)).to(self.device)
        step_t = torch.from_numpy(step.astype(np.float32)).to(self.device)

        n = curr_n.shape[0]
        t_max = self.config.diffusion_steps

        losses: list[float] = []
        self.model.train()
        for _ in range(self.config.train_steps):
            idx = torch.randint(0, n, (self.config.batch_size,), device=self.device)
            curr_b = curr_n[idx]
            prev_b = prev_n[idx]
            history_pos_b = history_pos_n[idx]
            history_delta_b = history_delta_n[idx]
            history_mask_b = history_mask_t[idx]
            step_b = step_t[idx]
            x1 = delta_n[idx]

            t_idx = torch.randint(1, t_max + 1, (self.config.batch_size,), device=self.device)
            t_norm = t_idx.float().unsqueeze(1) / float(t_max)

            a_bar = self.alpha_bar[t_idx].unsqueeze(1)
            eps = torch.randn_like(x1)
            x_t = torch.sqrt(a_bar) * x1 + torch.sqrt(1.0 - a_bar) * eps

            eps_pred = self._predict_eps(
                x_t,
                t_norm,
                curr_b,
                prev_b,
                history_pos_b,
                history_delta_b,
                history_mask_b,
                step_b,
            )
            loss = torch.mean((eps_pred - eps) ** 2 * self.loss_weights)

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            losses.append(float(loss.item()))

        return {"loss": float(np.mean(losses[-200:]))}

    def sample_delta(
        self,
        curr: np.ndarray,
        prev_delta: np.ndarray,
        history_pos: np.ndarray,
        history_delta: np.ndarray,
        history_mask: np.ndarray,
        base_future_delta: np.ndarray,
        step: float,
    ) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            curr_n = self._norm(curr.reshape(1, 2), self.curr_mean, self.curr_std)
            prev_n = self._norm(prev_delta.reshape(1, 2), self.prev_mean, self.prev_std)
            history_pos_n = self._norm(history_pos.reshape(1, -1), self.history_pos_mean, self.history_pos_std)
            history_delta_n = self._norm(
                history_delta.reshape(1, -1),
                self.history_delta_mean,
                self.history_delta_std,
            )

            curr_t = torch.from_numpy(curr_n).to(self.device)
            prev_t = torch.from_numpy(prev_n).to(self.device)
            history_pos_t = torch.from_numpy(history_pos_n).to(self.device)
            history_delta_t = torch.from_numpy(history_delta_n).to(self.device)
            history_mask_t = torch.from_numpy(history_mask.reshape(1, -1).astype(np.float32)).to(self.device)
            step_t = torch.tensor([[step]], dtype=torch.float32, device=self.device)
            if self.config.sample_from_zero:
                x = torch.zeros((1, self.out_dim), dtype=torch.float32, device=self.device)
            else:
                x = torch.randn((1, self.out_dim), dtype=torch.float32, device=self.device)

            t_max = self.config.diffusion_steps
            for t in range(t_max, 0, -1):
                t_norm = torch.tensor([[t / t_max]], dtype=torch.float32, device=self.device)
                eps_pred = self._predict_eps(
                    x,
                    t_norm,
                    curr_t,
                    prev_t,
                    history_pos_t,
                    history_delta_t,
                    history_mask_t,
                    step_t,
                )

                alpha_t = self.alpha[t]
                alpha_bar_t = self.alpha_bar[t]

                mean = (1.0 / torch.sqrt(alpha_t)) * (
                    x - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred
                )

                if t > 1 and not self.config.deterministic_sampling:
                    x = mean + torch.sqrt(self.beta[t]) * torch.randn_like(x)
                else:
                    x = mean

            residual = x.detach().cpu().numpy().astype(np.float32)
            residual = self._denorm(residual, self.delta_mean, self.delta_std)
            delta = residual + base_future_delta.reshape(1, -1).astype(np.float32)
            delta_seq = delta.reshape(1, self.config.pred_steps, 2)
            step_delta = delta_seq[0, 0]
            norm = float(np.linalg.norm(step_delta))
            if norm > self.max_step_norm:
                step_delta = step_delta * (self.max_step_norm / (norm + 1e-8))
            return step_delta

    def rollout(self, trajectories: np.ndarray, teacher_forcing: bool = True) -> np.ndarray:
        n, horizon, _ = trajectories.shape
        step_den = max(horizon - self.config.pred_steps - 1, 1)

        pred = np.zeros_like(trajectories)
        pred[:, 0, :] = trajectories[:, 0, :]

        for i in range(n):
            for s in range(horizon - 1):
                step = min(s / step_den, 1.0)
                prefix = trajectories[i, : s + 1, :] if teacher_forcing else pred[i, : s + 1, :]
                history_pos, history_delta, history_mask = history_features_from_prefix(
                    prefix,
                    history_len=self.config.history_len,
                )
                curr = prefix[-1]
                prev_delta = np.zeros(2, dtype=np.float32)
                if prefix.shape[0] > 1:
                    prev_delta = (prefix[-1] - prefix[-2]).astype(np.float32)
                base_future_delta = constant_acceleration_future_deltas(prefix, pred_steps=self.config.pred_steps)
                delta = self.sample_delta(
                    curr,
                    prev_delta,
                    history_pos[0],
                    history_delta[0],
                    history_mask[0],
                    base_future_delta.reshape(-1),
                    step,
                )
                pred[i, s + 1, :] = curr + delta

        return pred


def train_ddpm(
    train_trajs: np.ndarray,
    seed: int = 0,
    config: DDPMConfig | None = None,
) -> tuple[DDPMTrajectoryPredictor, dict[str, float]]:
    model = DDPMTrajectoryPredictor(seed=seed, config=config)
    logs = model.fit(train_trajs)
    return model, logs
