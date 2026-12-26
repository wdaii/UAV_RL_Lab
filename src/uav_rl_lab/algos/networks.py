"""Neural network architectures, observation normalizer, and unified policy loader.

CleanRL-style, okunabilir PyTorch mimarileri:
- RunningMeanStd: Welford/Chan algoritması ile çevrimiçi gözlem normalizasyonu.
- MLPActorCritic: Standart Tanh MLP ve Residual + LayerNorm + SiLU Actor-Critic (PPO).
- GRUActorCritic: Kısmi gözlemlenebilirlik / sensör gecikmesi / rüzgar hafızası için GRU Actor-Critic.
- SquashedGaussianActor & TwinQCritic: SAC için Tanh-sıkıştırılmış Gaussian politika ve ikiz Q-ağı.
- DeterministicActor: TD3 için deterministik aktör.
- SwarmActor & CentralizedCritic: Parametre paylaşımlı sürü aktörü (transfer destekli) ve CTDE eleştirmeni.
- LoadedPolicy & load_policy: Tüm kaydedilmiş kontrol noktalarını tek tip arayüzle yükler.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, else CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def layer_init(
    layer: nn.Linear,
    std: float = float(np.sqrt(2.0)),
    bias_const: float = 0.0,
) -> nn.Linear:
    """Orthogonal weight initialization (PPO/CleanRL standard for stable gradients)."""
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for exact checkpoint resumption."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore RNG states previously captured with `capture_rng_state`."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_state = state["torch"]
        if not isinstance(torch_state, torch.ByteTensor):
            torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)
        torch.set_rng_state(torch_state.cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [
                s.cpu() if isinstance(s, torch.Tensor) else torch.as_tensor(s, dtype=torch.uint8)
                for s in state["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


class RunningMeanStd:
    """Online mean/variance tracker using Chan's parallel Welford algorithm.

    RL gözlem normalizasyonu:
        x_norm = clip((x - mu) / sqrt(sigma^2 + eps), -clip, +clip)
    """

    def __init__(self, shape: tuple[int, ...] | int, epsilon: float = 1e-4) -> None:
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        """Update running statistics from a single sample or batch of samples."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.shape):
            arr = np.expand_dims(arr, axis=0)
        elif arr.ndim > len(self.shape) + 1:
            arr = arr.reshape((-1,) + self.shape)
        if arr.shape[0] == 0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-8)
        self.count = float(tot_count)

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        """Normalize array with current running stats and clip outliers."""
        arr = np.asarray(x, dtype=np.float64)
        normed = (arr - self.mean) / np.sqrt(self.var + 1e-8)
        normed = np.clip(normed, -clip, clip)
        return normed.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        """Serialize tracker state for checkpointing."""
        return {
            "shape": list(self.shape),
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        """Restore tracker state from checkpoint dictionary."""
        self.shape = tuple(int(s) for s in d.get("shape", self.shape))
        self.mean = np.asarray(d["mean"], dtype=np.float64).reshape(self.shape).copy()
        self.var = np.asarray(d["var"], dtype=np.float64).reshape(self.shape).copy()
        self.count = float(d["count"])


class ResidualLayerNormBlock(nn.Module):
    """Residual block with LayerNorm and SiLU for deeper, smoother RL value/policy heads."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            layer_init(nn.Linear(dim, dim)),
            nn.LayerNorm(dim),
            nn.SiLU(),
            layer_init(nn.Linear(dim, dim), std=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MLPActorCritic(nn.Module):
    """Continuous-control PPO Actor-Critic supporting standard MLP or Residual+LayerNorm MLP.

    Politika dağılımı: pi(a|s) = Normal(mu_theta(s), diag(exp(log_std)^2)).
    `residual=False`: Klasik CleanRL 2 katmanlı Tanh MLP.
    `residual=True`: Giriş projeksiyonu + LayerNorm + Residual SiLU bloğu (yüksek stabilite).
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.5

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.residual = residual

        if residual:
            self.critic_backbone = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                ResidualLayerNormBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.critic_head = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

            self.actor_backbone = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                ResidualLayerNormBlock(hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)
        else:
            self.critic_backbone = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
            )
            self.critic_head = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

            self.actor_backbone = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
            )
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)

        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def _actor_mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_head(self.actor_backbone(x))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate state value V(s) with shape (B,)."""
        return self.critic_head(self.critic_backbone(x)).squeeze(-1)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or evaluate) actions and compute log_prob, entropy, and V(s)."""
        action_mean = self._actor_mean(x)
        log_std = torch.clamp(self.actor_logstd, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(log_std).expand_as(action_mean)
        dist = Normal(action_mean, action_std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(x)
        return action, log_prob, entropy, value

    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Return deterministic mean action mu(s)."""
        return self._actor_mean(x)


def _run_gru_with_dones(
    gru: nn.GRU,
    encoded: torch.Tensor,
    gru_state: torch.Tensor | None,
    done: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run GRU over either a single step (B, H) or sequence (T, B, H) with episode reset masks.

    `done[t, b] == 1.0` bölüm sıfırlamasının t adımından hemen önce gerçekleştiğini belirtir;
    bu nedenle gizli durum h_{t-1} o adım için sıfırlanır ve bölümler arası bilgi sızıntısı engellenir.
    """
    is_single_step = encoded.ndim == 2
    if is_single_step:
        encoded_seq = encoded.unsqueeze(0)  # (1, B, H)
        done_seq = done.unsqueeze(0) if done is not None else None
    else:
        encoded_seq = encoded  # (T, B, H)
        done_seq = done

    encoded_seq = encoded_seq.contiguous()
    seq_len, batch_size, _ = encoded_seq.shape
    if gru_state is None:
        h = torch.zeros(1, batch_size, gru.hidden_size, device=encoded_seq.device, dtype=encoded_seq.dtype)
    else:
        h = gru_state.to(device=encoded_seq.device, dtype=encoded_seq.dtype).contiguous()

    if done_seq is None or not bool(torch.any(done_seq > 0.5)):
        out_seq, next_h = gru(encoded_seq, h)
    else:
        outputs = []
        done_float = done_seq.to(device=encoded_seq.device, dtype=encoded_seq.dtype)
        for t in range(seq_len):
            mask = (1.0 - done_float[t]).view(1, batch_size, 1)
            h = (h * mask).contiguous()
            out_t, h = gru(encoded_seq[t : t + 1], h)
            outputs.append(out_t)
        out_seq = torch.cat(outputs, dim=0)
        next_h = h

    if is_single_step:
        return out_seq.squeeze(0), next_h
    return out_seq, next_h


class GRUActorCritic(nn.Module):
    """Recurrent GRU Actor-Critic for wind estimation, sensor delay, and partial observability.

    Mimari: LayerNorm giriş kodlayıcı -> nn.GRU -> ayrı aktör & eleştirmen başlıkları.
    Hem adım-adım çıkarım `(B, obs_dim)` hem de episode done maskeli dizi güncellemesi `(T, B, obs_dim)` destekler.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.5

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        gru_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.gru_hidden = gru_hidden

        self.encoder = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, gru_hidden)),
            nn.LayerNorm(gru_hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(gru_hidden, gru_hidden, batch_first=False)
        for name, param in self.gru.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        head_dim = max(64, hidden_dim // 2)
        self.actor_head = nn.Sequential(
            nn.LayerNorm(gru_hidden),
            layer_init(nn.Linear(gru_hidden, head_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(head_dim, act_dim), std=0.01),
        )
        self.critic_head = nn.Sequential(
            nn.LayerNorm(gru_hidden),
            layer_init(nn.Linear(gru_hidden, head_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(head_dim, 1), std=1.0),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Create zero-initialized GRU hidden state of shape (1, batch_size, gru_hidden)."""
        return torch.zeros(1, batch_size, self.gru_hidden, device=device)

    def get_states(
        self,
        x: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observations through MLP encoder + GRU with episode done masking."""
        encoded = self.encoder(x)
        return _run_gru_with_dones(self.gru, encoded, gru_state, done)

    def get_value(
        self,
        x: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (value, next_gru_state); value has shape (B,) or (T, B)."""
        hidden, next_state = self.get_states(x, gru_state, done)
        value = self.critic_head(hidden).squeeze(-1)
        return value, next_state

    def get_action_and_value(
        self,
        x: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, entropy, value, next_gru_state)."""
        hidden, next_state = self.get_states(x, gru_state, done)
        action_mean = self.actor_head(hidden)
        log_std = torch.clamp(self.actor_logstd, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(log_std).expand_as(action_mean)
        dist = Normal(action_mean, action_std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(hidden).squeeze(-1)
        return action, log_prob, entropy, value, next_state

    def act_deterministic(
        self,
        x: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic (action_mean, next_gru_state)."""
        hidden, next_state = self.get_states(x, gru_state, done)
        return self.actor_head(hidden), next_state


class SquashedGaussianActor(nn.Module):
    """SAC Squashed Gaussian policy with tanh-Jacobian log-probability correction.

    Matematik:
        u ~ Normal(mu(s), sigma(s)),  a = tanh(u) in (-1, 1)
        log pi(a|s) = log N(u; mu, sigma) - sum_i log(1 - tanh(u_i)^2 + eps)
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.backbone = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
        )
        self.fc_mean = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)
        self.fc_logstd = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mean = self.fc_mean(h)
        raw_log_std = self.fc_logstd(h)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (
            torch.tanh(raw_log_std) + 1.0
        )
        return mean, log_std

    def get_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample reparameterized squashed action; returns (action, log_prob, mean_action)."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        x_t = dist.rsample()
        y_t = torch.tanh(x_t)
        log_prob = dist.log_prob(x_t) - torch.log((1.0 - y_t.pow(2)).clamp(min=1e-6))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return y_t, log_prob, mean_action

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Return deterministic squashed mean action tanh(mu(s))."""
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


class TwinQCritic(nn.Module):
    """Clipped Double-Q critic (Q1, Q2) shared by SAC and TD3 to curb overestimation bias."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.q1 = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )
        self.q2 = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def q1_forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([obs, action], dim=-1)
        return self.q1(sa)


class DeterministicActor(nn.Module):
    """TD3 deterministic policy mapping s -> tanh(f_theta(s)) in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs)


class SwarmActor(nn.Module):
    """Parameter-shared decentralized actor for IPPO and MAPPO with optional GRU and transfer learning.

    Tüm sürü İHA'ları aynı politika ağırlıklarını paylaşır (agent one-hot ile kimlik ayrımı yapılır).
    `load_transfer_weights()` tek-İHA PPO kontrol noktasından uyumlu gizli katmanları ve
    ortak kinematik + 26-ışınlı LiDAR giriş sütunlarını güvenli biçimde aktarır.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.5

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        use_gru: bool = False,
        gru_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.use_gru = use_gru
        self.gru_hidden = gru_hidden

        self.fc_in = layer_init(nn.Linear(obs_dim, hidden_dim))
        self.ln_in = nn.LayerNorm(hidden_dim)
        self.fc_hidden = layer_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln_hidden = nn.LayerNorm(hidden_dim)
        self.act_fn = nn.SiLU()

        if use_gru:
            self.gru: nn.GRU | None = nn.GRU(hidden_dim, gru_hidden, batch_first=False)
            for name, param in self.gru.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
            self.ln_head = nn.LayerNorm(gru_hidden)
            self.actor_head = layer_init(nn.Linear(gru_hidden, act_dim), std=0.01)
        else:
            self.gru = None
            self.ln_head = nn.Identity()
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)

        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor | None:
        """Create zero-initialized GRU state when `use_gru=True`, else None."""
        if not self.use_gru:
            return None
        return torch.zeros(1, batch_size, self.gru_hidden, device=device)

    def _encode(
        self,
        obs: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.act_fn(self.ln_in(self.fc_in(obs)))
        h = self.act_fn(self.ln_hidden(self.fc_hidden(h)))
        if self.use_gru and self.gru is not None:
            h, next_state = _run_gru_with_dones(self.gru, h, gru_state, done)
            h = self.ln_head(h)
            return h, next_state
        return h, None

    def get_action(
        self,
        obs: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Sample/evaluate actions; returns (action, log_prob, entropy, next_gru_state)."""
        h, next_state = self._encode(obs, gru_state, done)
        action_mean = self.actor_head(h)
        log_std = torch.clamp(self.actor_logstd, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(log_std).expand_as(action_mean)
        dist = Normal(action_mean, action_std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, next_state

    def act_deterministic(
        self,
        obs: torch.Tensor,
        gru_state: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return deterministic mean action and updated GRU state."""
        h, next_state = self._encode(obs, gru_state, done)
        return self.actor_head(h), next_state

    def load_transfer_weights(self, single_ckpt_path: str | Path) -> int:
        """Safely transfer compatible layers from a Single-UAV (or Swarm) checkpoint.

        Desteklenen aktarım stratejileri:
        1. Aynı isim + aynı boyutlu parametrelerin doğrudan kopyalanması.
        2. Tek-İHA PPO -> Sürü kısmi giriş aktarımı:
           - Ortak kinematik sütunları `[0:14]` (pos, vel, sin/cos yaw, tilt, last_action)
           - Ortak 26-ışınlı LiDAR sütunları: Single `[last_frame + 24 : last_frame + 50]` -> Swarm `[18:44]`
        3. Uyumlu boyutlu gizli katman (`hidden_dim x hidden_dim`), çıktı başlığı ve `actor_logstd` aktarımı.

        Returns:
            int: Başarıyla aktarılan (tam veya kısmi) parametre tensörü sayısı.
        """
        ckpt = torch.load(Path(single_ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            return 0

        src_sd: dict[str, torch.Tensor] | None = None
        for key in ("actor_state_dict", "model_state_dict", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                src_sd = ckpt[key]
                break
        if src_sd is None:
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                src_sd = ckpt
            else:
                return 0

        dst_sd = self.state_dict()
        transferred = 0
        matched_dst: set[str] = set()

        with torch.no_grad():
            # 1) Direct exact-name and exact-shape matches (e.g. SwarmActor -> SwarmActor, actor_logstd, gru)
            for name, dst_param in dst_sd.items():
                if name in src_sd and src_sd[name].shape == dst_param.shape:
                    dst_param.copy_(src_sd[name].to(dtype=dst_param.dtype, device=dst_param.device))
                    matched_dst.add(name)
                    transferred += 1

            # 2) Cross-architecture input partial feature transfer (Single-UAV PPO -> SwarmActor)
            if "fc_in.weight" not in matched_dst:
                src_in_w = None
                src_in_b = None
                for w_key, b_key in (
                    ("actor_backbone.0.weight", "actor_backbone.0.bias"),
                    ("encoder.0.weight", "encoder.0.bias"),
                    ("backbone.0.weight", "backbone.0.bias"),
                    ("net.0.weight", "net.0.bias"),
                    ("fc_in.weight", "fc_in.bias"),
                ):
                    if w_key in src_sd and src_sd[w_key].ndim == 2:
                        src_in_w = src_sd[w_key]
                        src_in_b = src_sd.get(b_key)
                        break

                if src_in_w is not None:
                    rows = min(src_in_w.shape[0], self.fc_in.weight.shape[0])
                    src_in_dim = src_in_w.shape[1]
                    dst_in_dim = self.fc_in.weight.shape[1]
                    # Last 50 dims of SingleUAVEnv obs correspond to the latest observation frame
                    if src_in_dim >= 50 and dst_in_dim >= 44:
                        frame_offset = src_in_dim - 50
                        # Kinematics + last_action: [0:14] -> [0:14]
                        self.fc_in.weight[:rows, 0:14].copy_(
                            src_in_w[:rows, frame_offset : frame_offset + 14].to(
                                dtype=self.fc_in.weight.dtype, device=self.fc_in.weight.device
                            )
                        )
                        # 26-ray LiDAR: Single [24:50] -> Swarm [14+n_agents : 14+n_agents+26]
                        # Infer n_agents from standard layout (78 -> 4 agents -> lidar at 18:44)
                        lidar_dst_start = 18 if dst_in_dim == 78 else max(14, min(dst_in_dim - 26, 18))
                        self.fc_in.weight[:rows, lidar_dst_start : lidar_dst_start + 26].copy_(
                            src_in_w[:rows, frame_offset + 24 : frame_offset + 50].to(
                                dtype=self.fc_in.weight.dtype, device=self.fc_in.weight.device
                            )
                        )
                        matched_dst.add("fc_in.weight")
                        transferred += 1
                    elif min(src_in_dim, dst_in_dim) > 0:
                        k = min(src_in_dim, dst_in_dim)
                        self.fc_in.weight[:rows, :k].copy_(
                            src_in_w[:rows, :k].to(
                                dtype=self.fc_in.weight.dtype, device=self.fc_in.weight.device
                            )
                        )
                        matched_dst.add("fc_in.weight")
                        transferred += 1

                    if "fc_in.bias" not in matched_dst and src_in_b is not None and src_in_b.ndim == 1:
                        b_rows = min(src_in_b.shape[0], self.fc_in.bias.shape[0])
                        self.fc_in.bias[:b_rows].copy_(
                            src_in_b[:b_rows].to(
                                dtype=self.fc_in.bias.dtype, device=self.fc_in.bias.device
                            )
                        )
                        matched_dst.add("fc_in.bias")
                        transferred += 1

            # 3) Hidden linear layer transfer (exact or overlapping sub-block)
            if "fc_hidden.weight" not in matched_dst:
                for w_key, b_key in (
                    ("actor_backbone.2.weight", "actor_backbone.2.bias"),
                    ("actor_backbone.1.net.2.weight", "actor_backbone.1.net.2.bias"),
                    ("encoder.3.weight", "encoder.3.bias"),
                    ("backbone.2.weight", "backbone.2.bias"),
                    ("net.2.weight", "net.2.bias"),
                ):
                    if w_key in src_sd and src_sd[w_key].ndim == 2:
                        r = min(src_sd[w_key].shape[0], self.fc_hidden.weight.shape[0])
                        c = min(src_sd[w_key].shape[1], self.fc_hidden.weight.shape[1])
                        self.fc_hidden.weight[:r, :c].copy_(
                            src_sd[w_key][:r, :c].to(
                                dtype=self.fc_hidden.weight.dtype, device=self.fc_hidden.weight.device
                            )
                        )
                        matched_dst.add("fc_hidden.weight")
                        transferred += 1
                        if (
                            "fc_hidden.bias" not in matched_dst
                            and b_key in src_sd
                            and src_sd[b_key].ndim == 1
                        ):
                            br = min(src_sd[b_key].shape[0], self.fc_hidden.bias.shape[0])
                            self.fc_hidden.bias[:br].copy_(
                                src_sd[b_key][:br].to(
                                    dtype=self.fc_hidden.bias.dtype, device=self.fc_hidden.bias.device
                                )
                            )
                            matched_dst.add("fc_hidden.bias")
                            transferred += 1
                        break

            # 4) Output actor head transfer when shapes match
            if "actor_head.weight" not in matched_dst:
                for w_key, b_key in (
                    ("actor_head.weight", "actor_head.bias"),
                    ("actor_head.3.weight", "actor_head.3.bias"),
                    ("fc_mean.weight", "fc_mean.bias"),
                    ("net.4.weight", "net.4.bias"),
                ):
                    if w_key in src_sd and src_sd[w_key].shape == self.actor_head.weight.shape:
                        self.actor_head.weight.copy_(
                            src_sd[w_key].to(
                                dtype=self.actor_head.weight.dtype, device=self.actor_head.weight.device
                            )
                        )
                        matched_dst.add("actor_head.weight")
                        transferred += 1
                        if (
                            "actor_head.bias" not in matched_dst
                            and b_key in src_sd
                            and src_sd[b_key].shape == self.actor_head.bias.shape
                        ):
                            self.actor_head.bias.copy_(
                                src_sd[b_key].to(
                                    dtype=self.actor_head.bias.dtype, device=self.actor_head.bias.device
                                )
                            )
                            matched_dst.add("actor_head.bias")
                            transferred += 1
                        break

        return transferred


class CentralizedCritic(nn.Module):
    """Centralized value function V(s_global) for MAPPO (or local V(o_i) for IPPO)."""

    def __init__(self, state_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class LoadedPolicy:
    """Uniform inference wrapper for any checkpoint saved by PPO/GRU-PPO/SAC/TD3/IPPO/MAPPO.

    Tek tip çıkarım protokolü:
    - `reset_state(n_envs=1)`: GRU gizli durumlarını bölüm başında sıfırlar.
    - `act(obs, deterministic=True)`: Tek-İHA ortamı için `[-1, 1]` aralığında float32 aksiyon döndürür.
    - `act_swarm(obs_dict, deterministic=True)`: Sürü ortamı için `{agent_id: action}` sözlüğü döndürür.
    """

    def __init__(
        self,
        algo: str,
        model: nn.Module,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        obs_rms: RunningMeanStd | None = None,
        is_recurrent: bool = False,
        is_swarm: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.algo = algo
        self.model = model.to(device)
        self.model.eval()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device
        self.obs_rms = obs_rms
        self.is_recurrent = is_recurrent
        self.is_swarm = is_swarm
        self.metadata = metadata or {}

        self._gru_state: torch.Tensor | None = None
        self._swarm_gru_states: dict[str, torch.Tensor | None] = {}

    def reset_state(self, n_envs: int = 1) -> None:
        """Reset recurrent hidden state(s) at episode boundaries."""
        if self.is_recurrent and hasattr(self.model, "initial_state"):
            if self.is_swarm:
                self._swarm_gru_states = {}
                self._gru_state = None
            else:
                self._gru_state = self.model.initial_state(max(1, int(n_envs)), device=self.device)
        else:
            self._gru_state = None
            self._swarm_gru_states = {}

    def _prepare_obs(self, obs: np.ndarray) -> tuple[torch.Tensor, bool]:
        arr = np.asarray(obs, dtype=np.float32)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        if self.obs_rms is not None:
            arr = self.obs_rms.normalize(arr)
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        return tensor, was_1d

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Compute Single-UAV action(s) in [-1, 1] as float32 ndarray."""
        obs_t, was_1d = self._prepare_obs(obs)
        batch_size = obs_t.shape[0]

        if self.algo == "gru_ppo":
            assert isinstance(self.model, GRUActorCritic)
            if self._gru_state is None or self._gru_state.shape[1] != batch_size:
                self._gru_state = self.model.initial_state(batch_size, device=self.device)
            if deterministic:
                act_t, self._gru_state = self.model.act_deterministic(obs_t, self._gru_state)
            else:
                act_t, _, _, _, self._gru_state = self.model.get_action_and_value(obs_t, self._gru_state)
        elif self.algo == "ppo":
            assert isinstance(self.model, MLPActorCritic)
            if deterministic:
                act_t = self.model.act_deterministic(obs_t)
            else:
                act_t, _, _, _ = self.model.get_action_and_value(obs_t)
        elif self.algo == "sac":
            assert isinstance(self.model, SquashedGaussianActor)
            if deterministic:
                act_t = self.model.act_deterministic(obs_t)
            else:
                act_t, _, _ = self.model.get_action(obs_t)
        elif self.algo == "td3":
            assert isinstance(self.model, DeterministicActor)
            act_t = self.model.act_deterministic(obs_t)
        elif self.algo in {"ippo", "mappo"}:
            assert isinstance(self.model, SwarmActor)
            if self.is_recurrent and (self._gru_state is None or self._gru_state.shape[1] != batch_size):
                self._gru_state = self.model.initial_state(batch_size, device=self.device)
            if deterministic:
                act_t, self._gru_state = self.model.act_deterministic(obs_t, self._gru_state)
            else:
                act_t, _, _, self._gru_state = self.model.get_action(obs_t, self._gru_state)
        else:
            raise ValueError(f"Desteklenmeyen algoritma: {self.algo}")

        act_np = np.clip(act_t.cpu().numpy(), -1.0, 1.0).astype(np.float32)
        if was_1d:
            return act_np[0]
        return act_np

    @torch.no_grad()
    def act_swarm(
        self,
        obs_dict: dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> dict[str, np.ndarray]:
        """Compute per-agent swarm actions in [-1, 1] as `{agent_id: float32(act_dim,)}`."""
        if not obs_dict:
            return {}
        assert isinstance(self.model, SwarmActor), (
            f"act_swarm() yalnızca ippo/mappo politikaları için desteklenir (yüklü: {self.algo})."
        )
        actions: dict[str, np.ndarray] = {}
        for agent_id, obs in obs_dict.items():
            obs_t, _ = self._prepare_obs(obs)
            h_prev = self._swarm_gru_states.get(agent_id)
            if self.is_recurrent and h_prev is None:
                h_prev = self.model.initial_state(1, device=self.device)
            if deterministic:
                act_t, h_next = self.model.act_deterministic(obs_t, h_prev)
            else:
                act_t, _, _, h_next = self.model.get_action(obs_t, h_prev)
            if self.is_recurrent:
                self._swarm_gru_states[agent_id] = h_next
            actions[agent_id] = np.clip(act_t[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
        return actions


def load_policy(checkpoint_path: str | Path, device: str = "cpu") -> LoadedPolicy:
    """Auto-load any saved UAV_RL_Lab checkpoint (ppo, gru_ppo, sac, td3, ippo, mappo).

    Kontrol noktasındaki mimari parametreleri ve gözlem normalizatörünü (`obs_rms`) otomatik
    geri yükler ve tek tip `LoadedPolicy` sarmalayıcısı döndürür.
    """
    dev = resolve_device(device)
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "algo" not in ckpt:
        raise ValueError(f"Geçersiz kontrol noktası biçimi: {checkpoint_path}")

    algo = str(ckpt["algo"]).lower()
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["act_dim"])
    hidden_dim = int(ckpt.get("hidden_dim", 256))
    gru_hidden = int(ckpt.get("gru_hidden", 128))
    arch = str(ckpt.get("arch", "mlp"))
    use_gru = bool(ckpt.get("use_gru", algo == "gru_ppo" or arch == "gru"))

    obs_rms: RunningMeanStd | None = None
    if ckpt.get("obs_rms") is not None:
        obs_rms = RunningMeanStd((obs_dim,))
        obs_rms.load_state_dict(ckpt["obs_rms"])

    is_recurrent = False
    is_swarm = False

    if algo == "ppo":
        model: nn.Module = MLPActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            residual=(arch == "res_ln_mlp"),
        )
        model.load_state_dict(ckpt["model_state_dict"])
    elif algo == "gru_ppo":
        model = GRUActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            gru_hidden=gru_hidden,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        is_recurrent = True
    elif algo == "sac":
        model = SquashedGaussianActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim)
        model.load_state_dict(ckpt["actor_state_dict"])
    elif algo == "td3":
        model = DeterministicActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim)
        model.load_state_dict(ckpt["actor_state_dict"])
    elif algo in {"ippo", "mappo"}:
        model = SwarmActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=hidden_dim,
            use_gru=use_gru,
            gru_hidden=gru_hidden,
        )
        model.load_state_dict(ckpt["actor_state_dict"])
        is_recurrent = use_gru
        is_swarm = True
    else:
        raise ValueError(
            f"Bilinmeyen algoritma '{algo}'. Desteklenenler: ppo, gru_ppo, sac, td3, ippo, mappo."
        )

    metadata = {
        "scenario": ckpt.get("scenario"),
        "global_step": ckpt.get("global_step", 0),
        "best_eval_reward": ckpt.get("best_eval_reward"),
        "arch": arch,
        "history_len": ckpt.get("history_len", 1),
        "config": ckpt.get("config", {}),
    }
    policy = LoadedPolicy(
        algo=algo,
        model=model,
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=dev,
        obs_rms=obs_rms,
        is_recurrent=is_recurrent,
        is_swarm=is_swarm,
        metadata=metadata,
    )
    policy.reset_state(1)
    return policy
