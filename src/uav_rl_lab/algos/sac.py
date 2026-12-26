"""CleanRL-style Soft Actor-Critic (SAC) with ReplayBuffer for Single-UAV 3D Control.

Maksimum Entropi RL hedefi:
    J(pi) = sum_t E[ r(s_t, a_t) + alpha * H(pi(. | s_t)) ]
- SquashedGaussianActor (tanh-sıkıştırılmış Gaussian + Jacobian düzeltmesi)
- TwinQCritic + Polyak hedef ağları (aşırı değer tahminini azaltır)
- Otomatik sıcaklık ayarı (`autotune=True`, hedef entropi = -act_dim)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from uav_rl_lab.algos.networks import (
    RunningMeanStd,
    SquashedGaussianActor,
    TwinQCritic,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
    set_seed,
)
from uav_rl_lab.envs import SingleUAVEnv
from uav_rl_lab.types import RewardConfig, ScenarioConfig


@dataclass
class SACConfig:
    """Hyperparameters and runtime options for Single-UAV SAC."""

    total_timesteps: int = 200_000
    buffer_size: int = 200_000
    batch_size: int = 256
    learning_starts: int = 5_000
    gamma: float = 0.99
    tau: float = 0.005
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    alpha: float = 0.2
    autotune: bool = True
    hidden_dim: int = 256
    normalize_obs: bool = True
    history_len: int = 1
    curriculum: bool = False
    domain_randomization: bool = False
    seed: int = 42
    checkpoint_freq: int = 50_000
    eval_freq: int = 25_000
    eval_episodes: int = 5
    device: str = "auto"
    resume_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SACConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class ReplayBuffer:
    """Fixed-size circular NumPy replay buffer storing raw transitions for off-policy RL.

    Ham gözlemleri saklar; örnekleme sırasında güncel `obs_rms` ile normalize edilerek
    eski normalizasyon istatistiklerinden kaynaklanan dağılım kayması önlenir.
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: float,
    ) -> None:
        """Append one transition `(s, s', a, r, terminated)` into the circular buffer."""
        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr, 0] = float(reward)
        self.dones[self.ptr, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        obs_rms: RunningMeanStd | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly sample a minibatch and optionally normalize observations."""
        idxs = np.random.randint(0, self.size, size=batch_size)
        obs_batch = self.obs[idxs]
        next_obs_batch = self.next_obs[idxs]
        if obs_rms is not None:
            obs_batch = obs_rms.normalize(obs_batch)
            next_obs_batch = obs_rms.normalize(next_obs_batch)
        return (
            torch.as_tensor(obs_batch, dtype=torch.float32, device=device),
            torch.as_tensor(next_obs_batch, dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[idxs], dtype=torch.float32, device=device),
        )

    def __len__(self) -> int:
        return self.size


@torch.no_grad()
def _evaluate_sac(
    actor: SquashedGaussianActor,
    obs_rms: RunningMeanStd | None,
    scenario: str | ScenarioConfig,
    reward_config: RewardConfig | None,
    history_len: int,
    n_episodes: int,
    base_seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Run deterministic evaluation episodes for SAC actor."""
    was_training = actor.training
    actor.eval()
    env = SingleUAVEnv(
        scenario=scenario,
        reward_config=reward_config,
        history_len=history_len,
        curriculum_level=1.0,
        domain_randomization=False,
    )
    ep_rewards: list[float] = []
    ep_successes: list[float] = []
    ep_lengths: list[float] = []

    try:
        for ep in range(max(1, n_episodes)):
            obs, _ = env.reset(seed=base_seed + ep)
            done = False
            total_r = 0.0
            steps = 0
            success = False
            while not done:
                obs_in = obs_rms.normalize(obs) if obs_rms is not None else obs
                obs_t = torch.as_tensor(obs_in, dtype=torch.float32, device=device).unsqueeze(0)
                act_t = actor.act_deterministic(obs_t)
                action = np.clip(act_t[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                total_r += float(reward)
                steps += 1
                success = bool(info.get("success", False)) or success
                done = bool(terminated or truncated)
            ep_rewards.append(total_r)
            ep_successes.append(1.0 if success else 0.0)
            ep_lengths.append(float(steps))
    finally:
        env.close()
        if was_training:
            actor.train()

    return {
        "eval_reward": float(np.mean(ep_rewards)),
        "eval_success_rate": float(np.mean(ep_successes)),
        "eval_ep_len": float(np.mean(ep_lengths)),
    }


def train_sac(
    cfg: SACConfig,
    scenario: str | ScenarioConfig = "E1_Calm_Standard",
    reward_config: RewardConfig | None = None,
    exp_tracker: Any = None,
) -> dict[str, Any]:
    """Train Single-UAV Soft Actor-Critic (SAC) with automatic entropy tuning & checkpointing."""
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    scenario_name = scenario.name if isinstance(scenario, ScenarioConfig) else str(scenario)

    env = SingleUAVEnv(
        scenario=scenario,
        reward_config=reward_config,
        history_len=cfg.history_len,
        curriculum_level=0.2 if cfg.curriculum else None,
        domain_randomization=True if cfg.domain_randomization else None,
    )
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    qf = TwinQCritic(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    qf_target = TwinQCritic(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    qf_target.load_state_dict(qf.state_dict())

    q_optimizer = torch.optim.Adam(qf.parameters(), lr=cfg.q_lr)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.policy_lr)

    if cfg.autotune:
        target_entropy = -float(act_dim)
        log_alpha = torch.tensor(np.log(max(cfg.alpha, 1e-4)), dtype=torch.float32, device=device, requires_grad=True)
        a_optimizer: torch.optim.Optimizer | None = torch.optim.Adam([log_alpha], lr=cfg.q_lr)
        alpha = float(log_alpha.exp().item())
    else:
        target_entropy = -float(act_dim)
        log_alpha = None
        a_optimizer = None
        alpha = float(cfg.alpha)

    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    rb = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim)

    global_step = 0
    best_eval_reward = -float("inf")

    if cfg.resume_from is not None:
        ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor_state_dict"])
        if "qf_state_dict" in ckpt:
            qf.load_state_dict(ckpt["qf_state_dict"])
        if "qf_target_state_dict" in ckpt:
            qf_target.load_state_dict(ckpt["qf_target_state_dict"])
        if "actor_optimizer_state_dict" in ckpt:
            actor_optimizer.load_state_dict(ckpt["actor_optimizer_state_dict"])
        if "q_optimizer_state_dict" in ckpt:
            q_optimizer.load_state_dict(ckpt["q_optimizer_state_dict"])
        if cfg.autotune and log_alpha is not None and ckpt.get("log_alpha") is not None:
            with torch.no_grad():
                log_alpha.copy_(torch.as_tensor(ckpt["log_alpha"], dtype=torch.float32, device=device))
            alpha = float(log_alpha.exp().item())
            if a_optimizer is not None and ckpt.get("a_optimizer_state_dict") is not None:
                a_optimizer.load_state_dict(ckpt["a_optimizer_state_dict"])
        if obs_rms is not None and ckpt.get("obs_rms") is not None:
            obs_rms.load_state_dict(ckpt["obs_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_eval_reward = float(ckpt.get("best_eval_reward", -float("inf")))
        restore_rng_state(ckpt.get("rng_state"))

    def _build_checkpoint() -> dict[str, Any]:
        return {
            "algo": "sac",
            "arch": "squashed_gaussian_mlp",
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden_dim": cfg.hidden_dim,
            "gru_hidden": 0,
            "use_gru": False,
            "history_len": cfg.history_len,
            "scenario": scenario_name,
            "config": cfg.to_dict(),
            "global_step": global_step,
            "best_eval_reward": best_eval_reward,
            "actor_state_dict": actor.state_dict(),
            "qf_state_dict": qf.state_dict(),
            "qf_target_state_dict": qf_target.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "q_optimizer_state_dict": q_optimizer.state_dict(),
            "log_alpha": float(log_alpha.detach().cpu().item()) if log_alpha is not None else None,
            "a_optimizer_state_dict": a_optimizer.state_dict() if a_optimizer is not None else None,
            "obs_rms": obs_rms.state_dict() if obs_rms is not None else None,
            "rng_state": capture_rng_state(),
        }

    obs, _ = env.reset(seed=cfg.seed)
    if obs_rms is not None:
        obs_rms.update(obs)

    ep_return = 0.0
    ep_len = 0
    ep_success = False
    recent_returns: deque[float] = deque(maxlen=50)
    recent_lengths: deque[int] = deque(maxlen=50)
    recent_successes: deque[float] = deque(maxlen=50)

    next_eval_step = global_step + max(1, cfg.eval_freq)
    next_ckpt_step = global_step + max(1, cfg.checkpoint_freq)
    log_interval = max(1, min(1000, cfg.eval_freq))
    next_log_step = global_step + log_interval
    last_eval: dict[str, float] | None = None
    last_eval_step = -1

    last_qf_loss = 0.0
    last_actor_loss = 0.0
    last_alpha_loss = 0.0
    history: list[dict[str, float]] = []
    last_ckpt_path: str | None = None
    best_ckpt_path: str | None = None

    total_target = max(cfg.total_timesteps, global_step)
    update_step = 0

    try:
        while global_step < total_target:
            curriculum_level = 1.0
            if cfg.curriculum:
                ramp = min(1.0, float(global_step) / max(1.0, 0.6 * float(total_target)))
                curriculum_level = 0.2 + 0.8 * ramp
                env.set_curriculum_level(curriculum_level)

            if global_step < cfg.learning_starts:
                action = env.action_space.sample().astype(np.float32)
            else:
                obs_in = obs_rms.normalize(obs) if obs_rms is not None else obs
                obs_t = torch.as_tensor(obs_in, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    act_t, _, _ = actor.get_action(obs_t)
                action = np.clip(act_t[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)
            global_step += 1

            if obs_rms is not None:
                obs_rms.update(next_obs)

            # In off-policy TD learning, only true termination zeroes bootstrap Q(s', a')
            rb.add(obs, next_obs, action, float(reward), float(terminated))

            ep_return += float(reward)
            ep_len += 1
            ep_success = bool(info.get("success", False)) or ep_success

            if terminated or truncated:
                recent_returns.append(ep_return)
                recent_lengths.append(ep_len)
                recent_successes.append(1.0 if ep_success else 0.0)
                ep_return = 0.0
                ep_len = 0
                ep_success = False
                obs, _ = env.reset()
                if obs_rms is not None:
                    obs_rms.update(obs)
            else:
                obs = next_obs

            # Off-policy gradient updates
            if global_step >= cfg.learning_starts and len(rb) >= cfg.batch_size:
                update_step += 1
                b_obs, b_next_obs, b_actions, b_rewards, b_dones = rb.sample(
                    cfg.batch_size, device, obs_rms=obs_rms
                )

                with torch.no_grad():
                    next_state_actions, next_state_log_pi, _ = actor.get_action(b_next_obs)
                    qf1_next, qf2_next = qf_target(b_next_obs, next_state_actions)
                    min_qf_next = torch.min(qf1_next, qf2_next) - alpha * next_state_log_pi
                    next_q_value = b_rewards + (1.0 - b_dones) * cfg.gamma * min_qf_next

                qf1_val, qf2_val = qf(b_obs, b_actions)
                qf_loss = F.mse_loss(qf1_val, next_q_value) + F.mse_loss(qf2_val, next_q_value)

                q_optimizer.zero_grad()
                qf_loss.backward()
                q_optimizer.step()
                last_qf_loss = float(qf_loss.item())

                if update_step % max(1, cfg.policy_frequency) == 0:
                    for _ in range(max(1, cfg.policy_frequency)):
                        pi, log_pi, _ = actor.get_action(b_obs)
                        qf1_pi, qf2_pi = qf(b_obs, pi)
                        min_qf_pi = torch.min(qf1_pi, qf2_pi)
                        actor_loss = (alpha * log_pi - min_qf_pi).mean()

                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()
                        last_actor_loss = float(actor_loss.item())

                        if cfg.autotune and log_alpha is not None and a_optimizer is not None:
                            with torch.no_grad():
                                _, log_pi_det, _ = actor.get_action(b_obs)
                            alpha_loss = (-log_alpha.exp() * (log_pi_det + target_entropy)).mean()
                            a_optimizer.zero_grad()
                            alpha_loss.backward()
                            a_optimizer.step()
                            alpha = float(log_alpha.exp().item())
                            last_alpha_loss = float(alpha_loss.item())

                if update_step % max(1, cfg.target_network_frequency) == 0:
                    with torch.no_grad():
                        for param, target_param in zip(qf.parameters(), qf_target.parameters()):
                            target_param.data.lerp_(param.data, cfg.tau)

            # Periodic evaluation & logging
            do_eval = global_step >= next_eval_step
            do_log = global_step >= next_log_step or do_eval
            if do_log:
                metrics: dict[str, float] = {
                    "qf_loss": last_qf_loss,
                    "actor_loss": last_actor_loss,
                    "alpha": float(alpha),
                    "alpha_loss": last_alpha_loss,
                    "curriculum_level": float(curriculum_level),
                }
                if recent_returns:
                    metrics["ep_reward_mean"] = float(np.mean(recent_returns))
                    metrics["ep_len_mean"] = float(np.mean(recent_lengths))
                    metrics["ep_success_rate"] = float(np.mean(recent_successes))

                is_best = False
                if do_eval:
                    ev = _evaluate_sac(
                        actor=actor,
                        obs_rms=obs_rms,
                        scenario=scenario,
                        reward_config=reward_config,
                        history_len=cfg.history_len,
                        n_episodes=cfg.eval_episodes,
                        base_seed=cfg.seed + 10_000,
                        device=device,
                    )
                    metrics.update(ev)
                    last_eval = ev
                    last_eval_step = global_step
                    next_eval_step = global_step + max(1, cfg.eval_freq)
                    if ev["eval_reward"] > best_eval_reward:
                        best_eval_reward = ev["eval_reward"]
                        is_best = True

                next_log_step = global_step + log_interval
                if exp_tracker is not None:
                    exp_tracker.log_metrics(global_step, metrics)
                    if is_best or global_step >= next_ckpt_step:
                        exp_tracker.save_checkpoint(_build_checkpoint(), name="latest.pt", is_best=is_best)
                        last_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "latest.pt")
                        if is_best:
                            best_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "best.pt")
                        if global_step >= next_ckpt_step:
                            next_ckpt_step = global_step + max(1, cfg.checkpoint_freq)
                history.append({"step": float(global_step), **metrics})

        # Final deterministic evaluation & checkpoint
        if last_eval is not None and last_eval_step == global_step:
            final_eval = last_eval
            final_is_best = False
        else:
            final_eval = _evaluate_sac(
                actor=actor,
                obs_rms=obs_rms,
                scenario=scenario,
                reward_config=reward_config,
                history_len=cfg.history_len,
                n_episodes=cfg.eval_episodes,
                base_seed=cfg.seed + 10_000,
                device=device,
            )
            final_is_best = final_eval["eval_reward"] > best_eval_reward
            if final_is_best:
                best_eval_reward = final_eval["eval_reward"]
            if exp_tracker is not None:
                exp_tracker.log_metrics(global_step, final_eval)

        if exp_tracker is not None:
            exp_tracker.save_checkpoint(_build_checkpoint(), name="latest.pt", is_best=final_is_best)
            last_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "latest.pt")
            if final_is_best or (Path(exp_tracker.checkpoints_dir) / "best.pt").exists():
                best_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "best.pt")
    finally:
        env.close()

    return {
        "algo": "sac",
        "arch": "squashed_gaussian_mlp",
        "scenario": scenario_name,
        "global_step": global_step,
        "best_eval_reward": float(best_eval_reward),
        "final_eval_reward": float(final_eval["eval_reward"]),
        "final_eval_success_rate": float(final_eval["eval_success_rate"]),
        "last_checkpoint_path": last_ckpt_path,
        "best_checkpoint_path": best_ckpt_path,
        "history": history,
    }
