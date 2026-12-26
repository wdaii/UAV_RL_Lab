"""CleanRL-style Twin Delayed Deep Deterministic Policy Gradient (TD3) for Single-UAV Control.

TD3'ün üç temel stabilizasyon mekanizması:
1. Clipped Double Q-Learning: min(Q1_target, Q2_target) ile aşırı değer tahminini kırpar.
2. Target Policy Smoothing: Hedef aksiyona kırpılmış Gaussian gürültüsü ekleyerek Q-yüzeyini düzleştirir.
3. Delayed Policy Updates: Aktör ve hedef ağları her `policy_frequency` kritik adımında bir güncellenir.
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
    DeterministicActor,
    RunningMeanStd,
    TwinQCritic,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
    set_seed,
)
from uav_rl_lab.algos.sac import ReplayBuffer
from uav_rl_lab.envs import SingleUAVEnv
from uav_rl_lab.types import RewardConfig, ScenarioConfig


@dataclass
class TD3Config:
    """Hyperparameters and runtime options for Single-UAV TD3."""

    total_timesteps: int = 200_000
    buffer_size: int = 200_000
    batch_size: int = 256
    learning_starts: int = 5_000
    gamma: float = 0.99
    tau: float = 0.005
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    policy_frequency: int = 2
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.2
    exploration_noise_end: float = 0.05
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
    def from_dict(cls, data: dict[str, Any]) -> "TD3Config":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@torch.no_grad()
def _evaluate_td3(
    actor: DeterministicActor,
    obs_rms: RunningMeanStd | None,
    scenario: str | ScenarioConfig,
    reward_config: RewardConfig | None,
    history_len: int,
    n_episodes: int,
    base_seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Run deterministic evaluation episodes for TD3 actor."""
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


def train_td3(
    cfg: TD3Config,
    scenario: str | ScenarioConfig = "E1_Calm_Standard",
    reward_config: RewardConfig | None = None,
    exp_tracker: Any = None,
) -> dict[str, Any]:
    """Train Single-UAV TD3 with target policy smoothing, delayed updates & checkpointing."""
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

    actor = DeterministicActor(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    actor_target = DeterministicActor(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    actor_target.load_state_dict(actor.state_dict())

    qf = TwinQCritic(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    qf_target = TwinQCritic(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
    qf_target.load_state_dict(qf.state_dict())

    q_optimizer = torch.optim.Adam(qf.parameters(), lr=cfg.q_lr)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.policy_lr)

    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    rb = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim)

    global_step = 0
    best_eval_reward = -float("inf")

    if cfg.resume_from is not None:
        ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor_state_dict"])
        if "actor_target_state_dict" in ckpt:
            actor_target.load_state_dict(ckpt["actor_target_state_dict"])
        else:
            actor_target.load_state_dict(actor.state_dict())
        if "qf_state_dict" in ckpt:
            qf.load_state_dict(ckpt["qf_state_dict"])
        if "qf_target_state_dict" in ckpt:
            qf_target.load_state_dict(ckpt["qf_target_state_dict"])
        if "actor_optimizer_state_dict" in ckpt:
            actor_optimizer.load_state_dict(ckpt["actor_optimizer_state_dict"])
        if "q_optimizer_state_dict" in ckpt:
            q_optimizer.load_state_dict(ckpt["q_optimizer_state_dict"])
        if obs_rms is not None and ckpt.get("obs_rms") is not None:
            obs_rms.load_state_dict(ckpt["obs_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_eval_reward = float(ckpt.get("best_eval_reward", -float("inf")))
        restore_rng_state(ckpt.get("rng_state"))

    def _build_checkpoint() -> dict[str, Any]:
        return {
            "algo": "td3",
            "arch": "deterministic_mlp",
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
            "actor_target_state_dict": actor_target.state_dict(),
            "qf_state_dict": qf.state_dict(),
            "qf_target_state_dict": qf_target.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "q_optimizer_state_dict": q_optimizer.state_dict(),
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
    history: list[dict[str, float]] = []
    last_ckpt_path: str | None = None
    best_ckpt_path: str | None = None

    total_target = max(cfg.total_timesteps, global_step)
    update_step = 0

    try:
        while global_step < total_target:
            progress = min(1.0, float(global_step) / max(1.0, float(total_target)))
            expl_noise = cfg.exploration_noise + progress * (
                cfg.exploration_noise_end - cfg.exploration_noise
            )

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
                    act_t = actor(obs_t)[0].cpu().numpy()
                noise = np.random.normal(0.0, expl_noise, size=act_dim).astype(np.float32)
                action = np.clip(act_t + noise, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)
            global_step += 1

            if obs_rms is not None:
                obs_rms.update(next_obs)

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

            if global_step >= cfg.learning_starts and len(rb) >= cfg.batch_size:
                update_step += 1
                b_obs, b_next_obs, b_actions, b_rewards, b_dones = rb.sample(
                    cfg.batch_size, device, obs_rms=obs_rms
                )

                with torch.no_grad():
                    clipped_noise = (torch.randn_like(b_actions) * cfg.policy_noise).clamp(
                        -cfg.noise_clip, cfg.noise_clip
                    )
                    next_state_actions = (actor_target(b_next_obs) + clipped_noise).clamp(-1.0, 1.0)
                    qf1_next, qf2_next = qf_target(b_next_obs, next_state_actions)
                    min_qf_next = torch.min(qf1_next, qf2_next)
                    next_q_value = b_rewards + (1.0 - b_dones) * cfg.gamma * min_qf_next

                qf1_val, qf2_val = qf(b_obs, b_actions)
                qf_loss = F.mse_loss(qf1_val, next_q_value) + F.mse_loss(qf2_val, next_q_value)

                q_optimizer.zero_grad()
                qf_loss.backward()
                q_optimizer.step()
                last_qf_loss = float(qf_loss.item())

                if update_step % max(1, cfg.policy_frequency) == 0:
                    actor_loss = -qf.q1_forward(b_obs, actor(b_obs)).mean()
                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()
                    last_actor_loss = float(actor_loss.item())

                    with torch.no_grad():
                        for param, target_param in zip(actor.parameters(), actor_target.parameters()):
                            target_param.data.lerp_(param.data, cfg.tau)
                        for param, target_param in zip(qf.parameters(), qf_target.parameters()):
                            target_param.data.lerp_(param.data, cfg.tau)

            do_eval = global_step >= next_eval_step
            do_log = global_step >= next_log_step or do_eval
            if do_log:
                metrics: dict[str, float] = {
                    "qf_loss": last_qf_loss,
                    "actor_loss": last_actor_loss,
                    "exploration_noise": float(expl_noise),
                    "curriculum_level": float(curriculum_level),
                }
                if recent_returns:
                    metrics["ep_reward_mean"] = float(np.mean(recent_returns))
                    metrics["ep_len_mean"] = float(np.mean(recent_lengths))
                    metrics["ep_success_rate"] = float(np.mean(recent_successes))

                is_best = False
                if do_eval:
                    ev = _evaluate_td3(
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

        if last_eval is not None and last_eval_step == global_step:
            final_eval = last_eval
            final_is_best = False
        else:
            final_eval = _evaluate_td3(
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
        "algo": "td3",
        "arch": "deterministic_mlp",
        "scenario": scenario_name,
        "global_step": global_step,
        "best_eval_reward": float(best_eval_reward),
        "final_eval_reward": float(final_eval["eval_reward"]),
        "final_eval_success_rate": float(final_eval["eval_success_rate"]),
        "last_checkpoint_path": last_ckpt_path,
        "best_checkpoint_path": best_ckpt_path,
        "history": history,
    }
