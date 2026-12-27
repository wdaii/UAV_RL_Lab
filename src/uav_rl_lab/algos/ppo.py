"""CleanRL-style Proximal Policy Optimization (PPO) for Single-UAV 3D Control.

Desteklenen mimariler:
- `mlp`: Standart 2 katmanlı Tanh MLP Actor-Critic.
- `res_ln_mlp`: Residual + LayerNorm + SiLU Actor-Critic.
- `gru`: Kısmi gözlemlenebilirlik, rüzgar ve sensör gecikmesi için GRU Actor-Critic
  (bölüm sıfırlama maskeli kesilmiş BPTT ile tam sekans güncellemesi).

Temel PPO-Clip hedefi:
    L^CLIP(theta) = E[ min( r_t(theta) * A_t, clip(r_t(theta), 1 - eps, 1 + eps) * A_t ) ]
    A_t = GAE(gamma, lambda)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from uav_rl_lab.algos.networks import (
    GRUActorCritic,
    MLPActorCritic,
    RunningMeanStd,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
    set_seed,
)
from uav_rl_lab.envs import SingleUAVEnv, make_single_env
from uav_rl_lab.types import RewardConfig, ScenarioConfig


@dataclass
class PPOConfig:
    """Hyperparameters and runtime options for Single-UAV PPO / GRU-PPO."""

    total_timesteps: int = 200_000
    num_envs: int = 8
    num_steps: int = 256
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 10
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    ent_coef_end: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    arch: str = "mlp"  # "mlp", "res_ln_mlp", "gru"
    hidden_dim: int = 256
    gru_hidden: int = 128
    normalize_obs: bool = True
    normalize_rewards: bool = False
    init_log_std: float = 0.0
    target_kl: float | None = None
    eval_scenarios: list[str] | None = None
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
    def from_dict(cls, data: dict[str, Any]) -> "PPOConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _make_sync_vec_env(env_fns: list[Any]) -> gym.vector.SyncVectorEnv:
    """Create SyncVectorEnv using SAME_STEP autoreset on Gymnasium >= 1.0."""
    if hasattr(gym.vector, "AutoresetMode"):
        return gym.vector.SyncVectorEnv(
            env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
    return gym.vector.SyncVectorEnv(env_fns)


def _extract_final_obs(infos: dict[str, Any], env_idx: int) -> np.ndarray | None:
    """Extract terminal/truncated observation before autoreset across Gymnasium 0.29 and 1.x."""
    for key, mask_key in (("final_obs", "_final_obs"), ("final_observation", "_final_observation")):
        if key in infos:
            mask = infos.get(mask_key)
            if mask is None or bool(mask[env_idx]):
                item = infos[key][env_idx]
                if item is not None:
                    return np.asarray(item, dtype=np.float32)
    return None


def _extract_terminal_success(infos: dict[str, Any], env_idx: int) -> bool:
    """Extract per-env terminal `success` flag across Gymnasium 0.29 and 1.x."""
    if "final_info" in infos:
        fi = infos["final_info"]
        mask = infos.get("_final_info")
        if mask is None or bool(mask[env_idx]):
            if isinstance(fi, dict) and "success" in fi:
                return bool(fi["success"][env_idx])
            if isinstance(fi, (list, tuple, np.ndarray)) and fi[env_idx] is not None:
                return bool(fi[env_idx].get("success", False))
    if "success" in infos:
        val = infos["success"]
        if isinstance(val, (list, tuple, np.ndarray)):
            return bool(val[env_idx])
        return bool(val)
    return False


def _choose_chunk_len(num_steps: int, num_envs: int, num_minibatches: int, max_chunk: int = 64) -> int:
    """Pick the largest divisor of `num_steps` yielding >= `num_minibatches` recurrent chunks."""
    cap = min(num_steps, max_chunk)
    divisors = [d for d in range(cap, 0, -1) if num_steps % d == 0]
    for d in divisors:
        if (num_steps // d) * num_envs >= num_minibatches:
            return d
    return divisors[-1] if divisors else 1


@torch.no_grad()
def _evaluate_ppo(
    model: MLPActorCritic | GRUActorCritic,
    obs_rms: RunningMeanStd | None,
    scenario: str | ScenarioConfig,
    reward_config: RewardConfig | None,
    history_len: int,
    n_episodes: int,
    base_seed: int,
    device: torch.device,
    eval_scenarios: list[str] | None = None,
) -> dict[str, float]:
    """Run deterministic evaluation episodes on `SingleUAVEnv` without mutating `obs_rms`."""
    was_training = model.training
    model.eval()
    is_gru = isinstance(model, GRUActorCritic)
    ep_rewards: list[float] = []
    ep_successes: list[float] = []
    ep_lengths: list[float] = []

    scenarios_to_run: list[str | ScenarioConfig] = (
        list(eval_scenarios) if eval_scenarios else [scenario]
    )
    try:
        for sc_idx, sc_item in enumerate(scenarios_to_run):
            env = SingleUAVEnv(
                scenario=sc_item,
                reward_config=reward_config,
                history_len=history_len,
                curriculum_level=1.0,
                domain_randomization=False,
            )
            try:
                for ep in range(max(1, n_episodes)):
                    obs, _ = env.reset(seed=base_seed + sc_idx * 1000 + ep)
                    gru_state = model.initial_state(1, device=device) if is_gru else None
                    done = False
                    total_r = 0.0
                    steps = 0
                    success = False
                    while not done:
                        obs_in = obs_rms.normalize(obs) if obs_rms is not None else obs
                        obs_t = torch.as_tensor(obs_in, dtype=torch.float32, device=device).unsqueeze(0)
                        if is_gru:
                            assert isinstance(model, GRUActorCritic)
                            act_t, gru_state = model.act_deterministic(obs_t, gru_state)
                        else:
                            assert isinstance(model, MLPActorCritic)
                            act_t = model.act_deterministic(obs_t)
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
    finally:
        if was_training:
            model.train()

    return {
        "eval_reward": float(np.mean(ep_rewards)),
        "eval_success_rate": float(np.mean(ep_successes)),
        "eval_ep_len": float(np.mean(ep_lengths)),
    }


def train_ppo(
    cfg: PPOConfig,
    scenario: str | ScenarioConfig = "E1_Calm_Standard",
    reward_config: RewardConfig | None = None,
    exp_tracker: Any = None,
) -> dict[str, Any]:
    """Train Single-UAV PPO (MLP, Residual+LayerNorm MLP, or GRU) with full checkpointing.

    Özellikler:
    - `gymnasium.vector.SyncVectorEnv` ile vektörize paralel örnekleme (Colab + yerel güvenli).
    - `mlp`, `res_ln_mlp`, ve bölüm-maskeli `gru` desteği.
    - Çevrimiçi gözlem normalizasyonu (`RunningMeanStd`), müfredat rampası (`0.2 -> 1.0`),
      domain randomization, periyodik deterministik değerlendirme (`best.pt`) ve tam `resume_from`.
    """
    if cfg.arch not in {"mlp", "res_ln_mlp", "gru"}:
        raise ValueError(f"Desteklenmeyen PPO mimarisi: {cfg.arch}. Seçenekler: mlp, res_ln_mlp, gru.")

    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    algo_name = "gru_ppo" if cfg.arch == "gru" else "ppo"
    scenario_name = scenario.name if isinstance(scenario, ScenarioConfig) else str(scenario)

    init_curriculum = 0.2 if cfg.curriculum else None
    dr_flag = True if cfg.domain_randomization else None

    def _make_env_fn(rank: int):
        def _thunk() -> SingleUAVEnv:
            return make_single_env(
                scenario=scenario,
                reward_config=reward_config,
                history_len=cfg.history_len,
                curriculum_level=init_curriculum,
                domain_randomization=dr_flag,
            )

        return _thunk

    envs = _make_sync_vec_env([_make_env_fn(i) for i in range(cfg.num_envs)])
    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.shape[0])

    if cfg.arch == "gru":
        model: MLPActorCritic | GRUActorCritic = GRUActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=cfg.hidden_dim,
            gru_hidden=cfg.gru_hidden,
        ).to(device)
    else:
        model = MLPActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=cfg.hidden_dim,
            residual=(cfg.arch == "res_ln_mlp"),
        ).to(device)

    if cfg.init_log_std != 0.0:
        with torch.no_grad():
            model.actor_logstd.fill_(float(cfg.init_log_std))

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    ret_rms = RunningMeanStd(()) if cfg.normalize_rewards else None
    running_disc_ret = np.zeros(cfg.num_envs, dtype=np.float64)

    global_step = 0
    best_eval_reward = -float("inf")
    best_eval_score = -float("inf")

    if cfg.resume_from is not None:
        ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if obs_rms is not None and ckpt.get("obs_rms") is not None:
            obs_rms.load_state_dict(ckpt["obs_rms"])
        if ret_rms is not None and ckpt.get("ret_rms") is not None:
            ret_rms.load_state_dict(ckpt["ret_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_eval_reward = float(ckpt.get("best_eval_reward", -float("inf")))
        best_eval_score = float(ckpt.get("best_eval_score", best_eval_reward))
        restore_rng_state(ckpt.get("rng_state"))

    batch_size = cfg.num_envs * cfg.num_steps
    is_gru = cfg.arch == "gru"

    # Rollout buffers
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, obs_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros((cfg.num_steps, cfg.num_envs, act_dim), dtype=torch.float32, device=device)
    logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    values_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    gru_states_buf = (
        torch.zeros((cfg.num_steps, 1, cfg.num_envs, cfg.gru_hidden), dtype=torch.float32, device=device)
        if is_gru
        else None
    )

    def _build_checkpoint() -> dict[str, Any]:
        return {
            "algo": algo_name,
            "arch": cfg.arch,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden_dim": cfg.hidden_dim,
            "gru_hidden": cfg.gru_hidden,
            "use_gru": is_gru,
            "history_len": cfg.history_len,
            "scenario": scenario_name,
            "config": cfg.to_dict(),
            "global_step": global_step,
            "best_eval_reward": best_eval_reward,
            "best_eval_score": best_eval_score,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_rms": obs_rms.state_dict() if obs_rms is not None else None,
            "ret_rms": ret_rms.state_dict() if ret_rms is not None else None,
            "rng_state": capture_rng_state(),
        }

    def _set_curriculum(level: float) -> None:
        for sub_env in envs.envs:
            if hasattr(sub_env.unwrapped, "set_curriculum_level"):
                sub_env.unwrapped.set_curriculum_level(level)

    raw_obs, _ = envs.reset(seed=cfg.seed)
    if obs_rms is not None:
        obs_rms.update(raw_obs)
        norm_obs = obs_rms.normalize(raw_obs)
    else:
        norm_obs = np.asarray(raw_obs, dtype=np.float32)

    next_obs = torch.as_tensor(norm_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)
    next_gru_state = model.initial_state(cfg.num_envs, device=device) if is_gru else None

    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    ep_lengths = np.zeros(cfg.num_envs, dtype=np.int64)
    recent_returns: deque[float] = deque(maxlen=50)
    recent_lengths: deque[int] = deque(maxlen=50)
    recent_successes: deque[float] = deque(maxlen=50)

    next_eval_step = global_step + max(1, cfg.eval_freq)
    next_ckpt_step = global_step + max(1, cfg.checkpoint_freq)
    last_eval: dict[str, float] | None = None
    last_eval_step = -1
    history: list[dict[str, float]] = []
    last_ckpt_path: str | None = None
    best_ckpt_path: str | None = None

    total_target = max(cfg.total_timesteps, global_step)
    remaining_steps = max(0, total_target - global_step)
    num_iterations = int(np.ceil(remaining_steps / max(1, batch_size)))

    try:
        for _iteration in range(num_iterations):
            if global_step >= total_target:
                break

            progress = min(1.0, float(global_step) / max(1.0, float(total_target)))
            if cfg.anneal_lr:
                lr_now = cfg.learning_rate * max(0.05, 1.0 - progress)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
            else:
                lr_now = cfg.learning_rate

            ent_coef_now = cfg.ent_coef + progress * (cfg.ent_coef_end - cfg.ent_coef)

            curriculum_level = 1.0
            if cfg.curriculum:
                ramp = min(1.0, float(global_step) / max(1.0, 0.6 * float(total_target)))
                curriculum_level = 0.2 + 0.8 * ramp
                _set_curriculum(curriculum_level)

            model.eval()
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done
                if is_gru and gru_states_buf is not None and next_gru_state is not None:
                    gru_states_buf[step] = next_gru_state

                with torch.no_grad():
                    if is_gru:
                        assert isinstance(model, GRUActorCritic)
                        action, logprob, _, value, next_gru_state = model.get_action_and_value(
                            next_obs, next_gru_state, next_done
                        )
                    else:
                        assert isinstance(model, MLPActorCritic)
                        action, logprob, _, value = model.get_action_and_value(next_obs)

                values_buf[step] = value
                actions_buf[step] = action
                logprobs_buf[step] = logprob

                env_action = np.clip(action.cpu().numpy(), -1.0, 1.0).astype(np.float32)
                raw_next_obs, reward, terminated, truncated, infos = envs.step(env_action)
                done_arr = np.logical_or(terminated, truncated)

                raw_step_rewards = np.asarray(reward, dtype=np.float32).copy()
                ep_returns += raw_step_rewards
                ep_lengths += 1

                if ret_rms is not None:
                    running_disc_ret = running_disc_ret * cfg.gamma + raw_step_rewards
                    ret_rms.update(running_disc_ret)
                    ret_std = float(np.sqrt(float(ret_rms.var) + 1e-8))
                    step_rewards = np.clip(raw_step_rewards / ret_std, -10.0, 10.0).astype(np.float32)
                    running_disc_ret[done_arr] = 0.0
                else:
                    step_rewards = raw_step_rewards

                # Bootstrap time-limit truncations accurately while preserving episode reset boundary
                for env_idx in range(cfg.num_envs):
                    if done_arr[env_idx]:
                        recent_returns.append(float(ep_returns[env_idx]))
                        recent_lengths.append(int(ep_lengths[env_idx]))
                        recent_successes.append(
                            1.0 if _extract_terminal_success(infos, env_idx) else 0.0
                        )
                        ep_returns[env_idx] = 0.0
                        ep_lengths[env_idx] = 0

                        if bool(truncated[env_idx]) and not bool(terminated[env_idx]):
                            f_obs = _extract_final_obs(infos, env_idx)
                            if f_obs is not None:
                                f_norm = obs_rms.normalize(f_obs) if obs_rms is not None else f_obs
                                f_t = torch.as_tensor(f_norm, dtype=torch.float32, device=device).unsqueeze(0)
                                with torch.no_grad():
                                    if is_gru:
                                        assert isinstance(model, GRUActorCritic)
                                        h_i = next_gru_state[:, env_idx : env_idx + 1, :]
                                        v_boot, _ = model.get_value(f_t, h_i)
                                    else:
                                        assert isinstance(model, MLPActorCritic)
                                        v_boot = model.get_value(f_t)
                                step_rewards[env_idx] += cfg.gamma * float(v_boot.item())

                rewards_buf[step] = torch.as_tensor(step_rewards, dtype=torch.float32, device=device)

                if obs_rms is not None:
                    obs_rms.update(raw_next_obs)
                    norm_next_obs = obs_rms.normalize(raw_next_obs)
                else:
                    norm_next_obs = np.asarray(raw_next_obs, dtype=np.float32)

                next_obs = torch.as_tensor(norm_next_obs, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(done_arr, dtype=torch.float32, device=device)

            # Generalized Advantage Estimation (GAE)
            with torch.no_grad():
                if is_gru:
                    assert isinstance(model, GRUActorCritic)
                    next_value, _ = model.get_value(next_obs, next_gru_state, next_done)
                else:
                    assert isinstance(model, MLPActorCritic)
                    next_value = model.get_value(next_obs)

                advantages = torch.zeros_like(rewards_buf)
                lastgaelam = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(cfg.num_steps)):
                    if t == cfg.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + cfg.gamma * nextvalues * nextnonterminal - values_buf[t]
                    lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values_buf

            # PPO Clipped Surrogate Update
            model.train()
            pg_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []
            approx_kls: list[float] = []
            clipfracs: list[float] = []

            if not is_gru:
                b_obs = obs_buf.reshape((-1, obs_dim))
                b_actions = actions_buf.reshape((-1, act_dim))
                b_logprobs = logprobs_buf.reshape(-1)
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = values_buf.reshape(-1)

                eff_minibatches = max(1, min(cfg.num_minibatches, batch_size))
                minibatch_size = max(1, batch_size // eff_minibatches)
                b_inds = np.arange(batch_size)
                assert isinstance(model, MLPActorCritic)
                actor_params = (
                    list(model.actor_backbone.parameters())
                    + list(model.actor_head.parameters())
                    + [model.actor_logstd]
                )
                critic_params = list(model.critic_backbone.parameters()) + list(
                    model.critic_head.parameters()
                )

                for _epoch in range(cfg.update_epochs):
                    np.random.shuffle(b_inds)
                    epoch_kls: list[float] = []
                    for start in range(0, batch_size, minibatch_size):
                        mb_inds = b_inds[start : start + minibatch_size]
                        if len(mb_inds) == 0:
                            continue
                        _, newlogprob, entropy, newvalue = model.get_action_and_value(
                            b_obs[mb_inds], b_actions[mb_inds]
                        )
                        logratio = newlogprob - b_logprobs[mb_inds]
                        ratio = logratio.exp()

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - logratio).mean()
                            clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                            kl_val = float(approx_kl.item())
                            approx_kls.append(kl_val)
                            epoch_kls.append(kl_val)
                            clipfracs.append(float(clipfrac.item()))

                        mb_adv = b_advantages[mb_inds]
                        if mb_adv.numel() > 1:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        if cfg.clip_vloss:
                            v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                            v_clipped = b_values[mb_inds] + torch.clamp(
                                newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                            )
                            v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                        else:
                            v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - ent_coef_now * entropy_loss + cfg.vf_coef * v_loss

                        optimizer.zero_grad()
                        loss.backward()
                        # Clip actor and critic independently so critic spikes never crush actor updates
                        nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                        optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        v_losses.append(float(v_loss.item()))
                        entropies.append(float(entropy_loss.item()))
                    if cfg.target_kl is not None and epoch_kls and float(np.mean(epoch_kls)) > cfg.target_kl:
                        break
            else:
                assert isinstance(model, GRUActorCritic)
                assert gru_states_buf is not None
                chunk_len = _choose_chunk_len(cfg.num_steps, cfg.num_envs, cfg.num_minibatches)
                n_time_chunks = cfg.num_steps // chunk_len
                n_chunks = n_time_chunks * cfg.num_envs

                # Reshape (T, E, ...) -> (chunk_len, n_chunks, ...) while keeping exact time order
                def _to_chunks(t: torch.Tensor) -> torch.Tensor:
                    trailing = t.shape[2:]
                    return (
                        t.reshape(n_time_chunks, chunk_len, cfg.num_envs, *trailing)
                        .permute(1, 0, 2, *range(3, 3 + len(trailing)))
                        .reshape(chunk_len, n_chunks, *trailing)
                    )

                c_obs = _to_chunks(obs_buf)
                c_actions = _to_chunks(actions_buf)
                c_logprobs = _to_chunks(logprobs_buf)
                c_dones = _to_chunks(dones_buf)
                c_advantages = _to_chunks(advantages)
                c_returns = _to_chunks(returns)
                c_values = _to_chunks(values_buf)
                # Initial GRU hidden state at the first step of each chunk: (1, n_chunks, gru_hidden)
                c_init_gru = (
                    gru_states_buf[0 : cfg.num_steps : chunk_len]  # (n_time_chunks, 1, E, H)
                    .permute(1, 0, 2, 3)
                    .reshape(1, n_chunks, cfg.gru_hidden)
                )

                eff_minibatches = max(1, min(cfg.num_minibatches, n_chunks))
                chunks_per_mb = max(1, n_chunks // eff_minibatches)
                chunk_inds = np.arange(n_chunks)

                for _epoch in range(cfg.update_epochs):
                    np.random.shuffle(chunk_inds)
                    epoch_kls = []
                    for start in range(0, n_chunks, chunks_per_mb):
                        mb_c = chunk_inds[start : start + chunks_per_mb]
                        if len(mb_c) == 0:
                            continue
                        _, newlogprob, entropy, newvalue, _ = model.get_action_and_value(
                            c_obs[:, mb_c],
                            c_init_gru[:, mb_c],
                            c_dones[:, mb_c],
                            action=c_actions[:, mb_c],
                        )
                        mb_old_logprob = c_logprobs[:, mb_c]
                        mb_adv = c_advantages[:, mb_c]
                        mb_ret = c_returns[:, mb_c]
                        mb_val = c_values[:, mb_c]

                        logratio = newlogprob - mb_old_logprob
                        ratio = logratio.exp()

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - logratio).mean()
                            clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                            kl_val = float(approx_kl.item())
                            approx_kls.append(kl_val)
                            epoch_kls.append(kl_val)
                            clipfracs.append(float(clipfrac.item()))

                        if mb_adv.numel() > 1:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        if cfg.clip_vloss:
                            v_loss_unclipped = (newvalue - mb_ret) ** 2
                            v_clipped = mb_val + torch.clamp(newvalue - mb_val, -cfg.clip_coef, cfg.clip_coef)
                            v_loss_clipped = (v_clipped - mb_ret) ** 2
                            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                        else:
                            v_loss = 0.5 * ((newvalue - mb_ret) ** 2).mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - ent_coef_now * entropy_loss + cfg.vf_coef * v_loss

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        v_losses.append(float(v_loss.item()))
                        entropies.append(float(entropy_loss.item()))
                    if cfg.target_kl is not None and epoch_kls and float(np.mean(epoch_kls)) > cfg.target_kl:
                        break

            metrics: dict[str, float] = {
                "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
                "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                "learning_rate": float(lr_now),
                "ent_coef": float(ent_coef_now),
                "curriculum_level": float(curriculum_level),
            }
            if recent_returns:
                metrics["ep_reward_mean"] = float(np.mean(recent_returns))
                metrics["ep_len_mean"] = float(np.mean(recent_lengths))
                metrics["ep_success_rate"] = float(np.mean(recent_successes))

            is_best = False
            if global_step >= next_eval_step:
                last_eval = _evaluate_ppo(
                    model=model,
                    obs_rms=obs_rms,
                    scenario=scenario,
                    reward_config=reward_config,
                    history_len=cfg.history_len,
                    n_episodes=cfg.eval_episodes,
                    base_seed=cfg.seed + 10_000,
                    device=device,
                    eval_scenarios=cfg.eval_scenarios,
                )
                metrics.update(last_eval)
                last_eval_step = global_step
                next_eval_step = global_step + max(1, cfg.eval_freq)
                if last_eval["eval_reward"] > best_eval_reward:
                    best_eval_reward = last_eval["eval_reward"]
                eval_score = (
                    100.0 * last_eval["eval_success_rate"] + 0.05 * last_eval["eval_reward"]
                    if cfg.eval_scenarios
                    else last_eval["eval_reward"]
                )
                if eval_score > best_eval_score:
                    best_eval_score = eval_score
                    is_best = True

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

        # Final deterministic evaluation & final checkpoint guarantee
        if last_eval is not None and last_eval_step == global_step:
            final_eval = last_eval
            final_is_best = False
        else:
            final_eval = _evaluate_ppo(
                model=model,
                obs_rms=obs_rms,
                scenario=scenario,
                reward_config=reward_config,
                history_len=cfg.history_len,
                n_episodes=cfg.eval_episodes,
                base_seed=cfg.seed + 10_000,
                device=device,
                eval_scenarios=cfg.eval_scenarios,
            )
            if final_eval["eval_reward"] > best_eval_reward:
                best_eval_reward = final_eval["eval_reward"]
            final_score = (
                100.0 * final_eval["eval_success_rate"] + 0.05 * final_eval["eval_reward"]
                if cfg.eval_scenarios
                else final_eval["eval_reward"]
            )
            final_is_best = final_score > best_eval_score
            if final_is_best:
                best_eval_score = final_score
            if exp_tracker is not None:
                exp_tracker.log_metrics(global_step, final_eval)

        if exp_tracker is not None:
            exp_tracker.save_checkpoint(_build_checkpoint(), name="latest.pt", is_best=final_is_best)
            last_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "latest.pt")
            if final_is_best or (Path(exp_tracker.checkpoints_dir) / "best.pt").exists():
                best_ckpt_path = str(Path(exp_tracker.checkpoints_dir) / "best.pt")
    finally:
        envs.close()

    return {
        "algo": algo_name,
        "arch": cfg.arch,
        "scenario": scenario_name,
        "global_step": global_step,
        "best_eval_reward": float(best_eval_reward),
        "final_eval_reward": float(final_eval["eval_reward"]),
        "final_eval_success_rate": float(final_eval["eval_success_rate"]),
        "last_checkpoint_path": last_ckpt_path,
        "best_checkpoint_path": best_ckpt_path,
        "history": history,
    }
