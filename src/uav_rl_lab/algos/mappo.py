"""Multi-Agent PPO (MAPPO - CTDE) & Independent PPO (IPPO) for 4-UAV Cooperative Swarm.

CTDE (Centralized Training with Decentralized Execution):
- Merkezi Eğitim (MAPPO, `critic_type="centralized"`): Eleştirmen V(s_global) tüm sürünün
  küresel durumunu görerek düşük varyanslı avantaj (GAE) tahmini yapar.
- Yerel Eğitim (IPPO, `critic_type="local"`): Eleştirmen V(o_i) yalnızca ajanın yerel gözlemini görür.
- Merkeziyetsiz Yürütme: Parametre paylaşımlı `SwarmActor(o_i)` çıkarımda yalnızca yerel gözleme
  (ve isteğe bağlı GRU hafızasına) ihtiyaç duyar; ayrıca Tek-İHA PPO'dan ağırlık transferi destekler.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from uav_rl_lab.algos.networks import (
    CentralizedCritic,
    RunningMeanStd,
    SwarmActor,
    capture_rng_state,
    resolve_device,
    restore_rng_state,
    set_seed,
)
from uav_rl_lab.algos.ppo import _choose_chunk_len
from uav_rl_lab.envs import SwarmUAVEnv
from uav_rl_lab.types import RewardConfig, ScenarioConfig


@dataclass
class MAPPOConfig:
    """Hyperparameters and runtime options for Swarm IPPO / MAPPO."""

    total_timesteps: int = 250_000
    num_envs: int = 4
    num_steps: int = 256
    n_agents: int = 4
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
    critic_type: str = "centralized"  # "centralized" (MAPPO) or "local" (IPPO)
    use_gru: bool = False
    hidden_dim: int = 256
    gru_hidden: int = 128
    transfer_from: str | None = None
    normalize_obs: bool = True
    normalize_rewards: bool = False
    init_log_std: float = 0.0
    target_kl: float | None = None
    eval_scenarios: list[str] | None = None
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
    def from_dict(cls, data: dict[str, Any]) -> "MAPPOConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@torch.no_grad()
def _evaluate_swarm(
    actor: SwarmActor,
    obs_rms: RunningMeanStd | None,
    scenario: str | ScenarioConfig,
    reward_config: RewardConfig | None,
    n_agents: int,
    n_episodes: int,
    base_seed: int,
    device: torch.device,
    eval_scenarios: list[str] | None = None,
) -> dict[str, float]:
    """Run deterministic evaluation episodes on `SwarmUAVEnv`."""
    was_training = actor.training
    actor.eval()
    ep_rewards: list[float] = []
    ep_successes: list[float] = []
    ep_coverages: list[float] = []
    ep_min_seps: list[float] = []

    scenarios_to_run: list[str | ScenarioConfig] = (
        list(eval_scenarios) if eval_scenarios else [scenario]
    )
    try:
        for sc_idx, sc_item in enumerate(scenarios_to_run):
            env = SwarmUAVEnv(
                scenario=sc_item,
                reward_config=reward_config,
                n_agents=n_agents,
                curriculum_level=1.0,
                domain_randomization=False,
            )
            try:
                for ep in range(max(1, n_episodes)):
                    obs_dict, _ = env.reset(seed=base_seed + sc_idx * 1000 + ep)
                    agent_names = list(env.possible_agents)
                    gru_states: dict[str, torch.Tensor | None] = {
                        ag: actor.initial_state(1, device=device) for ag in agent_names
                    }
                    total_r = 0.0
                    coverages: list[float] = []
                    min_seps: list[float] = []
                    success = False

                    while env.agents and obs_dict:
                        actions: dict[str, np.ndarray] = {}
                        for ag, ob in obs_dict.items():
                            ob_in = obs_rms.normalize(ob) if obs_rms is not None else ob
                            ob_t = torch.as_tensor(ob_in, dtype=torch.float32, device=device).unsqueeze(0)
                            act_t, h_next = actor.act_deterministic(ob_t, gru_states.get(ag))
                            if actor.use_gru:
                                gru_states[ag] = h_next
                            actions[ag] = np.clip(act_t[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)

                        obs_dict, rewards, terms, truncs, infos = env.step(actions)
                        if rewards:
                            total_r += float(np.mean(list(rewards.values())))
                        if infos:
                            first_info = next(iter(infos.values()))
                            if "coverage_ratio" in first_info:
                                coverages.append(float(first_info["coverage_ratio"]))
                            if "min_sep" in first_info:
                                min_seps.append(float(first_info["min_sep"]))
                            success = any(bool(inf.get("success", False)) for inf in infos.values()) or success
                        if all(terms.get(ag, True) or truncs.get(ag, False) for ag in agent_names):
                            break

                    ep_rewards.append(total_r)
                    ep_successes.append(1.0 if success else 0.0)
                    ep_coverages.append(float(np.mean(coverages)) if coverages else 0.0)
                    ep_min_seps.append(float(np.min(min_seps)) if min_seps else 0.0)
            finally:
                env.close()
    finally:
        if was_training:
            actor.train()

    return {
        "eval_reward": float(np.mean(ep_rewards)),
        "eval_success_rate": float(np.mean(ep_successes)),
        "eval_coverage": float(np.mean(ep_coverages)),
        "eval_min_sep": float(np.mean(ep_min_seps)),
    }


def train_mappo(
    cfg: MAPPOConfig,
    scenario: str | ScenarioConfig = "E1_Calm_Standard",
    reward_config: RewardConfig | None = None,
    exp_tracker: Any = None,
) -> dict[str, Any]:
    """Train cooperative 4-UAV Swarm using MAPPO (`centralized`) or IPPO (`local`).

    Desteklenen özellikler:
    - Vektörize `SwarmUAVEnv` listesi, ajan başına GAE hesabı ve aktiflik maskesi.
    - Paylaşımlı `SwarmActor` (MLP veya GRU) + `CentralizedCritic` (CTDE veya yerel).
    - Tek-İHA PPO kontrol noktasından `transfer_from` ağırlık aktarımı.
    - Gözlem + küresel durum normalizasyonu (`obs_rms`, `state_rms`), müfredat rampası,
      domain randomization, periyodik değerlendirme (`best.pt`) ve tam `resume_from`.
    """
    if cfg.critic_type not in {"centralized", "centralized_agent", "local"}:
        raise ValueError(
            f"Geçersiz critic_type: {cfg.critic_type}. Seçenekler: 'centralized', 'centralized_agent', 'local'."
        )

    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    algo_name = "mappo" if cfg.critic_type in {"centralized", "centralized_agent"} else "ippo"
    scenario_name = scenario.name if isinstance(scenario, ScenarioConfig) else str(scenario)

    init_curriculum = 0.2 if cfg.curriculum else None
    dr_flag = True if cfg.domain_randomization else None

    envs = [
        SwarmUAVEnv(
            scenario=scenario,
            reward_config=reward_config,
            n_agents=cfg.n_agents,
            curriculum_level=init_curriculum,
            domain_randomization=dr_flag,
        )
        for _ in range(cfg.num_envs)
    ]

    agent_names = list(envs[0].possible_agents)
    n_agents = len(agent_names)
    obs_dim = int(envs[0].observation_space(agent_names[0]).shape[0])
    act_dim = int(envs[0].action_space(agent_names[0]).shape[0])
    state_dim = int(envs[0].state_dim)
    if cfg.critic_type == "centralized_agent":
        critic_in_dim = state_dim + obs_dim
    elif cfg.critic_type == "centralized":
        critic_in_dim = state_dim
    else:
        critic_in_dim = obs_dim

    actor = SwarmActor(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=cfg.hidden_dim,
        use_gru=cfg.use_gru,
        gru_hidden=cfg.gru_hidden,
    ).to(device)
    critic = CentralizedCritic(state_dim=critic_in_dim, hidden_dim=cfg.hidden_dim).to(device)

    transferred_layers = 0
    if cfg.transfer_from is not None and cfg.resume_from is None:
        transferred_layers = actor.load_transfer_weights(cfg.transfer_from)
    if cfg.init_log_std != 0.0 and cfg.resume_from is None:
        with torch.no_grad():
            actor.actor_logstd.fill_(float(cfg.init_log_std))

    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()),
        lr=cfg.learning_rate,
        eps=1e-5,
    )

    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    state_rms = (
        RunningMeanStd((state_dim,))
        if (cfg.normalize_obs and cfg.critic_type in {"centralized", "centralized_agent"})
        else None
    )
    ret_rms = RunningMeanStd(()) if cfg.normalize_rewards else None
    running_disc_ret = np.zeros((cfg.num_envs, n_agents), dtype=np.float64)

    global_step = 0
    best_eval_reward = -float("inf")
    best_eval_score = -float("inf")

    if cfg.resume_from is not None:
        ckpt = torch.load(Path(cfg.resume_from), map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor_state_dict"])
        if "critic_state_dict" in ckpt:
            critic.load_state_dict(ckpt["critic_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if obs_rms is not None and ckpt.get("obs_rms") is not None:
            obs_rms.load_state_dict(ckpt["obs_rms"])
        if state_rms is not None and ckpt.get("state_rms") is not None:
            state_rms.load_state_dict(ckpt["state_rms"])
        if ret_rms is not None and ckpt.get("ret_rms") is not None:
            ret_rms.load_state_dict(ckpt["ret_rms"])
        global_step = int(ckpt.get("global_step", 0))
        best_eval_reward = float(ckpt.get("best_eval_reward", -float("inf")))
        best_eval_score = float(ckpt.get("best_eval_score", best_eval_reward))
        restore_rng_state(ckpt.get("rng_state"))

    num_slots = cfg.num_envs * n_agents
    env_batch_steps = cfg.num_envs * cfg.num_steps

    # Rollout buffers indexed by (step, env, agent)
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents, obs_dim), dtype=torch.float32, device=device)
    critic_in_buf = torch.zeros(
        (cfg.num_steps, cfg.num_envs, n_agents, critic_in_dim), dtype=torch.float32, device=device
    )
    actions_buf = torch.zeros(
        (cfg.num_steps, cfg.num_envs, n_agents, act_dim), dtype=torch.float32, device=device
    )
    logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    active_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    values_buf = torch.zeros((cfg.num_steps, cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    gru_states_buf = (
        torch.zeros((cfg.num_steps, 1, num_slots, cfg.gru_hidden), dtype=torch.float32, device=device)
        if cfg.use_gru
        else None
    )

    def _build_checkpoint() -> dict[str, Any]:
        return {
            "algo": algo_name,
            "arch": "swarm_gru" if cfg.use_gru else "swarm_mlp",
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "state_dim": state_dim,
            "hidden_dim": cfg.hidden_dim,
            "gru_hidden": cfg.gru_hidden,
            "use_gru": cfg.use_gru,
            "n_agents": n_agents,
            "critic_type": cfg.critic_type,
            "scenario": scenario_name,
            "config": cfg.to_dict(),
            "global_step": global_step,
            "best_eval_reward": best_eval_reward,
            "best_eval_score": best_eval_score,
            "transferred_layers": transferred_layers,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "obs_rms": obs_rms.state_dict() if obs_rms is not None else None,
            "state_rms": state_rms.state_dict() if state_rms is not None else None,
            "ret_rms": ret_rms.state_dict() if ret_rms is not None else None,
            "rng_state": capture_rng_state(),
        }

    def _pack_obs_and_state(
        obs_dicts: list[dict[str, np.ndarray]],
        update_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_obs = np.zeros((cfg.num_envs, n_agents, obs_dim), dtype=np.float32)
        active = np.zeros((cfg.num_envs, n_agents), dtype=np.float32)
        raw_states = np.zeros((cfg.num_envs, state_dim), dtype=np.float32)

        for e, od in enumerate(obs_dicts):
            raw_states[e] = np.asarray(envs[e].state(), dtype=np.float32)
            for a, ag in enumerate(agent_names):
                if ag in od:
                    raw_obs[e, a] = np.asarray(od[ag], dtype=np.float32)
                    active[e, a] = 1.0

        if update_stats and obs_rms is not None:
            active_rows = raw_obs[active > 0.5]
            if active_rows.size > 0:
                obs_rms.update(active_rows)
        norm_obs = obs_rms.normalize(raw_obs) if obs_rms is not None else raw_obs
        norm_obs = norm_obs * active[:, :, None]

        if cfg.critic_type in {"centralized", "centralized_agent"}:
            if update_stats and state_rms is not None:
                state_rms.update(raw_states)
            norm_states = state_rms.normalize(raw_states) if state_rms is not None else raw_states
            bcast_states = np.broadcast_to(
                norm_states[:, None, :], (cfg.num_envs, n_agents, state_dim)
            ).copy()
            if cfg.critic_type == "centralized_agent":
                critic_in = np.concatenate([bcast_states, norm_obs], axis=-1)
            else:
                critic_in = bcast_states
        else:
            critic_in = norm_obs

        return (
            torch.as_tensor(norm_obs, dtype=torch.float32, device=device),
            torch.as_tensor(critic_in, dtype=torch.float32, device=device),
            torch.as_tensor(active, dtype=torch.float32, device=device),
        )

    # Initial reset of all vectorized swarm environments
    init_obs_dicts = [envs[e].reset(seed=cfg.seed + e)[0] for e in range(cfg.num_envs)]
    next_obs, next_critic_in, next_active = _pack_obs_and_state(init_obs_dicts, update_stats=True)
    next_done = torch.zeros((cfg.num_envs, n_agents), dtype=torch.float32, device=device)
    next_gru_state = actor.initial_state(num_slots, device=device)

    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    ep_lengths = np.zeros(cfg.num_envs, dtype=np.int64)
    ep_cov_sums = np.zeros(cfg.num_envs, dtype=np.float64)
    ep_success_flags = np.zeros(cfg.num_envs, dtype=bool)
    recent_returns: deque[float] = deque(maxlen=50)
    recent_successes: deque[float] = deque(maxlen=50)
    recent_coverages: deque[float] = deque(maxlen=50)

    next_eval_step = global_step + max(1, cfg.eval_freq)
    next_ckpt_step = global_step + max(1, cfg.checkpoint_freq)
    last_eval: dict[str, float] | None = None
    last_eval_step = -1
    history: list[dict[str, float]] = []
    last_ckpt_path: str | None = None
    best_ckpt_path: str | None = None

    total_target = max(cfg.total_timesteps, global_step)
    remaining_steps = max(0, total_target - global_step)
    num_iterations = int(np.ceil(remaining_steps / max(1, env_batch_steps)))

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
                for sub_env in envs:
                    sub_env.set_curriculum_level(curriculum_level)

            actor.eval()
            critic.eval()
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                critic_in_buf[step] = next_critic_in
                dones_buf[step] = next_done
                active_buf[step] = next_active
                if cfg.use_gru and gru_states_buf is not None and next_gru_state is not None:
                    gru_states_buf[step] = next_gru_state

                flat_obs = next_obs.reshape(num_slots, obs_dim)
                flat_done = next_done.reshape(num_slots)
                flat_critic_in = next_critic_in.reshape(num_slots, critic_in_dim)

                with torch.no_grad():
                    flat_action, flat_logprob, _, next_gru_state = actor.get_action(
                        flat_obs, next_gru_state, flat_done
                    )
                    flat_value = critic(flat_critic_in)

                actions_step = flat_action.reshape(cfg.num_envs, n_agents, act_dim)
                logprobs_step = flat_logprob.reshape(cfg.num_envs, n_agents)
                values_step = flat_value.reshape(cfg.num_envs, n_agents)

                actions_buf[step] = actions_step
                logprobs_buf[step] = logprobs_step
                values_buf[step] = values_step

                clipped_np = np.clip(actions_step.cpu().numpy(), -1.0, 1.0).astype(np.float32)

                step_rewards = np.zeros((cfg.num_envs, n_agents), dtype=np.float32)
                step_dones = np.zeros((cfg.num_envs, n_agents), dtype=np.float32)
                next_obs_dicts: list[dict[str, np.ndarray]] = []

                for e in range(cfg.num_envs):
                    active_agents = list(envs[e].agents)
                    act_dict = {
                        ag: clipped_np[e, agent_names.index(ag)]
                        for ag in active_agents
                        if ag in agent_names
                    }
                    od, rew_d, term_d, trunc_d, info_d = envs[e].step(act_dict)

                    for a, ag in enumerate(agent_names):
                        step_rewards[e, a] = float(rew_d.get(ag, 0.0))
                        step_dones[e, a] = 1.0 if (term_d.get(ag, True) or trunc_d.get(ag, False)) else 0.0

                    ep_returns[e] += float(np.mean(step_rewards[e]))
                    ep_lengths[e] += 1
                    if info_d:
                        first_inf = next(iter(info_d.values()))
                        ep_cov_sums[e] += float(first_inf.get("coverage_ratio", 0.0))
                        if any(bool(inf.get("success", False)) for inf in info_d.values()):
                            ep_success_flags[e] = True

                    env_done = (len(envs[e].agents) == 0) or all(
                        term_d.get(ag, True) or trunc_d.get(ag, False) for ag in agent_names
                    )
                    if env_done:
                        recent_returns.append(float(ep_returns[e]))
                        recent_successes.append(1.0 if ep_success_flags[e] else 0.0)
                        recent_coverages.append(float(ep_cov_sums[e] / max(1, ep_lengths[e])))
                        ep_returns[e] = 0.0
                        ep_lengths[e] = 0
                        ep_cov_sums[e] = 0.0
                        ep_success_flags[e] = False
                        step_dones[e, :] = 1.0
                        od, _ = envs[e].reset()

                    next_obs_dicts.append(od)

                if ret_rms is not None:
                    running_disc_ret = running_disc_ret * cfg.gamma + step_rewards
                    ret_rms.update(running_disc_ret.reshape(-1))
                    ret_std = float(np.sqrt(float(ret_rms.var) + 1e-8))
                    scaled_rewards = np.clip(step_rewards / ret_std, -10.0, 10.0).astype(np.float32)
                    running_disc_ret[step_dones > 0.5] = 0.0
                else:
                    scaled_rewards = step_rewards

                rewards_buf[step] = torch.as_tensor(scaled_rewards, dtype=torch.float32, device=device)
                next_obs, next_critic_in, next_active = _pack_obs_and_state(next_obs_dicts, update_stats=True)
                next_done = torch.as_tensor(step_dones, dtype=torch.float32, device=device)

            # Per-agent GAE computation
            with torch.no_grad():
                next_value = critic(next_critic_in.reshape(num_slots, critic_in_dim)).reshape(
                    cfg.num_envs, n_agents
                )
                advantages = torch.zeros_like(rewards_buf)
                lastgaelam = torch.zeros((cfg.num_envs, n_agents), dtype=torch.float32, device=device)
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

            # PPO Update
            actor.train()
            critic.train()
            pg_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []
            approx_kls: list[float] = []
            clipfracs: list[float] = []

            if not cfg.use_gru:
                total_samples = cfg.num_steps * num_slots
                b_obs = obs_buf.reshape(total_samples, obs_dim)
                b_critic_in = critic_in_buf.reshape(total_samples, critic_in_dim)
                b_actions = actions_buf.reshape(total_samples, act_dim)
                b_logprobs = logprobs_buf.reshape(total_samples)
                b_advantages = advantages.reshape(total_samples)
                b_returns = returns.reshape(total_samples)
                b_values = values_buf.reshape(total_samples)
                b_active = active_buf.reshape(total_samples)

                eff_minibatches = max(1, min(cfg.num_minibatches, total_samples))
                mb_size = max(1, total_samples // eff_minibatches)
                inds = np.arange(total_samples)

                for _epoch in range(cfg.update_epochs):
                    np.random.shuffle(inds)
                    epoch_kls: list[float] = []
                    for start in range(0, total_samples, mb_size):
                        mb_inds = inds[start : start + mb_size]
                        if len(mb_inds) == 0:
                            continue
                        _, newlogprob, entropy, _ = actor.get_action(
                            b_obs[mb_inds], action=b_actions[mb_inds]
                        )
                        newvalue = critic(b_critic_in[mb_inds])
                        mb_mask = b_active[mb_inds]
                        denom = mb_mask.sum().clamp(min=1.0)

                        logratio = newlogprob - b_logprobs[mb_inds]
                        ratio = logratio.exp()

                        with torch.no_grad():
                            approx_kl = (((ratio - 1.0) - logratio) * mb_mask).sum() / denom
                            clipfrac = (((ratio - 1.0).abs() > cfg.clip_coef).float() * mb_mask).sum() / denom
                            kl_val = float(approx_kl.item())
                            approx_kls.append(kl_val)
                            epoch_kls.append(kl_val)
                            clipfracs.append(float(clipfrac.item()))

                        mb_adv = b_advantages[mb_inds]
                        valid_adv = mb_adv[mb_mask > 0.5]
                        if valid_adv.numel() > 1:
                            mb_adv = (mb_adv - valid_adv.mean()) / (valid_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_mask).sum() / denom

                        if cfg.clip_vloss:
                            v_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                            v_clipped = b_values[mb_inds] + torch.clamp(
                                newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                            )
                            v_loss_elem = torch.max(v_unclipped, (v_clipped - b_returns[mb_inds]) ** 2)
                        else:
                            v_loss_elem = (newvalue - b_returns[mb_inds]) ** 2
                        v_loss = 0.5 * (v_loss_elem * mb_mask).sum() / denom

                        entropy_loss = (entropy * mb_mask).sum() / denom
                        loss = pg_loss - ent_coef_now * entropy_loss + cfg.vf_coef * v_loss

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                        optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        v_losses.append(float(v_loss.item()))
                        entropies.append(float(entropy_loss.item()))
                    if cfg.target_kl is not None and epoch_kls and float(np.mean(epoch_kls)) > cfg.target_kl:
                        break
            else:
                assert gru_states_buf is not None
                chunk_len = _choose_chunk_len(cfg.num_steps, num_slots, cfg.num_minibatches)
                n_time_chunks = cfg.num_steps // chunk_len
                n_chunks = n_time_chunks * num_slots

                def _to_chunks(t: torch.Tensor) -> torch.Tensor:
                    # Input shape: (T, E, N, *trailing) -> (chunk_len, n_chunks, *trailing)
                    trailing = t.shape[3:]
                    t_flat = t.reshape(cfg.num_steps, num_slots, *trailing)
                    return (
                        t_flat.reshape(n_time_chunks, chunk_len, num_slots, *trailing)
                        .permute(1, 0, 2, *range(3, 3 + len(trailing)))
                        .reshape(chunk_len, n_chunks, *trailing)
                    )

                c_obs = _to_chunks(obs_buf)
                c_critic_in = _to_chunks(critic_in_buf)
                c_actions = _to_chunks(actions_buf)
                c_logprobs = _to_chunks(logprobs_buf)
                c_dones = _to_chunks(dones_buf)
                c_active = _to_chunks(active_buf)
                c_advantages = _to_chunks(advantages)
                c_returns = _to_chunks(returns)
                c_values = _to_chunks(values_buf)
                c_init_gru = (
                    gru_states_buf[0 : cfg.num_steps : chunk_len]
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
                        _, newlogprob, entropy, _ = actor.get_action(
                            c_obs[:, mb_c],
                            c_init_gru[:, mb_c],
                            c_dones[:, mb_c],
                            action=c_actions[:, mb_c],
                        )
                        newvalue = critic(c_critic_in[:, mb_c])
                        mb_mask = c_active[:, mb_c]
                        denom = mb_mask.sum().clamp(min=1.0)

                        mb_old_lp = c_logprobs[:, mb_c]
                        mb_adv = c_advantages[:, mb_c]
                        mb_ret = c_returns[:, mb_c]
                        mb_val = c_values[:, mb_c]

                        logratio = newlogprob - mb_old_lp
                        ratio = logratio.exp()

                        with torch.no_grad():
                            approx_kl = (((ratio - 1.0) - logratio) * mb_mask).sum() / denom
                            clipfrac = (((ratio - 1.0).abs() > cfg.clip_coef).float() * mb_mask).sum() / denom
                            kl_val = float(approx_kl.item())
                            approx_kls.append(kl_val)
                            epoch_kls.append(kl_val)
                            clipfracs.append(float(clipfrac.item()))

                        valid_adv = mb_adv[mb_mask > 0.5]
                        if valid_adv.numel() > 1:
                            mb_adv = (mb_adv - valid_adv.mean()) / (valid_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_mask).sum() / denom

                        if cfg.clip_vloss:
                            v_unclipped = (newvalue - mb_ret) ** 2
                            v_clipped = mb_val + torch.clamp(newvalue - mb_val, -cfg.clip_coef, cfg.clip_coef)
                            v_loss_elem = torch.max(v_unclipped, (v_clipped - mb_ret) ** 2)
                        else:
                            v_loss_elem = (newvalue - mb_ret) ** 2
                        v_loss = 0.5 * (v_loss_elem * mb_mask).sum() / denom

                        entropy_loss = (entropy * mb_mask).sum() / denom
                        loss = pg_loss - ent_coef_now * entropy_loss + cfg.vf_coef * v_loss

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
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
                metrics["ep_success_rate"] = float(np.mean(recent_successes))
                metrics["ep_coverage_mean"] = float(np.mean(recent_coverages))

            is_best = False
            if global_step >= next_eval_step:
                ev = _evaluate_swarm(
                    actor=actor,
                    obs_rms=obs_rms,
                    scenario=scenario,
                    reward_config=reward_config,
                    n_agents=n_agents,
                    n_episodes=cfg.eval_episodes,
                    base_seed=cfg.seed + 20_000,
                    device=device,
                    eval_scenarios=cfg.eval_scenarios,
                )
                metrics.update(ev)
                last_eval = ev
                last_eval_step = global_step
                next_eval_step = global_step + max(1, cfg.eval_freq)
                if ev["eval_reward"] > best_eval_reward:
                    best_eval_reward = ev["eval_reward"]
                ev_score = (
                    100.0 * ev["eval_success_rate"] + 25.0 * ev["eval_coverage"] + 0.02 * ev["eval_reward"]
                    if cfg.eval_scenarios
                    else ev["eval_reward"]
                )
                if ev_score > best_eval_score:
                    best_eval_score = ev_score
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

        # Final deterministic evaluation & checkpoint
        if last_eval is not None and last_eval_step == global_step:
            final_eval = last_eval
            final_is_best = False
        else:
            final_eval = _evaluate_swarm(
                actor=actor,
                obs_rms=obs_rms,
                scenario=scenario,
                reward_config=reward_config,
                n_agents=n_agents,
                n_episodes=cfg.eval_episodes,
                base_seed=cfg.seed + 20_000,
                device=device,
                eval_scenarios=cfg.eval_scenarios,
            )
            if final_eval["eval_reward"] > best_eval_reward:
                best_eval_reward = final_eval["eval_reward"]
            final_score = (
                100.0 * final_eval["eval_success_rate"] + 25.0 * final_eval["eval_coverage"] + 0.02 * final_eval["eval_reward"]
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
        for sub_env in envs:
            sub_env.close()

    return {
        "algo": algo_name,
        "arch": "swarm_gru" if cfg.use_gru else "swarm_mlp",
        "critic_type": cfg.critic_type,
        "scenario": scenario_name,
        "global_step": global_step,
        "transferred_layers": transferred_layers,
        "best_eval_reward": float(best_eval_reward),
        "final_eval_reward": float(final_eval["eval_reward"]),
        "final_eval_success_rate": float(final_eval["eval_success_rate"]),
        "final_eval_coverage": float(final_eval["eval_coverage"]),
        "final_eval_min_sep": float(final_eval["eval_min_sep"]),
        "last_checkpoint_path": last_ckpt_path,
        "best_checkpoint_path": best_ckpt_path,
        "history": history,
    }
