"""Fast CPU unit and end-to-end smoke tests for all RL algorithms, networks, and baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from uav_rl_lab.algos import (
    CentralizedCritic,
    DeterministicActor,
    GRUActorCritic,
    HeuristicSwarmPolicy,
    MAPPOConfig,
    MLPActorCritic,
    PDControllerSinglePolicy,
    PPOConfig,
    RandomSinglePolicy,
    RandomSwarmPolicy,
    RunningMeanStd,
    SACConfig,
    SquashedGaussianActor,
    SwarmActor,
    TD3Config,
    TwinQCritic,
    load_policy,
    train_mappo,
    train_ppo,
    train_sac,
    train_td3,
)
from uav_rl_lab.envs import SingleUAVEnv, SwarmUAVEnv


class _MiniTracker:
    """Minimal ExperimentTracker-compatible double for isolated smoke tests."""

    def __init__(self, root: Path) -> None:
        self.checkpoints_dir = root / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.logged: list[tuple[int, dict[str, float]]] = []

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        self.logged.append((int(step), dict(metrics)))

    def save_checkpoint(
        self,
        state: dict[str, Any],
        name: str = "latest.pt",
        is_best: bool = False,
    ) -> Path:
        out = self.checkpoints_dir / name
        torch.save(state, out)
        if is_best:
            torch.save(state, self.checkpoints_dir / "best.pt")
        return out

    def load_checkpoint(self, name: str = "latest.pt", map_location: str = "cpu") -> dict[str, Any]:
        return torch.load(self.checkpoints_dir / name, map_location=map_location, weights_only=False)


def test_running_mean_std_and_networks() -> None:
    """Verify RunningMeanStd statistics/serialization and all network forward signatures."""
    rms = RunningMeanStd((6,))
    rng = np.random.default_rng(0)
    data = rng.normal(loc=5.0, scale=2.0, size=(200, 6)).astype(np.float32)
    rms.update(data[:100])
    rms.update(data[100:])
    normed = rms.normalize(data, clip=5.0)
    assert normed.dtype == np.float32
    assert normed.shape == (200, 6)
    assert np.abs(normed.mean()) < 0.25
    assert np.all(np.abs(normed) <= 5.0)

    rms2 = RunningMeanStd((6,))
    rms2.load_state_dict(rms.state_dict())
    np.testing.assert_allclose(rms2.mean, rms.mean)
    np.testing.assert_allclose(rms2.var, rms.var)

    # MLPActorCritic (standard & residual+LayerNorm)
    x = torch.randn(4, 50)
    for residual in (False, True):
        net = MLPActorCritic(50, 4, hidden_dim=32, residual=residual)
        act, lp, ent, val = net.get_action_and_value(x)
        assert act.shape == (4, 4)
        assert lp.shape == (4,)
        assert ent.shape == (4,)
        assert val.shape == (4,)
        assert net.act_deterministic(x).shape == (4, 4)

    # GRUActorCritic: verify episode done mask resets hidden state cleanly
    gru_net = GRUActorCritic(50, 4, hidden_dim=32, gru_hidden=16)
    seq_x = torch.randn(5, 2, 50)
    h0 = torch.ones(1, 2, 16) * 3.0
    dones_reset = torch.zeros(5, 2)
    dones_reset[0, 0] = 1.0  # env 0 resets before t=0, env 1 keeps h0
    act_seq, lp_seq, ent_seq, val_seq, h_end = gru_net.get_action_and_value(seq_x, h0, dones_reset)
    assert act_seq.shape == (5, 2, 4)
    assert lp_seq.shape == (5, 2)
    assert ent_seq.shape == (5, 2)
    assert val_seq.shape == (5, 2)
    assert h_end.shape == (1, 2, 16)

    # Compare env 0 at t=0 against explicit zero initial state
    det_reset, _ = gru_net.act_deterministic(seq_x[0:1, 0:1], h0[:, 0:1], dones_reset[0:1, 0:1])
    det_zero, _ = gru_net.act_deterministic(seq_x[0:1, 0:1], torch.zeros(1, 1, 16), torch.zeros(1, 1))
    torch.testing.assert_close(det_reset, det_zero)

    # SAC / TD3 / Swarm networks
    sac_actor = SquashedGaussianActor(50, 4, hidden_dim=32)
    a_sac, lp_sac, mean_sac = sac_actor.get_action(x)
    assert a_sac.shape == (4, 4) and lp_sac.shape == (4, 1) and mean_sac.shape == (4, 4)
    assert torch.all(a_sac.abs() <= 1.0)

    twin_q = TwinQCritic(50, 4, hidden_dim=32)
    q1, q2 = twin_q(x, a_sac)
    assert q1.shape == (4, 1) and q2.shape == (4, 1)

    td3_actor = DeterministicActor(50, 4, hidden_dim=32)
    a_td3 = td3_actor(x)
    assert a_td3.shape == (4, 4) and torch.all(a_td3.abs() <= 1.0)

    swarm_actor = SwarmActor(78, 4, hidden_dim=32, use_gru=True, gru_hidden=16)
    sa_act, sa_lp, sa_ent, sa_h = swarm_actor.get_action(torch.randn(4, 78))
    assert sa_act.shape == (4, 4) and sa_lp.shape == (4,) and sa_ent.shape == (4,) and sa_h.shape == (1, 4, 16)

    cent_critic = CentralizedCritic(64, hidden_dim=32)
    assert cent_critic(torch.randn(4, 64)).shape == (4,)


def test_single_and_swarm_baselines() -> None:
    """Verify classical PD/Heuristic and Random baselines on real SingleUAVEnv & SwarmUAVEnv."""
    for history_len in (1, 4):
        env = SingleUAVEnv(scenario="E1_Calm_Standard", history_len=history_len)
        obs, _ = env.reset(seed=7)
        for policy in (RandomSinglePolicy(seed=7), PDControllerSinglePolicy()):
            policy.reset_state(1)
            for _ in range(10):
                action = policy.act(obs, deterministic=True)
                assert action.shape == (4,)
                assert action.dtype == np.float32
                assert np.all(np.isfinite(action))
                assert np.all(action >= -1.0) and np.all(action <= 1.0)
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    obs, _ = env.reset(seed=8)
            # Batch obs check
            batch_act = policy.act(np.stack([obs, obs], axis=0))
            assert batch_act.shape == (2, 4)
        env.close()

    swarm_env = SwarmUAVEnv(scenario="E1_Calm_Standard", n_agents=4)
    obs_dict, _ = swarm_env.reset(seed=11)
    for policy in (RandomSwarmPolicy(seed=11), HeuristicSwarmPolicy()):
        policy.reset_state()
        for _ in range(10):
            actions = policy.act_swarm(obs_dict, deterministic=True)
            assert set(actions.keys()) == set(obs_dict.keys())
            for act in actions.values():
                assert act.shape == (4,)
                assert act.dtype == np.float32
                assert np.all(np.isfinite(act))
                assert np.all(act >= -1.0) and np.all(act <= 1.0)
            obs_dict, _, terms, truncs, _ = swarm_env.step(actions)
            if not swarm_env.agents or all(terms.values()) or all(truncs.values()):
                obs_dict, _ = swarm_env.reset(seed=12)
    swarm_env.close()


def test_ppo_mlp_res_gru_and_resume_smoke(tmp_path: Path) -> None:
    """Smoke test PPO (mlp, res_ln_mlp, gru), checkpointing, resume_from, and load_policy."""
    # 1) Standard MLP + resume
    tracker_mlp = _MiniTracker(tmp_path / "ppo_mlp")
    cfg_mlp = PPOConfig(
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        arch="mlp",
        hidden_dim=32,
        curriculum=True,
        eval_freq=128,
        eval_episodes=1,
        checkpoint_freq=128,
        device="cpu",
        seed=1,
    )
    res_mlp = train_ppo(cfg_mlp, scenario="E1_Calm_Standard", exp_tracker=tracker_mlp)
    assert res_mlp["algo"] == "ppo"
    assert res_mlp["global_step"] == 256
    assert (tracker_mlp.checkpoints_dir / "latest.pt").exists()
    assert (tracker_mlp.checkpoints_dir / "best.pt").exists()
    assert any("eval_reward" in m for _, m in tracker_mlp.logged)

    pol_mlp = load_policy(tracker_mlp.checkpoints_dir / "best.pt", device="cpu")
    pol_mlp.reset_state(1)
    env = SingleUAVEnv(scenario="E1_Calm_Standard")
    obs, _ = env.reset(seed=0)
    a1 = pol_mlp.act(obs, deterministic=True)
    a2 = pol_mlp.act(np.stack([obs, obs], axis=0), deterministic=False)
    assert a1.shape == (4,) and a1.dtype == np.float32 and np.all(np.abs(a1) <= 1.0)
    assert a2.shape == (2, 4) and np.all(np.abs(a2) <= 1.0)
    env.close()

    # Resume PPO from latest.pt
    cfg_resume = PPOConfig(
        total_timesteps=384,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        arch="mlp",
        hidden_dim=32,
        eval_freq=128,
        eval_episodes=1,
        checkpoint_freq=128,
        device="cpu",
        seed=1,
        resume_from=str(tracker_mlp.checkpoints_dir / "latest.pt"),
    )
    res_resume = train_ppo(cfg_resume, scenario="E1_Calm_Standard", exp_tracker=tracker_mlp)
    assert res_resume["global_step"] == 384

    # 2) Residual + LayerNorm MLP with history_len=2 and domain randomization
    tracker_res = _MiniTracker(tmp_path / "ppo_res")
    cfg_res = PPOConfig(
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=2,
        arch="res_ln_mlp",
        hidden_dim=32,
        history_len=2,
        domain_randomization=True,
        eval_freq=128,
        eval_episodes=1,
        device="cpu",
        seed=2,
    )
    res_res = train_ppo(cfg_res, scenario="E1_Calm_Standard", exp_tracker=tracker_res)
    assert res_res["arch"] == "res_ln_mlp"
    pol_res = load_policy(tracker_res.checkpoints_dir / "best.pt", device="cpu")
    env_h2 = SingleUAVEnv(scenario="E1_Calm_Standard", history_len=2)
    obs_h2, _ = env_h2.reset(seed=0)
    assert pol_res.act(obs_h2).shape == (4,)
    env_h2.close()

    # 3) GRU-PPO (including num_minibatches > num_envs to test temporal chunking!)
    tracker_gru = _MiniTracker(tmp_path / "ppo_gru")
    cfg_gru = PPOConfig(
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=8,
        update_epochs=2,
        arch="gru",
        hidden_dim=32,
        gru_hidden=16,
        eval_freq=128,
        eval_episodes=1,
        device="cpu",
        seed=3,
    )
    res_gru = train_ppo(cfg_gru, scenario="E1_Calm_Standard", exp_tracker=tracker_gru)
    assert res_gru["algo"] == "gru_ppo"
    pol_gru = load_policy(tracker_gru.checkpoints_dir / "best.pt", device="cpu")
    assert pol_gru.is_recurrent
    pol_gru.reset_state(1)
    env_g = SingleUAVEnv(scenario="E1_Calm_Standard")
    obs_g, _ = env_g.reset(seed=0)
    for _ in range(4):
        act_g = pol_gru.act(obs_g, deterministic=True)
        assert act_g.shape == (4,) and np.all(np.abs(act_g) <= 1.0)
        obs_g, _, _, _, _ = env_g.step(act_g)
    env_g.close()


def test_sac_and_td3_smoke_and_resume(tmp_path: Path) -> None:
    """Smoke test SAC and TD3 training, checkpointing, resume_from, and load_policy."""
    # SAC
    tracker_sac = _MiniTracker(tmp_path / "sac")
    cfg_sac = SACConfig(
        total_timesteps=120,
        buffer_size=500,
        batch_size=32,
        learning_starts=32,
        hidden_dim=32,
        curriculum=True,
        eval_freq=80,
        eval_episodes=1,
        checkpoint_freq=80,
        device="cpu",
        seed=4,
    )
    res_sac = train_sac(cfg_sac, scenario="E1_Calm_Standard", exp_tracker=tracker_sac)
    assert res_sac["algo"] == "sac"
    assert res_sac["global_step"] == 120
    pol_sac = load_policy(tracker_sac.checkpoints_dir / "best.pt", device="cpu")
    env = SingleUAVEnv(scenario="E1_Calm_Standard")
    obs, _ = env.reset(seed=0)
    assert pol_sac.act(obs, deterministic=True).shape == (4,)
    assert pol_sac.act(obs, deterministic=False).shape == (4,)

    cfg_sac_res = SACConfig(
        total_timesteps=180,
        buffer_size=500,
        batch_size=32,
        learning_starts=32,
        hidden_dim=32,
        eval_freq=80,
        eval_episodes=1,
        device="cpu",
        seed=4,
        resume_from=str(tracker_sac.checkpoints_dir / "latest.pt"),
    )
    res_sac2 = train_sac(cfg_sac_res, scenario="E1_Calm_Standard", exp_tracker=tracker_sac)
    assert res_sac2["global_step"] == 180

    # TD3
    tracker_td3 = _MiniTracker(tmp_path / "td3")
    cfg_td3 = TD3Config(
        total_timesteps=120,
        buffer_size=500,
        batch_size=32,
        learning_starts=32,
        hidden_dim=32,
        curriculum=True,
        eval_freq=80,
        eval_episodes=1,
        checkpoint_freq=80,
        device="cpu",
        seed=5,
    )
    res_td3 = train_td3(cfg_td3, scenario="E1_Calm_Standard", exp_tracker=tracker_td3)
    assert res_td3["algo"] == "td3"
    assert res_td3["global_step"] == 120
    pol_td3 = load_policy(tracker_td3.checkpoints_dir / "best.pt", device="cpu")
    assert pol_td3.act(obs, deterministic=True).shape == (4,)
    env.close()

    cfg_td3_res = TD3Config(
        total_timesteps=180,
        buffer_size=500,
        batch_size=32,
        learning_starts=32,
        hidden_dim=32,
        eval_freq=80,
        eval_episodes=1,
        device="cpu",
        seed=5,
        resume_from=str(tracker_td3.checkpoints_dir / "latest.pt"),
    )
    res_td3_2 = train_td3(cfg_td3_res, scenario="E1_Calm_Standard", exp_tracker=tracker_td3)
    assert res_td3_2["global_step"] == 180


def test_ippo_and_mappo_transfer_resume_smoke(tmp_path: Path) -> None:
    """Smoke test IPPO, MAPPO with Single-UAV transfer_from + GRU, resume_from, and load_policy."""
    # 1) IPPO (local critic)
    tracker_ippo = _MiniTracker(tmp_path / "ippo")
    cfg_ippo = MAPPOConfig(
        total_timesteps=128,
        num_envs=2,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        critic_type="local",
        use_gru=False,
        hidden_dim=32,
        eval_freq=64,
        eval_episodes=1,
        checkpoint_freq=64,
        device="cpu",
        seed=6,
    )
    res_ippo = train_mappo(cfg_ippo, scenario="E1_Calm_Standard", exp_tracker=tracker_ippo)
    assert res_ippo["algo"] == "ippo"
    assert res_ippo["global_step"] == 128
    pol_ippo = load_policy(tracker_ippo.checkpoints_dir / "best.pt", device="cpu")
    assert pol_ippo.algo == "ippo" and pol_ippo.is_swarm

    swarm_env = SwarmUAVEnv(scenario="E1_Calm_Standard", n_agents=4)
    obs_d, _ = swarm_env.reset(seed=0)
    pol_ippo.reset_state()
    acts = pol_ippo.act_swarm(obs_d, deterministic=True)
    assert set(acts.keys()) == set(obs_d.keys())
    for a in acts.values():
        assert a.shape == (4,) and a.dtype == np.float32 and np.all(np.abs(a) <= 1.0)

    # 2) Train a tiny Single-UAV PPO source checkpoint for transfer learning
    tracker_src = _MiniTracker(tmp_path / "single_src")
    train_ppo(
        PPOConfig(
            total_timesteps=128,
            num_envs=2,
            num_steps=32,
            num_minibatches=4,
            update_epochs=2,
            arch="mlp",
            hidden_dim=32,
            eval_freq=128,
            eval_episodes=1,
            device="cpu",
            seed=7,
        ),
        scenario="E1_Calm_Standard",
        exp_tracker=tracker_src,
    )
    single_ckpt = tracker_src.checkpoints_dir / "best.pt"
    assert single_ckpt.exists()

    # 3) MAPPO (centralized critic) + GRU + transfer_from + curriculum
    tracker_mappo = _MiniTracker(tmp_path / "mappo")
    cfg_mappo = MAPPOConfig(
        total_timesteps=128,
        num_envs=2,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        critic_type="centralized",
        use_gru=True,
        hidden_dim=32,
        gru_hidden=16,
        transfer_from=str(single_ckpt),
        curriculum=True,
        eval_freq=64,
        eval_episodes=1,
        checkpoint_freq=64,
        device="cpu",
        seed=8,
    )
    res_mappo = train_mappo(cfg_mappo, scenario="E1_Calm_Standard", exp_tracker=tracker_mappo)
    assert res_mappo["algo"] == "mappo"
    assert res_mappo["transferred_layers"] >= 2
    assert res_mappo["global_step"] == 128

    pol_mappo = load_policy(tracker_mappo.checkpoints_dir / "best.pt", device="cpu")
    assert pol_mappo.algo == "mappo" and pol_mappo.is_swarm and pol_mappo.is_recurrent
    pol_mappo.reset_state()
    for _ in range(3):
        acts_m = pol_mappo.act_swarm(obs_d, deterministic=True)
        assert set(acts_m.keys()) == set(obs_d.keys())
        obs_d, _, terms, truncs, _ = swarm_env.step(acts_m)
        if not swarm_env.agents or all(terms.values()) or all(truncs.values()):
            obs_d, _ = swarm_env.reset(seed=1)
            pol_mappo.reset_state()
    swarm_env.close()

    # 4) Resume MAPPO from latest.pt
    cfg_mappo_res = MAPPOConfig(
        total_timesteps=192,
        num_envs=2,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        critic_type="centralized",
        use_gru=True,
        hidden_dim=32,
        gru_hidden=16,
        eval_freq=64,
        eval_episodes=1,
        device="cpu",
        seed=8,
        resume_from=str(tracker_mappo.checkpoints_dir / "latest.pt"),
    )
    res_mappo2 = train_mappo(cfg_mappo_res, scenario="E1_Calm_Standard", exp_tracker=tracker_mappo)
    assert res_mappo2["global_step"] == 192


def test_cross_dim_gru_transfer_and_real_experiment_tracker(tmp_path: Path) -> None:
    """Verify real ExperimentTracker integration and mismatched-width GRU-PPO -> SwarmActor transfer."""
    from uav_rl_lab.utils.experiment import ExperimentTracker

    cfg_src = PPOConfig(
        total_timesteps=128,
        num_envs=2,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        arch="gru",
        hidden_dim=48,
        gru_hidden=24,
        eval_freq=128,
        eval_episodes=1,
        device="cpu",
        seed=9,
    )
    tracker = ExperimentTracker(
        root_dir=tmp_path,
        algo="gru_ppo",
        tag="smoke_transfer_src",
        config=cfg_src.to_dict(),
        seed=9,
    )
    res = train_ppo(cfg_src, scenario="E1_Calm_Standard", exp_tracker=tracker)
    assert res["best_checkpoint_path"] is not None
    assert Path(res["best_checkpoint_path"]).exists()
    assert (tracker.logs_dir / "metrics.csv").exists()

    # Transfer from hidden_dim=48 GRU-PPO into hidden_dim=32 SwarmActor (mirrors v4 -> swarm_v2)
    swarm_actor = SwarmActor(obs_dim=78, act_dim=4, hidden_dim=32, use_gru=True, gru_hidden=16)
    transferred = swarm_actor.load_transfer_weights(res["best_checkpoint_path"])
    assert transferred >= 3
    tracker.finalize({"eval_reward": res["final_eval_reward"]})


def test_retnorm_and_multi_scenario_eval_smoke(tmp_path: Path) -> None:
    """Verify reward/return normalization, init_log_std, target_kl, and multi-scenario eval."""
    tracker = _MiniTracker(tmp_path / "ppo_retnorm")
    cfg = PPOConfig(
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=4,
        update_epochs=4,
        arch="res_ln_mlp",
        hidden_dim=32,
        history_len=4,
        normalize_obs=True,
        normalize_rewards=True,
        init_log_std=-0.65,
        target_kl=0.05,
        eval_scenarios=["E1_Calm_Standard", "E5_Noisy_Delayed_Sensors"],
        curriculum=True,
        domain_randomization=True,
        eval_freq=128,
        eval_episodes=1,
        checkpoint_freq=128,
        device="cpu",
        seed=11,
    )
    res = train_ppo(cfg, scenario="E1_Calm_Standard", exp_tracker=tracker)
    assert res["global_step"] == 256
    ck = tracker.load_checkpoint("best.pt")
    assert ck.get("ret_rms") is not None
    # Verify normalized value loss stays well-scaled (not 500+)
    assert res["history"][-1]["value_loss"] < 25.0

    # Verify SwarmActor transfer from history_len=4 Res-LN MLP + MAPPO normalize_rewards
    sw_tracker = _MiniTracker(tmp_path / "mappo_retnorm")
    sw_cfg = MAPPOConfig(
        total_timesteps=128,
        num_envs=2,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        critic_type="centralized",
        use_gru=True,
        hidden_dim=32,
        gru_hidden=16,
        transfer_from=str(tracker.checkpoints_dir / "best.pt"),
        normalize_rewards=True,
        init_log_std=-0.55,
        target_kl=0.05,
        eval_scenarios=["E1_Calm_Standard"],
        eval_freq=128,
        eval_episodes=1,
        device="cpu",
        seed=12,
    )
    sw_res = train_mappo(sw_cfg, scenario="E1_Calm_Standard", exp_tracker=sw_tracker)
    assert sw_res["transferred_layers"] >= 3
    assert sw_tracker.load_checkpoint("best.pt").get("ret_rms") is not None
