"""RL algorithms, neural networks, unified policy loader, and classical baselines."""

from __future__ import annotations

from uav_rl_lab.algos.baselines import (
    HeuristicSwarmPolicy,
    PDControllerSinglePolicy,
    RandomSinglePolicy,
    RandomSwarmPolicy,
)
from uav_rl_lab.algos.mappo import MAPPOConfig, train_mappo
from uav_rl_lab.algos.networks import (
    CentralizedCritic,
    DeterministicActor,
    GRUActorCritic,
    LoadedPolicy,
    MLPActorCritic,
    RunningMeanStd,
    SquashedGaussianActor,
    SwarmActor,
    TwinQCritic,
    load_policy,
)
from uav_rl_lab.algos.ppo import PPOConfig, train_ppo
from uav_rl_lab.algos.sac import ReplayBuffer, SACConfig, train_sac
from uav_rl_lab.algos.td3 import TD3Config, train_td3

__all__ = [
    # Networks & loader
    "RunningMeanStd",
    "MLPActorCritic",
    "GRUActorCritic",
    "SquashedGaussianActor",
    "TwinQCritic",
    "DeterministicActor",
    "SwarmActor",
    "CentralizedCritic",
    "LoadedPolicy",
    "load_policy",
    # Baselines
    "RandomSinglePolicy",
    "PDControllerSinglePolicy",
    "RandomSwarmPolicy",
    "HeuristicSwarmPolicy",
    # Trainers & configs
    "PPOConfig",
    "train_ppo",
    "SACConfig",
    "ReplayBuffer",
    "train_sac",
    "TD3Config",
    "train_td3",
    "MAPPOConfig",
    "train_mappo",
]
