"""Public exports for 3D Single-UAV and 4-UAV Swarm environments and scenarios."""

from __future__ import annotations

from uav_rl_lab.envs.missions import (
    DRONE_COLORS,
    MISSION_CATALOG,
    TASK_KIND_ICONS,
    TASK_KIND_LABELS,
    DroneMissionPlan,
    MissionBlueprint,
    MissionTask,
    MovingTargetSpec,
    build_custom_mission,
    get_mission,
    list_missions,
    run_benchmark_episode_for_web3d,
    run_mission_episode,
)
from uav_rl_lab.envs.physics import LIDAR_DIRS
from uav_rl_lab.envs.scenarios import (
    SINGLE_SCENARIOS,
    SWARM_SCENARIOS,
    get_scenario,
    list_scenarios,
)
from uav_rl_lab.envs.single_uav_env import SingleUAVEnv, make_single_env
from uav_rl_lab.envs.swarm_uav_env import SwarmUAVEnv

__all__ = [
    "SingleUAVEnv",
    "SwarmUAVEnv",
    "make_single_env",
    "get_scenario",
    "list_scenarios",
    "SINGLE_SCENARIOS",
    "SWARM_SCENARIOS",
    "LIDAR_DIRS",
    "DRONE_COLORS",
    "MISSION_CATALOG",
    "TASK_KIND_ICONS",
    "TASK_KIND_LABELS",
    "MissionTask",
    "DroneMissionPlan",
    "MovingTargetSpec",
    "MissionBlueprint",
    "list_missions",
    "get_mission",
    "build_custom_mission",
    "run_mission_episode",
    "run_benchmark_episode_for_web3d",
]
