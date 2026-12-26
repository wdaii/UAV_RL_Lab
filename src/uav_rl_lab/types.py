"""Shared dataclasses and serialization contracts across UAV_RL_Lab modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RewardConfig:
    """Modular reward weights for both Single-UAV and 4-UAV Swarm environments."""

    progress_weight: float = 4.0
    target_track_bonus: float = 1.5
    landing_progress_weight: float = 5.0
    landing_success_bonus: float = 120.0
    hard_landing_penalty: float = -35.0
    collision_penalty: float = -80.0
    nfz_penalty: float = -40.0
    out_of_bounds_penalty: float = -60.0
    energy_weight: float = 0.04
    jerk_weight: float = 0.06
    time_penalty: float = 0.05
    near_obstacle_penalty: float = 0.8
    # Swarm-specific weights
    swarm_separation_penalty: float = 2.0
    swarm_collision_penalty: float = -100.0
    swarm_formation_bonus: float = 0.8
    swarm_coverage_bonus: float = 2.5
    swarm_all_covered_bonus: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ScenarioConfig:
    """Configuration defining a 3D UAV scenario or stress-test environment."""

    name: str = "E1_Calm_Standard"
    description: str = "Standart sakin 3D ortam: orta engel, yörünge hedefi ve hassas iniş."
    arena_half_size: float = 40.0
    arena_height: float = 30.0
    max_steps: int = 400
    dt: float = 0.1
    n_agents: int = 1
    n_static_obstacles: int = 6
    n_moving_obstacles: int = 0
    n_nfz: int = 1
    wind_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_gust_std: float = 0.0
    wind_ou_theta: float = 0.35
    target_mode: str = "orbit"  # "static", "orbit", "evasive", "multi_patrol"
    target_speed: float = 2.2
    landing_phase_enabled: bool = True
    track_steps_required: int = 80
    sensor_noise_std: float = 0.0
    obs_delay_steps: int = 0
    actuator_scale: float = 1.0
    drag_coeff: float = 0.18
    corridor_mode: bool = False
    tight_crossing: bool = False
    agent_fault_index: int = -1
    agent_fault_scale: float = 0.65
    domain_randomization: bool = False
    curriculum_level: float = 1.0
    lidar_max_range: float = 20.0
    lock_radius: float = 4.5
    landing_radius: float = 2.5
    safe_landing_speed: float = 2.2
    swarm_min_safe_dist: float = 3.0
    swarm_collision_dist: float = 1.2
    swarm_desired_spacing: float = 7.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["wind_mean"] = list(self.wind_mean)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenarioConfig":
        d = dict(data)
        if "wind_mean" in d and isinstance(d["wind_mean"], list):
            d["wind_mean"] = tuple(float(x) for x in d["wind_mean"])
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EvalEpisodeResult:
    """Per-episode evaluation metrics for Single-UAV or Swarm stress tests."""

    scenario: str
    seed: int
    total_reward: float
    episode_length: int
    success: bool
    collided: bool
    nfz_violated: bool
    out_of_bounds: bool
    mean_target_dist: float
    track_ratio: float
    landing_error: float = float("nan")
    landing_speed: float = float("nan")
    energy_used: float = 0.0
    action_jerk: float = 0.0
    swarm_min_sep: float = float("nan")
    swarm_coverage_ratio: float = float("nan")
    swarm_uav_collisions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioEvalSummary:
    """Aggregated scenario evaluation summary with 95% bootstrap confidence intervals."""

    scenario: str
    n_episodes: int
    reward_mean: float
    reward_ci_low: float
    reward_ci_high: float
    success_rate: float
    success_ci_low: float
    success_ci_high: float
    collision_rate: float
    nfz_rate: float
    oob_rate: float
    mean_target_dist: float
    track_ratio: float
    landing_error_mean: float
    energy_mean: float
    jerk_mean: float
    swarm_coverage_mean: float
    swarm_min_sep_mean: float
    swarm_uav_collision_rate: float
    inference_ms_per_step: float
    dominant_failure_mode: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
