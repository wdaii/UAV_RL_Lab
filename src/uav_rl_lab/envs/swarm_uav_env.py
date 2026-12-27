"""PettingZoo ParallelEnv for cooperative 4-UAV 3D swarm coverage and collision avoidance."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any

from gymnasium import spaces
import numpy as np
from pettingzoo import ParallelEnv

from uav_rl_lab.envs.physics import (
    MAX_SPEED_XY,
    MAX_SPEED_Z,
    UAV_BODY_RADIUS,
    NoFlyZone,
    Obstacle,
    UAVState,
    WindField,
    check_nfz_violation,
    check_obstacle_collision,
    compute_lidar,
    min_hazard_clearance,
    obstacle_surface_distance,
    step_moving_obstacles,
    step_uav_dynamics,
)
from uav_rl_lab.envs.scenarios import get_scenario
from uav_rl_lab.types import RewardConfig, ScenarioConfig


class SwarmUAVEnv(ParallelEnv):
    """Multi-agent 3D cooperative UAV swarm environment (PettingZoo ParallelEnv).

    Default configuration uses 4 UAVs (`uav_0`..`uav_3`) simultaneously covering
    4 patrolling 3D targets while maintaining safe inter-UAV separation and
    avoiding obstacles, NFZs, and arena boundaries.

    Per-agent observation layout for `n_agents=4` (exact 78 float32 values):
      - [0:3]   own_pos_norm (3)
      - [3:6]   own_vel_norm (3)
      - [6:8]   sin_yaw, cos_yaw (2)
      - [8:10]  tilt_xy (2)
      - [10:14] last_action (4)
      - [14:18] agent_onehot (4)
      - [18:44] lidar (26)
      - [44:62] 3 nearest neighbors [rel_pos_norm(3), rel_vel_norm(3)] (18)
      - [62:78] 4 targets [rel_pos_norm(3), covered_flag(1)] (16)
    """

    metadata = {"name": "swarm_uav_3d_v0", "render_modes": ["rgb_array"]}

    def __init__(
        self,
        scenario: str | ScenarioConfig = "E1_Calm_Standard",
        reward_config: RewardConfig | None = None,
        n_agents: int = 4,
        curriculum_level: float | None = None,
        domain_randomization: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(scenario, str):
            self.base_scenario: ScenarioConfig = get_scenario(scenario, swarm=True)
        else:
            self.base_scenario = replace(scenario)

        self.reward_config: RewardConfig = (
            reward_config if reward_config is not None else RewardConfig()
        )
        self.n_agents: int = max(1, int(n_agents))
        self.n_targets: int = self.n_agents
        self.possible_agents: list[str] = [f"uav_{i}" for i in range(self.n_agents)]
        self.agents: list[str] = []
        self._agent_to_idx: dict[str, int] = {
            agent: idx for idx, agent in enumerate(self.possible_agents)
        }
        self.render_mode = render_mode

        self.curriculum_level: float = float(
            np.clip(
                self.base_scenario.curriculum_level
                if curriculum_level is None
                else curriculum_level,
                0.0,
                1.0,
            )
        )
        self.domain_randomization: bool = bool(
            self.base_scenario.domain_randomization
            if domain_randomization is None
            else domain_randomization
        )

        # General obs_dim = 40 + n_agents + 6*(n_agents - 1) + 4*n_targets (== 78 for n_agents=4)
        self.n_neighbors: int = max(0, self.n_agents - 1)
        self.obs_dim: int = (
            40 + self.n_agents + 6 * self.n_neighbors + 4 * self.n_targets
        )
        # Centralized state: agents(7*N) + targets(7*M) + wind(3) + min_sep(1)
        self.state_dim: int = 7 * self.n_agents + 7 * self.n_targets + 4

        # Cache identical Space objects per agent (required by PettingZoo parallel_api_test)
        self._observation_spaces: dict[str, spaces.Box] = {
            agent: spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
            )
            for agent in self.possible_agents
        }
        self._action_spaces: dict[str, spaces.Box] = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            for agent in self.possible_agents
        }

        self._rng: np.random.Generator = np.random.default_rng()
        self.scenario: ScenarioConfig = replace(self.base_scenario)
        self._uavs: list[UAVState] = [
            UAVState(
                pos=np.array([float(i * 4.0), 0.0, 10.0]),
                vel=np.zeros(3),
                yaw=0.0,
                tilt_xy=np.zeros(2),
                last_action=np.zeros(4),
            )
            for i in range(self.n_agents)
        ]
        self._target_positions: np.ndarray = np.zeros((self.n_targets, 3), dtype=np.float64)
        self._target_velocities: np.ndarray = np.zeros((self.n_targets, 3), dtype=np.float64)
        self._target_centers: np.ndarray = np.zeros((self.n_targets, 3), dtype=np.float64)
        self._target_radii: np.ndarray = np.full((self.n_targets, 3), 6.0, dtype=np.float64)
        self._target_phases: np.ndarray = np.zeros(self.n_targets, dtype=np.float64)
        self._target_covered: np.ndarray = np.zeros(self.n_targets, dtype=bool)
        self._obstacles: list[Obstacle] = []
        self._nfzs: list[NoFlyZone] = []
        self._wind_field: WindField = WindField()
        self._current_wind: np.ndarray = np.zeros(3, dtype=np.float64)

        self._step_count: int = 0
        self._effective_lock_radius: float = self.base_scenario.lock_radius
        self._req_high_cov_steps: int = 120
        self._high_coverage_steps: int = 0
        self._coverage_accum: float = 0.0
        self._total_uav_collisions: int = 0
        self._prev_mean_target_dist: float = 0.0
        self._prev_assigned_dists: np.ndarray = np.zeros(self.n_agents, dtype=np.float64)
        self._min_sep: float = 20.0
        self._last_reward: float = 0.0
        self._last_locked: bool = False
        self._last_collided: bool = False

        self._delay_buffers: dict[str, deque[np.ndarray]] = {
            agent: deque(maxlen=1) for agent in self.possible_agents
        }

    def observation_space(self, agent: str) -> spaces.Box:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self._action_spaces[agent]

    def set_curriculum_level(self, level: float) -> None:
        """Dynamically adjust difficulty curriculum level in [0.0, 1.0]."""
        self.curriculum_level = float(np.clip(level, 0.0, 1.0))

    def _build_episode_scenario(self) -> ScenarioConfig:
        """Apply curriculum scaling and optional domain randomization."""
        sc = replace(self.base_scenario, n_agents=self.n_agents)
        lvl = self.curriculum_level
        rng = self._rng

        if lvl < 1.0:
            if sc.n_static_obstacles > 0:
                sc.n_static_obstacles = max(
                    1, int(round(sc.n_static_obstacles * (0.25 + 0.75 * lvl)))
                )
            sc.n_moving_obstacles = int(round(sc.n_moving_obstacles * lvl))
            w_scale = 0.20 + 0.80 * lvl
            sc.wind_mean = tuple(float(w * w_scale) for w in sc.wind_mean)
            sc.wind_gust_std = float(sc.wind_gust_std * w_scale)
            sc.target_speed = float(sc.target_speed * (0.45 + 0.55 * lvl))

        self._effective_lock_radius = float(sc.lock_radius * (1.35 - 0.35 * lvl))
        base_req = min(120, int(round(0.40 * sc.max_steps)))
        self._req_high_cov_steps = max(
            30, int(round(base_req * (0.40 + 0.60 * lvl)))
        )

        if self.domain_randomization:
            dr_scale = 0.25 + 0.75 * lvl
            w_lim = 5.5 * dr_scale
            w_perturb = rng.uniform(-w_lim, w_lim, size=2)
            sc.wind_mean = (
                float(sc.wind_mean[0] + w_perturb[0]),
                float(sc.wind_mean[1] + w_perturb[1]),
                float(sc.wind_mean[2] + rng.uniform(-0.4 * dr_scale, 0.4 * dr_scale)),
            )
            sc.wind_gust_std = float(
                max(0.0, sc.wind_gust_std * rng.uniform(0.7, 1.3) + rng.uniform(0.0, 3.0 * dr_scale))
            )
            sc.drag_coeff = float(sc.drag_coeff * rng.uniform(0.75, 1.0 + 1.0 * dr_scale))
            act_lo = 1.0 - 0.36 * dr_scale
            sc.actuator_scale = float(
                np.clip(sc.actuator_scale * rng.uniform(act_lo, 1.08), 0.60, 1.15)
            )
            sc.sensor_noise_std = float(sc.sensor_noise_std + rng.uniform(0.0, 0.045 * dr_scale))
            sc.target_speed = float(sc.target_speed * rng.uniform(0.75, 1.0 + 0.55 * dr_scale))
            if not sc.corridor_mode and not sc.tight_crossing:
                sc.n_static_obstacles = int(
                    rng.integers(max(3, int(round(4 * dr_scale))), max(6, int(round(10 * dr_scale))) + 1)
                )
                if lvl >= 0.30 and rng.random() < 0.50:
                    sc.n_moving_obstacles = int(rng.integers(1, max(2, int(round(5 * dr_scale))) + 1))
                sc.n_nfz = int(rng.choice([1, 1, 2])) if lvl >= 0.35 else 1
            if sc.obs_delay_steps == 0 and lvl >= 0.45:
                sc.obs_delay_steps = int(rng.choice([0, 0, 1, 2, 3]))
            if sc.agent_fault_index < 0 and rng.random() < 0.35:
                sc.agent_fault_index = int(rng.integers(0, self.n_agents))
                sc.agent_fault_scale = float(rng.uniform(0.60, 0.85))

        return sc

    def _is_clear(
        self,
        pos: np.ndarray,
        min_clearance: float,
        obstacles: list[Obstacle],
        nfzs: list[NoFlyZone],
        extra_points: list[tuple[np.ndarray, float]] | None = None,
    ) -> bool:
        for obs in obstacles:
            if obstacle_surface_distance(pos, obs) < min_clearance:
                return False
        for nfz in nfzs:
            if float(np.hypot(pos[0] - nfz.center_xy[0], pos[1] - nfz.center_xy[1])) < nfz.radius + min_clearance:
                return False
        if extra_points:
            for pt, req in extra_points:
                if float(np.hypot(pos[0] - pt[0], pos[1] - pt[1])) < req:
                    return False
        return True

    def _spawn_world(self, sc: ScenarioConfig) -> None:
        """Spawn UAVs, multi-patrol targets, obstacles, and NFZs safely."""
        rng = self._rng
        H = sc.arena_half_size
        Z = sc.arena_height

        uav_positions: list[np.ndarray] = []
        target_centers: list[np.ndarray] = []
        obstacles: list[Obstacle] = []
        nfzs: list[NoFlyZone] = []

        if sc.tight_crossing:
            # Opposing pairs must cross a tight central bottleneck corridor
            half_n = self.n_agents // 2
            for i in range(self.n_agents):
                is_west = i < half_n
                lane = i if is_west else (i - half_n)
                lane_offset = (lane - 0.5 * (max(1, half_n) - 1)) * 7.5
                ux = (-0.68 * H if is_west else 0.68 * H) + float(rng.uniform(-2.0, 2.0))
                uy = lane_offset + float(rng.uniform(-1.5, 1.5))
                uz = float(rng.uniform(9.0, 15.0))
                uav_positions.append(np.array([ux, uy, uz], dtype=np.float64))

                # Target on opposite side forces crossing through the tight bottleneck
                tx = (0.55 * H if is_west else -0.55 * H) + float(rng.uniform(-2.0, 2.0))
                ty = -lane_offset + float(rng.uniform(-2.0, 2.0))
                tz = float(rng.uniform(9.0, 15.0))
                target_centers.append(np.array([tx, ty, tz], dtype=np.float64))

            # Build central bottleneck canyon pillars along x in [-12, +12]
            xs = np.linspace(-0.28 * H, 0.28 * H, max(3, min(5, sc.n_static_obstacles // 2)))
            for x_val in xs:
                for sign in (-1.0, 1.0):
                    r = float(rng.uniform(3.2, 4.0))
                    cy = sign * (8.5 + r)
                    obstacles.append(
                        Obstacle(
                            pos=np.array([float(x_val), float(cy), 0.0], dtype=np.float64),
                            radius=r,
                            height=float(Z * 0.90),
                            vel=np.zeros(3, dtype=np.float64),
                            kind="cylinder",
                        )
                    )

            # Flanking NFZs outside the crossing channel
            nfz_spots = [
                np.array([0.0, 21.0], dtype=np.float64),
                np.array([0.0, -21.0], dtype=np.float64),
            ]
            for idx in range(sc.n_nfz):
                c_xy = nfz_spots[idx % len(nfz_spots)] + rng.uniform(-1.5, 1.5, size=2)
                nfzs.append(
                    NoFlyZone(center_xy=c_xy, radius=float(rng.uniform(4.5, 5.5)), z_min=0.0, z_max=Z)
                )
        elif sc.corridor_mode:
            # All UAVs start on west side of S-curve canyon; targets patrol east chamber
            for i in range(self.n_agents):
                offset_y = (i - 0.5 * (self.n_agents - 1)) * 5.0
                ux = -0.74 * H + float(rng.uniform(-1.5, 1.5))
                uy = float(np.clip(offset_y, -11.0, 11.0))
                uz = float(rng.uniform(8.5, 14.5))
                uav_positions.append(np.array([ux, uy, uz], dtype=np.float64))

                tx = 0.52 * H + float(rng.uniform(-4.0, 4.0))
                ty = float(np.clip(offset_y * 1.4, -18.0, 18.0))
                tz = float(rng.uniform(8.5, 15.0))
                target_centers.append(np.array([tx, ty, tz], dtype=np.float64))

            n_pairs = max(3, min(7, sc.n_static_obstacles // 2))
            xs = np.linspace(-0.46 * H, 0.24 * H, n_pairs)
            for x_val in xs:
                y_center = 6.0 * float(np.sin(np.pi * x_val / (0.55 * H)))
                for sign in (-1.0, 1.0):
                    r = float(rng.uniform(3.0, 3.8))
                    cy = float(np.clip(y_center + sign * (11.5 + r), -H + 4.5, H - 4.5))
                    obstacles.append(
                        Obstacle(
                            pos=np.array([float(x_val), cy, 0.0], dtype=np.float64),
                            radius=r,
                            height=float(Z * 0.90),
                            vel=np.zeros(3, dtype=np.float64),
                            kind="cylinder",
                        )
                    )

            nfz_spots = [
                np.array([-0.14 * H, -17.5], dtype=np.float64),
                np.array([0.12 * H, 17.5], dtype=np.float64),
            ]
            for idx in range(sc.n_nfz):
                c_xy = nfz_spots[idx % len(nfz_spots)] + rng.uniform(-1.5, 1.5, size=2)
                nfzs.append(
                    NoFlyZone(center_xy=c_xy, radius=float(rng.uniform(4.2, 5.2)), z_min=0.0, z_max=Z)
                )
        else:
            # Standard distributed 3D swarm formation & quadrant patrol targets
            base_angle = float(rng.uniform(0.0, 2.0 * np.pi))
            ring_r = max(sc.swarm_desired_spacing * 0.95, 7.5)
            center_xy = rng.uniform(-0.22 * H, 0.22 * H, size=2)
            for i in range(self.n_agents):
                ang = base_angle + (2.0 * np.pi * i) / self.n_agents
                ux = float(np.clip(center_xy[0] + ring_r * np.cos(ang), -0.68 * H, 0.68 * H))
                uy = float(np.clip(center_xy[1] + ring_r * np.sin(ang), -0.68 * H, 0.68 * H))
                uz = float(rng.uniform(8.0, 15.0))
                uav_positions.append(np.array([ux, uy, uz], dtype=np.float64))

                t_ang = ang + float(rng.uniform(-0.45, 0.45))
                t_dist = float(rng.uniform(14.0, 22.0))
                tx = float(np.clip(t_dist * np.cos(t_ang), -0.60 * H, 0.60 * H))
                ty = float(np.clip(t_dist * np.sin(t_ang), -0.60 * H, 0.60 * H))
                tz = float(rng.uniform(8.0, 16.0))
                target_centers.append(np.array([tx, ty, tz], dtype=np.float64))

        # Initialize UAV states
        self._uavs = [
            UAVState(
                pos=pos,
                vel=np.zeros(3, dtype=np.float64),
                yaw=float(rng.uniform(-0.2, 0.2)) if self.domain_randomization else 0.0,
                tilt_xy=np.zeros(2, dtype=np.float64),
                last_action=np.zeros(4, dtype=np.float64),
                energy=0.0,
                alive=True,
            )
            for pos in uav_positions
        ]

        # Initialize patrolling targets
        self._target_centers = np.asarray(target_centers, dtype=np.float64)
        self._target_radii = np.column_stack(
            [
                rng.uniform(4.5, 7.5, size=self.n_targets),
                rng.uniform(4.5, 7.5, size=self.n_targets),
                rng.uniform(1.2, 2.5, size=self.n_targets),
            ]
        )
        self._target_phases = rng.uniform(0.0, 2.0 * np.pi, size=self.n_targets)
        self._target_positions = self._compute_targets_pos(0.0)
        self._target_velocities = np.zeros((self.n_targets, 3), dtype=np.float64)

        keepout: list[tuple[np.ndarray, float]] = [
            (pos, 5.0) for pos in uav_positions
        ] + [(self._target_positions[k], 4.5) for k in range(self.n_targets)]

        # Spawn NFZs for non-corridor worlds
        if not sc.corridor_mode and not sc.tight_crossing:
            for _ in range(sc.n_nfz):
                for _attempt in range(50):
                    r = float(rng.uniform(4.0, 5.8))
                    c_xy = rng.uniform(-0.65 * H, 0.65 * H, size=2)
                    ok = all(
                        float(np.hypot(c_xy[0] - pt[0], c_xy[1] - pt[1])) >= r + m
                        for pt, m in keepout
                    )
                    if ok and all(
                        float(np.hypot(c_xy[0] - o.center_xy[0], c_xy[1] - o.center_xy[1])) >= r + o.radius + 3.0
                        for o in nfzs
                    ):
                        nfzs.append(NoFlyZone(center_xy=c_xy, radius=r, z_min=0.0, z_max=Z))
                        break

            # Spawn static obstacles
            for idx in range(sc.n_static_obstacles):
                is_sphere = (idx % 4 == 3)
                for _attempt in range(50):
                    if is_sphere:
                        r = float(rng.uniform(1.7, 2.8))
                        pos = np.array(
                            [
                                float(rng.uniform(-0.74 * H, 0.74 * H)),
                                float(rng.uniform(-0.74 * H, 0.74 * H)),
                                float(rng.uniform(5.0, Z - 5.0)),
                            ],
                            dtype=np.float64,
                        )
                        height = 2.0 * r
                        kind = "sphere"
                    else:
                        r = float(rng.uniform(1.8, 3.4))
                        pos = np.array(
                            [
                                float(rng.uniform(-0.74 * H, 0.74 * H)),
                                float(rng.uniform(-0.74 * H, 0.74 * H)),
                                0.0,
                            ],
                            dtype=np.float64,
                        )
                        height = float(rng.uniform(11.0, Z * 0.86))
                        kind = "cylinder"

                    if self._is_clear(
                        pos,
                        r + 2.2,
                        obstacles,
                        nfzs,
                        [(pt, r + m) for pt, m in keepout],
                    ):
                        obstacles.append(
                            Obstacle(pos=pos, radius=r, height=height, vel=np.zeros(3), kind=kind)
                        )
                        break

        # Spawn moving obstacles in all modes
        for idx in range(sc.n_moving_obstacles):
            is_sphere = (idx % 2 == 0)
            for _attempt in range(40):
                r = float(rng.uniform(1.6, 2.4))
                if is_sphere:
                    pos = np.array(
                        [
                            float(rng.uniform(-0.68 * H, 0.68 * H)),
                            float(rng.uniform(-0.68 * H, 0.68 * H)),
                            float(rng.uniform(5.5, Z - 5.5)),
                        ],
                        dtype=np.float64,
                    )
                    height = 2.0 * r
                    kind = "sphere"
                    vz = float(rng.uniform(-0.5, 0.5))
                else:
                    pos = np.array(
                        [
                            float(rng.uniform(-0.68 * H, 0.68 * H)),
                            float(rng.uniform(-0.68 * H, 0.68 * H)),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    height = float(rng.uniform(12.0, Z * 0.78))
                    kind = "cylinder"
                    vz = 0.0

                if self._is_clear(
                    pos,
                    r + 2.5,
                    obstacles,
                    nfzs,
                    [(pt, r + m + 1.5) for pt, m in keepout],
                ):
                    ang_v = float(rng.uniform(0.0, 2.0 * np.pi))
                    spd = float(rng.uniform(1.4, 3.0))
                    vel = np.array([spd * np.cos(ang_v), spd * np.sin(ang_v), vz], dtype=np.float64)
                    obstacles.append(
                        Obstacle(pos=pos, radius=r, height=height, vel=vel, kind=kind)
                    )
                    break

        self._obstacles = obstacles
        self._nfzs = nfzs

    def _compute_targets_pos(self, t_sec: float) -> np.ndarray:
        """Compute smooth patrolling positions for all targets at time t_sec."""
        H = self.scenario.arena_half_size
        Z = self.scenario.arena_height
        out = np.empty((self.n_targets, 3), dtype=np.float64)
        for k in range(self.n_targets):
            r_mean = max(3.0, 0.5 * (self._target_radii[k, 0] + self._target_radii[k, 1]))
            omega = self.scenario.target_speed / r_mean
            theta = self._target_phases[k] + omega * t_sec
            x = self._target_centers[k, 0] + self._target_radii[k, 0] * np.cos(theta)
            y = self._target_centers[k, 1] + self._target_radii[k, 1] * np.sin(theta)
            z = self._target_centers[k, 2] + self._target_radii[k, 2] * np.sin(1.4 * theta)
            out[k, 0] = float(np.clip(x, -0.78 * H, 0.78 * H))
            out[k, 1] = float(np.clip(y, -0.78 * H, 0.78 * H))
            out[k, 2] = float(np.clip(z, 4.5, Z - 4.5))
        return out

    def _step_targets(self) -> None:
        """Advance all swarm targets according to patrol / evasive dynamics."""
        sc = self.scenario
        dt = sc.dt
        prev = self._target_positions.copy()
        t_sec = self._step_count * dt

        if sc.target_mode == "static":
            self._target_velocities[:] = 0.0
            return

        new_pos = self._compute_targets_pos(t_sec)
        # Add mild evasive weaving if high-speed evasive scenario
        if sc.target_mode == "evasive" or sc.target_speed >= 3.5:
            H = sc.arena_half_size
            Z = sc.arena_height
            for k in range(self.n_targets):
                dists = [float(np.linalg.norm(self._target_positions[k] - u.pos)) for u in self._uavs]
                nearest_idx = int(np.argmin(dists))
                away = self._target_positions[k] - self._uavs[nearest_idx].pos
                dn = float(np.linalg.norm(away))
                if 1e-4 < dn < 12.0:
                    shift = (away / dn) * (0.35 * sc.target_speed * dt)
                    new_pos[k] = new_pos[k] + shift
                    new_pos[k, 0] = float(np.clip(new_pos[k, 0], -0.78 * H, 0.78 * H))
                    new_pos[k, 1] = float(np.clip(new_pos[k, 1], -0.78 * H, 0.78 * H))
                    new_pos[k, 2] = float(np.clip(new_pos[k, 2], 4.5, Z - 4.5))

        self._target_positions = new_pos
        self._target_velocities = (self._target_positions - prev) / max(dt, 1e-6)

    def _compute_distance_metrics(self) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray]:
        """Compute agent-target distance matrix, min_sep, target_covered, mean_target_dist, greedy assigned dists."""
        uav_pos = np.array([u.pos for u in self._uavs], dtype=np.float64)  # (N, 3)

        # Pairwise UAV separation
        min_sep = 20.0
        if self.n_agents >= 2:
            min_sep = float("inf")
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    d = float(np.linalg.norm(uav_pos[i] - uav_pos[j]))
                    if d < min_sep:
                        min_sep = d

        # Agent-to-target distances (N, M)
        diff = uav_pos[:, None, :] - self._target_positions[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)  # (N, M)

        # A target is covered if any alive UAV is within effective_lock_radius
        alive_mask = np.array([u.alive for u in self._uavs], dtype=bool)
        if np.any(alive_mask):
            min_dist_per_target = np.min(dist_mat[alive_mask], axis=0)
        else:
            min_dist_per_target = np.min(dist_mat, axis=0)
        covered = min_dist_per_target <= self._effective_lock_radius
        mean_target_dist = float(np.mean(min_dist_per_target))

        # Greedy 1-to-1 assignment distances for encouraging cooperative spread
        assigned_dists = np.zeros(self.n_agents, dtype=np.float64)
        used_agents: set[int] = set()
        used_targets: set[int] = set()
        pairs = sorted(
            ((float(dist_mat[i, k]), i, k) for i in range(self.n_agents) for k in range(self.n_targets)),
            key=lambda x: x[0],
        )
        for d_val, i, k in pairs:
            if i not in used_agents and k not in used_targets:
                assigned_dists[i] = d_val
                used_agents.add(i)
                used_targets.add(k)
        for i in range(self.n_agents):
            if i not in used_agents:
                assigned_dists[i] = float(np.min(dist_mat[i]))

        return dist_mat, float(min_sep), covered, mean_target_dist, assigned_dists

    def _compute_agent_raw_obs(self, idx: int) -> np.ndarray:
        """Build per-agent observation vector (exact 78 float32 values when n_agents=4)."""
        sc = self.scenario
        H = sc.arena_half_size
        Z = sc.arena_height
        pos_scale = np.array([H, H, Z], dtype=np.float64)
        vel_scale = np.array([MAX_SPEED_XY, MAX_SPEED_XY, MAX_SPEED_Z], dtype=np.float64)

        uav = self._uavs[idx]
        lidar = compute_lidar(
            pos=uav.pos,
            yaw=uav.yaw,
            obstacles=self._obstacles,
            nfzs=self._nfzs,
            arena_half_size=H,
            arena_height=Z,
            max_range=sc.lidar_max_range,
        )

        obs = np.empty(self.obs_dim, dtype=np.float32)
        c = 0
        obs[c : c + 3] = (uav.pos / pos_scale).astype(np.float32)
        c += 3
        obs[c : c + 3] = (uav.vel / vel_scale).astype(np.float32)
        c += 3
        obs[c] = np.float32(np.sin(uav.yaw))
        obs[c + 1] = np.float32(np.cos(uav.yaw))
        c += 2
        obs[c : c + 2] = uav.tilt_xy.astype(np.float32)
        c += 2
        obs[c : c + 4] = uav.last_action.astype(np.float32)
        c += 4

        # Agent one-hot encoding
        onehot = np.zeros(self.n_agents, dtype=np.float32)
        onehot[idx] = 1.0
        obs[c : c + self.n_agents] = onehot
        c += self.n_agents

        # 26-ray LiDAR
        lidar_start = c
        obs[c : c + 26] = lidar
        c += 26

        # Nearest neighbors sorted by Euclidean distance: rel_pos_norm(3) + rel_vel_norm(3)
        others = [
            (float(np.linalg.norm(self._uavs[j].pos - uav.pos)), j)
            for j in range(self.n_agents)
            if j != idx
        ]
        others.sort(key=lambda pair: pair[0])
        for _, j in others[: self.n_neighbors]:
            other = self._uavs[j]
            obs[c : c + 3] = ((other.pos - uav.pos) / pos_scale).astype(np.float32)
            obs[c + 3 : c + 6] = ((other.vel - uav.vel) / vel_scale).astype(np.float32)
            c += 6

        # Targets: rel_pos_norm(3) + covered_flag(1)
        for k in range(self.n_targets):
            obs[c : c + 3] = ((self._target_positions[k] - uav.pos) / pos_scale).astype(np.float32)
            obs[c + 3] = np.float32(1.0 if self._target_covered[k] else 0.0)
            c += 4

        if sc.sensor_noise_std > 0.0:
            noise = self._rng.normal(0.0, sc.sensor_noise_std, size=self.obs_dim).astype(
                np.float32
            )
            # Keep last_action, agent one-hot, and covered flags noise-free
            noise[10:14] = 0.0
            noise[14 : 14 + self.n_agents] = 0.0
            target_base = lidar_start + 26 + 6 * self.n_neighbors
            for k in range(self.n_targets):
                noise[target_base + 4 * k + 3] = 0.0
            obs = obs + noise
            obs[lidar_start : lidar_start + 26] = np.clip(
                obs[lidar_start : lidar_start + 26], 0.0, 1.0
            )

        return obs

    def _get_observations(
        self, agent_list: list[str], reset_buffers: bool = False
    ) -> dict[str, np.ndarray]:
        delay_len = max(0, int(self.scenario.obs_delay_steps)) + 1
        obs_dict: dict[str, np.ndarray] = {}
        for agent in agent_list:
            idx = self._agent_to_idx[agent]
            raw = self._compute_agent_raw_obs(idx)
            if reset_buffers:
                buf: deque[np.ndarray] = deque(maxlen=delay_len)
                for _ in range(delay_len):
                    buf.append(raw.copy())
                self._delay_buffers[agent] = buf
            else:
                self._delay_buffers[agent].append(raw)
            obs_dict[agent] = self._delay_buffers[agent][0].astype(np.float32, copy=True)
        return obs_dict

    def state(self) -> np.ndarray:
        """Return flat float32 global centralized state for MAPPO critic."""
        sc = self.scenario
        H = sc.arena_half_size
        Z = sc.arena_height
        pos_scale = np.array([H, H, Z], dtype=np.float64)
        vel_scale = np.array([MAX_SPEED_XY, MAX_SPEED_XY, MAX_SPEED_Z], dtype=np.float64)

        out = np.empty(self.state_dim, dtype=np.float32)
        c = 0
        for u in self._uavs:
            out[c : c + 3] = (u.pos / pos_scale).astype(np.float32)
            out[c + 3 : c + 6] = (u.vel / vel_scale).astype(np.float32)
            out[c + 6] = np.float32(1.0 if u.alive else 0.0)
            c += 7

        for k in range(self.n_targets):
            out[c : c + 3] = (self._target_positions[k] / pos_scale).astype(np.float32)
            out[c + 3 : c + 6] = (self._target_velocities[k] / vel_scale).astype(np.float32)
            out[c + 6] = np.float32(1.0 if self._target_covered[k] else 0.0)
            c += 7

        out[c : c + 3] = (self._current_wind / 10.0).astype(np.float32)
        out[c + 3] = np.float32(min(self._min_sep / 20.0, 2.0))
        return out

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            for idx, agent in enumerate(self.possible_agents):
                self._action_spaces[agent].seed(int(seed) + idx)

        self.scenario = self._build_episode_scenario()
        self.agents = list(self.possible_agents)
        self._spawn_world(self.scenario)

        self._wind_field = WindField(
            wind_mean=self.scenario.wind_mean,
            gust_std=self.scenario.wind_gust_std,
            ou_theta=self.scenario.wind_ou_theta,
        )
        self._wind_field.reset(self._rng)
        self._current_wind = self._wind_field.sample(
            np.mean([u.pos for u in self._uavs], axis=0)
        )

        self._step_count = 0
        self._high_coverage_steps = 0
        self._coverage_accum = 0.0
        self._total_uav_collisions = 0
        self._last_reward = 0.0
        self._last_locked = False
        self._last_collided = False

        _, min_sep, covered, mean_target_dist, assigned_dists = (
            self._compute_distance_metrics()
        )
        self._min_sep = min_sep
        self._target_covered = covered
        self._prev_mean_target_dist = mean_target_dist
        self._prev_assigned_dists = assigned_dists

        obs = self._get_observations(self.agents, reset_buffers=True)
        coverage_ratio = float(np.mean(self._target_covered))
        infos: dict[str, dict[str, Any]] = {
            agent: {
                "success": False,
                "collided": False,
                "uav_collided": False,
                "nfz_violated": False,
                "out_of_bounds": False,
                "mean_target_dist": float(mean_target_dist),
                "coverage_ratio": coverage_ratio,
                "min_sep": float(min_sep),
                "energy_step": 0.0,
                "jerk_step": 0.0,
                "uav_collisions_step": 0,
            }
            for agent in self.agents
        }
        return obs, infos

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        active_agents = list(self.agents)
        if not active_agents:
            return {}, {}, {}, {}, {}

        sc = self.scenario
        rc = self.reward_config
        self._step_count += 1

        # 1. Step wind field & each UAV's dynamics (including per-agent actuator fault if set)
        self._wind_field.step(sc.dt, self._rng)
        energy_steps = np.zeros(self.n_agents, dtype=np.float64)
        jerk_steps = np.zeros(self.n_agents, dtype=np.float64)
        wind_samples: list[np.ndarray] = []

        for agent in active_agents:
            i = self._agent_to_idx[agent]
            act = actions.get(agent, np.zeros(4, dtype=np.float32))
            w_i = self._wind_field.sample(self._uavs[i].pos)
            wind_samples.append(w_i)

            act_scale = sc.actuator_scale
            if sc.agent_fault_index == i:
                act_scale = sc.actuator_scale * sc.agent_fault_scale

            new_state, e_step, j_step = step_uav_dynamics(
                state=self._uavs[i],
                action=act,
                wind=w_i,
                dt=sc.dt,
                drag_coeff=sc.drag_coeff,
                actuator_scale=act_scale,
            )
            self._uavs[i] = new_state
            energy_steps[i] = e_step
            jerk_steps[i] = j_step

        self._current_wind = (
            np.mean(wind_samples, axis=0) if wind_samples else np.zeros(3, dtype=np.float64)
        )

        # 2. Step moving obstacles and patrolling targets
        step_moving_obstacles(self._obstacles, sc.dt, sc.arena_half_size, sc.arena_height)
        self._step_targets()

        # 3. Pairwise UAV separation & UAV-UAV collision handling
        rewards = np.zeros(self.n_agents, dtype=np.float64)
        uav_collisions_step = 0
        any_uav_collided = False
        coll_dist = sc.swarm_collision_dist
        safe_dist = max(sc.swarm_min_safe_dist, coll_dist + 0.5)

        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                delta = self._uavs[i].pos - self._uavs[j].pos
                dist = float(np.linalg.norm(delta))
                if dist < coll_dist:
                    uav_collisions_step += 1
                    any_uav_collided = True
                    rewards[i] += rc.swarm_collision_penalty
                    rewards[j] += rc.swarm_collision_penalty
                    # Gentle elastic separation push so overlapping drones separate cleanly
                    if dist > 1e-4:
                        normal = delta / dist
                    else:
                        normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    push = 0.5 * (coll_dist - dist + 0.15) * normal
                    self._uavs[i].pos = self._uavs[i].pos + push
                    self._uavs[j].pos = self._uavs[j].pos - push
                elif dist < safe_dist:
                    prox = 1.0 - (dist - coll_dist) / (safe_dist - coll_dist)
                    pen = rc.swarm_separation_penalty * prox
                    rewards[i] -= pen
                    rewards[j] -= pen

        self._total_uav_collisions += uav_collisions_step

        # 4. Compute coverage & distance metrics
        _, min_sep, covered, mean_target_dist, assigned_dists = (
            self._compute_distance_metrics()
        )
        self._min_sep = min_sep
        self._target_covered = covered
        coverage_ratio = float(np.mean(covered))
        self._coverage_accum += coverage_ratio
        if coverage_ratio >= 0.75:
            self._high_coverage_steps += 1

        # Cooperative progress + formation + coverage shaping
        team_progress = self._prev_mean_target_dist - mean_target_dist
        all_covered = bool(np.all(covered))
        formation_ok = (min_sep >= safe_dist)

        for i in range(self.n_agents):
            indiv_progress = self._prev_assigned_dists[i] - assigned_dists[i]
            rewards[i] += rc.progress_weight * (0.65 * indiv_progress + 0.35 * team_progress)
            rewards[i] += rc.swarm_coverage_bonus * coverage_ratio
            if all_covered:
                rewards[i] += rc.swarm_all_covered_bonus
            if formation_ok:
                rewards[i] += rc.swarm_formation_bonus * 0.25

            # Control effort, smoothness, and time penalties
            rewards[i] -= rc.energy_weight * energy_steps[i]
            rewards[i] -= rc.jerk_weight * jerk_steps[i]
            rewards[i] -= rc.time_penalty

        self._prev_mean_target_dist = mean_target_dist
        self._prev_assigned_dists = assigned_dists

        # 5. Individual safety checks (OOB, obstacle/ground collision, NFZ violation)
        H = sc.arena_half_size
        Z = sc.arena_height
        any_collided = False
        any_nfz = False
        any_oob = False

        for i in range(self.n_agents):
            pos = self._uavs[i].pos
            if (
                abs(pos[0]) > H
                or abs(pos[1]) > H
                or pos[2] > Z
                or pos[2] < 0.0
            ):
                any_oob = True
                self._uavs[i].alive = False
                rewards[i] += rc.out_of_bounds_penalty
                continue

            if pos[2] <= UAV_BODY_RADIUS or check_obstacle_collision(
                pos, self._obstacles, UAV_BODY_RADIUS
            ):
                any_collided = True
                self._uavs[i].alive = False
                rewards[i] += rc.collision_penalty
                continue

            if check_nfz_violation(pos, self._nfzs, body_radius=0.0):
                any_nfz = True
                self._uavs[i].alive = False
                rewards[i] += rc.nfz_penalty
                continue

            clearance = min_hazard_clearance(pos, self._obstacles, self._nfzs, UAV_BODY_RADIUS)
            if clearance < 2.5:
                rewards[i] -= rc.near_obstacle_penalty * (1.0 - max(0.0, clearance) / 2.5)

        # 6. Episode termination / truncation & cooperative success criteria
        fatal_crash = any_collided or any_nfz or any_oob
        mission_success = False
        terminated_all = False
        truncated_all = False

        if fatal_crash or self._total_uav_collisions >= 5:
            terminated_all = True
        elif (
            self._high_coverage_steps >= self._req_high_cov_steps
            and self._total_uav_collisions == 0
        ):
            mission_success = True
            terminated_all = True
            rewards += 0.5 * rc.landing_success_bonus
        elif self._step_count >= sc.max_steps:
            truncated_all = True
            mean_cov = self._coverage_accum / max(1, self._step_count)
            if self._total_uav_collisions == 0 and mean_cov >= 0.55:
                mission_success = True
                rewards += 0.25 * rc.landing_success_bonus

        self._last_reward = float(np.mean(rewards))
        self._last_locked = bool(coverage_ratio >= 0.75)
        self._last_collided = bool(fatal_crash or any_uav_collided)

        obs_dict = self._get_observations(active_agents, reset_buffers=False)
        rew_dict = {agent: float(rewards[self._agent_to_idx[agent]]) for agent in active_agents}
        term_dict = {agent: bool(terminated_all) for agent in active_agents}
        trunc_dict = {agent: bool(truncated_all) for agent in active_agents}
        info_dict = {
            agent: {
                "success": bool(mission_success),
                "collided": bool(any_collided),
                "uav_collided": bool(any_uav_collided),
                "nfz_violated": bool(any_nfz),
                "out_of_bounds": bool(any_oob),
                "mean_target_dist": float(mean_target_dist),
                "coverage_ratio": float(coverage_ratio),
                "min_sep": float(min_sep),
                "energy_step": float(energy_steps[self._agent_to_idx[agent]]),
                "jerk_step": float(jerk_steps[self._agent_to_idx[agent]]),
                "uav_collisions_step": int(uav_collisions_step),
            }
            for agent in active_agents
        }

        if terminated_all or truncated_all:
            self.agents = []

        return obs_dict, rew_dict, term_dict, trunc_dict, info_dict

    def get_render_state(self) -> dict[str, Any]:
        """Return immutable snapshot dict matching SingleUAVEnv.get_render_state() schema."""
        uav_pos = np.asarray([u.pos for u in self._uavs], dtype=np.float32).reshape(self.n_agents, 3)
        uav_vel = np.asarray([u.vel for u in self._uavs], dtype=np.float32).reshape(self.n_agents, 3)
        uav_yaws = np.asarray([u.yaw for u in self._uavs], dtype=np.float32).reshape(self.n_agents)
        uav_tilts = np.asarray([u.tilt_xy for u in self._uavs], dtype=np.float32).reshape(self.n_agents, 2)
        uav_energies = np.asarray([u.energy for u in self._uavs], dtype=np.float32).reshape(self.n_agents)
        uav_alive = np.asarray([u.alive for u in self._uavs], dtype=bool).reshape(self.n_agents)
        return {
            "arena_half_size": float(self.scenario.arena_half_size),
            "arena_height": float(self.scenario.arena_height),
            "step": int(self._step_count),
            "phase": "swarm_track",
            "scenario_name": str(self.scenario.name),
            "uav_positions": uav_pos.copy(),
            "uav_velocities": uav_vel.copy(),
            "uav_yaws": uav_yaws.copy(),
            "uav_tilts": uav_tilts.copy(),
            "uav_energies": uav_energies.copy(),
            "uav_alive": uav_alive.copy(),
            "target_positions": self._target_positions.astype(np.float32).reshape(self.n_targets, 3).copy(),
            "target_covered": self._target_covered.astype(bool).copy(),
            "landing_pad": np.zeros(3, dtype=np.float32),
            "obstacles": [
                {
                    "pos": obs.pos.astype(np.float32).copy(),
                    "radius": float(obs.radius),
                    "height": float(obs.height),
                    "kind": str(obs.kind),
                    "moving": bool(float(np.linalg.norm(obs.vel)) > 1e-6),
                }
                for obs in self._obstacles
            ],
            "nfzs": [
                {
                    "center_xy": nfz.center_xy.astype(np.float32).copy(),
                    "radius": float(nfz.radius),
                    "z_min": float(nfz.z_min),
                    "z_max": float(nfz.z_max),
                }
                for nfz in self._nfzs
            ],
            "wind": self._current_wind.astype(np.float32).reshape(3).copy(),
            "reward": float(self._last_reward),
            "locked": bool(self._last_locked),
            "collided": bool(self._last_collided),
            "min_sep": float(self._min_sep),
            "coverage_ratio": float(np.mean(self._target_covered)),
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return np.zeros((64, 64, 3), dtype=np.uint8)
        return None

    def close(self) -> None:
        return None
