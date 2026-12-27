"""Gymnasium 3D Single-UAV tracking, obstacle/NFZ avoidance, and precision landing environment."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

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


class SingleUAVEnv(gym.Env):
    """3D Single-UAV Gymnasium environment supporting E1-E7 stress scenarios.

    Mission flow:
      1. Track phase (`phase == "track"`): pursue and stay within `lock_radius`
         of the 3D moving target while avoiding static/moving obstacles, NFZs,
         and arena boundaries. Accumulate `track_steps` while locked on.
      2. Landing phase (`phase == "landing"`): once `track_steps >= required`,
         if `landing_phase_enabled` is True, navigate to the landing pad and
         touch down within `landing_radius` (`z <= 0.75`) at speed <= `safe_landing_speed`.
         If `landing_phase_enabled` is False, mission succeeds upon track completion.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}
    BASE_OBS_DIM: int = 50

    def __init__(
        self,
        scenario: str | ScenarioConfig = "E1_Calm_Standard",
        reward_config: RewardConfig | None = None,
        history_len: int = 1,
        curriculum_level: float | None = None,
        domain_randomization: bool | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(scenario, str):
            self.base_scenario: ScenarioConfig = get_scenario(scenario, swarm=False)
        else:
            self.base_scenario = replace(scenario)

        self.reward_config: RewardConfig = (
            reward_config if reward_config is not None else RewardConfig()
        )
        self.history_len: int = max(1, int(history_len))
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
        self.render_mode = render_mode

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-20.0,
            high=20.0,
            shape=(self.BASE_OBS_DIM * self.history_len,),
            dtype=np.float32,
        )

        # Episode-scoped runtime state (populated in reset)
        self.scenario: ScenarioConfig = replace(self.base_scenario)
        self._uav: UAVState = UAVState(
            pos=np.array([0.0, 0.0, 10.0]),
            vel=np.zeros(3),
            yaw=0.0,
            tilt_xy=np.zeros(2),
            last_action=np.zeros(4),
        )
        self._target_pos: np.ndarray = np.array([15.0, 0.0, 10.0], dtype=np.float64)
        self._target_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._target_center: np.ndarray = np.array([0.0, 0.0, 11.0], dtype=np.float64)
        self._target_orbit_radius: np.ndarray = np.array([12.0, 9.0, 2.5], dtype=np.float64)
        self._target_phase: float = 0.0
        self._landing_pad: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._obstacles: list[Obstacle] = []
        self._nfzs: list[NoFlyZone] = []
        self._wind_field: WindField = WindField()
        self._current_wind: np.ndarray = np.zeros(3, dtype=np.float64)

        self._step_count: int = 0
        self._phase: str = "track"
        self._track_steps: int = 0
        self._effective_track_steps_req: int = self.base_scenario.track_steps_required
        self._effective_lock_radius: float = self.base_scenario.lock_radius
        self._effective_landing_radius: float = self.base_scenario.landing_radius
        self._effective_safe_landing_speed: float = self.base_scenario.safe_landing_speed
        self._prev_goal_dist: float = 0.0

        self._last_reward: float = 0.0
        self._last_locked: bool = False
        self._last_collided: bool = False

        self._delay_buffer: deque[np.ndarray] = deque(maxlen=1)
        self._history_buffer: deque[np.ndarray] = deque(maxlen=self.history_len)

    def set_curriculum_level(self, level: float) -> None:
        """Dynamically adjust difficulty curriculum level in [0.0, 1.0]."""
        self.curriculum_level = float(np.clip(level, 0.0, 1.0))

    def _build_episode_scenario(self) -> ScenarioConfig:
        """Apply curriculum scaling and optional domain randomization for this episode."""
        sc = replace(self.base_scenario)
        lvl = self.curriculum_level
        rng = self.np_random

        # Curriculum scaling (exact identity when lvl == 1.0)
        if lvl < 1.0:
            if sc.n_static_obstacles > 0:
                sc.n_static_obstacles = max(
                    1, int(round(sc.n_static_obstacles * (0.25 + 0.75 * lvl)))
                )
            sc.n_moving_obstacles = int(round(sc.n_moving_obstacles * lvl))
            w_scale = 0.20 + 0.80 * lvl
            sc.wind_mean = tuple(float(w * w_scale) for w in sc.wind_mean)
            sc.wind_gust_std = float(sc.wind_gust_std * w_scale)
            sc.target_speed = float(sc.target_speed * (0.40 + 0.60 * lvl))

        if lvl >= 1.0:
            self._effective_track_steps_req = max(1, int(sc.track_steps_required))
        else:
            self._effective_track_steps_req = max(
                1, int(round(sc.track_steps_required * (0.35 + 0.65 * lvl)))
            )
        self._effective_lock_radius = float(sc.lock_radius * (1.40 - 0.40 * lvl))
        self._effective_landing_radius = float(sc.landing_radius * (1.40 - 0.40 * lvl))
        self._effective_safe_landing_speed = float(
            sc.safe_landing_speed * (1.30 - 0.30 * lvl)
        )

        # Domain randomization around the scenario nominal parameters (scaled by curriculum level)
        if self.domain_randomization:
            dr_scale = 0.25 + 0.75 * lvl
            # Keep 20% mild/clean anchor episodes so nominal E1 precision stays sharp
            if rng.random() < 0.20:
                w_perturb = rng.uniform(-1.5, 1.5, size=2)
                sc.wind_mean = (
                    float(sc.wind_mean[0] + w_perturb[0]),
                    float(sc.wind_mean[1] + w_perturb[1]),
                    0.0,
                )
                sc.wind_gust_std = float(rng.uniform(0.0, 0.8))
                sc.sensor_noise_std = float(rng.uniform(0.0, 0.01))
                sc.obs_delay_steps = 0
                if not sc.corridor_mode:
                    sc.n_static_obstacles = int(rng.integers(5, 9))
                    sc.n_moving_obstacles = int(rng.integers(0, 2))
                    sc.n_nfz = 1
            else:
                w_lim = 6.5 * dr_scale
                w_perturb = rng.uniform(-w_lim, w_lim, size=2)
                sc.wind_mean = (
                    float(sc.wind_mean[0] + w_perturb[0]),
                    float(sc.wind_mean[1] + w_perturb[1]),
                    float(sc.wind_mean[2] + rng.uniform(-0.45 * dr_scale, 0.45 * dr_scale)),
                )
                sc.wind_gust_std = float(
                    max(0.0, sc.wind_gust_std * rng.uniform(0.7, 1.3) + rng.uniform(0.0, 3.5 * dr_scale))
                )
                sc.drag_coeff = float(
                    sc.drag_coeff * rng.uniform(0.75, 1.0 + 1.30 * dr_scale)
                )
                act_lo = 1.0 - 0.42 * dr_scale
                sc.actuator_scale = float(
                    np.clip(sc.actuator_scale * rng.uniform(act_lo, 1.10), 0.56, 1.15)
                )
                sc.target_speed = float(sc.target_speed * rng.uniform(0.80, 1.0 + 0.90 * dr_scale))
                if lvl >= 0.35 and sc.target_mode == "orbit" and rng.random() < 0.35:
                    sc.target_mode = "evasive"
                # Randomize obstacle density & moving hazards (keeping E6 canyon OOD unseen)
                if not sc.corridor_mode:
                    sc.n_static_obstacles = int(
                        rng.integers(max(4, int(round(5 * dr_scale))), max(7, int(round(13 * dr_scale))) + 1)
                    )
                    if lvl >= 0.25 and rng.random() < 0.65:
                        sc.n_moving_obstacles = int(rng.integers(1, max(3, int(round(7 * dr_scale))) + 1))
                    sc.n_nfz = int(rng.choice([1, 2])) if lvl >= 0.30 else 1
                # Paired noisy + delayed sensor stress episodes (matches E5 POMDP without touching E5 eval)
                if sc.obs_delay_steps == 0:
                    if lvl >= 0.35 and rng.random() < 0.42:
                        sc.obs_delay_steps = int(rng.choice([1, 2, 3, 3]))
                        sc.sensor_noise_std = float(
                            sc.sensor_noise_std + rng.uniform(0.02 * dr_scale, 0.06 * dr_scale)
                        )
                    else:
                        sc.obs_delay_steps = int(rng.choice([0, 0, 1]))
                        sc.sensor_noise_std = float(
                            sc.sensor_noise_std + rng.uniform(0.0, 0.03 * dr_scale)
                        )
                else:
                    sc.obs_delay_steps = int(
                        max(0, sc.obs_delay_steps + rng.integers(-1, 2))
                    )
                    sc.sensor_noise_std = float(
                        sc.sensor_noise_std + rng.uniform(0.0, 0.05 * dr_scale)
                    )

        return sc

    def _is_clear(
        self,
        pos: np.ndarray,
        min_clearance: float,
        obstacles: list[Obstacle],
        nfzs: list[NoFlyZone],
        extra_points: list[tuple[np.ndarray, float]] | None = None,
    ) -> bool:
        """Check whether candidate 3D position has safe clearance from hazards and points."""
        for obs in obstacles:
            if obstacle_surface_distance(pos, obs) < min_clearance:
                return False
        for nfz in nfzs:
            d_xy = float(np.hypot(pos[0] - nfz.center_xy[0], pos[1] - nfz.center_xy[1]))
            if d_xy < nfz.radius + min_clearance:
                return False
        if extra_points:
            for pt, req_dist in extra_points:
                if float(np.hypot(pos[0] - pt[0], pos[1] - pt[1])) < req_dist:
                    return False
        return True

    def _spawn_corridor_world(self, sc: ScenarioConfig) -> None:
        """Build an unseen OOD S-curve canyon corridor geometry."""
        rng = self.np_random
        H = sc.arena_half_size
        Z = sc.arena_height

        # UAV starts at west entrance, target in east chamber, pad at far east
        uav_pos = np.array(
            [-0.74 * H, float(rng.uniform(-4.0, 4.0)), float(rng.uniform(8.0, 13.0))],
            dtype=np.float64,
        )
        self._landing_pad = np.array(
            [0.70 * H, float(rng.uniform(-3.0, 3.0)), 0.0],
            dtype=np.float64,
        )
        self._target_center = np.array(
            [0.48 * H, float(rng.uniform(-3.0, 3.0)), float(rng.uniform(9.0, 14.0))],
            dtype=np.float64,
        )
        self._target_orbit_radius = np.array([6.5, 6.5, 2.0], dtype=np.float64)
        self._target_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        self._target_pos = self._compute_orbit_pos(0.0)
        self._target_vel = np.zeros(3, dtype=np.float64)

        self._uav = UAVState(
            pos=uav_pos,
            vel=np.zeros(3, dtype=np.float64),
            yaw=float(rng.uniform(-0.2, 0.2)),
            tilt_xy=np.zeros(2, dtype=np.float64),
            last_action=np.zeros(4, dtype=np.float64),
            energy=0.0,
            alive=True,
        )

        # Build north & south canyon walls along S-curve centerline y_c(x) = 7 * sin(pi * x / (0.6*H))
        obstacles: list[Obstacle] = []
        n_pairs = max(3, min(7, sc.n_static_obstacles // 2))
        xs = np.linspace(-0.48 * H, 0.28 * H, n_pairs)
        corridor_half_width = 10.5
        for x_val in xs:
            y_center = 6.5 * float(np.sin(np.pi * x_val / (0.55 * H)))
            for sign in (-1.0, 1.0):
                radius = float(rng.uniform(3.2, 4.0))
                cy = float(np.clip(y_center + sign * (corridor_half_width + radius), -H + 4.5, H - 4.5))
                obstacles.append(
                    Obstacle(
                        pos=np.array([float(x_val), cy, 0.0], dtype=np.float64),
                        radius=radius,
                        height=float(Z * rng.uniform(0.82, 0.94)),
                        vel=np.zeros(3, dtype=np.float64),
                        kind="cylinder",
                    )
                )

        # Place NFZs flanking the canyon gate
        nfzs: list[NoFlyZone] = []
        nfz_candidates = [
            np.array([-0.15 * H, -16.0], dtype=np.float64),
            np.array([0.12 * H, 16.5], dtype=np.float64),
        ]
        for idx in range(sc.n_nfz):
            c_xy = nfz_candidates[idx % len(nfz_candidates)].copy()
            c_xy += rng.uniform(-1.5, 1.5, size=2)
            nfzs.append(
                NoFlyZone(
                    center_xy=c_xy,
                    radius=float(rng.uniform(4.5, 5.5)),
                    z_min=0.0,
                    z_max=Z,
                )
            )

        # Optional moving sphere obstacles patrolling near east chamber / corridor exit
        for _ in range(sc.n_moving_obstacles):
            for _attempt in range(30):
                pos = np.array(
                    [
                        float(rng.uniform(-0.25 * H, 0.35 * H)),
                        float(rng.uniform(-8.0, 8.0)),
                        float(rng.uniform(6.0, Z - 6.0)),
                    ],
                    dtype=np.float64,
                )
                r = float(rng.uniform(1.6, 2.3))
                if self._is_clear(
                    pos,
                    r + 4.0,
                    obstacles,
                    nfzs,
                    [(uav_pos, r + 6.0), (self._target_pos, r + 5.0), (self._landing_pad, r + 5.0)],
                ):
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    spd = float(rng.uniform(1.5, 2.8))
                    vel = np.array([spd * np.cos(ang), spd * np.sin(ang), float(rng.uniform(-0.4, 0.4))])
                    obstacles.append(Obstacle(pos=pos, radius=r, height=2.0 * r, vel=vel, kind="sphere"))
                    break

        self._obstacles = obstacles
        self._nfzs = nfzs

    def _spawn_standard_world(self, sc: ScenarioConfig) -> None:
        """Build standard open-arena 3D environment with obstacles, NFZs, UAV, target, and pad."""
        rng = self.np_random
        H = sc.arena_half_size
        Z = sc.arena_height

        # Landing pad in interior
        self._landing_pad = np.array(
            [float(rng.uniform(-0.45 * H, 0.45 * H)), float(rng.uniform(-0.45 * H, 0.45 * H)), 0.0],
            dtype=np.float64,
        )

        # UAV spawn at safe altitude away from walls
        uav_pos = np.array(
            [
                float(rng.uniform(-0.62 * H, 0.62 * H)),
                float(rng.uniform(-0.62 * H, 0.62 * H)),
                float(rng.uniform(7.0, 15.0)),
            ],
            dtype=np.float64,
        )
        self._uav = UAVState(
            pos=uav_pos,
            vel=np.zeros(3, dtype=np.float64),
            yaw=float(rng.uniform(-0.25, 0.25)) if self.domain_randomization else 0.0,
            tilt_xy=np.zeros(2, dtype=np.float64),
            last_action=np.zeros(4, dtype=np.float64),
            energy=0.0,
            alive=True,
        )

        # Target orbit center & initial position at reachable distance (11-22m from UAV)
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        init_dist = float(rng.uniform(11.0, 21.0))
        tx = float(np.clip(uav_pos[0] + init_dist * np.cos(ang), -0.68 * H, 0.68 * H))
        ty = float(np.clip(uav_pos[1] + init_dist * np.sin(ang), -0.68 * H, 0.68 * H))
        tz = float(rng.uniform(7.0, 16.0))
        self._target_pos = np.array([tx, ty, tz], dtype=np.float64)
        self._target_vel = np.zeros(3, dtype=np.float64)
        self._target_orbit_radius = np.array(
            [float(rng.uniform(8.0, 14.0)), float(rng.uniform(7.0, 12.0)), float(rng.uniform(1.5, 3.0))],
            dtype=np.float64,
        )
        self._target_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        # Anchor orbit center so t=0 passes through initial target_pos
        self._target_center = np.array(
            [
                float(np.clip(tx - self._target_orbit_radius[0] * np.cos(self._target_phase), -0.40 * H, 0.40 * H)),
                float(np.clip(ty - self._target_orbit_radius[1] * np.sin(self._target_phase), -0.40 * H, 0.40 * H)),
                float(np.clip(tz, 7.0, Z - 7.0)),
            ],
            dtype=np.float64,
        )
        if sc.target_mode == "orbit":
            self._target_pos = self._compute_orbit_pos(0.0)

        keepout = [
            (uav_pos, 5.5),
            (self._target_pos, 4.5),
            (self._landing_pad, 5.5),
        ]

        # Spawn NFZs
        nfzs: list[NoFlyZone] = []
        for _ in range(sc.n_nfz):
            for _attempt in range(50):
                radius = float(rng.uniform(4.2, 6.2))
                c_xy = rng.uniform(-0.68 * H, 0.68 * H, size=2)
                ok = True
                for pt, margin in keepout:
                    if float(np.hypot(c_xy[0] - pt[0], c_xy[1] - pt[1])) < radius + margin:
                        ok = False
                        break
                if ok:
                    for other in nfzs:
                        if float(np.hypot(c_xy[0] - other.center_xy[0], c_xy[1] - other.center_xy[1])) < radius + other.radius + 3.0:
                            ok = False
                            break
                if ok:
                    nfzs.append(NoFlyZone(center_xy=c_xy, radius=radius, z_min=0.0, z_max=Z))
                    break

        # Spawn static obstacles (mix of cylinders and spheres)
        obstacles: list[Obstacle] = []
        for idx in range(sc.n_static_obstacles):
            is_sphere = (idx % 4 == 3)
            for _attempt in range(50):
                if is_sphere:
                    radius = float(rng.uniform(1.8, 3.0))
                    pos = np.array(
                        [
                            float(rng.uniform(-0.75 * H, 0.75 * H)),
                            float(rng.uniform(-0.75 * H, 0.75 * H)),
                            float(rng.uniform(5.0, Z - 5.0)),
                        ],
                        dtype=np.float64,
                    )
                    height = 2.0 * radius
                    kind = "sphere"
                else:
                    radius = float(rng.uniform(1.8, 3.6))
                    pos = np.array(
                        [
                            float(rng.uniform(-0.75 * H, 0.75 * H)),
                            float(rng.uniform(-0.75 * H, 0.75 * H)),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    height = float(rng.uniform(11.0, Z * 0.88))
                    kind = "cylinder"

                if self._is_clear(
                    pos,
                    radius + 2.2,
                    obstacles,
                    nfzs,
                    [(pt, radius + margin) for pt, margin in keepout],
                ):
                    obstacles.append(
                        Obstacle(
                            pos=pos,
                            radius=radius,
                            height=height,
                            vel=np.zeros(3, dtype=np.float64),
                            kind=kind,
                        )
                    )
                    break

        # Spawn moving obstacles
        for idx in range(sc.n_moving_obstacles):
            is_sphere = (idx % 2 == 0)
            for _attempt in range(50):
                radius = float(rng.uniform(1.6, 2.5))
                if is_sphere:
                    pos = np.array(
                        [
                            float(rng.uniform(-0.72 * H, 0.72 * H)),
                            float(rng.uniform(-0.72 * H, 0.72 * H)),
                            float(rng.uniform(5.5, Z - 5.5)),
                        ],
                        dtype=np.float64,
                    )
                    height = 2.0 * radius
                    kind = "sphere"
                    vz = float(rng.uniform(-0.6, 0.6))
                else:
                    pos = np.array(
                        [
                            float(rng.uniform(-0.72 * H, 0.72 * H)),
                            float(rng.uniform(-0.72 * H, 0.72 * H)),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    height = float(rng.uniform(12.0, Z * 0.80))
                    kind = "cylinder"
                    vz = 0.0

                if self._is_clear(
                    pos,
                    radius + 2.5,
                    obstacles,
                    nfzs,
                    [(pt, radius + margin + 1.5) for pt, margin in keepout],
                ):
                    ang_v = float(rng.uniform(0.0, 2.0 * np.pi))
                    spd = float(rng.uniform(1.5, 3.2))
                    vel = np.array([spd * np.cos(ang_v), spd * np.sin(ang_v), vz], dtype=np.float64)
                    obstacles.append(
                        Obstacle(pos=pos, radius=radius, height=height, vel=vel, kind=kind)
                    )
                    break

        self._obstacles = obstacles
        self._nfzs = nfzs

    def _compute_orbit_pos(self, t_sec: float) -> np.ndarray:
        """Compute smooth 3D elliptical orbit position at time t_sec."""
        r_mean = float(max(3.0, 0.5 * (self._target_orbit_radius[0] + self._target_orbit_radius[1])))
        omega = self.scenario.target_speed / r_mean
        theta = self._target_phase + omega * t_sec
        H = self.scenario.arena_half_size
        Z = self.scenario.arena_height
        x = self._target_center[0] + self._target_orbit_radius[0] * np.cos(theta)
        y = self._target_center[1] + self._target_orbit_radius[1] * np.sin(theta)
        z = self._target_center[2] + self._target_orbit_radius[2] * np.sin(1.5 * theta)
        return np.array(
            [
                float(np.clip(x, -0.78 * H, 0.78 * H)),
                float(np.clip(y, -0.78 * H, 0.78 * H)),
                float(np.clip(z, 4.5, Z - 4.5)),
            ],
            dtype=np.float64,
        )

    def _step_target(self) -> None:
        """Advance target position and velocity according to scenario target_mode."""
        sc = self.scenario
        dt = sc.dt
        prev_pos = self._target_pos.copy()

        if sc.target_mode == "static":
            self._target_vel[:] = 0.0
            return

        if sc.target_mode == "evasive":
            # Actively evade UAV while weaving and remaining inside safe bounds
            H = sc.arena_half_size
            Z = sc.arena_height
            t_sec = self._step_count * dt
            away = self._target_pos - self._uav.pos
            dist = float(np.linalg.norm(away))
            if dist > 1e-4:
                away_dir = away / dist
            else:
                away_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

            # Perpendicular sinusoidal jink for realistic evasive maneuvers
            perp = np.array([-away_dir[1], away_dir[0], 0.0], dtype=np.float64)
            p_norm = float(np.linalg.norm(perp))
            if p_norm > 1e-6:
                perp /= p_norm
            jink = perp * (0.75 * float(np.sin(0.9 * t_sec + self._target_phase)))

            # Soft centering force so target does not camp in arena corners
            center_pull = -0.055 * np.array(
                [self._target_pos[0], self._target_pos[1], self._target_pos[2] - 11.5],
                dtype=np.float64,
            )

            # Repulsion from nearby static obstacles and NFZs
            repulse = np.zeros(3, dtype=np.float64)
            for obs in self._obstacles:
                d_surf = obstacle_surface_distance(self._target_pos, obs)
                if d_surf < 3.5:
                    vec = self._target_pos - obs.pos
                    if obs.kind == "cylinder":
                        vec[2] = 0.0
                    vn = float(np.linalg.norm(vec))
                    if vn > 1e-4:
                        repulse += (vec / vn) * (3.5 - d_surf)
            for nfz in self._nfzs:
                d_xy = float(
                    np.hypot(
                        self._target_pos[0] - nfz.center_xy[0],
                        self._target_pos[1] - nfz.center_xy[1],
                    )
                )
                if d_xy < nfz.radius + 3.5:
                    vxy = self._target_pos[:2] - nfz.center_xy
                    vn = float(np.linalg.norm(vxy))
                    if vn > 1e-4:
                        repulse[:2] += (vxy / vn) * (nfz.radius + 3.5 - d_xy)

            desired_dir = 1.15 * away_dir + jink + center_pull + repulse
            desired_dir[2] = float(
                np.clip(
                    desired_dir[2] + 0.35 * np.sin(0.6 * t_sec),
                    -0.45,
                    0.45,
                )
            )
            d_norm = float(np.linalg.norm(desired_dir))
            if d_norm > 1e-6:
                desired_vel = (desired_dir / d_norm) * sc.target_speed
            else:
                desired_vel = np.zeros(3, dtype=np.float64)

            self._target_vel = 0.72 * self._target_vel + 0.28 * desired_vel
            new_pos = self._target_pos + self._target_vel * dt
            new_pos[0] = float(np.clip(new_pos[0], -0.76 * H, 0.76 * H))
            new_pos[1] = float(np.clip(new_pos[1], -0.76 * H, 0.76 * H))
            new_pos[2] = float(np.clip(new_pos[2], 4.5, Z - 4.5))
            self._target_pos = new_pos
            self._target_vel = (self._target_pos - prev_pos) / max(dt, 1e-6)
            return

        # Default: smooth 3D orbit
        t_sec = self._step_count * dt
        self._target_pos = self._compute_orbit_pos(t_sec)
        self._target_vel = (self._target_pos - prev_pos) / max(dt, 1e-6)

    def _current_goal(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (goal_pos, goal_vel) for the active mission phase."""
        if self._phase == "landing":
            return self._landing_pad, np.zeros(3, dtype=np.float64)
        return self._target_pos, self._target_vel

    def _compute_single_obs(self) -> np.ndarray:
        """Compute exact 50-dim normalized observation vector (with optional sensor noise)."""
        sc = self.scenario
        H = sc.arena_half_size
        Z = sc.arena_height
        pos_scale = np.array([H, H, Z], dtype=np.float64)
        vel_scale = np.array([MAX_SPEED_XY, MAX_SPEED_XY, MAX_SPEED_Z], dtype=np.float64)

        goal_pos, goal_vel = self._current_goal()
        rel_goal = goal_pos - self._uav.pos
        rel_goal_vel = goal_vel - self._uav.vel
        goal_dist = float(np.linalg.norm(rel_goal))

        lidar = compute_lidar(
            pos=self._uav.pos,
            yaw=self._uav.yaw,
            obstacles=self._obstacles,
            nfzs=self._nfzs,
            arena_half_size=H,
            arena_height=Z,
            max_range=sc.lidar_max_range,
        )

        phase_flag = 1.0 if self._phase == "landing" else 0.0
        track_progress = float(
            min(1.0, self._track_steps / max(1, self._effective_track_steps_req))
        )

        obs = np.empty(self.BASE_OBS_DIM, dtype=np.float32)
        obs[0:3] = (self._uav.pos / pos_scale).astype(np.float32)
        obs[3:6] = (self._uav.vel / vel_scale).astype(np.float32)
        obs[6] = np.float32(np.sin(self._uav.yaw))
        obs[7] = np.float32(np.cos(self._uav.yaw))
        obs[8:10] = self._uav.tilt_xy.astype(np.float32)
        obs[10:14] = self._uav.last_action.astype(np.float32)
        obs[14:17] = (rel_goal / pos_scale).astype(np.float32)
        obs[17:20] = (rel_goal_vel / vel_scale).astype(np.float32)
        obs[20] = np.float32(min(goal_dist / (2.0 * H), 2.0))
        obs[21] = np.float32(phase_flag)
        obs[22] = np.float32(track_progress)
        obs[23] = np.float32(self._uav.pos[2] / Z)
        obs[24:50] = lidar

        if sc.sensor_noise_std > 0.0:
            noise = self.np_random.normal(0.0, sc.sensor_noise_std, size=self.BASE_OBS_DIM).astype(
                np.float32
            )
            # Keep own last_action, phase_flag, and track_progress noise-free
            noise[10:14] = 0.0
            noise[21] = 0.0
            noise[22] = 0.0
            obs = obs + noise
            obs[24:50] = np.clip(obs[24:50], 0.0, 1.0)

        return np.clip(obs, -20.0, 20.0).astype(np.float32)

    def _get_obs(self, reset_buffers: bool = False) -> np.ndarray:
        """Apply observation delay and history frame stacking."""
        raw_obs = self._compute_single_obs()
        delay_len = max(0, int(self.scenario.obs_delay_steps)) + 1

        if reset_buffers:
            self._delay_buffer = deque(maxlen=delay_len)
            for _ in range(delay_len):
                self._delay_buffer.append(raw_obs.copy())
            delayed_obs = self._delay_buffer[0]

            self._history_buffer = deque(maxlen=self.history_len)
            for _ in range(self.history_len):
                self._history_buffer.append(delayed_obs.copy())
        else:
            self._delay_buffer.append(raw_obs)
            delayed_obs = self._delay_buffer[0]
            self._history_buffer.append(delayed_obs.copy())

        if self.history_len == 1:
            return self._history_buffer[-1].astype(np.float32, copy=False)
        return np.concatenate(list(self._history_buffer), axis=0).astype(np.float32)

    def _build_info(
        self,
        *,
        success: bool,
        collided: bool,
        nfz_violated: bool,
        out_of_bounds: bool,
        target_dist: float,
        locked_on: bool,
        landing_error: float | None,
        landing_speed: float | None,
        energy_step: float,
        jerk_step: float,
    ) -> dict[str, Any]:
        track_progress = float(
            min(1.0, self._track_steps / max(1, self._effective_track_steps_req))
        )
        return {
            "success": bool(success),
            "collided": bool(collided),
            "nfz_violated": bool(nfz_violated),
            "out_of_bounds": bool(out_of_bounds),
            "target_dist": float(target_dist),
            "locked_on": bool(locked_on),
            "phase": str(self._phase),
            "landing_error": None if landing_error is None else float(landing_error),
            "landing_speed": None if landing_speed is None else float(landing_speed),
            "energy_step": float(energy_step),
            "jerk_step": float(jerk_step),
            "wind_vec": self._current_wind.astype(np.float32).copy(),
            "uav_pos": self._uav.pos.astype(np.float32).copy(),
            "target_pos": self._target_pos.astype(np.float32).copy(),
            "landing_pad_pos": self._landing_pad.astype(np.float32).copy(),
            "track_progress": track_progress,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        self.scenario = self._build_episode_scenario()
        if self.scenario.corridor_mode:
            self._spawn_corridor_world(self.scenario)
        else:
            self._spawn_standard_world(self.scenario)

        self._wind_field = WindField(
            wind_mean=self.scenario.wind_mean,
            gust_std=self.scenario.wind_gust_std,
            ou_theta=self.scenario.wind_ou_theta,
        )
        self._wind_field.reset(self.np_random)
        self._current_wind = self._wind_field.sample(self._uav.pos)

        self._step_count = 0
        self._phase = "track"
        self._track_steps = 0
        self._last_reward = 0.0
        self._last_locked = False
        self._last_collided = False

        goal_pos, _ = self._current_goal()
        self._prev_goal_dist = float(np.linalg.norm(self._uav.pos - goal_pos))
        target_dist = float(np.linalg.norm(self._uav.pos - self._target_pos))

        obs = self._get_obs(reset_buffers=True)
        info = self._build_info(
            success=False,
            collided=False,
            nfz_violated=False,
            out_of_bounds=False,
            target_dist=target_dist,
            locked_on=bool(target_dist <= self._effective_lock_radius),
            landing_error=None,
            landing_speed=None,
            energy_step=0.0,
            jerk_step=0.0,
        )
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        sc = self.scenario
        rc = self.reward_config
        self._step_count += 1

        # 1. Step wind & UAV dynamics
        self._wind_field.step(sc.dt, self.np_random)
        self._current_wind = self._wind_field.sample(self._uav.pos)
        self._uav, energy_step, jerk_step = step_uav_dynamics(
            state=self._uav,
            action=action,
            wind=self._current_wind,
            dt=sc.dt,
            drag_coeff=sc.drag_coeff,
            actuator_scale=sc.actuator_scale,
        )

        # 2. Step dynamic obstacles & target
        step_moving_obstacles(self._obstacles, sc.dt, sc.arena_half_size, sc.arena_height)
        self._step_target()

        # 3. Evaluate mission progress, safety, and rewards
        reward = 0.0
        terminated = False
        success = False
        collided = False
        nfz_violated = False
        out_of_bounds = False
        landing_error: float | None = None
        landing_speed: float | None = None

        target_dist = float(np.linalg.norm(self._uav.pos - self._target_pos))
        locked_on = False

        # Continuous control smoothness, energy, and time costs
        reward -= rc.energy_weight * energy_step
        reward -= rc.jerk_weight * jerk_step
        reward -= rc.time_penalty

        # Safety boundary checks (walls & ceiling first; ground depends on phase)
        H = sc.arena_half_size
        Z = sc.arena_height
        pos = self._uav.pos
        if (
            abs(pos[0]) > H
            or abs(pos[1]) > H
            or pos[2] > Z
            or pos[2] < -0.5
        ):
            out_of_bounds = True
            terminated = True
            self._uav.alive = False
            reward += rc.out_of_bounds_penalty

        # Obstacle collision check
        if not terminated and check_obstacle_collision(pos, self._obstacles, UAV_BODY_RADIUS):
            collided = True
            terminated = True
            self._uav.alive = False
            reward += rc.collision_penalty

        # NFZ violation check
        if not terminated and check_nfz_violation(pos, self._nfzs, body_radius=0.0):
            nfz_violated = True
            terminated = True
            self._uav.alive = False
            reward += rc.nfz_penalty

        # Near-obstacle / near-NFZ smooth repulsive shaping penalty
        if not terminated:
            clearance = min_hazard_clearance(pos, self._obstacles, self._nfzs, UAV_BODY_RADIUS)
            if clearance < 2.5:
                reward -= rc.near_obstacle_penalty * (1.0 - max(0.0, clearance) / 2.5)

        # Phase-specific objectives & ground/landing checks
        if not terminated:
            if self._phase == "track":
                if pos[2] <= UAV_BODY_RADIUS:
                    collided = True
                    terminated = True
                    self._uav.alive = False
                    reward += rc.collision_penalty
                else:
                    progress = self._prev_goal_dist - target_dist
                    reward += rc.progress_weight * progress
                    self._prev_goal_dist = target_dist

                    if target_dist <= self._effective_lock_radius:
                        locked_on = True
                        self._track_steps += 1
                        reward += rc.target_track_bonus

                    if self._track_steps >= self._effective_track_steps_req:
                        if sc.landing_phase_enabled:
                            self._phase = "landing"
                            self._prev_goal_dist = float(
                                np.linalg.norm(self._uav.pos - self._landing_pad)
                            )
                            reward += 20.0  # Phase transition milestone bonus
                        else:
                            success = True
                            terminated = True
                            reward += rc.landing_success_bonus
            else:
                # Landing phase
                pad_dist = float(np.linalg.norm(pos - self._landing_pad))
                progress = self._prev_goal_dist - pad_dist
                reward += rc.landing_progress_weight * progress
                self._prev_goal_dist = pad_dist

                horiz_err = float(
                    np.hypot(pos[0] - self._landing_pad[0], pos[1] - self._landing_pad[1])
                )
                speed = float(np.linalg.norm(self._uav.vel))

                if pos[2] <= 0.75:
                    if (
                        horiz_err <= self._effective_landing_radius
                        and speed <= self._effective_safe_landing_speed
                    ):
                        success = True
                        terminated = True
                        landing_error = horiz_err
                        landing_speed = speed
                        reward += rc.landing_success_bonus
                    elif horiz_err <= self._effective_landing_radius * 1.6:
                        collided = True
                        terminated = True
                        self._uav.alive = False
                        landing_error = horiz_err
                        landing_speed = speed
                        reward += rc.hard_landing_penalty
                    elif pos[2] <= UAV_BODY_RADIUS:
                        collided = True
                        terminated = True
                        self._uav.alive = False
                        landing_error = horiz_err
                        landing_speed = speed
                        reward += rc.collision_penalty

        truncated = bool((not terminated) and (self._step_count >= sc.max_steps))

        self._last_reward = float(reward)
        self._last_locked = bool(locked_on)
        self._last_collided = bool(collided or nfz_violated or out_of_bounds)

        obs = self._get_obs(reset_buffers=False)
        info = self._build_info(
            success=success,
            collided=collided,
            nfz_violated=nfz_violated,
            out_of_bounds=out_of_bounds,
            target_dist=target_dist,
            locked_on=locked_on,
            landing_error=landing_error,
            landing_speed=landing_speed,
            energy_step=energy_step,
            jerk_step=jerk_step,
        )
        return obs, float(reward), bool(terminated), bool(truncated), info

    def get_render_state(self) -> dict[str, Any]:
        """Return immutable snapshot dict for 3D visualization and video rendering."""
        goal_pos, _ = self._current_goal()
        track_progress = float(
            min(1.0, self._track_steps / max(1, self._effective_track_steps_req))
        )
        return {
            "arena_half_size": float(self.scenario.arena_half_size),
            "arena_height": float(self.scenario.arena_height),
            "step": int(self._step_count),
            "phase": str(self._phase),
            "scenario_name": str(self.scenario.name),
            "uav_positions": self._uav.pos.astype(np.float32).reshape(1, 3).copy(),
            "uav_velocities": self._uav.vel.astype(np.float32).reshape(1, 3).copy(),
            "uav_yaws": np.array([self._uav.yaw], dtype=np.float32),
            "uav_tilts": self._uav.tilt_xy.astype(np.float32).reshape(1, 2).copy(),
            "uav_energies": np.array([self._uav.energy], dtype=np.float32),
            "uav_alive": np.array([self._uav.alive], dtype=bool),
            "target_positions": self._target_pos.astype(np.float32).reshape(1, 3).copy(),
            "goal_position": goal_pos.astype(np.float32).reshape(3).copy(),
            "landing_pad": self._landing_pad.astype(np.float32).reshape(3).copy(),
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
            "track_progress": track_progress,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return np.zeros((64, 64, 3), dtype=np.uint8)
        return None

    def close(self) -> None:
        return None


def make_single_env(
    scenario: str | ScenarioConfig = "E1_Calm_Standard",
    reward_config: RewardConfig | None = None,
    history_len: int = 1,
    curriculum_level: float | None = None,
    domain_randomization: bool | None = None,
) -> SingleUAVEnv:
    """Factory helper constructing a configured SingleUAVEnv instance."""
    return SingleUAVEnv(
        scenario=scenario,
        reward_config=reward_config,
        history_len=history_len,
        curriculum_level=curriculum_level,
        domain_randomization=domain_randomization,
    )
