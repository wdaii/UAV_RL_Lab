"""Classical control and random baselines for Single-UAV and 4-UAV Swarm benchmarks.

Referans (baseline) politikalar:
- RandomSinglePolicy / RandomSwarmPolicy: Alt sınır (rastgele eylem) ölçümü.
- PDControllerSinglePolicy: Oransal-Türevsel (PD) hedef takibi + 26-ışınlı LiDAR yapay
  potansiyel alan (APF) engel sakınması + kontrollü iniş fazı alçalması.
- HeuristicSwarmPolicy: En yakın kapsanmamış hedefe açgözlü PD yönelimi + komşu İHA itmesi +
  LiDAR engel sakınması.
"""

from __future__ import annotations

import numpy as np


def _build_default_lidar_dirs() -> np.ndarray:
    """Construct the canonical 26 unit ray directions matching `envs/physics.py`."""
    dirs: list[list[float]] = []
    # 12 horizontal rays at z = 0
    for i in range(12):
        ang = 2.0 * np.pi * i / 12.0
        dirs.append([float(np.cos(ang)), float(np.sin(ang)), 0.0])
    # 6 rays at +30 deg elevation
    elev_up = np.deg2rad(30.0)
    c_u, s_u = float(np.cos(elev_up)), float(np.sin(elev_up))
    for i in range(6):
        ang = 2.0 * np.pi * i / 6.0
        dirs.append([c_u * float(np.cos(ang)), c_u * float(np.sin(ang)), s_u])
    # 6 rays at -30 deg elevation
    elev_dn = np.deg2rad(-30.0)
    c_d, s_d = float(np.cos(elev_dn)), float(np.sin(elev_dn))
    for i in range(6):
        ang = 2.0 * np.pi * i / 6.0
        dirs.append([c_d * float(np.cos(ang)), c_d * float(np.sin(ang)), s_d])
    # Straight up and straight down
    dirs.append([0.0, 0.0, 1.0])
    dirs.append([0.0, 0.0, -1.0])
    arr = np.asarray(dirs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def _get_lidar_dirs() -> np.ndarray:
    """Import canonical `LIDAR_DIRS` from `uav_rl_lab.envs` if available, else fallback."""
    try:
        from uav_rl_lab.envs import LIDAR_DIRS

        return np.asarray(LIDAR_DIRS, dtype=np.float32)
    except Exception:
        return _build_default_lidar_dirs()


def _rotate_body_to_world(vecs: np.ndarray, sin_yaw: float, cos_yaw: float) -> np.ndarray:
    """Rotate 3D vectors from UAV yaw-aligned frame to world frame."""
    rot = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return vecs @ rot.T


def _lidar_repulsion(
    lidar: np.ndarray,
    sin_yaw: float,
    cos_yaw: float,
    lidar_dirs: np.ndarray,
    safe_thresh: float = 0.28,
    gain: float = 0.55,
    ignore_ground_rays: bool = False,
) -> np.ndarray:
    """Compute Artificial Potential Field (APF) obstacle repulsion from 26 LiDAR rays."""
    world_dirs = _rotate_body_to_world(lidar_dirs, sin_yaw, cos_yaw)
    repulse = np.zeros(3, dtype=np.float32)
    for idx in range(min(len(lidar), len(world_dirs))):
        # During landing touchdown, ignore downward-pointing rays (-30 deg: 18..23 and straight down: 25)
        if ignore_ground_rays and (18 <= idx <= 23 or idx == 25):
            continue
        # Soften ground-ray repulsion slightly during normal flight so cruise altitude isn't disturbed
        d = float(np.clip(lidar[idx], 0.01, 1.0))
        thresh = safe_thresh * (0.65 if idx == 25 else 1.0)
        if d < thresh:
            mag = gain * ((thresh - d) / (d + 0.08))
            repulse -= mag * world_dirs[idx]
    norm = float(np.linalg.norm(repulse))
    if norm > 1.2:
        repulse = repulse * (1.2 / norm)
    return repulse


def _yaw_rate_toward(rel_xy: np.ndarray, sin_yaw: float, cos_yaw: float, gain: float = 1.2) -> float:
    """Proportional yaw-rate command aligning UAV heading toward target XY direction."""
    if float(np.linalg.norm(rel_xy)) < 1e-3:
        return 0.0
    desired_yaw = float(np.arctan2(rel_xy[1], rel_xy[0]))
    current_yaw = float(np.arctan2(sin_yaw, cos_yaw))
    err = float(np.arctan2(np.sin(desired_yaw - current_yaw), np.cos(desired_yaw - current_yaw)))
    return float(np.clip(gain * err, -1.0, 1.0))


class RandomSinglePolicy:
    """Uniform random action baseline for SingleUAVEnv."""

    def __init__(self, act_dim: int = 4, seed: int = 0) -> None:
        self.act_dim = act_dim
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset_state(self, n_envs: int = 1) -> None:
        """No-op recurrent state hook for uniform evaluation API."""
        _ = n_envs

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        _ = deterministic
        arr = np.asarray(obs)
        if arr.ndim == 2:
            return self.rng.uniform(-1.0, 1.0, size=(arr.shape[0], self.act_dim)).astype(np.float32)
        return self.rng.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float32)


class PDControllerSinglePolicy:
    """Classical PD + LiDAR APF obstacle avoidance + smooth landing controller for SingleUAVEnv.

    Son 50 boyutlu gözlem düzeni:
        [0:3] pos_norm, [3:6] vel_norm, [6] sin_yaw, [7] cos_yaw,
        [8:10] tilt_xy, [10:14] last_action, [14:17] rel_goal_norm,
        [17:20] rel_goal_vel_norm, [20] goal_dist_norm, [21] phase_flag,
        [22] track_progress, [23] altitude_norm, [24:50] lidar(26)
    """

    def __init__(
        self,
        kp_track: float = 5.5,
        kd_track: float = 1.35,
        kd_vel_damp: float = 0.35,
        kp_land_xy: float = 5.2,
        kd_land_xy: float = 1.65,
        kp_land_z: float = 2.5,
        kd_land_z: float = 1.8,
        lidar_safe_thresh: float = 0.28,
        lidar_gain: float = 0.65,
    ) -> None:
        self.kp_track = kp_track
        self.kd_track = kd_track
        self.kd_vel_damp = kd_vel_damp
        self.kp_land_xy = kp_land_xy
        self.kd_land_xy = kd_land_xy
        self.kp_land_z = kp_land_z
        self.kd_land_z = kd_land_z
        self.lidar_safe_thresh = lidar_safe_thresh
        self.lidar_gain = lidar_gain
        self._lidar_dirs: np.ndarray | None = None

    def _dirs(self) -> np.ndarray:
        if self._lidar_dirs is None:
            self._lidar_dirs = _get_lidar_dirs()
        return self._lidar_dirs

    def reset_state(self, n_envs: int = 1) -> None:
        """No-op recurrent state hook for uniform evaluation API."""
        _ = n_envs

    def _act_single(self, obs_1d: np.ndarray) -> np.ndarray:
        frame = np.asarray(obs_1d, dtype=np.float32)[-50:]
        vel = frame[3:6]
        sin_yaw = float(frame[6])
        cos_yaw = float(frame[7])
        rel_goal = frame[14:17]
        rel_goal_vel = frame[17:20]
        phase_flag = float(frame[21])
        altitude_norm = float(frame[23])
        lidar = frame[24:50]

        in_landing = phase_flag >= 0.5
        if not in_landing:
            # Tracking phase: proportional attraction to target + relative velocity matching + damping
            accel = (
                self.kp_track * rel_goal
                + self.kd_track * rel_goal_vel
                - self.kd_vel_damp * vel
            )
            # Keep comfortable ground clearance while tracking
            if altitude_norm < 0.08:
                accel[2] += 0.6
        else:
            # Landing phase: align horizontally over pad first, then perform controlled slow descent
            xy_err = rel_goal[:2]
            xy_dist = float(np.linalg.norm(xy_err))
            ax_ay = self.kp_land_xy * xy_err - self.kd_land_xy * vel[:2]

            if xy_dist > 0.06:
                # Hold safe approach altitude (~4.5m) until horizontally aligned above landing pad
                desired_alt = 0.15
                az = 2.5 * (desired_alt - altitude_norm) - self.kd_land_z * vel[2]
            else:
                # Gentle controlled descent toward pad (staying well under safe_landing_speed)
                desired_vz = float(np.clip(self.kp_land_z * rel_goal[2] - 0.12, -0.24, 0.10))
                az = 3.2 * (desired_vz - vel[2])
            accel = np.array([ax_ay[0], ax_ay[1], az], dtype=np.float32)

        repulse = _lidar_repulsion(
            lidar=lidar,
            sin_yaw=sin_yaw,
            cos_yaw=cos_yaw,
            lidar_dirs=self._dirs(),
            safe_thresh=self.lidar_safe_thresh,
            gain=self.lidar_gain,
            ignore_ground_rays=(in_landing and float(np.linalg.norm(rel_goal[:2])) <= 0.12),
        )
        accel = accel + repulse
        yaw_rate = _yaw_rate_toward(rel_goal[:2], sin_yaw, cos_yaw)

        action = np.array([accel[0], accel[1], accel[2], yaw_rate], dtype=np.float32)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        _ = deterministic
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 2:
            return np.stack([self._act_single(row) for row in arr], axis=0)
        return self._act_single(arr)


class RandomSwarmPolicy:
    """Uniform random action baseline for SwarmUAVEnv."""

    def __init__(
        self,
        agents: list[str] | None = None,
        act_dim: int = 4,
        seed: int = 0,
    ) -> None:
        self.agents = agents
        self.act_dim = act_dim
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset_state(self, n_envs: int = 1) -> None:
        _ = n_envs

    def act_swarm(
        self,
        obs_dict: dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> dict[str, np.ndarray]:
        _ = deterministic
        keys = list(obs_dict.keys()) if obs_dict else (self.agents or [])
        return {
            agent_id: self.rng.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float32)
            for agent_id in keys
        }


class HeuristicSwarmPolicy:
    """Decentralized greedy target-coverage PD + neighbor repulsion + LiDAR APF swarm baseline.

    4-İHA gözlem düzeni (78 boyut):
        [0:3] own_pos_norm, [3:6] own_vel_norm, [6:8] sin/cos_yaw, [8:10] tilt,
        [10:14] last_action, [14:18] onehot(4), [18:44] lidar(26),
        [44:62] 3 komşu (rel_pos(3)+rel_vel(3)), [62:78] 4 hedef (rel_pos(3)+covered(1)).
    Genel N İHA için gözlem boyutu: 14 + N + 26 + 6*(N-1) + 4*N = 34 + 11*N.
    """

    def __init__(
        self,
        agents: list[str] | None = None,
        kp_target: float = 5.5,
        kd_vel: float = 1.4,
        neighbor_safe_dist: float = 0.15,
        neighbor_gain: float = 1.15,
        lidar_safe_thresh: float = 0.28,
        lidar_gain: float = 0.65,
    ) -> None:
        self.agents = agents
        self.kp_target = kp_target
        self.kd_vel = kd_vel
        self.neighbor_safe_dist = neighbor_safe_dist
        self.neighbor_gain = neighbor_gain
        self.lidar_safe_thresh = lidar_safe_thresh
        self.lidar_gain = lidar_gain
        self._lidar_dirs: np.ndarray | None = None

    def _dirs(self) -> np.ndarray:
        if self._lidar_dirs is None:
            self._lidar_dirs = _get_lidar_dirs()
        return self._lidar_dirs

    def reset_state(self, n_envs: int = 1) -> None:
        _ = n_envs

    def _infer_n_agents(self, obs_dim: int, n_active: int) -> int:
        # 34 + 11*N == obs_dim (e.g. N=4 -> 78)
        if obs_dim >= 45 and (obs_dim - 34) % 11 == 0:
            return (obs_dim - 34) // 11
        return max(2, n_active)

    def _act_agent(self, obs: np.ndarray, n_agents: int) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        own_pos = obs[0:3]
        own_vel = obs[3:6]
        sin_yaw = float(obs[6])
        cos_yaw = float(obs[7])

        onehot_end = 14 + n_agents
        lidar_end = onehot_end + 26
        neighbors_end = lidar_end + 6 * (n_agents - 1)

        lidar = obs[onehot_end:lidar_end]
        neighbors_flat = obs[lidar_end:neighbors_end]
        targets_flat = obs[neighbors_end:]

        onehot = obs[14:onehot_end]
        agent_idx = int(np.argmax(onehot)) if onehot.size > 0 else 0

        # 1) Decentralized target assignment: stick to closely-locked target or chase nearest uncovered
        #    with a soft index-affinity tie-breaker so agents spread across distinct targets
        n_targets = len(targets_flat) // 4
        target_rel = np.zeros(3, dtype=np.float32)
        if n_targets > 0:
            targets = targets_flat[: n_targets * 4].reshape(n_targets, 4)
            rel_positions = targets[:, :3]
            covered_flags = targets[:, 3]
            dists = np.linalg.norm(rel_positions, axis=1)

            nearest_idx = int(np.argmin(dists))
            uncovered_mask = covered_flags < 0.5
            # If already locking a target within ~lock_radius, keep tracking it
            if dists[nearest_idx] < 0.12:
                chosen_idx = nearest_idx
            elif np.any(uncovered_mask):
                scores = dists.copy()
                if agent_idx < n_targets:
                    scores[agent_idx] *= 0.80  # gentle affinity prevents symmetric clustering
                masked_scores = np.where(uncovered_mask, scores, np.inf)
                chosen_idx = int(np.argmin(masked_scores))
            else:
                chosen_idx = agent_idx % n_targets if agent_idx < n_targets else nearest_idx
            target_rel = rel_positions[chosen_idx]

        accel = self.kp_target * target_rel - self.kd_vel * own_vel

        # Keep modest altitude clearance above ground
        if own_pos[2] < 0.10:
            accel[2] += 0.45

        # 2) Neighbor separation repulsion (avoid UAV-UAV collisions)
        n_neighbors = len(neighbors_flat) // 6
        if n_neighbors > 0:
            neighbors = neighbors_flat[: n_neighbors * 6].reshape(n_neighbors, 6)
            for j in range(n_neighbors):
                rel_p = neighbors[j, :3]
                rel_v = neighbors[j, 3:6]
                dist = float(np.linalg.norm(rel_p))
                if 1e-4 < dist < self.neighbor_safe_dist:
                    away_dir = -rel_p / dist
                    rep_mag = self.neighbor_gain * (
                        (self.neighbor_safe_dist - dist) / (dist + 0.04)
                    )
                    accel += rep_mag * away_dir
                    # Damp closing speed toward neighbor
                    closing = float(np.dot(rel_v, away_dir))
                    if closing > 0.0:
                        accel += 0.35 * closing * away_dir

        # 3) LiDAR obstacle & NFZ avoidance
        accel += _lidar_repulsion(
            lidar=lidar,
            sin_yaw=sin_yaw,
            cos_yaw=cos_yaw,
            lidar_dirs=self._dirs(),
            safe_thresh=self.lidar_safe_thresh,
            gain=self.lidar_gain,
            ignore_ground_rays=False,
        )

        yaw_rate = _yaw_rate_toward(target_rel[:2], sin_yaw, cos_yaw)
        action = np.array([accel[0], accel[1], accel[2], yaw_rate], dtype=np.float32)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def act_swarm(
        self,
        obs_dict: dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> dict[str, np.ndarray]:
        _ = deterministic
        if not obs_dict:
            return {}
        sample_obs = next(iter(obs_dict.values()))
        n_agents = self._infer_n_agents(int(np.asarray(sample_obs).shape[-1]), len(obs_dict))
        return {
            agent_id: self._act_agent(obs, n_agents)
            for agent_id, obs in obs_dict.items()
        }
