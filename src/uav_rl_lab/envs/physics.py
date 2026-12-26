"""3D quadrotor physics, Ornstein-Uhlenbeck wind field, and vectorized 26-ray LiDAR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def _build_lidar_dirs() -> np.ndarray:
    """Build 26 unit ray directions in the UAV body frame.

    Layout:
      - 0..11  (12 rays): horizontal plane (z=0), every 30 deg from 0 to 330 deg
      - 12..17 (6 rays) : +30 deg elevation, every 60 deg from 0 to 300 deg
      - 18..23 (6 rays) : -30 deg elevation, every 60 deg from 0 to 300 deg
      - 24     (1 ray)  : straight up [0, 0, 1]
      - 25     (1 ray)  : straight down [0, 0, -1]
    """
    dirs: list[list[float]] = []

    # 12 horizontal rays
    for az in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        dirs.append([float(np.cos(az)), float(np.sin(az)), 0.0])

    # 6 rays at +30 deg elevation
    elev_pos = np.deg2rad(30.0)
    cos_p, sin_p = float(np.cos(elev_pos)), float(np.sin(elev_pos))
    for az in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
        dirs.append([cos_p * float(np.cos(az)), cos_p * float(np.sin(az)), sin_p])

    # 6 rays at -30 deg elevation
    elev_neg = np.deg2rad(-30.0)
    cos_n, sin_n = float(np.cos(elev_neg)), float(np.sin(elev_neg))
    for az in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
        dirs.append([cos_n * float(np.cos(az)), cos_n * float(np.sin(az)), sin_n])

    # Straight up and straight down
    dirs.append([0.0, 0.0, 1.0])
    dirs.append([0.0, 0.0, -1.0])

    arr = np.asarray(dirs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / norms).astype(np.float32)


LIDAR_DIRS: np.ndarray = _build_lidar_dirs()

# Physical limits for 3D quadrotor dynamics
MAX_ACCEL_XY: float = 8.0
MAX_ACCEL_Z: float = 6.0
MAX_SPEED_XY: float = 12.0
MAX_SPEED_Z: float = 6.0
MAX_YAW_RATE: float = 1.8
ACTUATOR_TAU: float = 0.15
MAX_TILT_RAD: float = 0.55
UAV_BODY_RADIUS: float = 0.45


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class Obstacle:
    """3D obstacle represented as either a vertical finite cylinder or a sphere.

    For kind == "cylinder":
        pos is (x, y, z_base), cylinder spans z in [pos[2], pos[2] + height].
    For kind == "sphere":
        pos is (x, y, z_center), radius is sphere radius.
    """

    pos: np.ndarray
    radius: float
    height: float
    vel: np.ndarray
    kind: str = "cylinder"

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64).reshape(3)
        self.vel = np.asarray(self.vel, dtype=np.float64).reshape(3)
        self.radius = float(self.radius)
        self.height = float(self.height)


@dataclass
class NoFlyZone:
    """Cylindrical vertical geofenced No-Fly Zone (NFZ)."""

    center_xy: np.ndarray
    radius: float
    z_min: float
    z_max: float

    def __post_init__(self) -> None:
        self.center_xy = np.asarray(self.center_xy, dtype=np.float64).reshape(2)
        self.radius = float(self.radius)
        self.z_min = float(self.z_min)
        self.z_max = float(self.z_max)


@dataclass
class UAVState:
    """Full kinematic and actuator state of a single 3D quadrotor."""

    pos: np.ndarray
    vel: np.ndarray
    yaw: float
    tilt_xy: np.ndarray
    last_action: np.ndarray
    energy: float = 0.0
    alive: bool = True

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64).reshape(3)
        self.vel = np.asarray(self.vel, dtype=np.float64).reshape(3)
        self.yaw = float(self.yaw)
        self.tilt_xy = np.asarray(self.tilt_xy, dtype=np.float64).reshape(2)
        self.last_action = np.asarray(self.last_action, dtype=np.float64).reshape(4)
        self.energy = float(self.energy)
        self.alive = bool(self.alive)


class WindField:
    """3D wind field combining steady mean wind, Ornstein-Uhlenbeck gusts, and altitude gradient."""

    def __init__(
        self,
        wind_mean: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        gust_std: float = 0.0,
        ou_theta: float = 0.35,
    ) -> None:
        self.wind_mean = np.asarray(wind_mean, dtype=np.float64).reshape(3)
        self.gust_std = float(max(0.0, gust_std))
        self.ou_theta = float(max(1e-4, ou_theta))
        self.gust = np.zeros(3, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        """Reset OU gust state using the supplied RNG."""
        if self.gust_std > 0.0:
            scale = np.array([self.gust_std, self.gust_std, 0.35 * self.gust_std], dtype=np.float64)
            self.gust = rng.normal(0.0, scale * 0.5)
        else:
            self.gust = np.zeros(3, dtype=np.float64)
        return (self.wind_mean + self.gust).copy()

    def step(self, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Advance OU gust process by dt seconds."""
        if self.gust_std <= 0.0:
            self.gust[:] = 0.0
            return self.wind_mean.copy()

        # Exact discrete OU transition so stationary standard deviation matches gust_std
        decay = float(np.exp(-self.ou_theta * dt))
        noise_coeff = float(np.sqrt(max(0.0, 1.0 - decay * decay)))
        sigma = np.array([self.gust_std, self.gust_std, 0.35 * self.gust_std], dtype=np.float64)
        self.gust = decay * self.gust + noise_coeff * sigma * rng.standard_normal(3)
        return (self.wind_mean + self.gust).copy()

    def sample(self, pos: np.ndarray) -> np.ndarray:
        """Sample wind velocity vector (3,) at world position pos with gentle altitude gradient."""
        z = float(max(0.0, pos[2]))
        # Gentle logarithmic/linear boundary-layer gradient: 0.85 at ground -> 1.15 at z=25m
        alt_scale = 0.85 + 0.30 * min(z / 25.0, 1.5)
        return ((self.wind_mean + self.gust) * alt_scale).astype(np.float64)


def compute_lidar(
    pos: np.ndarray,
    yaw: float,
    obstacles: Sequence[Obstacle],
    nfzs: Sequence[NoFlyZone],
    arena_half_size: float,
    arena_height: float,
    max_range: float = 20.0,
) -> np.ndarray:
    """Compute 26 vectorized LiDAR ray distances normalized to [0.0, 1.0].

    Detects:
      - Arena walls (+/-arena_half_size in x and y)
      - Ground (z = 0.0) and ceiling (z = arena_height)
      - Cylindrical obstacles (curved side + top/bottom caps)
      - Spherical obstacles
      - Cylindrical No-Fly Zones (side + top/bottom caps)
    """
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    max_r = float(max(1e-6, max_range))

    # Rotate body-frame unit rays into world frame by yaw around Z
    c_yaw = float(np.cos(yaw))
    s_yaw = float(np.sin(yaw))
    bx = LIDAR_DIRS[:, 0].astype(np.float64)
    by = LIDAR_DIRS[:, 1].astype(np.float64)
    bz = LIDAR_DIRS[:, 2].astype(np.float64)

    dx = c_yaw * bx - s_yaw * by
    dy = s_yaw * bx + c_yaw * by
    dz = bz

    t_min = np.full(26, max_r, dtype=np.float64)
    eps = 1e-12

    # 1. Arena bounding planes (walls, ground, ceiling)
    # +x wall
    mask = dx > eps
    if np.any(mask):
        t = np.maximum(0.0, (arena_half_size - px) / dx[mask])
        t_min[mask] = np.minimum(t_min[mask], t)
    # -x wall
    mask = dx < -eps
    if np.any(mask):
        t = np.maximum(0.0, (-arena_half_size - px) / dx[mask])
        t_min[mask] = np.minimum(t_min[mask], t)
    # +y wall
    mask = dy > eps
    if np.any(mask):
        t = np.maximum(0.0, (arena_half_size - py) / dy[mask])
        t_min[mask] = np.minimum(t_min[mask], t)
    # -y wall
    mask = dy < -eps
    if np.any(mask):
        t = np.maximum(0.0, (-arena_half_size - py) / dy[mask])
        t_min[mask] = np.minimum(t_min[mask], t)
    # Ceiling z = arena_height
    mask = dz > eps
    if np.any(mask):
        t = np.maximum(0.0, (arena_height - pz) / dz[mask])
        t_min[mask] = np.minimum(t_min[mask], t)
    # Ground z = 0.0
    mask = dz < -eps
    if np.any(mask):
        t = np.maximum(0.0, (0.0 - pz) / dz[mask])
        t_min[mask] = np.minimum(t_min[mask], t)

    # 2. Gather finite vertical cylinders (cylinder obstacles + NFZs) and spheres
    cyl_cx: list[float] = []
    cyl_cy: list[float] = []
    cyl_r: list[float] = []
    cyl_zmin: list[float] = []
    cyl_zmax: list[float] = []

    sph_x: list[float] = []
    sph_y: list[float] = []
    sph_z: list[float] = []
    sph_r: list[float] = []

    for obs in obstacles:
        if obs.kind == "sphere":
            sph_x.append(float(obs.pos[0]))
            sph_y.append(float(obs.pos[1]))
            sph_z.append(float(obs.pos[2]))
            sph_r.append(float(obs.radius))
        else:
            cyl_cx.append(float(obs.pos[0]))
            cyl_cy.append(float(obs.pos[1]))
            cyl_r.append(float(obs.radius))
            cyl_zmin.append(float(obs.pos[2]))
            cyl_zmax.append(float(obs.pos[2] + obs.height))

    for nfz in nfzs:
        cyl_cx.append(float(nfz.center_xy[0]))
        cyl_cy.append(float(nfz.center_xy[1]))
        cyl_r.append(float(nfz.radius))
        cyl_zmin.append(float(nfz.z_min))
        cyl_zmax.append(float(nfz.z_max))

    # Vectorized ray vs finite vertical cylinders: shapes (26, M)
    if cyl_cx:
        cx = np.asarray(cyl_cx, dtype=np.float64)[None, :]
        cy = np.asarray(cyl_cy, dtype=np.float64)[None, :]
        cr = np.asarray(cyl_r, dtype=np.float64)[None, :]
        czmin = np.asarray(cyl_zmin, dtype=np.float64)[None, :]
        czmax = np.asarray(cyl_zmax, dtype=np.float64)[None, :]

        ox = px - cx  # (1, M)
        oy = py - cy  # (1, M)
        c_term = ox * ox + oy * oy - cr * cr  # (1, M)

        # If ray origin is already inside any cylinder, distance is 0.0
        inside_cyl = (c_term <= 0.0) & (pz >= czmin) & (pz <= czmax)
        if np.any(inside_cyl):
            return np.zeros(26, dtype=np.float32)

        dx_col = dx[:, None]  # (26, 1)
        dy_col = dy[:, None]  # (26, 1)
        dz_col = dz[:, None]  # (26, 1)

        a = dx_col * dx_col + dy_col * dy_col  # (26, 1)
        b_half = ox * dx_col + oy * dy_col  # (26, M)
        disc = b_half * b_half - a * c_term  # (26, M)

        valid_side_ray = (a > eps) & (disc >= 0.0)
        safe_a = np.where(a > eps, a, 1.0)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

        t1 = (-b_half - sqrt_disc) / safe_a
        t2 = (-b_half + sqrt_disc) / safe_a

        z1 = pz + t1 * dz_col
        z2 = pz + t2 * dz_col

        hit1 = valid_side_ray & (t1 >= 0.0) & (z1 >= czmin) & (z1 <= czmax)
        hit2 = valid_side_ray & (t2 >= 0.0) & (z2 >= czmin) & (z2 <= czmax)

        t_cyl = np.full((26, len(cyl_cx)), max_r, dtype=np.float64)
        t_cyl = np.where(hit1, np.minimum(t_cyl, t1), t_cyl)
        t_cyl = np.where(hit2, np.minimum(t_cyl, t2), t_cyl)

        # End-cap intersections (z = z_min and z = z_max)
        dz_nz = np.abs(dz_col) > eps
        safe_dz = np.where(dz_nz, dz_col, 1.0)
        r_sq = cr * cr

        for z_cap in (czmin, czmax):
            t_cap = (z_cap - pz) / safe_dz
            hx = px + t_cap * dx_col - cx
            hy = py + t_cap * dy_col - cy
            hit_cap = dz_nz & (t_cap >= 0.0) & ((hx * hx + hy * hy) <= r_sq)
            t_cyl = np.where(hit_cap, np.minimum(t_cyl, t_cap), t_cyl)

        t_min = np.minimum(t_min, np.min(t_cyl, axis=1))

    # Vectorized ray vs spheres: shapes (26, K)
    if sph_x:
        sx = np.asarray(sph_x, dtype=np.float64)[None, :]
        sy = np.asarray(sph_y, dtype=np.float64)[None, :]
        sz = np.asarray(sph_z, dtype=np.float64)[None, :]
        sr = np.asarray(sph_r, dtype=np.float64)[None, :]

        ox = px - sx
        oy = py - sy
        oz = pz - sz
        c_term = ox * ox + oy * oy + oz * oz - sr * sr

        if np.any(c_term <= 0.0):
            return np.zeros(26, dtype=np.float32)

        dx_col = dx[:, None]
        dy_col = dy[:, None]
        dz_col = dz[:, None]

        # ||d|| == 1 so a == 1
        b_half = ox * dx_col + oy * dy_col + oz * dz_col
        disc = b_half * b_half - c_term
        valid = disc >= 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

        t1 = -b_half - sqrt_disc
        t2 = -b_half + sqrt_disc

        t_sph = np.full((26, len(sph_x)), max_r, dtype=np.float64)
        t_sph = np.where(valid & (t1 >= 0.0), np.minimum(t_sph, t1), t_sph)
        t_sph = np.where(valid & (t2 >= 0.0), np.minimum(t_sph, t2), t_sph)

        t_min = np.minimum(t_min, np.min(t_sph, axis=1))

    return np.clip(t_min / max_r, 0.0, 1.0).astype(np.float32)


def step_uav_dynamics(
    state: UAVState,
    action: np.ndarray,
    wind: np.ndarray,
    dt: float,
    drag_coeff: float = 0.18,
    actuator_scale: float = 1.0,
) -> tuple[UAVState, float, float]:
    """Advance continuous 3D quadrotor dynamics by one timestep dt.

    Action is [ax, ay, az, yaw_rate] in [-1.0, 1.0].
    Includes first-order actuator response lag, quadratic+linear air drag relative
    to the wind vector, speed/acceleration limits, tilt estimation, energy, and jerk.

    Returns:
        (new_state, energy_step, jerk_step)
    """
    act_cmd = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
    wind_vec = np.asarray(wind, dtype=np.float64).reshape(3)
    dt_f = float(dt)
    scale = float(max(0.05, actuator_scale))
    drag_c = float(max(0.0, drag_coeff))

    # Action smoothness (jerk proxy) normalized per step for stable reward scaling
    jerk_step = float(np.linalg.norm(act_cmd - state.last_action))

    # First-order actuator lag
    alpha = float(min(1.0, dt_f / max(ACTUATOR_TAU, 1e-6)))
    eff_act = (1.0 - alpha) * state.last_action + alpha * act_cmd

    # Control thrust acceleration scaled by actuator health
    cmd_accel = np.array(
        [
            eff_act[0] * MAX_ACCEL_XY * scale,
            eff_act[1] * MAX_ACCEL_XY * scale,
            eff_act[2] * MAX_ACCEL_Z * scale,
        ],
        dtype=np.float64,
    )

    # Aerodynamic drag relative to moving air mass (wind)
    v_rel = state.vel - wind_vec
    v_rel_norm = float(np.linalg.norm(v_rel))
    drag_accel = -drag_c * v_rel - 0.02 * drag_c * v_rel_norm * v_rel

    total_accel = cmd_accel + drag_accel
    # Clamp total acceleration smoothly for numerical safety
    accel_xy_norm = float(np.hypot(total_accel[0], total_accel[1]))
    if accel_xy_norm > 12.0:
        total_accel[:2] *= 12.0 / accel_xy_norm
    total_accel[2] = float(np.clip(total_accel[2], -9.0, 9.0))

    # Semi-implicit Euler integration
    new_vel = state.vel + total_accel * dt_f
    speed_xy = float(np.hypot(new_vel[0], new_vel[1]))
    if speed_xy > MAX_SPEED_XY:
        new_vel[:2] *= MAX_SPEED_XY / speed_xy
    new_vel[2] = float(np.clip(new_vel[2], -MAX_SPEED_Z, MAX_SPEED_Z))

    new_pos = state.pos + new_vel * dt_f
    new_yaw = wrap_angle(state.yaw + eff_act[3] * MAX_YAW_RATE * scale * dt_f)

    # Smooth lateral tilt indicator proportional to horizontal thrust
    target_tilt = np.clip(cmd_accel[:2] / MAX_ACCEL_XY, -1.0, 1.0) * MAX_TILT_RAD
    new_tilt = 0.6 * state.tilt_xy + 0.4 * target_tilt

    # Hover baseline + quadratic thrust power proxy
    energy_step = float(
        0.20 + float(np.sum(eff_act[:3] * eff_act[:3])) + 0.10 * float(eff_act[3] * eff_act[3])
    )
    new_energy = state.energy + energy_step

    new_state = UAVState(
        pos=new_pos,
        vel=new_vel,
        yaw=new_yaw,
        tilt_xy=new_tilt,
        last_action=act_cmd.copy(),
        energy=new_energy,
        alive=state.alive,
    )
    return new_state, energy_step, jerk_step


def obstacle_surface_distance(pos: np.ndarray, obs: Obstacle) -> float:
    """Signed surface clearance from point pos to obstacle obs (<= 0 means inside)."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    if obs.kind == "sphere":
        return float(np.linalg.norm(p - obs.pos) - obs.radius)

    # Finite vertical cylinder spanning [z_min, z_max]
    d_xy = float(np.hypot(p[0] - obs.pos[0], p[1] - obs.pos[1])) - obs.radius
    z_min = float(obs.pos[2])
    z_max = float(obs.pos[2] + obs.height)
    if p[2] < z_min:
        d_z = z_min - float(p[2])
    elif p[2] > z_max:
        d_z = float(p[2]) - z_max
    else:
        d_z = 0.0

    if d_xy <= 0.0 and d_z <= 0.0:
        return max(d_xy, -min(float(p[2]) - z_min, z_max - float(p[2])))
    if d_xy > 0.0 and d_z > 0.0:
        return float(np.hypot(d_xy, d_z))
    return max(d_xy, d_z)


def nfz_surface_distance(pos: np.ndarray, nfz: NoFlyZone) -> float:
    """Signed surface clearance from point pos to cylindrical NFZ (<= 0 means inside)."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    d_xy = float(np.hypot(p[0] - nfz.center_xy[0], p[1] - nfz.center_xy[1])) - nfz.radius
    if p[2] < nfz.z_min:
        d_z = nfz.z_min - float(p[2])
    elif p[2] > nfz.z_max:
        d_z = float(p[2]) - nfz.z_max
    else:
        d_z = 0.0

    if d_xy <= 0.0 and d_z <= 0.0:
        return max(d_xy, -min(float(p[2]) - nfz.z_min, nfz.z_max - float(p[2])))
    if d_xy > 0.0 and d_z > 0.0:
        return float(np.hypot(d_xy, d_z))
    return max(d_xy, d_z)


def check_obstacle_collision(
    pos: np.ndarray,
    obstacles: Sequence[Obstacle],
    body_radius: float = UAV_BODY_RADIUS,
) -> bool:
    """Return True if UAV body sphere collides with any obstacle."""
    for obs in obstacles:
        if obstacle_surface_distance(pos, obs) <= body_radius:
            return True
    return False


def check_nfz_violation(
    pos: np.ndarray,
    nfzs: Sequence[NoFlyZone],
    body_radius: float = 0.0,
) -> bool:
    """Return True if UAV enters any No-Fly Zone."""
    for nfz in nfzs:
        if nfz_surface_distance(pos, nfz) <= body_radius:
            return True
    return False


def min_hazard_clearance(
    pos: np.ndarray,
    obstacles: Sequence[Obstacle],
    nfzs: Sequence[NoFlyZone],
    body_radius: float = UAV_BODY_RADIUS,
) -> float:
    """Return minimum positive clearance from UAV body to nearest obstacle or NFZ."""
    best = float("inf")
    for obs in obstacles:
        best = min(best, obstacle_surface_distance(pos, obs) - body_radius)
    for nfz in nfzs:
        best = min(best, nfz_surface_distance(pos, nfz))
    return float(best)


def step_moving_obstacles(
    obstacles: Sequence[Obstacle],
    dt: float,
    arena_half_size: float,
    arena_height: float,
) -> None:
    """Update moving obstacle positions in-place with smooth arena wall reflection."""
    margin_xy = 2.0
    for obs in obstacles:
        if float(np.linalg.norm(obs.vel)) <= 1e-8:
            continue
        obs.pos = obs.pos + obs.vel * dt
        limit_xy = arena_half_size - obs.radius - margin_xy
        if obs.pos[0] > limit_xy:
            obs.pos[0] = limit_xy
            obs.vel[0] = -abs(obs.vel[0])
        elif obs.pos[0] < -limit_xy:
            obs.pos[0] = -limit_xy
            obs.vel[0] = abs(obs.vel[0])

        if obs.pos[1] > limit_xy:
            obs.pos[1] = limit_xy
            obs.vel[1] = -abs(obs.vel[1])
        elif obs.pos[1] < -limit_xy:
            obs.pos[1] = -limit_xy
            obs.vel[1] = abs(obs.vel[1])

        if obs.kind == "sphere":
            z_low = obs.radius + 2.5
            z_high = arena_height - obs.radius - 2.5
            if obs.pos[2] > z_high:
                obs.pos[2] = z_high
                obs.vel[2] = -abs(obs.vel[2])
            elif obs.pos[2] < z_low:
                obs.pos[2] = z_low
                obs.vel[2] = abs(obs.vel[2])
        else:
            obs.pos[2] = 0.0
            obs.vel[2] = 0.0
