"""Comprehensive unit & API compliance tests for physics, scenarios, SingleUAVEnv, and SwarmUAVEnv."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from uav_rl_lab.envs import (
    LIDAR_DIRS,
    SINGLE_SCENARIOS,
    SWARM_SCENARIOS,
    SingleUAVEnv,
    SwarmUAVEnv,
    get_scenario,
    list_scenarios,
    make_single_env,
)
from uav_rl_lab.envs.physics import (
    NoFlyZone,
    Obstacle,
    UAVState,
    WindField,
    compute_lidar,
    step_uav_dynamics,
)
from uav_rl_lab.types import RewardConfig, ScenarioConfig


# ---------------------------------------------------------------------------
# 1. Physics & LiDAR tests
# ---------------------------------------------------------------------------


def test_lidar_dirs_geometry() -> None:
    assert LIDAR_DIRS.shape == (26, 3)
    norms = np.linalg.norm(LIDAR_DIRS, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # 12 horizontal rays at z=0
    assert np.allclose(LIDAR_DIRS[:12, 2], 0.0, atol=1e-6)
    # 6 rays at +30 deg, 6 rays at -30 deg
    assert np.allclose(LIDAR_DIRS[12:18, 2], np.sin(np.deg2rad(30.0)), atol=1e-5)
    assert np.allclose(LIDAR_DIRS[18:24, 2], np.sin(np.deg2rad(-30.0)), atol=1e-5)
    # Up and down
    assert np.allclose(LIDAR_DIRS[24], [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(LIDAR_DIRS[25], [0.0, 0.0, -1.0], atol=1e-6)


def test_lidar_accuracy_cylinder_nfz_sphere_ground_wall_ceiling() -> None:
    max_range = 20.0
    arena_half_size = 40.0
    arena_height = 30.0

    # Place UAV at (0, 0, 8), yaw=0
    pos = np.array([0.0, 0.0, 8.0], dtype=np.float64)

    # Cylinder ahead along +x at x=10, r=2, height=15 -> front surface at x=8 -> dist=8.0
    cyl = Obstacle(
        pos=np.array([10.0, 0.0, 0.0]),
        radius=2.0,
        height=15.0,
        vel=np.zeros(3),
        kind="cylinder",
    )
    # NFZ along +y at y=12, r=3, z=[0, 30] -> surface at y=9 -> dist=9.0
    nfz = NoFlyZone(center_xy=np.array([0.0, 12.0]), radius=3.0, z_min=0.0, z_max=30.0)
    # Sphere along -x at x=-7, r=1.5 -> surface at x=-5.5 -> dist=5.5
    sph = Obstacle(
        pos=np.array([-7.0, 0.0, 8.0]),
        radius=1.5,
        height=3.0,
        vel=np.zeros(3),
        kind="sphere",
    )

    readings = compute_lidar(
        pos=pos,
        yaw=0.0,
        obstacles=[cyl, sph],
        nfzs=[nfz],
        arena_half_size=arena_half_size,
        arena_height=arena_height,
        max_range=max_range,
    )
    assert readings.shape == (26,)
    assert readings.dtype == np.float32
    assert np.all(readings >= 0.0) and np.all(readings <= 1.0)

    # Ray 0 (+x): cylinder at dist 8.0 -> 8 / 20 = 0.4
    assert np.isclose(readings[0], 8.0 / max_range, atol=1e-4)
    # Ray 3 (+y): NFZ at dist 9.0 -> 9 / 20 = 0.45
    assert np.isclose(readings[3], 9.0 / max_range, atol=1e-4)
    # Ray 6 (-x): sphere at dist 5.5 -> 5.5 / 20 = 0.275
    assert np.isclose(readings[6], 5.5 / max_range, atol=1e-4)
    # Ray 25 (down, -z): ground at z=0 -> dist 8.0 -> 0.4
    assert np.isclose(readings[25], 8.0 / max_range, atol=1e-4)
    # Ray 24 (up, +z): ceiling at z=30 -> dist 22 > max_range -> 1.0
    assert np.isclose(readings[24], 1.0, atol=1e-4)

    # Check wall and ceiling detection when placed near wall + ceiling
    near_corner = np.array([35.0, -34.0, 25.0], dtype=np.float64)
    wall_readings = compute_lidar(
        pos=near_corner,
        yaw=0.0,
        obstacles=[],
        nfzs=[],
        arena_half_size=arena_half_size,
        arena_height=arena_height,
        max_range=max_range,
    )
    # +x wall is 5.0m away -> 0.25
    assert np.isclose(wall_readings[0], 5.0 / max_range, atol=1e-4)
    # -y wall (ray 9) is 6.0m away -> 0.30
    assert np.isclose(wall_readings[9], 6.0 / max_range, atol=1e-4)
    # ceiling (ray 24) is 5.0m away -> 0.25
    assert np.isclose(wall_readings[24], 5.0 / max_range, atol=1e-4)

    # Check cylinder top-cap detection when hovering directly above cylinder
    above_cyl = np.array([10.0, 0.0, 19.0], dtype=np.float64)
    cap_readings = compute_lidar(
        pos=above_cyl,
        yaw=0.0,
        obstacles=[cyl],
        nfzs=[],
        arena_half_size=arena_half_size,
        arena_height=arena_height,
        max_range=max_range,
    )
    # Cylinder top is at z=15.0 -> downward distance = 4.0m -> 0.20
    assert np.isclose(cap_readings[25], 4.0 / max_range, atol=1e-4)

    # Check yaw rotation: rotating by +pi/2 aligns body +x (ray 0) with world +y (NFZ at 9.0m)
    rot_readings = compute_lidar(
        pos=pos,
        yaw=float(np.pi / 2.0),
        obstacles=[cyl, sph],
        nfzs=[nfz],
        arena_half_size=arena_half_size,
        arena_height=arena_height,
        max_range=max_range,
    )
    assert np.isclose(rot_readings[0], 9.0 / max_range, atol=1e-4)


def test_wind_field_and_uav_dynamics() -> None:
    rng = np.random.default_rng(123)
    wf = WindField(wind_mean=(4.0, -2.0, 0.0), gust_std=1.5, ou_theta=0.35)
    wf.reset(rng)
    for _ in range(20):
        wf.step(0.1, rng)
    w_low = wf.sample(np.array([0.0, 0.0, 2.0]))
    w_high = wf.sample(np.array([0.0, 0.0, 22.0]))
    assert w_low.shape == (3,)
    assert np.linalg.norm(w_high) > np.linalg.norm(w_low)

    # Zero wind stays zero
    wf_zero = WindField((0.0, 0.0, 0.0), 0.0)
    wf_zero.reset(rng)
    wf_zero.step(0.1, rng)
    assert np.allclose(wf_zero.sample(np.array([0.0, 0.0, 10.0])), 0.0)

    # Dynamics response, actuator scaling, energy, jerk
    s0 = UAVState(
        pos=np.array([0.0, 0.0, 10.0]),
        vel=np.zeros(3),
        yaw=0.0,
        tilt_xy=np.zeros(2),
        last_action=np.zeros(4),
    )
    act = np.array([1.0, 0.0, 0.5, 0.5], dtype=np.float32)
    s_full, e_full, j_full = step_uav_dynamics(
        s0, act, np.zeros(3), dt=0.1, drag_coeff=0.18, actuator_scale=1.0
    )
    s_fault, _, _ = step_uav_dynamics(
        s0, act, np.zeros(3), dt=0.1, drag_coeff=0.18, actuator_scale=0.65
    )
    assert s_full.vel[0] > s_fault.vel[0] > 0.0
    assert s_full.pos[0] > s_fault.pos[0] > 0.0
    assert e_full > 0.0
    assert j_full > 0.0

    # Pure wind pushes stationary UAV in wind direction
    s_wind, _, _ = step_uav_dynamics(
        s0, np.zeros(4), np.array([6.0, 0.0, 0.0]), dt=0.1, drag_coeff=0.25, actuator_scale=1.0
    )
    assert s_wind.vel[0] > 0.0


# ---------------------------------------------------------------------------
# 2. Scenario Catalog tests
# ---------------------------------------------------------------------------


def test_scenario_catalog_keys_and_overrides() -> None:
    expected_single = [
        "E1_Calm_Standard",
        "E2_Strong_Crosswind_Gust",
        "E3_Dense_Moving_Obstacles",
        "E4_Evasive_Target",
        "E5_Noisy_Delayed_Sensors",
        "E6_Unseen_Canyon_Corridor",
        "E7_Actuator_Fault_Drag",
    ]
    assert list_scenarios(swarm=False) == expected_single
    assert list(SINGLE_SCENARIOS.keys()) == expected_single

    expected_swarm = expected_single + ["E8_Swarm_Tight_Crossing_Dropout"]
    assert list_scenarios(swarm=True) == expected_swarm
    assert list(SWARM_SCENARIOS.keys()) == expected_swarm

    for name in expected_swarm:
        sc = get_scenario(name, swarm=True)
        assert sc.n_agents == 4
        assert sc.target_mode == "multi_patrol"
        assert sc.landing_phase_enabled is False

    e8 = get_scenario("E8_Swarm_Tight_Crossing_Dropout", swarm=True)
    assert e8.tight_crossing is True
    assert e8.agent_fault_index == 0
    assert np.isclose(e8.agent_fault_scale, 0.65)

    # Copy semantics + override application
    sc_mod = get_scenario("E1_Calm_Standard", swarm=False, max_steps=123, wind_gust_std=2.0)
    assert sc_mod.max_steps == 123
    assert sc_mod.wind_gust_std == 2.0
    assert SINGLE_SCENARIOS["E1_Calm_Standard"].max_steps != 123

    with pytest.raises(KeyError):
        get_scenario("NON_EXISTENT_SCENARIO")


# ---------------------------------------------------------------------------
# 3. SingleUAVEnv tests (Gymnasium check_env, determinism, mission flow)
# ---------------------------------------------------------------------------


REQUIRED_SINGLE_INFO_KEYS = {
    "success",
    "collided",
    "nfz_violated",
    "out_of_bounds",
    "target_dist",
    "locked_on",
    "phase",
    "landing_error",
    "landing_speed",
    "energy_step",
    "jerk_step",
    "wind_vec",
    "uav_pos",
    "target_pos",
    "landing_pad_pos",
    "track_progress",
}

REQUIRED_RENDER_KEYS = {
    "arena_half_size",
    "arena_height",
    "step",
    "phase",
    "scenario_name",
    "uav_positions",
    "uav_velocities",
    "target_positions",
    "landing_pad",
    "obstacles",
    "nfzs",
    "wind",
    "reward",
    "locked",
    "collided",
}


@pytest.mark.parametrize("scenario_name", list_scenarios(swarm=False))
def test_single_env_gymnasium_check_env_all_scenarios(scenario_name: str) -> None:
    env = make_single_env(scenario=scenario_name)
    check_env(env, skip_render_check=True)

    obs, info = env.reset(seed=42)
    assert obs.shape == (50,)
    assert obs.dtype == np.float32
    assert REQUIRED_SINGLE_INFO_KEYS.issubset(info.keys())

    obs2, reward, term, trunc, info2 = env.step(np.zeros(4, dtype=np.float32))
    assert obs2.shape == (50,)
    assert isinstance(reward, float)
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    assert REQUIRED_SINGLE_INFO_KEYS.issubset(info2.keys())

    rs = env.get_render_state()
    assert REQUIRED_RENDER_KEYS.issubset(rs.keys())
    assert rs["uav_positions"].shape == (1, 3)
    assert rs["uav_velocities"].shape == (1, 3)
    assert rs["target_positions"].shape == (1, 3)
    assert rs["landing_pad"].shape == (3,)
    assert rs["wind"].shape == (3,)
    env.close()


def test_single_env_history_dr_curriculum_and_determinism() -> None:
    env_hist = SingleUAVEnv(
        scenario="E5_Noisy_Delayed_Sensors",
        history_len=4,
        domain_randomization=True,
        curriculum_level=0.5,
    )
    check_env(env_hist, skip_render_check=True)
    assert env_hist.observation_space.shape == (200,)

    # Determinism check with identical seed + DR + noise + delay + history
    env_a = SingleUAVEnv(
        scenario="E5_Noisy_Delayed_Sensors",
        history_len=4,
        domain_randomization=True,
    )
    env_b = SingleUAVEnv(
        scenario="E5_Noisy_Delayed_Sensors",
        history_len=4,
        domain_randomization=True,
    )
    obs_a, _ = env_a.reset(seed=777)
    obs_b, _ = env_b.reset(seed=777)
    assert np.allclose(obs_a, obs_b)

    rng = np.random.default_rng(777)
    for _ in range(15):
        act = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        oa, ra, ta, tra, ia = env_a.step(act)
        ob, rb, tb, trb, ib = env_b.step(act)
        assert np.allclose(oa, ob)
        assert np.isclose(ra, rb)
        assert ta == tb and tra == trb
        if ta or tra:
            break

    # Dynamic curriculum setter
    env_a.set_curriculum_level(0.3)
    assert np.isclose(env_a.curriculum_level, 0.3)
    env_a.set_curriculum_level(1.0)
    assert np.isclose(env_a.curriculum_level, 1.0)


def test_single_env_track_to_landing_success_flow() -> None:
    # Small calm custom scenario with static target & zero obstacles to verify exact mission transitions
    cfg = ScenarioConfig(
        name="Test_Mission_Flow",
        n_static_obstacles=0,
        n_moving_obstacles=0,
        n_nfz=0,
        target_mode="static",
        target_speed=0.0,
        landing_phase_enabled=True,
        track_steps_required=5,
        lock_radius=4.5,
        landing_radius=2.5,
        safe_landing_speed=2.2,
    )
    rc = RewardConfig()
    env = SingleUAVEnv(scenario=cfg, reward_config=rc, curriculum_level=1.0)
    obs, _ = env.reset(seed=10)
    assert obs[21] == pytest.approx(0.0)  # track phase

    # Position UAV right on top of target to accumulate track_steps -> phase switches to landing
    env._uav.pos = env._target_pos.copy()
    env._uav.vel = np.zeros(3)
    switched = False
    for _ in range(8):
        obs, rew, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
        if info["phase"] == "landing":
            switched = True
            assert obs[21] == pytest.approx(1.0)
            assert not term
            break
    assert switched

    # Position UAV gently descending over landing pad within landing_radius & safe_landing_speed
    env._uav.pos = np.array([env._landing_pad[0] + 0.5, env._landing_pad[1], 0.65], dtype=np.float64)
    env._uav.vel = np.array([0.0, 0.0, -0.3], dtype=np.float64)
    obs, rew, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
    assert term is True
    assert info["success"] is True
    assert info["collided"] is False
    assert info["landing_error"] <= cfg.landing_radius
    assert info["landing_speed"] <= cfg.safe_landing_speed
    assert rew >= rc.landing_success_bonus - 5.0


# ---------------------------------------------------------------------------
# 4. SwarmUAVEnv tests (PettingZoo parallel_api_test, state(), E8, render)
# ---------------------------------------------------------------------------


REQUIRED_SWARM_INFO_KEYS = {
    "success",
    "collided",
    "uav_collided",
    "nfz_violated",
    "out_of_bounds",
    "mean_target_dist",
    "coverage_ratio",
    "min_sep",
    "energy_step",
    "jerk_step",
    "uav_collisions_step",
}


@pytest.mark.parametrize("scenario_name", list_scenarios(swarm=True))
def test_swarm_env_parallel_api_all_scenarios(scenario_name: str) -> None:
    env = SwarmUAVEnv(scenario=scenario_name, n_agents=4)
    parallel_api_test(env, num_cycles=60)

    obs, infos = env.reset(seed=42)
    assert env.possible_agents == ["uav_0", "uav_1", "uav_2", "uav_3"]
    assert env.agents == env.possible_agents
    for agent in env.possible_agents:
        assert env.observation_space(agent).shape == (78,)
        assert env.action_space(agent).shape == (4,)
        assert obs[agent].shape == (78,)
        assert obs[agent].dtype == np.float32
        assert np.all(np.isfinite(obs[agent]))
        assert REQUIRED_SWARM_INFO_KEYS.issubset(infos[agent].keys())

    g_state = env.state()
    assert g_state.shape == (env.state_dim,)
    assert g_state.dtype == np.float32
    assert np.all(np.isfinite(g_state))

    actions = {a: np.zeros(4, dtype=np.float32) for a in env.agents}
    obs2, rew2, term2, trunc2, infos2 = env.step(actions)
    for agent in env.possible_agents:
        assert obs2[agent].shape == (78,)
        assert isinstance(rew2[agent], float)
        assert isinstance(term2[agent], bool)
        assert isinstance(trunc2[agent], bool)
        assert REQUIRED_SWARM_INFO_KEYS.issubset(infos2[agent].keys())

    rs = env.get_render_state()
    assert REQUIRED_RENDER_KEYS.issubset(rs.keys())
    assert rs["uav_positions"].shape == (4, 3)
    assert rs["uav_velocities"].shape == (4, 3)
    assert rs["target_positions"].shape == (4, 3)
    assert rs["landing_pad"].shape == (3,)
    assert rs["wind"].shape == (3,)
    env.close()


def test_swarm_env_e8_fault_determinism_and_curriculum() -> None:
    env_a = SwarmUAVEnv(
        scenario="E8_Swarm_Tight_Crossing_Dropout",
        n_agents=4,
        domain_randomization=True,
    )
    env_b = SwarmUAVEnv(
        scenario="E8_Swarm_Tight_Crossing_Dropout",
        n_agents=4,
        domain_randomization=True,
    )

    obs_a, _ = env_a.reset(seed=99)
    obs_b, _ = env_b.reset(seed=99)
    assert np.allclose(env_a.state(), env_b.state())
    for a in env_a.possible_agents:
        assert np.allclose(obs_a[a], obs_b[a])

    # Step identically and verify determinism
    rng = np.random.default_rng(99)
    for _ in range(15):
        if not env_a.agents:
            break
        acts = {a: rng.uniform(-1.0, 1.0, size=4).astype(np.float32) for a in env_a.agents}
        oa, ra, ta, tra, _ = env_a.step(acts)
        ob, rb, tb, trb, _ = env_b.step(acts)
        assert np.allclose(env_a.state(), env_b.state())
        for a in oa:
            assert np.allclose(oa[a], ob[a])
            assert np.isclose(ra[a], rb[a])
            assert ta[a] == tb[a] and tra[a] == trb[a]

    # Verify E8 actuator degradation makes uav_0 accelerate less than uav_1 under identical calm thrust
    e8_calm = get_scenario(
        "E8_Swarm_Tight_Crossing_Dropout",
        swarm=True,
        wind_mean=(0.0, 0.0, 0.0),
        wind_gust_std=0.0,
    )
    env_f = SwarmUAVEnv(scenario=e8_calm, n_agents=4)
    env_f.reset(seed=7)
    env_f.step({a: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for a in env_f.agents})
    assert env_f._uavs[0].vel[0] < env_f._uavs[1].vel[0]

    env_f.set_curriculum_level(0.4)
    assert np.isclose(env_f.curriculum_level, 0.4)
