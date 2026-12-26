"""Benchmark scenario catalog (E1-E7 for Single-UAV and E1-E8 for 4-UAV Swarm)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from uav_rl_lab.types import ScenarioConfig


SINGLE_SCENARIOS: dict[str, ScenarioConfig] = {
    "E1_Calm_Standard": ScenarioConfig(
        name="E1_Calm_Standard",
        description="Standart sakin 3D ortam: orta engel yoğunluğu, yörünge hedefi ve hassas iniş.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=400,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=6,
        n_moving_obstacles=0,
        n_nfz=1,
        wind_mean=(0.0, 0.0, 0.0),
        wind_gust_std=0.0,
        wind_ou_theta=0.35,
        target_mode="orbit",
        target_speed=2.2,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.0,
        obs_delay_steps=0,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=False,
        tight_crossing=False,
    ),
    "E2_Strong_Crosswind_Gust": ScenarioConfig(
        name="E2_Strong_Crosswind_Gust",
        description="Güçlü yan rüzgar ve türbülanslı Ornstein-Uhlenbeck rüzgar hamleleri.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=420,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=6,
        n_moving_obstacles=0,
        n_nfz=1,
        wind_mean=(5.5, -2.5, 0.0),
        wind_gust_std=2.8,
        wind_ou_theta=0.45,
        target_mode="orbit",
        target_speed=2.2,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.0,
        obs_delay_steps=0,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=False,
        tight_crossing=False,
    ),
    "E3_Dense_Moving_Obstacles": ScenarioConfig(
        name="E3_Dense_Moving_Obstacles",
        description="Yoğun statik ve dinamik hareketli engeller ile çift yasak bölge (NFZ).",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=450,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=12,
        n_moving_obstacles=6,
        n_nfz=2,
        wind_mean=(1.5, 0.5, 0.0),
        wind_gust_std=0.8,
        wind_ou_theta=0.35,
        target_mode="orbit",
        target_speed=2.4,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.0,
        obs_delay_steps=0,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=False,
        tight_crossing=False,
    ),
    "E4_Evasive_Target": ScenarioConfig(
        name="E4_Evasive_Target",
        description="İHA'dan aktif kaçınan ve ani manevra yapan çevik hedef takibi.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=450,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=7,
        n_moving_obstacles=2,
        n_nfz=1,
        wind_mean=(1.0, -1.0, 0.0),
        wind_gust_std=0.6,
        wind_ou_theta=0.35,
        target_mode="evasive",
        target_speed=3.8,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.0,
        obs_delay_steps=0,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=False,
        tight_crossing=False,
    ),
    "E5_Noisy_Delayed_Sensors": ScenarioConfig(
        name="E5_Noisy_Delayed_Sensors",
        description="Gürültülü sensörler ve 3 adımlık gözlem gecikmesi altında kısmi gözlemlenebilir uçuş.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=450,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=8,
        n_moving_obstacles=2,
        n_nfz=1,
        wind_mean=(2.0, 1.0, 0.0),
        wind_gust_std=1.2,
        wind_ou_theta=0.35,
        target_mode="orbit",
        target_speed=2.4,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.05,
        obs_delay_steps=3,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=False,
        tight_crossing=False,
    ),
    "E6_Unseen_Canyon_Corridor": ScenarioConfig(
        name="E6_Unseen_Canyon_Corridor",
        description="Dağılım dışı (OOD) dar S-kıvrımlı kanyon koridoru, NFZ kapısı ve dar iniş alanı.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=500,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=14,
        n_moving_obstacles=2,
        n_nfz=2,
        wind_mean=(2.5, 0.0, 0.0),
        wind_gust_std=1.2,
        wind_ou_theta=0.40,
        target_mode="orbit",
        target_speed=2.0,
        landing_phase_enabled=True,
        track_steps_required=70,
        sensor_noise_std=0.01,
        obs_delay_steps=0,
        actuator_scale=1.0,
        drag_coeff=0.18,
        corridor_mode=True,
        tight_crossing=False,
    ),
    "E7_Actuator_Fault_Drag": ScenarioConfig(
        name="E7_Actuator_Fault_Drag",
        description="İtki/aktüatör kaybı (%65 güç) ve artan aerodinamik sürükleme altında sağlam uçuş.",
        arena_half_size=40.0,
        arena_height=30.0,
        max_steps=450,
        dt=0.1,
        n_agents=1,
        n_static_obstacles=7,
        n_moving_obstacles=1,
        n_nfz=1,
        wind_mean=(3.0, -1.5, 0.0),
        wind_gust_std=1.5,
        wind_ou_theta=0.35,
        target_mode="orbit",
        target_speed=2.2,
        landing_phase_enabled=True,
        track_steps_required=80,
        sensor_noise_std=0.0,
        obs_delay_steps=0,
        actuator_scale=0.65,
        drag_coeff=0.35,
        corridor_mode=False,
        tight_crossing=False,
    ),
}


def _adapt_single_to_swarm(cfg: ScenarioConfig) -> ScenarioConfig:
    """Adapt a Single-UAV scenario into a 4-UAV cooperative patrol scenario."""
    return replace(
        cfg,
        n_agents=4,
        target_mode="multi_patrol",
        landing_phase_enabled=False,
        description=f"[4-İHA Sürü] {cfg.description}",
    )


SWARM_SCENARIOS: dict[str, ScenarioConfig] = {
    name: _adapt_single_to_swarm(cfg) for name, cfg in SINGLE_SCENARIOS.items()
}
SWARM_SCENARIOS["E8_Swarm_Tight_Crossing_Dropout"] = ScenarioConfig(
    name="E8_Swarm_Tight_Crossing_Dropout",
    description="[4-İHA Sürü] Dar koridorda karşıt geçiş + uav_0 aktüatör arızası (%65 güç) altında çarpışmasız koordinasyon.",
    arena_half_size=40.0,
    arena_height=30.0,
    max_steps=450,
    dt=0.1,
    n_agents=4,
    n_static_obstacles=10,
    n_moving_obstacles=2,
    n_nfz=2,
    wind_mean=(2.5, -1.5, 0.0),
    wind_gust_std=1.4,
    wind_ou_theta=0.40,
    target_mode="multi_patrol",
    target_speed=2.4,
    landing_phase_enabled=False,
    track_steps_required=80,
    sensor_noise_std=0.02,
    obs_delay_steps=0,
    actuator_scale=1.0,
    drag_coeff=0.20,
    corridor_mode=True,
    tight_crossing=True,
    agent_fault_index=0,
    agent_fault_scale=0.65,
)


def list_scenarios(swarm: bool = False) -> list[str]:
    """Return ordered list of scenario names for Single-UAV or Swarm environments."""
    catalog = SWARM_SCENARIOS if swarm else SINGLE_SCENARIOS
    return list(catalog.keys())


def get_scenario(name: str, swarm: bool = False, **overrides: Any) -> ScenarioConfig:
    """Return a copy of the named ScenarioConfig with optional field overrides."""
    catalog = SWARM_SCENARIOS if swarm else SINGLE_SCENARIOS
    if name not in catalog:
        valid = ", ".join(catalog.keys())
        raise KeyError(f"Unknown scenario '{name}' (swarm={swarm}). Valid scenarios: {valid}")

    clean_overrides = dict(overrides)
    if "wind_mean" in clean_overrides and isinstance(clean_overrides["wind_mean"], list):
        clean_overrides["wind_mean"] = tuple(float(x) for x in clean_overrides["wind_mean"])

    return replace(catalog[name], **clean_overrides)
