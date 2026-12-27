"""Gerçekçi 3D Tek-İHA ve Çoklu-İHA Filo Görev Planlayıcı ve Simülasyon Motoru.

Bu modül, mevcut eğitilmiş RL modellerini (`v5 RetNorm-PPO`, `GRU-PPO`, `SAC`, `TD3`)
ve klasik kontrolcüleri (`PDControllerSinglePolicy`, `HeuristicSwarmPolicy`) yeniden
eğitim gerektirmeden gerçek dünya görevlerinde (Kargo Teslimatı, Arama-Kurtarma,
Kule Denetimi, Çoklu Rota Devriyesi, Formasyon Eskortu, Karma 4-İHA Filo Operasyonu)
çalıştırır ve etkileşimli 3D WebGL görselleştirici için birleşik kare zaman çizelgesi üretir.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from uav_rl_lab.envs.physics import (
    LIDAR_DIRS,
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
    obstacle_surface_distance,
    step_moving_obstacles,
    step_uav_dynamics,
)
from uav_rl_lab.envs.single_uav_env import SingleUAVEnv
from uav_rl_lab.envs.swarm_uav_env import SwarmUAVEnv

DRONE_COLORS: list[str] = [
    "#38bdf8",  # İHA-1: Gök Mavisi
    "#4ade80",  # İHA-2: Zümrüt Yeşili
    "#c084fc",  # İHA-3: Mor
    "#fb923c",  # İHA-4: Turuncu
]

TASK_KIND_LABELS: dict[str, str] = {
    "waypoint": "Rota Noktası",
    "pickup": "Kargo Yükleme",
    "deliver": "Kargo Teslimatı",
    "scan": "Arama-Kurtarma Taraması",
    "inspect": "Yapı / Kule Denetimi",
    "track_target": "Hareketli Hedef Takibi",
    "escort": "Formasyon Eskortu",
    "land": "Hassas İniş (Üsse Dönüş)",
}

TASK_KIND_ICONS: dict[str, str] = {
    "waypoint": "📍",
    "pickup": "📥",
    "deliver": "📦",
    "scan": "🔍",
    "inspect": "🏗️",
    "track_target": "🎯",
    "escort": "🛡️",
    "land": "🛬",
}


@dataclass
class MissionTask:
    """Bir İHA'ya atanan tekil görev adımı."""

    task_id: str
    kind: str  # waypoint, pickup, deliver, scan, inspect, track_target, escort, land
    label: str
    target_pos: tuple[float, float, float]
    radius: float = 3.6
    dwell_steps: int = 10
    target_index: int = -1
    formation_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DroneMissionPlan:
    """Tek bir İHA'nın kimliği, başlangıç noktası, iniş pisti ve sıralı görev listesi."""

    drone_id: str
    role_name: str
    color: str
    start_pos: tuple[float, float, float]
    landing_pad: tuple[float, float, float]
    tasks: list[MissionTask]
    starts_with_cargo: bool = False


@dataclass
class MovingTargetSpec:
    """Görev dünyasındaki hareketli 3D hedef aracı tanımı."""

    name: str
    mode: str = "orbit"  # orbit, evasive, static
    center: tuple[float, float, float] = (0.0, 0.0, 11.0)
    orbit_radius: tuple[float, float, float] = (10.0, 8.0, 2.0)
    speed: float = 2.2
    phase: float = 0.0


@dataclass
class MissionBlueprint:
    """Tam 3D operasyon senaryosu: dünya geometrisi, rüzgar, hedefler ve filo görevleri."""

    mission_id: str
    name: str
    category: str  # "single" | "fleet"
    description: str
    drone_plans: list[DroneMissionPlan]
    arena_half_size: float = 40.0
    arena_height: float = 30.0
    max_steps: int = 520
    dt: float = 0.1
    wind_mean: tuple[float, float, float] = (1.5, -0.8, 0.0)
    wind_gust_std: float = 0.7
    wind_ou_theta: float = 0.35
    drag_coeff: float = 0.18
    actuator_scale: float = 1.0
    sensor_noise_std: float = 0.0
    obs_delay_steps: int = 0
    default_atmosphere: str = "day"  # day, sunset, night
    moving_targets: list[MovingTargetSpec] = field(default_factory=list)
    obstacles: list[dict[str, Any]] = field(default_factory=list)
    nfzs: list[dict[str, Any]] = field(default_factory=list)
    extra_static_obstacles: int = 0
    extra_moving_obstacles: int = 0
    extra_nfzs: int = 0
    lidar_max_range: float = 20.0
    safe_landing_speed: float = 2.6


def _cyl(
    x: float,
    y: float,
    radius: float,
    height: float,
    style: str = "building",
    label: str = "",
) -> dict[str, Any]:
    return {
        "pos": [float(x), float(y), 0.0],
        "radius": float(radius),
        "height": float(height),
        "vel": [0.0, 0.0, 0.0],
        "kind": "cylinder",
        "style": style,
        "label": label,
    }


def _moving_sph(
    x: float,
    y: float,
    z: float,
    radius: float,
    vx: float,
    vy: float,
    vz: float = 0.0,
) -> dict[str, Any]:
    return {
        "pos": [float(x), float(y), float(z)],
        "radius": float(radius),
        "height": float(2.0 * radius),
        "vel": [float(vx), float(vy), float(vz)],
        "kind": "sphere",
        "style": "aerostat",
        "label": "Hava Trafik Engeli",
    }


def _nfz(x: float, y: float, radius: float, z_max: float = 30.0, label: str = "NFZ") -> dict[str, Any]:
    return {
        "center_xy": [float(x), float(y)],
        "radius": float(radius),
        "z_min": 0.0,
        "z_max": float(z_max),
        "label": label,
    }


def _build_mission_catalog() -> dict[str, MissionBlueprint]:
    """8 hazır gerçekçi Tek-İHA ve 4-İHA Filo görevi kataloğunu oluştur."""
    catalog: dict[str, MissionBlueprint] = {}

    # ------------------------------------------------------------------
    # M1: Tek İHA — Otonom Kargo & Acil İlaç Teslimatı
    # ------------------------------------------------------------------
    catalog["M1_Tek_Kargo_Teslimat"] = MissionBlueprint(
        mission_id="M1_Tek_Kargo_Teslimat",
        name="📦 Tek İHA — Şehir İçi Otonom Kargo & İlaç Teslimatı",
        category="single",
        description=(
            "Lojistik merkezden kalkan İHA, şehir binaları ve yasak hava sahası (NFZ) "
            "arasından geçerek iki ayrı teslimat bölgesine kargo paketi bırakır ve ana üs "
            "helipadine hassas iniş gerçekleştirir."
        ),
        wind_mean=(1.8, -0.9, 0.0),
        wind_gust_std=0.8,
        max_steps=520,
        default_atmosphere="day",
        obstacles=[
            _cyl(-18.0, -4.0, 2.8, 19.0, "skyscraper", "Plaza Kuzey"),
            _cyl(4.0, 6.0, 3.0, 22.0, "skyscraper", "Merkez Kule"),
            _cyl(14.0, -8.0, 2.7, 17.0, "building", "Lojistik Blok"),
            _cyl(-2.0, -18.0, 2.7, 15.0, "industrial", "Enerji Santrali"),
            _cyl(-22.0, 16.0, 2.8, 18.0, "building", "Rezidans B"),
            _cyl(22.0, 20.0, 2.5, 16.0, "tower", "Radyo Kulesi"),
        ],
        nfzs=[
            _nfz(-2.0, -2.0, 4.4, 30.0, "Hastane Hava Sahası"),
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="Otonom Kargo",
                color=DRONE_COLORS[0],
                start_pos=(-26.0, -24.0, 6.5),
                landing_pad=(24.0, -22.0, 0.0),
                starts_with_cargo=True,
                tasks=[
                    MissionTask("m1_t1", "deliver", "Teslimat Bölgesi A (Acil Paket)", (-6.0, 20.0, 9.0), radius=3.8, dwell_steps=12),
                    MissionTask("m1_t2", "pickup", "Ara İkmal Noktası", (8.0, 22.0, 10.0), radius=3.8, dwell_steps=8),
                    MissionTask("m1_t3", "deliver", "Teslimat Bölgesi B (Tıbbi Kargo)", (24.0, 4.0, 9.0), radius=3.8, dwell_steps=12),
                    MissionTask("m1_t4", "land", "Ana Üs Helipad İnişi", (24.0, -22.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # M2: Tek İHA — Gece Arama & Kurtarma (SAR) Operasyonu
    # ------------------------------------------------------------------
    catalog["M2_Tek_Arama_Kurtarma"] = MissionBlueprint(
        mission_id="M2_Tek_Arama_Kurtarma",
        name="🔍 Tek İHA — Gece Arama & Kurtarma (SAR) Taraması",
        category="single",
        description=(
            "Gece görüşü ve termal tarama konisi ile 3 farklı afet sektörünü tarayan İHA, "
            "kayıp acil durum sinyalini tespit edip doğruladıktan sonra sağlık üssüne hassas iniş yapar."
        ),
        wind_mean=(2.2, 1.0, 0.0),
        wind_gust_std=1.1,
        max_steps=560,
        default_atmosphere="night",
        obstacles=[
            _cyl(0.0, 4.0, 2.9, 20.0, "tower", "İletişim Kulesi"),
            _cyl(-14.0, -6.0, 2.6, 16.0, "building", "Depo A"),
            _cyl(9.0, 2.0, 2.7, 18.0, "skyscraper", "Ofis Kulesi"),
            _cyl(4.0, -15.0, 2.6, 15.0, "industrial", "Tesis B"),
            _moving_sph(-2.0, 10.0, 13.5, 1.7, 1.4, -0.9, 0.15),
        ],
        nfzs=[
            _nfz(-2.0, -6.0, 4.5, 30.0, "Yüksek Gerilim NFZ"),
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="Arama & Kurtarma",
                color="#38bdf8",
                start_pos=(-26.0, 22.0, 9.5),
                landing_pad=(-24.0, -24.0, 0.0),
                starts_with_cargo=False,
                tasks=[
                    MissionTask("m2_t1", "scan", "Sektör 1 — Kuzey Taraması", (-8.0, 20.0, 11.0), radius=4.0, dwell_steps=14),
                    MissionTask("m2_t2", "scan", "Sektör 2 — Doğu Taraması", (22.0, 16.0, 11.0), radius=4.0, dwell_steps=14),
                    MissionTask("m2_t3", "scan", "Sektör 3 — SOS Sinyal Doğrulama", (18.0, -18.0, 10.0), radius=4.0, dwell_steps=16),
                    MissionTask("m2_t4", "waypoint", "Dönüş Koridoru", (-6.0, -24.0, 10.0), radius=4.0, dwell_steps=6),
                    MissionTask("m2_t5", "land", "Sağlık Üssü Helipad İnişi", (-24.0, -24.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # M3: Tek İHA — 3D İletişim Kulesi & Altyapı Denetimi
    # ------------------------------------------------------------------
    catalog["M3_Tek_Kule_Denetim"] = MissionBlueprint(
        mission_id="M3_Tek_Kule_Denetim",
        name="🏗️ Tek İHA — 3D İletişim Kulesi & Altyapı Denetimi",
        category="single",
        description=(
            "Merkezdeki 25 metrelik yüksek iletişim kulesinin etrafında alt, orta ve tepe "
            "irtifalarında 4 aşamalı yapısal denetim uçuşu yaparak servis pistine iniş gerçekleştirir."
        ),
        wind_mean=(2.8, -1.2, 0.0),
        wind_gust_std=1.2,
        max_steps=520,
        default_atmosphere="sunset",
        obstacles=[
            _cyl(0.0, 0.0, 3.2, 25.0, "tower", "Ana İletişim Kulesi"),
            _cyl(-18.0, 12.0, 2.8, 16.0, "industrial", "Trafo Merkezi"),
            _cyl(18.0, -14.0, 3.0, 18.0, "building", "Kontrol Binası"),
            _cyl(-16.0, -18.0, 2.6, 14.0, "building", "Atölye"),
            _moving_sph(14.0, 12.0, 14.0, 1.8, -1.5, 1.2, 0.25),
        ],
        nfzs=[
            _nfz(18.0, 16.0, 4.6, 30.0, "Radar Anteni NFZ"),
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="Altyapı Denetim",
                color="#38bdf8",
                start_pos=(-24.0, -4.0, 8.5),
                landing_pad=(22.0, 0.0, 0.0),
                tasks=[
                    MissionTask("m3_t1", "inspect", "Kule Batı — Alt Katman (9m)", (-9.0, 0.0, 9.0), radius=3.6, dwell_steps=12),
                    MissionTask("m3_t2", "inspect", "Kule Kuzey — Orta Katman (15m)", (0.0, 9.5, 15.0), radius=3.6, dwell_steps=12),
                    MissionTask("m3_t3", "inspect", "Kule Doğu — Üst Anten (21m)", (9.5, 0.0, 21.0), radius=3.8, dwell_steps=12),
                    MissionTask("m3_t4", "inspect", "Kule Güney — Çıkış Kontrol (13m)", (0.0, -9.5, 13.0), radius=3.8, dwell_steps=10),
                    MissionTask("m3_t5", "land", "Servis Pisti Hassas İnişi", (22.0, 0.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # M4: Tek İHA — Devriye, Hareketli Hedef Önleme & Hassas İniş
    # ------------------------------------------------------------------
    catalog["M4_Tek_Hedef_Takip_Inis"] = MissionBlueprint(
        mission_id="M4_Tek_Hedef_Takip_Inis",
        name="🎯 Tek İHA — Çevre Devriyesi, Hareketli Hedef Takibi & İniş",
        category="single",
        description=(
            "Önce keşif noktasından bölgeyi kontrol eden İHA, ardından hava sahasına giren "
            "hareketli 3D hedef aracı takip edip kilitlenir ve doğu üssüne hassas iniş yapar."
        ),
        wind_mean=(2.4, -1.5, 0.0),
        wind_gust_std=1.1,
        max_steps=500,
        default_atmosphere="sunset",
        obstacles=[
            _cyl(-10.0, -10.0, 3.0, 19.0, "skyscraper", "Kule Batı"),
            _cyl(12.0, -12.0, 2.8, 17.0, "building", "Blok Güney"),
            _cyl(-16.0, 16.0, 2.7, 16.0, "tower", "Gözetleme Kulesi"),
            _cyl(4.0, 18.0, 2.6, 15.0, "industrial", "Hangar"),
            _moving_sph(-4.0, 6.0, 13.0, 1.7, 1.8, -1.3, 0.15),
        ],
        nfzs=[
            _nfz(-20.0, -18.0, 5.0, 30.0, "Askeri Yasak Bölge"),
        ],
        moving_targets=[
            MovingTargetSpec(
                name="Hedef-Alfa",
                mode="orbit",
                center=(2.0, 2.0, 11.5),
                orbit_radius=(11.0, 9.0, 2.2),
                speed=2.4,
                phase=0.4,
            )
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="Önleme & Takip",
                color="#38bdf8",
                start_pos=(-26.0, 4.0, 10.0),
                landing_pad=(25.0, 22.0, 0.0),
                tasks=[
                    MissionTask("m4_t1", "waypoint", "Keşif Kontrol Noktası", (-14.0, 4.0, 12.0), radius=4.0, dwell_steps=8),
                    MissionTask("m4_t2", "track_target", "Hedef-Alfa Havada Kilitleme", (2.0, 2.0, 11.5), radius=4.8, dwell_steps=60, target_index=0),
                    MissionTask("m4_t3", "land", "Doğu Üssü Helipad İnişi", (25.0, 22.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            )
        ],
    )

    # ------------------------------------------------------------------
    # M5: 4-İHA Filo — Eşzamanlı Çoklu Görev Operasyonu (Hero Mission!)
    # ------------------------------------------------------------------
    catalog["M5_Filo_Karma_Operasyon"] = MissionBlueprint(
        mission_id="M5_Filo_Karma_Operasyon",
        name="🚁 4-İHA Filo — Eşzamanlı Çoklu Görev Şehir Operasyonu",
        category="fleet",
        description=(
            "4 farklı İHA aynı anda şehir üzerinde kendi özel görevini icra eder: "
            "İHA-1 Kargo Teslimatı, İHA-2 Arama-Kurtarma, İHA-3 Çevre Devriyesi, "
            "İHA-4 Hareketli Hedef Takibi — hepsi çarpışmasız uçup kendi pistine iner!"
        ),
        wind_mean=(1.6, -0.8, 0.0),
        wind_gust_std=0.8,
        max_steps=560,
        default_atmosphere="sunset",
        obstacles=[
            _cyl(0.0, 0.0, 3.2, 23.0, "skyscraper", "Merkez Gökdelen"),
            _cyl(-14.0, 4.0, 2.7, 17.0, "building", "Batı Plaza"),
            _cyl(14.0, -4.0, 2.7, 18.0, "building", "Doğu Plaza"),
            _cyl(4.0, 15.0, 2.6, 16.0, "tower", "Kuzey Anten"),
            _cyl(-6.0, -15.0, 2.6, 15.0, "industrial", "Güney Tesis"),
            _moving_sph(10.0, 10.0, 13.5, 1.6, -1.6, -1.2, 0.15),
        ],
        nfzs=[
            _nfz(-12.0, -12.0, 4.3, 30.0, "Sivil Koruma NFZ"),
        ],
        moving_targets=[
            MovingTargetSpec(
                name="Hedef-Şahin",
                mode="orbit",
                center=(14.0, 14.0, 12.0),
                orbit_radius=(7.5, 6.5, 1.8),
                speed=2.1,
                phase=0.8,
            )
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="Kargo & Lojistik",
                color=DRONE_COLORS[0],
                start_pos=(-28.0, -24.0, 7.5),
                landing_pad=(-26.0, 24.0, 0.0),
                starts_with_cargo=True,
                tasks=[
                    MissionTask("m5_d1_1", "deliver", "Kargo Bırakma (Batı Lojistik)", (-22.0, -4.0, 9.0), radius=3.8, dwell_steps=12),
                    MissionTask("m5_d1_2", "waypoint", "Kuzey-Batı Çıkış", (-18.0, 16.0, 10.0), radius=3.8, dwell_steps=6),
                    MissionTask("m5_d1_3", "land", "Kuzey-Batı Pist-1 İnişi", (-26.0, 24.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-2",
                role_name="Arama & Kurtarma",
                color=DRONE_COLORS[1],
                start_pos=(-24.0, 26.0, 10.0),
                landing_pad=(4.0, 28.0, 0.0),
                tasks=[
                    MissionTask("m5_d2_1", "scan", "Kuzey Sektör Taraması", (-8.0, 24.0, 11.5), radius=4.0, dwell_steps=14),
                    MissionTask("m5_d2_2", "scan", "Merkez Kuzey SOS Kontrol", (8.0, 24.0, 11.5), radius=4.0, dwell_steps=14),
                    MissionTask("m5_d2_3", "land", "Kuzey Pist-2 İnişi", (4.0, 28.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-3",
                role_name="Güvenlik Devriyesi",
                color=DRONE_COLORS[2],
                start_pos=(26.0, -26.0, 9.0),
                landing_pad=(6.0, -28.0, 0.0),
                tasks=[
                    MissionTask("m5_d3_1", "waypoint", "Güney-Doğu Gözetleme", (24.0, -10.0, 11.0), radius=3.8, dwell_steps=8),
                    MissionTask("m5_d3_2", "inspect", "Güney Tesis Denetimi", (8.0, -16.0, 12.0), radius=3.8, dwell_steps=12),
                    MissionTask("m5_d3_3", "land", "Güney Pist-3 İnişi", (6.0, -28.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-4",
                role_name="Hedef Önleme",
                color=DRONE_COLORS[3],
                start_pos=(28.0, 24.0, 12.5),
                landing_pad=(28.0, 6.0, 0.0),
                tasks=[
                    MissionTask("m5_d4_1", "track_target", "Hedef-Şahin Takip Kilidi", (14.0, 14.0, 12.0), radius=5.0, dwell_steps=50, target_index=0),
                    MissionTask("m5_d4_2", "land", "Doğu Pist-4 İnişi", (28.0, 6.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
        ],
    )

    # ------------------------------------------------------------------
    # M6: 4-İHA Filo — Koordineli 4-Sektör Arama & Kurtarma (Gece SAR)
    # ------------------------------------------------------------------
    catalog["M6_Filo_4Sektor_SAR"] = MissionBlueprint(
        mission_id="M6_Filo_4Sektor_SAR",
        name="🛰️ 4-İHA Filo — Koordineli 4-Sektör Gece Arama & Kurtarma",
        category="fleet",
        description=(
            "Afet bölgesini 4 kadrana bölen 4 İHA aynı anda termal/optik tarama gerçekleştirir, "
            "kendi bölgelerindeki yardım işaretlerini doğrular ve üs pistlerine geri döner."
        ),
        wind_mean=(1.8, 0.8, 0.0),
        wind_gust_std=0.9,
        max_steps=540,
        default_atmosphere="night",
        obstacles=[
            _cyl(0.0, 0.0, 3.0, 21.0, "tower", "Merkez Radyo Kulesi"),
            _cyl(-14.0, 14.0, 2.5, 16.0, "building", "KB Bina"),
            _cyl(14.0, 14.0, 2.5, 17.0, "building", "KD Bina"),
            _cyl(-14.0, -14.0, 2.5, 15.0, "industrial", "GB Bina"),
            _cyl(14.0, -14.0, 2.5, 16.0, "building", "GD Bina"),
        ],
        nfzs=[
            _nfz(0.0, 16.0, 4.0, 30.0, "Kuzey NFZ"),
            _nfz(0.0, -16.0, 4.0, 30.0, "Güney NFZ"),
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id="İHA-1",
                role_name="SAR Kuzey-Batı",
                color=DRONE_COLORS[0],
                start_pos=(-10.0, 6.0, 9.0),
                landing_pad=(-28.0, 26.0, 0.0),
                tasks=[
                    MissionTask("m6_1a", "scan", "KB Tarama-1", (-24.0, 10.0, 10.5), radius=3.8, dwell_steps=14),
                    MissionTask("m6_1b", "scan", "KB SOS Doğrulama", (-14.0, 26.0, 10.5), radius=3.8, dwell_steps=14),
                    MissionTask("m6_1c", "land", "KB Üs İnişi", (-28.0, 26.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-2",
                role_name="SAR Kuzey-Doğu",
                color=DRONE_COLORS[1],
                start_pos=(10.0, 6.0, 11.0),
                landing_pad=(28.0, 26.0, 0.0),
                tasks=[
                    MissionTask("m6_2a", "scan", "KD Tarama-1", (24.0, 10.0, 11.5), radius=3.8, dwell_steps=14),
                    MissionTask("m6_2b", "scan", "KD SOS Doğrulama", (14.0, 26.0, 11.5), radius=3.8, dwell_steps=14),
                    MissionTask("m6_2c", "land", "KD Üs İnişi", (28.0, 26.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-3",
                role_name="SAR Güney-Batı",
                color=DRONE_COLORS[2],
                start_pos=(-10.0, -6.0, 13.0),
                landing_pad=(-28.0, -26.0, 0.0),
                tasks=[
                    MissionTask("m6_3a", "scan", "GB Tarama-1", (-24.0, -10.0, 12.0), radius=3.8, dwell_steps=14),
                    MissionTask("m6_3b", "scan", "GB SOS Doğrulama", (-14.0, -26.0, 12.0), radius=3.8, dwell_steps=14),
                    MissionTask("m6_3c", "land", "GB Üs İnişi", (-28.0, -26.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
            DroneMissionPlan(
                drone_id="İHA-4",
                role_name="SAR Güney-Doğu",
                color=DRONE_COLORS[3],
                start_pos=(10.0, -6.0, 15.0),
                landing_pad=(28.0, -26.0, 0.0),
                tasks=[
                    MissionTask("m6_4a", "scan", "GD Tarama-1", (24.0, -10.0, 13.0), radius=3.8, dwell_steps=14),
                    MissionTask("m6_4b", "scan", "GD SOS Doğrulama", (14.0, -26.0, 13.0), radius=3.8, dwell_steps=14),
                    MissionTask("m6_4c", "land", "GD Üs İnişi", (28.0, -26.0, 0.0), radius=2.8, dwell_steps=1),
                ],
            ),
        ],
    )

    # ------------------------------------------------------------------
    # M7: 4-İHA Filo — Kanyon Boğazı Lojistik Konvoyu
    # ------------------------------------------------------------------
    canyon_obs: list[dict[str, Any]] = []
    for x_val in np.linspace(-16.0, 12.0, 5):
        yc = 4.0 * float(np.sin(np.pi * x_val / 24.0))
        canyon_obs.append(_cyl(float(x_val), yc + 16.0, 3.0, 25.0, "industrial", "Kanyon Duvarı K"))
        canyon_obs.append(_cyl(float(x_val), yc - 16.0, 3.0, 25.0, "industrial", "Kanyon Duvarı G"))
    canyon_obs.append(_moving_sph(2.0, 0.0, 19.0, 1.5, 0.0, 1.6, 0.15))

    catalog["M7_Filo_Kanyon_Konvoy"] = MissionBlueprint(
        mission_id="M7_Filo_Kanyon_Konvoy",
        name="⛰️ 4-İHA Filo — Dar Kanyon Boğazı Kargo Konvoyu",
        category="fleet",
        description=(
            "4 kargo İHA'sı batı üssünden farklı irtifa koridorlarında kalkarak S-kıvrımlı "
            "kanyon boğazını ve yan NFZ kapısını aşar, doğu üssüne ikmal bırakıp iniş yapar."
        ),
        wind_mean=(2.5, 0.0, 0.0),
        wind_gust_std=1.1,
        max_steps=560,
        default_atmosphere="day",
        obstacles=canyon_obs,
        nfzs=[
            _nfz(-6.0, -24.0, 4.5, 30.0, "Güney Boğaz NFZ"),
            _nfz(6.0, 24.0, 4.5, 30.0, "Kuzey Boğaz NFZ"),
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id=f"İHA-{i + 1}",
                role_name=f"Konvoy-{i + 1}",
                color=DRONE_COLORS[i],
                start_pos=(-30.0, -7.5 + i * 5.0, 7.5 + i * 2.5),
                landing_pad=(28.0, -13.5 + i * 9.0, 0.0),
                starts_with_cargo=True,
                tasks=[
                    MissionTask(
                        f"m7_{i}_wp1",
                        "waypoint",
                        "Kanyon Giriş Kapısı",
                        (-8.0, -5.5 + i * 2.5, 8.0 + i * 2.5),
                        radius=4.0,
                        dwell_steps=6,
                    ),
                    MissionTask(
                        f"m7_{i}_wp2",
                        "waypoint",
                        "Kanyon Çıkış Boğazı",
                        (6.0, -2.5 + i * 2.5, 8.5 + i * 2.2),
                        radius=4.0,
                        dwell_steps=6,
                    ),
                    MissionTask(
                        f"m7_{i}_del",
                        "deliver",
                        f"Doğu İkmal Bölgesi {i + 1}",
                        (18.0, -10.5 + i * 7.0, 9.5 + i * 1.2),
                        radius=4.0,
                        dwell_steps=10,
                    ),
                    MissionTask(
                        f"m7_{i}_land",
                        "land",
                        f"Doğu Pist-{i + 1} İnişi",
                        (28.0, -13.5 + i * 9.0, 0.0),
                        radius=3.0,
                        dwell_steps=1,
                    ),
                ],
            )
            for i in range(4)
        ],
    )

    # ------------------------------------------------------------------
    # M8: 4-İHA Filo — Hareketli Hedef 4-Köşe Formasyon Eskortu
    # ------------------------------------------------------------------
    escort_offsets = [
        (6.0, 6.0, 1.5),
        (-6.0, 6.0, -1.5),
        (-6.0, -6.0, 1.5),
        (6.0, -6.0, -1.5),
    ]
    escort_starts = [
        (22.0, 22.0, 12.0),
        (-22.0, 22.0, 10.0),
        (-22.0, -22.0, 12.0),
        (22.0, -22.0, 10.0),
    ]
    escort_pads = [
        (26.0, 26.0, 0.0),
        (-26.0, 26.0, 0.0),
        (-26.0, -26.0, 0.0),
        (26.0, -26.0, 0.0),
    ]
    catalog["M8_Filo_Eskort_Kusatma"] = MissionBlueprint(
        mission_id="M8_Filo_Eskort_Kusatma",
        name="🛡️ 4-İHA Filo — Hareketli Hedef 4-Köşe Formasyon Eskortu",
        category="fleet",
        description=(
            "4 İHA hareketli VIP / takip hedefini 4 köşeli koruma formasyonunda güvenli "
            "ayrımı koruyarak havada eskort eder, görev bitiminde 4 köşe pistine dağılarak iner."
        ),
        wind_mean=(1.5, -1.0, 0.0),
        wind_gust_std=0.8,
        max_steps=540,
        default_atmosphere="day",
        obstacles=[
            _cyl(-24.0, 0.0, 2.8, 18.0, "tower", "Batı Kule"),
            _cyl(24.0, 0.0, 2.8, 18.0, "tower", "Doğu Kule"),
            _cyl(0.0, 25.0, 2.8, 17.0, "building", "Kuzey Bina"),
            _cyl(0.0, -25.0, 2.8, 17.0, "building", "Güney Bina"),
        ],
        nfzs=[
            _nfz(-28.0, -12.0, 4.2, 30.0, "Batı Koruma NFZ"),
            _nfz(28.0, 12.0, 4.2, 30.0, "Doğu Koruma NFZ"),
        ],
        moving_targets=[
            MovingTargetSpec(
                name="VIP-Konvoy",
                mode="orbit",
                center=(0.0, 0.0, 12.5),
                orbit_radius=(11.5, 11.5, 1.8),
                speed=2.0,
                phase=0.0,
            )
        ],
        drone_plans=[
            DroneMissionPlan(
                drone_id=f"İHA-{i + 1}",
                role_name=f"Eskort-{['KD', 'KB', 'GB', 'GD'][i]}",
                color=DRONE_COLORS[i],
                start_pos=escort_starts[i],
                landing_pad=escort_pads[i],
                tasks=[
                    MissionTask(
                        f"m8_{i}_escort",
                        "escort",
                        f"VIP-Konvoy {['KD', 'KB', 'GB', 'GD'][i]} Koruma Kalkanı",
                        (0.0, 0.0, 12.5),
                        radius=4.8,
                        dwell_steps=65,
                        target_index=0,
                        formation_offset=escort_offsets[i],
                    ),
                    MissionTask(
                        f"m8_{i}_land",
                        "land",
                        f"Köşe Pist-{i + 1} İnişi",
                        escort_pads[i],
                        radius=2.8,
                        dwell_steps=1,
                    ),
                ],
            )
            for i in range(4)
        ],
    )

    return catalog


MISSION_CATALOG: dict[str, MissionBlueprint] = _build_mission_catalog()


def list_missions(category: str | None = None) -> list[str]:
    """Kayıtlı görev kimliklerini (isteğe bağlı kategori filtresiyle) döndür."""
    if category is None:
        return list(MISSION_CATALOG.keys())
    return [k for k, v in MISSION_CATALOG.items() if v.category == category]


def get_mission(mission_id: str, **overrides: Any) -> MissionBlueprint:
    """Seçilen görevin bağımsız bir kopyasını döndür."""
    if mission_id not in MISSION_CATALOG:
        valid = ", ".join(MISSION_CATALOG.keys())
        raise KeyError(f"Bilinmeyen görev '{mission_id}'. Geçerli görevler: {valid}")
    base = MISSION_CATALOG[mission_id]
    cloned_plans = [
        replace(
            dp,
            tasks=[replace(t) for t in dp.tasks],
        )
        for dp in base.drone_plans
    ]
    cloned = replace(
        base,
        drone_plans=cloned_plans,
        moving_targets=[replace(mt) for mt in base.moving_targets],
        obstacles=[dict(o) for o in base.obstacles],
        nfzs=[dict(n) for n in base.nfzs],
        **overrides,
    )
    return cloned


def _safe_finite_float(val: Any, default: float, lo: float, hi: float) -> float:
    """None / NaN / Inf / metin gibi geçersiz girdileri güvenli aralığa dönüştür."""
    try:
        if val is None or isinstance(val, bool):
            return float(np.clip(default, lo, hi))
        fval = float(val)
        if not np.isfinite(fval):
            return float(np.clip(default, lo, hi))
        return float(np.clip(fval, lo, hi))
    except (TypeError, ValueError, OverflowError):
        return float(np.clip(default, lo, hi))


def _safe_finite_int(val: Any, default: int, lo: int, hi: int) -> int:
    clamped_default = max(lo, min(hi, int(default)))
    try:
        if val is None or isinstance(val, bool):
            return clamped_default
        fval = float(val)
        if not np.isfinite(fval):
            return clamped_default
        return max(lo, min(hi, round(fval)))
    except (TypeError, ValueError, OverflowError):
        return clamped_default


def build_custom_mission(
    *,
    name: str,
    drone_configs: list[dict[str, Any]],
    wind_mean: tuple[float, float, float] = (1.5, -0.5, 0.0),
    wind_gust_std: float = 0.7,
    extra_static_obstacles: int = 6,
    extra_moving_obstacles: int = 1,
    extra_nfzs: int = 1,
    actuator_scale: float = 1.0,
    sensor_noise_std: float = 0.0,
    obs_delay_steps: int = 0,
    atmosphere: str = "day",
    max_steps: int = 520,
    include_moving_target: bool = False,
) -> MissionBlueprint:
    """Kullanıcı arayüzünden gelen özel drone görev tablosundan MissionBlueprint üretir."""
    if not drone_configs:
        raise ValueError("Özel görev oluşturmak için en az 1 İHA yapılandırması gereklidir.")

    plans: list[DroneMissionPlan] = []
    needs_moving_target = include_moving_target

    for idx, cfg in enumerate(drone_configs):
        raw_start = cfg.get("start_pos", (-20.0 + idx * 6.0, -20.0, 8.0))
        if not isinstance(raw_start, (list, tuple, np.ndarray)) or len(raw_start) < 3:
            raw_start = (-20.0 + idx * 6.0, -20.0, 8.0)
        start_pos = (
            _safe_finite_float(raw_start[0], -20.0 + idx * 6.0, -35.0, 35.0),
            _safe_finite_float(raw_start[1], -20.0, -35.0, 35.0),
            _safe_finite_float(raw_start[2], 8.0, 2.5, 26.0),
        )
        raw_pad = cfg.get("landing_pad", (20.0, -20.0 + idx * 8.0, 0.0))
        if not isinstance(raw_pad, (list, tuple, np.ndarray)) or len(raw_pad) < 2:
            raw_pad = (20.0, -20.0 + idx * 8.0, 0.0)
        default_pad = (
            _safe_finite_float(raw_pad[0], 20.0, -34.0, 34.0),
            _safe_finite_float(raw_pad[1], -20.0 + idx * 8.0, -34.0, 34.0),
            0.0,
        )
        tasks: list[MissionTask] = []
        raw_tasks = cfg.get("tasks", []) or []

        # İlk kargo ile ilgili görev 'deliver' ise (arada waypoint/scan olsa bile) kargolu başla
        starts_cargo = False
        for raw in raw_tasks:
            k_check = str(raw.get("kind", "waypoint"))
            if k_check == "pickup":
                starts_cargo = False
                break
            if k_check == "deliver":
                starts_cargo = True
                break

        last_land_pad = default_pad
        for t_idx, raw in enumerate(raw_tasks):
            kind = str(raw.get("kind", "waypoint"))
            if kind not in TASK_KIND_LABELS:
                kind = "waypoint"

            has_explicit_xy = (
                raw.get("x") is not None
                and raw.get("y") is not None
                and not isinstance(raw.get("x"), bool)
                and not isinstance(raw.get("y"), bool)
            )
            if kind == "land" and has_explicit_xy:
                tx = _safe_finite_float(raw.get("x"), default_pad[0], -34.0, 34.0)
                ty = _safe_finite_float(raw.get("y"), default_pad[1], -34.0, 34.0)
                t_pos = (tx, ty, 0.0)
                last_land_pad = t_pos
            elif kind == "land":
                t_pos = default_pad
                last_land_pad = t_pos
            else:
                tx = _safe_finite_float(raw.get("x"), 0.0, -34.0, 34.0)
                ty = _safe_finite_float(raw.get("y"), 0.0, -34.0, 34.0)
                tz = _safe_finite_float(raw.get("z"), 10.0, 4.0, 25.0)
                t_pos = (tx, ty, tz)

            dwell = _safe_finite_int(raw.get("dwell_steps"), 1 if kind == "land" else 12, 1, 120)
            rad = 2.8 if kind == "land" else (4.8 if kind in {"track_target", "escort"} else 3.8)
            label = str(raw.get("label") or f"{TASK_KIND_LABELS[kind]} {t_idx + 1}")
            target_index = 0 if kind in {"track_target", "escort"} else -1
            if target_index == 0:
                needs_moving_target = True
            off = (0.0, 0.0, 0.0)
            if kind == "escort":
                ang = (2.0 * np.pi * idx) / max(1, len(drone_configs))
                off = (float(6.0 * np.cos(ang)), float(6.0 * np.sin(ang)), 1.0 if idx % 2 == 0 else -1.0)
            tasks.append(
                MissionTask(
                    task_id=f"custom_d{idx}_t{t_idx}",
                    kind=kind,
                    label=label,
                    target_pos=t_pos,
                    radius=rad,
                    dwell_steps=dwell,
                    target_index=target_index,
                    formation_offset=off,
                )
            )
        if not tasks:
            tasks.append(
                MissionTask(
                    task_id=f"custom_d{idx}_default",
                    kind="land",
                    label="Üsse Hassas İniş",
                    target_pos=default_pad,
                    radius=2.8,
                    dwell_steps=1,
                )
            )
            last_land_pad = default_pad
        plans.append(
            DroneMissionPlan(
                drone_id=str(cfg.get("drone_id", f"İHA-{idx + 1}")),
                role_name=str(cfg.get("role_name", "Özel Görev")),
                color=str(cfg.get("color", DRONE_COLORS[idx % len(DRONE_COLORS)])),
                start_pos=start_pos,
                landing_pad=last_land_pad,
                tasks=tasks,
                starts_with_cargo=starts_cargo,
            )
        )

    moving_targets: list[MovingTargetSpec] = []
    if needs_moving_target:
        moving_targets.append(
            MovingTargetSpec(
                name="Hedef-Özel",
                mode="orbit",
                center=(0.0, 0.0, 12.0),
                orbit_radius=(11.0, 9.0, 2.0),
                speed=2.2,
                phase=0.3,
            )
        )

    safe_wind = (
        _safe_finite_float(wind_mean[0], 1.5, -10.0, 10.0),
        _safe_finite_float(wind_mean[1], -0.5, -10.0, 10.0),
        _safe_finite_float(wind_mean[2] if len(wind_mean) > 2 else 0.0, 0.0, -3.0, 3.0),
    )

    return MissionBlueprint(
        mission_id="CUSTOM_USER_MISSION",
        name=(str(name).strip() if name else "") or "🛠️ Özel Kullanıcı Görevi",
        category="fleet" if len(plans) > 1 else "single",
        description=f"Kullanıcı tarafından tasarlanan {len(plans)} İHA'lı özel 3D uçuş görevi.",
        drone_plans=plans,
        wind_mean=safe_wind,
        wind_gust_std=_safe_finite_float(wind_gust_std, 0.7, 0.0, 5.0),
        actuator_scale=_safe_finite_float(actuator_scale, 1.0, 0.50, 1.15),
        sensor_noise_std=_safe_finite_float(sensor_noise_std, 0.0, 0.0, 0.25),
        obs_delay_steps=_safe_finite_int(obs_delay_steps, 0, 0, 10),
        default_atmosphere=atmosphere if atmosphere in {"day", "sunset", "night"} else "day",
        max_steps=_safe_finite_int(max_steps, 520, 20, 1500),
        moving_targets=moving_targets,
        extra_static_obstacles=_safe_finite_int(extra_static_obstacles, 0, 0, 25),
        extra_moving_obstacles=_safe_finite_int(extra_moving_obstacles, 0, 0, 10),
        extra_nfzs=_safe_finite_int(extra_nfzs, 0, 0, 8),
    )


def _compute_moving_target_pos(spec: MovingTargetSpec, t_sec: float, H: float, Z: float) -> np.ndarray:
    if spec.mode == "static":
        return np.asarray(spec.center, dtype=np.float64)
    r_mean = max(3.0, 0.5 * (spec.orbit_radius[0] + spec.orbit_radius[1]))
    omega = spec.speed / r_mean
    theta = spec.phase + omega * t_sec
    x = spec.center[0] + spec.orbit_radius[0] * np.cos(theta)
    y = spec.center[1] + spec.orbit_radius[1] * np.sin(theta)
    z = spec.center[2] + spec.orbit_radius[2] * np.sin(1.4 * theta)
    return np.array(
        [
            float(np.clip(x, -0.78 * H, 0.78 * H)),
            float(np.clip(y, -0.78 * H, 0.78 * H)),
            float(np.clip(z, 5.0, Z - 4.5)),
        ],
        dtype=np.float64,
    )


def _is_point_clear(
    pos: np.ndarray,
    min_clearance: float,
    obstacles: list[Obstacle],
    nfzs: list[NoFlyZone],
    keepout: list[tuple[np.ndarray, float]],
) -> bool:
    for obs in obstacles:
        if obstacle_surface_distance(pos, obs) < min_clearance:
            return False
    for nfz in nfzs:
        if float(np.hypot(pos[0] - nfz.center_xy[0], pos[1] - nfz.center_xy[1])) < nfz.radius + min_clearance:
            return False
    for pt, req in keepout:
        if float(np.hypot(pos[0] - pt[0], pos[1] - pt[1])) < req:
            return False
    return True


def _build_single_obs_frame(
    uav: UAVState,
    goal_pos: np.ndarray,
    goal_vel: np.ndarray,
    phase_flag: float,
    track_progress: float,
    lidar: np.ndarray,
    H: float,
    Z: float,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """SingleUAVEnv ile birebir aynı 50 boyutlu gözlem vektörünü oluşturur."""
    pos_scale = np.array([H, H, Z], dtype=np.float64)
    vel_scale = np.array([MAX_SPEED_XY, MAX_SPEED_XY, MAX_SPEED_Z], dtype=np.float64)
    rel_goal = goal_pos - uav.pos
    rel_goal_vel = goal_vel - uav.vel
    goal_dist = float(np.linalg.norm(rel_goal))

    obs = np.empty(50, dtype=np.float32)
    obs[0:3] = (uav.pos / pos_scale).astype(np.float32)
    obs[3:6] = (uav.vel / vel_scale).astype(np.float32)
    obs[6] = np.float32(np.sin(uav.yaw))
    obs[7] = np.float32(np.cos(uav.yaw))
    obs[8:10] = uav.tilt_xy.astype(np.float32)
    obs[10:14] = uav.last_action.astype(np.float32)
    obs[14:17] = (rel_goal / pos_scale).astype(np.float32)
    obs[17:20] = (rel_goal_vel / vel_scale).astype(np.float32)
    obs[20] = np.float32(min(goal_dist / (2.0 * H), 2.0))
    obs[21] = np.float32(phase_flag)
    obs[22] = np.float32(track_progress)
    obs[23] = np.float32(uav.pos[2] / Z)
    obs[24:50] = lidar

    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=50).astype(np.float32)
        noise[10:14] = 0.0
        noise[21] = 0.0
        noise[22] = 0.0
        obs = obs + noise
        obs[24:50] = np.clip(obs[24:50], 0.0, 1.0)
    return np.clip(obs, -20.0, 20.0).astype(np.float32)


def _round_list(arr: Any, ndigits: int = 2) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def run_mission_episode(
    blueprint: MissionBlueprint,
    policy: Any,
    history_len: int = 4,
    seed: int = 42,
    policy_name: str = "v5 Şampiyon RetNorm-PPO",
    atmosphere: str | None = None,
    inter_uav_safety_shield: bool = True,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Bir MissionBlueprint görevini seçili RL/klasik politika ile çalıştırır.

    Dönen sözlük:
      - `summary`: görev başarı durumu, drone bazlı metrikler ve olay günlüğü
      - `scene`: 3D WebGL dünyası için statik yapılandırma
      - `frames`: 10Hz fizik kareleri (WebGL 60fps ara-değerleme için)
      - `telemetry_series`: grafik çizimi için zaman serileri
      - `render_snapshots`: isteğe bağlı MP4 dışa aktarım için standart snapshot listesi
    """
    rng = np.random.default_rng(int(seed))
    H = float(blueprint.arena_half_size)
    Z = float(blueprint.arena_height)
    dt = float(blueprint.dt)
    n_drones = len(blueprint.drone_plans)
    if n_drones <= 0:
        raise ValueError("Görev planında en az 1 İHA bulunmalıdır.")
    hl = max(1, int(history_len))

    # 1. Dünya engelleri ve NFZ'leri oluştur
    obstacles: list[Obstacle] = []
    obstacle_meta: list[dict[str, Any]] = []
    for raw in blueprint.obstacles:
        obs_obj = Obstacle(
            pos=np.asarray(raw["pos"], dtype=np.float64),
            radius=float(raw["radius"]),
            height=float(raw["height"]),
            vel=np.asarray(raw.get("vel", [0.0, 0.0, 0.0]), dtype=np.float64),
            kind=str(raw.get("kind", "cylinder")),
        )
        obstacles.append(obs_obj)
        obstacle_meta.append(
            {
                "style": str(raw.get("style", "building" if obs_obj.kind == "cylinder" else "aerostat")),
                "label": str(raw.get("label", "")),
                "moving": bool(float(np.linalg.norm(obs_obj.vel)) > 1e-6),
            }
        )

    nfzs: list[NoFlyZone] = []
    nfz_meta: list[dict[str, Any]] = []
    for raw in blueprint.nfzs:
        nfz_obj = NoFlyZone(
            center_xy=np.asarray(raw["center_xy"], dtype=np.float64),
            radius=float(raw["radius"]),
            z_min=float(raw.get("z_min", 0.0)),
            z_max=float(raw.get("z_max", Z)),
        )
        nfzs.append(nfz_obj)
        nfz_meta.append({"label": str(raw.get("label", "NFZ"))})

    # Keepout noktaları (başlangıçlar, pistler, tüm görev noktaları)
    keepout: list[tuple[np.ndarray, float]] = []
    for dp in blueprint.drone_plans:
        keepout.append((np.asarray(dp.start_pos, dtype=np.float64), 5.5))
        keepout.append((np.asarray(dp.landing_pad, dtype=np.float64), 5.5))
        for t in dp.tasks:
            keepout.append((np.asarray(t.target_pos, dtype=np.float64), 5.0))

    # İsteğe bağlı prosedürel ek NFZ ve binalar (özel görev tasarımcısı için)
    for _ in range(blueprint.extra_nfzs):
        for _attempt in range(50):
            r = float(rng.uniform(4.0, 5.4))
            cxy = rng.uniform(-0.66 * H, 0.66 * H, size=2)
            if _is_point_clear(np.array([cxy[0], cxy[1], 10.0]), r + 2.5, obstacles, nfzs, [(p, r + m) for p, m in keepout]):
                nfzs.append(NoFlyZone(center_xy=cxy, radius=r, z_min=0.0, z_max=Z))
                nfz_meta.append({"label": "Yasak Bölge"})
                break

    styles_cycle = ["skyscraper", "building", "tower", "industrial"]
    for idx in range(blueprint.extra_static_obstacles):
        for _attempt in range(50):
            r = float(rng.uniform(2.0, 3.2))
            pos = np.array([float(rng.uniform(-0.72 * H, 0.72 * H)), float(rng.uniform(-0.72 * H, 0.72 * H)), 0.0])
            h = float(rng.uniform(13.0, 23.0))
            if _is_point_clear(pos, r + 2.4, obstacles, nfzs, [(p, r + m) for p, m in keepout]):
                obstacles.append(Obstacle(pos=pos, radius=r, height=h, vel=np.zeros(3), kind="cylinder"))
                obstacle_meta.append({"style": styles_cycle[idx % len(styles_cycle)], "label": f"Bina-{idx + 1}", "moving": False})
                break

    for idx in range(blueprint.extra_moving_obstacles):
        for _attempt in range(40):
            r = float(rng.uniform(1.5, 2.1))
            pos = np.array([float(rng.uniform(-0.65 * H, 0.65 * H)), float(rng.uniform(-0.65 * H, 0.65 * H)), float(rng.uniform(7.0, 20.0))])
            if _is_point_clear(pos, r + 3.0, obstacles, nfzs, [(p, r + m + 1.0) for p, m in keepout]):
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                spd = float(rng.uniform(1.5, 2.6))
                vel = np.array([spd * np.cos(ang), spd * np.sin(ang), float(rng.uniform(-0.3, 0.3))])
                obstacles.append(Obstacle(pos=pos, radius=r, height=2.0 * r, vel=vel, kind="sphere"))
                obstacle_meta.append({"style": "aerostat", "label": f"Hareketli Engel {idx + 1}", "moving": True})
                break

    # 2. Hareketli hedefler ve rüzgar alanı
    target_positions = [
        _compute_moving_target_pos(mt, 0.0, H, Z) for mt in blueprint.moving_targets
    ]
    target_velocities = [np.zeros(3, dtype=np.float64) for _ in blueprint.moving_targets]

    wind_field = WindField(
        wind_mean=blueprint.wind_mean,
        gust_std=blueprint.wind_gust_std,
        ou_theta=blueprint.wind_ou_theta,
    )
    wind_field.reset(rng)
    current_wind = wind_field.sample(np.array([0.0, 0.0, 10.0]))

    # 3. İHA durumları ve görev takipçileri
    uavs: list[UAVState] = []
    spawn_shifted = False
    for idx, dp in enumerate(blueprint.drone_plans):
        # Başlangıç yüksekliği en az 2.0m olmalı ki kalkışta zemin çarpışması tetiklenmesin
        sp = np.array([dp.start_pos[0], dp.start_pos[1], max(2.0, dp.start_pos[2])], dtype=np.float64)
        # Çakışan başlangıç konumlarını güvenli formasyon ayrımına (>= 3.6m) aç
        if uavs:
            for _shift_try in range(16):
                too_close = any(float(np.linalg.norm(sp - prev.pos)) < 3.6 for prev in uavs)
                if not too_close:
                    break
                ang = (2.0 * np.pi * (idx + _shift_try * 0.37)) / max(2, n_drones)
                ring_r = 3.8 + 0.6 * (_shift_try // 4)
                cand = np.array(
                    [
                        float(np.clip(dp.start_pos[0] + ring_r * np.cos(ang), -H + 3.0, H - 3.0)),
                        float(np.clip(dp.start_pos[1] + ring_r * np.sin(ang), -H + 3.0, H - 3.0)),
                        float(np.clip(max(2.5, dp.start_pos[2] + (idx % 2) * 1.8), 2.5, Z - 3.0)),
                    ],
                    dtype=np.float64,
                )
                if not check_obstacle_collision(cand, obstacles, UAV_BODY_RADIUS + 0.5) and not check_nfz_violation(cand, nfzs):
                    sp = cand
                    spawn_shifted = True
                else:
                    sp[2] = float(np.clip(sp[2] + 2.2, 2.5, Z - 3.0))
                    spawn_shifted = True
        uavs.append(
            UAVState(
                pos=sp,
                vel=np.zeros(3, dtype=np.float64),
                yaw=0.0,
                tilt_xy=np.zeros(2, dtype=np.float64),
                last_action=np.zeros(4, dtype=np.float64),
                energy=0.0,
                alive=True,
            )
        )

    active_task_idx = [0 for _ in range(n_drones)]
    task_dwell = [0 for _ in range(n_drones)]
    tasks_completed = [0 for _ in range(n_drones)]
    takeoff_grace = [0 for _ in range(n_drones)]
    drone_finished = [False for _ in range(n_drones)]
    drone_landed = [False for _ in range(n_drones)]
    drone_cargo = [bool(dp.starts_with_cargo) for dp in blueprint.drone_plans]
    drone_collided = [False for _ in range(n_drones)]
    drone_nfz = [False for _ in range(n_drones)]
    drone_oob = [False for _ in range(n_drones)]
    landing_errors = [float("nan") for _ in range(n_drones)]
    landing_speeds = [float("nan") for _ in range(n_drones)]
    total_uav_collisions = 0
    min_sep_overall = float("inf") if n_drones > 1 else float("nan")

    dropped_packages: list[dict[str, Any]] = []
    mission_events: list[dict[str, Any]] = []
    if spawn_shifted:
        mission_events.append(
            {"step": 0, "time_s": 0.0, "drone": "Filo", "event": "ℹ️ Çakışan başlangıç noktaları güvenli kalkış formasyonuna ayrıldı."}
        )
    infer_times_ms: list[float] = []

    def _drone_goal_and_phase(i: int) -> tuple[np.ndarray, np.ndarray, float, float, str, bool]:
        dp = blueprint.drone_plans[i]
        t_idx = active_task_idx[i]
        if drone_finished[i] or t_idx >= len(dp.tasks):
            return uavs[i].pos.copy(), np.zeros(3), 1.0 if drone_landed[i] else 0.0, 1.0, "Tamamlandı", False
        task = dp.tasks[t_idx]
        non_land_total = max(1, sum(1 for t in dp.tasks if t.kind != "land"))
        prog = min(1.0, tasks_completed[i] / non_land_total)
        if task.kind == "land":
            return np.asarray(task.target_pos, dtype=np.float64), np.zeros(3), 1.0, 1.0, task.label, False
        if task.kind in {"track_target", "escort"} and 0 <= task.target_index < len(target_positions):
            off = np.asarray(task.formation_offset, dtype=np.float64)
            gpos = target_positions[task.target_index] + off
            gpos[0] = float(np.clip(gpos[0], -0.82 * H, 0.82 * H))
            gpos[1] = float(np.clip(gpos[1], -0.82 * H, 0.82 * H))
            gpos[2] = float(np.clip(gpos[2], 4.5, Z - 3.5))
            gvel = target_velocities[task.target_index]
            return gpos, gvel, 0.0, prog, task.label, False
        is_scanning = task.kind in {"scan", "inspect"}
        return np.asarray(task.target_pos, dtype=np.float64), np.zeros(3), 0.0, prog, task.label, is_scanning

    def _compute_all_lidars() -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(n_drones):
            extra_peers: list[Obstacle] = []
            if n_drones > 1:
                for j in range(n_drones):
                    if j != i and uavs[j].alive and not drone_landed[j]:
                        extra_peers.append(
                            Obstacle(
                                pos=uavs[j].pos,
                                radius=1.45,
                                height=2.9,
                                vel=uavs[j].vel,
                                kind="sphere",
                            )
                        )
            out.append(
                compute_lidar(
                    pos=uavs[i].pos,
                    yaw=uavs[i].yaw,
                    obstacles=obstacles + extra_peers,
                    nfzs=nfzs,
                    arena_half_size=H,
                    arena_height=Z,
                    max_range=blueprint.lidar_max_range,
                )
            )
        return out

    # Gözlem gecikme ve geçmiş tamponları
    delay_len = max(0, int(blueprint.obs_delay_steps)) + 1
    delay_bufs: list[deque[np.ndarray]] = [deque(maxlen=delay_len) for _ in range(n_drones)]
    hist_bufs: list[deque[np.ndarray]] = [deque(maxlen=hl) for _ in range(n_drones)]

    lidars = _compute_all_lidars()
    for i in range(n_drones):
        gpos, gvel, pflag, prog, _, _ = _drone_goal_and_phase(i)
        raw = _build_single_obs_frame(
            uavs[i], gpos, gvel, pflag, prog, lidars[i], H, Z, blueprint.sensor_noise_std, rng
        )
        for _ in range(delay_len):
            delay_bufs[i].append(raw.copy())
        for _ in range(hl):
            hist_bufs[i].append(delay_bufs[i][0].copy())

    if hasattr(policy, "reset_state"):
        try:
            policy.reset_state(n_drones)
        except TypeError:
            policy.reset_state()

    frames: list[dict[str, Any]] = []
    render_snapshots: list[dict[str, Any]] = []
    telemetry_series: dict[str, list[Any]] = {
        "step": [],
        "time_s": [],
        "mean_speed": [],
        "mean_altitude": [],
        "min_sep": [],
        "wind_speed": [],
        "tasks_done_total": [],
        "drone_altitudes": [[] for _ in range(n_drones)],
        "drone_speeds": [[] for _ in range(n_drones)],
        "drone_goal_dists": [[] for _ in range(n_drones)],
    }

    moving_obs_indices = [idx for idx, m in enumerate(obstacle_meta) if m["moving"]]

    def _record_frame(step_idx: int, step_events: list[str], cur_lidars: list[np.ndarray]) -> None:
        u_rows: list[list[Any]] = []
        l_rows: list[list[float]] = []
        speeds: list[float] = []
        alts: list[float] = []
        for i in range(n_drones):
            gpos, _, _, _, _, is_scan = _drone_goal_and_phase(i)
            dp = blueprint.drone_plans[i]
            t_idx = active_task_idx[i]
            dist_g = 0.0 if drone_finished[i] else float(np.linalg.norm(uavs[i].pos - gpos))
            dwell_frac = 1.0
            if not drone_finished[i] and t_idx < len(dp.tasks):
                dwell_frac = min(1.0, task_dwell[i] / max(1, dp.tasks[t_idx].dwell_steps))
            spd = float(np.linalg.norm(uavs[i].vel))
            speeds.append(spd)
            alts.append(float(uavs[i].pos[2]))
            telemetry_series["drone_altitudes"][i].append(round(float(uavs[i].pos[2]), 2))
            telemetry_series["drone_speeds"][i].append(round(spd, 2))
            telemetry_series["drone_goal_dists"][i].append(round(dist_g, 2))
            scanning_now = bool(is_scan and not drone_finished[i] and uavs[i].alive and dist_g <= 12.0)
            u_rows.append(
                [
                    round(float(uavs[i].pos[0]), 2),
                    round(float(uavs[i].pos[1]), 2),
                    round(float(uavs[i].pos[2]), 2),
                    round(float(uavs[i].vel[0]), 2),
                    round(float(uavs[i].vel[1]), 2),
                    round(float(uavs[i].vel[2]), 2),
                    round(float(uavs[i].yaw), 3),
                    round(float(uavs[i].tilt_xy[0]), 3),
                    round(float(uavs[i].tilt_xy[1]), 3),
                    1 if uavs[i].alive else 0,
                    1 if drone_landed[i] else 0,
                    1 if drone_cargo[i] else 0,
                    1 if scanning_now else 0,
                    int(min(t_idx, len(dp.tasks))),
                    round(float(dwell_frac), 2),
                    round(dist_g, 2),
                    round(float(uavs[i].energy), 1),
                    round(float(np.min(cur_lidars[i])), 2),
                ]
            )
            l_rows.append([round(float(v), 2) for v in cur_lidars[i]])

        # Min ayrım
        cur_min_sep = float("nan")
        if n_drones > 1:
            pair_d: list[float] = []
            for a in range(n_drones):
                for b in range(a + 1, n_drones):
                    if uavs[a].alive and uavs[b].alive:
                        pair_d.append(float(np.linalg.norm(uavs[a].pos - uavs[b].pos)))
            if pair_d:
                cur_min_sep = min(pair_d)

        mt_rows: list[list[Any]] = []
        for k, tp in enumerate(target_positions):
            locked_k = any(
                uavs[i].alive and float(np.linalg.norm(uavs[i].pos - tp)) <= 5.5
                for i in range(n_drones)
            )
            mt_rows.append([round(float(tp[0]), 2), round(float(tp[1]), 2), round(float(tp[2]), 2), 1 if locked_k else 0])

        mo_rows = [_round_list(obstacles[idx].pos, 2) for idx in moving_obs_indices]

        frames.append(
            {
                "s": int(step_idx),
                "u": u_rows,
                "l": l_rows,
                "mo": mo_rows,
                "mt": mt_rows,
                "w": _round_list(current_wind, 2),
                "dp": len(dropped_packages),
                "ev": step_events,
            }
        )

        telemetry_series["step"].append(step_idx)
        telemetry_series["time_s"].append(round(step_idx * dt, 1))
        telemetry_series["mean_speed"].append(round(float(np.mean(speeds)), 2))
        telemetry_series["mean_altitude"].append(round(float(np.mean(alts)), 2))
        telemetry_series["min_sep"].append(None if not np.isfinite(cur_min_sep) else round(cur_min_sep, 2))
        telemetry_series["wind_speed"].append(round(float(np.linalg.norm(current_wind)), 2))
        telemetry_series["tasks_done_total"].append(int(sum(tasks_completed)))

        # İsteğe bağlı MP4 dışa aktarım için standart render snapshot
        if step_idx % 2 == 0 or step_idx == 0:
            render_snapshots.append(
                {
                    "arena_half_size": H,
                    "arena_height": Z,
                    "step": step_idx,
                    "phase": "mission",
                    "scenario_name": blueprint.name,
                    "uav_positions": np.asarray([u.pos for u in uavs], dtype=np.float32),
                    "uav_velocities": np.asarray([u.vel for u in uavs], dtype=np.float32),
                    "uav_yaws": np.asarray([u.yaw for u in uavs], dtype=np.float32),
                    "target_positions": (
                        np.asarray(target_positions, dtype=np.float32)
                        if target_positions
                        else np.asarray([_drone_goal_and_phase(i)[0] for i in range(n_drones)], dtype=np.float32)
                    ),
                    "landing_pad": np.asarray(blueprint.drone_plans[0].landing_pad, dtype=np.float32),
                    "landing_pads": list(
                        {
                            (round(float(t.target_pos[0]), 2), round(float(t.target_pos[1]), 2), 0.0)
                            for dp in blueprint.drone_plans
                            for t in dp.tasks
                            if t.kind == "land"
                        }
                        | {
                            (round(float(dp.landing_pad[0]), 2), round(float(dp.landing_pad[1]), 2), 0.0)
                            for dp in blueprint.drone_plans
                        }
                    ),
                    "waypoints": [
                        {
                            "pos": list(t.target_pos),
                            "kind": t.kind,
                            "done": idx < active_task_idx[di],
                            "color": blueprint.drone_plans[di].color,
                        }
                        for di, dp in enumerate(blueprint.drone_plans)
                        for idx, t in enumerate(dp.tasks)
                        if t.kind not in {"land", "track_target", "escort"}
                    ],
                    "obstacles": [
                        {
                            "pos": o.pos.astype(np.float32).copy(),
                            "radius": float(o.radius),
                            "height": float(o.height),
                            "kind": str(o.kind),
                            "moving": obstacle_meta[oi]["moving"],
                        }
                        for oi, o in enumerate(obstacles)
                    ],
                    "nfzs": [
                        {
                            "center_xy": n.center_xy.astype(np.float32).copy(),
                            "radius": float(n.radius),
                            "z_min": float(n.z_min),
                            "z_max": float(n.z_max),
                        }
                        for n in nfzs
                    ],
                    "wind": current_wind.astype(np.float32).copy(),
                    "reward": float(sum(tasks_completed) * 25.0),
                    "locked": [bool(drone_finished[i] or task_dwell[i] > 0) for i in range(n_drones)],
                    "collided": any(drone_collided) or any(drone_nfz) or any(drone_oob),
                }
            )

    _record_frame(0, [f"Görev başladı: {blueprint.name}"], lidars)

    # 4. Ana simülasyon döngüsü
    steps_run = 0
    for step_idx in range(1, int(blueprint.max_steps) + 1):
        steps_run = step_idx
        step_events: list[str] = []

        # Politika çıkarımı (tüm İHA'lar tek toplu batch ile -> GRU hidden state senkron kalır)
        obs_batch = np.stack(
            [
                hist_bufs[i][-1] if hl == 1 else np.concatenate(list(hist_bufs[i]), axis=0)
                for i in range(n_drones)
            ],
            axis=0,
        ).astype(np.float32)

        t0 = time.perf_counter()
        raw_actions = policy.act(obs_batch, deterministic=deterministic)
        infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        actions = np.asarray(raw_actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        actions = np.clip(actions, -1.0, 1.0)

        # Çoklu-İHA çarpışma önleme kalkanı (yalnızca 3.4m altına inince devreye giren yumuşak itme)
        if inter_uav_safety_shield and n_drones > 1:
            for i in range(n_drones):
                if not uavs[i].alive or drone_landed[i]:
                    continue
                rep = np.zeros(3, dtype=np.float64)
                for j in range(n_drones):
                    if i == j or not uavs[j].alive or drone_landed[j]:
                        continue
                    delta = uavs[i].pos - uavs[j].pos
                    dist = float(np.linalg.norm(delta))
                    if dist < 3.4:
                        if dist > 1e-4:
                            away = delta / dist
                        else:
                            # Antisimetrik ayrım yönü (i ve j zıt yönlere itilir)
                            pair_ang = (2.0 * np.pi * (min(i, j) + 1)) / max(2, n_drones)
                            sign = 1.0 if i < j else -1.0
                            away = np.array([sign * np.cos(pair_ang), sign * np.sin(pair_ang), 0.0], dtype=np.float64)
                        strength = ((3.4 - dist) / 3.4) * 1.15
                        rep += away * strength
                        # Kafa kafaya kilitlenmeyi önleyen hafif dikey katman ayrımı
                        rep[2] += (0.28 if i < j else -0.28) * strength
                if float(np.linalg.norm(rep)) > 1e-5:
                    actions[i, :3] = np.clip(actions[i, :3] + rep.astype(np.float32), -1.0, 1.0)

        # Rüzgar ve fizik adımı
        wind_field.step(dt, rng)
        wind_samples: list[np.ndarray] = []
        for i in range(n_drones):
            if not uavs[i].alive:
                continue
            if drone_finished[i]:
                if drone_landed[i]:
                    # Pist üzerinde güvenle park halinde bekle
                    uavs[i].vel[:] = 0.0
                    uavs[i].tilt_xy[:] = 0.0
                    uavs[i].pos[2] = max(0.45, uavs[i].pos[2] * 0.85)
                else:
                    # Havada yumuşak bekleme
                    w_i = wind_field.sample(uavs[i].pos)
                    wind_samples.append(w_i)
                    hover_act = np.clip(-0.4 * uavs[i].vel / np.array([MAX_SPEED_XY, MAX_SPEED_XY, MAX_SPEED_Z]), -0.5, 0.5)
                    uavs[i], _, _ = step_uav_dynamics(
                        uavs[i],
                        np.array([hover_act[0], hover_act[1], hover_act[2], 0.0], dtype=np.float32),
                        w_i,
                        dt,
                        blueprint.drag_coeff,
                        blueprint.actuator_scale,
                    )
                continue

            w_i = wind_field.sample(uavs[i].pos)
            wind_samples.append(w_i)
            uavs[i], _, _ = step_uav_dynamics(
                state=uavs[i],
                action=actions[i],
                wind=w_i,
                dt=dt,
                drag_coeff=blueprint.drag_coeff,
                actuator_scale=blueprint.actuator_scale,
            )

        if wind_samples:
            current_wind = np.mean(wind_samples, axis=0)
        else:
            current_wind = wind_field.sample(np.array([0.0, 0.0, 10.0]))

        # Hareketli engeller ve hareketli hedefler
        step_moving_obstacles(obstacles, dt, H, Z)
        t_sec = step_idx * dt
        for k, mt in enumerate(blueprint.moving_targets):
            prev_t = target_positions[k].copy()
            target_positions[k] = _compute_moving_target_pos(mt, t_sec, H, Z)
            target_velocities[k] = (target_positions[k] - prev_t) / max(dt, 1e-6)

        # İHA-İHA ayrım ölçümü ve çarpışma kontrolü
        if n_drones > 1:
            for i in range(n_drones):
                for j in range(i + 1, n_drones):
                    if not (uavs[i].alive and uavs[j].alive) or (drone_landed[i] or drone_landed[j]):
                        continue
                    delta = uavs[i].pos - uavs[j].pos
                    dist = float(np.linalg.norm(delta))
                    min_sep_overall = min(min_sep_overall, dist)
                    if dist < 1.2:
                        total_uav_collisions += 1
                        normal = delta / dist if dist > 1e-4 else np.array([1.0, 0.0, 0.0])
                        push = 0.5 * (1.2 - dist + 0.15) * normal
                        uavs[i].pos = uavs[i].pos + push
                        uavs[j].pos = uavs[j].pos - push
                        ev = f"⚠️ {blueprint.drone_plans[i].drone_id} & {blueprint.drone_plans[j].drone_id} yakın temas ({dist:.2f} m)"
                        step_events.append(ev)
                        mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": "Filo", "event": ev})

        # Bireysel güvenlik ve görev ilerleme kontrolleri
        for i in range(n_drones):
            if not uavs[i].alive or drone_finished[i]:
                continue
            dp = blueprint.drone_plans[i]
            pos = uavs[i].pos

            # Arena sınırı
            if abs(pos[0]) > H or abs(pos[1]) > H or pos[2] > Z or pos[2] < -0.5:
                drone_oob[i] = True
                uavs[i].alive = False
                ev = f"❌ {dp.drone_id}: Arena sınır dışına çıktı!"
                step_events.append(ev)
                mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                continue

            # Engel çarpışması
            if check_obstacle_collision(pos, obstacles, UAV_BODY_RADIUS):
                drone_collided[i] = True
                uavs[i].alive = False
                ev = f"💥 {dp.drone_id}: Engel çarpışması!"
                step_events.append(ev)
                mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                continue

            # NFZ ihlali
            if check_nfz_violation(pos, nfzs, body_radius=0.0):
                drone_nfz[i] = True
                uavs[i].alive = False
                ev = f"🚫 {dp.drone_id}: Yasak Bölge (NFZ) ihlali!"
                step_events.append(ev)
                mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                continue

            # Aktif görev kontrolü
            task = dp.tasks[active_task_idx[i]]
            gpos, _, _, _, _, _ = _drone_goal_and_phase(i)

            if task.kind == "land":
                horiz_err = float(np.hypot(pos[0] - gpos[0], pos[1] - gpos[1]))
                spd = float(np.linalg.norm(uavs[i].vel))
                if pos[2] <= 0.78 and horiz_err <= task.radius and spd <= blueprint.safe_landing_speed:
                    tasks_completed[i] += 1
                    active_task_idx[i] += 1
                    task_dwell[i] = 0
                    landing_errors[i] = horiz_err
                    landing_speeds[i] = spd
                    if active_task_idx[i] >= len(dp.tasks):
                        drone_landed[i] = True
                        drone_finished[i] = True
                        uavs[i].pos[2] = 0.45
                        uavs[i].vel[:] = 0.0
                        ev = f"🛬 {dp.drone_id}: {task.label} başarılı! (Hata: {horiz_err:.2f} m, Hız: {spd:.2f} m/s)"
                    else:
                        # Ara iniş tamamlandı — sonraki görev için güvenli kalkış başlat
                        uavs[i].pos[2] = max(float(uavs[i].pos[2]), 1.05)
                        uavs[i].vel[2] = max(float(uavs[i].vel[2]), 1.6)
                        takeoff_grace[i] = 12
                        ev = f"🛬 {dp.drone_id}: {task.label} (ara iniş) tamamlandı — sonraki göreve kalkış!"
                    step_events.append(ev)
                    mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                elif pos[2] <= UAV_BODY_RADIUS + 0.08:
                    drone_collided[i] = True
                    uavs[i].alive = False
                    landing_errors[i] = horiz_err
                    landing_speeds[i] = spd
                    if horiz_err <= task.radius:
                        ev = f"⚠️ {dp.drone_id}: Sert iniş (Hata: {horiz_err:.2f} m, Hız: {spd:.2f} m/s)"
                    elif horiz_err <= task.radius * 1.65:
                        ev = f"⚠️ {dp.drone_id}: Pist dışına iniş (Hata: {horiz_err:.2f} m, Hız: {spd:.2f} m/s)"
                    else:
                        ev = f"💥 {dp.drone_id}: Pist dışı zemin teması! (Hata: {horiz_err:.2f} m)"
                    step_events.append(ev)
                    mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
            else:
                if takeoff_grace[i] > 0:
                    takeoff_grace[i] -= 1
                ground_limit = 0.15 if takeoff_grace[i] > 0 else UAV_BODY_RADIUS
                if pos[2] <= ground_limit:
                    drone_collided[i] = True
                    uavs[i].alive = False
                    ev = f"💥 {dp.drone_id}: Seyir sırasında zemin çarpışması!"
                    step_events.append(ev)
                    mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                    continue

                dist = float(np.linalg.norm(pos - gpos))
                if dist <= task.radius:
                    task_dwell[i] += 1
                    if task_dwell[i] >= task.dwell_steps:
                        tasks_completed[i] += 1
                        active_task_idx[i] += 1
                        task_dwell[i] = 0
                        icon = TASK_KIND_ICONS.get(task.kind, "✅")
                        if task.kind == "pickup":
                            drone_cargo[i] = True
                        elif task.kind == "deliver":
                            drone_cargo[i] = False
                            dropped_packages.append(
                                {
                                    "pos": [round(float(gpos[0]), 2), round(float(gpos[1]), 2), 0.35],
                                    "drone_idx": i,
                                    "step": step_idx,
                                    "label": task.label,
                                    "color": dp.color,
                                }
                            )
                        ev = f"{icon} {dp.drone_id}: {task.label} tamamlandı!"
                        step_events.append(ev)
                        mission_events.append({"step": step_idx, "time_s": round(t_sec, 1), "drone": dp.drone_id, "event": ev})
                        if active_task_idx[i] >= len(dp.tasks):
                            drone_finished[i] = True

        # Yeni gözlemleri güncelle
        lidars = _compute_all_lidars()
        for i in range(n_drones):
            gpos, gvel, pflag, prog, _, _ = _drone_goal_and_phase(i)
            raw = _build_single_obs_frame(
                uavs[i], gpos, gvel, pflag, prog, lidars[i], H, Z, blueprint.sensor_noise_std, rng
            )
            delay_bufs[i].append(raw)
            hist_bufs[i].append(delay_bufs[i][0].copy())

        _record_frame(step_idx, step_events, lidars)

        # Tüm İHA'lar görevini bitirdi veya devre dışı kaldıysa bölümü sonlandır
        all_done = all(drone_finished[i] or (not uavs[i].alive) for i in range(n_drones))
        if all_done:
            break

    # 5. Özet ve sahne verisi paketleme
    total_tasks = sum(len(dp.tasks) for dp in blueprint.drone_plans)
    total_done = sum(tasks_completed)
    all_success = (
        all(
            drone_finished[i] and uavs[i].alive and tasks_completed[i] >= len(blueprint.drone_plans[i].tasks)
            for i in range(n_drones)
        )
        and total_uav_collisions == 0
    )

    per_drone_summary: list[dict[str, Any]] = []
    for i, dp in enumerate(blueprint.drone_plans):
        status = "BAŞARILI ✅"
        if drone_collided[i]:
            status = "ÇARPIŞMA 💥"
        elif drone_nfz[i]:
            status = "NFZ İHLALİ 🚫"
        elif drone_oob[i]:
            status = "SINIR DIŞI ❌"
        elif not drone_finished[i]:
            status = "SÜRE DOLDU ⏱️"
        per_drone_summary.append(
            {
                "İHA": dp.drone_id,
                "Rol": dp.role_name,
                "Durum": status,
                "Tamamlanan Görev": f"{tasks_completed[i]} / {len(dp.tasks)}",
                "İniş Hatası (m)": "-" if not np.isfinite(landing_errors[i]) else f"{landing_errors[i]:.2f}",
                "İniş Hızı (m/s)": "-" if not np.isfinite(landing_speeds[i]) else f"{landing_speeds[i]:.2f}",
                "Enerji": f"{uavs[i].energy:.1f}",
            }
        )

    scene = {
        "mode": "mission",
        "title": blueprint.name,
        "subtitle": f"{policy_name} • {n_drones} İHA • Tohum={seed}",
        "policy_name": policy_name,
        "atmosphere": atmosphere or blueprint.default_atmosphere,
        "arena_half_size": H,
        "arena_height": Z,
        "dt": dt,
        "lidar_max_range": float(blueprint.lidar_max_range),
        "lidar_dirs": [[round(float(v), 4) for v in row] for row in LIDAR_DIRS],
        "drones": [
            {
                "id": dp.drone_id,
                "role": dp.role_name,
                "color": dp.color,
                "landing_pad": [round(float(x), 2) for x in dp.landing_pad],
                "landing_pads": [
                    [round(float(x), 2) for x in p]
                    for p in (
                        {
                            (round(float(t.target_pos[0]), 2), round(float(t.target_pos[1]), 2), 0.0)
                            for t in dp.tasks
                            if t.kind == "land"
                        }
                        | {(round(float(dp.landing_pad[0]), 2), round(float(dp.landing_pad[1]), 2), 0.0)}
                    )
                ],
                "tasks": [
                    {
                        "id": t.task_id,
                        "kind": t.kind,
                        "label": t.label,
                        "icon": TASK_KIND_ICONS.get(t.kind, "📍"),
                        "pos": [round(float(x), 2) for x in t.target_pos],
                        "radius": round(float(t.radius), 2),
                        "dwell_steps": int(t.dwell_steps),
                        "target_index": int(t.target_index),
                    }
                    for t in dp.tasks
                ],
            }
            for dp in blueprint.drone_plans
        ],
        "obstacles_static": [
            {
                "pos": _round_list(o.pos, 2),
                "radius": round(float(o.radius), 2),
                "height": round(float(o.height), 2),
                "kind": o.kind,
                "style": obstacle_meta[idx]["style"],
                "label": obstacle_meta[idx]["label"],
            }
            for idx, o in enumerate(obstacles)
            if not obstacle_meta[idx]["moving"]
        ],
        "obstacles_moving_meta": [
            {
                "radius": round(float(obstacles[idx].radius), 2),
                "height": round(float(obstacles[idx].height), 2),
                "kind": obstacles[idx].kind,
                "style": obstacle_meta[idx]["style"],
                "label": obstacle_meta[idx]["label"],
            }
            for idx in moving_obs_indices
        ],
        "nfzs": [
            {
                "center_xy": _round_list(n.center_xy, 2),
                "radius": round(float(n.radius), 2),
                "z_min": round(float(n.z_min), 2),
                "z_max": round(float(n.z_max), 2),
                "label": nfz_meta[idx]["label"],
            }
            for idx, n in enumerate(nfzs)
        ],
        "moving_targets_meta": [
            {"name": mt.name, "mode": mt.mode} for mt in blueprint.moving_targets
        ],
        "dropped_packages": dropped_packages,
    }

    summary = {
        "mission_name": blueprint.name,
        "policy_name": policy_name,
        "n_drones": n_drones,
        "success": bool(all_success),
        "completion_ratio": float(total_done / max(1, total_tasks)),
        "tasks_completed": int(total_done),
        "tasks_total": int(total_tasks),
        "steps": int(steps_run),
        "flight_time_s": round(steps_run * dt, 1),
        "collided": any(drone_collided),
        "nfz_violated": any(drone_nfz),
        "out_of_bounds": any(drone_oob),
        "uav_collisions": int(total_uav_collisions),
        "min_sep": float(min_sep_overall) if np.isfinite(min_sep_overall) else float("nan"),
        "mean_landing_error": (
            float(np.nanmean(landing_errors)) if any(np.isfinite(x) for x in landing_errors) else float("nan")
        ),
        "infer_ms": float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
        "per_drone": per_drone_summary,
        "events": mission_events,
    }

    return {
        "summary": summary,
        "scene": scene,
        "frames": frames,
        "telemetry_series": telemetry_series,
        "render_snapshots": render_snapshots,
    }


def run_benchmark_episode_for_web3d(
    *,
    is_swarm: bool,
    scenario: str,
    policy: Any,
    history_len: int,
    seed: int,
    max_steps: int,
    policy_name: str,
    atmosphere: str = "day",
) -> dict[str, Any]:
    """Mevcut SingleUAVEnv (E1–E7) veya SwarmUAVEnv (E1–E8) bölümünü WebGL 3D payload olarak çalıştırır."""
    env = SwarmUAVEnv(scenario=scenario, n_agents=4) if is_swarm else SingleUAVEnv(scenario=scenario, history_len=history_len)
    n_drones = 4 if is_swarm else 1
    infer_times_ms: list[float] = []
    cum_reward = 0.0
    steps_run = 0
    dt = 0.1
    success = False
    collided = False
    nfz = False
    oob = False
    uav_cols = 0
    locked_steps = 0
    coverages: list[float] = []
    min_seps: list[float] = []
    landing_err = float("nan")
    landing_spd = float("nan")

    frames: list[dict[str, Any]] = []
    render_snapshots: list[dict[str, Any]] = []
    telemetry_series: dict[str, list[Any]] = {
        "step": [],
        "time_s": [],
        "mean_speed": [],
        "mean_altitude": [],
        "min_sep": [],
        "wind_speed": [],
        "tasks_done_total": [],
        "drone_altitudes": [[] for _ in range(n_drones)],
        "drone_speeds": [[] for _ in range(n_drones)],
        "drone_goal_dists": [[] for _ in range(n_drones)],
    }

    try:
        if is_swarm:
            obs_dict, _ = env.reset(seed=seed)
            if hasattr(policy, "reset_state"):
                policy.reset_state()
        else:
            obs, _ = env.reset(seed=seed)
            if hasattr(policy, "reset_state"):
                try:
                    policy.reset_state(1)
                except TypeError:
                    policy.reset_state()

        H = float(env.scenario.arena_half_size)
        Z = float(env.scenario.arena_height)
        dt = float(env.scenario.dt)
        lidar_range = float(env.scenario.lidar_max_range)

        init_snap = env.get_render_state()
        obs_list = init_snap["obstacles"]
        moving_indices = [idx for idx, o in enumerate(obs_list) if bool(o.get("moving", False))]
        static_styles = ["skyscraper", "building", "tower", "industrial"]

        def _snap_to_frame(step_idx: int, snap: dict[str, Any], evs: list[str]) -> None:
            up = np.asarray(snap["uav_positions"], dtype=np.float64)
            uv = np.asarray(snap["uav_velocities"], dtype=np.float64)
            uy = np.asarray(snap.get("uav_yaws", np.zeros(n_drones)), dtype=np.float64)
            ut = np.asarray(snap.get("uav_tilts", np.zeros((n_drones, 2))), dtype=np.float64)
            ue = np.asarray(snap.get("uav_energies", np.zeros(n_drones)), dtype=np.float64)
            ua = np.asarray(snap.get("uav_alive", np.ones(n_drones, dtype=bool)), dtype=bool)
            tp = np.asarray(snap["target_positions"], dtype=np.float64)
            tc = snap.get("target_covered")
            phase = str(snap.get("phase", "track"))
            pad = np.asarray(snap["landing_pad"], dtype=np.float64)

            # Canlı 26-ışın LiDAR hesapla
            cur_obstacles = [
                Obstacle(
                    pos=np.asarray(o["pos"], dtype=np.float64),
                    radius=float(o["radius"]),
                    height=float(o["height"]),
                    vel=np.zeros(3),
                    kind=str(o["kind"]),
                )
                for o in snap["obstacles"]
            ]
            cur_nfzs = [
                NoFlyZone(
                    center_xy=np.asarray(n["center_xy"], dtype=np.float64),
                    radius=float(n["radius"]),
                    z_min=float(n["z_min"]),
                    z_max=float(n["z_max"]),
                )
                for n in snap["nfzs"]
            ]

            u_rows: list[list[Any]] = []
            l_rows: list[list[float]] = []
            speeds: list[float] = []
            alts: list[float] = []
            for i in range(n_drones):
                lid = compute_lidar(up[i], float(uy[i]), cur_obstacles, cur_nfzs, H, Z, lidar_range)
                if is_swarm:
                    dists = np.linalg.norm(tp - up[i], axis=1)
                    dist_g = float(np.min(dists))
                    t_idx = 1 if success else 0
                    dwell_f = float(snap.get("coverage_ratio", 0.0))
                else:
                    if phase == "landing":
                        dist_g = float(np.linalg.norm(up[i] - pad))
                        t_idx = 2 if success else 1
                        dwell_f = 1.0 if success else 0.0
                    else:
                        dist_g = float(np.linalg.norm(up[i] - tp[0]))
                        t_idx = 0
                        dwell_f = float(snap.get("track_progress", 0.0))
                spd = float(np.linalg.norm(uv[i]))
                speeds.append(spd)
                alts.append(float(up[i, 2]))
                telemetry_series["drone_altitudes"][i].append(round(float(up[i, 2]), 2))
                telemetry_series["drone_speeds"][i].append(round(spd, 2))
                telemetry_series["drone_goal_dists"][i].append(round(dist_g, 2))
                u_rows.append(
                    [
                        round(float(up[i, 0]), 2),
                        round(float(up[i, 1]), 2),
                        round(float(up[i, 2]), 2),
                        round(float(uv[i, 0]), 2),
                        round(float(uv[i, 1]), 2),
                        round(float(uv[i, 2]), 2),
                        round(float(uy[i]), 3),
                        round(float(ut[i, 0]), 3),
                        round(float(ut[i, 1]), 3),
                        1 if bool(ua[i]) else 0,
                        1 if (not is_swarm and success) else 0,
                        0,
                        1 if (is_swarm or phase == "track") and dist_g < 8.0 else 0,
                        t_idx,
                        round(dwell_f, 2),
                        round(dist_g, 2),
                        round(float(ue[i]), 1),
                        round(float(np.min(lid)), 2),
                    ]
                )
                l_rows.append([round(float(v), 2) for v in lid])

            mt_rows = []
            for k in range(tp.shape[0]):
                is_cov = bool(tc[k]) if tc is not None and k < len(tc) else bool(snap.get("locked", False))
                mt_rows.append([round(float(tp[k, 0]), 2), round(float(tp[k, 1]), 2), round(float(tp[k, 2]), 2), 1 if is_cov else 0])

            mo_rows = [_round_list(snap["obstacles"][idx]["pos"], 2) for idx in moving_indices if idx < len(snap["obstacles"])]
            w_arr = np.asarray(snap["wind"], dtype=np.float64)

            frames.append(
                {
                    "s": int(step_idx),
                    "u": u_rows,
                    "l": l_rows,
                    "mo": mo_rows,
                    "mt": mt_rows,
                    "w": _round_list(w_arr, 2),
                    "dp": 0,
                    "ev": evs,
                }
            )
            telemetry_series["step"].append(step_idx)
            telemetry_series["time_s"].append(round(step_idx * dt, 1))
            telemetry_series["mean_speed"].append(round(float(np.mean(speeds)), 2))
            telemetry_series["mean_altitude"].append(round(float(np.mean(alts)), 2))
            ms = float(snap.get("min_sep", float("nan")))
            telemetry_series["min_sep"].append(None if not np.isfinite(ms) else round(ms, 2))
            telemetry_series["wind_speed"].append(round(float(np.linalg.norm(w_arr)), 2))
            telemetry_series["tasks_done_total"].append(1 if success else 0)
            if step_idx % 2 == 0 or step_idx == 0:
                render_snapshots.append(snap)

        _snap_to_frame(0, init_snap, [f"Stres Senaryosu başladı: {scenario}"])
        prev_phase = str(init_snap.get("phase", "track"))

        for step_idx in range(1, int(max_steps) + 1):
            t0 = time.perf_counter()
            if is_swarm:
                acts = policy.act_swarm(obs_dict, deterministic=True)
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
                obs_dict, rews, terms, truncs, infos = env.step(
                    {k: np.clip(np.asarray(v, dtype=np.float32).reshape(-1), -1.0, 1.0) for k, v in acts.items()}
                )
                if rews:
                    cum_reward += float(np.mean(list(rews.values())))
                info_vals = list(infos.values())
                if info_vals:
                    success = success or any(bool(i.get("success", False)) for i in info_vals)
                    collided = collided or any(bool(i.get("collided", False)) for i in info_vals)
                    nfz = nfz or any(bool(i.get("nfz_violated", False)) for i in info_vals)
                    oob = oob or any(bool(i.get("out_of_bounds", False)) for i in info_vals)
                    uav_cols += max((int(i.get("uav_collisions_step", 0)) for i in info_vals), default=0)
                    coverages.append(float(info_vals[0].get("coverage_ratio", 0.0)))
                    min_seps.append(float(info_vals[0].get("min_sep", 0.0)))
                done = (not env.agents) or (terms and all(terms.values())) or (truncs and all(truncs.values()))
            else:
                act = policy.act(obs, deterministic=True)
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, r, term, trunc, info = env.step(np.clip(np.asarray(act, dtype=np.float32).reshape(-1), -1.0, 1.0))
                cum_reward += float(r)
                success = success or bool(info.get("success", False))
                collided = collided or bool(info.get("collided", False))
                nfz = nfz or bool(info.get("nfz_violated", False))
                oob = oob or bool(info.get("out_of_bounds", False))
                if info.get("locked_on", False):
                    locked_steps += 1
                if info.get("landing_error") is not None:
                    landing_err = float(info["landing_error"])
                if info.get("landing_speed") is not None:
                    landing_spd = float(info["landing_speed"])
                done = bool(term or trunc)

            steps_run = step_idx
            snap = env.get_render_state()
            evs: list[str] = []
            cur_phase = str(snap.get("phase", "track"))
            if not is_swarm and cur_phase == "landing" and prev_phase != "landing":
                evs.append("🎯 Hedef takibi tamamlandı — Hassas İniş fazına geçildi!")
            prev_phase = cur_phase
            if done:
                if success:
                    evs.append("✅ Stres senaryosu başarıyla tamamlandı!")
                elif collided:
                    evs.append("💥 Engel/Zemin çarpışması gerçekleşti.")
                elif nfz:
                    evs.append("🚫 Yasak Bölge (NFZ) ihlali gerçekleşti.")
                elif oob:
                    evs.append("❌ Arena sınır dışına çıkıldı.")
            _snap_to_frame(step_idx, snap, evs)
            if done:
                break

        pad_list = [round(float(x), 2) for x in init_snap["landing_pad"]] if not is_swarm else [0.0, 0.0, -5.0]
        drones_scene = []
        for i in range(n_drones):
            if is_swarm:
                d_tasks = [
                    {
                        "id": f"sw_{i}",
                        "kind": "track_target",
                        "label": "İşbirlikçi 4-Hedef Kaplama",
                        "icon": "🎯",
                        "pos": [0.0, 0.0, 12.0],
                        "radius": 4.5,
                        "dwell_steps": 120,
                        "target_index": i,
                    }
                ]
            else:
                d_tasks = [
                    {
                        "id": "b_track",
                        "kind": "track_target",
                        "label": f"Hareketli Hedef Kilitleme ({int(env.scenario.track_steps_required)} adım)",
                        "icon": "🎯",
                        "pos": _round_list(init_snap["target_positions"][0], 2),
                        "radius": 4.5,
                        "dwell_steps": int(env.scenario.track_steps_required),
                        "target_index": 0,
                    },
                    {
                        "id": "b_land",
                        "kind": "land",
                        "label": "Helipad Hassas İnişi",
                        "icon": "🛬",
                        "pos": pad_list,
                        "radius": float(env.scenario.landing_radius),
                        "dwell_steps": 1,
                        "target_index": -1,
                    },
                ]
            drones_scene.append(
                {
                    "id": f"İHA-{i + 1}",
                    "role": "Sürü Ajanı" if is_swarm else "Tek İHA",
                    "color": DRONE_COLORS[i % len(DRONE_COLORS)],
                    "landing_pad": pad_list if not is_swarm else None,
                    "tasks": d_tasks,
                }
            )

        scene = {
            "mode": "benchmark_swarm" if is_swarm else "benchmark_single",
            "title": f"{'4-İHA Sürü' if is_swarm else 'Tek İHA'} Stres Testi — {scenario}",
            "subtitle": f"{policy_name} • Tohum={seed}",
            "policy_name": policy_name,
            "atmosphere": atmosphere,
            "arena_half_size": H,
            "arena_height": Z,
            "dt": dt,
            "lidar_max_range": lidar_range,
            "lidar_dirs": [[round(float(v), 4) for v in row] for row in LIDAR_DIRS],
            "drones": drones_scene,
            "obstacles_static": [
                {
                    "pos": _round_list(o["pos"], 2),
                    "radius": round(float(o["radius"]), 2),
                    "height": round(float(o["height"]), 2),
                    "kind": str(o["kind"]),
                    "style": static_styles[idx % len(static_styles)] if o["kind"] == "cylinder" else "aerostat",
                    "label": f"Engel-{idx + 1}",
                }
                for idx, o in enumerate(obs_list)
                if not bool(o.get("moving", False))
            ],
            "obstacles_moving_meta": [
                {
                    "radius": round(float(obs_list[idx]["radius"]), 2),
                    "height": round(float(obs_list[idx]["height"]), 2),
                    "kind": str(obs_list[idx]["kind"]),
                    "style": "aerostat" if obs_list[idx]["kind"] == "sphere" else "industrial",
                    "label": f"Dinamik-{idx + 1}",
                }
                for idx in moving_indices
            ],
            "nfzs": [
                {
                    "center_xy": _round_list(n["center_xy"], 2),
                    "radius": round(float(n["radius"]), 2),
                    "z_min": round(float(n["z_min"]), 2),
                    "z_max": round(float(n["z_max"]), 2),
                    "label": "NFZ",
                }
                for n in init_snap["nfzs"]
            ],
            "moving_targets_meta": [
                {"name": f"Hedef-{k + 1}", "mode": str(env.scenario.target_mode)}
                for k in range(len(init_snap["target_positions"]))
            ],
            "dropped_packages": [],
        }
    finally:
        env.close()

    summary = {
        "mission_name": scenario,
        "policy_name": policy_name,
        "n_drones": n_drones,
        "success": bool(success),
        "total_reward": float(cum_reward),
        "steps": int(steps_run),
        "flight_time_s": round(steps_run * dt, 1),
        "collided": bool(collided),
        "nfz_violated": bool(nfz),
        "out_of_bounds": bool(oob),
        "uav_collisions": int(uav_cols),
        "track_ratio": float(locked_steps / max(1, steps_run)),
        "mean_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "min_sep": float(np.min(min_seps)) if min_seps else float("nan"),
        "landing_error": landing_err,
        "landing_speed": landing_spd,
        "infer_ms": float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
    }
    return {
        "summary": summary,
        "scene": scene,
        "frames": frames,
        "telemetry_series": telemetry_series,
        "render_snapshots": render_snapshots,
    }
