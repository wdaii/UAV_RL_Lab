"""Gerçekçi İHA/Filo görev motoru (`missions.py`), 3D WebGL (`web3d.py`) ve MP4 dışa aktarım testleri."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from uav_rl_lab.algos import (
    HeuristicSwarmPolicy,
    PDControllerSinglePolicy,
    load_policy,
)
from uav_rl_lab.envs import (
    MISSION_CATALOG,
    build_custom_mission,
    get_mission,
    list_missions,
    run_benchmark_episode_for_web3d,
    run_mission_episode,
)
from uav_rl_lab.viz import build_web3d_html, export_snapshots_video

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mission_catalog_structure_and_copy_semantics() -> None:
    all_ids = list_missions()
    assert len(all_ids) == 8
    assert set(list_missions(category="single")) == {
        "M1_Tek_Kargo_Teslimat",
        "M2_Tek_Arama_Kurtarma",
        "M3_Tek_Kule_Denetim",
        "M4_Tek_Hedef_Takip_Inis",
    }
    assert set(list_missions(category="fleet")) == {
        "M5_Filo_Karma_Operasyon",
        "M6_Filo_4Sektor_SAR",
        "M7_Filo_Kanyon_Konvoy",
        "M8_Filo_Eskort_Kusatma",
    }

    bp = get_mission("M1_Tek_Kargo_Teslimat", actuator_scale=0.75)
    assert bp.actuator_scale == pytest.approx(0.75)
    assert MISSION_CATALOG["M1_Tek_Kargo_Teslimat"].actuator_scale == pytest.approx(1.0)
    bp.drone_plans[0].tasks.clear()
    assert len(MISSION_CATALOG["M1_Tek_Kargo_Teslimat"].drone_plans[0].tasks) >= 3

    with pytest.raises(KeyError):
        get_mission("OLMAYAN_GOREV")


def test_single_and_fleet_missions_with_pd_policy() -> None:
    pd_pol = PDControllerSinglePolicy()

    # Tek İHA Kargo Görevi (paket bırakma + ikmal + iniş)
    res_m1 = run_mission_episode(get_mission("M1_Tek_Kargo_Teslimat"), pd_pol, history_len=1, seed=42)
    s1 = res_m1["summary"]
    assert s1["success"] is True
    assert s1["tasks_completed"] == s1["tasks_total"] == 4
    assert s1["collided"] is False
    assert s1["nfz_violated"] is False
    assert len(res_m1["scene"]["dropped_packages"]) == 2
    assert len(res_m1["frames"]) == s1["steps"] + 1
    assert len(res_m1["frames"][0]["l"][0]) == 26

    # 4-İHA Karma Şehir Operasyonu (4 farklı görev eşzamanlı)
    res_m5 = run_mission_episode(get_mission("M5_Filo_Karma_Operasyon"), pd_pol, history_len=1, seed=42)
    s5 = res_m5["summary"]
    assert s5["success"] is True
    assert s5["n_drones"] == 4
    assert s5["tasks_completed"] == s5["tasks_total"] == 11
    assert s5["uav_collisions"] == 0
    assert s5["min_sep"] > 2.0
    assert len(s5["per_drone"]) == 4
    assert len(res_m5["scene"]["dropped_packages"]) == 1


def test_champion_rl_policy_executes_single_and_4drone_missions() -> None:
    champ_path = REPO_ROOT / "champions" / "single_uav_champion.pt"
    if not champ_path.is_file():
        pytest.skip("single_uav_champion.pt bulunamadı")

    champ = load_policy(champ_path, device="cpu")
    hl = int(champ.metadata.get("history_len", 4))

    res_single = run_mission_episode(get_mission("M1_Tek_Kargo_Teslimat"), champ, history_len=hl, seed=42)
    assert res_single["summary"]["success"] is True
    assert res_single["summary"]["tasks_completed"] == 4

    res_fleet = run_mission_episode(get_mission("M5_Filo_Karma_Operasyon"), champ, history_len=hl, seed=42)
    assert res_fleet["summary"]["success"] is True
    assert res_fleet["summary"]["tasks_completed"] == 11
    assert res_fleet["summary"]["uav_collisions"] == 0


def test_recurrent_gru_policy_on_4drone_fleet_mission() -> None:
    """GRU-PPO checkpoint (veya recurrent mock) çoklu-İHA toplu batch çağrısında hata vermemeli."""
    gru_ckpts = list((REPO_ROOT / "experiments").glob("*gru_ppo*/checkpoints/best.pt"))
    if gru_ckpts:
        pol = load_policy(gru_ckpts[0], device="cpu")
        hl = int(pol.metadata.get("history_len", 1))
    else:
        class _MockRecurrent:
            is_recurrent = True
            def __init__(self) -> None:
                self.n_envs = 1
            def reset_state(self, n_envs: int = 1) -> None:
                self.n_envs = n_envs
            def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
                assert obs.shape[0] == self.n_envs
                return np.zeros((self.n_envs, 4), dtype=np.float32)
        pol = _MockRecurrent()
        hl = 1

    bp = get_mission("M6_Filo_4Sektor_SAR", max_steps=40)
    res = run_mission_episode(bp, pol, history_len=hl, seed=7)
    assert res["summary"]["steps"] >= 1
    assert len(res["frames"]) == res["summary"]["steps"] + 1


def test_custom_mission_builder_edge_cases() -> None:
    # Boş görev listesi, sınır dışı koordinatlar ve bilinmeyen görev türü
    bp = build_custom_mission(
        name="Test </script> Özel",
        drone_configs=[
            {
                "drone_id": "İHA-1",
                "role_name": "Test",
                "start_pos": (-999.0, 999.0, -5.0),
                "landing_pad": (100.0, -100.0, 0.0),
                "tasks": [
                    {"kind": "bilinmeyen_tip", "label": "Nokta 1", "x": 120.0, "y": -80.0, "z": 50.0, "dwell_steps": 4},
                    {"kind": "escort", "label": "Eskort", "x": 0.0, "y": 0.0, "z": 12.0, "dwell_steps": 5},
                    {"kind": "land", "label": "İniş", "x": 0.0, "y": 0.0, "z": 0.0, "dwell_steps": 1},
                ],
            },
            {
                "drone_id": "İHA-2",
                "role_name": "Boş Görevli",
                "start_pos": (10.0, 10.0, 8.0),
                "landing_pad": (15.0, 15.0, 0.0),
                "tasks": [],
            },
        ],
        extra_static_obstacles=4,
        extra_moving_obstacles=1,
        extra_nfzs=1,
        max_steps=45,
    )
    assert len(bp.drone_plans) == 2
    assert bp.drone_plans[0].start_pos[0] == pytest.approx(-35.0)
    assert bp.drone_plans[0].start_pos[2] == pytest.approx(2.5)
    assert bp.drone_plans[0].tasks[0].kind == "waypoint"
    assert bp.drone_plans[0].tasks[0].target_pos[0] == pytest.approx(34.0)
    assert len(bp.drone_plans[1].tasks) == 1 and bp.drone_plans[1].tasks[0].kind == "land"
    assert len(bp.moving_targets) == 1

    res = run_mission_episode(bp, PDControllerSinglePolicy(), history_len=1, seed=13)
    assert len(res["frames"]) == res["summary"]["steps"] + 1

    # </script> kaçış güvenliği & JSON geçerliliği testi
    html = build_web3d_html(res, height=640)
    assert "THREE" in html
    assert "Test </script>" not in html
    assert "Test <\\/script>" in html
    m = re.search(r"const DATA = (\{.*?\});\n", html, flags=re.DOTALL)
    assert m is not None
    parsed = json.loads(m.group(1).replace("<\\/", "</"))
    assert len(parsed["frames"]) == len(res["frames"])
    assert parsed["scene"]["title"] == "Test </script> Özel"


def test_benchmark_web3d_and_mp4_export(tmp_path: Path) -> None:
    res_single = run_benchmark_episode_for_web3d(
        is_swarm=False,
        scenario="E1_Calm_Standard",
        policy=PDControllerSinglePolicy(),
        history_len=1,
        seed=10000,
        max_steps=30,
        policy_name="PD Kontrolcü",
        atmosphere="sunset",
    )
    assert res_single["scene"]["mode"] == "benchmark_single"
    assert len(res_single["frames"]) == res_single["summary"]["steps"] + 1

    res_swarm = run_benchmark_episode_for_web3d(
        is_swarm=True,
        scenario="E8_Swarm_Tight_Crossing_Dropout",
        policy=HeuristicSwarmPolicy(),
        history_len=1,
        seed=20000,
        max_steps=25,
        policy_name="Heuristic Sürü",
        atmosphere="night",
    )
    assert res_swarm["scene"]["mode"] == "benchmark_swarm"
    assert res_swarm["summary"]["n_drones"] == 4
    html_sw = build_web3d_html(res_swarm, height=600)
    assert "RADAR 2D" in html_sw

    # MP4 dışa aktarım testi (emoji başlıkta glif uyarısı olmamalı)
    import warnings

    out_mp4 = tmp_path / "mission_export.mp4"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = export_snapshots_video(
            snapshots=res_single["render_snapshots"],
            out_path=out_mp4,
            fps=10,
            title="🚁 Test Görev 📦 Dışa Aktarım",
            is_swarm=False,
        )
    glyph_warns = [w for w in caught if "Glyph" in str(w.message)]
    assert glyph_warns == []
    assert saved.is_file()
    assert saved.stat().st_size > 1000


def test_regression_edge_cases_co_located_midland_nan_xss_and_e6() -> None:
    pd_pol = PDControllerSinglePolicy()

    # 1. Boş drone_configs açık ValueError vermeli
    with pytest.raises(ValueError):
        build_custom_mission(name="Boş", drone_configs=[])

    # 2. NaN / Inf / None / geçersiz metin girdileri güvenli şekilde temizlenmeli
    bp_nan = build_custom_mission(
        name="NaN Güvence",
        drone_configs=[
            {
                "drone_id": "İHA-1",
                "start_pos": (float("nan"), float("inf"), None),
                "landing_pad": (float("nan"), 10.0, 0.0),
                "tasks": [
                    {"kind": "waypoint", "label": "<img src=x onerror=alert(1)>", "x": float("nan"), "y": None, "z": "abc", "dwell_steps": float("nan")},
                    {"kind": "deliver", "label": "Kargo", "x": 8.0, "y": 5.0, "z": 10.0, "dwell_steps": 6},
                    {"kind": "land", "label": "Özel Pist", "x": 5.0, "y": -5.0, "z": 0.0, "dwell_steps": 1},
                ],
            }
        ],
        extra_static_obstacles=0,
        extra_moving_obstacles=0,
        extra_nfzs=0,
        max_steps=40,
    )
    dp0 = bp_nan.drone_plans[0]
    assert all(np.isfinite(v) for v in dp0.start_pos)
    assert dp0.starts_with_cargo is True  # waypoint -> deliver kargolu başlamalı
    assert dp0.tasks[-1].target_pos == pytest.approx((5.0, -5.0, 0.0))  # land X/Y korunmalı
    assert dp0.landing_pad == pytest.approx((5.0, -5.0, 0.0))

    res_nan = run_mission_episode(bp_nan, pd_pol, history_len=1, seed=42)
    html_nan = build_web3d_html(res_nan, height=600)
    assert ".innerHTML =" not in html_nan  # XSS önlemi: yalnızca DOM textContent

    # 3. Aynı başlangıç konumuna konan 4 İHA otomatik güvenli formasyona ayrılmalı (0 çarpışma)
    bp_same = build_custom_mission(
        name="SameStart",
        drone_configs=[
            {
                "drone_id": f"İHA-{i + 1}",
                "start_pos": (-20.0, -20.0, 8.0),
                "landing_pad": (18.0 + i * 4.5, -18.0, 0.0),
                "tasks": [
                    {"kind": "waypoint", "x": -6.0 + i * 5.0, "y": 10.0, "z": 9.0 + i * 1.5, "dwell_steps": 4},
                    {"kind": "land", "x": 18.0 + i * 4.5, "y": -18.0, "z": 0.0, "dwell_steps": 1},
                ],
            }
            for i in range(4)
        ],
        extra_static_obstacles=0,
        extra_moving_obstacles=0,
        extra_nfzs=0,
        max_steps=260,
    )
    res_same = run_mission_episode(bp_same, pd_pol, history_len=1, seed=42)
    assert res_same["summary"]["uav_collisions"] == 0
    assert res_same["summary"]["success"] is True
    assert res_same["summary"]["tasks_completed"] == 8

    # 4. Görev ortası ara iniş (waypoint -> land -> waypoint -> land) tüm 4 görevi tamamlamalı
    bp_mid = build_custom_mission(
        name="MidLand",
        drone_configs=[
            {
                "drone_id": "İHA-1",
                "start_pos": (-16.0, 0.0, 8.0),
                "landing_pad": (18.0, 0.0, 0.0),
                "tasks": [
                    {"kind": "waypoint", "label": "WP1", "x": -6.0, "y": 0.0, "z": 8.0, "dwell_steps": 4},
                    {"kind": "land", "label": "Ara İniş", "x": 0.0, "y": 0.0, "z": 0.0, "dwell_steps": 1},
                    {"kind": "waypoint", "label": "WP2", "x": 10.0, "y": 0.0, "z": 8.0, "dwell_steps": 4},
                    {"kind": "land", "label": "Son İniş", "x": 18.0, "y": 0.0, "z": 0.0, "dwell_steps": 1},
                ],
            }
        ],
        extra_static_obstacles=0,
        extra_moving_obstacles=0,
        extra_nfzs=0,
        max_steps=340,
    )
    res_mid = run_mission_episode(bp_mid, pd_pol, history_len=1, seed=42)
    assert res_mid["summary"]["success"] is True
    assert res_mid["summary"]["tasks_completed"] == 4
    assert len(res_mid["scene"]["drones"][0]["landing_pads"]) == 2

    # 5. E6 benchmark dinamik adım etiketi (70 adım) ve başarıda görev tamamlanma durumu
    res_e6 = run_benchmark_episode_for_web3d(
        is_swarm=False,
        scenario="E6_Unseen_Canyon_Corridor",
        policy=pd_pol,
        history_len=1,
        seed=10000,
        max_steps=35,
        policy_name="PD",
    )
    assert "70 adım" in res_e6["scene"]["drones"][0]["tasks"][0]["label"]


def test_overflow_bool_and_video_gif_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev tam sayı taşması (OverflowError), bool girdiler ve MP4->GIF geri düşüm testi."""
    from uav_rl_lab.envs.missions import _safe_finite_float, _safe_finite_int
    from uav_rl_lab.viz import renderer3d

    assert _safe_finite_float(10**400, 3.5, -10.0, 10.0) == pytest.approx(3.5)
    assert _safe_finite_float(-(10**400), -2.5, -10.0, 10.0) == pytest.approx(-2.5)
    assert _safe_finite_float(True, 4.0, -10.0, 10.0) == pytest.approx(4.0)
    assert _safe_finite_int(10**400, 12, 1, 120) == 12
    assert _safe_finite_int(True, 12, 1, 120) == 12

    bp_big = build_custom_mission(
        name="Overflow Test",
        drone_configs=[
            {
                "drone_id": "İHA-1",
                "start_pos": (10**400, True, False),
                "landing_pad": (-(10**400), 5.0, 0.0),
                "tasks": [
                    {"kind": "waypoint", "x": 10**400, "y": False, "z": 10**400, "dwell_steps": 10**400},
                ],
            }
        ],
        wind_mean=(10**400, -(10**400), 0.0),
        extra_static_obstacles=0,
        extra_moving_obstacles=0,
        extra_nfzs=0,
    )
    assert all(np.isfinite(v) for v in bp_big.drone_plans[0].start_pos)
    assert all(np.isfinite(v) for v in bp_big.wind_mean)
    assert bp_big.drone_plans[0].tasks[0].dwell_steps == 12

    dummy_frames = [np.zeros((24, 32, 3), dtype=np.uint8), np.full((24, 32, 3), 255, dtype=np.uint8)]
    for err_cls in (ImportError, OSError, RuntimeError, TypeError, ValueError):
        def _boom(*_args: object, _exc: type[Exception] = err_cls, **_kwargs: object) -> object:
            raise _exc("mock writer failure")

        monkeypatch.setattr(renderer3d.imageio, "get_writer", _boom)
        out = renderer3d._write_video(dummy_frames, tmp_path / f"fb_{err_cls.__name__}.mp4", fps=10)
        assert out.suffix == ".gif"
        assert out.is_file() and out.stat().st_size > 0
