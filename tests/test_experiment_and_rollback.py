"""ExperimentTracker, rollback.py, stress_suite, renderer3d, plots ve YAML config testleri."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rollback
from uav_rl_lab.eval import (
    bootstrap_ci,
    diagnose_failure_mode,
    evaluate_single_policy,
    evaluate_swarm_policy,
    save_stress_report,
)
from uav_rl_lab.types import EvalEpisodeResult, RewardConfig
from uav_rl_lab.utils import (
    ExperimentTracker,
    get_rng_state,
    set_global_seeds,
    set_rng_state,
)
from uav_rl_lab.viz import (
    plot_iteration_progression,
    plot_learning_curves,
    plot_stress_heatmap,
    plot_swarm_metrics,
    record_episode_video,
)


def _snapshot_tree_hashes(directory: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            hashes[str(p.relative_to(directory))] = h
    return hashes


class _DummySinglePolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.reset_calls = 0

    def reset_state(self, n_envs: int = 1) -> None:
        self.reset_calls += 1

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        if deterministic:
            return np.array([0.1, -0.05, 0.02, 0.0], dtype=np.float32)
        return self.rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)


class _DummySwarmPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.reset_calls = 0

    def reset_state(self, n_envs: int = 1) -> None:
        self.reset_calls += 1

    def act_swarm(self, obs_dict: dict[str, np.ndarray], deterministic: bool = True) -> dict[str, np.ndarray]:
        actions: dict[str, np.ndarray] = {}
        for idx, agent in enumerate(obs_dict.keys()):
            if deterministic:
                actions[agent] = np.array([0.1 * (idx - 1.5), 0.05, 0.0, 0.0], dtype=np.float32)
            else:
                actions[agent] = self.rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
        return actions


def test_rng_seed_and_state_roundtrip() -> None:
    set_global_seeds(12345)
    state = get_rng_state()

    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    # Durumu ilerlet ve geri yükle
    _ = random.random(), np.random.rand(10), torch.rand(10)
    set_rng_state(state)

    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(th_a, th_b)


def test_experiment_tracker_lifecycle_and_resume(tmp_path: Path) -> None:
    # Geçici kaynak ağacı oluştur (code_snapshot testi için)
    fake_src = tmp_path / "src" / "uav_rl_lab"
    fake_src.mkdir(parents=True)
    (fake_src / "demo.py").write_text("VALUE = 1\n", encoding="utf-8")
    pycache = fake_src / "__pycache__"
    pycache.mkdir()
    (pycache / "demo.cpython-312.pyc").write_bytes(b"pyc-bytes")

    tracker1 = ExperimentTracker(
        root_dir=tmp_path,
        algo="ppo",
        tag="baseline",
        config={"lr": 3e-4, "gamma": 0.99, "nested": {"x": 1}},
        parent_exp=None,
        seed=42,
    )
    assert tracker1.exp_id == "exp_001_ppo_baseline"
    assert tracker1.exp_dir.is_dir()
    assert tracker1.checkpoints_dir.is_dir()
    assert tracker1.logs_dir.is_dir()
    assert (tracker1.logs_dir / "tensorboard").is_dir()
    assert tracker1.eval_dir.is_dir()
    assert tracker1.videos_dir.is_dir()

    # Manifest ve config doğrulaması
    manifest = json.loads((tracker1.exp_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in (
        "exp_id",
        "created_at",
        "algo",
        "tag",
        "seed",
        "parent_exp",
        "git_commit",
        "python_version",
        "torch_version",
        "device_info",
    ):
        assert key in manifest
    assert manifest["exp_id"] == "exp_001_ppo_baseline"
    assert manifest["seed"] == 42

    cfg = json.loads((tracker1.exp_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["lr"] == pytest.approx(3e-4)

    # Kod anlık görüntüsü: .py kopyalanır, __pycache__ atlanır
    snap_demo = tracker1.exp_dir / "code_snapshot" / "demo.py"
    assert snap_demo.is_file()
    assert snap_demo.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (tracker1.exp_dir / "code_snapshot" / "__pycache__").exists()

    # Dinamik sütunlu metrik günlüğü
    tracker1.log_metrics(100, {"train_loss": 0.85, "ep_reward": 10.0})
    tracker1.log_metrics(200, {"train_loss": 0.62, "ep_reward": 24.5, "eval_reward": 30.0})
    tracker1.log_metrics(300, {"train_loss": 0.45, "ep_reward": 40.0})

    with (tracker1.logs_dir / "metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert set(rows[0].keys()) >= {"step", "timestamp", "train_loss", "ep_reward", "eval_reward"}
    assert rows[1]["eval_reward"] == "30.0"

    # Atomik checkpoint kaydet & yükle (is_best=True -> best.pt)
    state = {"step": 300, "weights": torch.tensor([1.0, 2.0, 3.0]), "meta": {"ok": True}}
    ckpt_path = tracker1.save_checkpoint(state, name="latest.pt", is_best=True)
    assert ckpt_path.is_file()
    assert (tracker1.checkpoints_dir / "best.pt").is_file()
    loaded = tracker1.load_checkpoint("best.pt")
    assert loaded["step"] == 300
    assert torch.allclose(loaded["weights"], state["weights"])

    # Eval sonucu kaydet
    eval_path = tracker1.save_eval_results({"overall": {"generalization_score": 72.5}})
    assert eval_path.is_file()

    # Finalize -> registry & CHANGELOG
    tracker1.finalize({"generalization_score": 72.5, "best_eval_reward": 30.0}, notes="İlk deney")
    reg_csv = tmp_path / "registry" / "experiment_registry.csv"
    changelog = tmp_path / "registry" / "CHANGELOG.md"
    assert reg_csv.is_file()
    assert changelog.is_file()
    assert "exp_001_ppo_baseline" in changelog.read_text(encoding="utf-8")

    # Aynı exp_id ile resume=False hata vermeli
    with pytest.raises(FileExistsError):
        ExperimentTracker(
            root_dir=tmp_path,
            algo="ppo",
            tag="baseline",
            config={},
            exp_id="exp_001_ppo_baseline",
            resume=False,
        )

    # Kaynak kodu değiştirip resume=True ile devam et -> eski code_snapshot KORUNMALI!
    (fake_src / "demo.py").write_text("VALUE = 999\n", encoding="utf-8")
    resumed = ExperimentTracker(
        root_dir=tmp_path,
        algo="ppo",
        tag="baseline",
        config={"lr": 1e-4},
        exp_id="exp_001_ppo_baseline",
        resume=True,
    )
    assert snap_demo.read_text(encoding="utf-8") == "VALUE = 1\n"
    resumed.finalize({"generalization_score": 81.0}, notes="Devam edildi")

    # Registry'de aynı exp_id için tek satır güncellenmiş olmalı
    with reg_csv.open("r", encoding="utf-8") as f:
        reg_rows = list(csv.DictReader(f))
    assert len(reg_rows) == 1
    assert float(reg_rows[0]["generalization_score"]) == pytest.approx(81.0)

    # İkinci deney sıralı exp_002 almalı ve güncel kodu snapshotlamalı
    tracker2 = ExperimentTracker(
        root_dir=tmp_path,
        algo="gru_ppo",
        tag="dr_v3",
        config={"lr": 2.5e-4, "gamma": 0.992},
        parent_exp="exp_001_ppo_baseline",
        seed=7,
    )
    assert tracker2.exp_id == "exp_002_gru_ppo_dr_v3"
    assert (tracker2.exp_dir / "code_snapshot" / "demo.py").read_text(encoding="utf-8") == "VALUE = 999\n"
    tracker2.save_checkpoint({"step": 500}, name="latest.pt", is_best=True)
    tracker2.finalize({"generalization_score": 88.0}, notes="GRU + DR")


def test_rollback_list_diff_restore_and_immutability(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake_src = tmp_path / "src" / "uav_rl_lab"
    fake_src.mkdir(parents=True)
    (fake_src / "policy.py").write_text("ARCH = 'mlp'\n", encoding="utf-8")

    exp1 = ExperimentTracker(tmp_path, algo="ppo", tag="v1", config={"lr": 3e-4, "arch": "mlp"}, seed=42)
    exp1.save_checkpoint({"ver": 1, "w": torch.ones(4)}, name="latest.pt", is_best=True)
    exp1.finalize({"generalization_score": 60.0}, notes="v1")

    (fake_src / "policy.py").write_text("ARCH = 'gru'\n", encoding="utf-8")
    exp2 = ExperimentTracker(
        tmp_path,
        algo="gru_ppo",
        tag="v3",
        config={"lr": 2.5e-4, "arch": "gru"},
        parent_exp=exp1.exp_id,
        seed=42,
    )
    exp2.save_checkpoint({"ver": 3, "w": torch.zeros(4)}, name="latest.pt", is_best=True)
    exp2.finalize({"generalization_score": 85.0}, notes="v3")

    # list_experiments
    listed = rollback.list_experiments(tmp_path)
    assert [e["exp_id"] for e in listed] == [exp1.exp_id, exp2.exp_id]
    assert "best.pt" in listed[0]["checkpoints"]

    # diff_experiments
    diff = rollback.diff_experiments(tmp_path, exp1.exp_id, exp2.exp_id)
    assert "lr" in diff["config_diff"]
    assert "arch" in diff["config_diff"]
    assert "policy.py" in diff["code_diff"]["changed"]
    assert "generalization_score" in diff["metrics_diff"]
    assert diff["metrics_diff"]["generalization_score"]["delta"] == pytest.approx(25.0)

    # Geri yükleme öncesi tüm experiments/ dosya SHA-256 özeti
    before_hashes = _snapshot_tree_hashes(tmp_path / "experiments")

    restore_target = tmp_path / "restored_v1"
    result = rollback.restore_experiment(tmp_path, exp1.exp_id, restore_target, checkpoint="best.pt")
    assert result["verified"] is True
    assert (restore_target / "config.json").is_file()
    assert (restore_target / "manifest.json").is_file()
    assert (restore_target / "code_snapshot" / "policy.py").read_text(encoding="utf-8") == "ARCH = 'mlp'\n"
    restored_ckpt = torch.load(restore_target / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert restored_ckpt["ver"] == 1

    # Orijinal experiments/ klasörü tek bayt bile değişmemiş olmalı!
    after_hashes = _snapshot_tree_hashes(tmp_path / "experiments")
    assert before_hashes == after_hashes

    # CLI testleri
    assert rollback.main(["--root", str(tmp_path), "--list"]) == 0
    assert rollback.main(["--root", str(tmp_path), "--diff", exp1.exp_id, exp2.exp_id]) == 0
    cli_target = tmp_path / "cli_restored"
    assert (
        rollback.main(
            [
                "--root",
                str(tmp_path),
                "--restore",
                exp2.exp_id,
                "--target",
                str(cli_target),
                "--checkpoint",
                "best.pt",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "GERİ YÜKLEME BAŞARILI" in out
    assert (cli_target / "checkpoints" / "best.pt").is_file()


def test_bootstrap_ci_and_diagnose_failure_mode() -> None:
    mean, lo, hi = bootstrap_ci([10.0, 20.0, 30.0, 40.0, 50.0], n_boot=500, alpha=0.05, seed=7)
    assert mean == pytest.approx(30.0)
    assert lo < mean < hi

    # Tekrarlanabilirlik
    assert bootstrap_ci([1.0, 2.0, 3.0], seed=42) == bootstrap_ci([1.0, 2.0, 3.0], seed=42)
    # NaN filtreleme & tek değer
    m1, l1, h1 = bootstrap_ci([float("nan"), 5.0])
    assert (m1, l1, h1) == (5.0, 5.0, 5.0)

    def _ep(**kwargs: Any) -> EvalEpisodeResult:
        defaults = dict(
            scenario="E1_Calm_Standard",
            seed=1,
            total_reward=100.0,
            episode_length=100,
            success=True,
            collided=False,
            nfz_violated=False,
            out_of_bounds=False,
            mean_target_dist=2.0,
            track_ratio=0.8,
            swarm_uav_collisions=0,
        )
        defaults.update(kwargs)
        return EvalEpisodeResult(**defaults)

    assert diagnose_failure_mode([_ep() for _ in range(5)]) == "Yüksek Başarı (Kritik Hata Yok)"
    assert diagnose_failure_mode([_ep(success=False, collided=True) for _ in range(4)]) == "Engel/Zemin Çarpışması"
    assert diagnose_failure_mode([_ep(success=False, nfz_violated=True) for _ in range(4)]) == "Yasak Bölge (NFZ) İhlali"
    assert diagnose_failure_mode([_ep(success=False, out_of_bounds=True) for _ in range(4)]) == "Arena Dışına Çıkma"
    assert (
        diagnose_failure_mode([_ep(success=False, swarm_uav_collisions=2) for _ in range(4)])
        == "İHA-İHA Çarpışması"
    )
    assert diagnose_failure_mode([_ep(success=False) for _ in range(4)]) == "Hedef Takip/İniş Yetersizliği"


def test_yaml_configs_are_valid() -> None:
    from uav_rl_lab.algos import MAPPOConfig, PPOConfig, SACConfig, TD3Config

    algo_cls_map = {
        "ppo": PPOConfig,
        "gru_ppo": PPOConfig,
        "sac": SACConfig,
        "td3": TD3Config,
        "ippo": MAPPOConfig,
        "mappo": MAPPOConfig,
    }
    expected_configs = [
        "single_v1_ppo.yaml",
        "single_v1_sac.yaml",
        "single_v1_td3.yaml",
        "single_v2_curriculum.yaml",
        "single_v3_dr_gru.yaml",
        "single_v4_champion.yaml",
        "swarm_v1_ippo.yaml",
        "swarm_v1_mappo.yaml",
        "swarm_v2_mappo_dr_transfer.yaml",
    ]
    cfg_dir = REPO_ROOT / "configs"
    for fname in expected_configs:
        path = cfg_dir / fname
        assert path.is_file(), f"Eksik config: {fname}"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "experiment" in data and "env" in data and "algo_config" in data and "reward_config" in data
        rc = RewardConfig.from_dict(data["reward_config"])
        assert rc.progress_weight > 0
        algo = data["experiment"]["algo"]
        cfg_cls = algo_cls_map[algo]
        unknown_keys = set(data["algo_config"].keys()) - set(cfg_cls.__dataclass_fields__.keys())
        assert not unknown_keys, f"{fname} içinde bilinmeyen algo_config anahtarları: {unknown_keys}"
        parsed_cfg = cfg_cls.from_dict(data["algo_config"])
        assert parsed_cfg.total_timesteps > 0
        if fname == "swarm_v2_mappo_dr_transfer.yaml":
            assert data["algo_config"]["transfer_from"] == "champions/single_uav_champion.pt"


def test_stress_suite_single_and_swarm(tmp_path: Path) -> None:
    single_report = evaluate_single_policy(
        policy=_DummySinglePolicy(seed=1),
        scenarios=["E1_Calm_Standard", "E2_Strong_Crosswind_Gust"],
        n_episodes=2,
        base_seed=10000,
        deterministic=False,
    )
    assert single_report["mode"] == "single"
    assert single_report["history_len"] == 1
    assert len(single_report["summaries"]) == 2
    assert 0.0 <= single_report["overall"]["generalization_score"] <= 100.0
    assert len(single_report["recommendations"]) >= 1

    # history_len=2 meta bilgisinin otomatik algılanması testi
    class _History2Policy(_DummySinglePolicy):
        metadata = {"history_len": 2}
        obs_dim = 100

        def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
            assert obs.shape == (100,), f"Beklenen obs (100,), gelen {obs.shape}"
            return super().act(obs, deterministic=deterministic)

    hist2_report = evaluate_single_policy(
        policy=_History2Policy(seed=9),
        scenarios=["E1_Calm_Standard"],
        n_episodes=1,
        base_seed=10000,
    )
    assert hist2_report["history_len"] == 2

    json_p, csv_p = save_stress_report(single_report, tmp_path / "single_eval")
    assert json_p.is_file() and csv_p.is_file()
    loaded = json.loads(json_p.read_text(encoding="utf-8"))
    assert set(loaded["scenarios"].keys()) == {"E1_Calm_Standard", "E2_Strong_Crosswind_Gust"}

    swarm_report = evaluate_swarm_policy(
        policy=_DummySwarmPolicy(seed=2),
        scenarios=["E1_Calm_Standard", "E8_Swarm_Tight_Crossing_Dropout"],
        n_episodes=2,
        base_seed=20000,
        deterministic=False,
    )
    assert swarm_report["mode"] == "swarm"
    assert len(swarm_report["summaries"]) == 2
    assert "mean_swarm_coverage" in swarm_report["overall"]
    s_json_p, s_csv_p = save_stress_report(swarm_report, tmp_path / "swarm_eval")
    assert s_json_p.is_file() and s_csv_p.is_file()


def test_renderer3d_single_and_swarm_clips(tmp_path: Path) -> None:
    from uav_rl_lab.envs import SingleUAVEnv, SwarmUAVEnv

    single_env = SingleUAVEnv(scenario="E2_Strong_Crosswind_Gust")
    single_out = tmp_path / "single_clip.mp4"
    res_single = record_episode_video(
        env=single_env,
        policy=_DummySinglePolicy(seed=3),
        out_path=single_out,
        seed=42,
        max_steps=20,
        fps=10,
        frame_skip=4,
        title="Tek İHA Test Klibi",
        is_swarm=False,
        deterministic=True,
    )
    single_env.close()
    saved_single = Path(res_single["video_path"])
    assert saved_single.is_file()
    assert saved_single.stat().st_size > 1000
    assert res_single["frames"] >= 2
    assert 1 <= res_single["steps"] <= 20

    swarm_env = SwarmUAVEnv(scenario="E8_Swarm_Tight_Crossing_Dropout")
    swarm_out = tmp_path / "swarm_clip.mp4"
    res_swarm = record_episode_video(
        env=swarm_env,
        policy=_DummySwarmPolicy(seed=4),
        out_path=swarm_out,
        seed=42,
        max_steps=15,
        fps=10,
        frame_skip=5,
        title="4 İHA Sürü Test Klibi",
        is_swarm=True,
        deterministic=True,
    )
    swarm_env.close()
    saved_swarm = Path(res_swarm["video_path"])
    assert saved_swarm.is_file()
    assert saved_swarm.stat().st_size > 1000
    assert res_swarm["frames"] >= 2

    # GIF çıktı doğrulaması
    gif_env = SingleUAVEnv(scenario="E1_Calm_Standard")
    res_gif = record_episode_video(
        env=gif_env,
        policy=_DummySinglePolicy(seed=5),
        out_path=tmp_path / "single_clip.gif",
        seed=7,
        max_steps=10,
        fps=8,
        frame_skip=5,
        is_swarm=False,
    )
    gif_env.close()
    assert Path(res_gif["video_path"]).suffix == ".gif"
    assert Path(res_gif["video_path"]).stat().st_size > 1000


def test_plots_generation(tmp_path: Path) -> None:
    # 1. Öğrenme eğrileri için 2 örnek deney
    exp_a = ExperimentTracker(tmp_path, algo="ppo", tag="a", config={})
    exp_b = ExperimentTracker(tmp_path, algo="gru_ppo", tag="b", config={})
    for step in range(1000, 11000, 1000):
        exp_a.log_metrics(step, {"eval_reward": float(step) * 0.01})
        exp_b.log_metrics(step, {"eval_reward": float(step) * 0.015 + 10.0})
    exp_a.close()
    exp_b.close()

    lc_path = plot_learning_curves(
        exp_dirs=[exp_a.exp_dir, exp_b.exp_dir],
        labels=["PPO v1", "GRU-PPO v3"],
        out_path=tmp_path / "charts" / "learning_curves.png",
        metric="eval_reward",
        title="Test Öğrenme Eğrileri",
    )
    assert lc_path.is_file() and lc_path.stat().st_size > 2000

    # 2. Stres ısı haritası & iterasyon ilerlemesi
    def _mock_report(base_sr: float, base_rew: float, swarm: bool = False) -> dict[str, Any]:
        sc_names = ["E1_Calm_Standard", "E2_Strong_Crosswind_Gust", "E6_Unseen_Canyon_Corridor"]
        if swarm:
            sc_names.append("E8_Swarm_Tight_Crossing_Dropout")
        scenarios: dict[str, Any] = {}
        for i, sc in enumerate(sc_names):
            sr = float(np.clip(base_sr - 0.08 * i, 0.0, 1.0))
            rw = base_rew - 15.0 * i
            scenarios[sc] = {
                "scenario": sc,
                "success_rate": sr,
                "success_ci_low": max(0.0, sr - 0.08),
                "success_ci_high": min(1.0, sr + 0.08),
                "reward_mean": rw,
                "reward_ci_low": rw - 12.0,
                "reward_ci_high": rw + 12.0,
                "collision_rate": max(0.0, 0.4 - sr * 0.35),
                "swarm_coverage_mean": min(1.0, sr + 0.05),
                "swarm_min_sep_mean": 2.6 + sr * 2.5,
                "swarm_uav_collision_rate": max(0.0, 0.3 - sr * 0.28),
            }
        return {
            "scenarios": scenarios,
            "summaries": list(scenarios.values()),
            "overall": {"generalization_score": base_sr * 100.0},
        }

    reports_v = {
        "v1 PPO": _mock_report(0.45, 40.0),
        "v2 Curr": _mock_report(0.65, 85.0),
        "v3 DR+GRU": _mock_report(0.80, 125.0),
        "v4 Champ": _mock_report(0.92, 160.0),
    }

    hm_path = plot_stress_heatmap(
        reports_by_model=reports_v,
        metric="success_rate",
        out_path=tmp_path / "charts" / "heatmap.png",
    )
    assert hm_path.is_file() and hm_path.stat().st_size > 2000

    prog_path = plot_iteration_progression(
        reports_by_version=reports_v,
        out_path=tmp_path / "charts" / "progression.png",
    )
    assert prog_path.is_file() and prog_path.stat().st_size > 2000

    swarm_reports = {
        "IPPO v1": _mock_report(0.55, 60.0, swarm=True),
        "MAPPO v1": _mock_report(0.75, 110.0, swarm=True),
        "MAPPO v2 DR+Transfer": _mock_report(0.90, 155.0, swarm=True),
    }
    sw_path = plot_swarm_metrics(
        reports_by_model=swarm_reports,
        out_path=tmp_path / "charts" / "swarm_metrics.png",
    )
    assert sw_path.is_file() and sw_path.stat().st_size > 2000
