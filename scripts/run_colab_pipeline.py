"""UAV_RL_Lab Colab Pro+ A100 End-to-End Training, Evaluation, Video & Rollback Pipeline.

Runs Phases A, B, C, D cleanly with full ExperimentTracker versioning, resume safety,
7/8-scenario stress evaluation, 3D MP4 video generation, champion promotion,
paired bootstrap significance tests, and bit-exact rollback verification.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure local package importable
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

import rollback
from uav_rl_lab.algos import (
    HeuristicSwarmPolicy,
    MAPPOConfig,
    PDControllerSinglePolicy,
    PPOConfig,
    RandomSinglePolicy,
    RandomSwarmPolicy,
    SACConfig,
    TD3Config,
    load_policy,
    train_mappo,
    train_ppo,
    train_sac,
    train_td3,
)
from uav_rl_lab.envs import SingleUAVEnv, SwarmUAVEnv, list_scenarios
from uav_rl_lab.eval import (
    bootstrap_ci,
    evaluate_single_policy,
    evaluate_swarm_policy,
    save_stress_report,
)
from uav_rl_lab.types import RewardConfig
from uav_rl_lab.utils import ExperimentTracker, set_global_seeds
from uav_rl_lab.viz import (
    plot_iteration_progression,
    plot_learning_curves,
    plot_stress_heatmap,
    plot_swarm_metrics,
    record_episode_video,
)


def detect_device() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    return "cpu", "CPU"


def find_latest_exp(root: Path, tag: str, algo: str | None = None) -> str | None:
    exp_root = root / "experiments"
    if not exp_root.is_dir():
        return None
    matches: list[str] = []
    for entry in sorted(exp_root.iterdir(), key=lambda p: p.name):
        mpath = entry / "manifest.json"
        if not mpath.is_file():
            continue
        try:
            man = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if man.get("tag") == tag and (algo is None or man.get("algo") == algo):
            matches.append(man.get("exp_id", entry.name))
    return matches[-1] if matches else None


def open_or_resume(
    root: Path,
    algo: str,
    tag: str,
    config_dict: dict[str, Any],
    target_steps: int,
    parent_exp: str | None = None,
    seed: int = 42,
) -> tuple[ExperimentTracker, str | None, bool]:
    existing = find_latest_exp(root, tag=tag, algo=algo)
    if existing is not None:
        trk = ExperimentTracker(
            root_dir=root,
            algo=algo,
            tag=tag,
            config=config_dict,
            parent_exp=parent_exp,
            seed=seed,
            exp_id=existing,
            resume=True,
        )
        latest = trk.checkpoints_dir / "latest.pt"
        if latest.is_file():
            meta = torch.load(latest, map_location="cpu", weights_only=False)
            done = int(meta.get("global_step", 0))
            if done >= int(target_steps):
                print(f"[SKIP-DONE] {trk.exp_id} ({done:,}/{target_steps:,})", flush=True)
                return trk, str(latest), True
            print(f"[RESUME] {trk.exp_id} from {done:,}/{target_steps:,}", flush=True)
            return trk, str(latest), False
        return trk, None, False
    trk = ExperimentTracker(
        root_dir=root,
        algo=algo,
        tag=tag,
        config=config_dict,
        parent_exp=parent_exp,
        seed=seed,
        resume=False,
    )
    print(f"[NEW-EXP] {trk.exp_id}", flush=True)
    return trk, None, False


def best_ckpt(trk: ExperimentTracker) -> Path:
    b = trk.checkpoints_dir / "best.pt"
    return b if b.is_file() else (trk.checkpoints_dir / "latest.pt")


def load_yaml_cfg(root: Path, name: str) -> dict[str, Any]:
    return yaml.safe_load((root / "configs" / name).read_text(encoding="utf-8"))


def finalize_single(trk: ExperimentTracker, rep: dict[str, Any], notes: str) -> None:
    ov = rep["overall"]
    trk.finalize(
        summary_metrics={
            "mode": "single",
            "generalization_score": ov["generalization_score"],
            "mean_success_rate": ov["mean_success_rate"],
            "weighted_success_rate": ov["weighted_success_rate"],
            "mean_reward": ov["mean_reward"],
            "mean_collision_rate": ov["mean_collision_rate"],
            "mean_nfz_rate": ov["mean_nfz_rate"],
            "mean_inference_ms": ov["mean_inference_ms_per_step"],
            "e1_success_rate": rep["scenarios"]["E1_Calm_Standard"]["success_rate"],
        },
        notes=notes,
    )


def finalize_swarm(
    trk: ExperimentTracker,
    rep: dict[str, Any],
    notes: str,
    transferred_layers: int = 0,
) -> None:
    ov = rep["overall"]
    trk.finalize(
        summary_metrics={
            "mode": "swarm",
            "generalization_score": ov["generalization_score"],
            "mean_success_rate": ov["mean_success_rate"],
            "mean_swarm_coverage": ov["mean_swarm_coverage"],
            "mean_swarm_min_sep": ov["mean_swarm_min_sep"],
            "mean_swarm_uav_collision_rate": ov["mean_swarm_uav_collision_rate"],
            "mean_collision_rate": ov["mean_collision_rate"],
            "mean_inference_ms": ov["mean_inference_ms_per_step"],
            "transferred_layers": transferred_layers,
            "e8_success_rate": rep["scenarios"]["E8_Swarm_Tight_Crossing_Dropout"]["success_rate"],
        },
        notes=notes,
    )


def run_phase_a(root: Path, device: str) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("PHASE A: Baselines (00) + Single-UAV v1 PPO vs SAC vs TD3 (01)", flush=True)
    print("=" * 72, flush=True)
    t_phase = time.perf_counter()
    set_global_seeds(42)

    single_sc = list_scenarios(swarm=False)
    swarm_sc = list_scenarios(swarm=True)
    base_dir = root / "reports" / "baselines"
    vid_dir = root / "reports" / "videos"
    v1_dir = root / "reports" / "single_v1"
    for d in (base_dir, vid_dir, v1_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1) Baselines (Notebook 00)
    print("[A1] Evaluating Single & Swarm Baselines...", flush=True)
    rep_s_rnd = evaluate_single_policy(RandomSinglePolicy(seed=42), single_sc, n_episodes=15, base_seed=10000)
    save_stress_report(rep_s_rnd, base_dir / "single_random")
    rep_s_pd = evaluate_single_policy(PDControllerSinglePolicy(), single_sc, n_episodes=15, base_seed=10000)
    save_stress_report(rep_s_pd, base_dir / "single_pd")

    rep_w_rnd = evaluate_swarm_policy(RandomSwarmPolicy(seed=42), swarm_sc, n_episodes=10, base_seed=20000)
    save_stress_report(rep_w_rnd, base_dir / "swarm_random")
    rep_w_heur = evaluate_swarm_policy(HeuristicSwarmPolicy(), swarm_sc, n_episodes=10, base_seed=20000)
    save_stress_report(rep_w_heur, base_dir / "swarm_heuristic")

    plot_stress_heatmap(
        {"Random (Tek IHA)": rep_s_rnd, "PD + LiDAR APF": rep_s_pd},
        metric="success_rate",
        out_path=base_dir / "single_baselines_heatmap.png",
        title="Tek IHA Referanslari — E1..E7 Basari Orani Isi Haritasi",
    )
    plot_stress_heatmap(
        {"Random (Suru)": rep_w_rnd, "Heuristic (Suru)": rep_w_heur},
        metric="success_rate",
        out_path=base_dir / "swarm_baselines_heatmap.png",
        title="4-IHA Suru Referanslari — E1..E8 Basari Orani Isi Haritasi",
    )
    plot_swarm_metrics(
        {"Random (Suru)": rep_w_rnd, "Heuristic (Suru)": rep_w_heur},
        out_path=base_dir / "swarm_baselines_dashboard.png",
        title="4-IHA Suru Referanslari — Kaplama, Carpisma ve Ayrim Panosu",
    )

    for sc_name, pol, out_name, ttl, is_sw, sd in [
        ("E1_Calm_Standard", PDControllerSinglePolicy(), "pd_E1.mp4", "PD + APF Referansi — E1_Calm_Standard", False, 10000),
        ("E2_Strong_Crosswind_Gust", PDControllerSinglePolicy(), "pd_E2_wind.mp4", "PD + APF Referansi — E2_Strong_Crosswind_Gust", False, 11000),
        ("E1_Calm_Standard", HeuristicSwarmPolicy(), "heuristic_swarm_E1.mp4", "Heuristic 4-IHA Suru — E1_Calm_Standard", True, 20000),
    ]:
        env = SwarmUAVEnv(sc_name, n_agents=4) if is_sw else SingleUAVEnv(sc_name)
        record_episode_video(env, pol, vid_dir / out_name, seed=sd, max_steps=env.base_scenario.max_steps, fps=15, frame_skip=2, title=ttl, is_swarm=is_sw)
        env.close()

    print(
        f"[A1 DONE] Single PD Gen={rep_s_pd['overall']['generalization_score']:.2f} | "
        f"Swarm Heuristic Gen={rep_w_heur['overall']['generalization_score']:.2f}",
        flush=True,
    )

    # 2) v1 PPO, SAC, TD3 on E1_Calm_Standard (Notebook 01)
    v1_specs = [
        ("v1 PPO", "single_v1_ppo.yaml", 245_760, PPOConfig, train_ppo),
        ("v1 SAC", "single_v1_sac.yaml", 80_000, SACConfig, train_sac),
        ("v1 TD3", "single_v1_td3.yaml", 80_000, TD3Config, train_td3),
    ]
    v1_reports: dict[str, Any] = {"PD Kontrolcu": rep_s_pd}
    v1_trackers: dict[str, ExperimentTracker] = {}

    for label, yname, steps, cfg_cls, train_fn in v1_specs:
        y = load_yaml_cfg(root, yname)
        rcfg = RewardConfig.from_dict(y["reward_config"])
        ad = dict(y["algo_config"])
        ad["total_timesteps"] = steps
        ad["device"] = device
        if cfg_cls is PPOConfig:
            ad["eval_freq"] = max(8192, steps // 8)
            ad["checkpoint_freq"] = max(16384, steps // 4)
        else:
            ad["learning_starts"] = min(int(ad.get("learning_starts", 5000)), 4000)
            ad["eval_freq"] = max(5000, steps // 8)
            ad["checkpoint_freq"] = max(10000, steps // 4)

        full_cfg = {"experiment": y["experiment"], "env": y["env"], "algo_config": ad, "reward_config": rcfg.to_dict()}
        trk, res_ckpt, done = open_or_resume(
            root, y["experiment"]["algo"], y["experiment"]["tag"], full_cfg, steps,
            parent_exp=y["experiment"].get("parent_exp"), seed=int(y["experiment"].get("seed", 42)),
        )
        v1_trackers[label] = trk
        if not done:
            t0 = time.perf_counter()
            ad["resume_from"] = res_ckpt
            res = train_fn(cfg_cls.from_dict(ad), scenario=y["env"]["scenario"], reward_config=rcfg, exp_tracker=trk)
            print(f"[{label}] trained in {time.perf_counter()-t0:.1f}s | best_eval_rew={res['best_eval_reward']:.1f}", flush=True)

        pol = load_policy(best_ckpt(trk), device="cpu")
        rep = evaluate_single_policy(pol, single_sc, n_episodes=15, base_seed=10000, reward_config=rcfg)
        save_stress_report(rep, trk.eval_dir)
        finalize_single(trk, rep, f"Phase A v1 baseline ({label}) E1..E7 stres testi.")
        v1_reports[label] = rep
        ov = rep["overall"]
        e1s = rep["scenarios"]["E1_Calm_Standard"]["success_rate"] * 100
        print(
            f"[{label} EVAL] Gen={ov['generalization_score']:.2f} | E1={e1s:.1f}% | "
            f"MeanSuc={ov['mean_success_rate']*100:.1f}% | Coll={ov['mean_collision_rate']*100:.1f}%",
            flush=True,
        )

    plot_learning_curves(
        [v1_trackers["v1 PPO"].exp_dir, v1_trackers["v1 SAC"].exp_dir, v1_trackers["v1 TD3"].exp_dir],
        ["v1 PPO", "v1 SAC", "v1 TD3"],
        v1_dir / "v1_learning_curves.png",
        metric="eval_reward",
        title="Tek IHA v1 — PPO vs SAC vs TD3 Ogrenme Egrileri (E1 Eval Odulu)",
    )
    plot_stress_heatmap(v1_reports, metric="success_rate", out_path=v1_dir / "v1_stress_heatmap_success.png", title="Tek IHA v1 — E1..E7 Basari Orani Isi Haritasi")
    plot_stress_heatmap(v1_reports, metric="collision_rate", out_path=v1_dir / "v1_stress_heatmap_collision.png", title="Tek IHA v1 — E1..E7 Carpisma Orani Isi Haritasi")
    plot_iteration_progression(v1_reports, out_path=v1_dir / "v1_ci_comparison.png", title="Tek IHA v1 — PD vs PPO vs SAC vs TD3 (%95 Bootstrap GA)")

    rl_only = {k: v for k, v in v1_reports.items() if k != "PD Kontrolcu"}
    best_v1_name = max(rl_only, key=lambda k: rl_only[k]["overall"]["generalization_score"])
    best_v1_trk = v1_trackers[best_v1_name]
    best_v1_pol = load_policy(best_ckpt(best_v1_trk), device="cpu")
    best_v1_h = int(best_v1_pol.metadata.get("history_len", 1))

    for sc_name, pol, out_name, ttl, sd, hl in [
        ("E1_Calm_Standard", RandomSinglePolicy(seed=42), "v1_before_random_E1.mp4", "Egitim Oncesi (Random) — E1", 10000, 1),
        ("E1_Calm_Standard", best_v1_pol, "v1_best_E1.mp4", f"Egitim Sonrasi ({best_v1_name}) — E1", 10000, best_v1_h),
        ("E2_Strong_Crosswind_Gust", best_v1_pol, "v1_best_E2_wind.mp4", f"Stres Testi ({best_v1_name}) — E2 Ruzgar", 11000, best_v1_h),
    ]:
        env = SingleUAVEnv(sc_name, history_len=hl)
        info_v = record_episode_video(env, pol, vid_dir / out_name, seed=sd, max_steps=env.base_scenario.max_steps, fps=15, frame_skip=2, title=ttl, is_swarm=False)
        env.close()
        if out_name != "v1_before_random_E1.mp4":
            shutil.copy2(info_v["video_path"], best_v1_trk.videos_dir / Path(info_v["video_path"]).name)

    summary = {
        "phase": "A",
        "elapsed_sec": round(time.perf_counter() - t_phase, 1),
        "best_v1_model": best_v1_name,
        "best_v1_exp_id": best_v1_trk.exp_id,
        "overall_by_model": {k: v["overall"] for k, v in v1_reports.items()},
        "per_scenario_success": {
            k: {sc: round(v["scenarios"][sc]["success_rate"], 4) for sc in single_sc}
            for k, v in v1_reports.items()
        },
        "best_v1_recommendations": rl_only[best_v1_name]["recommendations"],
    }
    (v1_dir / "v1_comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PHASE A COMPLETE in {summary['elapsed_sec']}s] Best v1={best_v1_name}", flush=True)
    return summary


def run_phase_b(root: Path, device: str) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("PHASE B: Single-UAV Iterative Improvement v2 -> v3 -> v4 Champion (02)", flush=True)
    print("=" * 72, flush=True)
    t_phase = time.perf_counter()
    set_global_seeds(42)

    single_sc = list_scenarios(swarm=False)
    prog_dir = root / "reports" / "single_progression"
    vid_dir = root / "reports" / "videos"
    champ_dir = root / "champions"
    for d in (prog_dir, vid_dir, champ_dir):
        d.mkdir(parents=True, exist_ok=True)

    prog_reports: dict[str, Any] = {}
    lc_dirs: list[Path] = []
    lc_labels: list[str] = []

    pd_json = root / "reports" / "baselines" / "single_pd" / "eval_report.json"
    if pd_json.is_file():
        prog_reports["PD Kontrolcu"] = json.loads(pd_json.read_text(encoding="utf-8"))

    v1_ppo_id = find_latest_exp(root, tag="single_v1_ppo", algo="ppo")
    if v1_ppo_id:
        p = root / "experiments" / v1_ppo_id / "eval_suite" / "eval_report.json"
        if p.is_file():
            prog_reports["v1 PPO"] = json.loads(p.read_text(encoding="utf-8"))
            lc_dirs.append(root / "experiments" / v1_ppo_id)
            lc_labels.append("v1 PPO (MLP)")

    iters = [
        ("v2 Curriculum+ResLN", "single_v2_curriculum.yaml", 524_288, 15, v1_ppo_id, "Tek IHA v2: Curriculum + Res-LN MLP + history_len=2."),
        ("v3 DR+GRU-PPO", "single_v3_dr_gru.yaml", 786_432, 15, None, "Tek IHA v3: Genisletilmis Full-Spectrum DR + GRU-PPO + Curriculum."),
        ("v4 Sampiyon GRU-PPO", "single_v4_champion.yaml", 1_179_648, 20, None, "Tek IHA v4: Genis GRU-PPO (384/192) + Tam DR + Curriculum (1.18M adim)."),
        ("v5 Sampiyon RetNorm-PPO", "single_v5_champion.yaml", 1_474_560, 20, None, "Tek IHA v5 Sampiyon: RetNorm + bagimsiz gradyan kirpma + history_len=4 Res-LN MLP + Tam DR (1.47M adim)."),
    ]
    prev_exp = v1_ppo_id
    candidates: list[tuple[str, str, Path, dict[str, Any]]] = []
    if v1_ppo_id and "v1 PPO" in prog_reports:
        v1_ck = root / "experiments" / v1_ppo_id / "checkpoints" / "best.pt"
        if v1_ck.is_file():
            candidates.append(("v1 PPO", v1_ppo_id, v1_ck, prog_reports["v1 PPO"]))

    for label, yname, steps, eval_eps, explicit_parent, note in iters:
        y = load_yaml_cfg(root, yname)
        rcfg = RewardConfig.from_dict(y["reward_config"])
        ad = dict(y["algo_config"])
        ad["total_timesteps"] = steps
        ad["device"] = device
        ad["eval_freq"] = max(12288, steps // 10)
        ad["checkpoint_freq"] = max(24576, steps // 4)
        parent = explicit_parent or prev_exp

        full_cfg = {"experiment": {**y["experiment"], "parent_exp": parent}, "env": y["env"], "algo_config": ad, "reward_config": rcfg.to_dict()}
        trk, res_ckpt, done = open_or_resume(
            root, y["experiment"]["algo"], y["experiment"]["tag"], full_cfg, steps,
            parent_exp=parent, seed=int(y["experiment"].get("seed", 42)),
        )
        if not done:
            t0 = time.perf_counter()
            ad["resume_from"] = res_ckpt
            res = train_ppo(PPOConfig.from_dict(ad), scenario=y["env"]["scenario"], reward_config=rcfg, exp_tracker=trk)
            print(f"[{label}] trained in {time.perf_counter()-t0:.1f}s | best_eval_rew={res['best_eval_reward']:.1f}", flush=True)

        best_path = best_ckpt(trk)
        selected_ckpt = best_path
        cached_eval = trk.eval_dir / "eval_report.json"
        if done and cached_eval.is_file():
            rep = json.loads(cached_eval.read_text(encoding="utf-8"))
        else:
            latest_path = trk.checkpoints_dir / "latest.pt"
            pol = load_policy(best_path, device="cpu")
            rep = evaluate_single_policy(pol, single_sc, n_episodes=eval_eps, base_seed=10000, reward_config=rcfg)
            # Also evaluate latest.pt for DR/curriculum runs (late checkpoints see lvl=1.0 full DR)
            if latest_path.is_file() and latest_path.resolve() != best_path.resolve():
                pol_lat = load_policy(latest_path, device="cpu")
                rep_lat = evaluate_single_policy(pol_lat, single_sc, n_episodes=eval_eps, base_seed=10000, reward_config=rcfg)
                if rep_lat["overall"]["generalization_score"] > rep["overall"]["generalization_score"]:
                    print(
                        f"[{label}] latest.pt generalizes better ({rep_lat['overall']['generalization_score']:.2f} > "
                        f"{rep['overall']['generalization_score']:.2f}); promoting to best.pt",
                        flush=True,
                    )
                    shutil.copy2(latest_path, trk.checkpoints_dir / "best.pt")
                    rep = rep_lat
                    selected_ckpt = trk.checkpoints_dir / "best.pt"
            save_stress_report(rep, trk.eval_dir)
            finalize_single(trk, rep, note)

        prog_reports[label] = rep
        lc_dirs.append(trk.exp_dir)
        lc_labels.append(label)
        candidates.append((label, trk.exp_id, selected_ckpt, rep))
        prev_exp = trk.exp_id

        ov = rep["overall"]
        per_sc = " | ".join(f"{sc.split('_')[0]}={rep['scenarios'][sc]['success_rate']*100:.0f}%" for sc in single_sc)
        print(f"[{label} EVAL] Gen={ov['generalization_score']:.2f} | MeanSuc={ov['mean_success_rate']*100:.1f}% | {per_sc}", flush=True)

    plot_iteration_progression(prog_reports, prog_dir / "single_v1_to_v5_progression.png", title="Tek IHA Iteratif Gelisim (PD -> v1 -> v2 -> v3 -> v4 -> v5) — %95 GA")
    plot_stress_heatmap(prog_reports, metric="success_rate", out_path=prog_dir / "single_v1_to_v5_heatmap_success.png", title="Tek IHA Gelisim Isi Haritasi — E1..E7 Basari Orani (%)")
    plot_stress_heatmap(prog_reports, metric="collision_rate", out_path=prog_dir / "single_v1_to_v5_heatmap_collision.png", title="Tek IHA Gelisim Isi Haritasi — E1..E7 Carpisma Orani (%)")
    plot_learning_curves(lc_dirs, lc_labels, prog_dir / "single_v1_to_v5_learning_curves.png", metric="eval_reward", title="Tek IHA v1 -> v5 Egitim Ogrenme Egrileri (Eval Odulu)")

    win_label, win_exp_id, win_ckpt, win_rep = max(candidates, key=lambda x: float(x[3]["overall"]["generalization_score"]))
    champ_pt = champ_dir / "single_uav_champion.pt"
    champ_card_path = champ_dir / "single_uav_champion_card.json"
    shutil.copy2(win_ckpt, champ_pt)
    champ_pol = load_policy(champ_pt, device="cpu")
    champ_h = int(champ_pol.metadata.get("history_len", 1))

    card = {
        "role": "single_uav_champion",
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "version_label": win_label,
        "exp_id": win_exp_id,
        "algo": champ_pol.algo,
        "arch": champ_pol.metadata.get("arch"),
        "is_recurrent": champ_pol.is_recurrent,
        "history_len": champ_h,
        "obs_dim": champ_pol.obs_dim,
        "act_dim": champ_pol.act_dim,
        "global_step": champ_pol.metadata.get("global_step"),
        "source_checkpoint": str(win_ckpt),
        "champion_checkpoint": str(champ_pt),
        "overall": win_rep["overall"],
        "per_scenario_success_rate": {sc: round(float(win_rep["scenarios"][sc]["success_rate"]), 4) for sc in single_sc},
        "recommendations": win_rep["recommendations"],
    }
    champ_card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for sc_name, fname, sd, ttl in [
        ("E1_Calm_Standard", "champion_E1_calm.mp4", 10000, f"Tek IHA Sampiyon ({win_label}) — E1 Sakin Standart"),
        ("E2_Strong_Crosswind_Gust", "champion_E2_wind.mp4", 11000, f"Tek IHA Sampiyon ({win_label}) — E2 Guclu Yan Ruzgar & Saganak"),
        ("E3_Dense_Moving_Obstacles", "champion_E3_obstacles.mp4", 12000, f"Tek IHA Sampiyon ({win_label}) — E3 Yogun Hareketli Engeller"),
        ("E5_Noisy_Delayed_Sensors", "champion_E5_noisy_delay.mp4", 14000, f"Tek IHA Sampiyon ({win_label}) — E5 Gurultulu & Gecikmeli Sensor"),
        ("E6_Unseen_Canyon_Corridor", "champion_E6_canyon.mp4", 15000, f"Tek IHA Sampiyon ({win_label}) — E6 Gorulmemis Kanyon Koridoru"),
        ("E7_Actuator_Fault_Drag", "champion_E7_fault.mp4", 16000, f"Tek IHA Sampiyon ({win_label}) — E7 %65 Aktuator Arizasi"),
    ]:
        env = SingleUAVEnv(sc_name, history_len=champ_h)
        record_episode_video(env, champ_pol, vid_dir / fname, seed=sd, max_steps=env.base_scenario.max_steps, fps=15, frame_skip=2, title=ttl, is_swarm=False)
        env.close()

    summary = {
        "phase": "B",
        "elapsed_sec": round(time.perf_counter() - t_phase, 1),
        "champion_label": win_label,
        "champion_exp_id": win_exp_id,
        "champion_generalization_score": win_rep["overall"]["generalization_score"],
        "per_scenario_success": card["per_scenario_success_rate"],
    }
    print(f"[PHASE B COMPLETE in {summary['elapsed_sec']}s] Champion={win_label} ({win_exp_id}) Gen={summary['champion_generalization_score']:.2f}", flush=True)
    return summary


def run_phase_c(root: Path, device: str) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("PHASE C: 4-UAV Cooperative Swarm — IPPO vs MAPPO vs MAPPO+Transfer+DR+GRU (03)", flush=True)
    print("=" * 72, flush=True)
    t_phase = time.perf_counter()
    set_global_seeds(42)

    swarm_sc = list_scenarios(swarm=True)
    sw_dir = root / "reports" / "swarm_comparison"
    vid_dir = root / "reports" / "videos"
    champ_dir = root / "champions"
    for d in (sw_dir, vid_dir, champ_dir):
        d.mkdir(parents=True, exist_ok=True)

    swarm_reports: dict[str, Any] = {}
    heur_json = root / "reports" / "baselines" / "swarm_heuristic" / "eval_report.json"
    if heur_json.is_file():
        swarm_reports["Heuristic (Klasik)"] = json.loads(heur_json.read_text(encoding="utf-8"))

    single_champ = champ_dir / "single_uav_champion.pt"
    transfer_src = str(single_champ) if single_champ.is_file() else None
    print(f"[Phase C] Transfer source: {transfer_src}", flush=True)

    specs = [
        ("v1a IPPO (Yerel)", "swarm_v1_ippo.yaml", 180_224, 10, None, None, "4-IHA Suru v1a: Yerel kritikli IPPO + RetNorm (721k ajan-adim)."),
        ("v1b MAPPO (CTDE)", "swarm_v1_mappo.yaml", 180_224, 10, None, None, "4-IHA Suru v1b: Merkezi kritikli CTDE MAPPO + RetNorm (721k ajan-adim)."),
        ("v2 MAPPO+Transfer+DR+GRU", "swarm_v2_mappo_dr_transfer.yaml", 286_720, 15, transfer_src, "prev", "4-IHA Suru v2: GRU-MAPPO + Tek-IHA transfer + RetNorm + Genisletilmis DR + Curriculum (1.15M ajan-adim)."),
        ("v3 AS-MAPPO Sampiyon", "swarm_v3_as_mappo_champion.yaml", 409_600, 15, transfer_src, "prev", "4-IHA Suru v3 Sampiyon: AS-MAPPO [s_global, o_i] + havada kalma tuzagi giderimi + 400 guncelleme + v5 transfer + DR (1.64M ajan-adim)."),
    ]
    sw_trackers: dict[str, ExperimentTracker] = {}
    candidates: list[tuple[str, ExperimentTracker, dict[str, Any], int]] = []
    prev_id: str | None = None

    for label, yname, steps, eval_eps, tf_path, parent_mode, note in specs:
        y = load_yaml_cfg(root, yname)
        rcfg = RewardConfig.from_dict(y["reward_config"])
        ad = dict(y["algo_config"])
        ad["total_timesteps"] = steps
        ad["device"] = device
        ad["eval_freq"] = max(16384, steps // 8)
        ad["checkpoint_freq"] = max(32768, steps // 4)
        if ad.get("eval_scenarios"):
            ad["eval_episodes"] = min(int(ad.get("eval_episodes", 3)), 3)
        if tf_path is not None:
            ad["transfer_from"] = tf_path
        elif "transfer_from" in ad:
            ad["transfer_from"] = None
        parent = prev_id if parent_mode == "prev" else y["experiment"].get("parent_exp")

        full_cfg = {"experiment": {**y["experiment"], "parent_exp": parent}, "env": y["env"], "algo_config": ad, "reward_config": rcfg.to_dict()}
        trk, res_ckpt, done = open_or_resume(
            root, y["experiment"]["algo"], y["experiment"]["tag"], full_cfg, steps,
            parent_exp=parent, seed=int(y["experiment"].get("seed", 42)),
        )
        sw_trackers[label] = trk
        transferred = 0
        if not done:
            t0 = time.perf_counter()
            ad["resume_from"] = res_ckpt
            res = train_mappo(MAPPOConfig.from_dict(ad), scenario=y["env"]["scenario"], reward_config=rcfg, exp_tracker=trk)
            transferred = int(res.get("transferred_layers", 0))
            print(
                f"[{label}] trained in {time.perf_counter()-t0:.1f}s | transferred={transferred} | "
                f"best_eval_rew={res['best_eval_reward']:.1f} | cov={res['final_eval_coverage']*100:.1f}%",
                flush=True,
            )

        cached_eval = trk.eval_dir / "eval_report.json"
        if done and cached_eval.is_file():
            rep = json.loads(cached_eval.read_text(encoding="utf-8"))
        else:
            best_path = best_ckpt(trk)
            latest_path = trk.checkpoints_dir / "latest.pt"
            pol = load_policy(best_path, device="cpu")
            rep = evaluate_swarm_policy(pol, swarm_sc, n_episodes=eval_eps, base_seed=20000, reward_config=rcfg)
            if latest_path.is_file() and latest_path.resolve() != best_path.resolve():
                pol_lat = load_policy(latest_path, device="cpu")
                rep_lat = evaluate_swarm_policy(pol_lat, swarm_sc, n_episodes=eval_eps, base_seed=20000, reward_config=rcfg)
                if rep_lat["overall"]["generalization_score"] > rep["overall"]["generalization_score"]:
                    print(
                        f"[{label}] latest.pt generalizes better ({rep_lat['overall']['generalization_score']:.2f} > "
                        f"{rep['overall']['generalization_score']:.2f}); promoting to best.pt",
                        flush=True,
                    )
                    shutil.copy2(latest_path, trk.checkpoints_dir / "best.pt")
                    rep = rep_lat
            save_stress_report(rep, trk.eval_dir)
            finalize_swarm(trk, rep, note, transferred_layers=transferred)
        swarm_reports[label] = rep
        candidates.append((label, trk, rep, transferred))
        prev_id = trk.exp_id

        ov = rep["overall"]
        e8s = rep["scenarios"]["E8_Swarm_Tight_Crossing_Dropout"]["success_rate"] * 100
        print(
            f"[{label} EVAL] Gen={ov['generalization_score']:.2f} | MeanSuc={ov['mean_success_rate']*100:.1f}% | "
            f"Cov={ov['mean_swarm_coverage']*100:.1f}% | MinSep={ov['mean_swarm_min_sep']:.2f}m | "
            f"UAVColl={ov['mean_swarm_uav_collision_rate']*100:.1f}% | E8={e8s:.1f}%",
            flush=True,
        )

    plot_swarm_metrics(swarm_reports, sw_dir / "swarm_4panel_dashboard.png", title="4-IHA Suru Karsilastirmasi — Heuristic vs IPPO vs MAPPO vs MAPPO+DR+Transfer")
    plot_stress_heatmap(swarm_reports, metric="success_rate", out_path=sw_dir / "swarm_heatmap_success.png", title="4-IHA Suru — E1..E8 Gorev Basari Orani Isi Haritasi (%)")
    plot_stress_heatmap(swarm_reports, metric="swarm_uav_collision_rate", out_path=sw_dir / "swarm_heatmap_uav_collision.png", title="4-IHA Suru — E1..E8 IHA-IHA Carpisma Orani (%)")
    plot_learning_curves(
        [sw_trackers[k].exp_dir for k in sw_trackers],
        list(sw_trackers.keys()),
        sw_dir / "swarm_learning_curves.png",
        metric="eval_reward",
        title="4-IHA Suru Egitim Ogrenme Egrileri (Eval Odulu)",
    )

    win_label, win_trk, win_rep, win_tf = max(candidates, key=lambda x: float(x[2]["overall"]["generalization_score"]))
    sw_champ_pt = champ_dir / "swarm_uav_champion.pt"
    sw_champ_card = champ_dir / "swarm_uav_champion_card.json"
    shutil.copy2(best_ckpt(win_trk), sw_champ_pt)
    sw_pol = load_policy(sw_champ_pt, device="cpu")

    card = {
        "role": "swarm_uav_champion",
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "version_label": win_label,
        "exp_id": win_trk.exp_id,
        "algo": sw_pol.algo,
        "arch": sw_pol.metadata.get("arch"),
        "is_recurrent": sw_pol.is_recurrent,
        "is_swarm": sw_pol.is_swarm,
        "obs_dim": sw_pol.obs_dim,
        "act_dim": sw_pol.act_dim,
        "global_step": sw_pol.metadata.get("global_step"),
        "transferred_layers": win_tf,
        "source_checkpoint": str(best_ckpt(win_trk)),
        "champion_checkpoint": str(sw_champ_pt),
        "overall": win_rep["overall"],
        "per_scenario_success_rate": {sc: round(float(win_rep["scenarios"][sc]["success_rate"]), 4) for sc in swarm_sc},
        "recommendations": win_rep["recommendations"],
    }
    sw_champ_card.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for sc_name, fname, sd, ttl in [
        ("E1_Calm_Standard", "swarm_champion_E1.mp4", 20000, "4-IHA Suru Sampiyon — E1 Sakin Standart"),
        ("E3_Dense_Moving_Obstacles", "swarm_champion_E3_obstacles.mp4", 22000, "4-IHA Suru Sampiyon — E3 Yogun Hareketli Engeller"),
        ("E8_Swarm_Tight_Crossing_Dropout", "swarm_champion_E8_crossing.mp4", 27000, "4-IHA Suru Sampiyon — E8 Darbogaz & uav_0 Arizasi"),
    ]:
        env = SwarmUAVEnv(sc_name, n_agents=4)
        record_episode_video(env, sw_pol, vid_dir / fname, seed=sd, max_steps=env.base_scenario.max_steps, fps=15, frame_skip=2, title=ttl, is_swarm=True)
        env.close()

    summary = {
        "phase": "C",
        "elapsed_sec": round(time.perf_counter() - t_phase, 1),
        "swarm_champion_label": win_label,
        "swarm_champion_exp_id": win_trk.exp_id,
        "swarm_champion_generalization_score": win_rep["overall"]["generalization_score"],
        "per_scenario_success": card["per_scenario_success_rate"],
    }
    print(f"[PHASE C COMPLETE in {summary['elapsed_sec']}s] Swarm Champion={win_label} Gen={summary['swarm_champion_generalization_score']:.2f}", flush=True)
    return summary


def run_phase_d(root: Path) -> dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("PHASE D: Final Master Charts, Paired Bootstrap CI, Latency & Live Rollback (04)", flush=True)
    print("=" * 72, flush=True)
    t_phase = time.perf_counter()

    rep_dir = root / "reports"
    champ_dir = root / "champions"
    all_exps = rollback.list_experiments(root)

    exp_eval_by_tag: dict[str, tuple[str, dict[str, Any]]] = {}
    for e in all_exps:
        p = Path(e["path"]) / "eval_suite" / "eval_report.json"
        if p.is_file():
            exp_eval_by_tag[e["tag"]] = (e["exp_id"], json.loads(p.read_text(encoding="utf-8")))

    single_master: dict[str, dict[str, Any]] = {}
    pd_p = rep_dir / "baselines" / "single_pd" / "eval_report.json"
    if pd_p.is_file():
        single_master["PD Kontrolcu"] = json.loads(pd_p.read_text(encoding="utf-8"))
    for tag, lbl in [
        ("single_v1_ppo", "v1 PPO"),
        ("single_v1_sac", "v1 SAC"),
        ("single_v1_td3", "v1 TD3"),
        ("single_v2_curriculum", "v2 Curriculum+ResLN"),
        ("single_v3_dr_gru", "v3 DR+GRU-PPO"),
        ("single_v4_champion", "v4 Sampiyon GRU-PPO"),
        ("single_v5_champion", "v5 Sampiyon RetNorm-PPO"),
    ]:
        if tag in exp_eval_by_tag:
            single_master[lbl] = exp_eval_by_tag[tag][1]

    swarm_master: dict[str, dict[str, Any]] = {}
    hr_p = rep_dir / "baselines" / "swarm_heuristic" / "eval_report.json"
    if hr_p.is_file():
        swarm_master["Heuristic (Suru)"] = json.loads(hr_p.read_text(encoding="utf-8"))
    for tag, lbl in [
        ("swarm_v1_ippo", "v1a IPPO (Yerel)"),
        ("swarm_v1_mappo", "v1b MAPPO (CTDE)"),
        ("swarm_v2_mappo_dr_transfer", "v2 MAPPO+Transfer+DR+GRU"),
        ("swarm_v3_as_mappo_champion", "v3 AS-MAPPO Sampiyon"),
    ]:
        if tag in exp_eval_by_tag:
            swarm_master[lbl] = exp_eval_by_tag[tag][1]

    if single_master:
        plot_iteration_progression(single_master, rep_dir / "final_single_progression.png", title="UAV_RL_Lab Final — Tek IHA Modelleri Karsilastirmasi (E1..E7, %95 GA)")
    if swarm_master:
        plot_swarm_metrics(swarm_master, rep_dir / "final_swarm_comparison.png", title="UAV_RL_Lab Final — 4-IHA Suru Modelleri Karsilastirmasi (E1..E8)")

    # Latency vs Generalization chart
    pts = []
    for lbl, rep in single_master.items():
        ov = rep["overall"]
        pts.append((lbl, "Tek IHA", float(ov["mean_inference_ms_per_step"]), float(ov["generalization_score"])))
    for lbl, rep in swarm_master.items():
        ov = rep["overall"]
        pts.append((lbl, "4-IHA Suru", float(ov["mean_inference_ms_per_step"]), float(ov["generalization_score"])))

    if pts:
        fig, ax = plt.subplots(figsize=(10.0, 5.8), dpi=150, facecolor="#ffffff")
        for mode_name, color, marker in [("Tek IHA", "#2563eb", "o"), ("4-IHA Suru", "#16a34a", "D")]:
            sub = [p for p in pts if p[1] == mode_name]
            if not sub:
                continue
            ax.scatter([p[2] for p in sub], [p[3] for p in sub], s=115, color=color, marker=marker, alpha=0.9, edgecolors="#0f172a", linewidths=0.8, label=mode_name, zorder=5)
            for lbl, _, xv, yv in sub:
                ax.annotate(lbl, (xv, yv), textcoords="offset points", xytext=(7, 5), fontsize=8.5, fontweight="bold", color="#1e293b")
        ax.axvline(10.0, color="#f59e0b", linestyle="--", linewidth=1.3, label="100 Hz Gercek-Zaman Esigi (10 ms)")
        ax.set_ylim(0.0, 105.0)
        ax.set_xlim(left=0.0)
        ax.grid(True, linestyle="--", alpha=0.55, color="#cbd5e1")
        ax.set_xlabel("Ortalama Cikarim Gecikmesi (ms / adim, CPU)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Genelleme Skoru (0 - 100)", fontsize=10, fontweight="bold")
        ax.set_title("UAV_RL_Lab Final — Gercek Zamanli Cikarim Gecikmesi vs Genelleme Skoru", fontsize=12, fontweight="bold")
        ax.legend(frameon=True, loc="lower right")
        fig.tight_layout()
        fig.savefig(rep_dir / "final_latency_tradeoff.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Paired bootstrap statistical significance
    def paired_boot(rep_a: dict, rep_b: dict, name_a: str, name_b: str) -> dict[str, Any] | None:
        ea, eb = rep_a.get("episodes", {}), rep_b.get("episodes", {})
        s_diff, r_diff = [], []
        for sc in [s for s in ea if s in eb]:
            ma = {int(x["seed"]): x for x in ea[sc]}
            mb = {int(x["seed"]): x for x in eb[sc]}
            for sd in sorted(set(ma) & set(mb)):
                s_diff.append((1.0 if mb[sd]["success"] else 0.0) - (1.0 if ma[sd]["success"] else 0.0))
                r_diff.append(float(mb[sd]["total_reward"]) - float(ma[sd]["total_reward"]))
        if not s_diff:
            return None
        sm, sl, sh = bootstrap_ci(s_diff, n_boot=2000, alpha=0.05, seed=42)
        rm, rl, rh = bootstrap_ci(r_diff, n_boot=2000, alpha=0.05, seed=43)
        return {
            "comparison": f"{name_b} vs {name_a}",
            "n_paired_episodes": len(s_diff),
            "success_diff": [round(sm, 4), round(sl, 4), round(sh, 4)],
            "success_sig_gt0": bool(sl > 0.0),
            "reward_diff": [round(rm, 2), round(rl, 2), round(rh, 2)],
            "reward_sig_gt0": bool(rl > 0.0),
        }

    paired_tests = []
    sc_card_p = champ_dir / "single_uav_champion_card.json"
    sc_key = None
    if sc_card_p.is_file():
        lbl_c = json.loads(sc_card_p.read_text(encoding="utf-8")).get("version_label")
        if lbl_c in single_master:
            sc_key = lbl_c
    if sc_key is None:
        sc_key = next(
            (k for k in ("v5 Sampiyon RetNorm-PPO", "v4 Sampiyon GRU-PPO", "v3 DR+GRU-PPO", "v2 Curriculum+ResLN") if k in single_master),
            None,
        )
    if sc_key:
        for bk in ("PD Kontrolcu", "v1 PPO"):
            if bk in single_master and bk != sc_key:
                r = paired_boot(single_master[bk], single_master[sc_key], bk, sc_key)
                if r:
                    paired_tests.append(r)
    sw_card_p = champ_dir / "swarm_uav_champion_card.json"
    sw_key = None
    if sw_card_p.is_file():
        lbl_sw = json.loads(sw_card_p.read_text(encoding="utf-8")).get("version_label")
        if lbl_sw in swarm_master:
            sw_key = lbl_sw
    if sw_key is None:
        sw_key = next((k for k in ("v3 AS-MAPPO Sampiyon", "v2 MAPPO+Transfer+DR+GRU", "v1b MAPPO (CTDE)") if k in swarm_master), None)
    if sw_key:
        for bk in ("Heuristic (Suru)", "v1a IPPO (Yerel)"):
            if bk in swarm_master and bk != sw_key:
                r = paired_boot(swarm_master[bk], swarm_master[sw_key], bk, sw_key)
                if r:
                    paired_tests.append(r)

    # Live bit-exact rollback verification
    rb_summary: dict[str, Any] = {}
    if all_exps:
        exp_old = next((e for e in all_exps if e["tag"] == "single_v1_ppo" and e["checkpoints"]), all_exps[0])
        exp_new = next((e for e in reversed(all_exps) if e["exp_id"] != exp_old["exp_id"]), exp_old)
        diff_res = rollback.diff_experiments(root, exp_old["exp_id"], exp_new["exp_id"]) if exp_old["exp_id"] != exp_new["exp_id"] else {}
        ckpt_choice = "best.pt" if "best.pt" in exp_old["checkpoints"] else exp_old["checkpoints"][0]
        rb_target = rep_dir / "rollback_demo_restore" / exp_old["exp_id"]
        if rb_target.exists():
            shutil.rmtree(rb_target)
        rb_info = rollback.restore_experiment(root, exp_old["exp_id"], rb_target, checkpoint=ckpt_choice)
        pol_a = load_policy(Path(exp_old["path"]) / "checkpoints" / ckpt_choice, device="cpu")
        pol_b = load_policy(Path(rb_info["checkpoint_path"]), device="cpu")
        hl = int(pol_a.metadata.get("history_len", 1))
        ea = SingleUAVEnv("E1_Calm_Standard", history_len=hl)
        eb = SingleUAVEnv("E1_Calm_Standard", history_len=hl)
        oa, _ = ea.reset(seed=12345)
        ob, _ = eb.reset(seed=12345)
        pol_a.reset_state(1)
        pol_b.reset_state(1)
        max_diff = 0.0
        for _ in range(30):
            aa = pol_a.act(oa, deterministic=True)
            ab = pol_b.act(ob, deterministic=True)
            max_diff = max(max_diff, float(np.max(np.abs(aa - ab))))
            oa, _, ta, tra, _ = ea.step(aa)
            ob, _, tb, trb, _ = eb.step(ab)
            if ta or tra or tb or trb:
                break
        ea.close()
        eb.close()
        assert rb_info["verified"] and max_diff == 0.0, f"Rollback verify failed: {rb_info['verified']}, {max_diff}"
        rb_summary = {
            "restored_exp_id": exp_old["exp_id"],
            "compared_to_exp_id": exp_new["exp_id"],
            "config_diff_keys": len(diff_res.get("config_diff", {})),
            "verified_sha256": rb_info["verified"],
            "restored_file_count": rb_info["restored_file_count"],
            "bit_exact_max_abs_diff": max_diff,
        }

    final_summary = {
        "phase": "D",
        "elapsed_sec": round(time.perf_counter() - t_phase, 1),
        "total_experiments": len(all_exps),
        "paired_bootstrap_tests": paired_tests,
        "rollback_verification": rb_summary,
    }
    (rep_dir / "final_pipeline_summary.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[PHASE D COMPLETE in {final_summary['elapsed_sec']}s] Rollback bit_exact_max_abs_diff={rb_summary.get('bit_exact_max_abs_diff')}", flush=True)
    return final_summary


def package_results(root: Path, out_tar: Path) -> Path:
    with tarfile.open(out_tar, "w:gz") as tf:
        for sub in ("experiments", "champions", "reports", "registry"):
            p = root / sub
            if p.exists():
                tf.add(p, arcname=sub)
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"[ARCHIVE READY] {out_tar} ({size_mb:.2f} MB)", flush=True)
    return out_tar


def main() -> None:
    parser = argparse.ArgumentParser(description="UAV_RL_Lab Colab Pro+ A100 Pipeline Driver")
    parser.add_argument("--phase", choices=["A", "B", "C", "D", "all"], default="all")
    parser.add_argument("--archive", type=str, default="", help="Optional output .tar.gz path")
    args = parser.parse_args()

    device, gpu_name = detect_device()
    print(f"=== UAV_RL_Lab A100 Runner | Device: {device} ({gpu_name}) | Phase: {args.phase} ===", flush=True)

    results: dict[str, Any] = {"device": device, "gpu_name": gpu_name}
    if args.phase in ("A", "all"):
        results["A"] = run_phase_a(PROJECT_ROOT, device)
    if args.phase in ("B", "all"):
        results["B"] = run_phase_b(PROJECT_ROOT, device)
    if args.phase in ("C", "all"):
        results["C"] = run_phase_c(PROJECT_ROOT, device)
    if args.phase in ("D", "all"):
        results["D"] = run_phase_d(PROJECT_ROOT)

    if args.archive:
        package_results(PROJECT_ROOT, Path(args.archive))

    print("\n=== PIPELINE SUMMARY JSON ===", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
