"""Tek İHA ve 4 İHA Sürü politikaları için sistematik stres testi ve teşhis paketi.

Bu modül tüm senaryolarda politikaları sabit tohumlarla değerlendirir, %95 bootstrap
güven aralıkları (CI) hesaplar, baskın hata modlarını Türkçe teşhis eder ve RL
iyileştirme önerileri (recommendations) üretir.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from uav_rl_lab.types import EvalEpisodeResult, RewardConfig, ScenarioEvalSummary
from uav_rl_lab.utils.experiment import _atomic_write_json

# Genelleme skoru için senaryo zorluk ağırlıkları (OOD ve zorlu senaryolar daha yüksek ağırlıklı)
SCENARIO_WEIGHTS: dict[str, float] = {
    "E1_Calm_Standard": 1.0,
    "E2_Strong_Crosswind_Gust": 1.2,
    "E3_Dense_Moving_Obstacles": 1.3,
    "E4_Evasive_Target": 1.2,
    "E5_Noisy_Delayed_Sensors": 1.3,
    "E6_Unseen_Canyon_Corridor": 1.4,
    "E7_Actuator_Fault_Drag": 1.4,
    "E8_Swarm_Tight_Crossing_Dropout": 1.5,
}


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Verilen örneklem için (ortalama, alt_ci, üst_ci) bootstrap güven aralığı döndürür."""
    cleaned: list[float] = []
    for v in values:
        if v is None:
            continue
        fv = float(v)
        if math.isfinite(fv):
            cleaned.append(fv)

    if not cleaned:
        return (float("nan"), float("nan"), float("nan"))

    arr = np.asarray(cleaned, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if arr.size == 1 or n_boot <= 0:
        return (mean_val, mean_val, mean_val)

    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_means = np.mean(arr[indices], axis=1)
    low_pct = 100.0 * (float(alpha) / 2.0)
    high_pct = 100.0 * (1.0 - float(alpha) / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_pct, high_pct])
    return (mean_val, float(ci_low), float(ci_high))


def _safe_nanmean(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(finite)) if finite else float("nan")


def _safe_reset_policy(policy: Any, n_envs: int | None = None) -> None:
    reset_fn = getattr(policy, "reset_state", None)
    if reset_fn is None:
        return
    if n_envs is not None:
        try:
            reset_fn(n_envs)
            return
        except TypeError:
            pass
    reset_fn()


def diagnose_failure_mode(episodes: list[EvalEpisodeResult]) -> str:
    """Bölüm sonuçlarından baskın hata modunu anlaşılır Türkçe etiketle teşhis eder."""
    if not episodes:
        return "Değerlendirme Verisi Yok"

    n = float(len(episodes))
    success_rate = sum(1 for e in episodes if e.success) / n
    uav_col_rate = sum(1 for e in episodes if e.swarm_uav_collisions > 0) / n
    col_rate = sum(1 for e in episodes if e.collided) / n
    nfz_rate = sum(1 for e in episodes if e.nfz_violated) / n
    oob_rate = sum(1 for e in episodes if e.out_of_bounds) / n

    if (
        success_rate >= 0.85
        and col_rate < 0.10
        and nfz_rate < 0.10
        and oob_rate < 0.10
        and uav_col_rate < 0.05
    ):
        return "Yüksek Başarı (Kritik Hata Yok)"

    # Öncelik sıralı kritik güvenlik ihlali adayları
    candidates: list[tuple[float, int, str]] = [
        (uav_col_rate, 4, "İHA-İHA Çarpışması"),
        (col_rate, 3, "Engel/Zemin Çarpışması"),
        (nfz_rate, 2, "Yasak Bölge (NFZ) İhlali"),
        (oob_rate, 1, "Arena Dışına Çıkma"),
    ]
    top_rate, _, top_label = max(candidates, key=lambda item: (item[0], item[1]))
    non_crash_fail_rate = max(0.0, (1.0 - success_rate) - max(col_rate, uav_col_rate, nfz_rate, oob_rate))

    if top_rate >= 0.15 or (top_rate > 0.0 and top_rate >= non_crash_fail_rate):
        return top_label
    if success_rate < 0.85:
        return "Hedef Takip/İniş Yetersizliği"
    return "Yüksek Başarı (Kritik Hata Yok)"


def _generate_recommendations(
    summaries: list[ScenarioEvalSummary],
    is_swarm: bool = False,
) -> list[str]:
    """Stres testi özetlerine dayanarak uygulanabilir Türkçe RL iyileştirme önerileri üretir."""
    recs: list[str] = []
    if not summaries:
        return ["Değerlendirilecek senaryo bulunamadı."]

    by_name = {s.scenario: s for s in summaries}
    mean_col = float(np.mean([s.collision_rate for s in summaries]))
    mean_nfz = float(np.mean([s.nfz_rate for s in summaries]))
    mean_oob = float(np.mean([s.oob_rate for s in summaries]))
    mean_jerk = float(np.mean([s.jerk_mean for s in summaries]))
    mean_track = float(np.mean([s.track_ratio for s in summaries]))
    mean_success = float(np.mean([s.success_rate for s in summaries]))

    # Rüzgar & sağanak dayanıklılığı
    e2 = by_name.get("E2_Strong_Crosswind_Gust")
    if e2 is not None and (e2.success_rate < 0.70 or e2.collision_rate > 0.25):
        recs.append(
            "Rüzgar/Sağanak Zayıflığı (E2): Eğitimde Domain Randomization (rüzgar ve sürüklenme "
            "aralıkları) etkinleştirin ve rüzgar kestirimi için GRU bellek katmanı veya gözlem "
            "geçmişi (history_len>=4) kullanın."
        )

    # Yoğun / hareketli engel & kanyon çarpışması
    e3 = by_name.get("E3_Dense_Moving_Obstacles")
    e6 = by_name.get("E6_Unseen_Canyon_Corridor")
    if (
        mean_col > 0.20
        or (e3 is not None and e3.collision_rate > 0.25)
        or (e6 is not None and e6.collision_rate > 0.25)
    ):
        recs.append(
            "Yüksek Engel/Zemin Çarpışma Oranı: `near_obstacle_penalty` ve `collision_penalty` "
            "ağırlıklarını artırın, kademeli müfredat öğrenmesi (Curriculum Learning) uygulayın "
            "ve LiDAR algısını güçlendirmek için LayerNorm/Residual veya GRU mimarisi kullanın."
        )

    # Kaçınan hedef & düşük takip oranı
    e4 = by_name.get("E4_Evasive_Target")
    if (e4 is not None and e4.success_rate < 0.65) or mean_track < 0.45:
        recs.append(
            "Hedef Takip Yetersizliği: `progress_weight` ve `target_track_bonus` ağırlıklarını "
            "artırın; dinamik hedefler için daha yüksek hız yanıtı ve uzun eğitim adımı kullanın."
        )

    # Gürültülü & gecikmeli sensörler
    e5 = by_name.get("E5_Noisy_Delayed_Sensors")
    if e5 is not None and e5.success_rate < 0.65:
        recs.append(
            "Sensör Gürültüsü ve Gecikme Hassasiyeti (E5): Kısmi gözlemlenebilirlik (POMDP) "
            "koşullarına dayanım için `GRUActorCritic` veya `history_len=4` çerçeve yığınlama "
            "ekleyin ve eğitimde sensör gürültüsü DR uygulayın."
        )

    # Aktüatör arızası & sürüklenme
    e7 = by_name.get("E7_Actuator_Fault_Drag")
    if e7 is not None and e7.success_rate < 0.65:
        recs.append(
            "Aktüatör Güç Kaybı / Sürüklenme Zayıflığı (E7): Eğitimde `actuator_scale` ve "
            "`drag_coeff` parametrelerini Domain Randomization kapsamına alarak adaptif kontrol "
            "kazandırın."
        )

    # NFZ ihlali
    if mean_nfz > 0.15:
        recs.append(
            "Yasak Bölge (NFZ) İhlalleri: `nfz_penalty` cezasını yükseltin ve müfredatın erken "
            "aşamalarından itibaren NFZ sınırlarından kaçınma davranışını pekiştirin."
        )

    # Arena dışına çıkma
    if mean_oob > 0.10:
        recs.append(
            "Arena Dışına Çıkma (OOB): `out_of_bounds_penalty` ağırlığını artırın ve agresif "
            "politika keşif gürültüsünü/entropi katsayısını (`ent_coef`) zamanla azaltın."
        )

    # Kontrol sarsıntısı (jerk)
    if mean_jerk > 0.55:
        recs.append(
            "Yüksek Aksiyon Sarsıntısı (Jerk): Daha pürüzsüz ve enerji verimli uçuş yörüngeleri "
            "için `jerk_weight` ve `energy_weight` ceza katsayılarını kademeli olarak artırın."
        )

    # Tek İHA hassas iniş hatası
    if not is_swarm:
        landing_errs = [s.landing_error_mean for s in summaries if math.isfinite(s.landing_error_mean)]
        if landing_errs and float(np.mean(landing_errs)) > 2.5:
            recs.append(
                "Hassas İniş Hatası Yüksek: İniş fazı için `landing_progress_weight` ve "
                "`landing_success_bonus` değerlerini artırıp sert iniş cezasını (`hard_landing_penalty`) "
                "dengeleyin."
            )
    else:
        mean_uav_col = float(np.mean([s.swarm_uav_collision_rate for s in summaries]))
        min_seps = [s.swarm_min_sep_mean for s in summaries if math.isfinite(s.swarm_min_sep_mean)]
        mean_cov = _safe_nanmean([s.swarm_coverage_mean for s in summaries])

        if mean_uav_col > 0.10 or (min_seps and float(np.mean(min_seps)) < 3.0):
            recs.append(
                "Sürü Çarpışma / Yakınlaşma Riski: `swarm_separation_penalty` ve "
                "`swarm_collision_penalty` ağırlıklarını artırın; komşu koordinasyonu için "
                "merkezi kritikli MAPPO (`critic_type='centralized'`) kullanın."
            )
        if math.isfinite(mean_cov) and mean_cov < 0.60:
            recs.append(
                "Düşük Sürü Hedef Kaplama Oranı: `swarm_coverage_bonus` ve `swarm_all_covered_bonus` "
                "ödüllerini güçlendirin ve Tek-İHA Şampiyon modelinden transfer öğrenme (`transfer_from`) "
                "uygulayın."
            )
        e8 = by_name.get("E8_Swarm_Tight_Crossing_Dropout")
        if e8 is not None and e8.success_rate < 0.60:
            recs.append(
                "Darboğaz ve Ajan Arızası Zorluğu (E8): MAPPO eğitiminde `use_gru=True`, müfredat "
                "öğrenmesi ve Domain Randomization ile kısmi güç kaybına dayanıklılık kazandırın."
            )

    if not recs or (mean_success >= 0.85 and mean_col < 0.10 and mean_nfz < 0.10):
        recs.append(
            "Tüm stres senaryolarında yüksek genelleme başarımı ve güvenlik dengesi sağlandı; "
            "bu politika Şampiyon (Champion) adayı olarak değerlendirilebilir."
        )

    return recs


def _aggregate_scenario_summary(
    scenario_name: str,
    episodes: list[EvalEpisodeResult],
    infer_ms_per_step: float,
    seed: int,
) -> ScenarioEvalSummary:
    rewards = [e.total_reward for e in episodes]
    successes = [1.0 if e.success else 0.0 for e in episodes]

    rew_mean, rew_lo, rew_hi = bootstrap_ci(rewards, n_boot=1000, alpha=0.05, seed=seed)
    suc_mean, suc_lo, suc_hi = bootstrap_ci(successes, n_boot=1000, alpha=0.05, seed=seed + 1)

    n = max(1, len(episodes))
    collision_rate = sum(1 for e in episodes if e.collided) / n
    nfz_rate = sum(1 for e in episodes if e.nfz_violated) / n
    oob_rate = sum(1 for e in episodes if e.out_of_bounds) / n
    uav_col_rate = sum(1 for e in episodes if e.swarm_uav_collisions > 0) / n

    return ScenarioEvalSummary(
        scenario=scenario_name,
        n_episodes=len(episodes),
        reward_mean=rew_mean,
        reward_ci_low=rew_lo,
        reward_ci_high=rew_hi,
        success_rate=suc_mean,
        success_ci_low=suc_lo,
        success_ci_high=suc_hi,
        collision_rate=float(collision_rate),
        nfz_rate=float(nfz_rate),
        oob_rate=float(oob_rate),
        mean_target_dist=_safe_nanmean([e.mean_target_dist for e in episodes]),
        track_ratio=float(np.mean([e.track_ratio for e in episodes])) if episodes else 0.0,
        landing_error_mean=_safe_nanmean([e.landing_error for e in episodes]),
        energy_mean=float(np.mean([e.energy_used for e in episodes])) if episodes else 0.0,
        jerk_mean=float(np.mean([e.action_jerk for e in episodes])) if episodes else 0.0,
        swarm_coverage_mean=_safe_nanmean([e.swarm_coverage_ratio for e in episodes]),
        swarm_min_sep_mean=_safe_nanmean([e.swarm_min_sep for e in episodes]),
        swarm_uav_collision_rate=float(uav_col_rate),
        inference_ms_per_step=float(infer_ms_per_step),
        dominant_failure_mode=diagnose_failure_mode(episodes),
    )


def _compute_overall_metrics(
    summaries: list[ScenarioEvalSummary],
    is_swarm: bool = False,
) -> dict[str, Any]:
    if not summaries:
        return {"generalization_score": 0.0}

    weights = np.asarray(
        [SCENARIO_WEIGHTS.get(s.scenario, 1.0) for s in summaries],
        dtype=np.float64,
    )
    weights = weights / np.sum(weights)

    w_success = float(np.sum(weights * np.asarray([s.success_rate for s in summaries])))
    w_reward = float(np.sum(weights * np.asarray([s.reward_mean for s in summaries])))
    w_col = float(np.sum(weights * np.asarray([s.collision_rate for s in summaries])))
    w_nfz = float(np.sum(weights * np.asarray([s.nfz_rate for s in summaries])))
    w_oob = float(np.sum(weights * np.asarray([s.oob_rate for s in summaries])))

    if is_swarm:
        w_uav_col = float(np.sum(weights * np.asarray([s.swarm_uav_collision_rate for s in summaries])))
        cov_vals = np.asarray(
            [s.swarm_coverage_mean if math.isfinite(s.swarm_coverage_mean) else s.track_ratio for s in summaries],
            dtype=np.float64,
        )
        w_task = float(np.sum(weights * cov_vals))
        w_safety_violation = min(1.0, max(w_col, w_uav_col) + 0.5 * w_nfz + 0.5 * w_oob)
    else:
        w_uav_col = 0.0
        w_task = float(np.sum(weights * np.asarray([s.track_ratio for s in summaries])))
        w_safety_violation = min(1.0, w_col + 0.5 * w_nfz + 0.5 * w_oob)

    gen_score = 100.0 * (
        0.65 * w_success
        + 0.20 * float(np.clip(w_task, 0.0, 1.0))
        + 0.15 * max(0.0, 1.0 - w_safety_violation)
    )
    gen_score = float(np.clip(gen_score, 0.0, 100.0))

    overall: dict[str, Any] = {
        "generalization_score": gen_score,
        "weighted_success_rate": w_success,
        "mean_success_rate": float(np.mean([s.success_rate for s in summaries])),
        "weighted_reward": w_reward,
        "mean_reward": float(np.mean([s.reward_mean for s in summaries])),
        "mean_collision_rate": float(np.mean([s.collision_rate for s in summaries])),
        "mean_nfz_rate": float(np.mean([s.nfz_rate for s in summaries])),
        "mean_oob_rate": float(np.mean([s.oob_rate for s in summaries])),
        "mean_track_ratio": float(np.mean([s.track_ratio for s in summaries])),
        "mean_energy": float(np.mean([s.energy_mean for s in summaries])),
        "mean_jerk": float(np.mean([s.jerk_mean for s in summaries])),
        "mean_inference_ms_per_step": float(np.mean([s.inference_ms_per_step for s in summaries])),
    }
    if is_swarm:
        overall["mean_swarm_coverage"] = _safe_nanmean([s.swarm_coverage_mean for s in summaries])
        overall["mean_swarm_min_sep"] = _safe_nanmean([s.swarm_min_sep_mean for s in summaries])
        overall["mean_swarm_uav_collision_rate"] = float(
            np.mean([s.swarm_uav_collision_rate for s in summaries])
        )
    else:
        overall["mean_landing_error"] = _safe_nanmean([s.landing_error_mean for s in summaries])

    return overall


def _resolve_history_len(policy: Any, history_len: int | None) -> int:
    if history_len is not None:
        return max(1, int(history_len))
    meta = getattr(policy, "metadata", None)
    if isinstance(meta, dict) and meta.get("history_len") is not None:
        return max(1, int(meta["history_len"]))
    obs_dim = getattr(policy, "obs_dim", None)
    if isinstance(obs_dim, int) and obs_dim >= 50 and obs_dim % 50 == 0:
        return max(1, obs_dim // 50)
    return 1


def evaluate_single_policy(
    policy: Any,
    scenarios: list[str] | None = None,
    n_episodes: int = 10,
    base_seed: int = 10000,
    reward_config: RewardConfig | None = None,
    history_len: int | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Tek İHA politikasını tüm (veya seçili) stres senaryolarında değerlendirir."""
    from uav_rl_lab.envs import SingleUAVEnv, list_scenarios

    eff_history_len = _resolve_history_len(policy, history_len)
    scenario_list = list(scenarios) if scenarios is not None else list_scenarios(swarm=False)
    summaries: list[ScenarioEvalSummary] = []
    episodes_by_scenario: dict[str, list[dict[str, Any]]] = {}

    for sc_idx, sc_name in enumerate(scenario_list):
        env = SingleUAVEnv(
            scenario=sc_name,
            reward_config=reward_config,
            history_len=eff_history_len,
        )
        ep_results: list[EvalEpisodeResult] = []
        infer_times_ms: list[float] = []

        try:
            for ep_idx in range(int(n_episodes)):
                ep_seed = int(base_seed) + sc_idx * 1000 + ep_idx
                obs, _ = env.reset(seed=ep_seed)
                _safe_reset_policy(policy, n_envs=1)

                total_reward = 0.0
                steps = 0
                success = False
                collided = False
                nfz_violated = False
                out_of_bounds = False
                target_dists: list[float] = []
                locked_steps = 0
                energy_used = 0.0
                jerks: list[float] = []
                landing_error = float("nan")
                landing_speed = float("nan")

                while True:
                    t0 = time.perf_counter()
                    action = policy.act(obs, deterministic=deterministic)
                    infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

                    act_arr = np.asarray(action, dtype=np.float32)
                    if act_arr.ndim == 2 and act_arr.shape[0] == 1:
                        act_arr = act_arr[0]
                    act_arr = np.clip(act_arr, -1.0, 1.0)

                    obs, reward, terminated, truncated, info = env.step(act_arr)
                    total_reward += float(reward)
                    steps += 1

                    success = success or bool(info.get("success", False))
                    collided = collided or bool(info.get("collided", False))
                    nfz_violated = nfz_violated or bool(info.get("nfz_violated", False))
                    out_of_bounds = out_of_bounds or bool(info.get("out_of_bounds", False))

                    td = info.get("target_dist")
                    if td is not None and math.isfinite(float(td)):
                        target_dists.append(float(td))
                    if info.get("locked_on", False):
                        locked_steps += 1
                    energy_used += float(info.get("energy_step", 0.0))
                    jerks.append(float(info.get("jerk_step", 0.0)))

                    le = info.get("landing_error")
                    if le is not None and math.isfinite(float(le)):
                        landing_error = float(le)
                    ls = info.get("landing_speed")
                    if ls is not None and math.isfinite(float(ls)):
                        landing_speed = float(ls)

                    if terminated or truncated:
                        break

                ep_results.append(
                    EvalEpisodeResult(
                        scenario=sc_name,
                        seed=ep_seed,
                        total_reward=float(total_reward),
                        episode_length=int(steps),
                        success=bool(success),
                        collided=bool(collided),
                        nfz_violated=bool(nfz_violated),
                        out_of_bounds=bool(out_of_bounds),
                        mean_target_dist=float(np.mean(target_dists)) if target_dists else float("nan"),
                        track_ratio=float(locked_steps / max(1, steps)),
                        landing_error=landing_error,
                        landing_speed=landing_speed,
                        energy_used=float(energy_used),
                        action_jerk=float(np.mean(jerks)) if jerks else 0.0,
                    )
                )
        finally:
            env.close()

        mean_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
        summary = _aggregate_scenario_summary(
            scenario_name=sc_name,
            episodes=ep_results,
            infer_ms_per_step=mean_ms,
            seed=int(base_seed) + sc_idx * 17,
        )
        summaries.append(summary)
        episodes_by_scenario[sc_name] = [e.to_dict() for e in ep_results]

    overall = _compute_overall_metrics(summaries, is_swarm=False)
    recommendations = _generate_recommendations(summaries, is_swarm=False)

    return {
        "mode": "single",
        "n_episodes_per_scenario": int(n_episodes),
        "base_seed": int(base_seed),
        "history_len": int(eff_history_len),
        "deterministic": bool(deterministic),
        "scenarios": {s.scenario: s.to_dict() for s in summaries},
        "summaries": [s.to_dict() for s in summaries],
        "episodes": episodes_by_scenario,
        "overall": overall,
        "recommendations": recommendations,
    }


def evaluate_swarm_policy(
    policy: Any,
    scenarios: list[str] | None = None,
    n_episodes: int = 10,
    base_seed: int = 20000,
    reward_config: RewardConfig | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """4 İHA sürü politikasını tüm (veya seçili) sürü stres senaryolarında değerlendirir."""
    from uav_rl_lab.envs import SwarmUAVEnv, list_scenarios

    scenario_list = list(scenarios) if scenarios is not None else list_scenarios(swarm=True)
    summaries: list[ScenarioEvalSummary] = []
    episodes_by_scenario: dict[str, list[dict[str, Any]]] = {}

    for sc_idx, sc_name in enumerate(scenario_list):
        env = SwarmUAVEnv(
            scenario=sc_name,
            reward_config=reward_config,
        )
        ep_results: list[EvalEpisodeResult] = []
        infer_times_ms: list[float] = []

        try:
            for ep_idx in range(int(n_episodes)):
                ep_seed = int(base_seed) + sc_idx * 1000 + ep_idx
                obs_dict, _ = env.reset(seed=ep_seed)
                _safe_reset_policy(policy, n_envs=None)

                total_reward = 0.0
                steps = 0
                success = False
                collided = False
                nfz_violated = False
                out_of_bounds = False
                uav_collisions = 0
                target_dists: list[float] = []
                coverages: list[float] = []
                min_seps: list[float] = []
                energy_used = 0.0
                jerks: list[float] = []

                while env.agents:
                    t0 = time.perf_counter()
                    actions = policy.act_swarm(obs_dict, deterministic=deterministic)
                    infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

                    clean_actions: dict[str, np.ndarray] = {}
                    for ag in env.agents:
                        a = np.asarray(actions[ag], dtype=np.float32).reshape(-1)
                        clean_actions[ag] = np.clip(a, -1.0, 1.0)

                    obs_dict, rewards, terminations, truncations, infos = env.step(clean_actions)
                    if rewards:
                        total_reward += float(np.mean(list(rewards.values())))
                    steps += 1

                    info_vals = list(infos.values())
                    if info_vals:
                        if any(bool(i.get("success", False)) for i in info_vals):
                            success = True
                        if any(bool(i.get("collided", False)) for i in info_vals):
                            collided = True
                        if any(bool(i.get("nfz_violated", False)) for i in info_vals):
                            nfz_violated = True
                        if any(bool(i.get("out_of_bounds", False)) for i in info_vals):
                            out_of_bounds = True

                        step_uav_cols = max(
                            (int(i.get("uav_collisions_step", 0)) for i in info_vals),
                            default=0,
                        )
                        if step_uav_cols == 0 and any(bool(i.get("uav_collided", False)) for i in info_vals):
                            step_uav_cols = 1
                        uav_collisions += step_uav_cols

                        step_dists = [
                            float(i["mean_target_dist"])
                            for i in info_vals
                            if "mean_target_dist" in i and math.isfinite(float(i["mean_target_dist"]))
                        ]
                        if step_dists:
                            target_dists.append(float(np.mean(step_dists)))

                        step_covs = [
                            float(i["coverage_ratio"])
                            for i in info_vals
                            if "coverage_ratio" in i and math.isfinite(float(i["coverage_ratio"]))
                        ]
                        if step_covs:
                            coverages.append(float(np.mean(step_covs)))

                        step_seps = [
                            float(i["min_sep"])
                            for i in info_vals
                            if "min_sep" in i and math.isfinite(float(i["min_sep"]))
                        ]
                        if step_seps:
                            min_seps.append(float(np.min(step_seps)))

                        energy_used += float(np.mean([float(i.get("energy_step", 0.0)) for i in info_vals]))
                        jerks.append(float(np.mean([float(i.get("jerk_step", 0.0)) for i in info_vals])))

                    if not env.agents or (terminations and all(terminations.values())) or (
                        truncations and all(truncations.values())
                    ):
                        break

                mean_cov = float(np.mean(coverages)) if coverages else 0.0
                ep_results.append(
                    EvalEpisodeResult(
                        scenario=sc_name,
                        seed=ep_seed,
                        total_reward=float(total_reward),
                        episode_length=int(steps),
                        success=bool(success),
                        collided=bool(collided),
                        nfz_violated=bool(nfz_violated),
                        out_of_bounds=bool(out_of_bounds),
                        mean_target_dist=float(np.mean(target_dists)) if target_dists else float("nan"),
                        track_ratio=mean_cov,
                        energy_used=float(energy_used),
                        action_jerk=float(np.mean(jerks)) if jerks else 0.0,
                        swarm_min_sep=float(np.min(min_seps)) if min_seps else float("nan"),
                        swarm_coverage_ratio=mean_cov,
                        swarm_uav_collisions=int(uav_collisions),
                    )
                )
        finally:
            env.close()

        mean_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
        summary = _aggregate_scenario_summary(
            scenario_name=sc_name,
            episodes=ep_results,
            infer_ms_per_step=mean_ms,
            seed=int(base_seed) + sc_idx * 17,
        )
        summaries.append(summary)
        episodes_by_scenario[sc_name] = [e.to_dict() for e in ep_results]

    overall = _compute_overall_metrics(summaries, is_swarm=True)
    recommendations = _generate_recommendations(summaries, is_swarm=True)

    return {
        "mode": "swarm",
        "n_episodes_per_scenario": int(n_episodes),
        "base_seed": int(base_seed),
        "deterministic": bool(deterministic),
        "scenarios": {s.scenario: s.to_dict() for s in summaries},
        "summaries": [s.to_dict() for s in summaries],
        "episodes": episodes_by_scenario,
        "overall": overall,
        "recommendations": recommendations,
    }


def save_stress_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Stres testi raporunu `eval_report.json` ve `eval_summary.csv` olarak kaydeder."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "eval_report.json"
    _atomic_write_json(json_path, report)

    csv_path = out_path / "eval_summary.csv"
    summaries = report.get("summaries")
    if not summaries and isinstance(report.get("scenarios"), dict):
        summaries = list(report["scenarios"].values())
    summaries = summaries or []

    fieldnames = [
        "scenario",
        "n_episodes",
        "reward_mean",
        "reward_ci_low",
        "reward_ci_high",
        "success_rate",
        "success_ci_low",
        "success_ci_high",
        "collision_rate",
        "nfz_rate",
        "oob_rate",
        "mean_target_dist",
        "track_ratio",
        "landing_error_mean",
        "energy_mean",
        "jerk_mean",
        "swarm_coverage_mean",
        "swarm_min_sep_mean",
        "swarm_uav_collision_rate",
        "inference_ms_per_step",
        "dominant_failure_mode",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            clean_row: dict[str, Any] = {}
            for k in fieldnames:
                v = row.get(k, "")
                if isinstance(v, float) and not math.isfinite(v):
                    clean_row[k] = ""
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)

    return json_path, csv_path
