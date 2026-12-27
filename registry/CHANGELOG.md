# UAV_RL_Lab Deney Değişiklik Günlüğü (CHANGELOG)

Bu dosya `ExperimentTracker.finalize()` tarafından otomatik olarak güncellenir.

## exp_001_ppo_single_v1_ppo — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T07:32:06.763473+00:00`
- **Algoritma / Etiket:** `ppo` / `single_v1_ppo`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `Yok` | **Git Commit:** `05a81d2648f1`
- **Özet Metrikler:** `mode`=single, `generalization_score`=48.9420, `mean_success_rate`=0.5048, `weighted_success_rate`=0.4909, `mean_reward`=252.5011, `mean_collision_rate`=0.4286, `mean_nfz_rate`=0.0476, `mean_inference_ms`=0.2119, `e1_success_rate`=0.7333
- **Notlar:** Phase A v1 baseline (v1 PPO) E1..E7 stres testi.

## exp_002_sac_single_v1_sac — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T07:48:14.909521+00:00`
- **Algoritma / Etiket:** `sac` / `single_v1_sac`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `Yok` | **Git Commit:** `05a81d2648f1`
- **Özet Metrikler:** `mode`=single, `generalization_score`=13.7059, `mean_success_rate`=0.0190, `weighted_success_rate`=0.0197, `mean_reward`=123.1282, `mean_collision_rate`=0.3714, `mean_nfz_rate`=0.0381, `mean_inference_ms`=0.2907, `e1_success_rate`=0.0000
- **Notlar:** Phase A v1 baseline (v1 SAC) E1..E7 stres testi.

## exp_003_td3_single_v1_td3 — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T07:56:13.999799+00:00`
- **Algoritma / Etiket:** `td3` / `single_v1_td3`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `Yok` | **Git Commit:** `05a81d2648f1`
- **Özet Metrikler:** `mode`=single, `generalization_score`=10.9945, `mean_success_rate`=0.0000, `weighted_success_rate`=0.0000, `mean_reward`=57.5387, `mean_collision_rate`=0.4190, `mean_nfz_rate`=0.0286, `mean_inference_ms`=0.2210, `e1_success_rate`=0.0000
- **Notlar:** Phase A v1 baseline (v1 TD3) E1..E7 stres testi.

## exp_004_ppo_single_v2_curriculum — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T08:11:17.166502+00:00`
- **Algoritma / Etiket:** `ppo` / `single_v2_curriculum`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_001_ppo_single_v1_ppo` | **Git Commit:** `0d7261ae952e`
- **Özet Metrikler:** `mode`=single, `generalization_score`=52.1473, `mean_success_rate`=0.5333, `weighted_success_rate`=0.5288, `mean_reward`=322.9726, `mean_collision_rate`=0.4095, `mean_nfz_rate`=0.0286, `mean_inference_ms`=0.3341, `e1_success_rate`=0.6667
- **Notlar:** Tek IHA v2: Curriculum + Res-LN MLP + history_len=2.

## exp_005_gru_ppo_single_v3_dr_gru — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T08:35:53.741476+00:00`
- **Algoritma / Etiket:** `gru_ppo` / `single_v3_dr_gru`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_004_ppo_single_v2_curriculum` | **Git Commit:** `0d7261ae952e`
- **Özet Metrikler:** `mode`=single, `generalization_score`=39.0901, `mean_success_rate`=0.3714, `weighted_success_rate`=0.3576, `mean_reward`=298.9968, `mean_collision_rate`=0.5524, `mean_nfz_rate`=0.0571, `mean_inference_ms`=0.5143, `e1_success_rate`=0.5333
- **Notlar:** Tek IHA v3: Genisletilmis Full-Spectrum DR + GRU-PPO + Curriculum.

## exp_006_gru_ppo_single_v4_champion — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T09:13:00.802045+00:00`
- **Algoritma / Etiket:** `gru_ppo` / `single_v4_champion`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_005_gru_ppo_single_v3_dr_gru` | **Git Commit:** `0d7261ae952e`
- **Özet Metrikler:** `mode`=single, `generalization_score`=49.2842, `mean_success_rate`=0.5000, `weighted_success_rate`=0.4943, `mean_reward`=361.5326, `mean_collision_rate`=0.4429, `mean_nfz_rate`=0.0571, `mean_inference_ms`=0.5312, `e1_success_rate`=0.7000
- **Notlar:** Tek IHA v4 Sampiyon: Genis GRU-PPO (384/192) + Tam DR + Curriculum (1.18M adim).

## exp_007_ppo_single_v5_champion — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T09:56:13.674029+00:00`
- **Algoritma / Etiket:** `ppo` / `single_v5_champion`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_006_gru_ppo_single_v4_champion` | **Git Commit:** `5e81c56aa16c`
- **Özet Metrikler:** `mode`=single, `generalization_score`=55.6704, `mean_success_rate`=0.6071, `weighted_success_rate`=0.5898, `mean_reward`=364.1907, `mean_collision_rate`=0.3357, `mean_nfz_rate`=0.0357, `mean_inference_ms`=0.3527, `e1_success_rate`=0.9000
- **Notlar:** Tek IHA v5 Sampiyon: RetNorm + bagimsiz gradyan kirpma + history_len=4 Res-LN MLP + Tam DR (1.47M adim).

## exp_008_ippo_swarm_v1_ippo — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T10:16:53.188174+00:00`
- **Algoritma / Etiket:** `ippo` / `swarm_v1_ippo`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `Yok` | **Git Commit:** `5e81c56aa16c`
- **Özet Metrikler:** `mode`=swarm, `generalization_score`=8.7863, `mean_success_rate`=0.0000, `mean_swarm_coverage`=0.0552, `mean_swarm_min_sep`=6.4309, `mean_swarm_uav_collision_rate`=0.0625, `mean_collision_rate`=0.4500, `mean_inference_ms`=0.8662, `transferred_layers`=0, `e8_success_rate`=0.0000
- **Notlar:** 4-IHA Suru v1a: Yerel kritikli IPPO + RetNorm (721k ajan-adim).

## exp_009_mappo_swarm_v1_mappo — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T10:30:34.247562+00:00`
- **Algoritma / Etiket:** `mappo` / `swarm_v1_mappo`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `Yok` | **Git Commit:** `5e81c56aa16c`
- **Özet Metrikler:** `mode`=swarm, `generalization_score`=7.8109, `mean_success_rate`=0.0000, `mean_swarm_coverage`=0.0651, `mean_swarm_min_sep`=5.4083, `mean_swarm_uav_collision_rate`=0.0750, `mean_collision_rate`=0.5250, `mean_inference_ms`=0.8546, `transferred_layers`=0, `e8_success_rate`=0.0000
- **Notlar:** 4-IHA Suru v1b: Merkezi kritikli CTDE MAPPO + RetNorm (721k ajan-adim).

## exp_010_mappo_swarm_v2_mappo_dr_transfer — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T11:01:25.611777+00:00`
- **Algoritma / Etiket:** `mappo` / `swarm_v2_mappo_dr_transfer`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_009_mappo_swarm_v1_mappo` | **Git Commit:** `5e81c56aa16c`
- **Özet Metrikler:** `mode`=swarm, `generalization_score`=5.7206, `mean_success_rate`=0.0000, `mean_swarm_coverage`=0.0708, `mean_swarm_min_sep`=5.8943, `mean_swarm_uav_collision_rate`=0.1167, `mean_collision_rate`=0.6750, `mean_inference_ms`=1.7230, `transferred_layers`=6, `e8_success_rate`=0.0000
- **Notlar:** 4-IHA Suru v2: GRU-MAPPO + Tek-IHA transfer + RetNorm + Genisletilmis DR + Curriculum (1.15M ajan-adim).

## exp_011_mappo_swarm_v3_as_mappo_champion — Yeni Deney Tamamlandı
- **Tamamlanma Zamanı (UTC):** `2026-12-27T11:39:02.990979+00:00`
- **Algoritma / Etiket:** `mappo` / `swarm_v3_as_mappo_champion`
- **Tohum (Seed):** `42` | **Üst Deney (Parent):** `exp_010_mappo_swarm_v2_mappo_dr_transfer` | **Git Commit:** `42164372696e`
- **Özet Metrikler:** `mode`=swarm, `generalization_score`=6.3536, `mean_success_rate`=0.0000, `mean_swarm_coverage`=0.0559, `mean_swarm_min_sep`=6.8496, `mean_swarm_uav_collision_rate`=0.0333, `mean_collision_rate`=0.5833, `mean_inference_ms`=0.9310, `transferred_layers`=7, `e8_success_rate`=0.0000
- **Notlar:** 4-IHA Suru v3 Sampiyon: AS-MAPPO [s_global, o_i] + havada kalma tuzagi giderimi + 400 guncelleme + v5 transfer + DR (1.64M ajan-adim).

