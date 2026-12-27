"""UAV_RL_Lab — Yerel Etkileşimli 3D İHA & 4-İHA Sürü RL Simülatörü ve Kontrol Panosu.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import rollback
from uav_rl_lab.algos import (
    HeuristicSwarmPolicy,
    PDControllerSinglePolicy,
    RandomSinglePolicy,
    RandomSwarmPolicy,
    load_policy,
)
from uav_rl_lab.envs import SingleUAVEnv, SwarmUAVEnv, list_scenarios
from uav_rl_lab.viz.renderer3d import _render_frame, record_episode_video

st.set_page_config(
    page_title="UAV_RL_Lab — 3D İHA & Sürü RL Laboratuvarı",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom crisp styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_registry_df() -> pd.DataFrame:
    csv_path = ROOT / "registry" / "experiment_registry.csv"
    if not csv_path.is_file():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def load_final_summary() -> dict[str, Any]:
    p = ROOT / "reports" / "final_pipeline_summary.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_champion_card(filename: str) -> dict[str, Any]:
    p = ROOT / "champions" / filename
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def get_available_policies(is_swarm: bool) -> dict[str, tuple[str, Path | None]]:
    """Return display_name -> (kind, ckpt_path)."""
    opts: dict[str, tuple[str, Path | None]] = {}
    if not is_swarm:
        champ_pt = ROOT / "champions" / "single_uav_champion.pt"
        if champ_pt.is_file():
            opts["🏆 Tek İHA Şampiyonu (v5 RetNorm-PPO)"] = ("ckpt", champ_pt)
        opts["🧭 Klasik PD + 26-Işın LiDAR APF Kontrolcü"] = ("pd", None)
        opts["🎲 Rastgele Politika (Random Baseline)"] = ("random", None)
        for exp in rollback.list_experiments(ROOT):
            if exp["algo"] in {"ppo", "gru_ppo", "sac", "td3"} and exp["checkpoints"]:
                ck = "best.pt" if "best.pt" in exp["checkpoints"] else exp["checkpoints"][0]
                opts[f"🧪 {exp['exp_id']} ({ck})"] = ("ckpt", Path(exp["path"]) / "checkpoints" / ck)
    else:
        opts["🧭 Klasik Heuristic 4-İHA Sürü Kontrolcü"] = ("heuristic", None)
        sw_pt = ROOT / "champions" / "swarm_uav_champion.pt"
        if sw_pt.is_file():
            opts["🏆 4-İHA Sürü Şampiyonu (champions/swarm_uav_champion.pt)"] = ("ckpt", sw_pt)
        opts["🎲 Rastgele Sürü Politikası (Random Baseline)"] = ("random", None)
        for exp in rollback.list_experiments(ROOT):
            if exp["algo"] in {"ippo", "mappo"} and exp["checkpoints"]:
                ck = "best.pt" if "best.pt" in exp["checkpoints"] else exp["checkpoints"][0]
                opts[f"🧪 {exp['exp_id']} ({ck})"] = ("ckpt", Path(exp["path"]) / "checkpoints" / ck)
    return opts


def build_policy(kind: str, ckpt_path: Path | None, is_swarm: bool, seed: int) -> tuple[Any, int]:
    if kind == "pd":
        return PDControllerSinglePolicy(), 1
    if kind == "heuristic":
        return HeuristicSwarmPolicy(), 1
    if kind == "random":
        return (RandomSwarmPolicy(seed=seed) if is_swarm else RandomSinglePolicy(seed=seed)), 1
    assert ckpt_path is not None
    pol = load_policy(ckpt_path, device="cpu")
    hl = int(pol.metadata.get("history_len", 1))
    return pol, hl


def run_live_episode(
    is_swarm: bool,
    scenario: str,
    policy: Any,
    history_len: int,
    seed: int,
    max_steps: int,
    title: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run one complete episode and return telemetry summary + rendered 3D/2D trajectory image."""
    env = SwarmUAVEnv(scenario=scenario, n_agents=4) if is_swarm else SingleUAVEnv(scenario=scenario, history_len=history_len)
    uav_trails: list[list[np.ndarray]] = []
    target_trails: list[list[np.ndarray]] = []
    infer_ms: list[float] = []
    cum_reward = 0.0
    steps = 0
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

        snap = env.get_render_state()
        for u in snap["uav_positions"]:
            uav_trails.append([np.asarray(u, dtype=np.float64).copy()])
        for t in snap["target_positions"]:
            target_trails.append([np.asarray(t, dtype=np.float64).copy()])

        for _ in range(max_steps):
            t0 = time.perf_counter()
            if is_swarm:
                acts = policy.act_swarm(obs_dict, deterministic=True)
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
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
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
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

            steps += 1
            snap = env.get_render_state()
            for idx, u in enumerate(snap["uav_positions"]):
                uav_trails[idx].append(np.asarray(u, dtype=np.float64).copy())
            for idx, t in enumerate(snap["target_positions"]):
                target_trails[idx].append(np.asarray(t, dtype=np.float64).copy())
            if done:
                break

        fig = plt.figure(figsize=(13.0, 6.0), dpi=120, facecolor="#ffffff")
        ax3d = fig.add_subplot(1, 2, 1, projection="3d")
        ax2d = fig.add_subplot(1, 2, 2)
        frame_rgb = _render_frame(
            fig=fig,
            ax3d=ax3d,
            ax2d=ax2d,
            snapshot=snap,
            uav_trails=uav_trails,
            target_trails=target_trails,
            cum_reward=cum_reward,
            title=title,
            is_swarm=is_swarm,
        )
        plt.close(fig)
    finally:
        env.close()

    telemetry = {
        "success": success,
        "total_reward": cum_reward,
        "steps": steps,
        "collided": collided,
        "nfz_violated": nfz,
        "out_of_bounds": oob,
        "uav_collisions": uav_cols,
        "track_ratio": locked_steps / max(1, steps),
        "mean_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "min_sep": float(np.min(min_seps)) if min_seps else float("nan"),
        "landing_error": landing_err,
        "landing_speed": landing_spd,
        "infer_ms": float(np.mean(infer_ms)) if infer_ms else 0.0,
    }
    return telemetry, frame_rgb


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🚁 UAV_RL_Lab")
    st.caption("3D Tek İHA & 4-İHA İşbirlikçi Sürü RL Laboratuvarı")
    st.divider()
    sc_card = load_champion_card("single_uav_champion_card.json")
    sw_card = load_champion_card("swarm_uav_champion_card.json")
    if sc_card:
        ov = sc_card.get("overall", {})
        st.markdown(f"**Tek İHA Şampiyonu:** `{sc_card.get('version_label')}`")
        st.caption(
            f"Gen: **{ov.get('generalization_score', 0):.2f}** | "
            f"E1: **{sc_card.get('per_scenario_success_rate', {}).get('E1_Calm_Standard', 0)*100:.0f}%** | "
            f"E3: **{sc_card.get('per_scenario_success_rate', {}).get('E3_Dense_Moving_Obstacles', 0)*100:.0f}%**"
        )
    if sw_card:
        ov2 = sw_card.get("overall", {})
        st.markdown(f"**4-İHA Sürü Şampiyonu:** `{sw_card.get('version_label')}`")
        st.caption(
            f"Gen: **{ov2.get('generalization_score', 0):.2f}** | "
            f"MinSep: **{ov2.get('mean_swarm_min_sep', 0):.2f} m**"
        )
    st.divider()
    st.markdown(
        "**Bağlantılar**\n"
        "- [Google Drive Arşivi](https://drive.google.com/drive/folders/1ruvqGZMyElhEZ8HmQnw1GAOr0dKeFDlv)\n"
        "- [GitHub Deposu](https://github.com/wdaii/UAV_RL_Lab)"
    )

st.title("🚁 UAV_RL_Lab — Yerel Etkileşimli 3D RL Kontrol Merkezi")

tab_sim, tab_bench, tab_vid, tab_rb = st.tabs(
    [
        "🎮 Canlı 3D Simülatör",
        "📊 Stres Testi & Deneyler (E1–E8)",
        "🎬 3D Uçuş Videoları (15 MP4)",
        "⏪ Deney Farkı & Güvenli Rollback",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: LIVE 3D SIMULATOR
# ---------------------------------------------------------------------------
with tab_sim:
    st.subheader("Canlı 3D Uçuş ve Model Test Simülatörü")
    c1, c2, c3, c4 = st.columns([1.2, 2.2, 1.8, 1.0])
    with c1:
        mode = st.radio("Ortam Modu", ["Tek İHA (E1–E7)", "4-İHA Sürü (E1–E8)"], horizontal=False)
        is_swarm = mode.startswith("4-İHA")
    with c2:
        policy_map = get_available_policies(is_swarm)
        pol_label = st.selectbox("Politika / Kontrolcü Seç", list(policy_map.keys()))
    with c3:
        scenarios = list_scenarios(swarm=is_swarm)
        scenario = st.selectbox("Stres Senaryosu", scenarios)
    with c4:
        seed = int(st.number_input("Tohum (Seed)", min_value=0, max_value=999999, value=10000 if not is_swarm else 20000, step=1))
        max_steps = int(st.slider("Maks. Adım", min_value=100, max_value=500, value=400, step=25))

    b1, b2 = st.columns([1, 1])
    run_snap = b1.button("🚀 Simülasyonu Çalıştır & 3D Yörüngeyi Çiz", type="primary", use_container_width=True)
    run_vid = b2.button("🎥 Canlı 3D MP4 Video Oluştur ve Oynat (~15 sn)", use_container_width=True)

    if run_snap or run_vid:
        kind, ckpt_path = policy_map[pol_label]
        with st.spinner("Politika yükleniyor ve 3D fizik simülasyonu çalıştırılıyor..."):
            policy, hl = build_policy(kind, ckpt_path, is_swarm, seed)
            if run_vid:
                env = SwarmUAVEnv(scenario=scenario, n_agents=4) if is_swarm else SingleUAVEnv(scenario=scenario, history_len=hl)
                out_dir = Path(tempfile.gettempdir()) / "uav_rl_lab_live_videos"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_mp4 = out_dir / f"live_{'swarm' if is_swarm else 'single'}_{scenario}_{seed}.mp4"
                try:
                    vinfo = record_episode_video(
                        env=env,
                        policy=policy,
                        out_path=out_mp4,
                        seed=seed,
                        max_steps=max_steps,
                        fps=15,
                        frame_skip=2,
                        title=f"{pol_label} — {scenario}",
                        is_swarm=is_swarm,
                    )
                finally:
                    env.close()
                st.success(
                    f"Video hazır! Adım: {vinfo['steps']} | Toplam Ödül: {vinfo['total_reward']:.1f} | "
                    f"Başarı: {'EVET ✅' if vinfo['success'] else 'HAYIR ❌'}"
                )
                st.video(str(vinfo["video_path"]))
            else:
                tel, img = run_live_episode(
                    is_swarm=is_swarm,
                    scenario=scenario,
                    policy=policy,
                    history_len=hl,
                    seed=seed,
                    max_steps=max_steps,
                    title=f"{pol_label} — {scenario} (seed={seed})",
                )
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Görev Sonucu", "BAŞARILI ✅" if tel["success"] else "BAŞARISIZ ❌")
                m2.metric("Toplam Ödül", f"{tel['total_reward']:.1f}")
                m3.metric("Bölüm Adımı", f"{tel['steps']}")
                if is_swarm:
                    m4.metric("Hedef Kaplama", f"%{tel['mean_coverage']*100:.1f}")
                    m5.metric("Min İHA Ayrımı", f"{tel['min_sep']:.2f} m" if np.isfinite(tel["min_sep"]) else "-")
                else:
                    m4.metric("Hedef Kilitleme", f"%{tel['track_ratio']*100:.1f}")
                    m5.metric("Çıkarım (CPU)", f"{tel['infer_ms']:.2f} ms")

                status_bits = []
                if tel["collided"]:
                    status_bits.append("Engel/Zemin Çarpışması")
                if tel["nfz_violated"]:
                    status_bits.append("Yasak Bölge (NFZ) İhlali")
                if tel["out_of_bounds"]:
                    status_bits.append("Arena Dışına Çıkma")
                if is_swarm and tel["uav_collisions"] > 0:
                    status_bits.append(f"İHA-İHA Çarpışması ({tel['uav_collisions']})")
                if not is_swarm and np.isfinite(tel["landing_error"]):
                    status_bits.append(f"İniş Hatası: {tel['landing_error']:.2f} m (Hız: {tel['landing_speed']:.2f} m/s)")
                if status_bits:
                    st.info(" • ".join(status_bits))

                st.image(img, caption=f"3D Perspektif + 2D Taktik Yörünge Özeti — {scenario}", use_container_width=True)
    else:
        st.info("Yukarıdan bir politika ve stres senaryosu seçip **Simülasyonu Çalıştır** butonuna tıklayın.")

# ---------------------------------------------------------------------------
# TAB 2: BENCHMARKS & EXPERIMENTS
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("Tüm Colab NVIDIA L4 Deneyleri (`exp_001` – `exp_011`)")
    df = load_registry_df()
    if not df.empty:
        mode_filter = st.segmented_control("Filtre", ["Tümü", "Tek İHA", "4-İHA Sürü"], default="Tümü")
        view_df = df.copy()
        if mode_filter == "Tek İHA":
            view_df = view_df[view_df["mode"] == "single"]
        elif mode_filter == "4-İHA Sürü":
            view_df = view_df[view_df["mode"] == "swarm"]
        cols_show = [
            "exp_id", "algo", "mode", "generalization_score", "mean_success_rate",
            "mean_reward", "mean_collision_rate", "mean_inference_ms", "e1_success_rate",
            "mean_swarm_coverage", "mean_swarm_min_sep", "transferred_layers",
        ]
        cols_show = [c for c in cols_show if c in view_df.columns]
        st.dataframe(view_df[cols_show], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Final Karşılaştırma Grafikleri")
    g1, g2 = st.columns(2)
    p_single = ROOT / "reports" / "final_single_progression.png"
    p_heat = ROOT / "reports" / "single_progression" / "single_v1_to_v5_heatmap_success.png"
    p_swarm = ROOT / "reports" / "final_swarm_comparison.png"
    p_lat = ROOT / "reports" / "final_latency_tradeoff.png"
    if p_single.is_file():
        g1.image(str(p_single), caption="Tek İHA İteratif Gelişim (PD → v1 → v5)", use_container_width=True)
    if p_heat.is_file():
        g2.image(str(p_heat), caption="Tek İHA E1–E7 Başarı Oranı Isı Haritası", use_container_width=True)
    g3, g4 = st.columns(2)
    if p_swarm.is_file():
        g3.image(str(p_swarm), caption="4-İHA Sürü 4-Panelli Karşılaştırma (E1–E8)", use_container_width=True)
    if p_lat.is_file():
        g4.image(str(p_lat), caption="Gerçek Zamanlı Çıkarım Gecikmesi (100 Hz Eşiği)", use_container_width=True)

    fsum = load_final_summary()
    if fsum.get("paired_bootstrap_tests"):
        st.subheader("Eşleştirilmiş %95 Bootstrap İstatistiksel Testleri")
        st.dataframe(pd.DataFrame(fsum["paired_bootstrap_tests"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3: SAVED 3D VIDEOS GALLERY
# ---------------------------------------------------------------------------
with tab_vid:
    st.subheader("Kayıtlı 3D Uçuş Videoları Galerisi (`reports/videos/`)")
    vid_dir = ROOT / "reports" / "videos"
    mp4s = sorted(vid_dir.glob("*.mp4")) if vid_dir.is_dir() else []
    if not mp4s:
        st.warning("Henüz kayıtlı MP4 videosu bulunamadı.")
    else:
        chosen = st.selectbox("Oynatılacak Videoyu Seç", [p.name for p in mp4s])
        vpath = vid_dir / chosen
        st.caption(f"Dosya: `{vpath}` ({vpath.stat().st_size / 1024:.1f} KB)")
        st.video(str(vpath))

# ---------------------------------------------------------------------------
# TAB 4: ROLLBACK & DIFF
# ---------------------------------------------------------------------------
with tab_rb:
    st.subheader("Deney Karşılaştırma (Diff) ve Bit-Birebir Geri Alma (Rollback)")
    exps = rollback.list_experiments(ROOT)
    exp_ids = [e["exp_id"] for e in exps]
    if len(exp_ids) >= 2:
        dc1, dc2 = st.columns(2)
        e_a = dc1.selectbox("Deney A (Önceki)", exp_ids, index=0)
        e_b = dc2.selectbox("Deney B (Yeni)", exp_ids, index=len(exp_ids) - 1)
        if st.button("🔍 Yapılandırma & Metrik Farkını Göster"):
            diff = rollback.diff_experiments(ROOT, e_a, e_b)
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.markdown("**Yapılandırma Farkları (`config.json`)**")
                st.json(diff.get("config_diff", {}))
            with col_d2:
                st.markdown("**Genel Stres Metrik Farkları**")
                st.json(diff.get("overall_diff", {}))

    st.divider()
    st.markdown("### Güvenli Geri Yükleme (Orijinal `experiments/` Değiştirilmez)")
    if exp_ids:
        rc1, rc2, rc3 = st.columns([2, 1, 2])
        rb_exp = rc1.selectbox("Geri Yüklenecek Deney", exp_ids, index=0)
        rb_ckpt = rc2.selectbox("Checkpoint", ["best.pt", "latest.pt"])
        rb_dest = rc3.text_input("Hedef Klasör", value=str(ROOT / "reports" / "manual_rollback" / rb_exp))
        if st.button("⏪ SHA-256 Doğrulamalı Geri Yükle", type="primary"):
            try:
                info = rollback.restore_experiment(ROOT, rb_exp, rb_dest, checkpoint=rb_ckpt, overwrite=True)
                st.success(
                    f"Geri yükleme başarılı! Doğrulanan dosya sayısı: {info['restored_file_count']} | "
                    f"SHA-256: {'DOĞRULANDI ✅' if info['verified'] else 'HATA ❌'}"
                )
                st.code(info["checkpoint_path"])
            except Exception as exc:
                st.error(f"Geri yükleme hatası: {exc}")
