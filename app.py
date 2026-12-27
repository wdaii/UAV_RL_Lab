"""UAV_RL_Lab — Gerçekçi 3D İHA & Filo Görev Komuta Merkezi ve RL Laboratuvarı.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import rollback
from uav_rl_lab.algos import (
    HeuristicSwarmPolicy,
    PDControllerSinglePolicy,
    RandomSinglePolicy,
    RandomSwarmPolicy,
    load_policy,
)
from uav_rl_lab.envs import (
    DRONE_COLORS,
    MISSION_CATALOG,
    TASK_KIND_ICONS,
    TASK_KIND_LABELS,
    build_custom_mission,
    get_mission,
    list_missions,
    list_scenarios,
    run_benchmark_episode_for_web3d,
    run_mission_episode,
)
from uav_rl_lab.viz import build_web3d_html, export_snapshots_video

st.set_page_config(
    page_title="UAV_RL_Lab — 3D İHA Görev Komuta Merkezi",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Havacılık / Yer Kontrol İstasyonu (GCS) görünümü
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1520px; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111c30, #0d1626);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 11px;
        padding: 9px 12px;
    }
    div[data-testid="stMetricValue"] { color: #f8fafc; font-size: 1.18rem; }
    div[data-testid="stMetricLabel"] { color: #94a3b8; font-size: 0.78rem; }
    .gcs-banner {
        background: linear-gradient(90deg, rgba(14, 165, 233, 0.16), rgba(37, 99, 235, 0.10));
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 12px;
        padding: 10px 16px;
        margin-bottom: 10px;
    }
    .gcs-brief {
        background: rgba(17, 28, 48, 0.72);
        border-left: 3px solid #38bdf8;
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        font-size: 0.90rem;
        color: #cbd5e1;
        margin-bottom: 10px;
    }
    .gcs-sidebar-title {
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.45;
        color: var(--text-color, #f8fafc);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin: 0 0 0.2rem 0;
        padding: 0.1rem 0;
        letter-spacing: -0.01em;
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


@st.cache_resource(show_spinner=False)
def _load_ckpt_cached(ckpt_str: str) -> tuple[Any, int]:
    pol = load_policy(Path(ckpt_str), device="cpu")
    hl = int(pol.metadata.get("history_len", 1))
    return pol, hl


def get_available_policies(is_swarm_benchmark: bool) -> dict[str, tuple[str, Path | None]]:
    """Döndür: görünen_ad -> (tür, checkpoint_yolu)."""
    opts: dict[str, tuple[str, Path | None]] = {}
    if not is_swarm_benchmark:
        champ_pt = ROOT / "champions" / "single_uav_champion.pt"
        if champ_pt.is_file():
            opts["🏆 Şampiyon RL Modeli (v5 RetNorm-PPO — Çoklu İHA Uyumlu)"] = ("ckpt", champ_pt)
        opts["🧭 Klasik PD + 26-Işın LiDAR APF Kontrolcü"] = ("pd", None)
        for exp in rollback.list_experiments(ROOT):
            if exp["algo"] in {"ppo", "gru_ppo", "sac", "td3"} and exp["checkpoints"]:
                ck = "best.pt" if "best.pt" in exp["checkpoints"] else exp["checkpoints"][0]
                opts[f"🧪 {exp['exp_id']} ({ck})"] = ("ckpt", Path(exp["path"]) / "checkpoints" / ck)
        opts["🎲 Rastgele Politika (Random Baseline)"] = ("random", None)
    else:
        opts["🧭 Klasik Heuristic 4-İHA Sürü Kontrolcü"] = ("heuristic", None)
        sw_pt = ROOT / "champions" / "swarm_uav_champion.pt"
        if sw_pt.is_file():
            opts["🏆 4-İHA Sürü Şampiyonu (champions/swarm_uav_champion.pt)"] = ("ckpt", sw_pt)
        for exp in rollback.list_experiments(ROOT):
            if exp["algo"] in {"ippo", "mappo"} and exp["checkpoints"]:
                ck = "best.pt" if "best.pt" in exp["checkpoints"] else exp["checkpoints"][0]
                opts[f"🧪 {exp['exp_id']} ({ck})"] = ("ckpt", Path(exp["path"]) / "checkpoints" / ck)
        opts["🎲 Rastgele Sürü Politikası (Random Baseline)"] = ("random", None)
    return opts


def build_policy(kind: str, ckpt_path: Path | None, is_swarm_benchmark: bool, seed: int) -> tuple[Any, int]:
    if kind == "pd":
        return PDControllerSinglePolicy(), 1
    if kind == "heuristic":
        return HeuristicSwarmPolicy(), 1
    if kind == "random":
        return (RandomSwarmPolicy(seed=seed) if is_swarm_benchmark else RandomSinglePolicy(seed=seed)), 1
    assert ckpt_path is not None
    return _load_ckpt_cached(str(ckpt_path))


def _default_custom_tasks_df(drone_idx: int) -> pd.DataFrame:
    """Özel görev tasarımcısı için drone başına akıllı başlangıç görev tablosu."""
    presets = [
        [
            {"Görev Tipi": "deliver", "Görev Adı": "Kargo Noktası A", "X (m)": -10.0, "Y (m)": 14.0, "İrtifa Z (m)": 9.5, "Bekleme (Adım)": 12},
            {"Görev Tipi": "scan", "Görev Adı": "Kuzey Sektör Tarama", "X (m)": 14.0, "Y (m)": 18.0, "İrtifa Z (m)": 11.0, "Bekleme (Adım)": 14},
            {"Görev Tipi": "land", "Görev Adı": "Ana Üs İnişi", "X (m)": 24.0, "Y (m)": -20.0, "İrtifa Z (m)": 0.0, "Bekleme (Adım)": 1},
        ],
        [
            {"Görev Tipi": "scan", "Görev Adı": "Batı Arama Bölgesi", "X (m)": -20.0, "Y (m)": -8.0, "İrtifa Z (m)": 11.0, "Bekleme (Adım)": 14},
            {"Görev Tipi": "waypoint", "Görev Adı": "Merkez Gözetleme", "X (m)": 0.0, "Y (m)": -16.0, "İrtifa Z (m)": 12.0, "Bekleme (Adım)": 8},
            {"Görev Tipi": "land", "Görev Adı": "Güney Pist İnişi", "X (m)": -22.0, "Y (m)": -24.0, "İrtifa Z (m)": 0.0, "Bekleme (Adım)": 1},
        ],
        [
            {"Görev Tipi": "inspect", "Görev Adı": "Kule Denetim-1", "X (m)": 10.0, "Y (m)": -6.0, "İrtifa Z (m)": 13.0, "Bekleme (Adım)": 12},
            {"Görev Tipi": "deliver", "Görev Adı": "Doğu Lojistik", "X (m)": 22.0, "Y (m)": 8.0, "İrtifa Z (m)": 10.0, "Bekleme (Adım)": 12},
            {"Görev Tipi": "land", "Görev Adı": "Doğu Pist İnişi", "X (m)": 24.0, "Y (m)": 24.0, "İrtifa Z (m)": 0.0, "Bekleme (Adım)": 1},
        ],
        [
            {"Görev Tipi": "track_target", "Görev Adı": "Hareketli Hedef Takibi", "X (m)": 0.0, "Y (m)": 0.0, "İrtifa Z (m)": 12.0, "Bekleme (Adım)": 55},
            {"Görev Tipi": "land", "Görev Adı": "Kuzey-Batı Pist İnişi", "X (m)": -24.0, "Y (m)": 24.0, "İrtifa Z (m)": 0.0, "Bekleme (Adım)": 1},
        ],
    ]
    return pd.DataFrame(presets[drone_idx % len(presets)])


def _safe_float(val: Any, default: float) -> float:
    try:
        if val is None or isinstance(val, bool) or pd.isna(val):
            return default
        fval = float(val)
        return fval if np.isfinite(fval) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        if val is None or isinstance(val, bool) or pd.isna(val):
            return default
        fval = float(val)
        if not np.isfinite(fval):
            return default
        return round(fval)
    except (TypeError, ValueError, OverflowError):
        return default


# ---------------------------------------------------------------------------
# Sidebar — Yer Kontrol Özeti
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="gcs-sidebar-title" role="heading" aria-level="1">🚁 UAV_RL_Lab</div>',
        unsafe_allow_html=True,
    )
    st.caption("3D Otonom İHA Görev Komuta Merkezi & RL Laboratuvarı")
    st.divider()
    sc_card = load_champion_card("single_uav_champion_card.json")
    sw_card = load_champion_card("swarm_uav_champion_card.json")
    if sc_card:
        ov = sc_card.get("overall", {})
        st.markdown(f"**🏆 Tek İHA Şampiyonu:** `{sc_card.get('version_label')}`")
        st.caption(
            f"Gen Skoru: **{ov.get('generalization_score', 0):.2f}** | "
            f"E1: **{sc_card.get('per_scenario_success_rate', {}).get('E1_Calm_Standard', 0) * 100:.0f}%** | "
            f"E4: **{sc_card.get('per_scenario_success_rate', {}).get('E4_Evasive_Target', 0) * 100:.0f}%**"
        )
    if sw_card:
        ov2 = sw_card.get("overall", {})
        st.markdown(f"**🐝 4-İHA Sürü Şampiyonu:** `{sw_card.get('version_label')}`")
        st.caption(
            f"Gen Skoru: **{ov2.get('generalization_score', 0):.2f}** | "
            f"Min Ayrım: **{ov2.get('mean_swarm_min_sep', 0):.2f} m**"
        )
    st.divider()
    st.markdown(
        "**3D Kamera İpuçları**\n"
        "- 🖱️ **Sol Sürükle**: 3D Kamerayı Döndür\n"
        "- 🖱️ **Sağ Sürükle**: Pan / Kaydır\n"
        "- 🔍 **Tekerlek**: Yakınlaştır / Uzaklaştır\n"
        "- 🎥 **Takip / FPV**: İHA gözünden canlı izle\n"
        "- ☀️🌅🌙 **Atmosfer**: Gündüz / Gün Batımı / Gece"
    )
    st.divider()
    st.markdown(
        "**Bağlantılar**\n"
        "- [Google Drive Arşivi](https://drive.google.com/drive/folders/1ruvqGZMyElhEZ8HmQnw1GAOr0dKeFDlv)\n"
        "- [GitHub Deposu](https://github.com/wdaii/UAV_RL_Lab)"
    )

st.markdown(
    '<div class="gcs-banner">'
    '<h2 style="margin:0;font-size:1.45rem;color:#f8fafc;">🚁 UAV_RL_Lab — Gerçekçi 3D İHA Görev Komuta Merkezi</h2>'
    '<div style="font-size:0.86rem;color:#94a3b8;margin-top:2px;">'
    'Eğitilmiş RL modelleri ile Tek-İHA ve 4-İHA filolarına gerçek operasyon görevleri atayın, etkileşimli 3D WebGL ortamında canlı izleyin.'
    '</div></div>',
    unsafe_allow_html=True,
)

tab_mission, tab_bench, tab_vid, tab_rb = st.tabs(
    [
        "🎯 Görev Komuta Merkezi & Gerçekçi 3D",
        "📊 Stres Testi & Deneyler (E1–E8)",
        "🎬 Kayıtlı 3D Uçuş Videoları (15 MP4)",
        "⏪ Deney Farkı & Güvenli Rollback",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: MISSION COMMAND CENTER & INTERACTIVE 3D WEBGL SIMULATOR
# ---------------------------------------------------------------------------
with tab_mission:
    op_mode = st.segmented_control(
        "Operasyon Modu",
        [
            "📋 Hazır Görevler (8 Operasyon)",
            "🛠️ Özel Görev Tasarımcısı (Kendi Görevini Ver)",
            "⚡ Stres Testi Modu (E1–E8 Benchmark)",
        ],
        default="📋 Hazır Görevler (8 Operasyon)",
        label_visibility="collapsed",
    )
    if op_mode is None:
        op_mode = "📋 Hazır Görevler (8 Operasyon)"

    # İlk açılışta hazır gerçekçi 4-İHA şehir operasyonunu hemen yükle (boş ekran yok!)
    if "sim_result" not in st.session_state:
        pol_opts_init = get_available_policies(is_swarm_benchmark=False)
        first_label = next(iter(pol_opts_init.keys()))
        f_kind, f_ckpt = pol_opts_init[first_label]
        init_pol, init_hl = build_policy(f_kind, f_ckpt, False, seed=42)
        init_bp = get_mission("M5_Filo_Karma_Operasyon")
        st.session_state["sim_result"] = run_mission_episode(
            blueprint=init_bp,
            policy=init_pol,
            history_len=init_hl,
            seed=42,
            policy_name=first_label,
            atmosphere=init_bp.default_atmosphere,
            inter_uav_safety_shield=True,
        )
        st.session_state["sim_mp4_path"] = None

    # -----------------------------------------------------------------------
    # MODE A: HAZIR GÖREVLER (8 GERÇEKÇİ OPERASYON)
    # -----------------------------------------------------------------------
    if op_mode.startswith("📋"):
        policy_map = get_available_policies(is_swarm_benchmark=False)
        mission_ids = list_missions()
        mission_labels = {MISSION_CATALOG[mid].name: mid for mid in mission_ids}
        default_m_idx = mission_ids.index("M5_Filo_Karma_Operasyon") if "M5_Filo_Karma_Operasyon" in mission_ids else 0

        r1c1, r1c2, r1c3 = st.columns([2.1, 2.0, 1.1])
        with r1c1:
            chosen_m_label = st.selectbox("🎯 Görev Seçimi (Tek-İHA & 4-İHA Filo)", list(mission_labels.keys()), index=default_m_idx)
            chosen_mid = mission_labels[chosen_m_label]
            bp_preview = MISSION_CATALOG[chosen_mid]
        with r1c2:
            pol_label = st.selectbox("🧠 Kontrol Modeli / Politika", list(policy_map.keys()), key="preset_pol")
        with r1c3:
            atmo_map = {"☀️ Gündüz": "day", "🌅 Gün Batımı": "sunset", "🌙 Gece": "night"}
            atmo_choice = st.selectbox(
                "🌤️ Atmosfer",
                list(atmo_map.keys()),
                index=list(atmo_map.values()).index(bp_preview.default_atmosphere),
                key=f"atmo_{chosen_mid}",
            )

        st.markdown(f'<div class="gcs-brief"><b>Görev Brifingi:</b> {bp_preview.description}</div>', unsafe_allow_html=True)

        with st.expander("⚙️ Hava Koşulları, Rüzgar, Arıza & Filo Görev Detayları", expanded=False):
            ec1, ec2, ec3, ec4, ec5 = st.columns(5)
            wind_scale = ec1.slider("💨 Rüzgar Çarpanı", 0.0, 2.5, 1.0, 0.1)
            actuator_pct = ec2.slider("🔧 Motor Gücü (%)", 60, 100, 100, 5)
            noise_std = ec3.slider("📡 Sensör Gürültüsü", 0.0, 0.06, 0.0, 0.01)
            seed_val = int(ec4.number_input("🎲 Tohum (Seed)", min_value=0, max_value=999999, value=42, step=1, key="preset_seed"))
            safety_shield = ec5.toggle("🛡️ Filo Çarpışma Kalkanı", value=True, help="Çoklu İHA görevlerinde 3.4m altında yumuşak ayrım koruması uygular.")

            # Görev atamalarının önizlemesi
            preview_rows = []
            for dp in bp_preview.drone_plans:
                t_desc = " → ".join(f"{TASK_KIND_ICONS.get(t.kind, '📍')} {t.label}" for t in dp.tasks)
                preview_rows.append({"İHA": dp.drone_id, "Rol": dp.role_name, "Atanan Görev Zinciri": t_desc})
            st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

        if st.button("🚀 Görevi Başlat ve 3D Sahneyi Canlandır", type="primary", width="stretch"):
            kind, ckpt_path = policy_map[pol_label]
            with st.spinner("Eğitilmiş model ile 3D görev simülasyonu hesaplanıyor..."):
                pol, hl = build_policy(kind, ckpt_path, False, seed_val)
                bp = get_mission(
                    chosen_mid,
                    wind_mean=tuple(float(w * wind_scale) for w in bp_preview.wind_mean),
                    wind_gust_std=float(bp_preview.wind_gust_std * wind_scale),
                    actuator_scale=float(actuator_pct / 100.0),
                    sensor_noise_std=float(noise_std),
                    default_atmosphere=atmo_map[atmo_choice],
                )
                st.session_state["sim_result"] = run_mission_episode(
                    blueprint=bp,
                    policy=pol,
                    history_len=hl,
                    seed=seed_val,
                    policy_name=pol_label,
                    atmosphere=atmo_map[atmo_choice],
                    inter_uav_safety_shield=safety_shield,
                )
                st.session_state["sim_mp4_path"] = None

    # -----------------------------------------------------------------------
    # MODE B: ÖZEL GÖREV TASARIMCISI (DRONLARA KENDİ GÖREVİNİ VER!)
    # -----------------------------------------------------------------------
    elif op_mode.startswith("🛠️"):
        policy_map = get_available_policies(is_swarm_benchmark=False)
        st.markdown(
            '<div class="gcs-brief"><b>Özel Görev Tasarımcısı:</b> '
            '1 ila 4 İHA için kendi görev zincirinizi satır satır tanımlayın '
            '(<code>waypoint</code>: rota, <code>pickup</code>: yük al, <code>deliver</code>: kargo bırak, '
            '<code>scan</code>: tarama, <code>inspect</code>: kule denetimi, <code>track_target</code>: hedef takip, '
            '<code>escort</code>: eskort, <code>land</code>: iniş — <b>land</b> satırındaki X/Y iniş pisti konumudur). '
            'Yeni görev eklemek için tablonun altındaki <b>+</b> satırına tıklayın!</div>',
            unsafe_allow_html=True,
        )

        cc1, cc2, cc3, cc4 = st.columns([1.1, 2.2, 1.3, 1.0])
        n_custom_drones = int(cc1.selectbox("🚁 İHA Sayısı", [1, 2, 3, 4], index=1))
        custom_pol_label = cc2.selectbox("🧠 Kontrol Modeli", list(policy_map.keys()), key="custom_pol")
        atmo_map = {"☀️ Gündüz": "day", "🌅 Gün Batımı": "sunset", "🌙 Gece": "night"}
        custom_atmo = cc3.selectbox("🌤️ Atmosfer", list(atmo_map.keys()), index=1, key="custom_atmo")
        custom_seed = int(cc4.number_input("🎲 Tohum", min_value=0, max_value=999999, value=42, step=1, key="custom_seed"))

        # Dünya ve Çevre Ayarları
        wc1, wc2, wc3, wc4, wc5, wc6 = st.columns(6)
        n_bldg = int(wc1.slider("🏢 Bina Sayısı", 0, 12, 5))
        n_mov = int(wc2.slider("🎈 Hareketli Engel", 0, 4, 1))
        n_nfz = int(wc3.slider("🚫 Yasak Bölge (NFZ)", 0, 3, 1))
        wind_x = float(wc4.slider("💨 Rüzgar X (m/s)", -6.0, 6.0, 1.5, 0.5))
        wind_y = float(wc5.slider("💨 Rüzgar Y (m/s)", -6.0, 6.0, -0.5, 0.5))
        act_pct_c = int(wc6.slider("🔧 Motor Gücü (%)", 60, 100, 100, 5))

        default_starts = [(-26.0, -22.0, 8.0), (-24.0, 22.0, 10.0), (24.0, -22.0, 11.0), (24.0, 22.0, 12.0)]
        default_pads = [(24.0, -20.0), (-22.0, -24.0), (24.0, 24.0), (-24.0, 24.0)]
        default_roles = ["Kargo & Tarama", "Arama & Kurtarma", "Denetim & Lojistik", "Hedef Önleme"]

        drone_tabs = st.tabs([f"🚁 İHA-{i + 1} Görevleri" for i in range(n_custom_drones)])
        custom_drone_configs: list[dict[str, Any]] = []
        valid_kinds = list(TASK_KIND_LABELS.keys())

        for d_idx, d_tab in enumerate(drone_tabs):
            with d_tab:
                dc1, dc2, dc3, dc4 = st.columns([1.6, 1.0, 1.0, 1.0])
                role_txt = dc1.text_input("Rol Adı", value=default_roles[d_idx], key=f"c_role_{d_idx}")
                sx = dc2.number_input("Başlangıç X (m)", -34.0, 34.0, default_starts[d_idx][0], 2.0, key=f"c_sx_{d_idx}")
                sy = dc3.number_input("Başlangıç Y (m)", -34.0, 34.0, default_starts[d_idx][1], 2.0, key=f"c_sy_{d_idx}")
                sz = dc4.number_input("Başlangıç Z (m)", 3.0, 25.0, default_starts[d_idx][2], 1.0, key=f"c_sz_{d_idx}")

                edited_df = st.data_editor(
                    _default_custom_tasks_df(d_idx),
                    key=f"c_tasks_ed_{d_idx}",
                    num_rows="dynamic",
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Görev Tipi": st.column_config.SelectboxColumn(
                            "Görev Tipi",
                            options=valid_kinds,
                            required=True,
                            help="waypoint, pickup, deliver, scan, inspect, track_target, escort, land",
                        ),
                        "Görev Adı": st.column_config.TextColumn("Görev Adı", default="Kontrol Noktası"),
                        "X (m)": st.column_config.NumberColumn("X (m)", min_value=-34.0, max_value=34.0, step=1.0, default=0.0, help="land görevinde iniş pisti X konumu"),
                        "Y (m)": st.column_config.NumberColumn("Y (m)", min_value=-34.0, max_value=34.0, step=1.0, default=0.0, help="land görevinde iniş pisti Y konumu"),
                        "İrtifa Z (m)": st.column_config.NumberColumn("İrtifa Z (m)", min_value=0.0, max_value=25.0, step=1.0, default=10.0),
                        "Bekleme (Adım)": st.column_config.NumberColumn("Bekleme (Adım)", min_value=1, max_value=120, step=2, default=12),
                    },
                )

                parsed_tasks: list[dict[str, Any]] = []
                fallback_pad = (default_pads[d_idx][0], default_pads[d_idx][1], 0.0)
                for _, row in edited_df.iterrows():
                    raw_kind = row.get("Görev Tipi")
                    k_str = str(raw_kind) if (raw_kind is not None and not pd.isna(raw_kind) and str(raw_kind) in TASK_KIND_LABELS) else "waypoint"
                    lbl = row.get("Görev Adı")
                    lbl_str = "" if (lbl is None or pd.isna(lbl)) else str(lbl)
                    rx = _safe_float(row.get("X (m)"), fallback_pad[0] if k_str == "land" else 0.0)
                    ry = _safe_float(row.get("Y (m)"), fallback_pad[1] if k_str == "land" else 0.0)
                    parsed_tasks.append(
                        {
                            "kind": k_str,
                            "label": lbl_str,
                            "x": rx,
                            "y": ry,
                            "z": _safe_float(row.get("İrtifa Z (m)"), 0.0 if k_str == "land" else 10.0),
                            "dwell_steps": _safe_int(row.get("Bekleme (Adım)"), 1 if k_str == "land" else 12),
                        }
                    )
                    if k_str == "land":
                        fallback_pad = (rx, ry, 0.0)

                custom_drone_configs.append(
                    {
                        "drone_id": f"İHA-{d_idx + 1}",
                        "role_name": role_txt,
                        "color": DRONE_COLORS[d_idx % len(DRONE_COLORS)],
                        "start_pos": (float(sx), float(sy), float(sz)),
                        "landing_pad": fallback_pad,
                        "tasks": parsed_tasks,
                    }
                )

        if st.button("🚀 Özel Görevi Çalıştır ve 3D İzle", type="primary", width="stretch"):
            kind, ckpt_path = policy_map[custom_pol_label]
            with st.spinner("Özel görev dünyası oluşturuluyor ve RL modeli çalıştırılıyor..."):
                pol, hl = build_policy(kind, ckpt_path, False, custom_seed)
                custom_bp = build_custom_mission(
                    name=f"🛠️ Özel {n_custom_drones}-İHA Operasyonu",
                    drone_configs=custom_drone_configs,
                    wind_mean=(wind_x, wind_y, 0.0),
                    wind_gust_std=0.8 if (abs(wind_x) + abs(wind_y)) > 0.5 else 0.0,
                    extra_static_obstacles=n_bldg,
                    extra_moving_obstacles=n_mov,
                    extra_nfzs=n_nfz,
                    actuator_scale=float(act_pct_c / 100.0),
                    atmosphere=atmo_map[custom_atmo],
                    max_steps=560,
                )
                st.session_state["sim_result"] = run_mission_episode(
                    blueprint=custom_bp,
                    policy=pol,
                    history_len=hl,
                    seed=custom_seed,
                    policy_name=custom_pol_label,
                    atmosphere=atmo_map[custom_atmo],
                    inter_uav_safety_shield=True,
                )
                st.session_state["sim_mp4_path"] = None

    # -----------------------------------------------------------------------
    # MODE C: STRES TESTİ MODU (E1–E8 ORİJİNAL BENCHMARK)
    # -----------------------------------------------------------------------
    else:
        bc1, bc2, bc3, bc4, bc5 = st.columns([1.15, 2.2, 1.75, 1.0, 0.95])
        with bc1:
            b_mode = st.radio("Ortam", ["Tek İHA (E1–E7)", "4-İHA Sürü (E1–E8)"], key="bench_mode")
            is_sw_b = b_mode.startswith("4-İHA")
        with bc2:
            b_pol_map = get_available_policies(is_swarm_benchmark=is_sw_b)
            b_pol_label = st.selectbox("Politika / Kontrolcü", list(b_pol_map.keys()), key="bench_pol")
        with bc3:
            b_scen = st.selectbox("Stres Senaryosu", list_scenarios(swarm=is_sw_b), key="bench_scen")
        with bc4:
            b_atmo_map = {"☀️ Gündüz": "day", "🌅 Gün Batımı": "sunset", "🌙 Gece": "night"}
            b_atmo = st.selectbox("Atmosfer", list(b_atmo_map.keys()), index=0, key="bench_atmo")
        with bc5:
            b_seed = int(st.number_input("Tohum", 0, 999999, 10000 if not is_sw_b else 20000, 1, key="bench_seed"))
            b_steps = int(st.slider("Adım", 100, 500, 400, 25, key="bench_steps"))

        if st.button("⚡ Stres Testini 3D WebGL'de Çalıştır", type="primary", width="stretch"):
            kind, ckpt_path = b_pol_map[b_pol_label]
            with st.spinner("Stres testi fizik simülasyonu çalıştırılıyor..."):
                pol, hl = build_policy(kind, ckpt_path, is_sw_b, b_seed)
                st.session_state["sim_result"] = run_benchmark_episode_for_web3d(
                    is_swarm=is_sw_b,
                    scenario=b_scen,
                    policy=pol,
                    history_len=hl,
                    seed=b_seed,
                    max_steps=b_steps,
                    policy_name=b_pol_label,
                    atmosphere=b_atmo_map[b_atmo],
                )
                st.session_state["sim_mp4_path"] = None

    # -----------------------------------------------------------------------
    # CANLI 3D WEBGL SAHNESİ & TELEMETRİ PANELİ
    # -----------------------------------------------------------------------
    sim_res = st.session_state.get("sim_result")
    if sim_res:
        summ = sim_res["summary"]
        is_mission_mode = sim_res["scene"].get("mode") == "mission"

        # KPI Üst Şeridi
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Operasyon Sonucu", "BAŞARILI ✅" if summ["success"] else "KISMİ ⚠️")
        if is_mission_mode:
            k2.metric("Tamamlanan Görev", f"{summ['tasks_completed']} / {summ['tasks_total']}")
            k3.metric("Uçuş Süresi", f"{summ['flight_time_s']:.1f} sn", help=f"Toplam {summ['steps']} fizik adımı")
            le = summ.get("mean_landing_error", float("nan"))
            k4.metric("Ort. İniş Hatası", f"{le:.2f} m" if np.isfinite(le) else "-")
            ms = summ.get("min_sep", float("nan"))
            k5.metric("Min Filo Ayrımı", f"{ms:.2f} m" if np.isfinite(ms) else "Tek İHA")
        else:
            k2.metric("Toplam Ödül", f"{summ.get('total_reward', 0.0):.1f}")
            k3.metric("Uçuş Süresi", f"{summ['flight_time_s']:.1f} sn", help=f"Toplam {summ['steps']} fizik adımı")
            if sim_res["scene"].get("mode") == "benchmark_swarm":
                k4.metric("Hedef Kaplama", f"%{summ.get('mean_coverage', 0.0) * 100:.1f}")
                ms = summ.get("min_sep", float("nan"))
                k5.metric("Min İHA Ayrımı", f"{ms:.2f} m" if np.isfinite(ms) else "-")
            else:
                k4.metric("Hedef Kilitleme", f"%{summ.get('track_ratio', 0.0) * 100:.1f}")
                le = summ.get("landing_error", float("nan"))
                k5.metric("İniş Hatası", f"{le:.2f} m" if np.isfinite(le) else "-")
        k6.metric("Çıkarım (CPU)", f"{summ.get('infer_ms', 0.0):.2f} ms")

        # Etkileşimli Gerçekçi 3D WebGL Sahnesi (60 FPS Three.js)
        html_3d = build_web3d_html(sim_res, height=690, autoplay=True, show_lidar_default=True)
        if hasattr(st, "iframe"):
            st.iframe(html_3d, width="stretch", height=702)
        else:
            components.html(html_3d, height=702, scrolling=False)

        # Alt Analiz Sekmeleri: Görev Günlüğü + Telemetri Grafikleri + MP4 Dışa Aktarım
        a_col1, a_col2 = st.columns([1.25, 1.0])
        with a_col1:
            if is_mission_mode and summ.get("per_drone"):
                st.markdown("#### 🚁 Filo Görev Raporu")
                st.dataframe(pd.DataFrame(summ["per_drone"]), width="stretch", hide_index=True)

            if is_mission_mode and summ.get("events"):
                with st.expander(f"📜 Canlı Görev Olay Günlüğü ({len(summ['events'])} olay)", expanded=True):
                    ev_df = pd.DataFrame(summ["events"]).rename(
                        columns={"step": "Adım", "time_s": "Zaman (sn)", "drone": "İHA", "event": "Olay"}
                    )
                    st.dataframe(ev_df, width="stretch", hide_index=True, height=210)
            elif not is_mission_mode:
                status_bits = []
                if summ.get("collided"):
                    status_bits.append("💥 Engel/Zemin Çarpışması")
                if summ.get("nfz_violated"):
                    status_bits.append("🚫 Yasak Bölge (NFZ) İhlali")
                if summ.get("out_of_bounds"):
                    status_bits.append("❌ Arena Dışına Çıkma")
                if summ.get("uav_collisions", 0) > 0:
                    status_bits.append(f"⚠️ İHA-İHA Teması ({summ['uav_collisions']})")
                if not status_bits:
                    status_bits.append("✅ Güvenlik ihlali olmadan uçuş tamamlandı.")
                st.info(" • ".join(status_bits))

        with a_col2:
            st.markdown("#### 📈 Uçuş Telemetri Grafikleri")
            ts = sim_res.get("telemetry_series", {})
            if ts.get("time_s"):
                chart_df = pd.DataFrame(
                    {
                        "Zaman (sn)": ts["time_s"],
                        "Ort. İrtifa (m)": ts["mean_altitude"],
                        "Ort. Hız (m/s)": ts["mean_speed"],
                        "Rüzgar (m/s)": ts["wind_speed"],
                    }
                ).set_index("Zaman (sn)")
                st.line_chart(chart_df, height=220, width="stretch")

            if st.button("🎥 Bu Uçuşu MP4 Video Olarak Dışa Aktar", width="stretch"):
                snaps = sim_res.get("render_snapshots", [])
                if snaps:
                    with st.spinner("2 Panelli (3D + 2D Radar) MP4 video işleniyor..."):
                        out_dir = Path(tempfile.gettempdir()) / "uav_rl_lab_live_videos"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        out_mp4 = out_dir / f"mission_{summ['steps']}_{summ['n_drones']}uav_{uuid.uuid4().hex[:8]}.mp4"
                        saved = export_snapshots_video(
                            snapshots=snaps,
                            out_path=out_mp4,
                            fps=15,
                            title=sim_res["scene"]["title"],
                            is_swarm=(summ["n_drones"] > 1),
                        )
                        st.session_state["sim_mp4_path"] = str(saved)

            if st.session_state.get("sim_mp4_path") and Path(st.session_state["sim_mp4_path"]).is_file():
                saved_media = Path(st.session_state["sim_mp4_path"])
                if saved_media.suffix.lower() == ".gif":
                    st.image(str(saved_media))
                else:
                    st.video(str(saved_media))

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
        st.dataframe(view_df[cols_show], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Final Karşılaştırma Grafikleri")
    g1, g2 = st.columns(2)
    p_single = ROOT / "reports" / "final_single_progression.png"
    p_heat = ROOT / "reports" / "single_progression" / "single_v1_to_v5_heatmap_success.png"
    p_swarm = ROOT / "reports" / "final_swarm_comparison.png"
    p_lat = ROOT / "reports" / "final_latency_tradeoff.png"
    if p_single.is_file():
        g1.image(str(p_single), caption="Tek İHA İteratif Gelişim (PD → v1 → v5)", width="stretch")
    if p_heat.is_file():
        g2.image(str(p_heat), caption="Tek İHA E1–E7 Başarı Oranı Isı Haritası", width="stretch")
    g3, g4 = st.columns(2)
    if p_swarm.is_file():
        g3.image(str(p_swarm), caption="4-İHA Sürü 4-Panelli Karşılaştırma (E1–E8)", width="stretch")
    if p_lat.is_file():
        g4.image(str(p_lat), caption="Gerçek Zamanlı Çıkarım Gecikmesi (100 Hz Eşiği)", width="stretch")

    fsum = load_final_summary()
    if fsum.get("paired_bootstrap_tests"):
        st.subheader("Eşleştirilmiş %95 Bootstrap İstatistiksel Testleri")
        st.dataframe(pd.DataFrame(fsum["paired_bootstrap_tests"]), width="stretch", hide_index=True)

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
                st.json(diff.get("metrics_diff", {}))

    st.divider()
    st.markdown("### Güvenli Geri Yükleme (Orijinal `experiments/` Değiştirilmez)")
    if exp_ids:
        rc1, rc2, rc3 = st.columns([2, 1, 2])
        rb_exp = rc1.selectbox("Geri Yüklenecek Deney", exp_ids, index=0)
        rb_ckpt = rc2.selectbox("Checkpoint", ["best.pt", "latest.pt"])
        rb_dest = rc3.text_input("Hedef Klasör", value=str(ROOT / "reports" / "manual_rollback" / rb_exp))
        if st.button("⏪ SHA-256 Doğrulamalı Geri Yükle", type="primary"):
            dest_raw = rb_dest.strip()
            try:
                if not dest_raw:
                    raise ValueError("Hedef klasör yolu boş olamaz.")
                dest_resolved = Path(dest_raw).resolve()
                exp_root_resolved = (ROOT / "experiments").resolve()
                if dest_resolved == ROOT.resolve():
                    raise ValueError("Hedef klasör proje kök dizini olamaz; ayrı bir alt klasör seçin.")
                if dest_resolved == exp_root_resolved or exp_root_resolved in dest_resolved.parents:
                    raise ValueError("Hedef klasör `experiments/` dizini veya alt klasörü olamaz.")
                info = rollback.restore_experiment(ROOT, rb_exp, dest_resolved, checkpoint=rb_ckpt)
                st.success(
                    f"Geri yükleme başarılı! Doğrulanan dosya sayısı: {info['restored_file_count']} | "
                    f"SHA-256: {'DOĞRULANDI ✅' if info['verified'] else 'HATA ❌'}"
                )
                st.code(info["checkpoint_path"])
            except (OSError, shutil.Error, ValueError, RuntimeError) as exc:
                st.error(f"Geri yükleme hatası: {exc}")
