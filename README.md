# UAV_RL_Lab — 3D Tek İHA ve 4 İHA İşbirlikçi Sürü Pekiştirmeli Öğrenme Laboratuvarı

**UAV_RL_Lab**, 3 boyutlu (3D) fizik tabanlı İHA kontrolü, 26 ışınlı 3D LiDAR algısı, engel/yasak bölge (NFZ) sakınması, hassas iniş ve 4 İHA'lı işbirlikçi sürü koordinasyonu için sıfırdan tasarlanmış, **CleanRL tarzı okunabilir PyTorch**, **Gymnasium** ve **PettingZoo** tabanlı uçtan uca bir Pekiştirmeli Öğrenme (Reinforcement Learning — RL) araştırma ve eğitim laboratuvarıdır.

Bu laboratuvar, özellikle **Google Colab Pro+ (A100 / L4 / T4 GPU)** üzerinde kalıcı Google Drive kayıt desteğiyle (kesinti sonrası kaldığı yerden devam — `resume=True`) ve yerel Linux/Mac/Windows Python ortamlarında sorunsuz çalışacak şekilde tasarlanmıştır.

---

## Temel Özellikler

- **Gerçekçi 3D Quadrotor Dinamiği (`envs/physics.py`):** Birinci dereceden aktüatör gecikmesi, hız/ivme sınırları, aerodinamik sürüklenme, irtifa gradyanlı Ornstein-Uhlenbeck (OU) türbülanslı rüzgar alanı, enerji ve kontrol sarsıntısı (jerk) takibi.
- **Vektörize 26 Işınlı 3D LiDAR:** 12 yatay (30° aralıkla), 6 yukarı (+30°), 6 aşağı (-30°), 1 tavan (+Z) ve 1 zemin (-Z) ışınıyla silindirik/küresel statik-hareketli engelleri, yasak bölgeleri (NFZ) ve arena duvarlarını yüksek hızda algılar.
- **Çift Görev Mimarisi:**
  - **Tek İHA (`SingleUAVEnv` — `gymnasium.Env`):** 50 boyutlu gözlem uzayı (`history_len` ile çerçeve yığınlama destekli), 4 boyutlu sürekli aksiyon (`[ax, ay, az, yaw_rate]`), 2 aşamalı görev (**Hedef Takibi → Hassas İniş**).
  - **4 İHA Sürü (`SwarmUAVEnv` — `pettingzoo.ParallelEnv`):** Ajan başına 78 boyutlu yerel gözlem (kendi kinematiği + ajan one-hot + 26-ışınlı LiDAR + en yakın 3 komşu + 4 devriye hedefi) ve CTDE eğitimi için **60 boyutlu merkezi küresel durum (`env.state()`)**.
- **CleanRL Tarzı Modern RL Algoritmaları (`src/uav_rl_lab/algos/`):**
  - **Tek İHA:** `PPO` (`mlp`, `res_ln_mlp`), `GRU-PPO` (bölüm-maskeli kesilmiş BPTT bellek), `SAC` (otomatik entropi sıcaklığı + Twin-Q), `TD3` (gecikmeli güncelleme + Target Policy Smoothing).
  - **4 İHA Sürü:** `IPPO` (yerel eleştirmen $V(o_i)$) ve `MAPPO` (CTDE — merkezi eleştirmen $V(s_{\text{global}})$, opsiyonel GRU bellek ve **Tek-İHA Şampiyonundan ağırlık transferi `transfer_from`**).
  - **Klasik Referanslar:** `RandomSinglePolicy`, `PDControllerSinglePolicy` (PD + LiDAR Yapay Potansiyel Alanı), `RandomSwarmPolicy`, `HeuristicSwarmPolicy`.
- **8 Senaryolu Sistematik Stres Testi Paketi (`eval/stress_suite.py`):** Sabit tohumlu çoklu bölüm değerlendirmesi, %95 bootstrap güven aralıkları (CI), zorluk ağırlıklı Genelleme Skoru (0–100), otomatik Türkçe hata modu teşhisi ve RL iyileştirme önerileri.
- **3D + 2D Taktik Video ve Yayın Kalitesinde Grafikler (`viz/`):** Yan yana 3D perspektif + 2D üstten taktik görünüm MP4/GIF kayıtları (`record_episode_video`), öğrenme eğrileri, stres testi ısı haritaları, %95 GA iterasyon ilerleme grafikleri ve 4 panelli sürü panosu.
- **Değiştirilemez Deney Takibi ve Güvenli Rollback (`utils/experiment.py` & `rollback.py`):** Her deney kendi değişmez klasörüne (`code_snapshot/`, `config.json`, `manifest.json`, atomik `latest.pt`/`best.pt`, `metrics.csv`, TensorBoard) kaydedilir; `rollback.py` ile deneyler arası fark (`diff`) alınabilir ve geçmiş herhangi bir deney SHA-256 doğrulamalı olarak geri yüklenebilir.

---

## 3D Tek İHA ve 4 İHA Sürü Gözlem / Aksiyon Mimarisi

| Özellik | Tek İHA (`SingleUAVEnv`) | 4 İHA Sürü (`SwarmUAVEnv`) |
| --- | --- | --- |
| **Arayüz** | `gymnasium.Env` | `pettingzoo.ParallelEnv` (`uav_0`..`uav_3`) |
| **Aksiyon Uzayı** | `Box(-1, 1, shape=(4,))` (`ax, ay, az, yaw_rate`) | Her ajan için `Box(-1, 1, shape=(4,))` |
| **Yerel Gözlem** | **50** boyut (`× history_len`) | Ajan başına **78** boyut |
| **Merkezi Durum (`state()`)** | — | **60** boyut (`7×4 ajan + 7×4 hedef + 3 rüzgar + 1 min_sep`) |
| **Görev Hedefi** | Hareketli hedefe kilitlen (`track`) → İniş pistine yumuşak in (`landing`) | 4 devriye hedefini eşzamanlı kapsa, güvenli ayrımı (`>= 3.0 m`) koru, çarpışmadan kaçın |
| **Desteklenen Politikalar** | `PD`, `PPO`, `GRU-PPO`, `SAC`, `TD3` | `Heuristic`, `IPPO`, `MAPPO`, `GRU-MAPPO + Transfer` |

---

## 8 Stres Testi Ortamı (`E1` – `E8`)

| Kod | Senaryo Adı | Kapsam | Zorluk / Test Edilen Dayanıklılık |
| --- | --- | --- | --- |
| **E1** | `E1_Calm_Standard` | Tek İHA & Sürü | Standart sakin 3D ortam: 6 statik engel, 1 NFZ, yörünge/devriye hedefi, sakin hava (eğitim referansı). |
| **E2** | `E2_Strong_Crosswind_Gust` | Tek İHA & Sürü | Güçlü yan rüzgar `(5.5, -2.5, 0) m/s` + yüksek OU sağanak türbülansı (`gust_std=2.8`). |
| **E3** | `E3_Dense_Moving_Obstacles` | Tek İHA & Sürü | 12 statik + 6 hareketli dinamik engel, 2 NFZ ve hafif rüzgar altında yoğun kaçınma. |
| **E4** | `E4_Evasive_Target` | Tek İHA & Sürü | İHA'dan aktif kaçınan, ani yan manevralar yapan yüksek hızlı (`3.8 m/s`) çevik hedef. |
| **E5** | `E5_Noisy_Delayed_Sensors` | Tek İHA & Sürü | Sensör gürültüsü (`std=0.05`) + **3 adımlık gözlem gecikmesi** (POMDP — bellek/GRU testi). |
| **E6** | `E6_Unseen_Canyon_Corridor` | Tek İHA & Sürü | Dağılım dışı (OOD) dar S-kıvrımlı kanyon koridoru, 14 statik + 2 hareketli engel ve NFZ kapısı. |
| **E7** | `E7_Actuator_Fault_Drag` | Tek İHA & Sürü | %35 itki kaybı (`actuator_scale=0.65`) ve yüksek aerodinamik sürüklenme (`drag_coeff=0.35`). |
| **E8** | `E8_Swarm_Tight_Crossing_Dropout` | Sadece 4 İHA Sürü | Dar merkez darboğazda karşıt şerit geçişi + **`uav_0` %65 aktüatör arızası** altında çarpışmasız koordinasyon. |

---

## Klasör Yapısı (Google Drive & Yerel)

Google Colab üzerinde çalışırken tüm proje kökünün `Google Drive > MyDrive/UAV_RL_Lab/` altında bulunması önerilir. Notebook'lar Drive bağlanamazsa (yerel çalışma) otomatik olarak yerel proje kökünü algılar.

```text
UAV_RL_Lab/
├── README.md                              # Bu rehber
├── pyproject.toml                         # Paket yapılandırması (uav-rl-lab)
├── requirements.txt                       # Bağımlılık listesi
├── rollback.py                            # Deney listeleme, diff ve SHA-256 güvenli geri yükleme CLI/API
├── configs/                               # 9 deney yapılandırma dosyası (YAML)
│   ├── single_v1_ppo.yaml                 # Tek İHA v1: Standart MLP PPO
│   ├── single_v1_sac.yaml                 # Tek İHA v1: Twin-Q SAC (otomatik entropi)
│   ├── single_v1_td3.yaml                 # Tek İHA v1: Twin-Q TD3 (gecikmeli aktör)
│   ├── single_v2_curriculum.yaml          # Tek İHA v2: Müfredat + Residual LayerNorm MLP + ödül şekillendirme
│   ├── single_v3_dr_gru.yaml              # Tek İHA v3: Domain Randomization + GRU-PPO
│   ├── single_v4_champion.yaml            # Tek İHA v4: Yüksek kapasiteli GRU-PPO Şampiyon
│   ├── swarm_v1_ippo.yaml                 # 4 İHA Sürü v1a: Yerel kritikli IPPO
│   ├── swarm_v1_mappo.yaml                # 4 İHA Sürü v1b: Merkezi kritikli MAPPO (CTDE)
│   └── swarm_v2_mappo_dr_transfer.yaml    # 4 İHA Sürü v2: GRU-MAPPO + Transfer + DR + Müfredat
├── notebooks/                             # 5 uçtan uca eğitim & analiz Colab notebook'u
│   ├── 00_Lab_Kurulum_ve_Ortam_Kesfi.ipynb
│   ├── 01_Tek_IHA_Baseline_PPO_SAC_TD3.ipynb
│   ├── 02_Tek_IHA_Stres_Testi_ve_Iteratif_Gelistirme.ipynb
│   ├── 03_4_IHA_Suru_IPPO_vs_MAPPO.ipynb
│   └── 04_Final_Karsilastirma_Raporu_ve_Rollback_Demo.ipynb
├── src/uav_rl_lab/                        # Ana Python paketi
│   ├── types.py                           # RewardConfig, ScenarioConfig, EvalEpisodeResult, ScenarioEvalSummary
│   ├── envs/                              # physics.py, scenarios.py, single_uav_env.py, swarm_uav_env.py
│   ├── algos/                             # networks.py, baselines.py, ppo.py, sac.py, td3.py, mappo.py
│   ├── eval/                              # stress_suite.py (bootstrap CI, teşhis, öneriler)
│   ├── viz/                               # renderer3d.py (3D+2D MP4/GIF), plots.py
│   └── utils/                             # experiment.py (ExperimentTracker, RNG yakalama)
├── tests/                                 # Birim, API ve smoke testleri (pytest)
├── experiments/                           # Değiştirilemez deney klasörleri (exp_001_..., exp_002_...)
│   └── exp_001_<algo>_<tag>/
│       ├── manifest.json                  # Deney kimliği, seed, parent_exp, git commit, GPU bilgisi
│       ├── config.json                    # Kullanılan kesin hiperparametre ve ödül yapılandırması
│       ├── code_snapshot/                 # Deney anındaki src/uav_rl_lab/*.py kaynak kod kopyası
│       ├── checkpoints/                   # latest.pt ve best.pt (atomik kayıt)
│       ├── logs/                          # metrics.csv ve tensorboard/
│       ├── eval_suite/                    # eval_report.json ve eval_summary.csv
│       └── videos/                        # Deneye ait 3D simülasyon videoları
├── champions/                             # Terfi ettirilen şampiyon modeller ve model kartları
│   ├── single_uav_champion.pt
│   ├── single_uav_champion_card.json
│   ├── swarm_uav_champion.pt
│   └── swarm_uav_champion_card.json
├── registry/                              # Merkezi deney denetim kayıtları
│   ├── experiment_registry.csv            # Tüm deneylerin özet metrik tablosu
│   └── CHANGELOG.md                       # Otomatik Türkçe deney değişiklik günlüğü
└── reports/                               # Referans raporları, ısı haritaları, final grafikleri ve videolar
```

---

## 5 Notebook ile Colab Pro+ Çalıştırma Akışı

1. **Drive'a Yükleme:** `UAV_RL_Lab` klasörünü Google Drive içindeki `MyDrive/UAV_RL_Lab/` konumuna yükleyin.
2. **Colab GPU Seçimi:** Notebook'ları Google Colab'da açın ve `Çalışma Zamanı > Çalışma zamanı türünü değiştir` menüsünden **A100**, **L4** veya **T4 GPU** seçin.
3. **Sıralı Çalıştırma:** Her notebook ilk hücresinde Drive'ı bağlar, yalnızca eksik paketleri tek komutla (`%pip install -q ...`) kurar, GPU hızına göre adım bütçesini otomatik ayarlar ve kesinti olursa `ExperimentTracker(..., resume=True)` ile `latest.pt` dosyasından kaldığı yerden devam eder.

| Sıra | Notebook | İçerik ve Temel Çıktılar | Tahmini Süre (A100/L4) |
| --- | --- | --- | --- |
| **00** | `00_Lab_Kurulum_ve_Ortam_Kesfi.ipynb` | Drive & GPU doğrulama, 3D fizik/LiDAR keşfi, `Random` vs `PD` (E1–E7) ve `RandomSwarm` vs `HeuristicSwarm` (E1–E8) referans testleri, ısı haritaları ve 3D MP4 videolar (`reports/videos/`). | ~3–5 dk |
| **01** | `01_Tek_IHA_Baseline_PPO_SAC_TD3.ipynb` | On-Policy PPO vs Off-Policy SAC & TD3 teorisi, `E1` üzerinde 3 temel modelin eğitimi, `E1–E7` stres testi karşılaştırması (%95 GA), öğrenme eğrileri, 3D MP4 videolar ve otomatik Türkçe hata teşhisi. | ~10–18 dk |
| **02** | `02_Tek_IHA_Stres_Testi_ve_Iteratif_Gelistirme.ipynb` | Teşhise dayalı iteratif geliştirme: **v2** (Müfredat + Res-LayerNorm MLP + ödül şekillendirme) → **v3** (Domain Randomization + GRU-PPO) → **v4** (Şampiyon GRU-PPO). `E1–E7` ilerleme grafikleri, zor senaryo videoları ve otomatik `champions/single_uav_champion.pt` terfisi. | ~14–20 dk |
| **03** | `03_4_IHA_Suru_IPPO_vs_MAPPO.ipynb` | Çok ajanlı RL (MARL) ve CTDE teorisi; **IPPO** (yerel eleştirmen) vs **MAPPO** (merkezi eleştirmen) vs **MAPPO + Tek-İHA Transfer + DR + Müfredat + GRU** eğitimi. `E1–E8` değerlendirmesi, 4 panelli sürü panosu, 4-İHA 3D videolar (`E1`, `E3`, `E8`) ve `champions/swarm_uav_champion.pt` terfisi. | ~14–20 dk |
| **04** | `04_Final_Karsilastirma_Raporu_ve_Rollback_Demo.ipynb` | `registry/` tam denetim tablosu, yayın kalitesinde final grafikleri (ilerleme, sürü, gecikme-doğruluk dengesi), eşleştirilmiş bootstrap istatistiksel anlamlılık testi, Şampiyon canlı telemetrisi ve `rollback.py` ile bit-düzeyinde geri yükleme demosu. | ~2–4 dk |

> **İpucu:** Notebook'ların ilk kod hücresindeki `USE_YAML_FULL_BUDGET = True` bayrağını açarak `configs/*.yaml` içindeki tam uzun soluklu eğitim adım sayılarına (`1.2M` Tek İHA / `900k` Sürü) tek satırla geçebilirsiniz.

---

## Yerel Kurulum ve Testler

Yerel makinede geliştirme ve doğrulama için:

```bash
cd UAV_RL_Lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Tüm birim, ortam, algoritma ve rollback testlerini çalıştır
pytest -v
```

---

## `rollback.py` Kullanımı (CLI ve Python API)

`experiments/` altındaki deney klasörleri **değiştirilemez (immutable)** olarak tasarlanmıştır. `rollback.py` hiçbir zaman orijinal deney verisini silmez veya değiştirmez; seçilen geçmiş deneyi kod anlık görüntüsü, yapılandırma, manifest ve checkpoint ile birlikte yeni bir hedef klasöre kopyalar ve **SHA-256** bütünlük doğrulaması yapar.

### Komut Satırı (CLI) Örnekleri

```bash
# 1. Kayıtlı tüm deneyleri, checkpointleri ve code_snapshot durumlarını listele
python rollback.py --list

# 2. İki deney arasındaki yapılandırma, manifest, kod ve metrik farklarını incele
python rollback.py --diff exp_001_ppo_single_v1_ppo exp_006_gru_ppo_single_v4_champion

# 3. Geçmiş bir deneyi güvenli, ayrı bir hedef klasöre SHA-256 doğrulamalı geri yükle
python rollback.py \
  --restore exp_001_ppo_single_v1_ppo \
  --target ./restored_v1_ppo \
  --checkpoint best.pt
```

### Python API Örneği

```python
from pathlib import Path
import rollback
from uav_rl_lab.algos import load_policy

ROOT = Path(".")

# Deneyleri listele
experiments = rollback.list_experiments(ROOT)
for exp in experiments:
    print(exp["exp_id"], exp["algo"], exp["checkpoints"])

# İki deney arası farkı al
diff = rollback.diff_experiments(ROOT, "exp_001_ppo_single_v1_ppo", "exp_006_gru_ppo_single_v4_champion")
print("Config farkları:", diff["config_diff"])
print("Metrik farkları:", diff["metrics_diff"])

# Güvenli geri yükleme (experiments/ içine yazılamaz)
info = rollback.restore_experiment(
    root_dir=ROOT,
    exp_id="exp_001_ppo_single_v1_ppo",
    target_dir=ROOT / "reports" / "rollback_demo_restore",
    checkpoint="best.pt",
)
assert info["verified"] is True

# Geri yüklenen modeli tek tip arayüzle çalıştır
restored_policy = load_policy(info["checkpoint_path"], device="cpu")
```

---

## Lisans ve Katkı

Bu laboratuvar eğitim, araştırma ve tekrarlanabilir RL mühendisliği uygulamaları için geliştirilmiştir. Her yeni iyileştirme önerisini yeni bir YAML yapılandırması ve `ExperimentTracker` kaydı ile izlemeniz önerilir.
