"""Three.js tabanlı gerçekçi, etkileşimli 3D WebGL İHA & Filo Simülatör Görselleştiricisi.

Yerel olarak paketlenmiş Three.js r147 (`assets/three.min.js`) kullanarak çevrimdışı
çalışabilen, 60 FPS ara-değerlemeli, gerçekçi gökyüzü/aydınlatma/bina/quadcopter/LiDAR/rüzgar
görselleştirmeli tek dosya HTML bileşeni üretir.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_THREE_JS_PATH = _ASSETS_DIR / "three.min.js"


@lru_cache(maxsize=1)
def _load_three_js() -> str:
    """Yerel Three.js r147 kütüphanesini önbellekli olarak yükle."""
    if _THREE_JS_PATH.is_file():
        return _THREE_JS_PATH.read_text(encoding="utf-8")
    return ""


def build_web3d_html(
    sim_data: dict[str, Any],
    height: int = 720,
    autoplay: bool = True,
    show_lidar_default: bool = True,
) -> str:
    """Simülasyon zaman çizelgesinden eksiksiz, etkileşimli 3D WebGL HTML belgesi üretir.

    Parametreler:
      - `sim_data`: `run_mission_episode()` veya `run_benchmark_episode_for_web3d()` çıktısı.
      - `height`: iframe/canvas yüksekliği (piksel).
      - `autoplay`: Yüklenir yüklenmez oynatmayı başlat.
      - `show_lidar_default`: 26-ışınlı 3D LiDAR görselleştirmesi başlangıç durumu.
    """
    three_src = _load_three_js()
    if three_src:
        three_tag = f"<script>{three_src}</script>"
    else:
        three_tag = '<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>'

    payload = {
        "scene": sim_data["scene"],
        "frames": sim_data["frames"],
        "autoplay": bool(autoplay),
        "show_lidar": bool(show_lidar_default),
    }
    # HTML <script> içi güvenli JSON serileştirme
    safe_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}
  html, body {{
    width: 100%; height: {int(height)}px; overflow: hidden;
    background: #020617; font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #f8fafc;
  }}
  #viewport {{
    position: relative; width: 100%; height: 100%; overflow: hidden;
    border-radius: 14px; border: 1px solid rgba(148, 163, 184, 0.22);
    background: #07101f;
  }}
  canvas#gl {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas#gl:active {{ cursor: grabbing; }}

  .glass {{
    background: rgba(10, 18, 34, 0.74);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 11px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.36);
  }}

  /* Top-Left Header & Camera Bar */
  #hud-top-left {{
    position: absolute; top: 10px; left: 10px; z-index: 10;
    display: flex; flex-direction: column; gap: 5px; max-width: 65%;
  }}
  #title-card {{ padding: 7px 11px; }}
  #title-main {{ font-size: 13px; font-weight: 700; letter-spacing: 0.2px; color: #f8fafc; }}
  #title-sub {{ font-size: 10.5px; color: #94a3b8; margin-top: 1px; }}

  .btn-row {{ display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }}
  .hud-btn {{
    background: rgba(15, 23, 42, 0.80); color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 7px;
    padding: 3.5px 7.5px; font-size: 10.5px; font-weight: 600; cursor: pointer;
    transition: all 0.14s ease; white-space: nowrap;
  }}
  .hud-btn:hover {{ background: rgba(30, 41, 59, 0.95); color: #ffffff; border-color: rgba(56, 189, 248, 0.55); }}
  .hud-btn.active {{
    background: linear-gradient(135deg, #0284c7, #2563eb);
    color: #ffffff; border-color: #38bdf8; box-shadow: 0 0 10px rgba(56, 189, 248, 0.35);
  }}
  .hud-select {{
    background: rgba(15, 23, 42, 0.86); color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.3); border-radius: 7px;
    padding: 3.5px 7px; font-size: 10.5px; font-weight: 600; cursor: pointer; outline: none;
    max-width: 170px;
  }}

  /* FPV Pilot Reticle Overlay */
  #fpv-reticle {{
    position: absolute; inset: 0; z-index: 8; pointer-events: none;
    display: none; align-items: center; justify-content: center;
  }}
  #fpv-reticle.visible {{ display: flex; }}
  .fpv-ring {{
    width: 170px; height: 170px; border-radius: 50%;
    border: 1.5px dashed rgba(56, 189, 248, 0.45);
    position: relative; display: flex; align-items: center; justify-content: center;
  }}
  .fpv-cross-h {{ position: absolute; width: 38px; height: 1.5px; background: rgba(56, 189, 248, 0.85); }}
  .fpv-cross-v {{ position: absolute; width: 1.5px; height: 38px; background: rgba(56, 189, 248, 0.85); }}
  .fpv-dot {{ width: 5px; height: 5px; border-radius: 50%; background: #34d399; box-shadow: 0 0 8px #34d399; }}
  .fpv-badge {{
    position: absolute; top: calc(50% + 96px); left: 50%; transform: translateX(-50%);
    font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 10.5px; font-weight: 700;
    color: #38bdf8; background: rgba(2, 6, 23, 0.76); border: 1px solid rgba(56, 189, 248, 0.48);
    padding: 3px 11px; border-radius: 99px; letter-spacing: 0.6px; white-space: nowrap;
  }}

  /* Event Toast Banner */
  #event-toast {{
    position: absolute; top: 134px; left: 50%; transform: translateX(-50%);
    z-index: 14; padding: 6px 14px; font-size: 11.5px; font-weight: 600;
    color: #ecfeff; border-color: rgba(56, 189, 248, 0.55);
    opacity: 0; pointer-events: none; transition: opacity 0.28s ease;
    white-space: nowrap; max-width: 48%; overflow: hidden; text-overflow: ellipsis;
  }}
  #event-toast.visible {{ opacity: 1; }}

  /* Top-Right Telemetry & Mission Checklist */
  #hud-top-right {{
    position: absolute; top: 12px; right: 12px; z-index: 10;
    width: 248px; display: flex; flex-direction: column; gap: 8px;
  }}
  #tel-card {{ padding: 10px 12px; }}
  .tel-header {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; font-weight: 700; margin-bottom: 7px;
    padding-bottom: 5px; border-bottom: 1px solid rgba(148, 163, 184, 0.2);
  }}
  .status-pill {{
    font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 99px;
    background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4);
  }}
  .status-pill.warn {{ background: rgba(245, 158, 11, 0.22); color: #fbbf24; border-color: rgba(251, 191, 36, 0.5); }}
  .status-pill.danger {{ background: rgba(239, 68, 68, 0.25); color: #f87171; border-color: rgba(248, 113, 113, 0.5); }}

  .tel-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .tel-cell {{
    background: rgba(15, 23, 42, 0.62); border-radius: 7px; padding: 5px 7px;
    border: 1px solid rgba(148, 163, 184, 0.14);
  }}
  .tel-k {{ font-size: 9.5px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.3px; }}
  .tel-v {{ font-size: 12.5px; font-weight: 700; color: #f8fafc; margin-top: 1px; }}

  .bar-wrap {{ margin-top: 7px; }}
  .bar-label {{ display: flex; justify-content: space-between; font-size: 10px; color: #94a3b8; margin-bottom: 3px; }}
  .bar-bg {{ width: 100%; height: 6px; background: rgba(30, 41, 59, 0.9); border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; width: 100%; border-radius: 99px; background: linear-gradient(90deg, #22c55e, #38bdf8); transition: width 0.12s linear; }}

  #task-card {{ padding: 9px 11px; max-height: 225px; overflow-y: auto; }}
  #task-card::-webkit-scrollbar {{ width: 4px; }}
  #task-card::-webkit-scrollbar-thumb {{ background: rgba(148, 163, 184, 0.35); border-radius: 4px; }}
  .task-item {{
    display: flex; align-items: center; gap: 6px; font-size: 10.8px;
    padding: 4px 6px; border-radius: 6px; margin-bottom: 3px;
    background: rgba(15, 23, 42, 0.45); color: #cbd5e1;
  }}
  .task-item.active {{
    background: rgba(14, 165, 233, 0.22); color: #f8fafc;
    border: 1px solid rgba(56, 189, 248, 0.45); font-weight: 600;
  }}
  .task-item.done {{ color: #86efac; background: rgba(22, 163, 74, 0.15); }}
  .task-dot {{ font-size: 11px; flex-shrink: 0; }}
  .task-text {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }}

  /* Bottom-Right 2D Mini-Radar */
  #radar-box {{
    position: absolute; bottom: 72px; right: 12px; z-index: 10;
    padding: 6px; width: 158px; height: 174px;
    display: flex; flex-direction: column; align-items: center;
  }}
  #radar-title {{ font-size: 10px; font-weight: 700; color: #94a3b8; letter-spacing: 0.4px; margin-bottom: 4px; width: 100%; display: flex; justify-content: space-between; }}
  canvas#radar {{ width: 144px; height: 144px; border-radius: 8px; background: #040b16; border: 1px solid rgba(56, 189, 248, 0.28); }}

  /* Bottom Playback Dock */
  #dock {{
    position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%);
    z-index: 12; width: min(94%, 860px); padding: 8px 14px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .dock-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  #timeline {{
    flex: 1; min-width: 160px; accent-color: #38bdf8; cursor: pointer; height: 5px;
  }}
  #time-label {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px; color: #e2e8f0; min-width: 92px; text-align: right;
  }}
  .hint-chip {{
    position: absolute; bottom: 72px; left: 12px; z-index: 10;
    padding: 6px 10px; font-size: 10.5px; color: #94a3b8;
  }}
  @media (max-width: 780px) {{
    #hud-top-right {{ width: 205px; }}
    .hint-chip {{ display: none; }}
    #radar-box {{ width: 130px; height: 146px; }}
    canvas#radar {{ width: 116px; height: 116px; }}
  }}
  @media (max-width: 640px) {{
    #hud-top-left {{ max-width: calc(100% - 210px); }}
    #hud-top-right {{ width: 174px; }}
    #radar-box {{ display: none; }}
  }}
</style>
</head>
<body>
<div id="viewport">
  <canvas id="gl"></canvas>

  <div id="hud-top-left">
    <div id="title-card" class="glass">
      <div id="title-main">UAV_RL_Lab 3D Simülatör</div>
      <div id="title-sub">Yükleniyor...</div>
    </div>
    <div class="btn-row">
      <button class="hud-btn active" data-cam="orbit">🌐 Serbest</button>
      <button class="hud-btn" data-cam="chase">🎥 Takip</button>
      <button class="hud-btn" data-cam="fpv">🥽 FPV</button>
      <button class="hud-btn" data-cam="top">🗺️ Üstten</button>
      <button class="hud-btn" data-cam="cinema">🎬 Sinematik</button>
      <select id="focus-drone" class="hud-select" title="Odaklanılacak İHA"></select>
    </div>
    <div class="btn-row">
      <button class="hud-btn" data-atmo="day">☀️ Gündüz</button>
      <button class="hud-btn" data-atmo="sunset">🌅 Gün Batımı</button>
      <button class="hud-btn" data-atmo="night">🌙 Gece</button>
      <button class="hud-btn active" id="btn-lidar">📡 LiDAR</button>
      <button class="hud-btn active" id="btn-trails">〰️ İzler</button>
      <button class="hud-btn active" id="btn-wind">💨 Rüzgar</button>
      <button class="hud-btn active" id="btn-markers">📍 Görevler</button>
    </div>
  </div>

  <div id="event-toast" class="glass"></div>
  <div id="fpv-reticle">
    <div class="fpv-ring">
      <div class="fpv-cross-h"></div>
      <div class="fpv-cross-v"></div>
      <div class="fpv-dot"></div>
    </div>
    <div class="fpv-badge" id="fpv-badge-txt">FPV GİMBAL • CANLI</div>
  </div>

  <div id="hud-top-right">
    <div id="tel-card" class="glass">
      <div class="tel-header">
        <span id="tel-drone-name">İHA-1 Telemetri</span>
        <span id="tel-status" class="status-pill">TEMİZ</span>
      </div>
      <div class="tel-grid">
        <div class="tel-cell"><div class="tel-k">Hız</div><div class="tel-v" id="v-speed">0.0 m/s</div></div>
        <div class="tel-cell"><div class="tel-k">İrtifa</div><div class="tel-v" id="v-alt">0.0 m</div></div>
        <div class="tel-cell"><div class="tel-k">Hedef Mesafe</div><div class="tel-v" id="v-dist">0.0 m</div></div>
        <div class="tel-cell"><div class="tel-k">Rüzgar</div><div class="tel-v" id="v-wind">0.0 m/s</div></div>
        <div class="tel-cell"><div class="tel-k">LiDAR En Yakın</div><div class="tel-v" id="v-lidar">20.0 m</div></div>
        <div class="tel-cell"><div class="tel-k" id="k-extra">Min Ayrım</div><div class="tel-v" id="v-extra">-</div></div>
      </div>
      <div class="bar-wrap">
        <div class="bar-label"><span>Batarya / Enerji</span><span id="v-batt">%100</span></div>
        <div class="bar-bg"><div class="bar-fill" id="batt-bar"></div></div>
      </div>
    </div>

    <div id="task-card" class="glass">
      <div class="tel-header" style="margin-bottom:5px;">
        <span>📋 Aktif Görev Listesi</span>
        <span id="task-counter" style="color:#38bdf8;font-size:11px;">0/0</span>
      </div>
      <div id="task-list"></div>
    </div>
  </div>

  <div class="hint-chip glass">🖱️ Sol Sürükle: Döndür • Sağ Sürükle: Kaydır • Tekerlek: Yakınlaştır • Space: Oynat/Duraklat</div>

  <div id="radar-box" class="glass">
    <div id="radar-title"><span>RADAR 2D</span><span id="radar-scale">80×80m</span></div>
    <canvas id="radar" width="144" height="144"></canvas>
  </div>

  <div id="dock" class="glass">
    <div class="dock-row">
      <button class="hud-btn active" id="btn-play">⏸ Duraklat</button>
      <button class="hud-btn" id="btn-restart">⏮ Başa Al</button>
      <select id="speed-sel" class="hud-select" title="Oynatma Hızı">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="1.5">1.5x</option>
        <option value="2">2.0x</option>
        <option value="4">4.0x</option>
      </select>
      <input type="range" id="timeline" min="0" max="1" step="0.05" value="0" />
      <span id="time-label">0.0s / 0.0s</span>
    </div>
  </div>
</div>

{three_tag}
<script>
(() => {{
  const DATA = {safe_json};
  const SCENE = DATA.scene;
  const FRAMES = DATA.frames || [];
  const canvas = document.getElementById("gl");

  if (typeof THREE === "undefined") {{
    document.getElementById("title-sub").textContent = "Three.js yüklenemedi — WebGL tarayıcı desteğini kontrol edin.";
    return;
  }}
  if (!FRAMES.length) {{
    document.getElementById("title-sub").textContent = "Gösterilecek simülasyon karesi bulunamadı.";
    return;
  }}

  // Koordinat dönüşümü: Fizik (X, Y, Z_yukarı) -> Three.js (x=X, y=Z, z=-Y)
  const p2t = (x, y, z) => new THREE.Vector3(x, z, -y);
  const lerp = (a, b, t) => a + (b - a) * t;
  const lerpAngle = (a, b, t) => {{
    let d = ((b - a + Math.PI) % (2 * Math.PI)) - Math.PI;
    if (d < -Math.PI) d += 2 * Math.PI;
    return a + d * t;
  }};

  const H = SCENE.arena_half_size || 40;
  const ZMAX = SCENE.arena_height || 30;
  const DT = SCENE.dt || 0.1;
  const LIDAR_RANGE = SCENE.lidar_max_range || 20;
  const LIDAR_DIRS = SCENE.lidar_dirs || [];
  const DRONES_META = SCENE.drones || [];
  const N_DRONES = DRONES_META.length;

  document.getElementById("title-main").textContent = SCENE.title || "UAV_RL_Lab 3D Simülatör";
  document.getElementById("title-sub").textContent = SCENE.subtitle || "";
  document.getElementById("radar-scale").textContent = `${{Math.round(H * 2)}}×${{Math.round(H * 2)}}m`;

  // Focus drone selector
  const focusSel = document.getElementById("focus-drone");
  DRONES_META.forEach((d, idx) => {{
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${{d.id}} (${{d.role}})`;
    focusSel.appendChild(opt);
  }});
  if (N_DRONES > 1) {{
    const optAll = document.createElement("option");
    optAll.value = "-1";
    optAll.textContent = "🚁 Tüm Filo Merkezi";
    focusSel.insertBefore(optAll, focusSel.firstChild);
    focusSel.value = "-1";
  }}

  // WebGL Renderer
  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, powerPreference: "high-performance" }});
  }} catch (e) {{
    document.getElementById("title-sub").textContent = "WebGL bağlamı başlatılamadı: " + e;
    return;
  }}
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(52, 16 / 9, 0.25, 520);

  function resize() {{
    const w = canvas.parentElement.clientWidth || 960;
    const h = canvas.parentElement.clientHeight || {int(height)};
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  }}
  resize();
  window.addEventListener("resize", resize);

  // ---------------- PROCEDURAL TEXTURES ----------------
  function makeSkyTexture(mode) {{
    const c = document.createElement("canvas");
    c.width = 512; c.height = 512;
    const ctx = c.getContext("2d");
    const g = ctx.createLinearGradient(0, 0, 0, 512);
    if (mode === "night") {{
      g.addColorStop(0.0, "#020617");
      g.addColorStop(0.45, "#0b1530");
      g.addColorStop(0.74, "#172554");
      g.addColorStop(0.88, "#1e293b");
      g.addColorStop(1.0, "#0f172a");
    }} else if (mode === "sunset") {{
      g.addColorStop(0.0, "#172554");
      g.addColorStop(0.32, "#4c1d95");
      g.addColorStop(0.56, "#be185d");
      g.addColorStop(0.74, "#f97316");
      g.addColorStop(0.86, "#fde68a");
      g.addColorStop(1.0, "#334155");
    }} else {{
      g.addColorStop(0.0, "#1d4ed8");
      g.addColorStop(0.38, "#3b82f6");
      g.addColorStop(0.68, "#93c5fd");
      g.addColorStop(0.84, "#e0f2fe");
      g.addColorStop(1.0, "#94a3b8");
    }}
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 512, 512);

    if (mode === "night") {{
      // Starfield
      for (let i = 0; i < 420; i++) {{
        const sx = (i * 197.3) % 512;
        const sy = ((i * 73.1) % 290);
        const r = (i % 7 === 0) ? 1.4 : 0.8;
        ctx.fillStyle = `rgba(248, 250, 252, ${{0.35 + (i % 5) * 0.14}})`;
        ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
      }}
    }} else {{
      // Soft atmospheric clouds
      ctx.fillStyle = mode === "sunset" ? "rgba(255, 224, 178, 0.16)" : "rgba(255, 255, 255, 0.22)";
      for (let i = 0; i < 26; i++) {{
        const cx = (i * 89) % 512;
        const cy = 175 + (i * 37) % 150;
        const rx = 38 + (i % 4) * 20;
        const ry = 10 + (i % 3) * 6;
        ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2); ctx.fill();
      }}
    }}
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    return tex;
  }}

  function makeGroundTexture(mode) {{
    const c = document.createElement("canvas");
    c.width = 1024; c.height = 1024;
    const ctx = c.getContext("2d");

    // Base realistic terrain color
    ctx.fillStyle = mode === "night" ? "#0f172a" : (mode === "sunset" ? "#2d3a2c" : "#3a5238");
    ctx.fillRect(0, 0, 1024, 1024);

    // Organic terrain texture patches
    for (let i = 0; i < 460; i++) {{
      const x = (i * 137.5) % 1024;
      const y = (i * 293.7) % 1024;
      const r = 18 + (i % 7) * 14;
      ctx.fillStyle = mode === "night"
        ? (i % 2 === 0 ? "rgba(30, 41, 59, 0.32)" : "rgba(15, 23, 42, 0.35)")
        : (i % 2 === 0 ? "rgba(74, 102, 66, 0.28)" : "rgba(44, 66, 42, 0.25)");
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    }}

    // Urban / Airfield Asphalt Apron inside the arena
    const padPx = 64;
    ctx.fillStyle = mode === "night" ? "#111b2e" : (mode === "sunset" ? "#2c3440" : "#3b434f");
    ctx.fillRect(padPx, padPx, 1024 - 2 * padPx, 1024 - 2 * padPx);

    // Subtle concrete block tiles
    ctx.strokeStyle = mode === "night" ? "rgba(56, 189, 248, 0.14)" : "rgba(226, 232, 240, 0.14)";
    ctx.lineWidth = 1.5;
    const step = (1024 - 2 * padPx) / 8;
    for (let i = 0; i <= 8; i++) {{
      const p = padPx + i * step;
      ctx.beginPath(); ctx.moveTo(p, padPx); ctx.lineTo(p, 1024 - padPx); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padPx, p); ctx.lineTo(1024 - padPx, p); ctx.stroke();
    }}

    // Subtle asphalt cross roads
    ctx.fillStyle = mode === "night" ? "rgba(15, 23, 42, 0.72)" : "rgba(30, 36, 44, 0.62)";
    ctx.fillRect(486, padPx, 52, 1024 - 2 * padPx);
    ctx.fillRect(padPx, 486, 1024 - 2 * padPx, 52);

    // Road dashed centerline markings
    ctx.strokeStyle = mode === "night" ? "rgba(250, 204, 21, 0.55)" : "rgba(253, 224, 71, 0.65)";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([14, 14]);
    ctx.beginPath(); ctx.moveTo(512, padPx); ctx.lineTo(512, 1024 - padPx); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padPx, 512); ctx.lineTo(1024 - padPx, 512); ctx.stroke();
    ctx.setLineDash([]);

    // Range rings
    ctx.strokeStyle = mode === "night" ? "rgba(56, 189, 248, 0.22)" : "rgba(255, 255, 255, 0.18)";
    ctx.lineWidth = 2;
    [130, 260, 390].forEach(rad => {{
      ctx.beginPath(); ctx.arc(512, 512, rad, 0, Math.PI * 2); ctx.stroke();
    }});

    // Crisp outer safety perimeter stripe
    ctx.strokeStyle = mode === "night" ? "#38bdf8" : "#facc15";
    ctx.lineWidth = 5;
    ctx.strokeRect(padPx, padPx, 1024 - 2 * padPx, 1024 - 2 * padPx);

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 8;
    tex.needsUpdate = true;
    return tex;
  }}

  function makeBuildingTexture(style, isLit) {{
    const c = document.createElement("canvas");
    c.width = 512; c.height = 1024;
    const ctx = c.getContext("2d");

    if (style === "industrial") {{
      ctx.fillStyle = "#475569";
      ctx.fillRect(0, 0, 512, 1024);
      for (let y = 0; y < 1024; y += 44) {{
        ctx.fillStyle = (Math.floor(y / 44) % 2 === 0) ? "#334155" : "#526074";
        ctx.fillRect(0, y, 512, 38);
        ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
        ctx.fillRect(0, y + 38, 512, 6);
      }}
      // Vertical steel ribs
      ctx.fillStyle = "rgba(15, 23, 42, 0.25)";
      for (let x = 0; x < 512; x += 64) ctx.fillRect(x, 0, 6, 950);
      // Hazard stripe at bottom
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(0, 956, 512, 68);
      ctx.fillStyle = "#0f172a";
      for (let x = -60; x < 580; x += 48) {{
        ctx.beginPath();
        ctx.moveTo(x, 1024); ctx.lineTo(x + 24, 1024);
        ctx.lineTo(x + 54, 956); ctx.lineTo(x + 30, 956);
        ctx.closePath(); ctx.fill();
      }}
    }} else if (style === "tower") {{
      ctx.fillStyle = "#64748b";
      ctx.fillRect(0, 0, 512, 1024);
      for (let y = 0; y < 1024; y += 96) {{
        ctx.fillStyle = (Math.floor(y / 96) % 2 === 0) ? "#f1f5f9" : "#dc2626";
        ctx.fillRect(0, y, 512, 32);
      }}
      ctx.strokeStyle = "rgba(15, 23, 42, 0.45)";
      ctx.lineWidth = 4;
      for (let x = 0; x < 512; x += 64) {{
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 1024); ctx.stroke();
      }}
      // Cross-bracing X lattice pattern
      ctx.strokeStyle = "rgba(248, 250, 252, 0.32)";
      ctx.lineWidth = 3;
      for (let y = 0; y < 1024; y += 96) {{
        for (let x = 0; x < 512; x += 128) {{
          ctx.beginPath();
          ctx.moveTo(x, y); ctx.lineTo(x + 128, y + 96);
          ctx.moveTo(x + 128, y); ctx.lineTo(x, y + 96);
          ctx.stroke();
        }}
      }}
    }} else {{
      // Architectural high-rise glass / concrete office facade
      const baseBg = style === "skyscraper" ? "#162032" : "#2b3648";
      ctx.fillStyle = baseBg;
      ctx.fillRect(0, 0, 512, 1024);
      const cols = style === "skyscraper" ? 12 : 8;
      const rows = style === "skyscraper" ? 26 : 18;
      const cw = 512 / cols, rh = 1024 / rows;
      for (let r = 0; r < rows; r++) {{
        // Concrete floor spandrel band
        ctx.fillStyle = style === "skyscraper" ? "#0f172a" : "#1e293b";
        ctx.fillRect(0, r * rh, 512, 6);
        for (let col = 0; col < cols; col++) {{
          const seed = (r * 37 + col * 23 + (style === "skyscraper" ? 5 : 1)) % 13;
          let winColor;
          if (isLit) {{
            if (seed < 4) winColor = "#fef08a";
            else if (seed < 7) winColor = "#93c5fd";
            else if (seed < 9) winColor = "#fdba74";
            else winColor = "#0b1322";
          }} else {{
            if (style === "skyscraper") {{
              winColor = (seed % 4 === 0) ? "#7dd3fc" : ((seed % 2 === 0) ? "#38bdf8" : "#1e3a5f");
            }} else {{
              winColor = (seed % 3 === 0) ? "#94a3b8" : "#475569";
            }}
          }}
          ctx.fillStyle = winColor;
          ctx.fillRect(col * cw + 5, r * rh + 9, cw - 10, rh - 14);
          // Subtle glass mullion highlight
          ctx.fillStyle = "rgba(255, 255, 255, 0.12)";
          ctx.fillRect(col * cw + 5, r * rh + 9, 3, rh - 14);
        }}
      }}
    }}
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.repeat.set(style === "skyscraper" ? 2.5 : 2.0, 1.0);
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return tex;
  }}

  function makeGlowHaloTexture(hexColor = "#ff3b30") {{
    const c = document.createElement("canvas");
    c.width = 64; c.height = 64;
    const ctx = c.getContext("2d");
    const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
    g.addColorStop(0.0, "#ffffff");
    g.addColorStop(0.25, hexColor);
    g.addColorStop(1.0, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 64);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    return tex;
  }}
  const redHaloTex = makeGlowHaloTexture("#ff3b30");
  const warmLampTex = makeGlowHaloTexture("#fde68a");

  function makeHelipadTexture(labelText) {{
    const c = document.createElement("canvas");
    c.width = 256; c.height = 256;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#1e293b";
    ctx.beginPath(); ctx.arc(128, 128, 124, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 10;
    ctx.beginPath(); ctx.arc(128, 128, 108, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "rgba(52, 211, 153, 0.7)";
    ctx.lineWidth = 4;
    ctx.setLineDash([12, 10]);
    ctx.beginPath(); ctx.arc(128, 128, 92, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "900 106px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("H", 128, 126);
    if (labelText) {{
      ctx.fillStyle = "#fde047";
      ctx.font = "700 22px monospace";
      ctx.fillText(labelText, 128, 206);
    }}
    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return tex;
  }}

  function makeSpriteLabel(text, bgColor = "rgba(15,23,42,0.82)", textColor = "#f8fafc", worldHeight = 1.05, depthTest = true) {{
    const raw = String(text || "").trim();
    const display = raw.length > 28 ? raw.slice(0, 27).trimEnd() + "…" : raw;
    const c = document.createElement("canvas");
    const fontStr = "700 22px sans-serif";
    const tmpCtx = c.getContext("2d");
    tmpCtx.font = fontStr;
    const textW = Math.ceil((tmpCtx.measureText ? tmpCtx.measureText(display).width : display.length * 13) || (display.length * 13));
    const cw = Math.min(512, Math.max(150, textW + 38));
    const ch = 60;
    c.width = cw; c.height = ch;
    const ctx = c.getContext("2d");
    ctx.fillStyle = bgColor;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(4, 6, cw - 8, ch - 12, 12);
    else ctx.fillRect(4, 6, cw - 8, ch - 12);
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = textColor;
    ctx.font = fontStr;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(display, cw * 0.5, ch * 0.5 + 1, cw - 24);
    const tex = new THREE.CanvasTexture(c);
    tex.needsUpdate = true;
    const mat = new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest, depthWrite: false }});
    const sp = new THREE.Sprite(mat);
    sp.scale.set(worldHeight * (cw / ch), worldHeight, 1);
    return sp;
  }}

  // ---------------- SKY & LIGHTING ----------------
  const skyGeo = new THREE.SphereGeometry(260, 32, 24);
  const skyMat = new THREE.MeshBasicMaterial({{ side: THREE.BackSide, depthWrite: false }});
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  scene.add(skyDome);

  const hemiLight = new THREE.HemisphereLight(0x93c5fd, 0x3f6212, 0.72);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xfff7ed, 1.35);
  sunLight.position.set(48, 72, 36);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 2048;
  sunLight.shadow.mapSize.height = 2048;
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 200;
  sunLight.shadow.camera.left = -48;
  sunLight.shadow.camera.right = 48;
  sunLight.shadow.camera.top = 48;
  sunLight.shadow.camera.bottom = -48;
  sunLight.shadow.bias = -0.0004;
  scene.add(sunLight);

  const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.35);
  rimLight.position.set(-45, 30, -40);
  scene.add(rimLight);

  // Outer terrain horizon & active arena ground
  const outerGroundMat = new THREE.MeshStandardMaterial({{ color: 0x2a3b2c, roughness: 0.95, metalness: 0.02 }});
  const outerGround = new THREE.Mesh(new THREE.PlaneGeometry(460, 460), outerGroundMat);
  outerGround.rotation.x = -Math.PI / 2;
  outerGround.position.y = -0.08;
  outerGround.receiveShadow = true;
  scene.add(outerGround);

  const arenaGroundMat = new THREE.MeshStandardMaterial({{ roughness: 0.86, metalness: 0.08 }});
  const arenaGround = new THREE.Mesh(new THREE.PlaneGeometry(H * (16 / 7), H * (16 / 7)), arenaGroundMat);
  arenaGround.rotation.x = -Math.PI / 2;
  arenaGround.position.y = 0.0;
  arenaGround.receiveShadow = true;
  scene.add(arenaGround);

  // Distant decorative city skyline silhouette (with lit night/sunset windows) outside arena
  const skylineGroup = new THREE.Group();
  const skylineMat = new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.72, metalness: 0.25 }});
  for (let i = 0; i < 48; i++) {{
    const ang = (i / 48) * Math.PI * 2;
    const dist = H * 1.56 + ((i * 29) % 30);
    const w = 5.5 + (i % 5) * 2.5;
    const d = 5.5 + ((i + 2) % 4) * 2.5;
    const bh = 10 + ((i * 19) % 28);
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, bh, d), skylineMat);
    m.position.set(Math.cos(ang) * dist, bh * 0.5 - 0.1, Math.sin(ang) * dist);
    skylineGroup.add(m);
  }}
  scene.add(skylineGroup);

  // Stylized perimeter trees/foliage clusters (strictly outside arena ±H so zero collision overlap)
  const envDecorGroup = new THREE.Group();
  const trunkMat = new THREE.MeshStandardMaterial({{ color: 0x5c4033, roughness: 0.9 }});
  const leafMat1 = new THREE.MeshStandardMaterial({{ color: 0x2d5a27, roughness: 0.88 }});
  const leafMat2 = new THREE.MeshStandardMaterial({{ color: 0x3f7036, roughness: 0.85 }});
  for (let i = 0; i < 44; i++) {{
    const ang = (i / 44) * Math.PI * 2 + 0.08;
    const edgeDist = H * 1.18 + ((i * 17) % 14);
    const tx = Math.cos(ang) * edgeDist;
    const tz = Math.sin(ang) * edgeDist;
    // Ensure strictly outside the square arena + buffer
    if (Math.abs(tx) < H + 3.5 && Math.abs(tz) < H + 3.5) continue;
    const tGrp = new THREE.Group();
    const s = 0.75 + (i % 4) * 0.22;
    const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.18 * s, 0.26 * s, 1.8 * s, 6), trunkMat);
    trunk.position.y = 0.9 * s;
    tGrp.add(trunk);
    const crown1 = new THREE.Mesh(new THREE.ConeGeometry(1.45 * s, 3.4 * s, 7), i % 2 === 0 ? leafMat1 : leafMat2);
    crown1.position.y = 2.9 * s;
    tGrp.add(crown1);
    const crown2 = new THREE.Mesh(new THREE.ConeGeometry(1.05 * s, 2.6 * s, 7), leafMat2);
    crown2.position.y = 4.5 * s;
    tGrp.add(crown2);
    tGrp.position.set(tx, -0.05, tz);
    envDecorGroup.add(tGrp);
  }}

  // Perimeter Airfield Floodlight Poles & Ground Control Hangar (outside ±H)
  const lampHalos = [];
  const poleMat = new THREE.MeshStandardMaterial({{ color: 0x64748b, metalness: 0.65, roughness: 0.35 }});
  const poleCoords = [
    [-H - 1.8, -H * 0.5], [-H - 1.8, H * 0.5],
    [H + 1.8, -H * 0.5], [H + 1.8, H * 0.5],
    [-H * 0.5, -H - 1.8], [H * 0.5, -H - 1.8],
    [-H * 0.5, H + 1.8], [H * 0.5, H + 1.8],
  ];
  poleCoords.forEach(([px, pz]) => {{
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.10, 0.16, 7.5, 6), poleMat);
    pole.position.set(px, 3.75, pz);
    envDecorGroup.add(pole);
    const head = new THREE.Mesh(
      new THREE.BoxGeometry(0.9, 0.28, 0.45),
      new THREE.MeshBasicMaterial({{ color: 0xfef08a }})
    );
    head.position.set(px, 7.55, pz);
    envDecorGroup.add(head);
    const halo = new THREE.Sprite(
      new THREE.SpriteMaterial({{ map: warmLampTex, transparent: true, opacity: 0.45, depthWrite: false }})
    );
    halo.position.set(px, 7.55, pz);
    halo.scale.set(4.0, 4.0, 1);
    envDecorGroup.add(halo);
    lampHalos.push(halo);
  }});

  // Compact Ground Control Station (GCS) Hangar outside SW corner
  const gcsGrp = new THREE.Group();
  const hangar = new THREE.Mesh(
    new THREE.BoxGeometry(8.5, 4.2, 6.0),
    new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.65, metalness: 0.3 }})
  );
  hangar.position.y = 2.1;
  gcsGrp.add(hangar);
  const gcsRoof = new THREE.Mesh(
    new THREE.CylinderGeometry(3.0, 3.0, 8.5, 12, 1, false, 0, Math.PI),
    new THREE.MeshStandardMaterial({{ color: 0x475569, roughness: 0.5, metalness: 0.45 }})
  );
  gcsRoof.rotation.z = Math.PI / 2;
  gcsRoof.position.y = 4.2;
  gcsGrp.add(gcsRoof);
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(1.4, 12, 10),
    new THREE.MeshStandardMaterial({{ color: 0xe2e8f0, roughness: 0.3, metalness: 0.2 }})
  );
  dome.position.set(2.5, 5.4, 0);
  gcsGrp.add(dome);
  gcsGrp.position.set(-H - 9.5, 0, H + 8.5);
  envDecorGroup.add(gcsGrp);
  scene.add(envDecorGroup);

  // Arena corner pylons & subtle airspace boundary frame
  const boundaryMat = new THREE.LineBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.28 }});
  const bPts = [
    new THREE.Vector3(-H, 0.2, -H), new THREE.Vector3(H, 0.2, -H),
    new THREE.Vector3(H, 0.2, H), new THREE.Vector3(-H, 0.2, H), new THREE.Vector3(-H, 0.2, -H),
  ];
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(bPts), boundaryMat));
  const pylonGeo = new THREE.CylinderGeometry(0.18, 0.28, 3.0, 8);
  const pylonMat = new THREE.MeshStandardMaterial({{ color: 0xfacc15, emissive: 0x713f12, roughness: 0.4 }});
  [[-H, -H], [H, -H], [H, H], [-H, H]].forEach(([px, pz]) => {{
    const p = new THREE.Mesh(pylonGeo, pylonMat);
    p.position.set(px, 1.5, pz);
    scene.add(p);
  }});

  // ---------------- BUILDINGS, OBSTACLES & NFZS ----------------
  const buildingMaterials = [];
  const beaconLights = [];
  const staticGroup = new THREE.Group();
  scene.add(staticGroup);

  (SCENE.obstacles_static || []).forEach((obs, idx) => {{
    const [ox, oy, oz] = obs.pos;
    const r = obs.radius;
    const h = obs.height;
    const style = obs.style || "building";
    if (obs.kind === "sphere") {{
      const smat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.45, metalness: 0.35 }});
      const sph = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), smat);
      sph.position.copy(p2t(ox, oy, oz));
      sph.castShadow = true; sph.receiveShadow = true;
      staticGroup.add(sph);
    }} else {{
      const g = new THREE.Group();
      const basePos = p2t(ox, oy, 0);
      g.position.set(basePos.x, 0, basePos.z);

      const bMat = new THREE.MeshStandardMaterial({{
        roughness: style === "skyscraper" ? 0.32 : 0.72,
        metalness: style === "skyscraper" ? 0.55 : 0.18,
      }});
      bMat.userData = {{ style }};
      buildingMaterials.push(bMat);

      const segs = style === "skyscraper" ? 12 : (style === "building" ? 8 : 20);
      const body = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.96, r, h, segs), bMat);
      body.position.y = h * 0.5;
      body.castShadow = true;
      body.receiveShadow = true;
      g.add(body);

      // Ground concrete plinth base (stays strictly <= 0.30m height)
      const plinth = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 1.05, r * 1.08, 0.30, segs),
        new THREE.MeshStandardMaterial({{ color: 0x475569, roughness: 0.88 }})
      );
      plinth.position.y = 0.15;
      plinth.receiveShadow = true;
      g.add(plinth);

      // Rooftop cap & architectural parapet
      const roof = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 1.01, r * 1.01, 0.55, segs),
        new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.78 }})
      );
      roof.position.y = h + 0.18;
      roof.receiveShadow = true;
      g.add(roof);

      // Rooftop HVAC / Antenna Spire + Aviation Obstruction Red Beacon + Glow Halo
      if (style === "tower" || h >= 18) {{
        const mast = new THREE.Mesh(
          new THREE.CylinderGeometry(0.10, 0.22, 4.2, 8),
          new THREE.MeshStandardMaterial({{ color: 0xe2e8f0, metalness: 0.65, roughness: 0.28 }})
        );
        mast.position.y = h + 2.3;
        g.add(mast);

        if (style === "tower") {{
          const dishRing = new THREE.Mesh(
            new THREE.TorusGeometry(r * 0.62, 0.12, 8, 20),
            new THREE.MeshStandardMaterial({{ color: 0xe2e8f0, metalness: 0.6, roughness: 0.3 }})
          );
          dishRing.rotation.x = Math.PI / 2;
          dishRing.position.y = h + 0.95;
          g.add(dishRing);
        }}

        const bulb = new THREE.Mesh(
          new THREE.SphereGeometry(0.28, 10, 8),
          new THREE.MeshBasicMaterial({{ color: 0xff2a2a }})
        );
        bulb.position.y = h + 4.45;
        g.add(bulb);

        const halo = new THREE.Sprite(
          new THREE.SpriteMaterial({{ map: redHaloTex, transparent: true, opacity: 0.85, depthWrite: false }})
        );
        halo.position.y = h + 4.45;
        halo.scale.set(2.8, 2.8, 1);
        g.add(halo);
        beaconLights.push(bulb, halo);
      }} else {{
        const hvac = new THREE.Mesh(
          new THREE.BoxGeometry(r * 0.75, 0.9, r * 0.6),
          new THREE.MeshStandardMaterial({{ color: 0x475569, roughness: 0.7 }})
        );
        hvac.position.set(r * 0.18, h + 0.75, 0);
        g.add(hvac);
      }}
      staticGroup.add(g);
    }}
  }});

  // Moving Obstacles (Airborne Warning Aerostats / Hazard Drones)
  const movingObsMeshes = [];
  (SCENE.obstacles_moving_meta || []).forEach((meta) => {{
    const g = new THREE.Group();
    const r = meta.radius || 1.8;
    if (meta.kind === "sphere") {{
      const body = new THREE.Mesh(
        new THREE.SphereGeometry(r, 20, 14),
        new THREE.MeshStandardMaterial({{ color: 0xf97316, roughness: 0.35, metalness: 0.25, emissive: 0x7c2d12, emissiveIntensity: 0.35 }})
      );
      body.castShadow = true;
      g.add(body);
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(r * 1.18, 0.12, 8, 28),
        new THREE.MeshBasicMaterial({{ color: 0xfef08a }})
      );
      ring.rotation.x = Math.PI / 2;
      g.add(ring);
      g.userData.ring = ring;
    }} else {{
      const h = meta.height || 14;
      const cyl = new THREE.Mesh(
        new THREE.CylinderGeometry(r, r, h, 14),
        new THREE.MeshStandardMaterial({{ color: 0xd97706, roughness: 0.5, metalness: 0.3 }})
      );
      cyl.position.y = h * 0.5;
      cyl.castShadow = true;
      g.add(cyl);
    }}
    scene.add(g);
    movingObsMeshes.push({{ group: g, meta }});
  }});

  // No-Fly Zones (NFZ) with animated rising scan rings
  const nfzScanRings = [];
  (SCENE.nfzs || []).forEach((nfz) => {{
    const [cx, cy] = nfz.center_xy;
    const r = nfz.radius;
    const h = (nfz.z_max || ZMAX) - (nfz.z_min || 0);
    const pos = p2t(cx, cy, (nfz.z_min || 0) + h * 0.5);

    const cyl = new THREE.Mesh(
      new THREE.CylinderGeometry(r, r, h, 28, 1, true),
      new THREE.MeshBasicMaterial({{
        color: 0xef4444, transparent: true, opacity: 0.16,
        side: THREE.DoubleSide, depthWrite: false,
      }})
    );
    cyl.position.copy(pos);
    scene.add(cyl);

    // Ground danger ring
    const gRing = new THREE.Mesh(
      new THREE.RingGeometry(r * 0.90, r * 1.04, 32),
      new THREE.MeshBasicMaterial({{ color: 0xef4444, side: THREE.DoubleSide, transparent: true, opacity: 0.72 }})
    );
    gRing.rotation.x = -Math.PI / 2;
    gRing.position.set(pos.x, 0.08, pos.z);
    scene.add(gRing);

    // Animated rising laser ring
    const sRing = new THREE.Mesh(
      new THREE.TorusGeometry(r, 0.11, 8, 32),
      new THREE.MeshBasicMaterial({{ color: 0xf87171, transparent: true, opacity: 0.78 }})
    );
    sRing.rotation.x = Math.PI / 2;
    sRing.position.set(pos.x, 1.0, pos.z);
    scene.add(sRing);
    nfzScanRings.push({{ mesh: sRing, h }});

    const lbl = makeSpriteLabel("🚫 " + (nfz.label || "NFZ"), "rgba(127, 29, 29, 0.86)", "#fecaca", 1.15, true);
    lbl.position.set(pos.x, Math.min(ZMAX - 2, 16), pos.z);
    scene.add(lbl);
  }});

  // ---------------- HELIPADS & MISSION MARKERS ----------------
  const markerGroup = new THREE.Group();
  scene.add(markerGroup);
  const helipadLeds = [];
  const taskMarkerMap = []; // per-drone list of marker entries
  const renderedPadKeys = new Set();

  DRONES_META.forEach((d, dIdx) => {{
    // Helipads (supports multi-landing custom missions without z-fighting duplicates)
    const padList = (d.landing_pads && d.landing_pads.length)
      ? d.landing_pads
      : (d.landing_pad ? [d.landing_pad] : []);
    padList.forEach((padCoord, pIdx) => {{
      if (!padCoord || padCoord[2] < -0.5) return;
      const key = `${{Math.round(padCoord[0] * 2)}}_${{Math.round(padCoord[1] * 2)}}`;
      if (renderedPadKeys.has(key)) return;
      renderedPadKeys.add(key);

      const [px, py] = padCoord;
      const hp = p2t(px, py, 0);
      const padGrp = new THREE.Group();
      padGrp.position.set(hp.x, 0.08, hp.z);

      const padTag = N_DRONES > 1 ? `P${{dIdx + 1}}` : (padList.length > 1 ? `P${{pIdx + 1}}` : "ÜS");
      const deck = new THREE.Mesh(
        new THREE.CylinderGeometry(2.9, 3.15, 0.18, 8),
        new THREE.MeshStandardMaterial({{
          map: makeHelipadTexture(padTag),
          roughness: 0.7, metalness: 0.15,
        }})
      );
      deck.receiveShadow = true;
      padGrp.add(deck);

      for (let k = 0; k < 8; k++) {{
        const a = (k / 8) * Math.PI * 2;
        const led = new THREE.Mesh(
          new THREE.SphereGeometry(0.16, 8, 6),
          new THREE.MeshBasicMaterial({{ color: 0x34d399 }})
        );
        led.position.set(Math.cos(a) * 3.05, 0.16, Math.sin(a) * 3.05);
        padGrp.add(led);
        helipadLeds.push(led);
      }}
      scene.add(padGrp);
    }});

    // Per-task 3D Holographic Markers
    const droneMarkers = [];
    (d.tasks || []).forEach((t, tIdx) => {{
      if (t.kind === "land" || t.kind === "track_target" || t.kind === "escort") {{
        droneMarkers.push(null);
        return;
      }}
      const [tx, ty, tz] = t.pos;
      const wpPos = p2t(tx, ty, tz);
      const grp = new THREE.Group();
      grp.position.copy(wpPos);

      const colHex = t.kind === "deliver" || t.kind === "pickup" ? 0xf59e0b
                   : (t.kind === "scan" ? 0x22d3ee : new THREE.Color(d.color).getHex());

      const ringMat = new THREE.MeshBasicMaterial({{ color: colHex, transparent: true, opacity: 0.85 }});
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.75, 0.12, 10, 28), ringMat);
      ring.rotation.x = Math.PI / 2;
      grp.add(ring);

      const coreMat = new THREE.MeshBasicMaterial({{ color: colHex, transparent: true, opacity: 0.48, wireframe: true }});
      const core = new THREE.Mesh(new THREE.OctahedronGeometry(0.75, 0), coreMat);
      grp.add(core);

      // Vertical light beam to ground
      const beamMat = new THREE.MeshBasicMaterial({{ color: colHex, transparent: true, opacity: 0.14, depthWrite: false }});
      const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.55, tz, 10), beamMat);
      beam.position.y = -tz * 0.5;
      grp.add(beam);

      // Ground drop-zone / scan-zone circle
      const gCircle = new THREE.Mesh(
        new THREE.RingGeometry(1.9, 2.35, 24),
        new THREE.MeshBasicMaterial({{ color: colHex, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }})
      );
      gCircle.rotation.x = -Math.PI / 2;
      gCircle.position.y = -tz + 0.09;
      grp.add(gCircle);

      const lbl = makeSpriteLabel(`${{t.icon || "📍"}} ${{t.label}}`, "rgba(15, 23, 42, 0.82)", "#f8fafc", 1.05, true);
      lbl.position.y = 2.4;
      grp.add(lbl);

      markerGroup.add(grp);
      droneMarkers.push({{ grp, ringMat, coreMat, beamMat, core, baseColor: colHex }});
    }});
    taskMarkerMap.push(droneMarkers);
  }});

  // Dropped Cargo Crates (visible once delivered!)
  const droppedCrateMeshes = [];
  (SCENE.dropped_packages || []).forEach((pkg) => {{
    const g = new THREE.Group();
    const crate = new THREE.Mesh(
      new THREE.BoxGeometry(1.25, 0.95, 1.25),
      new THREE.MeshStandardMaterial({{ color: 0xd97706, roughness: 0.65, metalness: 0.1 }})
    );
    crate.castShadow = true;
    g.add(crate);
    const strap = new THREE.Mesh(
      new THREE.BoxGeometry(1.30, 0.18, 1.30),
      new THREE.MeshBasicMaterial({{ color: 0x34d399 }})
    );
    g.add(strap);
    const gp = p2t(pkg.pos[0], pkg.pos[1], 0.52);
    g.position.copy(gp);
    g.visible = false;
    scene.add(g);
    droppedCrateMeshes.push(g);
  }});

  // ---------------- MOVING TARGET CRAFT ----------------
  const movingTargets = [];
  (SCENE.moving_targets_meta || []).forEach((mt) => {{
    const grp = new THREE.Group();
    const hull = new THREE.Mesh(
      new THREE.ConeGeometry(0.95, 2.6, 6),
      new THREE.MeshStandardMaterial({{ color: 0xf97316, emissive: 0x9a3412, emissiveIntensity: 0.45, roughness: 0.3, metalness: 0.4 }})
    );
    hull.rotation.z = -Math.PI / 2;
    hull.castShadow = true;
    grp.add(hull);

    const wing = new THREE.Mesh(
      new THREE.BoxGeometry(0.6, 0.14, 3.0),
      new THREE.MeshStandardMaterial({{ color: 0xfef08a, roughness: 0.4, metalness: 0.3 }})
    );
    grp.add(wing);

    const lockMat = new THREE.MeshBasicMaterial({{ color: 0xf97316, transparent: true, opacity: 0.72 }});
    const lockRing = new THREE.Mesh(new THREE.TorusGeometry(2.5, 0.09, 8, 28), lockMat);
    lockRing.rotation.x = Math.PI / 2;
    grp.add(lockRing);

    const lbl = makeSpriteLabel("🎯 " + (mt.name || "Hedef"), "rgba(154, 52, 18, 0.86)", "#ffedd5", 1.05, true);
    lbl.position.y = 2.4;
    grp.add(lbl);

    scene.add(grp);
    movingTargets.push({{ grp, lockMat, lockRing }});
  }});

  // ---------------- REALISTIC 3D QUADCOPTER BUILDER ----------------
  function createQuadcopter(meta) {{
    const root = new THREE.Group();
    const accentColor = new THREE.Color(meta.color || "#38bdf8");

    // Carbon-fiber central body
    const carbonMat = new THREE.MeshStandardMaterial({{ color: 0x1e293b, roughness: 0.35, metalness: 0.65 }});
    const shellMat = new THREE.MeshStandardMaterial({{ color: accentColor, roughness: 0.28, metalness: 0.35, emissive: accentColor, emissiveIntensity: 0.18 }});
    const metalMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.25, metalness: 0.85 }});

    const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.26, 0.72), carbonMat);
    chassis.castShadow = true;
    root.add(chassis);

    const canopy = new THREE.Mesh(new THREE.SphereGeometry(0.46, 14, 10), shellMat);
    canopy.scale.set(1.25, 0.55, 0.82);
    canopy.position.set(0.05, 0.18, 0);
    canopy.castShadow = true;
    root.add(canopy);

    // Front optical/thermal gimbal turret (+X is forward)
    const gimbal = new THREE.Mesh(new THREE.SphereGeometry(0.20, 12, 10), new THREE.MeshStandardMaterial({{ color: 0x0f172a, roughness: 0.15, metalness: 0.9 }}));
    gimbal.position.set(0.55, -0.15, 0);
    root.add(gimbal);
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.12, 10), new THREE.MeshBasicMaterial({{ color: 0x38bdf8 }}));
    lens.rotation.z = Math.PI / 2;
    lens.position.set(0.69, -0.15, 0);
    root.add(lens);

    // Twin Landing Skids
    [-0.42, 0.42].forEach((sz) => {{
      const skid = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 1.35, 8), metalMat);
      skid.rotation.z = Math.PI / 2;
      skid.position.set(0, -0.42, sz);
      root.add(skid);
      [-0.35, 0.35].forEach((sx) => {{
        const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.34, 6), carbonMat);
        strut.position.set(sx, -0.26, sz * 0.82);
        strut.rotation.x = sz > 0 ? -0.25 : 0.25;
        root.add(strut);
      }});
    }});

    // 4 X-Frame Arms + Motors + Spinning Dual-Blade Rotors + Blur Discs
    const rotors = [];
    const armAngles = [Math.PI * 0.25, Math.PI * 0.75, -Math.PI * 0.75, -Math.PI * 0.25];
    const armLen = 1.28;
    armAngles.forEach((ang, idx) => {{
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.052, 0.072, armLen, 8), carbonMat);
      arm.rotation.z = -Math.PI / 2;
      arm.rotation.y = ang;
      arm.position.set(Math.cos(ang) * armLen * 0.5, 0.03, -Math.sin(ang) * armLen * 0.5);
      arm.castShadow = true;
      root.add(arm);

      const mx = Math.cos(ang) * armLen;
      const mz = -Math.sin(ang) * armLen;
      const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.17, 0.22, 10), metalMat);
      motor.position.set(mx, 0.12, mz);
      root.add(motor);

      // Aviation Nav LED (Standard: Port/Front-Left idx=0 RED, Starboard/Front-Right idx=3 GREEN, Rear WHITE)
      const ledColor = idx === 0 ? 0xef4444 : (idx === 3 ? 0x22c55e : 0xf8fafc);
      const led = new THREE.Mesh(new THREE.SphereGeometry(0.085, 8, 6), new THREE.MeshBasicMaterial({{ color: ledColor }}));
      led.position.set(mx, -0.02, mz);
      root.add(led);

      // Spinning Rotor Hub + Blades + Translucent Blur Disc
      const rGrp = new THREE.Group();
      rGrp.position.set(mx, 0.25, mz);
      const blade1 = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.022, 0.11), new THREE.MeshStandardMaterial({{ color: 0x0f172a, roughness: 0.4 }}));
      const blade2 = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.022, 1.18), new THREE.MeshStandardMaterial({{ color: 0x0f172a, roughness: 0.4 }}));
      const blurDisc = new THREE.Mesh(
        new THREE.CircleGeometry(0.62, 18),
        new THREE.MeshBasicMaterial({{ color: accentColor, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }})
      );
      blurDisc.rotation.x = -Math.PI / 2;
      rGrp.add(blade1, blade2, blurDisc);
      root.add(rGrp);
      rotors.push({{ grp: rGrp, dir: idx % 2 === 0 ? 1 : -1 }});
    }});

    // Attached Cargo Crate (visible when carrying cargo!)
    const cargoMesh = new THREE.Group();
    const cBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 0.52, 0.75),
      new THREE.MeshStandardMaterial({{ color: 0xf59e0b, roughness: 0.65, metalness: 0.1 }})
    );
    cBox.position.y = -0.68;
    cargoMesh.add(cBox);
    cargoMesh.visible = false;
    root.add(cargoMesh);

    // Gimbal-Stabilized Downward Optical/Thermal Scan Cone (world-upright, never tilts with chassis!)
    const scanGroup = new THREE.Group();
    const scanCone = new THREE.Mesh(
      new THREE.ConeGeometry(3.0, 11.0, 24, 1, true),
      new THREE.MeshBasicMaterial({{
        color: 0x22d3ee, transparent: true, opacity: 0.17,
        side: THREE.DoubleSide, depthWrite: false,
      }})
    );
    scanCone.position.y = -5.5;
    scanGroup.add(scanCone);
    const scanFootRing = new THREE.Mesh(
      new THREE.RingGeometry(2.5, 3.1, 28),
      new THREE.MeshBasicMaterial({{ color: 0x22d3ee, side: THREE.DoubleSide, transparent: true, opacity: 0.52, depthWrite: false }})
    );
    scanFootRing.rotation.x = -Math.PI / 2;
    scanGroup.add(scanFootRing);
    scanGroup.visible = false;
    scene.add(scanGroup);

    // Subtle Night Point Light under drone
    const navGlow = new THREE.PointLight(accentColor, 0.0, 14);
    navGlow.position.set(0, -0.5, 0);
    root.add(navGlow);

    // Callsign Sprite
    const tag = makeSpriteLabel(meta.id, "rgba(15, 23, 42, 0.80)", meta.color || "#38bdf8", 0.78, false);
    tag.position.set(0, 1.45, 0);
    root.add(tag);

    // Subtle low-altitude landing alignment reticle (replaces duplicate dark shadow blob)
    const groundReticle = new THREE.Mesh(
      new THREE.RingGeometry(0.85, 1.10, 24),
      new THREE.MeshBasicMaterial({{ color: accentColor, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false }})
    );
    groundReticle.rotation.x = -Math.PI / 2;
    groundReticle.position.y = 0.06;
    scene.add(groundReticle);

    // 3D Flight Trail
    const trailMax = FRAMES.length;
    const trailPosArr = new Float32Array(trailMax * 3);
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPosArr, 3));
    trailGeo.setDrawRange(0, 0);
    const trailLine = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({{ color: accentColor, transparent: true, opacity: 0.85 }})
    );
    scene.add(trailLine);

    // 26-Ray 3D LiDAR Visualizer (LineSegments)
    const lidarVerts = new Float32Array(26 * 2 * 3);
    const lidarCols = new Float32Array(26 * 2 * 3);
    const lidarGeo = new THREE.BufferGeometry();
    lidarGeo.setAttribute("position", new THREE.BufferAttribute(lidarVerts, 3));
    lidarGeo.setAttribute("color", new THREE.BufferAttribute(lidarCols, 3));
    const lidarLines = new THREE.LineSegments(
      lidarGeo,
      new THREE.LineBasicMaterial({{ vertexColors: true, transparent: true, opacity: 0.58 }})
    );
    scene.add(lidarLines);

    scene.add(root);
    return {{
      meta, root, rotors, cargoMesh, scanGroup, scanCone, scanFootRing, navGlow, groundReticle,
      trailGeo, trailPosArr, trailLine,
      lidarGeo, lidarVerts, lidarCols, lidarLines,
    }};
  }}

  const drones = DRONES_META.map(createQuadcopter);

  // Pre-fill full trail arrays for fast O(1) drawRange scrubbing
  FRAMES.forEach((f, fIdx) => {{
    for (let i = 0; i < N_DRONES; i++) {{
      const u = f.u[i];
      if (!u) continue;
      const p = p2t(u[0], u[1], u[2]);
      drones[i].trailPosArr[fIdx * 3] = p.x;
      drones[i].trailPosArr[fIdx * 3 + 1] = p.y;
      drones[i].trailPosArr[fIdx * 3 + 2] = p.z;
    }}
  }});
  drones.forEach(d => d.trailGeo.attributes.position.needsUpdate = true);

  // ---------------- 3D WIND PARTICLES ----------------
  const WIND_N = 75;
  const windSeeds = [];
  for (let i = 0; i < WIND_N; i++) {{
    windSeeds.push({{
      x: (Math.random() - 0.5) * H * 2.0,
      y: 2.0 + Math.random() * (ZMAX - 3.0),
      z: (Math.random() - 0.5) * H * 2.0,
    }});
  }}
  const windVerts = new Float32Array(WIND_N * 2 * 3);
  const windGeo = new THREE.BufferGeometry();
  windGeo.setAttribute("position", new THREE.BufferAttribute(windVerts, 3));
  const windLines = new THREE.LineSegments(
    windGeo,
    new THREE.LineBasicMaterial({{ color: 0xbae6fd, transparent: true, opacity: 0.32 }})
  );
  scene.add(windLines);

  // ---------------- ATMOSPHERE SWITCHER (TEXTURE CACHED) ----------------
  const bldgTexCache = {{}};
  const skyTexCache = {{}};
  const groundTexCache = {{}};
  function getCachedBuildingTex(style, isLit) {{
    const key = `${{style}}_${{isLit ? 1 : 0}}`;
    if (!bldgTexCache[key]) bldgTexCache[key] = makeBuildingTexture(style, isLit);
    return bldgTexCache[key];
  }}
  function getCachedSkyTex(mode) {{
    if (!skyTexCache[mode]) skyTexCache[mode] = makeSkyTexture(mode);
    return skyTexCache[mode];
  }}
  function getCachedGroundTex(mode) {{
    if (!groundTexCache[mode]) groundTexCache[mode] = makeGroundTexture(mode);
    return groundTexCache[mode];
  }}

  let currentAtmo = SCENE.atmosphere || "day";
  function setAtmosphere(mode) {{
    currentAtmo = mode;
    document.querySelectorAll("[data-atmo]").forEach(b => b.classList.toggle("active", b.dataset.atmo === mode));
    skyMat.map = getCachedSkyTex(mode);
    skyMat.needsUpdate = true;

    arenaGroundMat.map = getCachedGroundTex(mode);
    arenaGroundMat.needsUpdate = true;

    const isLit = (mode !== "day");
    buildingMaterials.forEach(m => {{
      const tex = getCachedBuildingTex(m.userData.style, isLit);
      m.map = tex;
      m.emissiveMap = isLit ? tex : null;
      m.emissive = new THREE.Color(isLit ? (mode === "night" ? 0xffdfa8 : 0xfdba74) : 0x000000);
      m.emissiveIntensity = mode === "night" ? 0.52 : (mode === "sunset" ? 0.24 : 0.0);
      m.needsUpdate = true;
    }});

    const skyBldgTex = getCachedBuildingTex("skyscraper", isLit);
    skylineMat.map = skyBldgTex;
    skylineMat.emissiveMap = isLit ? skyBldgTex : null;
    skylineMat.emissive = new THREE.Color(isLit ? (mode === "night" ? 0xfde68a : 0xfdba74) : 0x000000);
    skylineMat.emissiveIntensity = mode === "night" ? 0.38 : (mode === "sunset" ? 0.16 : 0.0);
    skylineMat.needsUpdate = true;

    lampHalos.forEach(h => h.visible = mode !== "day");

    if (mode === "night") {{
      scene.fog = new THREE.FogExp2(0x061021, 0.0044);
      outerGroundMat.color.setHex(0x09111f);
      skylineMat.color.setHex(0x162238);
      hemiLight.color.setHex(0x38bdf8); hemiLight.groundColor.setHex(0x0f172a); hemiLight.intensity = 0.48;
      sunLight.color.setHex(0x93c5fd); sunLight.intensity = 0.58; sunLight.position.set(-38, 65, -28);
      renderer.toneMappingExposure = 1.15;
      drones.forEach(d => d.navGlow.intensity = 1.4);
    }} else if (mode === "sunset") {{
      scene.fog = new THREE.FogExp2(0x613659, 0.0040);
      outerGroundMat.color.setHex(0x283024);
      skylineMat.color.setHex(0x2d2442);
      hemiLight.color.setHex(0xfdba74); hemiLight.groundColor.setHex(0x312e81); hemiLight.intensity = 0.68;
      sunLight.color.setHex(0xffa94d); sunLight.intensity = 1.55; sunLight.position.set(-68, 28, 42);
      renderer.toneMappingExposure = 1.08;
      drones.forEach(d => d.navGlow.intensity = 0.45);
    }} else {{
      scene.fog = new THREE.FogExp2(0xc4dff6, 0.0032);
      outerGroundMat.color.setHex(0x364d34);
      skylineMat.color.setHex(0x4b5c70);
      hemiLight.color.setHex(0xbae6fd); hemiLight.groundColor.setHex(0x3f6212); hemiLight.intensity = 0.78;
      sunLight.color.setHex(0xfffbeb); sunLight.intensity = 1.38; sunLight.position.set(52, 74, 38);
      renderer.toneMappingExposure = 1.05;
      drones.forEach(d => d.navGlow.intensity = 0.0);
    }}
  }}
  setAtmosphere(currentAtmo);

  // ---------------- INTERACTIVE CAMERA CONTROLLER ----------------
  let camMode = "orbit";
  let focusIdx = N_DRONES > 1 ? -1 : 0;
  let orbitTheta = -0.68;
  let orbitPhi = 0.92;
  let orbitRadius = N_DRONES > 1 ? 82 : 66;
  const orbitTarget = new THREE.Vector3(0, 7.5, 0);
  const camPosSmooth = new THREE.Vector3(46, 36, 46);
  const camLookSmooth = new THREE.Vector3(0, 8, 0);

  let isDragging = false, dragButton = 0, lastX = 0, lastY = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("mousedown", e => {{
    isDragging = true; dragButton = e.button; lastX = e.clientX; lastY = e.clientY;
    if (camMode === "cinema") setCamMode("orbit");
  }});
  window.addEventListener("mouseup", () => isDragging = false);
  window.addEventListener("mousemove", e => {{
    if (!isDragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragButton === 2 || e.shiftKey) {{
      // Pan
      const panSpeed = orbitRadius * 0.0014;
      const right = new THREE.Vector3().subVectors(camera.position, orbitTarget).cross(camera.up).normalize();
      orbitTarget.addScaledVector(right, dx * panSpeed);
      orbitTarget.y = Math.max(0, Math.min(ZMAX, orbitTarget.y + dy * panSpeed));
    }} else {{
      orbitTheta -= dx * 0.0065;
      orbitPhi = Math.max(0.14, Math.min(Math.PI * 0.485, orbitPhi - dy * 0.0065));
    }}
  }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    orbitRadius = Math.max(10, Math.min(180, orbitRadius * (1 + Math.sign(e.deltaY) * 0.09)));
  }}, {{ passive: false }});

  let camSnapPending = false;
  const fpvReticleEl = document.getElementById("fpv-reticle");
  const fpvBadgeEl = document.getElementById("fpv-badge-txt");
  const smoothedHdg = new Array(Math.max(1, N_DRONES)).fill(0);

  function setCamMode(mode) {{
    camMode = mode;
    if ((mode === "chase" || mode === "fpv") && focusIdx < 0 && N_DRONES > 0) {{
      focusIdx = 0;
      focusSel.value = "0";
      rebuildTaskChecklist();
    }}
    if (mode === "fpv" || mode === "chase") camSnapPending = true;
    if (fpvReticleEl) fpvReticleEl.classList.toggle("visible", mode === "fpv");
    document.querySelectorAll("[data-cam]").forEach(b => b.classList.toggle("active", b.dataset.cam === mode));
  }}
  document.querySelectorAll("[data-cam]").forEach(b => b.addEventListener("click", () => setCamMode(b.dataset.cam)));
  document.querySelectorAll("[data-atmo]").forEach(b => b.addEventListener("click", () => setAtmosphere(b.dataset.atmo)));
  focusSel.addEventListener("change", () => {{
    focusIdx = parseInt(focusSel.value, 10);
    rebuildTaskChecklist();
  }});

  // Layer toggles
  let showLidar = Boolean(DATA.show_lidar);
  let showTrails = true, showWind = true, showMarkers = true;
  const btnLidar = document.getElementById("btn-lidar");
  const btnTrails = document.getElementById("btn-trails");
  const btnWind = document.getElementById("btn-wind");
  const btnMarkers = document.getElementById("btn-markers");
  btnLidar.classList.toggle("active", showLidar);

  btnLidar.addEventListener("click", () => {{ showLidar = !showLidar; btnLidar.classList.toggle("active", showLidar); }});
  btnTrails.addEventListener("click", () => {{ showTrails = !showTrails; btnTrails.classList.toggle("active", showTrails); drones.forEach(d => d.trailLine.visible = showTrails); }});
  btnWind.addEventListener("click", () => {{ showWind = !showWind; btnWind.classList.toggle("active", showWind); windLines.visible = showWind; }});
  btnMarkers.addEventListener("click", () => {{ showMarkers = !showMarkers; btnMarkers.classList.toggle("active", showMarkers); markerGroup.visible = showMarkers; }});

  // ---------------- PLAYBACK CONTROLS ----------------
  const timeline = document.getElementById("timeline");
  const timeLabel = document.getElementById("time-label");
  const btnPlay = document.getElementById("btn-play");
  const btnRestart = document.getElementById("btn-restart");
  const speedSel = document.getElementById("speed-sel");
  const maxFrameIdx = Math.max(0, FRAMES.length - 1);
  timeline.max = String(maxFrameIdx);

  let playing = Boolean(DATA.autoplay);
  let playFrame = 0.0;
  let playSpeed = 1.0;

  function syncPlayBtn() {{
    btnPlay.textContent = playing ? "⏸ Duraklat" : "▶ Oynat";
    btnPlay.classList.toggle("active", playing);
  }}
  syncPlayBtn();

  btnPlay.addEventListener("click", () => {{
    if (!playing && playFrame >= maxFrameIdx - 0.05) playFrame = 0;
    playing = !playing;
    syncPlayBtn();
  }});
  btnRestart.addEventListener("click", () => {{
    playFrame = 0; playing = true; syncPlayBtn();
  }});
  speedSel.addEventListener("change", () => playSpeed = parseFloat(speedSel.value) || 1.0);
  timeline.addEventListener("input", () => {{
    playFrame = parseFloat(timeline.value) || 0;
    playing = false; syncPlayBtn();
  }});
  window.addEventListener("keydown", e => {{
    if (e.code === "Space") {{ e.preventDefault(); btnPlay.click(); }}
    else if (e.key === "r" || e.key === "R") {{ btnRestart.click(); }}
  }});

  // ---------------- TASK CHECKLIST & TOAST ----------------
  const taskListEl = document.getElementById("task-list");
  const taskCounterEl = document.getElementById("task-counter");
  const toastEl = document.getElementById("event-toast");
  let toastTimer = null;
  let lastEventFrame = -1;

  function showToast(msg) {{
    toastEl.textContent = msg;
    toastEl.classList.add("visible");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("visible"), 3200);
  }}

  function rebuildTaskChecklist() {{
    taskListEl.textContent = "";
    if (focusIdx < 0 && N_DRONES > 1) {{
      document.getElementById("tel-drone-name").textContent = `🚁 Filo Özeti (${{N_DRONES}} İHA)`;
      DRONES_META.forEach((d, idx) => {{
        const row = document.createElement("div");
        row.className = "task-item";
        row.id = `fleet-row-${{idx}}`;
        const dot = document.createElement("span");
        dot.className = "task-dot";
        dot.style.color = d.color || "#38bdf8";
        dot.textContent = "●";
        const txt = document.createElement("span");
        txt.className = "task-text";
        txt.textContent = `${{d.id}}: Hazırlanıyor...`;
        row.appendChild(dot);
        row.appendChild(txt);
        taskListEl.appendChild(row);
      }});
      return;
    }}
    const activeDIdx = focusIdx >= 0 ? focusIdx : 0;
    const dMeta = DRONES_META[activeDIdx];
    if (!dMeta) return;
    document.getElementById("tel-drone-name").textContent = `${{dMeta.id}} — ${{dMeta.role}}`;
    (dMeta.tasks || []).forEach((t, idx) => {{
      const row = document.createElement("div");
      row.className = "task-item";
      row.id = `task-row-${{idx}}`;
      const dot = document.createElement("span");
      dot.className = "task-dot";
      dot.textContent = "⏳";
      const txt = document.createElement("span");
      txt.className = "task-text";
      txt.textContent = `${{t.icon || "📍"}} ${{t.label}}`;
      row.appendChild(dot);
      row.appendChild(txt);
      taskListEl.appendChild(row);
    }});
  }}
  rebuildTaskChecklist();

  // ---------------- 2D MINI RADAR ----------------
  const radarCanvas = document.getElementById("radar");
  const rctx = radarCanvas.getContext("2d");
  const toRadar = (x, y) => [72 + (x / H) * 66, 72 - (y / H) * 66];

  function drawRadar(fIdx, interpDrones, interpTargets) {{
    rctx.clearRect(0, 0, 144, 144);
    rctx.fillStyle = "#040b16";
    rctx.fillRect(0, 0, 144, 144);

    // Radar range circles & crosshair
    rctx.strokeStyle = "rgba(56, 189, 248, 0.16)";
    rctx.lineWidth = 1;
    [22, 44, 66].forEach(rad => {{
      rctx.beginPath(); rctx.arc(72, 72, rad, 0, Math.PI * 2); rctx.stroke();
    }});
    rctx.beginPath(); rctx.moveTo(72, 4); rctx.lineTo(72, 140); rctx.moveTo(4, 72); rctx.lineTo(140, 72); rctx.stroke();

    // NFZs
    (SCENE.nfzs || []).forEach(n => {{
      const [rx, ry] = toRadar(n.center_xy[0], n.center_xy[1]);
      const rr = (n.radius / H) * 66;
      rctx.fillStyle = "rgba(239, 68, 68, 0.28)";
      rctx.strokeStyle = "rgba(248, 113, 113, 0.75)";
      rctx.beginPath(); rctx.arc(rx, ry, rr, 0, Math.PI * 2); rctx.fill(); rctx.stroke();
    }});

    // Static obstacles
    (SCENE.obstacles_static || []).forEach(o => {{
      const [rx, ry] = toRadar(o.pos[0], o.pos[1]);
      const rr = Math.max(2.2, (o.radius / H) * 66);
      rctx.fillStyle = "rgba(148, 163, 184, 0.55)";
      rctx.beginPath(); rctx.arc(rx, ry, rr, 0, Math.PI * 2); rctx.fill();
    }});

    // Helipads
    DRONES_META.forEach(d => {{
      const pList = (d.landing_pads && d.landing_pads.length) ? d.landing_pads : (d.landing_pad ? [d.landing_pad] : []);
      pList.forEach(lp => {{
        if (lp && lp[2] >= -0.5) {{
          const [rx, ry] = toRadar(lp[0], lp[1]);
          rctx.strokeStyle = "#34d399";
          rctx.lineWidth = 1.5;
          rctx.beginPath(); rctx.arc(rx, ry, 4.2, 0, Math.PI * 2); rctx.stroke();
        }}
      }});
    }});

    // Moving targets
    interpTargets.forEach(mt => {{
      const [rx, ry] = toRadar(mt.x, mt.y);
      rctx.fillStyle = mt.locked ? "#34d399" : "#f97316";
      rctx.beginPath(); rctx.arc(rx, ry, 3.6, 0, Math.PI * 2); rctx.fill();
    }});

    // Drones + Trails
    const stepStride = Math.max(1, Math.floor(fIdx / 45));
    interpDrones.forEach((ud, idx) => {{
      rctx.strokeStyle = DRONES_META[idx].color || "#38bdf8";
      rctx.lineWidth = 1.2;
      rctx.beginPath();
      for (let s = 0; s <= fIdx; s += stepStride) {{
        const pt = FRAMES[s].u[idx];
        if (!pt) continue;
        const [tx, ty] = toRadar(pt[0], pt[1]);
        if (s === 0) rctx.moveTo(tx, ty); else rctx.lineTo(tx, ty);
      }}
      rctx.stroke();

      const [dx, dy] = toRadar(ud.x, ud.y);
      rctx.fillStyle = ud.alive ? (DRONES_META[idx].color || "#38bdf8") : "#ef4444";
      rctx.beginPath(); rctx.arc(dx, dy, 3.8, 0, Math.PI * 2); rctx.fill();
      rctx.strokeStyle = "#ffffff"; rctx.lineWidth = 1; rctx.stroke();
    }});
  }}

  // ---------------- MAIN 60FPS ANIMATION LOOP ----------------
  let prevTs = performance.now();
  const qTilt = new THREE.Quaternion();
  const qYaw = new THREE.Quaternion();
  const eulerTilt = new THREE.Euler(0, 0, 0, "XYZ");
  const eulerYaw = new THREE.Euler(0, 0, 0, "YXZ");

  function animate(now) {{
    requestAnimationFrame(animate);
    const dtReal = Math.min(0.05, (now - prevTs) / 1000);
    prevTs = now;
    const tSec = now * 0.001;

    if (playing && maxFrameIdx > 0) {{
      playFrame += (dtReal / DT) * playSpeed;
      if (playFrame >= maxFrameIdx) {{
        playFrame = maxFrameIdx;
        playing = false;
        syncPlayBtn();
      }}
      timeline.value = String(playFrame);
    }}

    const i0 = Math.min(maxFrameIdx, Math.max(0, Math.floor(playFrame)));
    const i1 = Math.min(maxFrameIdx, i0 + 1);
    const alpha = Math.max(0, Math.min(1, playFrame - i0));
    const f0 = FRAMES[i0];
    const f1 = FRAMES[i1];

    timeLabel.textContent = `${{(playFrame * DT).toFixed(1)}}s / ${{(maxFrameIdx * DT).toFixed(1)}}s`;

    // Trigger toast on new frame events
    if (i0 !== lastEventFrame) {{
      lastEventFrame = i0;
      if (f0.ev && f0.ev.length) showToast(f0.ev[f0.ev.length - 1]);
    }}

    // Animate obstruction beacons, helipad LEDs, and NFZ laser rings
    const pulse = 0.5 + 0.5 * Math.sin(tSec * 5.2);
    beaconLights.forEach(b => b.visible = pulse > 0.35);
    helipadLeds.forEach((l, idx) => {{
      const p2 = 0.5 + 0.5 * Math.sin(tSec * 4.0 + idx * 0.8);
      l.scale.setScalar(0.75 + 0.45 * p2);
    }});
    nfzScanRings.forEach((sr, idx) => {{
      sr.mesh.position.y = ((tSec * 4.5 + idx * 6.0) % sr.h);
    }});

    // Interpolate Drones & Update 3D Quadcopters
    const interpDrones = [];
    const activeDroneForLidar = focusIdx >= 0 ? focusIdx : 0;

    for (let i = 0; i < N_DRONES; i++) {{
      const a = f0.u[i], b = f1.u[i];
      if (!a || !b) continue;
      const x = lerp(a[0], b[0], alpha);
      const y = lerp(a[1], b[1], alpha);
      const z = lerp(a[2], b[2], alpha);
      const vx = lerp(a[3], b[3], alpha);
      const vy = lerp(a[4], b[4], alpha);
      const vz = lerp(a[5], b[5], alpha);
      const yaw = lerpAngle(a[6], b[6], alpha);
      const tiltX = lerp(a[7], b[7], alpha);
      const tiltY = lerp(a[8], b[8], alpha);
      const alive = a[9] > 0;
      const landed = a[10] > 0;
      const hasCargo = a[11] > 0;
      const scanning = a[12] > 0;
      const taskIdx = a[13];
      const distGoal = lerp(a[15], b[15], alpha);
      const energy = lerp(a[16], b[16], alpha);
      const lidarMin = lerp(a[17], b[17], alpha);
      interpDrones.push({{ x, y, z, vx, vy, vz, yaw, alive, landed, hasCargo, scanning, taskIdx, distGoal, energy, lidarMin }});

      const d = drones[i];
      const pos3 = p2t(x, y, z);
      d.root.position.copy(pos3);
      // Hide own chassis in FPV mode to guarantee 100% unobstructed pilot lens
      d.root.visible = !(camMode === "fpv" && i === activeDroneForLidar);

      // Exact world-frame tilt + yaw attitude
      eulerYaw.set(0, yaw, 0);
      qYaw.setFromEuler(eulerYaw);
      eulerTilt.set(-tiltY, 0, -tiltX);
      qTilt.setFromEuler(eulerTilt);
      d.root.quaternion.copy(qTilt).multiply(qYaw);

      // Smooth velocity heading for jitter-free Chase/FPV cameras
      const spdXY = Math.hypot(vx, vy);
      const targetHdg = spdXY > 0.75 ? Math.atan2(vy, vx) : yaw;
      smoothedHdg[i] = lerpAngle(smoothedHdg[i], targetHdg, Math.min(1, dtReal * 6.5));

      // Spin propellers proportional to flight state
      const speed = Math.hypot(vx, vy, vz);
      const rpm = !alive ? 0 : (landed ? 5.0 : (24.0 + speed * 2.4));
      d.rotors.forEach(r => r.grp.rotation.y += r.dir * rpm * dtReal);

      d.cargoMesh.visible = hasCargo && alive;
      // Gimbal-stabilized vertical scan cone + pulsing ground ring
      d.scanGroup.visible = scanning && alive;
      if (d.scanGroup.visible) {{
        const coneH = Math.max(2.0, z);
        d.scanGroup.position.set(pos3.x, pos3.y, pos3.z);
        d.scanCone.scale.set(coneH / 11.0, coneH / 11.0, coneH / 11.0);
        d.scanCone.position.y = -coneH * 0.5;
        const ringPulse = 0.88 + 0.14 * Math.sin(tSec * 5.0);
        d.scanFootRing.position.y = -pos3.y + 0.08;
        d.scanFootRing.scale.setScalar((coneH / 11.0) * ringPulse);
      }}

      // Subtle low-altitude landing reticle (avoids duplicate black shadow next to real sun shadow)
      d.groundReticle.position.set(pos3.x, 0.06, pos3.z);
      const showReticle = alive && !landed && z < 4.5;
      d.groundReticle.visible = showReticle;
      if (showReticle) {{
        d.groundReticle.material.opacity = Math.max(0.08, (4.5 - z) / 4.5 * 0.55);
        d.groundReticle.scale.setScalar(0.85 + z * 0.12);
      }}

      // Trail drawRange
      d.trailLine.visible = showTrails;
      if (showTrails) d.trailGeo.setDrawRange(0, i0 + 1);

      // Smart 26-Ray 3D LiDAR (in fleet overview, show only <13m threat/hit rays to avoid spiderweb clutter)
      const isFpvSelf = (camMode === "fpv" && i === activeDroneForLidar);
      const lidarVisible = showLidar && alive && !landed && !isFpvSelf && (focusIdx < 0 || i === activeDroneForLidar);
      d.lidarLines.visible = lidarVisible;
      if (lidarVisible && f0.l && f0.l[i] && LIDAR_DIRS.length === 26) {{
        const l0 = f0.l[i];
        const l1 = (f1.l && f1.l[i]) ? f1.l[i] : l0;
        const cy = Math.cos(yaw), sy = Math.sin(yaw);
        const fleetThreatOnly = (focusIdx < 0 && N_DRONES > 1);
        for (let r = 0; r < 26; r++) {{
          const normD = lerp(l0[r], l1[r], alpha);
          const base = r * 6;
          if (fleetThreatOnly && normD > 0.65) {{
            d.lidarVerts[base] = pos3.x; d.lidarVerts[base + 1] = pos3.y; d.lidarVerts[base + 2] = pos3.z;
            d.lidarVerts[base + 3] = pos3.x; d.lidarVerts[base + 4] = pos3.y; d.lidarVerts[base + 5] = pos3.z;
            continue;
          }}
          const distM = normD * LIDAR_RANGE;
          const bx = LIDAR_DIRS[r][0], by = LIDAR_DIRS[r][1], bz = LIDAR_DIRS[r][2];
          const wx = cy * bx - sy * by;
          const wy = sy * bx + cy * by;
          const wz = bz;
          d.lidarVerts[base] = pos3.x;
          d.lidarVerts[base + 1] = pos3.y;
          d.lidarVerts[base + 2] = pos3.z;
          d.lidarVerts[base + 3] = pos3.x + wx * distM;
          d.lidarVerts[base + 4] = pos3.y + wz * distM;
          d.lidarVerts[base + 5] = pos3.z - wy * distM;

          let cr = 0.14, cg = 0.62, cb = 0.52;
          if (normD < 0.30) {{ cr = 0.98; cg = 0.24; cb = 0.28; }}
          else if (normD < 0.55) {{ cr = 0.98; cg = 0.76; cb = 0.16; }}
          d.lidarCols[base] = cr; d.lidarCols[base + 1] = cg; d.lidarCols[base + 2] = cb;
          d.lidarCols[base + 3] = cr; d.lidarCols[base + 4] = cg; d.lidarCols[base + 5] = cb;
        }}
        d.lidarGeo.attributes.position.needsUpdate = true;
        d.lidarGeo.attributes.color.needsUpdate = true;
      }}

      // Task holographic markers state (active / completed)
      const dMarkers = taskMarkerMap[i] || [];
      dMarkers.forEach((m, tIdx) => {{
        if (!m) return;
        m.core.rotation.y += dtReal * 1.6;
        m.core.rotation.x += dtReal * 0.8;
        if (tIdx < taskIdx) {{
          m.ringMat.color.setHex(0x22c55e); m.ringMat.opacity = 0.35;
          m.coreMat.color.setHex(0x22c55e); m.beamMat.opacity = 0.05;
          m.grp.scale.setScalar(0.75);
        }} else if (tIdx === taskIdx) {{
          m.ringMat.color.setHex(m.baseColor); m.ringMat.opacity = 0.95;
          m.coreMat.color.setHex(m.baseColor); m.beamMat.opacity = 0.22;
          m.grp.scale.setScalar(1.0 + 0.08 * Math.sin(tSec * 5.0));
        }} else {{
          m.ringMat.color.setHex(m.baseColor); m.ringMat.opacity = 0.45;
          m.coreMat.color.setHex(m.baseColor); m.beamMat.opacity = 0.09;
          m.grp.scale.setScalar(0.88);
        }}
      }});
    }}

    // Dropped packages visibility
    const nDropped = f0.dp || 0;
    droppedCrateMeshes.forEach((m, idx) => m.visible = idx < nDropped);

    // Moving Obstacles
    for (let k = 0; k < movingObsMeshes.length; k++) {{
      const ma = f0.mo && f0.mo[k], mb = f1.mo && f1.mo[k];
      if (!ma || !mb) continue;
      const mx = lerp(ma[0], mb[0], alpha);
      const my = lerp(ma[1], mb[1], alpha);
      const mz = lerp(ma[2], mb[2], alpha);
      movingObsMeshes[k].group.position.copy(p2t(mx, my, mz));
      if (movingObsMeshes[k].group.userData.ring) {{
        movingObsMeshes[k].group.userData.ring.rotation.z += dtReal * 2.2;
      }}
    }}

    // Moving Targets
    const interpTargets = [];
    for (let k = 0; k < movingTargets.length; k++) {{
      const ta = f0.mt && f0.mt[k], tb = f1.mt && f1.mt[k];
      if (!ta || !tb) continue;
      const tx = lerp(ta[0], tb[0], alpha);
      const ty = lerp(ta[1], tb[1], alpha);
      const tz = lerp(ta[2], tb[2], alpha);
      const locked = ta[3] > 0;
      interpTargets.push({{ x: tx, y: ty, z: tz, locked }});
      const mtObj = movingTargets[k];
      const newPos = p2t(tx, ty, tz);
      const prevPos = mtObj.grp.position.clone();
      mtObj.grp.position.copy(newPos);
      const dirX = newPos.x - prevPos.x, dirZ = newPos.z - prevPos.z;
      if (Math.hypot(dirX, dirZ) > 0.005) {{
        mtObj.grp.rotation.y = Math.atan2(-dirZ, dirX);
      }}
      mtObj.lockMat.color.setHex(locked ? 0x22c55e : 0xf97316);
      mtObj.lockRing.rotation.z += dtReal * 1.8;
    }}

    // Wind Particles
    const wx = lerp(f0.w[0], f1.w[0], alpha);
    const wy = lerp(f0.w[1], f1.w[1], alpha);
    const wz = lerp(f0.w[2], f1.w[2], alpha);
    const windMag = Math.hypot(wx, wy, wz);
    windLines.visible = showWind && windMag > 0.15;
    if (windLines.visible) {{
      const twx = wx, twy = wz, twz = -wy;
      const streakScale = Math.min(2.8, 0.35 + windMag * 0.35);
      for (let i = 0; i < WIND_N; i++) {{
        const p = windSeeds[i];
        p.x += twx * dtReal * 2.8;
        p.y += twy * dtReal * 2.8;
        p.z += twz * dtReal * 2.8;
        if (p.x > H) p.x -= H * 2; else if (p.x < -H) p.x += H * 2;
        if (p.z > H) p.z -= H * 2; else if (p.z < -H) p.z += H * 2;
        if (p.y > ZMAX) p.y = 2.0; else if (p.y < 1.5) p.y = ZMAX - 1.5;
        const base = i * 6;
        windVerts[base] = p.x; windVerts[base + 1] = p.y; windVerts[base + 2] = p.z;
        windVerts[base + 3] = p.x - (twx / windMag) * streakScale;
        windVerts[base + 4] = p.y - (twy / windMag) * streakScale;
        windVerts[base + 5] = p.z - (twz / windMag) * streakScale;
      }}
      windGeo.attributes.position.needsUpdate = true;
    }}

    // ---------------- TELEMETRY HUD UPDATE ----------------
    const hudIdx = Math.min(interpDrones.length - 1, Math.max(0, focusIdx >= 0 ? focusIdx : 0));
    const hudU = interpDrones[hudIdx];
    const isFleetOverview = (focusIdx < 0 && N_DRONES > 1 && interpDrones.length > 1);
    if (hudU) {{
      let dispSpeed = Math.hypot(hudU.vx, hudU.vy, hudU.vz);
      let dispAlt = hudU.z;
      let dispDist = hudU.distGoal;
      let dispLidarM = hudU.lidarMin * LIDAR_RANGE;
      let dispEnergy = hudU.energy;
      let anyDead = !hudU.alive;
      let allLanded = hudU.landed;

      if (isFleetOverview) {{
        const airborne = interpDrones.filter(u => u.alive && !u.landed);
        const pool = airborne.length ? airborne : interpDrones;
        dispSpeed = pool.reduce((s, u) => s + Math.hypot(u.vx, u.vy, u.vz), 0) / pool.length;
        dispAlt = pool.reduce((s, u) => s + u.z, 0) / pool.length;
        dispDist = pool.reduce((s, u) => s + u.distGoal, 0) / pool.length;
        dispLidarM = Math.min(...pool.map(u => u.lidarMin * LIDAR_RANGE));
        dispEnergy = Math.max(...interpDrones.map(u => u.energy));
        anyDead = interpDrones.some(u => !u.alive);
        allLanded = interpDrones.every((u, idx) => {{
          const dts = (DRONES_META[idx] && DRONES_META[idx].tasks) || [];
          return u.alive && (u.landed || (dts.length > 0 && u.taskIdx >= dts.length));
        }});
      }}

      document.getElementById("v-speed").textContent = `${{dispSpeed.toFixed(1)}} m/s`;
      document.getElementById("v-alt").textContent = `${{dispAlt.toFixed(1)}} m`;
      document.getElementById("v-dist").textContent = `${{dispDist.toFixed(1)}} m`;
      document.getElementById("v-wind").textContent = `${{windMag.toFixed(1)}} m/s`;
      document.getElementById("v-lidar").textContent = `${{dispLidarM.toFixed(1)}} m`;

      // Min separation or cargo/scan indicator
      if (N_DRONES > 1) {{
        let minSep = Infinity;
        for (let a = 0; a < interpDrones.length; a++) {{
          for (let b = a + 1; b < interpDrones.length; b++) {{
            const dd = Math.hypot(
              interpDrones[a].x - interpDrones[b].x,
              interpDrones[a].y - interpDrones[b].y,
              interpDrones[a].z - interpDrones[b].z
            );
            if (dd < minSep) minSep = dd;
          }}
        }}
        document.getElementById("k-extra").textContent = "Min Ayrım";
        document.getElementById("v-extra").textContent = Number.isFinite(minSep) ? `${{minSep.toFixed(1)}} m` : "-";
      }} else {{
        document.getElementById("k-extra").textContent = "Yük / Sensör";
        document.getElementById("v-extra").textContent = hudU.hasCargo ? "📦 Kargo" : (hudU.scanning ? "🔍 Tarama" : "Standart");
      }}

      const battPct = Math.max(5, Math.min(100, Math.round(100 - dispEnergy * 0.14)));
      document.getElementById("v-batt").textContent = `%${{battPct}}`;
      document.getElementById("batt-bar").style.width = `${{battPct}}%`;

      const statusEl = document.getElementById("tel-status");
      statusEl.className = "status-pill";
      if (anyDead) {{
        statusEl.textContent = "DEVRE DIŞI"; statusEl.classList.add("danger");
      }} else if (allLanded) {{
        statusEl.textContent = isFleetOverview ? "FİLO TAMAM ✅" : "İNİŞ TAMAM ✅";
      }} else if (dispLidarM < 3.0) {{
        statusEl.textContent = "YAKIN ENGEL"; statusEl.classList.add("warn");
      }} else {{
        statusEl.textContent = isFleetOverview ? "FİLO UÇUŞTA" : "UÇUŞTA";
      }}

      if (fpvBadgeEl && camMode === "fpv" && DRONES_META[hudIdx]) {{
        fpvBadgeEl.textContent = `FPV • ${{DRONES_META[hudIdx].id}} • İRT ${{hudU.z.toFixed(1)}}m • HIZ ${{Math.hypot(hudU.vx, hudU.vy, hudU.vz).toFixed(1)}} m/s`;
      }}

      if (focusIdx < 0 && N_DRONES > 1) {{
        let totDone = 0, totAll = 0;
        DRONES_META.forEach((dm, dIdx) => {{
          const du = interpDrones[dIdx];
          const dts = dm.tasks || [];
          totAll += dts.length;
          if (!du) return;
          const dc = Math.min(dts.length, du.taskIdx);
          totDone += dc;
          const row = document.getElementById(`fleet-row-${{dIdx}}`);
          if (!row) return;
          row.classList.remove("active", "done");
          const txt = row.querySelector(".task-text");
          if (!du.alive) {{
            if (txt) txt.textContent = `${{dm.id}}: 💥 Devre dışı (${{dc}}/${{dts.length}})`;
          }} else if (dc >= dts.length) {{
            row.classList.add("done");
            if (txt) txt.textContent = `${{dm.id}}: ✅ Tamamlandı (${{dc}}/${{dts.length}})`;
          }} else {{
            row.classList.add("active");
            const curT = dts[du.taskIdx];
            if (txt && curT) txt.textContent = `${{dm.id}}: ${{curT.icon || "📍"}} ${{curT.label}} (${{dc}}/${{dts.length}})`;
          }}
        }});
        taskCounterEl.textContent = `${{totDone}}/${{totAll}}`;
      }} else {{
        const dTasks = (DRONES_META[hudIdx] && DRONES_META[hudIdx].tasks) || [];
        const doneCount = Math.min(dTasks.length, hudU.taskIdx);
        taskCounterEl.textContent = `${{doneCount}}/${{dTasks.length}}`;
        dTasks.forEach((_, idx) => {{
          const el = document.getElementById(`task-row-${{idx}}`);
          if (!el) return;
          const dot = el.querySelector(".task-dot");
          el.classList.remove("active", "done");
          if (idx < hudU.taskIdx) {{
            el.classList.add("done"); if (dot) dot.textContent = "✅";
          }} else if (idx === hudU.taskIdx && hudU.alive) {{
            el.classList.add("active"); if (dot) dot.textContent = "🔵";
          }} else {{
            if (dot) dot.textContent = "⏳";
          }}
        }});
      }}
    }}

    // ---------------- CAMERA UPDATE ----------------
    const desiredPos = new THREE.Vector3();
    const desiredLook = new THREE.Vector3();

    const getFocusCenter = () => {{
      if (focusIdx >= 0 && interpDrones[focusIdx]) {{
        const u = interpDrones[focusIdx];
        return p2t(u.x, u.y, u.z);
      }}
      const c = new THREE.Vector3();
      if (interpDrones.length) {{
        interpDrones.forEach(u => c.add(p2t(u.x, u.y, u.z)));
        c.divideScalar(interpDrones.length);
      }}
      return c;
    }};

    if (camMode === "orbit") {{
      desiredLook.copy(orbitTarget);
      desiredPos.set(
        orbitTarget.x + orbitRadius * Math.sin(orbitPhi) * Math.cos(orbitTheta),
        Math.max(1.2, orbitTarget.y + orbitRadius * Math.cos(orbitPhi)),
        orbitTarget.z + orbitRadius * Math.sin(orbitPhi) * Math.sin(orbitTheta)
      );
    }} else if (camMode === "cinema") {{
      orbitTheta += dtReal * 0.22;
      const fc = getFocusCenter();
      desiredLook.lerpVectors(new THREE.Vector3(0, 8, 0), fc, 0.35);
      const rad = N_DRONES > 1 ? 76 : 58;
      desiredPos.set(
        desiredLook.x + rad * Math.cos(orbitTheta),
        24 + 6 * Math.sin(tSec * 0.4),
        desiredLook.z + rad * Math.sin(orbitTheta)
      );
    }} else if (camMode === "top") {{
      const fc = focusIdx >= 0 ? getFocusCenter() : new THREE.Vector3(0, 0, 0);
      desiredLook.set(fc.x, 0, fc.z);
      desiredPos.set(fc.x, Math.max(45, orbitRadius * 1.15), fc.z + 0.01);
    }} else if (camMode === "chase") {{
      const u = interpDrones[hudIdx] || {{ x: 0, y: 0, z: 10, vx: 1, vy: 0, yaw: 0 }};
      const pos3 = p2t(u.x, u.y, u.z);
      const hdg = smoothedHdg[hudIdx] ?? u.yaw;
      const backX = -Math.cos(hdg), backZ = Math.sin(hdg);
      desiredPos.set(pos3.x + backX * 10.8, Math.max(2.0, pos3.y + 4.1), pos3.z + backZ * 10.8);
      desiredLook.set(pos3.x - backX * 5.5, pos3.y + 0.25, pos3.z - backZ * 5.5);
    }} else if (camMode === "fpv") {{
      const u = interpDrones[hudIdx] || {{ x: 0, y: 0, z: 10, vx: 1, vy: 0, yaw: 0 }};
      const pos3 = p2t(u.x, u.y, u.z);
      const hdg = smoothedHdg[hudIdx] ?? u.yaw;
      const fwdX = Math.cos(hdg), fwdZ = -Math.sin(hdg);
      desiredPos.set(pos3.x + fwdX * 0.45, Math.max(0.6, pos3.y - 0.12), pos3.z + fwdZ * 0.45);
      desiredLook.set(pos3.x + fwdX * 22.0, Math.max(0.0, pos3.y - 2.4), pos3.z + fwdZ * 22.0);
    }}

    if (camSnapPending) {{
      camPosSmooth.copy(desiredPos);
      camLookSmooth.copy(desiredLook);
      camSnapPending = false;
    }} else {{
      const smoothK = camMode === "fpv" ? 0.52 : (camMode === "orbit" ? 0.28 : 0.11);
      camPosSmooth.lerp(desiredPos, smoothK);
      camLookSmooth.lerp(desiredLook, smoothK);
    }}
    camera.position.copy(camPosSmooth);
    camera.lookAt(camLookSmooth);

    // Draw 2D Mini-Radar & Render 3D Scene
    drawRadar(i0, interpDrones, interpTargets);
    renderer.render(scene, camera);
  }}

  requestAnimationFrame(animate);
}})();
</script>
</body>
</html>
"""
    return html
