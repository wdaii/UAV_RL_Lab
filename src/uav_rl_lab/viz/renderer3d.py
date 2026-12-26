"""Tek İHA ve 4 İHA sürü bölümleri için 3D perspektif + 2D üstten taktik video kaydedici."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

_UAV_COLORS = ["#2563eb", "#16a34a", "#9333ea", "#0891b2", "#d97706", "#db2777"]
_TARGET_COLORS = ["#ea580c", "#dc2626", "#ca8a04", "#e11d48", "#c2410c", "#b91c1c"]


def _safe_reset_policy(policy: Any, is_swarm: bool) -> None:
    reset_fn = getattr(policy, "reset_state", None)
    if reset_fn is None:
        return
    if not is_swarm:
        try:
            reset_fn(1)
            return
        except TypeError:
            pass
    reset_fn()


def _draw_cylinder_3d(
    ax: Any,
    cx: float,
    cy: float,
    radius: float,
    z_min: float,
    z_max: float,
    color: str,
    alpha: float,
    n_theta: int = 16,
    edgecolor: str | None = None,
) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    z_grid = np.array([z_min, z_max], dtype=np.float64)
    theta_m, z_m = np.meshgrid(theta, z_grid)
    x_m = cx + radius * np.cos(theta_m)
    y_m = cy + radius * np.sin(theta_m)
    ax.plot_surface(x_m, y_m, z_m, color=color, alpha=alpha, shade=True, linewidth=0)
    rim_x = cx + radius * np.cos(theta)
    rim_y = cy + radius * np.sin(theta)
    rim_color = edgecolor or color
    ax.plot(rim_x, rim_y, np.full_like(rim_x, z_max), color=rim_color, linewidth=1.0, alpha=min(1.0, alpha + 0.3))


def _draw_sphere_3d(
    ax: Any,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    color: str,
    alpha: float,
) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 12)
    v = np.linspace(0.0, np.pi, 8)
    x = cx + radius * np.outer(np.cos(u), np.sin(v))
    y = cy + radius * np.outer(np.sin(u), np.sin(v))
    z = cz + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=alpha, shade=True, linewidth=0)


def _draw_landing_pad_3d(ax: Any, pad: np.ndarray, radius: float = 2.5) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 24)
    px = pad[0] + radius * np.cos(theta)
    py = pad[1] + radius * np.sin(theta)
    pz = np.full_like(px, max(0.05, float(pad[2]) + 0.05))
    ax.plot(px, py, pz, color="#15803d", linewidth=2.2)
    ax.scatter([pad[0]], [pad[1]], [pz[0]], color="#22c55e", marker="s", s=55, depthshade=False)


def _render_frame(
    fig: Any,
    ax3d: Any,
    ax2d: Any,
    snapshot: dict[str, Any],
    uav_trails: list[list[np.ndarray]],
    target_trails: list[list[np.ndarray]],
    cum_reward: float,
    title: str,
    is_swarm: bool,
) -> np.ndarray:
    ax3d.cla()
    ax2d.cla()

    half_size = float(snapshot.get("arena_half_size", 40.0))
    arena_h = float(snapshot.get("arena_height", 30.0))
    step = int(snapshot.get("step", 0))
    phase = str(snapshot.get("phase", "track"))
    scenario_name = str(snapshot.get("scenario_name", ""))
    uav_pos = np.asarray(snapshot.get("uav_positions", np.zeros((1, 3))), dtype=np.float64)
    uav_vel = np.asarray(snapshot.get("uav_velocities", np.zeros_like(uav_pos)), dtype=np.float64)
    tgt_pos = np.asarray(snapshot.get("target_positions", np.zeros((1, 3))), dtype=np.float64)
    landing_pad = snapshot.get("landing_pad")
    obstacles = snapshot.get("obstacles", []) or []
    nfzs = snapshot.get("nfzs", []) or []
    wind = np.asarray(snapshot.get("wind", np.zeros(3)), dtype=np.float64).reshape(-1)
    locked = snapshot.get("locked", False)
    collided = bool(snapshot.get("collided", False))

    if uav_pos.ndim == 1:
        uav_pos = uav_pos.reshape(1, -1)
    if uav_vel.ndim == 1:
        uav_vel = uav_vel.reshape(1, -1)
    if tgt_pos.ndim == 1:
        tgt_pos = tgt_pos.reshape(1, -1)

    # ---------------- SOL PANEL: 3D PERSPEKTİF ----------------
    ax3d.set_xlim(-half_size, half_size)
    ax3d.set_ylim(-half_size, half_size)
    ax3d.set_zlim(0.0, arena_h)
    ax3d.set_xlabel("X (m)", fontsize=8, labelpad=2)
    ax3d.set_ylabel("Y (m)", fontsize=8, labelpad=2)
    ax3d.set_zlabel("Z (m)", fontsize=8, labelpad=2)
    ax3d.tick_params(labelsize=7)
    ax3d.view_init(elev=26, azim=-55)
    ax3d.set_title("3D Perspektif Görünüm", fontsize=10, fontweight="bold", color="#0f172a", pad=6)

    # Zemin ızgara çizgisi
    grid_vals = np.linspace(-half_size, half_size, 5)
    for g in grid_vals:
        ax3d.plot([-half_size, half_size], [g, g], [0.0, 0.0], color="#cbd5e1", linewidth=0.6, alpha=0.7)
        ax3d.plot([g, g], [-half_size, half_size], [0.0, 0.0], color="#cbd5e1", linewidth=0.6, alpha=0.7)

    # Engeller (3D)
    for obs in obstacles:
        opos = np.asarray(obs.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
        rad = float(obs.get("radius", 2.0))
        h = float(obs.get("height", 10.0))
        kind = str(obs.get("kind", "cylinder")).lower()
        if kind == "sphere":
            _draw_sphere_3d(ax3d, float(opos[0]), float(opos[1]), float(opos[2]), rad, color="#64748b", alpha=0.72)
        else:
            z0 = max(0.0, float(opos[2]) - h * 0.5) if float(opos[2]) > h * 0.6 else 0.0
            z1 = min(arena_h, z0 + h)
            _draw_cylinder_3d(ax3d, float(opos[0]), float(opos[1]), rad, z0, z1, color="#475569", alpha=0.62)

    # Yasak Bölgeler - NFZ (3D yarı saydam kırmızı silindir)
    for nfz in nfzs:
        cxy = np.asarray(nfz.get("center_xy", [0.0, 0.0]), dtype=np.float64)
        rad = float(nfz.get("radius", 5.0))
        z_min = float(nfz.get("z_min", 0.0))
        z_max = float(nfz.get("z_max", arena_h))
        _draw_cylinder_3d(
            ax3d,
            float(cxy[0]),
            float(cxy[1]),
            rad,
            z_min,
            z_max,
            color="#ef4444",
            alpha=0.20,
            edgecolor="#dc2626",
        )

    # İniş pisti (3D — yalnızca tek İHA inişli görevlerde göster)
    if not is_swarm and phase != "swarm_track" and landing_pad is not None:
        pad_arr = np.asarray(landing_pad, dtype=np.float64).reshape(-1)
        if pad_arr.size >= 2 and np.all(np.isfinite(pad_arr)):
            pad3 = np.array([pad_arr[0], pad_arr[1], pad_arr[2] if pad_arr.size >= 3 else 0.0])
            _draw_landing_pad_3d(ax3d, pad3)

    # Hedef izleri & işaretleri (3D)
    for t_idx in range(tgt_pos.shape[0]):
        tcol = _TARGET_COLORS[t_idx % len(_TARGET_COLORS)]
        if t_idx < len(target_trails) and len(target_trails[t_idx]) > 1:
            tr = np.asarray(target_trails[t_idx])
            ax3d.plot(tr[:, 0], tr[:, 1], tr[:, 2], linestyle="--", color=tcol, linewidth=1.2, alpha=0.75)
        tp = tgt_pos[t_idx]
        ax3d.scatter([tp[0]], [tp[1]], [tp[2]], color=tcol, marker="*", s=110, edgecolors="#111827", linewidths=0.5)

    # İHA izleri & işaretleri (3D)
    for u_idx in range(uav_pos.shape[0]):
        ucol = _UAV_COLORS[u_idx % len(_UAV_COLORS)]
        if u_idx < len(uav_trails) and len(uav_trails[u_idx]) > 1:
            ur = np.asarray(uav_trails[u_idx])
            ax3d.plot(ur[:, 0], ur[:, 1], ur[:, 2], color=ucol, linewidth=2.0, alpha=0.9)
        up = uav_pos[u_idx]
        ax3d.scatter([up[0]], [up[1]], [up[2]], color=ucol, marker="^", s=85, edgecolors="white", linewidths=0.7)
        # Zemin izdüşümü çizgisi
        ax3d.plot([up[0], up[0]], [up[1], up[1]], [0.0, up[2]], color=ucol, linestyle=":", linewidth=0.8, alpha=0.55)

    # Rüzgar oku (3D üst köşede)
    wind_mag = float(np.linalg.norm(wind[:3])) if wind.size >= 3 else 0.0
    if wind_mag > 0.05:
        w_dir = wind[:3] / wind_mag
        arrow_len = min(half_size * 0.28, 3.0 + 0.9 * wind_mag)
        wx0, wy0, wz0 = -half_size * 0.78, half_size * 0.72, arena_h * 0.85
        ax3d.quiver(
            wx0,
            wy0,
            wz0,
            w_dir[0] * arrow_len,
            w_dir[1] * arrow_len,
            w_dir[2] * arrow_len,
            color="#0284c7",
            linewidth=2.2,
            arrow_length_ratio=0.35,
        )
        ax3d.text(wx0, wy0, wz0 + 1.8, f"Rüzgar {wind_mag:.1f} m/s", color="#0369a1", fontsize=7.5, fontweight="bold")

    # ---------------- SAĞ PANEL: 2D ÜSTTEN TAKTİK GÖRÜNÜM ----------------
    ax2d.set_xlim(-half_size, half_size)
    ax2d.set_ylim(-half_size, half_size)
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.grid(True, linestyle="--", linewidth=0.5, color="#cbd5e1", alpha=0.8)
    ax2d.set_xlabel("X (m)", fontsize=8)
    ax2d.set_ylabel("Y (m)", fontsize=8)
    ax2d.tick_params(labelsize=7)
    ax2d.set_title("2D Üstten Taktik Görünüm & Telemetri", fontsize=10, fontweight="bold", color="#0f172a", pad=6)

    # Engeller (2D)
    for obs in obstacles:
        opos = np.asarray(obs.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
        rad = float(obs.get("radius", 2.0))
        kind = str(obs.get("kind", "cylinder")).lower()
        fc = "#64748b" if kind == "sphere" else "#334155"
        circle = mpatches.Circle((opos[0], opos[1]), rad, facecolor=fc, edgecolor="#0f172a", alpha=0.72, linewidth=0.9)
        ax2d.add_patch(circle)

    # NFZ (2D)
    for nfz in nfzs:
        cxy = np.asarray(nfz.get("center_xy", [0.0, 0.0]), dtype=np.float64)
        rad = float(nfz.get("radius", 5.0))
        nfz_patch = mpatches.Circle(
            (cxy[0], cxy[1]),
            rad,
            facecolor="#ef4444",
            edgecolor="#b91c1c",
            linestyle="--",
            alpha=0.25,
            linewidth=1.4,
        )
        ax2d.add_patch(nfz_patch)
        ax2d.text(cxy[0], cxy[1], "NFZ", color="#991b1b", fontsize=7, ha="center", va="center", fontweight="bold")

    # İniş pisti (2D — yalnızca tek İHA inişli görevlerde göster)
    if not is_swarm and phase != "swarm_track" and landing_pad is not None:
        pad_arr = np.asarray(landing_pad, dtype=np.float64).reshape(-1)
        if pad_arr.size >= 2 and np.all(np.isfinite(pad_arr)):
            pad_patch = mpatches.Circle(
                (pad_arr[0], pad_arr[1]),
                2.5,
                facecolor="#bbf7d0",
                edgecolor="#15803d",
                linewidth=1.8,
                alpha=0.85,
            )
            ax2d.add_patch(pad_patch)
            ax2d.text(pad_arr[0], pad_arr[1], "H", color="#14532d", fontsize=8, ha="center", va="center", fontweight="bold")

    # Hedefler (2D)
    for t_idx in range(tgt_pos.shape[0]):
        tcol = _TARGET_COLORS[t_idx % len(_TARGET_COLORS)]
        if t_idx < len(target_trails) and len(target_trails[t_idx]) > 1:
            tr = np.asarray(target_trails[t_idx])
            ax2d.plot(tr[:, 0], tr[:, 1], linestyle="--", color=tcol, linewidth=1.1, alpha=0.75)
        tp = tgt_pos[t_idx]
        ax2d.scatter([tp[0]], [tp[1]], color=tcol, marker="*", s=120, edgecolors="#111827", linewidths=0.5, zorder=5)
        lock_ring = mpatches.Circle(
            (tp[0], tp[1]),
            4.5,
            facecolor="none",
            edgecolor=tcol,
            linestyle=":",
            linewidth=0.9,
            alpha=0.6,
        )
        ax2d.add_patch(lock_ring)

    # İHA'lar (2D)
    for u_idx in range(uav_pos.shape[0]):
        ucol = _UAV_COLORS[u_idx % len(_UAV_COLORS)]
        if u_idx < len(uav_trails) and len(uav_trails[u_idx]) > 1:
            ur = np.asarray(uav_trails[u_idx])
            ax2d.plot(ur[:, 0], ur[:, 1], color=ucol, linewidth=2.0, alpha=0.9, zorder=4)
        up = uav_pos[u_idx]
        uv = uav_vel[u_idx] if u_idx < uav_vel.shape[0] else np.zeros(3)
        ax2d.scatter([up[0]], [up[1]], color=ucol, marker="^", s=85, edgecolors="white", linewidths=0.8, zorder=6)
        v_xy_mag = float(np.linalg.norm(uv[:2]))
        if v_xy_mag > 0.15:
            scale = min(4.0, v_xy_mag * 0.45)
            ax2d.arrow(
                up[0],
                up[1],
                uv[0] / v_xy_mag * scale,
                uv[1] / v_xy_mag * scale,
                head_width=1.0,
                head_length=1.2,
                fc=ucol,
                ec=ucol,
                alpha=0.85,
                zorder=5,
            )
        if is_swarm:
            ax2d.text(up[0] + 1.1, up[1] + 1.1, f"U{u_idx}", fontsize=7, color=ucol, fontweight="bold", zorder=7)

    # 2D Rüzgar göstergesi
    if wind_mag > 0.05:
        wx_orig, wy_orig = -half_size * 0.85, -half_size * 0.82
        wxy = wind[:2]
        wxy_mag = float(np.linalg.norm(wxy))
        if wxy_mag > 1e-3:
            w_len = min(half_size * 0.22, 2.5 + 0.8 * wxy_mag)
            ax2d.arrow(
                wx_orig,
                wy_orig,
                wxy[0] / wxy_mag * w_len,
                wxy[1] / wxy_mag * w_len,
                head_width=1.2,
                head_length=1.4,
                fc="#0284c7",
                ec="#0284c7",
                linewidth=1.5,
                zorder=7,
            )
            ax2d.text(wx_orig, wy_orig - 3.2, f"Rüzgar: {wind_mag:.1f} m/s", fontsize=7, color="#0369a1", fontweight="bold")

    # Telemetri Kutusu
    if isinstance(locked, (list, tuple, np.ndarray)):
        lock_text = f"{int(np.sum(locked))}/{len(locked)} Kilitli"
    else:
        lock_text = "KİLİTLİ" if bool(locked) else "ARANIYOR"
    col_text = "ÇARPIŞMA!" if collided else "TEMİZ"

    min_sep_line = ""
    if is_swarm and uav_pos.shape[0] > 1:
        dists = []
        for i in range(uav_pos.shape[0]):
            for j in range(i + 1, uav_pos.shape[0]):
                dists.append(float(np.linalg.norm(uav_pos[i] - uav_pos[j])))
        if dists:
            min_sep_line = f"\nMin Ayrım: {min(dists):.1f} m"

    mean_alt = float(np.mean(uav_pos[:, 2])) if uav_pos.shape[1] >= 3 else 0.0
    telemetry = (
        f"Adım: {step:03d} | Faz: {phase}\n"
        f"Toplam Ödül: {cum_reward:+.1f}\n"
        f"İrtifa: {mean_alt:.1f} m | Rüzgar: {wind_mag:.1f} m/s\n"
        f"Kilit: {lock_text} | Durum: {col_text}"
        f"{min_sep_line}"
    )
    box_edge = "#dc2626" if collided else "#1e293b"
    ax2d.text(
        0.02,
        0.98,
        telemetry,
        transform=ax2d.transAxes,
        fontsize=7.6,
        va="top",
        ha="left",
        family="monospace",
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": box_edge, "alpha": 0.90, "linewidth": 1.2},
        zorder=10,
    )

    header = title.strip() or (f"UAV_RL_Lab — {scenario_name}" if scenario_name else "UAV_RL_Lab Simülasyon")
    fig.suptitle(header, fontsize=11.5, fontweight="bold", color="#0f172a", y=0.98)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return rgba[..., :3].copy()


def _write_video(frames: list[np.ndarray], out_path: Path, fps: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = 1000.0 / max(1, int(fps))
    if out_path.suffix.lower() == ".gif":
        imageio.mimsave(str(out_path), frames, duration=duration_ms, loop=0)
        return out_path

    try:
        with imageio.get_writer(
            str(out_path),
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=1,
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        return out_path
    except Exception:
        # MP4/ffmpeg başarısız olursa zarif biçimde GIF'e geri düş
        gif_path = out_path.with_suffix(".gif")
        imageio.mimsave(str(gif_path), frames, duration=duration_ms, loop=0)
        return gif_path


def record_episode_video(
    env: Any,
    policy: Any,
    out_path: str | Path,
    seed: int = 42,
    max_steps: int = 400,
    fps: int = 15,
    frame_skip: int = 2,
    title: str = "",
    is_swarm: bool = False,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Bir simülasyon bölümünü çalıştırır ve 2 panelli (3D + 2D) MP4/GIF video kaydeder."""
    frame_skip = max(1, int(frame_skip))
    out_file = Path(out_path)

    snapshots: list[tuple[dict[str, Any], float]] = []
    uav_trails_history: list[list[list[np.ndarray]]] = []
    target_trails_history: list[list[list[np.ndarray]]] = []

    total_reward = 0.0
    success = False
    steps = 0

    def _capture(snap: dict[str, Any], cur_reward: float, u_trails: list[list[np.ndarray]], t_trails: list[list[np.ndarray]]) -> None:
        snapshots.append((snap, cur_reward))
        uav_trails_history.append([list(tr) for tr in u_trails])
        target_trails_history.append([list(tr) for tr in t_trails])

    uav_trails: list[list[np.ndarray]] = []
    target_trails: list[list[np.ndarray]] = []

    def _update_trails(snap: dict[str, Any]) -> None:
        up = np.asarray(snap.get("uav_positions", np.zeros((1, 3))), dtype=np.float64)
        tp = np.asarray(snap.get("target_positions", np.zeros((1, 3))), dtype=np.float64)
        if up.ndim == 1:
            up = up.reshape(1, -1)
        if tp.ndim == 1:
            tp = tp.reshape(1, -1)
        while len(uav_trails) < up.shape[0]:
            uav_trails.append([])
        while len(target_trails) < tp.shape[0]:
            target_trails.append([])
        for i in range(up.shape[0]):
            uav_trails[i].append(up[i].copy())
        for j in range(tp.shape[0]):
            target_trails[j].append(tp[j].copy())

    if is_swarm:
        obs_dict, _ = env.reset(seed=int(seed))
        _safe_reset_policy(policy, is_swarm=True)
        init_snap = env.get_render_state()
        _update_trails(init_snap)
        _capture(init_snap, total_reward, uav_trails, target_trails)

        for _ in range(int(max_steps)):
            if not env.agents:
                break
            actions = policy.act_swarm(obs_dict, deterministic=deterministic)
            clean_actions = {
                ag: np.clip(np.asarray(actions[ag], dtype=np.float32).reshape(-1), -1.0, 1.0)
                for ag in env.agents
            }
            obs_dict, rewards, terminations, truncations, infos = env.step(clean_actions)
            if rewards:
                total_reward += float(np.mean(list(rewards.values())))
            steps += 1
            if infos and any(bool(i.get("success", False)) for i in infos.values()):
                success = True

            snap = env.get_render_state()
            _update_trails(snap)
            done = (
                not env.agents
                or (terminations and all(terminations.values()))
                or (truncations and all(truncations.values()))
            )
            if steps % frame_skip == 0 or done or steps == int(max_steps):
                _capture(snap, total_reward, uav_trails, target_trails)
            if done:
                break
    else:
        obs, _ = env.reset(seed=int(seed))
        _safe_reset_policy(policy, is_swarm=False)
        init_snap = env.get_render_state()
        _update_trails(init_snap)
        _capture(init_snap, total_reward, uav_trails, target_trails)

        for _ in range(int(max_steps)):
            action = policy.act(obs, deterministic=deterministic)
            act_arr = np.asarray(action, dtype=np.float32)
            if act_arr.ndim == 2 and act_arr.shape[0] == 1:
                act_arr = act_arr[0]
            act_arr = np.clip(act_arr, -1.0, 1.0)

            obs, reward, terminated, truncated, info = env.step(act_arr)
            total_reward += float(reward)
            steps += 1
            if bool(info.get("success", False)):
                success = True

            snap = env.get_render_state()
            _update_trails(snap)
            done = bool(terminated or truncated)
            if steps % frame_skip == 0 or done or steps == int(max_steps):
                _capture(snap, total_reward, uav_trails, target_trails)
            if done:
                break

    # 1200x560 (her iki boyut 16'nın katı -> libx264 için tam uyumlu)
    fig = plt.figure(figsize=(12.0, 5.6), dpi=100, facecolor="#ffffff")
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.07, top=0.88, wspace=0.14)

    frames: list[np.ndarray] = []
    try:
        for idx, (snap, cur_rew) in enumerate(snapshots):
            frame = _render_frame(
                fig=fig,
                ax3d=ax3d,
                ax2d=ax2d,
                snapshot=snap,
                uav_trails=uav_trails_history[idx],
                target_trails=target_trails_history[idx],
                cum_reward=cur_rew,
                title=title,
                is_swarm=is_swarm,
            )
            frames.append(frame)
    finally:
        plt.close(fig)

    saved_path = _write_video(frames, out_file, fps=int(fps))
    return {
        "video_path": str(saved_path),
        "frames": len(frames),
        "total_reward": float(total_reward),
        "success": bool(success),
        "steps": int(steps),
    }
