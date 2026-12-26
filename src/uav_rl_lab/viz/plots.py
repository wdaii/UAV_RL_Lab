"""Eğitim eğrileri, stres testi ısı haritaları, iterasyon ilerlemesi ve sürü grafikleri."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Renk körlüğü dostu net palet (Okabe-Ito + kurumsal tonlar)
_PALETTE = [
    "#2563eb",
    "#ea580c",
    "#16a34a",
    "#9333ea",
    "#0891b2",
    "#dc2626",
    "#ca8a04",
    "#4f46e5",
]

_LOWER_IS_BETTER = {
    "collision_rate",
    "nfz_rate",
    "oob_rate",
    "mean_target_dist",
    "landing_error_mean",
    "energy_mean",
    "jerk_mean",
    "swarm_uav_collision_rate",
    "inference_ms_per_step",
}

_PERCENT_METRICS = {
    "success_rate",
    "collision_rate",
    "nfz_rate",
    "oob_rate",
    "track_ratio",
    "swarm_coverage_mean",
    "swarm_uav_collision_rate",
}


def _short_scenario_label(name: str) -> str:
    parts = str(name).split("_")
    if len(parts) <= 2:
        return str(name)
    return f"{parts[0]}\n{' '.join(parts[1:3])}"


def _extract_scenario_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if isinstance(report.get("scenarios"), dict) and report["scenarios"]:
        return dict(report["scenarios"])
    summaries = report.get("summaries") or []
    return {str(s["scenario"]): dict(s) for s in summaries if "scenario" in s}


def _ordered_scenarios(reports: dict[str, dict[str, Any]]) -> list[str]:
    ordered: list[str] = []
    for rep in reports.values():
        sc_map = _extract_scenario_map(rep)
        for sc in sc_map.keys():
            if sc not in ordered:
                ordered.append(sc)
    return ordered


def _to_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _rolling_smooth(y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    n = y.size
    if n == 0:
        return y, np.zeros_like(y)
    w = max(1, min(int(window), n))
    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - w + 1)
        seg = y[lo : i + 1]
        means[i] = float(np.mean(seg))
        stds[i] = float(np.std(seg)) if seg.size > 1 else 0.0
    return means, stds


def _format_steps_axis(x: float, _pos: int) -> str:
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}k"
    return f"{int(x)}"


def plot_learning_curves(
    exp_dirs: list[str | Path],
    labels: list[str],
    out_path: str | Path,
    metric: str = "eval_reward",
    title: str = "",
) -> Path:
    """Birden fazla deneyin `logs/metrics.csv` dosyalarından öğrenme eğrileri çizer."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150, facecolor="#ffffff")
    plotted_any = False

    for idx, exp_ref in enumerate(exp_dirs):
        label = labels[idx] if idx < len(labels) else Path(exp_ref).name
        color = _PALETTE[idx % len(_PALETTE)]
        p = Path(exp_ref)
        csv_path = p if p.is_file() else (p / "logs" / "metrics.csv")
        if not csv_path.is_file():
            continue

        steps: list[float] = []
        vals: list[float] = []
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if metric not in row:
                    continue
                s = _to_float(row.get("step"))
                v = _to_float(row.get(metric))
                if math.isfinite(s) and math.isfinite(v):
                    steps.append(s)
                    vals.append(v)

        if not steps:
            continue

        order = np.argsort(steps)
        x_arr = np.asarray(steps, dtype=np.float64)[order]
        y_arr = np.asarray(vals, dtype=np.float64)[order]
        win = max(1, min(15, max(1, y_arr.size // 6)))
        y_smooth, y_std = _rolling_smooth(y_arr, window=win)

        ax.plot(x_arr, y_arr, color=color, alpha=0.22, linewidth=1.0)
        ax.plot(x_arr, y_smooth, color=color, linewidth=2.2, label=label)
        if y_arr.size >= 4:
            ax.fill_between(x_arr, y_smooth - y_std, y_smooth + y_std, color=color, alpha=0.12)
        plotted_any = True

    if not plotted_any:
        ax.text(
            0.5,
            0.5,
            f"'{metric}' metriği için veri bulunamadı.",
            ha="center",
            va="center",
            fontsize=11,
            color="#64748b",
            transform=ax.transAxes,
        )

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_steps_axis))
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6, color="#cbd5e1")
    ax.set_xlabel("Eğitim Adımı (Timesteps)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylabel(metric, fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_title(
        title.strip() or f"Öğrenme Eğrileri — {metric}",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    if plotted_any:
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9, loc="best")

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_stress_heatmap(
    reports_by_model: dict[str, dict[str, Any]],
    metric: str = "success_rate",
    out_path: str | Path = "heatmap.png",
    title: str = "",
) -> Path:
    """Modeller x Senaryolar stres testi performans ısı haritası (heatmap) oluşturur."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    models = list(reports_by_model.keys())
    scenarios = _ordered_scenarios(reports_by_model)

    n_m = max(1, len(models))
    n_s = max(1, len(scenarios))
    mat = np.full((n_m, n_s), np.nan, dtype=np.float64)

    for i, model_name in enumerate(models):
        sc_map = _extract_scenario_map(reports_by_model[model_name])
        for j, sc in enumerate(scenarios):
            if sc in sc_map:
                mat[i, j] = _to_float(sc_map[sc].get(metric))

    is_pct = metric in _PERCENT_METRICS
    display_mat = mat * 100.0 if is_pct else mat
    cmap_name = "RdYlGn_r" if metric in _LOWER_IS_BETTER else "RdYlGn"

    fig_w = max(8.5, 1.25 * n_s + 2.6)
    fig_h = max(4.2, 0.72 * n_m + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150, facecolor="#ffffff")

    finite_vals = display_mat[np.isfinite(display_mat)]
    if is_pct:
        vmin, vmax = 0.0, 100.0
    elif finite_vals.size > 0:
        vmin = float(np.min(finite_vals))
        vmax = float(np.max(finite_vals))
        if math.isclose(vmin, vmax):
            vmin -= 1.0
            vmax += 1.0
    else:
        vmin, vmax = 0.0, 1.0

    base_cmap = plt.get_cmap(cmap_name)
    if hasattr(base_cmap, "with_extremes"):
        cmap = base_cmap.with_extremes(bad="#e2e8f0")
    else:
        cmap = base_cmap.copy()
        cmap.set_bad(color="#e2e8f0")
    im = ax.imshow(display_mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels([_short_scenario_label(s) for s in scenarios], fontsize=8.5, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=9.5, fontweight="bold")

    # Hücre içi etiketler (arka plan parlaklığına göre siyah/beyaz kontrast)
    span = max(1e-9, vmax - vmin)
    for i in range(len(models)):
        for j in range(len(scenarios)):
            val = display_mat[i, j]
            if not math.isfinite(val):
                txt = "N/A"
                txt_color = "#475569"
            else:
                txt = f"{val:.0f}%" if is_pct else f"{val:.1f}"
                norm_v = np.clip((val - vmin) / span, 0.0, 1.0)
                r, g, b, _ = cmap(norm_v)
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                txt_color = "#ffffff" if luminance < 0.52 else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label(f"{metric} (%)" if is_pct else metric, fontsize=9)
    ax.set_title(
        title.strip() or f"Stres Testi Isı Haritası — {metric}",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )

    fig.tight_layout()
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_iteration_progression(
    reports_by_version: dict[str, dict[str, Any]],
    out_path: str | Path,
    title: str = "",
) -> Path:
    """v1 -> v2 -> v3 -> v4 iterasyon gelişimini %95 GA hata çubuklarıyla çizer."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    versions = list(reports_by_version.keys())
    scenarios = _ordered_scenarios(reports_by_version)
    n_v = max(1, len(versions))
    n_s = max(1, len(scenarios))

    fig_w = max(10.0, 1.35 * n_s + 2.0)
    fig, (ax_suc, ax_rew) = plt.subplots(2, 1, figsize=(fig_w, 7.6), dpi=150, sharex=True, facecolor="#ffffff")

    x = np.arange(len(scenarios), dtype=np.float64)
    total_bar_width = 0.78
    bar_w = total_bar_width / n_v

    for v_idx, ver in enumerate(versions):
        color = _PALETTE[v_idx % len(_PALETTE)]
        sc_map = _extract_scenario_map(reports_by_version[ver])
        offset = (v_idx - (n_v - 1) / 2.0) * bar_w

        suc_means = np.zeros(len(scenarios))
        suc_lo = np.zeros(len(scenarios))
        suc_hi = np.zeros(len(scenarios))
        rew_means = np.zeros(len(scenarios))
        rew_lo = np.zeros(len(scenarios))
        rew_hi = np.zeros(len(scenarios))

        for s_idx, sc in enumerate(scenarios):
            row = sc_map.get(sc, {})
            sm = _to_float(row.get("success_rate"))
            sl = _to_float(row.get("success_ci_low"))
            sh = _to_float(row.get("success_ci_high"))
            if math.isfinite(sm):
                suc_means[s_idx] = sm * 100.0
                suc_lo[s_idx] = max(0.0, (sm - (sl if math.isfinite(sl) else sm)) * 100.0)
                suc_hi[s_idx] = max(0.0, ((sh if math.isfinite(sh) else sm) - sm) * 100.0)

            rm = _to_float(row.get("reward_mean"))
            rl = _to_float(row.get("reward_ci_low"))
            rh = _to_float(row.get("reward_ci_high"))
            if math.isfinite(rm):
                rew_means[s_idx] = rm
                rew_lo[s_idx] = max(0.0, rm - (rl if math.isfinite(rl) else rm))
                rew_hi[s_idx] = max(0.0, (rh if math.isfinite(rh) else rm) - rm)

        gen_score = _to_float(reports_by_version[ver].get("overall", {}).get("generalization_score"))
        legend_lbl = f"{ver} (Gen: {gen_score:.1f})" if math.isfinite(gen_score) else ver

        ax_suc.bar(
            x + offset,
            suc_means,
            width=bar_w * 0.92,
            color=color,
            alpha=0.88,
            label=legend_lbl,
            yerr=[suc_lo, suc_hi],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
        ax_rew.bar(
            x + offset,
            rew_means,
            width=bar_w * 0.92,
            color=color,
            alpha=0.88,
            yerr=[rew_lo, rew_hi],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )

    ax_suc.set_ylim(0.0, 112.0)
    ax_suc.set_ylabel("Başarı Oranı (% ± %95 GA)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax_suc.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6, color="#cbd5e1")
    ax_suc.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=min(4, max(1, len(versions))),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )

    ax_rew.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_rew.set_ylabel("Ortalama Ödül (± %95 GA)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax_rew.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6, color="#cbd5e1")
    ax_rew.set_xticks(x)
    ax_rew.set_xticklabels([_short_scenario_label(s) for s in scenarios], fontsize=8.5, rotation=18, ha="right")

    fig.suptitle(
        title.strip() or "İterasyon Gelişimi (v1 → v4) — Senaryo Bazlı Performans",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_swarm_metrics(
    reports_by_model: dict[str, dict[str, Any]],
    out_path: str | Path,
    title: str = "",
) -> Path:
    """4 İHA sürü modellerinin kaplama, çarpışma, minimum ayrım ve başarı panosunu çizer."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    models = list(reports_by_model.keys())
    scenarios = _ordered_scenarios(reports_by_model)
    n_m = max(1, len(models))
    x = np.arange(len(scenarios), dtype=np.float64)
    bar_w = 0.78 / n_m

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=150, facecolor="#ffffff")
    ax_cov, ax_col, ax_sep, ax_suc = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for m_idx, model_name in enumerate(models):
        color = _PALETTE[m_idx % len(_PALETTE)]
        sc_map = _extract_scenario_map(reports_by_model[model_name])
        offset = (m_idx - (n_m - 1) / 2.0) * bar_w

        cov_vals = np.array(
            [max(0.0, _to_float(sc_map.get(sc, {}).get("swarm_coverage_mean")) * 100.0) if math.isfinite(_to_float(sc_map.get(sc, {}).get("swarm_coverage_mean"))) else 0.0 for sc in scenarios]
        )
        col_vals = np.array(
            [max(0.0, _to_float(sc_map.get(sc, {}).get("swarm_uav_collision_rate")) * 100.0) if math.isfinite(_to_float(sc_map.get(sc, {}).get("swarm_uav_collision_rate"))) else 0.0 for sc in scenarios]
        )
        sep_vals = np.array(
            [max(0.0, _to_float(sc_map.get(sc, {}).get("swarm_min_sep_mean"))) if math.isfinite(_to_float(sc_map.get(sc, {}).get("swarm_min_sep_mean"))) else 0.0 for sc in scenarios]
        )
        suc_vals = np.array(
            [max(0.0, _to_float(sc_map.get(sc, {}).get("success_rate")) * 100.0) if math.isfinite(_to_float(sc_map.get(sc, {}).get("success_rate"))) else 0.0 for sc in scenarios]
        )

        ax_cov.bar(x + offset, cov_vals, width=bar_w * 0.9, color=color, alpha=0.88, label=model_name)
        ax_col.bar(x + offset, col_vals, width=bar_w * 0.9, color=color, alpha=0.88)
        ax_sep.bar(x + offset, sep_vals, width=bar_w * 0.9, color=color, alpha=0.88)
        ax_suc.bar(x + offset, suc_vals, width=bar_w * 0.9, color=color, alpha=0.88)

    short_labels = [_short_scenario_label(s) for s in scenarios]

    ax_cov.set_title("Hedef Kaplama Oranı (%)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax_cov.set_ylim(0.0, 108.0)
    ax_cov.set_ylabel("Kaplama (%)", fontsize=9)

    ax_col.set_title("İHA-İHA Çarpışma Oranı (%)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax_col.set_ylim(0.0, 108.0)
    ax_col.set_ylabel("Çarpışma (%)", fontsize=9)

    ax_sep.set_title("Minimum İHA Ayrımı (m)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax_sep.axhline(3.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Güvenli Eşik (3.0 m)")
    ax_sep.set_ylabel("Mesafe (m)", fontsize=9)
    ax_sep.legend(loc="upper right", fontsize=8, frameon=True)

    ax_suc.set_title("Görev Başarı Oranı (%)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax_suc.set_ylim(0.0, 108.0)
    ax_suc.set_ylabel("Başarı (%)", fontsize=9)

    for ax in (ax_cov, ax_col, ax_sep, ax_suc):
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=7.8, rotation=22, ha="right")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.55, alpha=0.6, color="#cbd5e1")

    handles, leg_labels = ax_cov.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=min(5, max(1, len(models))),
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            fontsize=9.5,
        )

    fig.suptitle(
        title.strip() or "4 İHA İşbirlikçi Sürü Performans Panosu",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file
