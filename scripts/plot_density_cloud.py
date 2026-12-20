"""Generate 2D density-concentration point-cloud figures from results/seed42/*.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "seed42"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("terminal_rl_qwen3_4b_s42", "Terminal RL (γ=1.0)", "#d62728"),
    ("discounted_terminal_rl_qwen3_4b_s42", "Disc. Terminal RL (γ=0.9)", "#ff7f0e"),
    ("discounted_dense_rl_qwen3_4b_s42", "Disc. Dense RL (γ=0.9)", "#2ca02c"),
    ("oracle_rl_centered_qwen3_4b_s42", "Oracle RL (centered)", "#17becf"),
    ("opsd_frozen_qwen3_4b_s42", "OPSD (frozen 4B)", "#9467bd"),
    ("opd_qwen3_4b_from_14b_s42", "OPD (14B teacher)", "#1f77b4"),
]


def _kde2d(
    xs: np.ndarray,
    ys: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    bw_scale: float = 0.35,
) -> np.ndarray:
    """Lightweight 2D Gaussian KDE in pure NumPy (no scipy dependency)."""
    if len(xs) < 3:
        return np.zeros_like(gx)
    sx = max(float(np.std(xs)), 1e-3) * bw_scale
    sy = max(float(np.std(ys)), 1e-3) * bw_scale
    dx = (gx[..., None] - xs[None, None, :]) / sx
    dy = (gy[..., None] - ys[None, None, :]) / sy
    z = np.exp(-0.5 * (dx * dx + dy * dy)).mean(axis=-1)
    return z


def load_runs() -> dict[str, list[dict]]:
    return {
        f.stem: [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        for f in sorted(RESULTS_DIR.glob("*.jsonl"))
    }


def plot_density_clouds(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # --- Panel A: Credit-Assignment Concentration Cloud ---
    # X: Decision-Token Credit Share (%), Y: Blunder Localization Rate (%)
    ax = axes[0]
    gx, gy = np.meshgrid(np.linspace(25, 102, 140), np.linspace(0, 105, 140))

    for run_id, label, color in ARMS:
        rows = runs[run_id]
        pts = [
            (r["token_credit/share_decision"] * 100.0, r["credit/blunder_localization_rate"] * 100.0)
            for r in rows
            if r.get("token_credit/share_decision", 0.0) > 0.01
            and "credit/blunder_localization_rate" in r
        ]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])

        # Slight jitter only if completely constant (e.g. oracle_rl_centered at 100%) so contour renders
        ys_kde = ys + np.random.default_rng(42).normal(0, 1.2, size=len(ys)) if np.std(ys) < 1e-6 else ys
        z = _kde2d(xs, ys_kde, gx, gy, bw_scale=0.55)
        z_max = float(z.max())
        if z_max > 0:
            levels = [0.25 * z_max, 0.55 * z_max, 0.80 * z_max, z_max * 1.01]
            ax.contourf(gx, gy, z, levels=levels, colors=[color], alpha=0.14)
            ax.contour(gx, gy, z, levels=levels[:3], colors=[color], linewidths=1.2, alpha=0.7)

        ax.scatter(xs, ys, s=22, color=color, alpha=0.55, edgecolors="none", label=label)
        # Density centroid marker
        ax.scatter(
            [float(np.median(xs))],
            [float(np.median(ys))],
            s=110,
            color=color,
            edgecolor="black",
            linewidth=1.1,
            zorder=6,
        )

    ax.axvline(41.3, color="#666666", linestyle=":", linewidth=1.2, label="Uniform token share (~41%)")
    ax.set_title("Credit-Assignment Density Cloud\n(Token Surgicality vs. Turn Blunder Localization)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Decision-Token Credit Share (%)")
    ax.set_ylabel("Blunder Localization Rate (%)")
    ax.set_xlim(28, 102)
    ax.set_ylim(0, 106)
    ax.grid(True, alpha=0.22)

    # --- Panel B: Policy Dynamics Concentration Cloud ---
    # X: log10(Entropy), Y: Online Train Win Rate (%)
    ax = axes[1]
    gx2, gy2 = np.meshgrid(np.linspace(-3.2, -0.7, 140), np.linspace(-2, 65, 140))

    for run_id, label, color in ARMS:
        rows = runs[run_id]
        pts = [
            (np.log10(max(r["train/entropy"], 1e-4)), r["task/win_rate"] * 100.0)
            for r in rows
            if "train/entropy" in r and "task/win_rate" in r
        ]
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])

        z = _kde2d(xs, ys, gx2, gy2, bw_scale=0.55)
        z_max = float(z.max())
        if z_max > 0:
            levels = [0.25 * z_max, 0.55 * z_max, 0.80 * z_max, z_max * 1.01]
            ax.contourf(gx2, gy2, z, levels=levels, colors=[color], alpha=0.14)
            ax.contour(gx2, gy2, z, levels=levels[:3], colors=[color], linewidths=1.2, alpha=0.7)

        ax.scatter(xs, ys, s=22, color=color, alpha=0.55, edgecolors="none", label=label)
        ax.scatter(
            [float(np.median(xs))],
            [float(np.median(ys))],
            s=110,
            color=color,
            edgecolor="black",
            linewidth=1.1,
            zorder=6,
        )

    ax.set_title("Policy Dynamics Density Cloud\n(Entropy Regime vs. Online Solve Rate)", fontweight="bold", fontsize=11)
    ax.set_xlabel("log10(Mean Token Entropy)  ← sharper / collapsed   |   more diverse →")
    ax.set_ylabel("Batch Solve Rate (%)")
    ax.set_xlim(-3.15, -0.75)
    ax.set_ylim(-2, 62)
    ax.grid(True, alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Density-Concentration Point Clouds Across 600 Training Steps (6 Core Arms, Seed 42)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])

    out_path = FIG_DIR / "fig05_density_point_cloud.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_density_clouds(load_runs())
