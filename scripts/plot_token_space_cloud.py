"""Render token-space credit density point cloud and per-token episode strip from real Qwen3-4B rollouts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DUMP_PATH = ROOT / "results" / "token_space_dump.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("terminal_rl", "Terminal RL (γ=1.0, sparse)"),
    ("discounted_terminal_rl", "Discounted Terminal RL (γ=0.9)"),
    ("discounted_dense_rl", "Discounted Dense RL (γ=0.9)"),
    ("oracle_rl_centered", "Oracle RL (centered 1-step)"),
    ("opd", "OPD (frozen 14B teacher)"),
    ("opsd_frozen", "OPSD (frozen 4B + per-turn ref)"),
]


def plot_token_space_cloud(tokens: list[dict]) -> None:
    rng = np.random.default_rng(42)

    # Filter to standard-length valid turns so within-turn position [0, 1] aligns cleanly
    # (0.0 = <move>, ~0.25-0.65 = operands & operator, ~0.75-1.0 = </move> + EOS)
    valid_toks = [t for t in tokens if 6 <= t["turn_len"] <= 20]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), sharex=True)
    axes_flat = axes.ravel()

    # Pre-extract x positions with tiny jitter so overlapping discrete positions show true density
    x_raw = np.array([t["norm_turn_pos"] for t in valid_toks], dtype=np.float64)
    x_jit = np.clip(x_raw + rng.normal(0, 0.015, size=len(x_raw)), 0.0, 1.0)

    is_dec = np.array([t["role"] == "decision" for t in valid_toks])
    is_fatal_dec = np.array(
        [t["role"] == "decision" and t["v_before"] > 0.5 and t["v_after"] < 0.5 for t in valid_toks]
    )
    is_good_dec = np.array(
        [t["role"] == "decision" and t["v_before"] > 0.5 and t["v_after"] > 0.5 for t in valid_toks]
    )
    is_boiler = ~is_dec

    for ax, (key, title) in zip(axes_flat, METHODS):
        w = np.array([t["w"][key] for t in valid_toks], dtype=np.float64)

        # Background 2D density cloud (hexbin of |w_t| concentration across all tokens)
        if key in ("opd", "opsd_frozen"):
            y_lim = (-6.5, 2.5)
            w_plot = np.clip(w, y_lim[0], y_lim[1])
        else:
            y_lim = (-2.6, 2.8)
            w_plot = np.clip(w, y_lim[0], y_lim[1])

        # Shaded decision-token region
        ax.axvspan(0.24, 0.68, color="#f4f0ff", alpha=0.55, zorder=0)
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)

        # 1. Boilerplate tokens (gray cloud)
        ax.scatter(
            x_jit[is_boiler],
            w_plot[is_boiler],
            s=10,
            color="#9aa0a6",
            alpha=0.22,
            edgecolors="none",
            zorder=2,
            label="Boilerplate / tag tokens (<move>, </move>)" if key == "terminal_rl" else None,
        )

        # 2. Good/surviving decision tokens (teal/blue cloud)
        ax.scatter(
            x_jit[is_good_dec],
            w_plot[is_good_dec],
            s=14,
            color="#1a73e8",
            alpha=0.35,
            edgecolors="none",
            zorder=3,
            label="Decision tokens (surviving move, V*=1)" if key == "terminal_rl" else None,
        )

        # 3. Fatal blunder decision tokens (crimson cloud)
        ax.scatter(
            x_jit[is_fatal_dec],
            w_plot[is_fatal_dec],
            s=16,
            color="#d93025",
            alpha=0.45,
            edgecolors="none",
            zorder=4,
            label="Decision tokens (fatal blunder, V*: 1→0)" if key == "terminal_rl" else None,
        )

        # Overlay binned |w_t| density profile (shows where credit magnitude actually lives!)
        bins = np.linspace(0.0, 1.0, 13)
        bx, by_abs = [], []
        for i in range(len(bins) - 1):
            m = (x_raw >= bins[i]) & (x_raw < bins[i + 1] + (1e-6 if i == len(bins) - 2 else 0))
            if m.sum() >= 10:
                bx.append(0.5 * (bins[i] + bins[i + 1]))
                by_abs.append(float(np.mean(np.abs(w[m]))))
        ax_r = ax.twinx()
        ax_r.plot(bx, by_abs, color="#111111", linewidth=2.0, linestyle="-", alpha=0.85, zorder=5)
        ax_r.fill_between(bx, 0, by_abs, color="#111111", alpha=0.07, zorder=1)
        ax_r.set_ylim(0, max(max(by_abs) * 1.25, 0.5))
        ax_r.tick_params(axis="y", labelsize=8, colors="#444444")
        if key in ("discounted_dense_rl", "opsd_frozen"):
            ax_r.set_ylabel("Mean |w_t| density profile", fontsize=8.5, color="#333333")

        # Decision share annotation
        dec_mass = float(np.sum(np.abs(w[is_dec])))
        tot_mass = float(np.sum(np.abs(w))) + 1e-12
        dec_pct = 100.0 * dec_mass / tot_mass
        ax.text(
            0.03,
            0.94,
            f"Decision |w_t| share: {dec_pct:.1f}%",
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
            verticalalignment="top",
            zorder=6,
        )

        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_ylim(*y_lim)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.2)

    for ax in axes[:, 0]:
        ax.set_ylabel("Signed Per-Token Credit  w_t")
    for ax in axes[1, :]:
        ax.set_xlabel("Within-Turn Pos (0: <move> | 0.25–0.65: a op b | 1: </move>)", fontsize=8.5)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Add black line legend entry for mean |w_t| profile
    from matplotlib.lines import Line2D

    handles.append(Line2D([0], [0], color="#111111", lw=2.0))
    labels.append("Mean |w_t| magnitude profile (right axis)")

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"Token-Space Credit Concentration Cloud ({len(valid_toks):,} Real Qwen3-4B Tokens Across 128 Frozen Rollouts)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.075, 1, 0.955])
    out = FIG_DIR / "fig06_token_space_credit_cloud.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_worked_episode_strip(tokens: list[dict]) -> None:
    """Plot a real failed multi-step rollout token-by-token across all 6 methods."""
    by_rollout: dict[str, list[dict]] = defaultdict(list)
    for t in tokens:
        by_rollout[t["rollout_id"]].append(t)

    # Pick a failed rollout from a MIXED win/loss group so Terminal & Discounted RL also have nonzero credit
    candidates = [
        rs
        for rs in by_rollout.values()
        if (not rs[0]["won"])
        and rs[0]["fatal_turn"] is not None
        and rs[0]["fatal_turn"] >= 1
        and 2 <= rs[0]["num_turns"] <= 4
        and len(rs) <= 48
        and any(abs(t["w"]["terminal_rl"]) > 1e-4 for t in rs)
    ]
    if not candidates:
        candidates = [
            rs
            for rs in by_rollout.values()
            if (not rs[0]["won"])
            and rs[0]["fatal_turn"] is not None
            and 2 <= rs[0]["num_turns"] <= 4
            and len(rs) <= 48
            and any(abs(t["w"]["terminal_rl"]) > 1e-4 for t in rs)
        ]
    ep = candidates[0]

    mat = np.zeros((len(METHODS), len(ep)), dtype=np.float64)
    for row_i, (key, _) in enumerate(METHODS):
        vals = np.array([t["w"][key] for t in ep], dtype=np.float64)
        # Scale each row by its 98th-percentile |w| so color intensity is comparable across methods
        scale = max(float(np.percentile(np.abs(vals), 98)), 1e-6)
        mat[row_i] = np.clip(vals / scale, -1.0, 1.0)

    fig, ax = plt.subplots(figsize=(16.5, 4.6))
    cmap = plt.cm.RdBu
    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)

    # Vertical dividers between turns + highlight fatal turn
    turn_starts = [0]
    for i in range(1, len(ep)):
        if ep[i]["turn_idx"] != ep[i - 1]["turn_idx"]:
            turn_starts.append(i)
            ax.axvline(i - 0.5, color="#111111", linewidth=2.0)
    turn_starts.append(len(ep))

    fatal_k = ep[0]["fatal_turn"]
    for t_i in range(len(turn_starts) - 1):
        s, e = turn_starts[t_i], turn_starts[t_i + 1]
        mid = 0.5 * (s + e - 1)
        if t_i < fatal_k:
            lbl, col = f"Turn {t_i}: GOOD (V*=1)", "#137333"
        elif t_i == fatal_k:
            lbl, col = f"Turn {t_i}: FATAL BLUNDER (V*: 1→0)", "#c5221f"
        else:
            lbl, col = f"Turn {t_i}: DOOMED (V*=0)", "#5f6368"
        ax.text(mid, -0.78, lbl, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)

    tok_labels = [t["token"].replace("\n", "\\n").replace("<|im_end|>", "EOS") for t in ep]
    ax.set_xticks(range(len(ep)))
    ax.set_xticklabels(tok_labels, rotation=55, ha="right", fontsize=8)
    for tick_i, tick in enumerate(ax.get_xticklabels()):
        if ep[tick_i]["role"] == "decision":
            tick.set_fontweight("bold")
            tick.set_color("#0b57d0")

    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([title for _, title in METHODS], fontsize=9.5)

    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025)
    cbar.set_label("Normalized Credit  w_t  (Red = penalize, Blue = reinforce)", fontsize=8.5)

    fig.suptitle(
        "Token-by-Token Credit Assignment on One Real Failed Trajectory (Blue Labels = Executed <move> Decision Tokens)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = FIG_DIR / "fig07_episode_token_heatmap.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    data = json.loads(DUMP_PATH.read_text())
    tokens = data["tokens"]
    plot_token_space_cloud(tokens)
    plot_worked_episode_strip(tokens)


if __name__ == "__main__":
    main()
