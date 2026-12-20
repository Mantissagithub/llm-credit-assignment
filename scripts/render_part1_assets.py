"""Render Figures 1-5 in dark-notion-folio theme into assets/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme_folio import (
    BG,
    BORDER,
    CARD,
    FONT_MONO,
    FONT_SANS,
    PALETTE,
    SURFACE,
    TEXT_PRI,
    TEXT_SEC,
    TEXT_TER,
    add_title_and_subtitle,
    apply_folio_theme,
    kde2d,
    style_axis,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
DUMP_PATH = ROOT / "results" / "token_space_dump.json"


def fig01_credit_spectrum() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    add_title_and_subtitle(
        fig,
        "Credit-Assignment Granularity & the N/K Prompt-Diversity Tradeoff",
        "Fixed rollout budget (64 episodes / step) on multi-step Countdown (Qwen3-4B, LoRA r=32)",
        y_title=0.96,
    )

    cards = [
        (
            "Terminal RL",
            "GRPO / RLOO (g = 1.0)",
            PALETTE["terminal_rl"],
            "O(1) bits / episode",
            "K = 8  ->  8 prompts / step",
            "1× H100",
            "Flat scalar A_traj broadcast\nacross every turn & tag token.\nHigh variance; entropy collapse.",
            [0.65] * 12,
        ),
        (
            "Discounted RL",
            "Turn-Level (g = 0.90)",
            PALETTE["discounted_dense_rl"],
            "O(H) bits / episode",
            "K = 8  ->  8 prompts / step",
            "1× H100",
            "Non-telescoping progress +\nper-turn baseline. Rescues RL\n& beats 14B OPD on pass@1.",
            [0.35, 0.35, 0.35, 0.55, 0.55, 0.55, 0.85, 0.85, 0.85, 0.0, 0.0, 0.0],
        ),
        (
            "Oracle RL",
            "Exact 1-Step V*(s) Ceiling",
            PALETTE["oracle_rl_centered"],
            "O(H) exact bits",
            "K = 8  ->  8 prompts / step",
            "1× H100",
            "Zero-mean centered 1-step\nsolver oracle. 100% blunder\nlocalization; flat inside turn.",
            [0.45, 0.45, 0.45, -0.95, -0.95, -0.95, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        ),
        (
            "OPSD / OPD",
            "Reverse-KL Token Distillation",
            PALETTE["opsd_frozen"],
            "O(T) bits / episode",
            "K = 1  ->  64 prompts / step",
            "1× / 2× H100",
            "Per-token log π_T − log π_S.\n98–100% mass on <move> tokens;\npreserves high-entropy pass@8.",
            [0.02, 0.92, 0.03, 0.02, -0.98, 0.72, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01],
        ),
    ]

    x_positions = [2.5, 26.8, 51.1, 75.4]
    card_w = 22.1
    card_y = 6.0
    card_h = 44.5

    for idx, (x0, (name, sub, col, bits, div, gpu, desc, bars)) in enumerate(zip(x_positions, cards)):
        # Card background
        rect = patches.FancyBboxPatch(
            (x0, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=CARD,
            edgecolor=BORDER,
            linewidth=1.2,
        )
        ax.add_patch(rect)
        # Colored top accent strip
        accent = patches.FancyBboxPatch(
            (x0 + 0.3, card_y + card_h - 0.8),
            card_w - 0.6,
            1.1,
            boxstyle="round,pad=0.0,rounding_size=0.5",
            facecolor=col,
            edgecolor="none",
        )
        ax.add_patch(accent)

        ax.text(x0 + 1.4, card_y + card_h - 3.6, name, fontsize=12, fontweight="bold", color=TEXT_PRI)
        ax.text(x0 + 1.4, card_y + card_h - 6.7, sub, fontsize=8.5, color=col, fontfamily=FONT_MONO)

        # Mini token-credit bar schematic inside card
        mini_y = card_y + 23.0
        mini_h = 11.0
        mini_box = patches.FancyBboxPatch(
            (x0 + 1.4, mini_y),
            card_w - 2.8,
            mini_h,
            boxstyle="round,pad=0.2,rounding_size=0.8",
            facecolor=SURFACE,
            edgecolor=BORDER,
            linewidth=0.8,
        )
        ax.add_patch(mini_box)
        mid_y = mini_y + mini_h * 0.5
        ax.plot([x0 + 2.0, x0 + card_w - 2.0], [mid_y, mid_y], color=BORDER, lw=0.8)

        bw = (card_w - 4.4) / len(bars)
        for bi, bv in enumerate(bars):
            bx = x0 + 2.2 + bi * bw
            bh = bv * (mini_h * 0.40)
            bcol = col if bv >= 0 else PALETTE["terminal_rl"]
            by = mid_y if bh >= 0 else mid_y + bh
            ax.add_patch(
                patches.Rectangle(
                    (bx + 0.12, by),
                    bw - 0.24,
                    max(abs(bh), 0.25),
                    facecolor=bcol,
                    alpha=0.88 if abs(bv) > 0.1 else 0.35,
                    edgecolor="none",
                )
            )
        ax.text(
            x0 + card_w / 2,
            mini_y - 2.0,
            "Credit weight w_t across episode tokens",
            fontsize=7.3,
            color=TEXT_TER,
            ha="center",
            fontfamily=FONT_MONO,
        )

        # Specs pills
        specs = [("Signal", bits), ("Diversity", div), ("Compute", gpu)]
        sy = card_y + 16.5
        for sk, sv in specs:
            ax.text(x0 + 1.4, sy, f"{sk}:", fontsize=8, color=TEXT_TER)
            ax.text(x0 + 7.2, sy, sv, fontsize=8, color=TEXT_PRI, fontfamily=FONT_MONO)
            sy -= 2.8

        # Description
        ax.text(x0 + 1.4, card_y + 2.0, desc, fontsize=8.0, color=TEXT_SEC, va="bottom", linespacing=1.35)

        # Progression arrow between cards
        if idx < len(cards) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.7, card_y + card_h / 2),
                xytext=(x0 + card_w + 0.7, card_y + card_h / 2),
                arrowprops=dict(arrowstyle="->", color=TEXT_TER, lw=1.4),
            )

    # Bottom spectrum bar
    ax.annotate(
        "",
        xy=(97.0, 2.2),
        xytext=(3.0, 2.2),
        arrowprops=dict(arrowstyle="->", color=TEXT_SEC, lw=1.3),
    )
    ax.text(3.0, 3.2, "Sparse / Uniform Credit  (low SNR, low prompt diversity)", fontsize=8.5, color=TEXT_SEC)
    ax.text(97.0, 3.2, "Dense / Surgical Token Credit  (high SNR, 8× prompt diversity)", fontsize=8.5, color=TEXT_SEC, ha="right")

    fig.savefig(ASSETS / "fig01_credit_spectrum.png")
    plt.close(fig)


def fig02_countdown_oracle_tree() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 6.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    add_title_and_subtitle(
        fig,
        "Multi-Step Countdown: Budget-Aware Exact Oracle & Dynamic Per-Turn OPSD",
        "Exact iterative-deepening solver computes V*(s, steps_left) at every turn and re-solves OPSD after valid deviations",
        y_title=0.96,
    )

    def draw_node(x, y, w, h, title, body, border_col, badge=None, badge_col=None):
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.4,rounding_size=1.2",
                facecolor=CARD,
                edgecolor=border_col,
                linewidth=1.5,
            )
        )
        ax.text(x + 1.2, y + h - 2.4, title, fontsize=9.2, fontweight="bold", color=TEXT_PRI, fontfamily=FONT_MONO)
        ax.text(x + 1.2, y + 1.5, body, fontsize=8.3, color=TEXT_SEC, fontfamily=FONT_MONO, va="bottom", linespacing=1.35)
        if badge:
            ax.text(
                x + w - 1.0,
                y + h - 2.4,
                badge,
                fontsize=7.8,
                fontweight="bold",
                color=badge_col or border_col,
                fontfamily=FONT_MONO,
                ha="right",
            )

    def draw_edge(x1, y1, x2, y2, label, col, rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, connectionstyle=f"arc3,rad={rad}"),
        )
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ax.text(
            mx,
            my + 1.1,
            label,
            fontsize=8.2,
            color=col,
            fontfamily=FONT_MONO,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=col, lw=0.8),
        )

    # Root state: Target 45, [2, 3, 6, 7], 4 turns left
    draw_node(
        3.0, 25.0, 22.0, 14.0,
        "State s_0  (Turn 0)",
        "Target: 45\nNums:   [2, 3, 6, 7]\nTurns:  4 left",
        TEXT_PRI,
        badge="V*=1",
        badge_col=PALETTE["discounted_dense_rl"],
    )

    # Branch 1 (Top): Reference winning path 7 * 6 = 42 -> 42 + 3 = 45
    draw_node(
        36.0, 42.0, 23.0, 12.0,
        "s_1a  (Ref Path)",
        "Nums:  [2, 3, 42]\nTurns: 3 left",
        PALETTE["discounted_dense_rl"],
        badge="V*: 1->1",
        badge_col=PALETTE["discounted_dense_rl"],
    )
    draw_node(
        71.0, 43.0, 25.0, 10.5,
        "Terminal WIN",
        "Nums:  [2, 45]  (Target hit!)\nReward: +1.0",
        PALETTE["discounted_dense_rl"],
        badge="SOLVED",
        badge_col=PALETTE["discounted_dense_rl"],
    )

    # Branch 2 (Middle): Alternative valid path 7 + 2 = 9 -> OPSD re-solves!
    draw_node(
        36.0, 25.5, 23.0, 12.0,
        "s_1b  (Alt Valid)",
        "Nums:  [3, 6, 9]\nTurns: 3 left",
        PALETTE["opsd_frozen"],
        badge="V*: 1->1",
        badge_col=PALETTE["opsd_frozen"],
    )
    draw_node(
        71.0, 24.5, 25.0, 13.5,
        "OPSD Re-Solve",
        "Fresh ref from s_1b:\n  1) 6 + 9 = 15\n  2) 15 * 3 = 45",
        PALETTE["opsd_frozen"],
        badge="DYNAMIC",
        badge_col=PALETTE["opsd_frozen"],
    )

    # Branch 3 (Bottom): Fatal blunder 7 - 6 = 1 -> [1, 2, 3] dead end!
    draw_node(
        36.0, 7.5, 23.0, 12.5,
        "s_1c  (Dead End)",
        "Nums:  [1, 2, 3]\nMax possible: 9 < 45",
        PALETTE["terminal_rl"],
        badge="V*: 1->0",
        badge_col=PALETTE["terminal_rl"],
    )
    draw_node(
        71.0, 7.5, 25.0, 12.5,
        "Doomed Continuation",
        "All later moves: V*=0->0\nOracle A*_k = 0 (post-blunder)",
        TEXT_TER,
        badge="DOOMED",
        badge_col=TEXT_TER,
    )

    draw_edge(25.2, 36.0, 35.8, 47.0, "<move>7 * 6</move>", PALETTE["discounted_dense_rl"])
    draw_edge(59.2, 48.0, 70.8, 48.0, "<move>42 + 3</move>", PALETTE["discounted_dense_rl"])
    draw_edge(25.2, 32.0, 35.8, 31.5, "<move>7 + 2</move>", PALETTE["opsd_frozen"])
    draw_edge(59.2, 31.5, 70.8, 31.5, "re-solve(s_1b)", PALETTE["opsd_frozen"])
    draw_edge(25.2, 27.0, 35.8, 14.5, "<move>7 - 6</move>", PALETTE["terminal_rl"])
    draw_edge(59.2, 13.5, 70.8, 13.5, "any move", TEXT_TER)

    # Callout footer
    ax.text(
        50.0,
        2.0,
        "Exact solver guarantees shortest_depth ≥ 2 (0% one-move leaks) and flags timeout exhaustion when shortest_depth > steps_left.",
        fontsize=8.5,
        color=TEXT_SEC,
        ha="center",
        fontfamily=FONT_MONO,
    )

    fig.savefig(ASSETS / "fig02_countdown_oracle_tree.png")
    plt.close(fig)


def fig03_step0_baseline_gate() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})
    add_title_and_subtitle(
        fig,
        "Step-0 Baseline Gate: Capability Ladder & Shared-Rollout Credit Quality",
        "Measured before any gradient step on 32 ID prompts (128 identical frozen Qwen3-4B rollouts; logprob parity p95 = 0.00032)",
        y_title=0.97,
    )

    # Left: Capability Ladder
    ax = axes[0]
    style_axis(ax)
    policies = ["Untrained\nQwen3-4B\n(Student)", "Qwen3-14B\nUnprivileged\n(OPD Teacher)", "Qwen3-4B +\nPer-Turn Ref\n(OPSD Teacher)"]
    vals = [11.7, 21.9, 50.0]
    cols = [TEXT_SEC, PALETTE["opd"], PALETTE["opsd_frozen"]]
    y = np.arange(len(policies))
    bars = ax.barh(y, vals, height=0.52, color=cols, alpha=0.9, edgecolor="none")
    for bar, v in zip(bars, vals):
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT_PRI,
            fontfamily=FONT_MONO,
        )
    ax.set_yticks(y, policies)
    ax.set_xlim(0, 62)
    ax.set_xlabel("Step-0 ID Solve Rate — pass@1 (%)")
    ax.set_title("Baseline Capability Hierarchy", pad=10)
    ax.invert_yaxis()

    # Right: Shared-Rollout Credit Comparison (exact same 128 frozen rollouts)
    ax2 = axes[1]
    style_axis(ax2)
    arms = ["Terminal\nRL", "Disc. Term.\nRL", "Disc. Dense\nRL", "OPD\n(14B)", "OPSD\n(4B+ref)"]
    auroc = [54.3, 53.7, 52.4, 51.0, 59.0]
    bloc = [27.1, 24.1, 23.7, 39.8, 43.0]
    dec_sh = [41.3, 41.0, 40.9, 95.2, 98.1]

    x = np.arange(len(arms))
    w = 0.25
    ax2.bar(x - w, dec_sh, w, label="Decision-Token Share (%)", color=PALETTE["opsd_frozen"], alpha=0.9)
    ax2.bar(x, auroc, w, label="Move-Quality AUROC (×100)", color=PALETTE["discounted_dense_rl"], alpha=0.9)
    ax2.bar(x + w, bloc, w, label="Blunder Localization (%)", color=PALETTE["discounted_terminal_rl"], alpha=0.9)
    ax2.axhline(41.3, color=TEXT_TER, linestyle=":", lw=1.1, label="Uniform token share (41.3%)")

    ax2.set_xticks(x, arms)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Credit Diagnostics on Identical Frozen Rollouts", pad=10)
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.87])
    fig.savefig(ASSETS / "fig03_step0_baseline_gate.png")
    plt.close(fig)


def fig04_token_space_credit_cloud(tokens: list[dict]) -> None:
    rng = np.random.default_rng(42)
    valid_toks = [t for t in tokens if 6 <= t["turn_len"] <= 20]
    methods = [
        ("terminal_rl", "Terminal RL (g=1.0)", PALETTE["terminal_rl"]),
        ("discounted_terminal_rl", "Disc. Terminal RL (g=0.9)", PALETTE["discounted_terminal_rl"]),
        ("discounted_dense_rl", "Disc. Dense RL (g=0.9)", PALETTE["discounted_dense_rl"]),
        ("oracle_rl_centered", "Oracle RL (centered)", PALETTE["oracle_rl_centered"]),
        ("opd", "OPD (frozen 14B)", PALETTE["opd"]),
        ("opsd_frozen", "OPSD (frozen 4B + ref)", PALETTE["opsd_frozen"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharex=True)
    add_title_and_subtitle(
        fig,
        f"Within-Turn Token-Space Credit Concentration Cloud ({len(valid_toks):,} Real Qwen3-4B Tokens)",
        "RL spreads credit uniformly across <move>/</move> boilerplate (~40%); OPD & OPSD erupt as twin peaks strictly on operand a & operand b",
        y_title=0.975,
    )

    x_raw = np.array([t["norm_turn_pos"] for t in valid_toks], dtype=np.float64)
    x_jit = np.clip(x_raw + rng.normal(0, 0.015, size=len(x_raw)), 0.0, 1.0)
    is_dec = np.array([t["role"] == "decision" for t in valid_toks])
    is_fatal = np.array([t["role"] == "decision" and t["v_before"] > 0.5 and t["v_after"] < 0.5 for t in valid_toks])
    is_good = np.array([t["role"] == "decision" and t["v_before"] > 0.5 and t["v_after"] > 0.5 for t in valid_toks])
    is_boil = ~is_dec

    for ax, (key, title, accent) in zip(axes.ravel(), methods):
        style_axis(ax, hide_top_right=False)
        w = np.array([t["w"][key] for t in valid_toks], dtype=np.float64)
        y_lim = (-6.5, 2.5) if key in ("opd", "opsd_frozen") else (-2.6, 2.8)
        w_plot = np.clip(w, y_lim[0], y_lim[1])

        ax.axvspan(0.24, 0.68, color=accent, alpha=0.07, zorder=0)
        ax.axhline(0.0, color=BORDER, linestyle="--", lw=1.0, zorder=1)

        ax.scatter(x_jit[is_boil], w_plot[is_boil], s=9, color="#6B7280", alpha=0.25, edgecolors="none", zorder=2)
        ax.scatter(x_jit[is_good], w_plot[is_good], s=14, color="#38BDF8", alpha=0.45, edgecolors="none", zorder=3)
        ax.scatter(x_jit[is_fatal], w_plot[is_fatal], s=16, color="#EF5350", alpha=0.55, edgecolors="none", zorder=4)

        bins = np.linspace(0.0, 1.0, 13)
        bx, by_abs = [], []
        for i in range(len(bins) - 1):
            m = (x_raw >= bins[i]) & (x_raw < bins[i + 1] + (1e-6 if i == len(bins) - 2 else 0))
            if m.sum() >= 10:
                bx.append(0.5 * (bins[i] + bins[i + 1]))
                by_abs.append(float(np.mean(np.abs(w[m]))))
        ax_r = ax.twinx()
        ax_r.set_facecolor("none")
        for s in ("top", "left", "bottom"):
            ax_r.spines[s].set_visible(False)
        ax_r.spines["right"].set_color(BORDER)
        ax_r.plot(bx, by_abs, color=TEXT_PRI, lw=2.1, alpha=0.92, zorder=5)
        ax_r.fill_between(bx, 0, by_abs, color=accent, alpha=0.14, zorder=1)
        ax_r.set_ylim(0, max(max(by_abs) * 1.28, 0.5))
        ax_r.tick_params(axis="y", colors=TEXT_TER, labelsize=7.8)
        for lbl in ax_r.get_yticklabels():
            lbl.set_fontfamily(FONT_MONO)
        if key in ("discounted_dense_rl", "opsd_frozen"):
            ax_r.set_ylabel("Mean |w_t| profile", fontsize=8.5, color=TEXT_SEC)

        dec_pct = 100.0 * float(np.sum(np.abs(w[is_dec]))) / (float(np.sum(np.abs(w))) + 1e-12)
        ax.text(
            0.03,
            0.94,
            f"Decision |w_t|: {dec_pct:.1f}%",
            transform=ax.transAxes,
            fontsize=8.3,
            fontweight="bold",
            color=accent,
            fontfamily=FONT_MONO,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=BORDER, alpha=0.92),
            va="top",
            zorder=6,
        )
        ax.set_title(title, color=TEXT_PRI, pad=8)
        ax.set_ylim(*y_lim)
        ax.set_xlim(-0.02, 1.02)

    for ax in axes[:, 0]:
        ax.set_ylabel("Signed Per-Token Credit  w_t")
    for ax in axes[1, :]:
        ax.set_xlabel("Within-Turn Pos  (0: <move> | 0.25–0.65: a op b | 1: </move>)", fontsize=8.3)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#6B7280", markersize=6, label="Boilerplate / tag tokens"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#38BDF8", markersize=6, label="Decision tokens (surviving, V*=1)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#EF5350", markersize=6, label="Decision tokens (fatal blunder, V*: 1->0)"),
        Line2D([0], [0], color=TEXT_PRI, lw=2.1, label="Mean |w_t| density profile (right axis)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.01, 0.055, 0.99, 0.89])
    fig.savefig(ASSETS / "fig04_token_space_credit_cloud.png")
    plt.close(fig)


def fig05_episode_horizon_density_cloud(tokens: list[dict]) -> None:
    """2x3 glowing 2D KDE density cloud across normalized full-episode position t/T in [0, 1]."""
    methods = [
        ("terminal_rl", "Terminal RL (g=1.0)", PALETTE["terminal_rl"]),
        ("discounted_terminal_rl", "Disc. Terminal RL (g=0.9)", PALETTE["discounted_terminal_rl"]),
        ("discounted_dense_rl", "Disc. Dense RL (g=0.9)", PALETTE["discounted_dense_rl"]),
        ("oracle_rl_centered", "Oracle RL (centered)", PALETTE["oracle_rl_centered"]),
        ("opd", "OPD (frozen 14B)", PALETTE["opd"]),
        ("opsd_frozen", "OPSD (frozen 4B + ref)", PALETTE["opsd_frozen"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), sharex=True)
    add_title_and_subtitle(
        fig,
        f"Full-Episode Horizon Token Density Cloud ({len(tokens):,} Real Tokens, Turn 0 -> Terminal Turn)",
        "Glowing 2D KDE density of (episode position t/T, credit w_t): uniform RL slabs vs. horizon decay vs. pulsing distillation knots",
        y_title=0.975,
    )

    xs = np.array([t["norm_ep_pos"] for t in tokens], dtype=np.float64)

    for ax, (key, title, accent) in zip(axes.ravel(), methods):
        style_axis(ax)
        w = np.array([t["w"][key] for t in tokens], dtype=np.float64)
        y_lim = (-5.5, 2.2) if key in ("opd", "opsd_frozen") else (-2.4, 2.5)
        ys = np.clip(w, y_lim[0], y_lim[1])

        gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 120), np.linspace(y_lim[0], y_lim[1], 110))
        # Focus KDE on nonzero credit tokens so the glowing manifold pops cleanly on #0F0F0F
        nz = np.abs(ys) > 0.03
        z = kde2d(xs[nz], ys[nz], gx, gy, bw_scale=0.38) if nz.sum() >= 10 else np.zeros_like(gx)

        cmap = LinearSegmentedColormap.from_list("dark_glow", [CARD, accent, "#FFFFFF"])
        if z.max() > 0:
            ax.imshow(
                np.power(z / z.max(), 0.55),
                origin="lower",
                extent=[0.0, 1.0, y_lim[0], y_lim[1]],
                aspect="auto",
                cmap=cmap,
                alpha=0.88,
                zorder=1,
            )

        # Overlay faint real token dots for point-cloud texture
        ax.scatter(xs, ys, s=4, color=TEXT_PRI, alpha=0.14, edgecolors="none", zorder=2)
        ax.axhline(0.0, color=TEXT_TER, linestyle="--", lw=0.9, alpha=0.7, zorder=3)

        # Turn boundary guides (typical 4-turn episode)
        for tb in (0.25, 0.50, 0.75):
            ax.axvline(tb, color=BORDER, linestyle=":", lw=0.9, zorder=3)

        ax.set_title(title, color=TEXT_PRI, pad=8)
        ax.set_ylim(*y_lim)
        ax.set_xlim(0.0, 1.0)

    for ax in axes[:, 0]:
        ax.set_ylabel("Signed Credit  w_t")
    for ax in axes[1, :]:
        ax.set_xlabel("Normalized Episode Position  t / T  (0 = Turn 0 start  ->  1 = Terminal turn)")

    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.89])
    fig.savefig(ASSETS / "fig05_episode_horizon_density_cloud.png")
    plt.close(fig)


def main() -> None:
    apply_folio_theme()
    tokens = json.loads(DUMP_PATH.read_text())["tokens"]
    fig01_credit_spectrum()
    fig02_countdown_oracle_tree()
    fig03_step0_baseline_gate()
    fig04_token_space_credit_cloud(tokens)
    fig05_episode_horizon_density_cloud(tokens)
    print("Rendered Figs 1-5 to assets/")


if __name__ == "__main__":
    main()
