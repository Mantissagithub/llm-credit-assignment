"""Render Figures 6-11 in dark-notion-folio theme into assets/."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme_folio import (
    BG,
    BORDER,
    CARD,
    FONT_MONO,
    LABELS,
    PALETTE,
    TEXT_PRI,
    TEXT_SEC,
    TEXT_TER,
    add_title_and_subtitle,
    apply_folio_theme,
    kde2d,
    style_axis,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "seed42"
DUMP_PATH = ROOT / "results" / "token_space_dump.json"
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

RUN_KEY_TO_FILE = {
    "terminal_rl": "terminal_rl_qwen3_4b_s42",
    "discounted_terminal_rl": "discounted_terminal_rl_qwen3_4b_s42",
    "discounted_dense_rl": "discounted_dense_rl_qwen3_4b_s42",
    "oracle_rl_centered": "oracle_rl_centered_qwen3_4b_s42",
    "oracle_rl": "oracle_rl_qwen3_4b_s42",
    "opsd_frozen": "opsd_frozen_qwen3_4b_s42",
    "opsd": "opsd_qwen3_4b_s42",
    "opsd_k8": "opsd_k8_qwen3_4b_s42",
    "opd": "opd_qwen3_4b_from_14b_s42",
}

CORE_KEYS = [
    "terminal_rl",
    "discounted_terminal_rl",
    "discounted_dense_rl",
    "oracle_rl_centered",
    "opsd_frozen",
    "opd",
]


def load_runs() -> dict[str, list[dict]]:
    out = {}
    for k, fname in RUN_KEY_TO_FILE.items():
        p = RESULTS_DIR / f"{fname}.jsonl"
        out[k] = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return out


def fig06_episode_token_heatmap(tokens: list[dict]) -> None:
    methods = [
        ("terminal_rl", "Terminal RL (g=1.0)"),
        ("discounted_terminal_rl", "Disc. Terminal RL (g=0.9)"),
        ("discounted_dense_rl", "Disc. Dense RL (g=0.9)"),
        ("oracle_rl_centered", "Oracle RL (centered)"),
        ("opd", "OPD (frozen 14B)"),
        ("opsd_frozen", "OPSD (frozen 4B + ref)"),
    ]
    by_rollout: dict[str, list[dict]] = defaultdict(list)
    for t in tokens:
        by_rollout[t["rollout_id"]].append(t)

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
    ep = candidates[0]

    mat = np.zeros((len(methods), len(ep)), dtype=np.float64)
    for row_i, (key, _) in enumerate(methods):
        vals = np.array([t["w"][key] for t in ep], dtype=np.float64)
        scale = max(float(np.percentile(np.abs(vals), 98)), 1e-6)
        mat[row_i] = np.clip(vals / scale, -1.0, 1.0)

    fig, ax = plt.subplots(figsize=(16.2, 5.2))
    add_title_and_subtitle(
        fig,
        "Anatomy of One Real Failed Trajectory: Token-by-Token Credit Strip",
        "All 6 methods scoring the exact same 4-turn Qwen3-4B rollout (cyan token labels = executed <move> decision tokens)",
        y_title=0.97,
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "dark_rdbu", ["#EF5350", "#7F1D1D", "#141414", "#1E3A5F", "#38BDF8"]
    )
    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)

    style_axis(ax, hide_top_right=False, mono_ticks=False)
    ax.grid(False)

    turn_starts = [0]
    for i in range(1, len(ep)):
        if ep[i]["turn_idx"] != ep[i - 1]["turn_idx"]:
            turn_starts.append(i)
            ax.axvline(i - 0.5, color=TEXT_PRI, lw=1.6, alpha=0.85)
    turn_starts.append(len(ep))

    fatal_k = ep[0]["fatal_turn"]
    for t_i in range(len(turn_starts) - 1):
        s, e = turn_starts[t_i], turn_starts[t_i + 1]
        mid = 0.5 * (s + e - 1)
        if t_i < fatal_k:
            lbl, col = f"Turn {t_i}: GOOD (V*=1)", PALETTE["discounted_dense_rl"]
        elif t_i == fatal_k:
            lbl, col = f"Turn {t_i}: FATAL BLUNDER (V*: 1->0)", PALETTE["terminal_rl"]
        else:
            lbl, col = f"Turn {t_i}: DOOMED (V*=0)", TEXT_TER
        ax.text(mid, -0.72, lbl, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col, fontfamily=FONT_MONO)

    tok_labels = [t["token"].replace("\n", "\\n").replace("<|im_end|>", "EOS") for t in ep]
    ax.set_xticks(range(len(ep)))
    ax.set_xticklabels(tok_labels, rotation=52, ha="right", fontsize=8.2, fontfamily=FONT_MONO)
    for tick_i, tick in enumerate(ax.get_xticklabels()):
        if ep[tick_i]["role"] == "decision":
            tick.set_color(PALETTE["oracle_rl_centered"])
            tick.set_fontweight("bold")
        else:
            tick.set_color(TEXT_SEC)

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([title for _, title in methods], fontsize=9.2, color=TEXT_PRI)

    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.022)
    cbar.outline.set_edgecolor(BORDER)
    cbar.ax.tick_params(colors=TEXT_SEC, labelsize=8)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontfamily(FONT_MONO)
    cbar.set_label("Normalized Credit w_t  (Red = penalize, Blue = reinforce)", fontsize=8.5, color=TEXT_SEC)

    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.79])
    fig.savefig(ASSETS / "fig06_episode_token_heatmap.png")
    plt.close(fig)


def fig07_id_ood_learning_curves(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), sharex=True)
    add_title_and_subtitle(
        fig,
        "ID & OOD Generalization Over 100 Training Steps (Qwen3-4B, Seed 42)",
        "Evaluated every 25 steps on 128 disjoint ID (N=4,5) and 128 OOD (N=6) Countdown prompts (64 rollouts / step)",
        y_title=0.975,
    )

    panels = [
        (axes[0, 0], "eval_id/pass@1", "In-Distribution (N=4,5)  pass@1", 11.7, 34),
        (axes[0, 1], "eval_id/pass@8", "In-Distribution (N=4,5)  pass@8", None, 54),
        (axes[1, 0], "eval_ood/pass@1", "Out-of-Distribution (N=6)  pass@1", None, 56),
        (axes[1, 1], "eval_ood/pass@8", "Out-of-Distribution (N=6)  pass@8", None, 84),
    ]
    markers = {"terminal_rl": "o", "discounted_terminal_rl": "s", "discounted_dense_rl": "^", "oracle_rl_centered": "D", "opsd_frozen": "P", "opd": "*"}
    lstyles = {"terminal_rl": "--", "discounted_terminal_rl": "-.", "discounted_dense_rl": "-", "oracle_rl_centered": ":", "opsd_frozen": "-", "opd": "-"}

    for ax, key, title, base_val, ymax in panels:
        style_axis(ax)
        end_pts = []
        for arm in CORE_KEYS:
            rows = [r for r in runs[arm] if key in r]
            xs = [int(r["step"]) + 1 for r in rows]
            ys = [r[key] * 100.0 for r in rows]
            col = PALETTE[arm]
            ax.plot(xs, ys, label=LABELS[arm], color=col, ls=lstyles[arm], marker=markers[arm], lw=2.3, ms=6.5)
            end_pts.append((ys[-1], xs[-1], col))
        # Greedy vertical de-overlap for end-of-line percentage badges
        end_pts.sort(key=lambda t: t[0])
        min_gap = ymax * 0.055
        placed_y: list[float] = []
        for y_val, x_val, col in end_pts:
            y_pos = y_val
            if placed_y and y_pos - placed_y[-1] < min_gap:
                y_pos = placed_y[-1] + min_gap
            placed_y.append(y_pos)
            ax.text(
                x_val + 2.0,
                y_pos,
                f"{y_val:.1f}%",
                fontsize=7.8,
                color=col,
                fontfamily=FONT_MONO,
                va="center",
                fontweight="bold",
            )
        if base_val is not None:
            ax.axhline(base_val, color=TEXT_TER, ls=":", lw=1.2, label="Untrained 4B (11.7%)")
        ax.set_title(title, pad=8)
        ax.set_ylabel("Solve Rate (%)")
        ax.set_xlim(20, 113)
        ax.set_ylim(0, ymax)

    for ax in axes[1]:
        ax.set_xlabel("Training Step  (64 rollouts / step)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.01, 0.06, 0.99, 0.89])
    fig.savefig(ASSETS / "fig07_id_ood_learning_curves.png")
    plt.close(fig)


def fig08_pass1_vs_pass8_frontier(runs: dict[str, list[dict]]) -> None:
    keys = CORE_KEYS + ["oracle_rl"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))
    add_title_and_subtitle(
        fig,
        "The Sharpness vs. Diversity Pareto Frontier at Step 100",
        "Dense RL sharpens greedy pass@1 past the 14B teacher; frozen OPSD & OPD preserve high-entropy exploration (pass@8)",
        y_title=0.97,
    )

    for ax, split, title, lim in [
        (axes[0], "eval_id", "In-Distribution (N=4,5)", 55),
        (axes[1], "eval_ood", "Out-of-Distribution (N=6)", 86),
    ]:
        style_axis(ax)
        ax.fill_between([0, lim], [0, 0], [0, lim], color="#181818", alpha=0.7, zorder=0)
        ax.plot([0, lim], [0, lim], color=TEXT_TER, ls=":", lw=1.2, zorder=1)
        ax.text(lim * 0.62, lim * 0.12, "Impossible region\n(pass@8 < pass@1)", fontsize=8, color=TEXT_TER, ha="center")

        for arm in keys:
            last = runs[arm][-1]
            p1 = last[f"{split}/pass@1"] * 100.0
            p8 = last[f"{split}/pass@8"] * 100.0
            ent = last["train/entropy"]
            col = PALETTE[arm]
            # Glowing entropy halo
            halo_size = 180 + min(ent, 0.6) * 2600
            ax.scatter([p1], [p8], s=halo_size, color=col, alpha=0.18, edgecolors="none", zorder=2)
            ax.scatter([p1], [p8], s=110, color=col, edgecolor=BG, linewidth=1.2, label=LABELS[arm], zorder=4)
            dx = 8 if p1 < lim * 0.55 else -8
            ha = "left" if dx > 0 else "right"
            ax.annotate(
                f"{LABELS[arm].split(' (')[0]}\nH={ent:.3f}",
                (p1, p8),
                textcoords="offset points",
                xytext=(dx, 6),
                ha=ha,
                fontsize=7.8,
                color=TEXT_PRI,
                fontfamily=FONT_MONO,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel("pass@1 (%)  --  Greedy Sharpness")
        ax.set_ylabel("pass@8 (%)  --  Exploration Diversity")
        ax.set_xlim(0, lim * 0.65)
        ax.set_ylim(0, lim)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.01, 0.08, 0.99, 0.87])
    fig.savefig(ASSETS / "fig08_pass1_vs_pass8_frontier.png")
    plt.close(fig)


def fig09_compute_efficiency(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
    add_title_and_subtitle(
        fig,
        "Performance per Compute Dollar: Solve Rate vs. H100 GPU-Hours",
        "Accounting for 2× H100 required by 14B OPD vs. 1× H100 for all RL and frozen-OPSD arms",
        y_title=0.97,
    )

    for ax, metric, title in [
        (axes[0], "eval_ood/pass@1", "OOD (N=6)  pass@1 vs. H100 GPU-Hours"),
        (axes[1], "eval_ood/pass@8", "OOD (N=6)  pass@8 vs. H100 GPU-Hours"),
    ]:
        style_axis(ax)
        for arm in CORE_KEYS:
            gpu_mult = 2.0 if arm == "opd" else 1.0
            rows = [r for r in runs[arm] if metric in r]
            xs = [(r["budget/total_wall_sec"] / 3600.0) * gpu_mult for r in rows]
            ys = [r[metric] * 100.0 for r in rows]
            col = PALETTE[arm]
            ax.plot(xs, ys, color=col, marker="o", lw=2.3, ms=6.0, label=f"{LABELS[arm]} ({int(gpu_mult)}×H100)")
            ax.text(xs[-1] + 0.03, ys[-1], f"{ys[-1]:.1f}%", fontsize=7.8, color=col, fontfamily=FONT_MONO, va="center", fontweight="bold")
        ax.set_title(title, pad=8)
        ax.set_xlabel("Cumulative H100 GPU-Hours  (wall_hours × num_GPUs)")
        ax.set_ylabel("OOD Solve Rate (%)")
        ax.set_xlim(0.0, 1.62)
        ax.set_ylim(0, 82)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.01, 0.09, 0.99, 0.87])
    fig.savefig(ASSETS / "fig09_compute_efficiency.png")
    plt.close(fig)


def fig10_training_density_clouds(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))
    add_title_and_subtitle(
        fig,
        "Training-Time Density Point Clouds Across 600 Steps (6 Core Arms, Seed 42)",
        "2D Gaussian KDE contours + step dots + median centroids across credit space, entropy dynamics, and update selectivity",
        y_title=0.97,
    )

    # Panel A: Decision Share vs Blunder Localization
    ax = axes[0]
    style_axis(ax)
    gx, gy = np.meshgrid(np.linspace(28, 102, 120), np.linspace(0, 106, 120))
    for arm in CORE_KEYS:
        col = PALETTE[arm]
        pts = [
            (r["token_credit/share_decision"] * 100.0, r["credit/blunder_localization_rate"] * 100.0)
            for r in runs[arm]
            if r.get("token_credit/share_decision", 0.0) > 0.01 and "credit/blunder_localization_rate" in r
        ]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        ys_k = ys + np.random.default_rng(42).normal(0, 1.2, size=len(ys)) if np.std(ys) < 1e-6 else ys
        z = kde2d(xs, ys_k, gx, gy, bw_scale=0.55)
        if z.max() > 0:
            lvls = [0.28 * z.max(), 0.60 * z.max(), z.max() * 1.01]
            ax.contourf(gx, gy, z, levels=lvls, colors=[col], alpha=0.16)
            ax.contour(gx, gy, z, levels=lvls[:2], colors=[col], linewidths=1.1, alpha=0.75)
        ax.scatter(xs, ys, s=16, color=col, alpha=0.5, edgecolors="none", label=LABELS[arm])
        ax.scatter([np.median(xs)], [np.median(ys)], s=90, color=col, edgecolor=BG, lw=1.2, zorder=6)
    ax.axvline(41.3, color=TEXT_TER, ls=":", lw=1.1)
    ax.set_title("Credit Geometry Islands", pad=8)
    ax.set_xlabel("Decision-Token Credit Share (%)")
    ax.set_ylabel("Blunder Localization Rate (%)")
    ax.set_xlim(28, 102)
    ax.set_ylim(0, 106)

    # Panel B: log10(Entropy) vs Batch Solve Rate
    ax = axes[1]
    style_axis(ax)
    gx2, gy2 = np.meshgrid(np.linspace(-3.15, -0.75, 120), np.linspace(-2, 62, 120))
    for arm in CORE_KEYS:
        col = PALETTE[arm]
        pts = [
            (np.log10(max(r["train/entropy"], 1e-4)), r["task/win_rate"] * 100.0)
            for r in runs[arm]
            if "train/entropy" in r and "task/win_rate" in r
        ]
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        z = kde2d(xs, ys, gx2, gy2, bw_scale=0.55)
        if z.max() > 0:
            lvls = [0.28 * z.max(), 0.60 * z.max(), z.max() * 1.01]
            ax.contourf(gx2, gy2, z, levels=lvls, colors=[col], alpha=0.16)
            ax.contour(gx2, gy2, z, levels=lvls[:2], colors=[col], linewidths=1.1, alpha=0.75)
        ax.scatter(xs, ys, s=16, color=col, alpha=0.5, edgecolors="none")
        ax.scatter([np.median(xs)], [np.median(ys)], s=90, color=col, edgecolor=BG, lw=1.2, zorder=6)
    ax.set_title("Entropy & Solve-Rate Regimes", pad=8)
    ax.set_xlabel("log10(Entropy)   [collapsed  |  diverse]")
    ax.set_ylabel("Online Batch Solve Rate (%)")
    ax.set_xlim(-3.15, -0.75)
    ax.set_ylim(-2, 62)

    # Panel C: Collateral-Damage & Update-Selectivity Cloud
    ax = axes[2]
    style_axis(ax)
    lim = 0.045
    gx3, gy3 = np.meshgrid(np.linspace(-lim, lim, 120), np.linspace(-lim, lim, 120))
    ax.fill_between([-lim, lim], [-lim, lim], [lim, lim], color="#112217", alpha=0.35, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], color=TEXT_TER, ls=":", lw=1.1, zorder=1)
    ax.axhline(0.0, color=BORDER, lw=0.9, zorder=1)
    ax.axvline(0.0, color=BORDER, lw=0.9, zorder=1)
    for arm in CORE_KEYS:
        col = PALETTE[arm]
        pts = [
            (r["collateral/fatal_move_delta_logp"], r["collateral/good_prefix_delta_logp"])
            for r in runs[arm]
            if "collateral/fatal_move_delta_logp" in r and "collateral/good_prefix_delta_logp" in r
        ]
        if len(pts) < 3:
            continue
        xs = np.clip(np.array([p[0] for p in pts]), -lim, lim)
        ys = np.clip(np.array([p[1] for p in pts]), -lim, lim)
        z = kde2d(xs, ys, gx3, gy3, bw_scale=0.65)
        if z.max() > 0:
            lvls = [0.35 * z.max(), 0.70 * z.max(), z.max() * 1.01]
            ax.contourf(gx3, gy3, z, levels=lvls, colors=[col], alpha=0.14)
            ax.contour(gx3, gy3, z, levels=lvls[:2], colors=[col], linewidths=1.0, alpha=0.7)
        ax.scatter(xs, ys, s=16, color=col, alpha=0.5, edgecolors="none")
        ax.scatter([np.median(xs)], [np.median(ys)], s=90, color=col, edgecolor=BG, lw=1.2, zorder=6)
    ax.text(-lim * 0.92, lim * 0.85, "Selective\n(fatal drops more)", fontsize=7.6, color=PALETTE["discounted_dense_rl"], fontfamily=FONT_MONO, va="top")
    ax.text(lim * 0.92, -lim * 0.85, "Collateral damage", fontsize=7.6, color=PALETTE["terminal_rl"], fontfamily=FONT_MONO, ha="right", va="bottom")
    ax.set_title("Update Selectivity Cloud", pad=8)
    ax.set_xlabel("Fatal Move Delta log pi")
    ax.set_ylabel("Good Prefix Delta log pi")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.01, 0.075, 0.99, 0.87])
    fig.savefig(ASSETS / "fig10_training_density_clouds.png")
    plt.close(fig)


def fig11_horizon_grad_and_ablations(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
    add_title_and_subtitle(
        fig,
        "Horizon Decay, Gradient Alignment & Two Surgical Stability Fixes",
        "Per-turn move AUROC, step-0 vs. step-50 oracle gradient cosine, and before/after proofs for OPSD & Oracle RL",
        y_title=0.975,
    )

    # Panel A: Per-Turn Move AUROC (Turn 0 -> Turn 3)
    ax = axes[0, 0]
    style_axis(ax)
    turns = [0, 1, 2, 3]
    for arm in CORE_KEYS:
        ys = []
        for k in turns:
            vals = [r[f"credit/turn_{k}_move_auroc"] * 100.0 for r in runs[arm] if f"credit/turn_{k}_move_auroc" in r]
            ys.append(float(np.mean(vals)) if vals else np.nan)
        ax.plot(turns, ys, color=PALETTE[arm], marker="o", lw=2.2, ms=6.0, label=LABELS[arm])
    ax.axhline(50.0, color=TEXT_TER, ls=":", lw=1.1)
    ax.set_xticks(turns, [f"Turn {k}" for k in turns])
    ax.set_ylim(30, 106)
    ax.set_ylabel("Mean Move-Quality AUROC (×100)")
    ax.set_title("Credit Accuracy Across Episode Horizon", pad=8)
    ax.legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True)

    # Panel B: Step-0 vs Step-50 Oracle Gradient Cosine (dumbbell)
    ax = axes[0, 1]
    style_axis(ax)
    probe_arms = ["oracle_rl_centered", "discounted_terminal_rl", "opd", "terminal_rl", "opsd_frozen", "discounted_dense_rl"]
    y_pos = np.arange(len(probe_arms))
    ax.axvline(0.0, color=BORDER, lw=1.0)
    for i, arm in enumerate(probe_arms):
        probes = [r for r in runs[arm] if "grad_probe/oracle_cosine" in r]
        c0 = probes[0]["grad_probe/oracle_cosine"] if len(probes) > 0 else 0.0
        c50 = probes[-1]["grad_probe/oracle_cosine"] if len(probes) > 1 else c0
        col = PALETTE[arm]
        ax.plot([c0, c50], [i, i], color=col, lw=2.2, alpha=0.8)
        ax.scatter([c0], [i], s=55, color=CARD, edgecolor=col, lw=1.8, zorder=4, label="Step 0" if i == 0 else None)
        ax.scatter([c50], [i], s=80, color=col, edgecolor=BG, lw=1.0, zorder=5, label="Step 50" if i == 0 else None)
        ax.text(max(c0, c50) + 0.04, i, f"{c50:+.2f}", va="center", fontsize=8.0, color=col, fontfamily=FONT_MONO)
    ax.set_yticks(y_pos, [LABELS[a] for a in probe_arms])
    ax.set_xlim(-0.45, 1.22)
    ax.set_xlabel("Cosine Alignment to Exact Oracle Gradient  cos(g, g*)")
    ax.set_title("Frozen-Checkpoint Gradient Probe (Step 0 -> Step 50)", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.invert_yaxis()

    # Panel C: Moving vs Frozen OPSD (OOD pass@8)
    ax = axes[1, 0]
    style_axis(ax)
    for arm, ls in [("opsd", "--"), ("opsd_k8", ":"), ("opsd_frozen", "-")]:
        rows = [r for r in runs[arm] if "eval_ood/pass@8" in r]
        xs = [int(r["step"]) + 1 for r in rows]
        ys = [r["eval_ood/pass@8"] * 100.0 for r in rows]
        ax.plot(xs, ys, color=PALETTE[arm], ls=ls, marker="o", lw=2.3, ms=6.0, label=LABELS[arm])
    ax.set_title("Fix 1: Freezing OPSD Teacher Prevents Self-Collapse", pad=8)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("OOD (N=6)  pass@8 (%)")
    ax.set_ylim(-2, 82)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel D: Uncentered vs Centered Oracle RL (OOD pass@1)
    ax = axes[1, 1]
    style_axis(ax)
    for arm, ls in [("oracle_rl", "--"), ("oracle_rl_centered", "-")]:
        rows = [r for r in runs[arm] if "eval_ood/pass@1" in r]
        xs = [int(r["step"]) + 1 for r in rows]
        ys = [r["eval_ood/pass@1"] * 100.0 for r in rows]
        ax.plot(xs, ys, color=PALETTE[arm], ls=ls, marker="D", lw=2.3, ms=6.0, label=LABELS[arm])
    ax.set_title("Fix 2: Zero-Mean Centering Doubles Oracle RL pass@1", pad=8)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("OOD (N=6)  pass@1 (%)")
    ax.set_ylim(0, 56)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.89])
    fig.savefig(ASSETS / "fig11_horizon_grad_and_ablations.png")
    plt.close(fig)


def main() -> None:
    apply_folio_theme()
    runs = load_runs()
    tokens = json.loads(DUMP_PATH.read_text())["tokens"]
    fig06_episode_token_heatmap(tokens)
    fig07_id_ood_learning_curves(runs)
    fig08_pass1_vs_pass8_frontier(runs)
    fig09_compute_efficiency(runs)
    fig10_training_density_clouds(runs)
    fig11_horizon_grad_and_ablations(runs)
    print("Rendered Figs 6-11 to assets/")


if __name__ == "__main__":
    main()
