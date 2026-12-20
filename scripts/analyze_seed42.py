"""Generate publication-grade figures from results/seed42/*.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "seed42"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLES = {
    "terminal_rl_qwen3_4b_s42": ("Terminal RL (γ=1.0, sparse)", "#d62728", "--", "o"),
    "discounted_terminal_rl_qwen3_4b_s42": ("Discounted Terminal RL (γ=0.9)", "#ff7f0e", "-.", "s"),
    "discounted_dense_rl_qwen3_4b_s42": ("Discounted Dense RL (γ=0.9)", "#2ca02c", "-", "^"),
    "oracle_rl_centered_qwen3_4b_s42": ("Oracle RL (centered 1-step)", "#17becf", ":", "D"),
    "oracle_rl_qwen3_4b_s42": ("Oracle RL (uncentered)", "#9edae5", ":", "v"),
    "opsd_frozen_qwen3_4b_s42": ("OPSD (frozen 4B teacher)", "#9467bd", "-", "P"),
    "opsd_qwen3_4b_s42": ("OPSD (moving self-teacher)", "#c5b0d5", "--", "x"),
    "opsd_k8_qwen3_4b_s42": ("OPSD K=8 (moving)", "#8c564b", "--", "+"),
    "opd_qwen3_4b_from_14b_s42": ("OPD (frozen 14B teacher)", "#1f77b4", "-", "*"),
}


def load_runs() -> dict[str, list[dict]]:
    runs = {}
    for f in sorted(RESULTS_DIR.glob("*.jsonl")):
        runs[f.stem] = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return runs


def plot_learning_curves(runs: dict[str, list[dict]]) -> None:
    core = [
        "terminal_rl_qwen3_4b_s42",
        "discounted_terminal_rl_qwen3_4b_s42",
        "discounted_dense_rl_qwen3_4b_s42",
        "oracle_rl_centered_qwen3_4b_s42",
        "opsd_frozen_qwen3_4b_s42",
        "opd_qwen3_4b_from_14b_s42",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    panels = [
        (axes[0, 0], "eval_id/pass@1", "In-Distribution (N=4,5) pass@1", 11.7),
        (axes[0, 1], "eval_id/pass@8", "In-Distribution (N=4,5) pass@8", None),
        (axes[1, 0], "eval_ood/pass@1", "OOD (N=6) pass@1", None),
        (axes[1, 1], "eval_ood/pass@8", "OOD (N=6) pass@8", None),
    ]

    for ax, key, title, baseline in panels:
        for run_id in core:
            rows = [r for r in runs[run_id] if key in r]
            xs = [int(r["step"]) + 1 for r in rows]
            ys = [r[key] * 100.0 for r in rows]
            label, color, ls, marker = STYLES[run_id]
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6)
        if baseline is not None:
            ax.axhline(baseline, color="#555555", linestyle=":", linewidth=1.4, label="Untrained 4B (11.7%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Solve Rate (%)")
        ax.grid(True, alpha=0.25)
        ax.set_ylim(0, 82)
    for ax in axes[1]:
        ax.set_xlabel("Training Step (64 rollouts / step)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Multi-Step Countdown Credit Assignment: ID & OOD Generalization (Qwen3-4B, Seed 42)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(FIG_DIR / "fig01_id_ood_learning_curves.png", dpi=180)
    plt.close(fig)


def plot_pass1_vs_pass8(runs: dict[str, list[dict]]) -> None:
    core = [
        "terminal_rl_qwen3_4b_s42",
        "discounted_terminal_rl_qwen3_4b_s42",
        "discounted_dense_rl_qwen3_4b_s42",
        "oracle_rl_centered_qwen3_4b_s42",
        "oracle_rl_qwen3_4b_s42",
        "opsd_frozen_qwen3_4b_s42",
        "opd_qwen3_4b_from_14b_s42",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, split, title in [
        (axes[0], "eval_id", "In-Distribution (N=4,5) at Step 100"),
        (axes[1], "eval_ood", "OOD (N=6) at Step 100"),
    ]:
        for run_id in core:
            last = runs[run_id][-1]
            p1 = last[f"{split}/pass@1"] * 100.0
            p8 = last[f"{split}/pass@8"] * 100.0
            ent = last["train/entropy"]
            label, color, _, marker = STYLES[run_id]
            ax.scatter(p1, p8, s=140, color=color, marker=marker, label=label, zorder=4, edgecolor="black", linewidth=0.6)
            ax.annotate(f"H={ent:.3f}", (p1, p8), textcoords="offset points", xytext=(6, 4), fontsize=8.5, color="#333333")
        lim = 55 if split == "eval_id" else 85
        ax.plot([0, lim], [0, lim], color="#aaaaaa", linestyle=":", linewidth=1.2, label="pass@1 = pass@8 (zero diversity)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("pass@1 (%) — Greedy Sharpness")
        ax.set_ylabel("pass@8 (%) — Exploration / Diversity")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("The Sharpness vs. Diversity Frontier: RL Sharpens pass@1, Distillation Preserves pass@8", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    fig.savefig(FIG_DIR / "fig02_pass1_vs_pass8_entropy.png", dpi=180)
    plt.close(fig)


def plot_granular_credit(runs: dict[str, list[dict]]) -> None:
    core = [
        "terminal_rl_qwen3_4b_s42",
        "discounted_terminal_rl_qwen3_4b_s42",
        "discounted_dense_rl_qwen3_4b_s42",
        "oracle_rl_centered_qwen3_4b_s42",
        "opsd_frozen_qwen3_4b_s42",
        "opd_qwen3_4b_from_14b_s42",
    ]
    short_names = ["Terminal\nRL", "Disc.\nTerm. RL", "Disc.\nDense RL", "Oracle RL\n(centered)", "OPSD\n(frozen)", "OPD\n(14B)"]

    dec_shares = []
    ginis = []
    blocs = []
    aurocs = []
    for run_id in core:
        rows = runs[run_id]
        dec_shares.append(float(np.mean([r.get("token_credit/share_decision", 0.0) * 100 for r in rows if r.get("token_credit/share_decision", 0.0) > 0] or [0.0])))
        ginis.append(float(np.mean([r.get("token_credit/gini_sparsity", 0.0) * 100 for r in rows])))
        blocs.append(float(np.mean([r.get("credit/blunder_localization_rate", 0.0) * 100 for r in rows if "credit/blunder_localization_rate" in r])))
        aurocs.append(float(np.mean([r.get("credit/move_auroc", 0.5) * 100 for r in rows if "credit/move_auroc" in r])))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(core))
    w = 0.36

    # Panel A: Token-level credit concentration
    axes[0].bar(x - w / 2, dec_shares, w, label="Decision-Token Share (%)", color="#1f77b4")
    axes[0].bar(x + w / 2, ginis, w, label="Gini Sparsity (×100)", color="#9467bd", alpha=0.85)
    axes[0].axhline(41.3, color="#555555", linestyle=":", linewidth=1.2, label="Uniform token frac (~41%)")
    axes[0].set_title("Token-Level Credit Concentration", fontweight="bold")
    axes[0].set_xticks(x, short_names, fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Turn-level oracle alignment
    axes[1].bar(x - w / 2, aurocs, w, label="Move-Quality AUROC (×100)", color="#2ca02c")
    axes[1].bar(x + w / 2, blocs, w, label="Blunder Localization (%)", color="#ff7f0e")
    axes[1].axhline(50.0, color="#555555", linestyle=":", linewidth=1.2, label="Random AUROC (50)")
    axes[1].set_title("Turn-Level Blunder & Move Credit", fontweight="bold")
    axes[1].set_xticks(x, short_names, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Policy entropy trajectories
    for run_id in core:
        rows = runs[run_id]
        xs = [int(r["step"]) + 1 for r in rows]
        ys = [r.get("train/entropy", 0.0) for r in rows]
        label, color, ls, _ = STYLES[run_id]
        axes[2].plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=1.8)
    axes[2].set_title("Policy Entropy Trajectory", fontweight="bold")
    axes[2].set_xlabel("Training Step")
    axes[2].set_ylabel("Mean Token Entropy (nats)")
    axes[2].legend(fontsize=7.5, loc="upper left")
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("Granular Credit-Assignment Diagnostics (Averaged Over 100 Steps, Seed 42)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig03_granular_credit_diagnostics.png", dpi=180)
    plt.close(fig)


def plot_stability_ablations(runs: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Moving vs Frozen OPSD
    for run_id in ["opsd_qwen3_4b_s42", "opsd_k8_qwen3_4b_s42", "opsd_frozen_qwen3_4b_s42"]:
        rows = [r for r in runs[run_id] if "eval_ood/pass@8" in r]
        xs = [int(r["step"]) + 1 for r in rows]
        ys = [r["eval_ood/pass@8"] * 100 for r in rows]
        label, color, ls, marker = STYLES[run_id]
        axes[0].plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6)
    axes[0].set_title("OPSD Stability: Freezing Self-Teacher Prevents Collapse\n(OOD pass@8)", fontweight="bold", fontsize=10.5)
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("OOD pass@8 (%)")
    axes[0].set_ylim(-2, 82)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.25)

    # Right: Uncentered vs Centered Oracle RL
    for run_id in ["oracle_rl_qwen3_4b_s42", "oracle_rl_centered_qwen3_4b_s42"]:
        rows = [r for r in runs[run_id] if "eval_ood/pass@1" in r]
        xs = [int(r["step"]) + 1 for r in rows]
        ys = [r["eval_ood/pass@1"] * 100 for r in rows]
        label, color, ls, marker = STYLES[run_id]
        axes[1].plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6)
    axes[1].set_title("Oracle RL Stability: Zero-Mean Centering Doubles pass@1\n(OOD pass@1)", fontweight="bold", fontsize=10.5)
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("OOD pass@1 (%)")
    axes[1].set_ylim(0, 55)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_ablations_stability.png", dpi=180)
    plt.close(fig)


def main() -> None:
    runs = load_runs()
    plot_learning_curves(runs)
    plot_pass1_vs_pass8(runs)
    plot_granular_credit(runs)
    plot_stability_ablations(runs)
    print(f"Saved 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
