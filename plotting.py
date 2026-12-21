"""Plotting utilities for Q-learning training curves and baseline comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from q_learning_agent import TrainingEpisodeLog


def compute_moving_average(values: Sequence[float], window: int) -> np.ndarray:
    """Compute a causal moving average (expanding window for initial elements)."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    indices = np.arange(1, arr.size + 1)
    starts = np.maximum(0, indices - window)
    counts = indices - starts
    return (cumsum[indices] - cumsum[starts]) / counts


def plot_training_returns(
    histories_by_seed: Mapping[int, Sequence[TrainingEpisodeLog]],
    output_path: str | Path,
    *,
    episode_days: int = 28,
    window: int = 50,
) -> Path:
    """Plot episode returns with moving average plus Q-table coverage and epsilon."""
    if not histories_by_seed:
        raise ValueError("histories_by_seed must be non-empty.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    sorted_seeds = sorted(histories_by_seed.keys())
    first_hist = histories_by_seed[sorted_seeds[0]]
    episodes = np.array([h.episode for h in first_hist], dtype=np.int64)
    eff_window = min(window, max(1, len(episodes) // 5))

    fig, (ax_ret, ax_cov) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    if len(sorted_seeds) == 1:
        seed = sorted_seeds[0]
        returns = np.array([h.episode_return for h in histories_by_seed[seed]], dtype=np.float64)
        ma = compute_moving_average(returns, window=eff_window)
        ax_ret.plot(episodes, returns, alpha=0.3, color="#64748b", label="Episode return (raw)")
        ax_ret.plot(
            episodes,
            ma,
            linewidth=2.0,
            color="#2563eb",
            label=f"Moving average (window={eff_window})",
        )
    else:
        ma_matrix = []
        for seed in sorted_seeds:
            returns = np.array(
                [h.episode_return for h in histories_by_seed[seed]], dtype=np.float64
            )
            ma = compute_moving_average(returns, window=eff_window)
            ma_matrix.append(ma)
            ax_ret.plot(
                episodes, ma, alpha=0.35, linewidth=1.0, label=f"Seed {seed} MA({eff_window})"
            )
        stacked = np.vstack(ma_matrix)
        ax_ret.fill_between(
            episodes,
            np.min(stacked, axis=0),
            np.max(stacked, axis=0),
            color="#93c5fd",
            alpha=0.3,
            label="Min–Max across seeds",
        )
        ax_ret.plot(
            episodes,
            np.mean(stacked, axis=0),
            color="#1d4ed8",
            linewidth=2.2,
            label=f"Mean MA({eff_window}) across {len(sorted_seeds)} seeds",
        )

    ax_ret.set_ylabel("Episode Return (play minutes)")
    ax_ret.set_title(f"Tabular Q-Learning Training Returns ({episode_days}-Day Episodes)")
    ax_ret.grid(True, alpha=0.3)
    ax_ret.legend(loc="lower right", fontsize=8)

    sa_matrix = np.vstack(
        [
            np.array([h.visited_state_actions for h in histories_by_seed[s]], dtype=np.float64)
            for s in sorted_seeds
        ]
    )
    states_matrix = np.vstack(
        [
            np.array([h.visited_states for h in histories_by_seed[s]], dtype=np.float64)
            for s in sorted_seeds
        ]
    )
    epsilons = np.array([h.epsilon for h in first_hist], dtype=np.float64)

    ax_cov.plot(
        episodes,
        np.mean(sa_matrix, axis=0),
        color="#059669",
        linewidth=1.8,
        label="Visited (state, action) pairs (mean)",
    )
    ax_cov.plot(
        episodes,
        np.mean(states_matrix, axis=0),
        color="#0d9488",
        linestyle="--",
        linewidth=1.5,
        label="Visited states (mean)",
    )
    ax_cov.set_xlabel("Training Episode")
    ax_cov.set_ylabel("Q-Table Coverage (count)")
    ax_cov.grid(True, alpha=0.3)

    ax_eps = ax_cov.twinx()
    ax_eps.plot(episodes, epsilons, color="#d97706", linestyle=":", linewidth=1.8, label="Epsilon")
    ax_eps.set_ylabel("Epsilon")
    ax_eps.set_ylim(-0.05, 1.05)

    lines_1, labels_1 = ax_cov.get_legend_handles_labels()
    lines_2, labels_2 = ax_eps.get_legend_handles_labels()
    ax_cov.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", fontsize=8)

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_rl_vs_baselines(
    histories_by_seed: Mapping[int, Sequence[TrainingEpisodeLog]],
    rl_eval_summary: Mapping[str, Any],
    random_eval_summary: Mapping[str, Any],
    fixed_eval_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    episodes: int,
    episode_days: int = 28,
    window: int = 50,
    theoretical_optimum: Mapping[str, Any] | None = None,
) -> Path:
    """Plot Q-learning vs RandomAgent and FixedRotationAgent for a given episode budget.

    Left panel:  Q-learning training moving average across seeds overlaid with
                 horizontal reference lines for Fixed Rotation and Random.
    Right panel: Final evaluation comparison (play minutes + zero selections)
                 with error bars across independent seeds.
    """
    if not histories_by_seed:
        raise ValueError("histories_by_seed must be non-empty.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    sorted_seeds = sorted(histories_by_seed.keys())
    first_hist = histories_by_seed[sorted_seeds[0]]
    ep_axis = np.array([h.episode for h in first_hist], dtype=np.int64)
    eff_window = min(window, max(1, len(ep_axis) // 5))

    ma_matrix = np.vstack(
        [
            compute_moving_average(
                [h.episode_return for h in histories_by_seed[s]], window=eff_window
            )
            for s in sorted_seeds
        ]
    )
    mean_ma = np.mean(ma_matrix, axis=0)
    min_ma = np.min(ma_matrix, axis=0)
    max_ma = np.max(ma_matrix, axis=0)

    rl_mean = float(rl_eval_summary["mean_play_minutes"])
    rl_std = float(rl_eval_summary["std_play_minutes"])
    rl_zeros = float(rl_eval_summary["mean_zero_minute_selections"])

    fixed_mean = float(fixed_eval_summary["mean_play_minutes"])
    fixed_zeros = float(fixed_eval_summary["mean_zero_minute_selections"])

    rand_mean = float(random_eval_summary["mean_play_minutes"])
    rand_std = float(random_eval_summary["std_play_minutes"])
    rand_zeros = float(random_eval_summary["mean_zero_minute_selections"])

    fig, (ax_curve, ax_bar) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    if len(sorted_seeds) > 1:
        ax_curve.fill_between(
            ep_axis,
            min_ma,
            max_ma,
            color="#93c5fd",
            alpha=0.35,
            label="Q-Learning min–max across seeds",
        )
    ax_curve.plot(
        ep_axis,
        mean_ma,
        color="#1d4ed8",
        linewidth=2.3,
        label=f"Q-Learning MA({eff_window}) ({len(sorted_seeds)} seeds)",
    )
    ax_curve.axhline(
        fixed_mean,
        color="#059669",
        linestyle="--",
        linewidth=2.0,
        label=f"Fixed Rotation ({fixed_mean:.1f} min)",
    )
    ax_curve.axhspan(
        rand_mean - rand_std,
        rand_mean + rand_std,
        color="#f59e0b",
        alpha=0.14,
    )
    ax_curve.axhline(
        rand_mean,
        color="#d97706",
        linestyle=":",
        linewidth=2.0,
        label=f"Random ({rand_mean:.1f} ± {rand_std:.1f} min)",
    )
    if theoretical_optimum is not None:
        opt_val = float(theoretical_optimum["minutes"])
        opt_lbl = (
            f"Fully-Informed Optimum ({opt_val:.0f} min)"
            if theoretical_optimum.get("exact", True)
            else f"Fully-Informed Upper Bound ({opt_val:.0f} min)"
        )
        ax_curve.axhline(
            opt_val,
            color="#475569",
            linestyle="-.",
            linewidth=1.6,
            alpha=0.85,
            label=opt_lbl,
        )
    ax_curve.set_title(f"Training Curve ({episodes:,} Episodes)")
    ax_curve.set_xlabel("Training Episode")
    ax_curve.set_ylabel("Episode Return (play minutes)")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="lower right", fontsize=8.5)

    labels = [
        f"Q-Learning\n(eval ε=0, n={len(sorted_seeds)})",
        f"Random\n(n={random_eval_summary['num_evaluations']})",
        "Fixed Rotation\n(deterministic)",
    ]
    means = [rl_mean, rand_mean, fixed_mean]
    stds = [rl_std, rand_std, 0.0]
    zeros = [rl_zeros, rand_zeros, fixed_zeros]
    colors = ["#2563eb", "#d97706", "#059669"]

    x_pos = np.arange(len(labels))
    bars = ax_bar.bar(
        x_pos,
        means,
        yerr=stds,
        capsize=5,
        color=colors,
        alpha=0.9,
        width=0.58,
        edgecolor="#1e293b",
        linewidth=0.7,
    )

    y_top = max(m + s for m, s in zip(means, stds))
    if theoretical_optimum is not None:
        opt_val = float(theoretical_optimum["minutes"])
        y_top = max(y_top, opt_val)
        ax_bar.axhline(
            opt_val,
            color="#475569",
            linestyle="-.",
            linewidth=1.5,
            alpha=0.85,
        )
        ax_bar.text(
            len(labels) - 0.52,
            opt_val + y_top * 0.015,
            f"Oracle opt: {opt_val:.0f}",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#475569",
            fontweight="bold",
        )
    ax_bar.set_ylim(0, y_top * 1.24)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=9)
    ax_bar.set_ylabel(f"Total Play Minutes ({episode_days} days)")
    ax_bar.set_title("Final Evaluation Comparison")
    ax_bar.grid(True, axis="y", alpha=0.3)

    for bar, mean_val, std_val, zero_val in zip(bars, means, stds, zeros):
        text_y = mean_val + std_val + y_top * 0.025
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            f"{mean_val:.1f} min\n({zero_val:.1f} zeros)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"ToyCycle RL: Q-Learning vs Baselines — {episodes:,} Episodes ({episode_days} Days)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_episode_budget_comparison(
    budget_summaries: Mapping[int, Mapping[str, Any]],
    random_eval_summary: Mapping[str, Any],
    fixed_eval_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    episode_days: int = 28,
    theoretical_optimum: Mapping[str, Any] | None = None,
) -> Path:
    """Plot a side-by-side summary comparing RL across episode budgets vs baselines."""
    if not budget_summaries:
        raise ValueError("budget_summaries must be non-empty.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    sorted_budgets = sorted(budget_summaries.keys())
    labels = [f"Q-Learning\n({b:,} ep)" for b in sorted_budgets] + [
        "Random",
        "Fixed Rotation",
    ]
    means = [float(budget_summaries[b]["mean_play_minutes"]) for b in sorted_budgets] + [
        float(random_eval_summary["mean_play_minutes"]),
        float(fixed_eval_summary["mean_play_minutes"]),
    ]
    stds = [float(budget_summaries[b]["std_play_minutes"]) for b in sorted_budgets] + [
        float(random_eval_summary["std_play_minutes"]),
        0.0,
    ]
    zeros = [float(budget_summaries[b]["mean_zero_minute_selections"]) for b in sorted_budgets] + [
        float(random_eval_summary["mean_zero_minute_selections"]),
        float(fixed_eval_summary["mean_zero_minute_selections"]),
    ]
    colors = ["#60a5fa", "#2563eb", "#1e3a8a"][: len(sorted_budgets)]
    if len(sorted_budgets) > 3:
        colors = ["#2563eb"] * len(sorted_budgets)
    colors += ["#d97706", "#059669"]

    fig, (ax_mins, ax_zeros) = plt.subplots(1, 2, figsize=(12, 4.6))
    x_pos = np.arange(len(labels))

    bars_m = ax_mins.bar(
        x_pos, means, yerr=stds, capsize=5, color=colors, alpha=0.9, width=0.6, edgecolor="#1e293b"
    )
    y_top_m = max(m + s for m, s in zip(means, stds))
    if theoretical_optimum is not None:
        opt_val = float(theoretical_optimum["minutes"])
        y_top_m = max(y_top_m, opt_val)
        ax_mins.axhline(
            opt_val,
            color="#475569",
            linestyle="-.",
            linewidth=1.5,
            alpha=0.85,
            label=f"Fully-Informed Optimum ({opt_val:.0f} min)",
        )
        ax_mins.legend(loc="lower left", fontsize=8)
    ax_mins.set_ylim(0, y_top_m * 1.18)
    ax_mins.set_xticks(x_pos)
    ax_mins.set_xticklabels(labels, fontsize=8.5)
    ax_mins.set_ylabel(f"Total Play Minutes ({episode_days} days, higher is better)")
    ax_mins.set_title("Evaluation Play Minutes by Training Budget")
    ax_mins.grid(True, axis="y", alpha=0.3)
    for bar, m_val, s_val in zip(bars_m, means, stds):
        ax_mins.text(
            bar.get_x() + bar.get_width() / 2.0,
            m_val + s_val + y_top_m * 0.02,
            f"{m_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    bars_z = ax_zeros.bar(
        x_pos, zeros, color=colors, alpha=0.85, width=0.6, edgecolor="#1e293b"
    )
    y_top_z = max(zeros) if zeros else 1.0
    ax_zeros.set_ylim(0, y_top_z * 1.22)
    ax_zeros.set_xticks(x_pos)
    ax_zeros.set_xticklabels(labels, fontsize=8.5)
    ax_zeros.set_ylabel("Zero-Minute Toy Selections (lower is better)")
    ax_zeros.set_title("Zero-Minute Selections by Training Budget")
    ax_zeros.grid(True, axis="y", alpha=0.3)
    for bar, z_val in zip(bars_z, zeros):
        ax_zeros.text(
            bar.get_x() + bar.get_width() / 2.0,
            z_val + y_top_z * 0.02,
            f"{z_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"ToyCycle RL: Q-Learning Across Training Budgets vs Baselines ({episode_days} Days)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_alpha_comparison(
    histories_by_alpha: Mapping[float, Mapping[int, Sequence[TrainingEpisodeLog]]],
    eval_summaries_by_alpha: Mapping[float, Mapping[str, Any]],
    random_eval_summary: Mapping[str, Any],
    fixed_eval_summary: Mapping[str, Any],
    output_path: str | Path,
    *,
    episodes: int = 3000,
    episode_days: int = 28,
    window: int = 50,
    theoretical_optimum: Mapping[str, Any] | None = None,
) -> Path:
    """Compare multiple learning rates (alpha) over training and final evaluation."""
    if not histories_by_alpha:
        raise ValueError("histories_by_alpha must be non-empty.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    sorted_alphas = sorted(histories_by_alpha.keys())
    palette = ["#94a3b8", "#38bdf8", "#2563eb", "#7c3aed", "#db2777", "#ea580c"]

    fig, (ax_curve, ax_bar) = plt.subplots(
        1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1.35, 1.15]}
    )

    fixed_mean = float(fixed_eval_summary["mean_play_minutes"])
    rand_mean = float(random_eval_summary["mean_play_minutes"])

    # Left panel: Moving-average training curve per alpha.
    for idx, alpha in enumerate(sorted_alphas):
        seed_map = histories_by_alpha[alpha]
        sorted_seeds = sorted(seed_map.keys())
        ep_axis = np.array([h.episode for h in seed_map[sorted_seeds[0]]], dtype=np.int64)
        eff_window = min(window, max(1, len(ep_axis) // 5))
        ma_matrix = np.vstack(
            [
                compute_moving_average(
                    [h.episode_return for h in seed_map[s]], window=eff_window
                )
                for s in sorted_seeds
            ]
        )
        mean_ma = np.mean(ma_matrix, axis=0)
        color = palette[idx % len(palette)]
        lw = 2.6 if abs(alpha - 0.5) < 1e-9 else 1.8
        ax_curve.plot(
            ep_axis,
            mean_ma,
            color=color,
            linewidth=lw,
            label=f"α = {alpha:g} (mean MA({eff_window}))",
        )

    ax_curve.axhline(
        fixed_mean,
        color="#059669",
        linestyle="--",
        linewidth=1.8,
        label=f"Fixed Rotation ({fixed_mean:.1f} min)",
    )
    ax_curve.axhline(
        rand_mean,
        color="#d97706",
        linestyle=":",
        linewidth=1.8,
        label=f"Random ({rand_mean:.1f} min)",
    )
    if theoretical_optimum is not None:
        opt_val = float(theoretical_optimum["minutes"])
        ax_curve.axhline(
            opt_val,
            color="#475569",
            linestyle="-.",
            linewidth=1.5,
            alpha=0.85,
            label=f"Fully-Informed Optimum ({opt_val:.0f} min)",
        )

    ax_curve.set_title(f"Training Curves by Learning Rate ({episodes:,} Episodes)")
    ax_curve.set_xlabel("Training Episode")
    ax_curve.set_ylabel("Episode Return (play minutes)")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="upper left", fontsize=8, framealpha=0.95)

    # Right panel: Final evaluation comparison (epsilon=0) across alphas + baselines.
    labels = [f"α={a:g}" for a in sorted_alphas] + ["Fixed\nRotation", "Random"]
    means = [float(eval_summaries_by_alpha[a]["mean_play_minutes"]) for a in sorted_alphas] + [
        fixed_mean,
        rand_mean,
    ]
    stds = [float(eval_summaries_by_alpha[a]["std_play_minutes"]) for a in sorted_alphas] + [
        0.0,
        float(random_eval_summary["std_play_minutes"]),
    ]
    zeros = [
        float(eval_summaries_by_alpha[a]["mean_zero_minute_selections"]) for a in sorted_alphas
    ] + [
        float(fixed_eval_summary["mean_zero_minute_selections"]),
        float(random_eval_summary["mean_zero_minute_selections"]),
    ]
    bar_colors = [palette[i % len(palette)] for i in range(len(sorted_alphas))] + [
        "#059669",
        "#d97706",
    ]

    x_pos = np.arange(len(labels))
    bars = ax_bar.bar(
        x_pos,
        means,
        yerr=stds,
        capsize=4,
        color=bar_colors,
        alpha=0.92,
        width=0.62,
        edgecolor="#1e293b",
        linewidth=0.7,
    )

    y_top = max(m + s for m, s in zip(means, stds))
    if theoretical_optimum is not None:
        opt_val = float(theoretical_optimum["minutes"])
        y_top = max(y_top, opt_val)
        ax_bar.axhline(opt_val, color="#475569", linestyle="-.", linewidth=1.5, alpha=0.85)
        ax_bar.text(
            len(labels) - 0.5,
            opt_val + y_top * 0.015,
            f"Oracle opt: {opt_val:.0f}",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#475569",
            fontweight="bold",
        )

    ax_bar.set_ylim(0, y_top * 1.24)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=8.5)
    ax_bar.set_ylabel(f"Total Play Minutes ({episode_days} days)")
    ax_bar.set_title("Final Evaluation (ε=0, 5 seeds per α)")
    ax_bar.grid(True, axis="y", alpha=0.3)

    for bar, m_val, s_val, z_val in zip(bars, means, stds, zeros):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            m_val + s_val + y_top * 0.02,
            f"{m_val:.1f}\n({z_val:.1f}z)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    fig.suptitle(
        f"ToyCycle RL: Learning Rate (α) Comparison — {episodes:,} Episodes ({episode_days} Days)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target

