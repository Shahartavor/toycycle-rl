"""Training, evaluation, and multi-budget plotting entry points for ToyCycle RL.

Connects QLearningAgent directly to ToyRotationEnv and compares against
ToyCycle's existing FixedRotationAgent and RandomAgent baselines.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Sequence

from baseline_agents import FixedRotationAgent, RandomAgent
from evaluation import (
    EpisodeEvaluationResult,
    evaluate_agent_episode,
    evaluate_agent_episodes,
    export_json,
    export_summary_csv,
    export_trace_csv,
    export_training_history_csv,
    summarize_evaluation_results,
)
from plotting import (
    plot_alpha_comparison,
    plot_episode_budget_comparison,
    plot_rl_vs_baselines,
    plot_training_returns,
)
from planner import compute_fully_informed_optimum
from q_learning_agent import (
    EpsilonSchedule,
    QLearningAgent,
    QLearningConfig,
    TrainingResult,
    train_q_learning,
)
from toy_env import TOYS, ToyRotationEnv


def make_toy_env(episode_days: int = 28) -> ToyRotationEnv:
    """Factory creating a ToyRotationEnv with the requested episode length."""
    return ToyRotationEnv(episode_days=episode_days)


def evaluate_baselines(
    env_factory: Callable[[], ToyRotationEnv],
    *,
    random_episodes: int = 100,
    eval_seed: int = 42,
    traces_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate ToyCycle's existing FixedRotationAgent and RandomAgent baselines."""
    fixed_env = env_factory()
    fixed_agent = FixedRotationAgent(fixed_env)
    fixed_res = evaluate_agent_episode(
        fixed_env, fixed_agent, policy_name="fixed_rotation", seed=eval_seed
    )

    random_seeds = [eval_seed + i for i in range(random_episodes)]
    random_results = evaluate_agent_episodes(
        env_factory,
        lambda env, seed: RandomAgent(env, seed=seed),
        policy_name="random_selection",
        seeds=random_seeds,
    )

    if traces_dir is not None:
        tdir = Path(traces_dir)
        export_trace_csv(fixed_res.trace, tdir / "trace_fixed_rotation.csv")
        export_trace_csv(random_results[0].trace, tdir / "trace_random_sample.csv")

    fixed_summary = summarize_evaluation_results(
        [fixed_res],
        label="fixed_rotation",
        notes=(
            "Deterministic FixedRotationAgent from baseline_agents.py. "
            "Single evaluation reported (identical repeats are not evidence of robustness). "
            "No prior training experience."
        ),
    )
    random_summary = summarize_evaluation_results(
        random_results,
        label="random_selection",
        notes=(
            f"Stochastic RandomAgent from baseline_agents.py evaluated over "
            f"{random_episodes} distinct seeds. No prior training experience."
        ),
    )
    return {
        "fixed_rotation": fixed_summary,
        "random_selection": random_summary,
    }


def evaluate_q_agents(
    env_factory: Callable[[], ToyRotationEnv],
    agents_by_label: dict[str, QLearningAgent],
    *,
    eval_seed: int = 1000,
    traces_dir: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate independently trained Q-learning agents at epsilon=0 without updating Q."""
    eval_results: list[EpisodeEvaluationResult] = []
    per_agent_rows: list[dict[str, Any]] = []

    for label, agent in sorted(agents_by_label.items()):
        env = env_factory()
        greedy_policy = agent.as_greedy_policy(name=label, tie_break_seed=eval_seed)
        res = evaluate_agent_episode(env, greedy_policy, policy_name=label, seed=eval_seed)
        eval_results.append(res)

        if traces_dir is not None:
            export_trace_csv(res.trace, Path(traces_dir) / f"trace_{label}.csv")

        per_agent_rows.append(
            {
                "agent_label": label,
                "training_seed": agent.config.seed,
                "episodes_trained": agent.episodes_trained,
                "visited_states": agent.visited_states_count,
                "visited_state_actions": agent.visited_state_actions_count,
                "total_play_minutes": res.total_play_minutes,
                "zero_minute_selections": res.zero_minute_selections,
                "steps_completed": res.steps_completed,
            }
        )

    agg_summary = summarize_evaluation_results(
        eval_results,
        label="q_learning_across_trained_seeds",
        notes=(
            "Aggregated across independently trained Q-agents (epsilon=0, no Q updates). "
            "Trained Q-agents carry prior training experience."
        ),
    )
    return agg_summary, per_agent_rows


def run_training(
    env_factory: Callable[[], ToyRotationEnv],
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    episodes: int = 1000,
    alpha: float = 0.5,
    alpha_end: float | None = None,
    gamma: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_schedule: EpsilonSchedule = "linear",
    epsilon_decay: float = 0.995,
    clock_cap: int | None = None,
    output_dir: str | Path = "outputs/train",
    moving_avg_window: int = 50,
) -> dict[int, TrainingResult]:
    """Train one independent Q-learning agent per seed and export models, logs, and curve."""
    if not seeds:
        raise ValueError("seeds must be non-empty.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results: dict[int, TrainingResult] = {}
    histories_by_seed = {}
    episode_days = 28

    for seed in seeds:
        cfg = QLearningConfig(
            episodes=episodes,
            alpha=alpha,
            alpha_end=alpha_end,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_schedule=epsilon_schedule,
            epsilon_decay=epsilon_decay,
            clock_cap=clock_cap,
            seed=int(seed),
        )
        res = train_q_learning(env_factory, config=cfg)
        episode_days = res.episode_days
        results[int(seed)] = res
        histories_by_seed[int(seed)] = res.history

        res.agent.save(
            out_path / f"q_agent_seed_{seed}.npz",
            episode_days=episode_days,
        )
        export_training_history_csv(
            res.history,
            out_path / f"training_log_seed_{seed}.csv",
        )

    plot_training_returns(
        histories_by_seed,
        out_path / "training_returns.png",
        episode_days=episode_days,
        window=moving_avg_window,
    )
    export_json(
        {
            "episode_days": episode_days,
            "seeds": [int(s) for s in seeds],
            "hyperparameters": {
                "episodes": episodes,
                "alpha": alpha,
                "alpha_end": alpha_end,
                "gamma": gamma,
                "epsilon_start": epsilon_start,
                "epsilon_end": epsilon_end,
                "epsilon_schedule": epsilon_schedule,
                "epsilon_decay": epsilon_decay,
                "clock_cap": clock_cap,
            },
            "caveat": (
                "A finite training run or plateauing learning curve does not "
                "guarantee convergence or optimality."
            ),
        },
        out_path / "training_manifest.json",
    )
    return results


def run_episode_budget_comparison(
    episode_days: int = 28,
    *,
    episode_budgets: Sequence[int] = (1000, 2000, 3000),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    alpha: float = 0.5,
    alpha_end: float | None = None,
    gamma: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_schedule: EpsilonSchedule = "linear",
    epsilon_decay: float = 0.995,
    clock_cap: int | None = None,
    moving_avg_window: int = 50,
    random_episodes: int = 100,
    eval_seed: int = 42,
    output_dir: str | Path = "outputs/budget_comparison",
) -> dict[str, Any]:
    """Compare Q-learning across episode budgets (e.g. 500, 1000, 2000) vs ToyCycle baselines."""
    if not episode_budgets:
        raise ValueError("episode_budgets must be non-empty.")

    env_factory = lambda: make_toy_env(episode_days=episode_days)
    out_path = Path(output_dir)
    plots_dir = out_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    theoretical_optimum = compute_fully_informed_optimum(TOYS, episode_days)

    baseline_summaries = evaluate_baselines(
        env_factory,
        random_episodes=random_episodes,
        eval_seed=eval_seed,
        traces_dir=out_path / "baselines" / "traces",
    )
    fixed_summary = baseline_summaries["fixed_rotation"]
    random_summary = baseline_summaries["random_selection"]

    budget_summaries: dict[int, dict[str, Any]] = {}
    plot_paths: dict[int, str] = {}
    summary_rows: list[dict[str, Any]] = []

    for budget in episode_budgets:
        budget_int = int(budget)
        budget_dir = out_path / f"episodes_{budget_int}"
        train_results = run_training(
            env_factory,
            seeds=seeds,
            episodes=budget_int,
            alpha=alpha,
            alpha_end=alpha_end,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_schedule=epsilon_schedule,
            epsilon_decay=epsilon_decay,
            clock_cap=clock_cap,
            output_dir=budget_dir / "train",
            moving_avg_window=moving_avg_window,
        )
        agents_by_label = {
            f"q_agent_seed_{seed}": res.agent for seed, res in sorted(train_results.items())
        }
        rl_summary, per_agent_rows = evaluate_q_agents(
            env_factory,
            agents_by_label,
            eval_seed=eval_seed,
            traces_dir=budget_dir / "eval" / "traces",
        )
        export_summary_csv(per_agent_rows, budget_dir / "eval" / "per_agent_evaluation.csv")
        budget_summaries[budget_int] = rl_summary

        histories_by_seed = {seed: res.history for seed, res in sorted(train_results.items())}
        plot_file = plot_rl_vs_baselines(
            histories_by_seed=histories_by_seed,
            rl_eval_summary=rl_summary,
            random_eval_summary=random_summary,
            fixed_eval_summary=fixed_summary,
            output_path=plots_dir / f"rl_vs_baselines_{budget_int}_episodes.png",
            episodes=budget_int,
            episode_days=episode_days,
            window=moving_avg_window,
            theoretical_optimum=theoretical_optimum,
        )
        plot_paths[budget_int] = str(plot_file)

        summary_rows.append(
            {
                "policy": f"q_learning_{budget_int}_episodes",
                "episodes_trained": budget_int,
                "num_evaluations": rl_summary["num_evaluations"],
                "mean_play_minutes": rl_summary["mean_play_minutes"],
                "std_play_minutes": rl_summary["std_play_minutes"],
                "min_play_minutes": rl_summary["min_play_minutes"],
                "max_play_minutes": rl_summary["max_play_minutes"],
                "mean_zero_minute_selections": rl_summary["mean_zero_minute_selections"],
            }
        )

    for base_row in (random_summary, fixed_summary):
        summary_rows.append(
            {
                "policy": base_row["policy"],
                "episodes_trained": 0,
                "num_evaluations": base_row["num_evaluations"],
                "mean_play_minutes": base_row["mean_play_minutes"],
                "std_play_minutes": base_row["std_play_minutes"],
                "min_play_minutes": base_row["min_play_minutes"],
                "max_play_minutes": base_row["max_play_minutes"],
                "mean_zero_minute_selections": base_row["mean_zero_minute_selections"],
            }
        )

    combined_plot = plot_episode_budget_comparison(
        budget_summaries=budget_summaries,
        random_eval_summary=random_summary,
        fixed_eval_summary=fixed_summary,
        output_path=plots_dir / "rl_vs_baselines_all_budgets.png",
        episode_days=episode_days,
        theoretical_optimum=theoretical_optimum,
    )

    export_summary_csv(summary_rows, out_path / "budget_comparison_summary.csv")
    report = {
        "episode_days": episode_days,
        "episode_budgets": [int(b) for b in episode_budgets],
        "seeds": [int(s) for s in seeds],
        "clock_cap": clock_cap,
        "theoretical_optimum": theoretical_optimum,
        "comparison_notes": [
            "Trained Q-learning agents carry prior training experience from training episodes.",
            "FixedRotationAgent and RandomAgent have no prior training.",
            "Do not treat identical deterministic repeats as evidence of robustness.",
            "Do not claim convergence or optimality solely from a finite training run or plateau.",
        ],
        "plots": {
            "per_budget": {str(k): v for k, v in plot_paths.items()},
            "combined": str(combined_plot),
        },
        "summary": summary_rows,
    }
    export_json(report, out_path / "budget_comparison_report.json")
    return report


def run_alpha_comparison(
    episode_days: int = 28,
    *,
    alphas: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 1.0),
    episodes: int = 3000,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    gamma: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_schedule: EpsilonSchedule = "linear",
    epsilon_decay: float = 0.995,
    clock_cap: int | None = None,
    moving_avg_window: int = 50,
    random_episodes: int = 100,
    eval_seed: int = 42,
    output_dir: str | Path = "outputs/alpha_comparison",
) -> dict[str, Any]:
    """Train and compare multiple learning rates (alpha) over `episodes` vs baselines."""
    if not alphas:
        raise ValueError("alphas must be non-empty.")

    env_factory = lambda: make_toy_env(episode_days=episode_days)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    theoretical_optimum = compute_fully_informed_optimum(TOYS, episode_days)
    baseline_summaries = evaluate_baselines(
        env_factory,
        random_episodes=random_episodes,
        eval_seed=eval_seed,
    )
    fixed_summary = baseline_summaries["fixed_rotation"]
    random_summary = baseline_summaries["random_selection"]

    histories_by_alpha: dict[float, dict[int, list[Any]]] = {}
    eval_summaries_by_alpha: dict[float, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for alpha in alphas:
        alpha_f = float(alpha)
        alpha_tag = f"alpha_{str(alpha_f).replace('.', '_')}"
        train_results = run_training(
            env_factory,
            seeds=seeds,
            episodes=episodes,
            alpha=alpha_f,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_schedule=epsilon_schedule,
            epsilon_decay=epsilon_decay,
            clock_cap=clock_cap,
            output_dir=out_path / alpha_tag / "train",
            moving_avg_window=moving_avg_window,
        )
        agents_by_label = {
            f"q_agent_seed_{seed}": res.agent for seed, res in sorted(train_results.items())
        }
        rl_summary, _ = evaluate_q_agents(
            env_factory,
            agents_by_label,
            eval_seed=eval_seed,
            traces_dir=out_path / alpha_tag / "eval" / "traces",
        )
        histories_by_alpha[alpha_f] = {
            seed: res.history for seed, res in sorted(train_results.items())
        }
        eval_summaries_by_alpha[alpha_f] = rl_summary
        summary_rows.append(
            {
                "policy": f"q_learning_alpha_{alpha_f:g}",
                "alpha": alpha_f,
                "episodes_trained": episodes,
                "num_evaluations": rl_summary["num_evaluations"],
                "mean_play_minutes": rl_summary["mean_play_minutes"],
                "std_play_minutes": rl_summary["std_play_minutes"],
                "min_play_minutes": rl_summary["min_play_minutes"],
                "max_play_minutes": rl_summary["max_play_minutes"],
                "mean_zero_minute_selections": rl_summary["mean_zero_minute_selections"],
            }
        )

    plot_path = plot_alpha_comparison(
        histories_by_alpha=histories_by_alpha,
        eval_summaries_by_alpha=eval_summaries_by_alpha,
        random_eval_summary=random_summary,
        fixed_eval_summary=fixed_summary,
        output_path=out_path / f"alpha_comparison_{episodes}_episodes.png",
        episodes=episodes,
        episode_days=episode_days,
        window=moving_avg_window,
        theoretical_optimum=theoretical_optimum,
    )

    export_summary_csv(summary_rows, out_path / "alpha_comparison_summary.csv")
    report = {
        "episode_days": episode_days,
        "episodes": episodes,
        "alphas": [float(a) for a in alphas],
        "seeds": [int(s) for s in seeds],
        "theoretical_optimum": theoretical_optimum,
        "baselines": {
            "fixed_rotation": fixed_summary,
            "random_selection": random_summary,
        },
        "plot": str(plot_path),
        "summary": summary_rows,
    }
    export_json(report, out_path / "alpha_comparison_report.json")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and compare Tabular Q-learning against ToyCycle baselines."
    )
    parser.add_argument("--episode-days", type=int, default=28)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1000, 2000, 3000])
    parser.add_argument(
        "--compare-alphas",
        type=float,
        nargs="+",
        default=None,
        help="Compare multiple learning rates over --alpha-episodes (e.g., --compare-alphas 0.1 0.3 0.5 0.7 1.0).",
    )
    parser.add_argument("--alpha-episodes", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--alpha-end", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-schedule", choices=["linear", "exponential"], default="linear")
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument(
        "--clock-cap",
        type=int,
        default=0,
        help="Optional manual cap on toy elapsed-day counters (0 = uncapped, default).",
    )
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--random-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/budget_comparison"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    clock_cap = None if args.clock_cap <= 0 else args.clock_cap

    if args.compare_alphas:
        report = run_alpha_comparison(
            episode_days=args.episode_days,
            alphas=args.compare_alphas,
            episodes=args.alpha_episodes,
            seeds=args.seeds,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_schedule=args.epsilon_schedule,
            epsilon_decay=args.epsilon_decay,
            clock_cap=clock_cap,
            moving_avg_window=args.window,
            random_episodes=args.random_episodes,
            eval_seed=args.eval_seed,
            output_dir=args.output_dir,
        )
        print(f"=== Learning Rate Comparison ({args.alpha_episodes} episodes, {args.episode_days} days) ===")
        for row in report["summary"]:
            print(
                f"  - alpha={row['alpha']:g}: mean={row['mean_play_minutes']:.2f} "
                f"(std={row['std_play_minutes']:.2f}, min={row['min_play_minutes']:g}, max={row['max_play_minutes']:g}), "
                f"zeros={row['mean_zero_minute_selections']:.2f}"
            )
        print(f"Plot: {report['plot']}")
        return

    report = run_episode_budget_comparison(
        episode_days=args.episode_days,
        episode_budgets=args.budgets,
        seeds=args.seeds,
        alpha=args.alpha,
        alpha_end=args.alpha_end,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_schedule=args.epsilon_schedule,
        epsilon_decay=args.epsilon_decay,
        clock_cap=clock_cap,
        moving_avg_window=args.window,
        random_episodes=args.random_episodes,
        eval_seed=args.eval_seed,
        output_dir=args.output_dir,
    )

    print(f"=== ToyCycle RL Comparison ({args.episode_days} days) ===")
    print(f"Outputs saved under: {args.output_dir}")
    opt = report["theoretical_optimum"]
    print(
        f"Reference Ceiling — {opt['label']}: "
        f"{opt['minutes']:g} minutes ({opt['per_day']:.2f} min/day, fully informed)"
    )
    for row in report["summary"]:
        print(
            f"  - {row['policy']}: "
            f"mean_play_minutes={row['mean_play_minutes']:.2f} "
            f"(std={row['std_play_minutes']:.2f}, min={row['min_play_minutes']:g}, max={row['max_play_minutes']:g}), "
            f"mean_zero_selections={row['mean_zero_minute_selections']:.2f} "
            f"(n={row['num_evaluations']})"
        )
    print("\nGenerated Plots:")
    for ep_str, p_path in report["plots"]["per_budget"].items():
        print(f"  - {ep_str} episodes: {p_path}")
    print(f"  - combined: {report['plots']['combined']}")


if __name__ == "__main__":
    main()
