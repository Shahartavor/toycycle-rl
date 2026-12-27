"""Compare the agents for 2, 3 and 4 toys per day and save the results as a CSV.

The tabular Q-learning, Fixed and Random results come from planner.plan_rotation.
The linear agent (per_toy_agent.py: one small table per toy) is trained here with
the same seeds and number of episodes, then plays greedily.

Run from the project folder:
    python3 toys_per_day_experiment.py
    python3 toys_per_day_experiment.py --episodes 5000 --gamma 0.5 --output results/my_run.csv

--gamma is the discount factor of the linear agent (default 1.0). The tabular agent
always uses its own setting (QLearningConfig.gamma = 1.0), so its results do not change.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from per_toy_agent import train_per_toy
from planner import MAX_EPISODES, Q_SEEDS, _run_traced, max_episodes_for, plan_rotation
from q_learning_agent import QLearningConfig
from toy_env import TOYS, ToyRotationEnv

# Extra toys added after the 5 default toys: (name, playtime minutes, renewal days).
EXTRA_TOYS = (
    ("Blocks", 9, 3),
    ("Dinosaur", 6, 2),
    ("Drawing set", 11, 4),
    ("Train", 8, 2),
    ("Doll house", 13, 5),
    ("Bubbles", 4, 1),
    ("Kite", 7, 3),
)

# (number of toys, toys per day, days)
RUNS = (
    (5, 2, 28),
    (5, 3, 28),
    (5, 4, 28),
    (8, 2, 28),
    (8, 3, 28),
    (8, 4, 28),
    (10, 3, 28),
    (10, 4, 20),
    (12, 3, 20),
)

COLUMNS = (
    "toys",
    "toys_per_day",
    "days",
    "episodes",
    "q_learning_gamma",
    "linear_gamma",
    "q_learning_mean",
    "q_learning_min",
    "q_learning_max",
    "fixed",
    "random_mean",
    "optimum",
    "optimum_type",
    "q_learning_pct_of_optimum",
    "fixed_pct_of_optimum",
    "linear_mean",
    "linear_min",
    "linear_max",
    "linear_pct_of_optimum",
    "winner",
)


def toys_for(num_toys: int) -> list[tuple[str, int, int]]:
    """The 5 default toys, followed by as many extra toys as needed."""
    return list(TOYS) + list(EXTRA_TOYS[: num_toys - len(TOYS)])


def run_linear(toys, toys_per_day: int, days: int, episodes: int, gamma: float) -> list[float]:
    """Train the per-toy linear agent once per seed and return its greedy scores."""
    def make_env() -> ToyRotationEnv:
        return ToyRotationEnv(episode_days=days, toys=toys, toys_per_day=toys_per_day)

    scores = []
    for seed in Q_SEEDS:
        agent = train_per_toy(make_env, episodes=episodes, gamma=gamma, seed=int(seed))
        score, _ = _run_traced(make_env(), agent)
        scores.append(score)
    return scores


def run_one(num_toys: int, toys_per_day: int, days: int, episodes: int, gamma: float) -> dict:
    """Run every agent for one combination and return one CSV row."""
    # Large inputs are capped by the planner to keep the Q-table in memory.
    cap = max_episodes_for(num_toys, days, toys_per_day)
    if episodes > cap:
        print(f"  note: {num_toys} toys, {toys_per_day} per day, {days} days is capped at {cap} episodes")
        episodes = cap
    toys = toys_for(num_toys)
    result = plan_rotation(toys, days, episodes, toys_per_day=toys_per_day)
    linear = run_linear(toys, toys_per_day, days, episodes, gamma)
    linear_mean = sum(linear) / len(linear)

    agents = {agent["key"]: agent for agent in result["agents"]}
    q = agents["q_learning"]
    fixed = agents["fixed"]
    random = agents["random"]
    optimum = result["theoretical_optimum"]
    means = {agent["name"]: agent["mean_minutes"] for agent in agents.values()}
    means["Linear Q-learning (per toy)"] = linear_mean
    best = max(means.values())
    leaders = [name for name, minutes in means.items() if abs(minutes - best) < 1e-9]
    winner = leaders[0] if len(leaders) == 1 else "Tie"

    return {
        "toys": num_toys,
        "toys_per_day": toys_per_day,
        "days": days,
        "episodes": result["episodes"],
        "q_learning_gamma": QLearningConfig().gamma,
        "linear_gamma": gamma,
        "q_learning_mean": round(q["mean_minutes"], 1),
        "q_learning_min": q["min_minutes"],
        "q_learning_max": q["max_minutes"],
        "fixed": fixed["mean_minutes"],
        "random_mean": round(random["mean_minutes"], 1),
        "optimum": optimum["minutes"],
        "optimum_type": "exact" if optimum["exact"] else "upper bound",
        "q_learning_pct_of_optimum": round(100 * q["mean_minutes"] / optimum["minutes"], 1),
        "fixed_pct_of_optimum": round(100 * fixed["mean_minutes"] / optimum["minutes"], 1),
        "linear_mean": round(linear_mean, 1),
        "linear_min": min(linear),
        "linear_max": max(linear),
        "linear_pct_of_optimum": round(100 * linear_mean / optimum["minutes"], 1),
        "winner": winner,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes",
        type=int,
        default=MAX_EPISODES,
        help=f"training episodes for both learning agents (default and maximum {MAX_EPISODES})",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="discount factor of the linear agent, between 0 and 1 (default 1.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/toys_per_day_10k_episodes.csv"),
        help="where to save the CSV",
    )
    args = parser.parse_args()
    if not 1 <= args.episodes <= MAX_EPISODES:
        parser.error(f"--episodes must be between 1 and {MAX_EPISODES}")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be between 0 and 1")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for num_toys, toys_per_day, days in RUNS:
        start = time.time()
        row = run_one(num_toys, toys_per_day, days, args.episodes, args.gamma)
        rows.append(row)
        print(
            f"{num_toys} toys, {toys_per_day} per day, {days} days: "
            f"Tabular {row['q_learning_mean']}, Linear (gamma {args.gamma:g}) {row['linear_mean']}, "
            f"Fixed {row['fixed']}, Random {row['random_mean']}, "
            f"optimum {row['optimum']} ({row['optimum_type']}) "
            f"[{time.time() - start:.1f}s]",
            flush=True,
        )

    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.output}")
    print_comparison(rows)


def print_comparison(rows: list[dict]) -> None:
    """Print every agent side by side, as % of the optimum."""
    header = f"{'toys':>4} {'per day':>7} {'days':>4} | {'Tabular':>7} {'Linear':>7} {'Fixed':>7} {'Random':>7} | winner"
    print("\nPercent of the optimum (linear gamma = " + f"{rows[0]['linear_gamma']:g}):")
    print(header)
    print("-" * len(header))
    for row in rows:
        pct = lambda minutes: f"{100 * minutes / row['optimum']:6.1f}%"
        print(
            f"{row['toys']:>4} {row['toys_per_day']:>7} {row['days']:>4} | "
            f"{pct(row['q_learning_mean'])} {pct(row['linear_mean'])} "
            f"{pct(row['fixed'])} {pct(row['random_mean'])} | {row['winner']}"
        )


if __name__ == "__main__":
    main()
