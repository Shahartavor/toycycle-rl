"""Plan a toy rotation for a parent's own toys and compare every agent.

This is the engine behind the web app (app.py). Given the parent's toys,
the number of days and the number of Q-learning training episodes, it runs
the Fixed rotation, Random, Greedy and Tabular Q-learning agents on the same
ToyRotationEnv and returns the best day-by-day rotation plus the data the
comparison charts need.
"""

from __future__ import annotations

import time
from math import comb
from statistics import mean
from typing import Any, Sequence

import numpy as np

from baseline_agents import FixedRotationAgent, GreedyAgent, RandomAgent
from q_learning_agent import QLearningConfig, infer_toy_played_flags, train_q_learning
from toy_env import MAX_EPISODE_DAYS, TOYS, ToyRotationEnv, min_episode_days, validate_toys

MAX_TOYS = 30
MAX_EPISODES = 10_000
Q_SEEDS = (0, 1, 2)
RANDOM_EVAL_EPISODES = 100
CURVE_POINTS = 200
# The Q-table keeps one float64 value and one int64 visit count per action for
# every state it visits, and with many toys almost every visited state is new.
Q_TABLE_BYTES_PER_ENTRY = 16
Q_MEMORY_BUDGET_BYTES = 800_000_000

AGENT_INFO = {
    "q_learning": (
        "Tabular Q-learning",
        "Learns from trial and error over the training episodes, without being told the toy settings.",
    ),
    "greedy": (
        "Greedy",
        "Each day offers the two toys worth the most play right now, using the settings you entered.",
    ),
    "fixed": (
        "Fixed rotation",
        "Cycles through neighbouring pairs (toy 1+2, 2+3, ...), so every toy appears twice per cycle.",
    ),
    "random": (
        "Random",
        f"Picks any pair at random each day (average of {RANDOM_EVAL_EPISODES} runs).",
    ),
}


def default_toys() -> list[dict[str, Any]]:
    return [
        {"name": name, "minutes": minutes, "renewal_days": renewal}
        for name, minutes, renewal in TOYS
    ]


def limits() -> dict[str, Any]:
    return {
        "max_toys": MAX_TOYS,
        "max_days": MAX_EPISODE_DAYS,
        "max_episodes": MAX_EPISODES,
        "q_seeds": len(Q_SEEDS),
    }


def max_episodes_for(num_toys: int, days: int) -> int:
    """Largest episode count whose worst-case Q-table fits the memory budget."""
    per_episode = days * comb(num_toys, 2) * Q_TABLE_BYTES_PER_ENTRY
    return max(1, min(MAX_EPISODES, Q_MEMORY_BUDGET_BYTES // per_episode))


def _run_traced(env: ToyRotationEnv, agent: Any) -> tuple[float, list[dict[str, Any]]]:
    """Run one episode and record, for each day, which toys were offered and what they earned."""
    state, _ = env.reset()
    days: list[dict[str, Any]] = []
    total = 0.0
    done = False
    while not done:
        action = int(agent.select_action(state))
        pair = env.actions[action]
        next_state, reward, terminated, truncated, info = env.step(action)
        played = infer_toy_played_flags(pair, next_state, info)
        total += float(reward)
        days.append(
            {
                "day": len(days) + 1,
                "toys": [
                    {
                        "index": toy,
                        "name": env.toys[toy][0],
                        "minutes": env.toys[toy][1] if played[toy] else 0,
                    }
                    for toy in pair
                ],
                "minutes": float(reward),
                "cumulative": total,
            }
        )
        state = next_state
        done = bool(terminated or truncated)
    return total, days


def _downsample(values: Sequence[float], points: int = CURVE_POINTS) -> list[dict[str, float]]:
    """Average consecutive episodes into at most `points` buckets for plotting."""
    arr = np.asarray(values, dtype=np.float64)
    buckets = np.array_split(np.arange(len(arr)), min(points, len(arr)))
    return [
        {"episode": int(idx[-1]) + 1, "minutes": float(arr[idx].mean())}
        for idx in buckets
        if len(idx)
    ]


def _agent_result(key: str, scores: Sequence[float], days: list[dict[str, Any]],
                  cumulative: Sequence[float]) -> dict[str, Any]:
    name, description = AGENT_INFO[key]
    return {
        "key": key,
        "name": name,
        "description": description,
        "mean_minutes": float(mean(scores)),
        "min_minutes": float(min(scores)),
        "max_minutes": float(max(scores)),
        "runs": len(scores),
        "rotation": days,
        "cumulative": [float(x) for x in cumulative],
    }


def plan_rotation(
    toys: Sequence[Any],
    days: int,
    episodes: int,
    *,
    seeds: Sequence[int] = Q_SEEDS,
) -> dict[str, Any]:
    """Run every agent on the parent's toys and return the comparison.

    `toys` holds (name, play_minutes, renewal_days) tuples or dicts with the
    keys name, minutes and renewal_days. Raises ValueError for bad input.
    """
    started = time.perf_counter()
    toy_tuples = validate_toys(
        (t["name"], t["minutes"], t["renewal_days"]) if isinstance(t, dict) else t
        for t in toys
    )
    num_toys = len(toy_tuples)
    if num_toys > MAX_TOYS:
        raise ValueError(f"At most {MAX_TOYS} toys are supported, got {num_toys}")
    days = int(days)
    min_days = min_episode_days(num_toys)
    if not (min_days <= days <= MAX_EPISODE_DAYS):
        raise ValueError(
            f"With {num_toys} toys the number of days must be between "
            f"{min_days} and {MAX_EPISODE_DAYS}, got {days}"
        )
    episodes = int(episodes)
    if not (1 <= episodes <= MAX_EPISODES):
        raise ValueError(f"Episodes must be between 1 and {MAX_EPISODES}, got {episodes}")
    episode_cap = max_episodes_for(num_toys, days)
    if episodes > episode_cap:
        raise ValueError(
            f"{episodes} episodes with {num_toys} toys over {days} days could need more "
            f"memory than allowed. Use at most {episode_cap} episodes, fewer toys or fewer days."
        )

    def make_env() -> ToyRotationEnv:
        return ToyRotationEnv(episode_days=days, toys=toy_tuples)

    env = make_env()
    results: list[dict[str, Any]] = []

    # Q-learning: one training run per seed, evaluated greedily (epsilon = 0).
    # The clock cap equals the longest renewal, which keeps the capped state
    # Markov for these toys.
    clock_cap = max(renewal for _, _, renewal in toy_tuples)
    q_scores, q_best, histories = [], None, []
    for seed in seeds:
        cfg = QLearningConfig(episodes=episodes, seed=int(seed), clock_cap=clock_cap)
        trained = train_q_learning(make_env, config=cfg)
        histories.append([h.episode_return for h in trained.history])
        score, trace = _run_traced(env, trained.agent.as_greedy_policy(tie_break_seed=42))
        q_scores.append(score)
        if q_best is None or score > q_best[0]:
            q_best = (score, trace)
        del trained
    results.append(
        _agent_result("q_learning", q_scores, q_best[1], [d["cumulative"] for d in q_best[1]])
    )

    for key, agent in (("greedy", GreedyAgent(env)), ("fixed", FixedRotationAgent(env))):
        score, trace = _run_traced(env, agent)
        results.append(_agent_result(key, [score], trace, [d["cumulative"] for d in trace]))

    random_agent = RandomAgent(env, seed=42)
    random_runs = [_run_traced(env, random_agent) for _ in range(RANDOM_EVAL_EPISODES)]
    random_scores = [score for score, _ in random_runs]
    random_cumulative = np.mean(
        [[d["cumulative"] for d in trace] for _, trace in random_runs], axis=0
    )
    median_run = sorted(random_runs, key=lambda run: run[0])[len(random_runs) // 2]
    results.append(_agent_result("random", random_scores, median_run[1], random_cumulative))

    best = max(results, key=lambda r: r["mean_minutes"])
    training_curve = _downsample(np.mean(histories, axis=0))

    return {
        "toys": [
            {"name": n, "minutes": m, "renewal_days": r} for n, m, r in toy_tuples
        ],
        "days": days,
        "episodes": episodes,
        "q_seeds": len(seeds),
        "agents": results,
        "best": best["key"],
        "training_curve": training_curve,
        "seconds": round(time.perf_counter() - started, 2),
    }
