"""Plan a toy rotation for a parent's own toys and compare every agent.

This is the engine behind the web app (app.py). Given the parent's toys,
the number of days and the number of Q-learning training episodes, it runs
Tabular Q-learning, Fixed rotation, and Random on the same ToyRotationEnv
(none of which inspect the hidden toy settings) and separately reports the
theoretical optimum achievable by a fully-informed oracle algorithm.
"""

from __future__ import annotations

import time
from functools import lru_cache
from itertools import combinations
from math import comb, prod
from statistics import mean
from typing import Any, Sequence

import numpy as np

from baseline_agents import FixedRotationAgent, RandomAgent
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
# Maximum DP state-action transitions allowed for exact fully-informed optimum.
MAX_DP_WORK = 2_000_000

AGENT_INFO = {
    "q_learning": (
        "Tabular Q-learning",
        "Learns from trial and error over the training episodes, without knowing any toy settings or renewal cap.",
    ),
    "fixed": (
        "Fixed rotation",
        "Goes through your toys two at a time in order (toy 1+2, 3+4, ...) and then starts over, so every toy gets a turn.",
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


def compute_fully_informed_optimum(
    toys: Sequence[tuple[str, int | float, int]],
    days: int,
) -> dict[str, Any]:
    """Compute the theoretical optimum for a fully-informed oracle algorithm.

    Uses exact Dynamic Programming (backward induction) whenever the state space
    is tractable. For large toy sets where exact DP suffers from exponential
    state-space explosion, falls back to a mathematically valid upper bound
    computed from maximum per-toy play frequency over `days`.
    """
    toy_tuples = validate_toys(toys)
    days = int(days)
    num_toys = len(toy_tuples)
    play_mins = tuple(float(m) for _, m, _ in toy_tuples)
    renewals = tuple(int(r) for _, _, r in toy_tuples)
    num_actions = comb(num_toys, 2)

    state_space_per_day = prod(renewals)
    estimated_work = state_space_per_day * days * num_actions

    if num_toys <= 10 and estimated_work <= MAX_DP_WORK:
        actions = tuple(combinations(range(num_toys), 2))

        @lru_cache(maxsize=None)
        def dp(counters: tuple[int, ...], rem: int) -> float:
            if rem == 0:
                return 0.0
            best = 0.0
            for a, b in actions:
                reward = 0.0
                next_c = []
                for i in range(num_toys):
                    ci = counters[i]
                    ri = renewals[i]
                    if i == a or i == b:
                        if ci >= ri:
                            reward += play_mins[i]
                            next_c.append(1)
                        else:
                            next_c.append(ri if ci + 1 >= ri else ci + 1)
                    else:
                        next_c.append(ri if ci + 1 >= ri else ci + 1)
                val = reward + dp(tuple(next_c), rem - 1)
                if val > best:
                    best = val
            return best

        optimal_minutes = float(dp(renewals, days))
        return {
            "minutes": optimal_minutes,
            "per_day": round(optimal_minutes / days, 2),
            "exact": True,
            "label": "Theoretical Optimum (Exact DP)",
            "description": (
                "Exact maximum playtime achievable by a fully-informed algorithm "
                "(Dynamic Programming) that knows all hidden toy durations and "
                "renewal periods in advance. Shown as a reference ceiling only, "
                "not a competing blind agent."
            ),
        }

    # Exact DP is intractable for large toy counts; compute a guaranteed upper bound.
    # Each toy i can play at most 1 + (days - 1) // renewal_i times, and total plays <= 2 * days.
    slots: list[float] = []
    for mins, renewal in zip(play_mins, renewals):
        max_plays = 1 + (days - 1) // renewal
        slots.extend([mins] * max_plays)
    slots.sort(reverse=True)
    upper_bound = float(sum(slots[: 2 * days]))
    return {
        "minutes": upper_bound,
        "per_day": round(upper_bound / days, 2),
        "exact": False,
        "label": "Theoretical Upper Bound (Fully Informed)",
        "description": (
            f"Guaranteed mathematical upper bound for a fully-informed algorithm "
            f"(exact Dynamic Programming is computationally intractable for {num_toys} toys "
            f"due to exponential state-space growth). Shown as a reference ceiling only."
        ),
    }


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


def _agent_result(
    key: str,
    scores: Sequence[float],
    days: list[dict[str, Any]],
    cumulative: Sequence[float],
) -> dict[str, Any]:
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
    alpha: float = 0.5,
    seeds: Sequence[int] = Q_SEEDS,
) -> dict[str, Any]:
    """Run every blind agent on the parent's toys and report the theoretical optimum separately.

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
    alpha = float(alpha)
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"Learning rate (alpha) must be in (0, 1], got {alpha}")

    def make_env() -> ToyRotationEnv:
        return ToyRotationEnv(episode_days=days, toys=toy_tuples)

    env = make_env()
    results: list[dict[str, Any]] = []

    # Q-learning: trained with clock_cap=None (no hidden renewal upper bound).
    q_scores, q_best, histories = [], None, []
    for seed in seeds:
        cfg = QLearningConfig(episodes=episodes, alpha=alpha, seed=int(seed), clock_cap=None)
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

    fixed_score, fixed_trace = _run_traced(env, FixedRotationAgent(env))
    results.append(
        _agent_result("fixed", [fixed_score], fixed_trace, [d["cumulative"] for d in fixed_trace])
    )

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
    theoretical_optimum = compute_fully_informed_optimum(toy_tuples, days)

    return {
        "toys": [
            {"name": n, "minutes": m, "renewal_days": r} for n, m, r in toy_tuples
        ],
        "days": days,
        "episodes": episodes,
        "alpha": alpha,
        "q_seeds": len(seeds),
        "agents": results,
        "best": best["key"],
        "theoretical_optimum": theoretical_optimum,
        "training_curve": training_curve,
        "seconds": round(time.perf_counter() - started, 2),
    }
