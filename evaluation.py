"""Evaluation utilities, step-by-step rotation traces, and CSV/JSON exporters.

Works directly with ToyCycle's ToyRotationEnv, FixedRotationAgent, RandomAgent,
and QLearningAgent (via GreedyQPolicy, which uses epsilon=0 and never updates Q).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from q_learning_agent import (
    State,
    TrainingEpisodeLog,
    infer_toy_played_flags,
)


@dataclass(frozen=True)
class TraceStep:
    """Single decision step in an evaluation rotation trace."""

    step: int
    state: State
    action_id: int
    chosen_pair: tuple[int, int]
    toy_outcomes: str
    zero_minute_selections: int
    total_reward: float
    cumulative_reward: float


@dataclass(frozen=True)
class EpisodeEvaluationResult:
    """Complete result of one evaluation episode for an agent."""

    policy_name: str
    episode_seed: int
    total_play_minutes: float
    zero_minute_selections: int
    steps_completed: int
    trace: list[TraceStep]


def _format_toy_outcomes(
    chosen_pair: tuple[int, int],
    next_state: State,
    info: dict[str, Any] | None,
) -> tuple[str, int]:
    if info and isinstance(info.get("play_minutes"), dict):
        pm = info["play_minutes"]
        text = "; ".join(f"toy_{t}:{float(pm[t]):g}" for t in chosen_pair)
        zeros = sum(1 for t in chosen_pair if float(pm[t]) == 0.0)
        return text, zeros

    played = infer_toy_played_flags(chosen_pair, next_state, info)
    text = "; ".join(
        f"toy_{t}:{'played' if played[t] else '0_min'}" for t in chosen_pair
    )
    zeros = sum(1 for did_play in played.values() if not did_play)
    return text, zeros


def evaluate_agent_episode(
    env: Any,
    agent: Any,
    *,
    policy_name: str,
    seed: int = 0,
) -> EpisodeEvaluationResult:
    """Run one full evaluation episode and record its step-by-step rotation trace."""
    if hasattr(agent, "reset") and callable(agent.reset):
        agent.reset(seed=seed)

    state, _ = env.reset(seed=seed)
    actions = tuple(env.actions)

    trace: list[TraceStep] = []
    cumulative_reward = 0.0
    total_zeros = 0
    step_num = 0
    done = False

    while not done:
        step_num += 1
        action_id = int(agent.select_action(state))
        chosen_pair = tuple(int(t) for t in actions[action_id])
        next_state, reward, terminated, truncated, info = env.step(action_id)
        reward_f = float(reward)

        outcomes_text, step_zeros = _format_toy_outcomes(chosen_pair, next_state, info)
        total_zeros += step_zeros
        cumulative_reward += reward_f

        trace.append(
            TraceStep(
                step=step_num,
                state=tuple(int(x) for x in state),
                action_id=action_id,
                chosen_pair=(chosen_pair[0], chosen_pair[1]),
                toy_outcomes=outcomes_text,
                zero_minute_selections=step_zeros,
                total_reward=reward_f,
                cumulative_reward=cumulative_reward,
            )
        )

        state = next_state
        done = bool(terminated or truncated)

    return EpisodeEvaluationResult(
        policy_name=policy_name,
        episode_seed=seed,
        total_play_minutes=cumulative_reward,
        zero_minute_selections=total_zeros,
        steps_completed=step_num,
        trace=trace,
    )


def evaluate_agent_episodes(
    env_factory: Callable[[], Any],
    agent_factory: Callable[[Any, int], Any],
    *,
    policy_name: str,
    seeds: Sequence[int],
) -> list[EpisodeEvaluationResult]:
    """Evaluate an agent across multiple seeded episodes."""
    if not seeds:
        raise ValueError("seeds must be non-empty.")
    results: list[EpisodeEvaluationResult] = []
    for s in seeds:
        env = env_factory()
        agent = agent_factory(env, int(s))
        results.append(
            evaluate_agent_episode(env, agent, policy_name=policy_name, seed=int(s))
        )
    return results


def summarize_evaluation_results(
    results: Sequence[EpisodeEvaluationResult],
    *,
    label: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Aggregate total play minutes and zero-minute selections across evaluations."""
    if not results:
        raise ValueError("results must be non-empty.")
    returns = np.array([r.total_play_minutes for r in results], dtype=np.float64)
    zeros = np.array([r.zero_minute_selections for r in results], dtype=np.float64)
    return {
        "policy": label if label is not None else results[0].policy_name,
        "num_evaluations": len(results),
        "mean_play_minutes": float(np.mean(returns)),
        "std_play_minutes": float(np.std(returns, ddof=0)),
        "min_play_minutes": float(np.min(returns)),
        "max_play_minutes": float(np.max(returns)),
        "mean_zero_minute_selections": float(np.mean(zeros)),
        "std_zero_minute_selections": float(np.std(zeros, ddof=0)),
        "min_zero_minute_selections": int(np.min(zeros)),
        "max_zero_minute_selections": int(np.max(zeros)),
        "notes": notes,
    }


def export_trace_csv(trace: Sequence[TraceStep], path: str | Path) -> Path:
    """Write a step-by-step evaluation rotation trace to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "state",
        "action_id",
        "chosen_pair",
        "toy_outcomes",
        "zero_minute_selections",
        "total_reward",
        "cumulative_reward",
    ]
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in trace:
            writer.writerow(
                {
                    "step": row.step,
                    "state": str(row.state),
                    "action_id": row.action_id,
                    "chosen_pair": str(row.chosen_pair),
                    "toy_outcomes": row.toy_outcomes,
                    "zero_minute_selections": row.zero_minute_selections,
                    "total_reward": f"{row.total_reward:g}",
                    "cumulative_reward": f"{row.cumulative_reward:g}",
                }
            )
    return target


def export_training_history_csv(history: Sequence[TrainingEpisodeLog], path: str | Path) -> Path:
    """Write per-episode Q-learning training logs to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode",
        "episode_return",
        "epsilon",
        "alpha",
        "visited_states",
        "visited_state_actions",
        "nonzero_q_entries",
        "zero_minute_selections",
    ]
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in history:
            writer.writerow(
                {
                    "episode": item.episode,
                    "episode_return": f"{item.episode_return:g}",
                    "epsilon": f"{item.epsilon:.6f}",
                    "alpha": f"{item.alpha:.6f}",
                    "visited_states": item.visited_states,
                    "visited_state_actions": item.visited_state_actions,
                    "nonzero_q_entries": item.nonzero_q_entries,
                    "zero_minute_selections": item.zero_minute_selections,
                }
            )
    return target


def export_summary_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write evaluation summary rows to CSV."""
    if not rows:
        raise ValueError("rows must be non-empty.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


def export_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON report with deterministic key ordering."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return target
