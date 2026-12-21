"""Focused tests for Tabular Q-learning integrated with ToyCycle's ToyRotationEnv."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from baseline_agents import FixedRotationAgent, RandomAgent
from evaluation import evaluate_agent_episode
from experiments import run_alpha_comparison, run_episode_budget_comparison
from main import run_episode
from q_learning_agent import (
    QLearningAgent,
    QLearningConfig,
    infer_zero_minute_selections,
    normalize_state,
    train_q_learning,
)
from toy_env import ToyRotationEnv


def test_zero_init_default_gamma_and_no_default_clock_cap() -> None:
    agent = QLearningAgent()
    assert agent.config.gamma == 1.0
    assert agent.config.alpha == 0.5
    assert agent.config.clock_cap is None
    assert np.all(agent.get_q_values((28, 28, 28, 28, 28, 28)) == 0.0)
    assert agent.visited_states_count == 0

    # By default (clock_cap=None), raw counters pass through untouched.
    assert normalize_state((28, 1, 2, 5, 12, 20)) == (28, 1, 2, 5, 12, 20)
    # Explicit optional cap still works if requested.
    assert normalize_state((28, 1, 2, 5, 12, 20), clock_cap=4) == (4, 1, 2, 4, 4, 20)


def test_q_update_non_terminal_and_terminal_no_bootstrap() -> None:
    cfg = QLearningConfig(alpha=0.25, gamma=1.0, seed=0)
    agent = QLearningAgent(config=cfg)

    s0 = (2, 2, 2, 2, 2, 2)
    s1 = (1, 1, 2, 2, 2, 1)
    s_term = (2, 2, 1, 1, 2, 0)

    # Seed known values in s1 and a huge value in s_term to verify terminal handling.
    agent.update(s1, action_id=7, reward=100.0, raw_next_state=s_term, terminated=True, alpha=1.0)
    agent._q_table[s_term] = np.full(10, 999.0, dtype=np.float64)

    # Non-terminal update: Q(s0, 0) <- 0 + 0.25 * (18 + 1.0 * 100 - 0) = 29.5
    q_non_term = agent.update(s0, action_id=0, reward=18.0, raw_next_state=s1, terminated=False)
    assert q_non_term == pytest.approx(29.5)

    # Terminal update must NOT bootstrap from Q[s_term] == 999.
    q_term = agent.update(s1, action_id=3, reward=13.0, raw_next_state=s_term, terminated=True)
    assert q_term == pytest.approx(0.25 * 13.0)


def test_seeded_tie_breaking_and_no_q_updates_during_evaluation() -> None:
    cfg = QLearningConfig(episodes=20, alpha=0.1, gamma=1.0, seed=7)
    train_res = train_q_learning(lambda: ToyRotationEnv(episode_days=28), config=cfg)
    agent = train_res.agent

    before_q = agent.q_table_snapshot()
    before_visits = {s: v.copy() for s, v in agent._visit_counts.items()}
    before_episodes = agent.episodes_trained

    env = ToyRotationEnv(episode_days=28)
    greedy = agent.as_greedy_policy(tie_break_seed=99)
    score = run_episode(env, greedy)
    assert score > 0

    eval_res = evaluate_agent_episode(env, greedy, policy_name="q_eval", seed=99)
    assert eval_res.steps_completed == 28

    after_q = agent.q_table_snapshot()
    assert set(before_q.keys()) == set(after_q.keys())
    for state in before_q:
        assert np.array_equal(before_q[state], after_q[state])
        assert np.array_equal(before_visits[state], agent._visit_counts[state])
    assert agent.episodes_trained == before_episodes


def test_zero_minute_inference_matches_toy_env_transitions() -> None:
    env = ToyRotationEnv(episode_days=10)
    init_obs, _ = env.reset(seed=0)
    assert init_obs == (0, 0, 0, 0, 0, 10)

    # Day 1: action 0 -> (0, 1) (Puzzle 3d + Piano 2d), both play -> 0 zeros.
    next_obs, reward, _, _, info = env.step(0)
    assert reward == 18
    assert next_obs == (1, 1, 0, 0, 0, 9)
    assert infer_zero_minute_selections((0, 1), next_obs, info) == 0

    # Day 2: repeat action 0 -> both on cooldown -> 0 reward -> 2 zeros.
    next_obs2, reward2, _, _, info2 = env.step(0)
    assert reward2 == 0
    assert next_obs2 == (2, 2, 0, 0, 0, 8)
    assert infer_zero_minute_selections((0, 1), next_obs2, info2) == 2

    # Day 3: repeat action 0 -> Piano (2d) plays (10), Puzzle (3d) still on cooldown (0) -> 1 zero.
    next_obs3, reward3, _, _, info3 = env.step(0)
    assert reward3 == 10
    assert next_obs3 == (3, 1, 0, 0, 0, 7)
    assert infer_zero_minute_selections((0, 1), next_obs3, info3) == 1


def test_reproducibility_and_save_load_round_trip(tmp_path: Path) -> None:
    cfg = QLearningConfig(
        episodes=30,
        alpha=0.15,
        gamma=1.0,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_schedule="exponential",
        epsilon_decay=0.95,
        seed=42,
    )
    res_a = train_q_learning(lambda: ToyRotationEnv(episode_days=28), config=cfg)
    res_b = train_q_learning(lambda: ToyRotationEnv(episode_days=28), config=cfg)

    assert res_a.history == res_b.history
    for state in res_a.agent._q_table:
        assert np.array_equal(res_a.agent._q_table[state], res_b.agent._q_table[state])

    save_path = res_a.agent.save(tmp_path / "agent_42.npz", episode_days=28)
    loaded, metadata = QLearningAgent.load(save_path)
    assert loaded.config == cfg
    assert loaded.episodes_trained == 30
    assert metadata["state_definition"]["episode_days"] == 28
    assert metadata["state_definition"]["clock_cap"] is None
    assert len(metadata["action_mapping"]) == 10

    env = ToyRotationEnv(episode_days=28)
    eval_orig = evaluate_agent_episode(
        env, res_a.agent.as_greedy_policy(tie_break_seed=5), policy_name="q_eval", seed=5
    )
    eval_loaded = evaluate_agent_episode(
        env, loaded.as_greedy_policy(tie_break_seed=5), policy_name="q_eval", seed=5
    )
    assert eval_orig == eval_loaded

    # Incompatible action_mapping must be rejected on load.
    bad_path = tmp_path / "bad_agent.npz"
    with np.load(save_path, allow_pickle=False) as raw:
        bad_meta = json.loads(str(raw["metadata_json"].item()))
        bad_meta["action_mapping"]["0"] = [4, 3]
        np.savez(
            bad_path,
            states=raw["states"],
            q_values=raw["q_values"],
            visit_counts=raw["visit_counts"],
            metadata_json=np.asarray(json.dumps(bad_meta), dtype=np.str_),
        )
    with pytest.raises(ValueError, match="action_mapping"):
        QLearningAgent.load(bad_path)


def test_budget_comparison_smoke_with_existing_baselines(tmp_path: Path) -> None:
    report = run_episode_budget_comparison(
        episode_days=14,
        episode_budgets=(15, 30),
        seeds=(0, 1),
        moving_avg_window=5,
        random_episodes=10,
        output_dir=tmp_path / "budgets",
    )

    assert report["clock_cap"] is None
    assert report["theoretical_optimum"]["exact"] is True
    assert report["theoretical_optimum"]["minutes"] == 230.0

    for b in ("15", "30"):
        plot_path = Path(report["plots"]["per_budget"][b])
        assert plot_path.exists() and plot_path.stat().st_size > 0
    assert Path(report["plots"]["combined"]).stat().st_size > 0

    trace_path = tmp_path / "budgets" / "episodes_15" / "eval" / "traces" / "trace_q_agent_seed_0.csv"
    with trace_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14

    # Verify ToyCycle's existing baseline agents still run cleanly.
    env = ToyRotationEnv(episode_days=14)
    assert run_episode(env, FixedRotationAgent(env)) > 0
    assert run_episode(env, RandomAgent(env, seed=0)) > 0


def test_alpha_comparison_smoke(tmp_path: Path) -> None:
    report = run_alpha_comparison(
        episode_days=10,
        alphas=(0.1, 0.5, 1.0),
        episodes=20,
        seeds=(0, 1),
        moving_avg_window=5,
        random_episodes=10,
        output_dir=tmp_path / "alphas",
    )
    assert len(report["summary"]) == 3
    assert Path(report["plot"]).stat().st_size > 0

