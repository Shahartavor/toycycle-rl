"""Tests for offering 3 or 4 toys a day instead of a pair."""

from __future__ import annotations

from itertools import product
from math import comb, lcm
from pathlib import Path

import pytest

from app import app
from baseline_agents import FixedRotationAgent, ring_rotation
from main import run_episode
from planner import (
    MAX_TOYS_BY_TOYS_PER_DAY,
    compute_fully_informed_optimum,
    max_episodes_for,
    plan_rotation,
)
from q_learning_agent import QLearningAgent, QLearningConfig, train_q_learning
from toy_env import TOYS, ToyRotationEnv, min_episode_days

FIFTEEN_TOYS = [(f"Toy {i}", 4 + i % 7, 1 + i % 3) for i in range(15)]


def test_env_offers_three_toys_and_sums_their_playtime() -> None:
    env = ToyRotationEnv(episode_days=3, toys=TOYS[:4] + (("Blocks", 6, 1),), toys_per_day=3)
    assert env.action_space.n == comb(5, 3)
    assert all(len(group) == 3 for group in env.actions)
    env.reset()
    # Puzzle (8) + Piano (10) + Teddy (12), all new on day 1.
    _, reward, _, _, _ = env.step(env.actions.index((0, 1, 2)))
    assert reward == 30
    # Day 2: Piano (2-day renewal) and Teddy (4-day) are renewing, Blocks is new.
    _, reward, _, _, _ = env.step(env.actions.index((1, 2, 4)))
    assert reward == 6


def test_toys_per_day_needs_enough_toys() -> None:
    with pytest.raises(ValueError, match="At least 4 toys"):
        ToyRotationEnv(toys=TOYS[:3], toys_per_day=4)
    ToyRotationEnv(toys=TOYS[:4], toys_per_day=4)


def test_min_episode_days_uses_toys_per_day() -> None:
    assert min_episode_days(20, 3) == 7
    assert min_episode_days(12, 4) == 3
    assert min_episode_days(5) == 3


@pytest.mark.parametrize("num_toys,toys_per_day", [(6, 3), (7, 3), (12, 4), (10, 4), (5, 4)])
def test_ring_rotation_offers_every_toy_equally(num_toys, toys_per_day) -> None:
    rotation = ring_rotation(num_toys, toys_per_day)
    assert len(rotation) == lcm(num_toys, toys_per_day) // toys_per_day
    counts = [sum(toy in group for group in rotation) for toy in range(num_toys)]
    assert len(set(counts)) == 1
    assert all(len(set(group)) == toys_per_day for group in rotation)
    if num_toys >= 2 * toys_per_day:
        for today, tomorrow in zip(rotation, rotation[1:] + rotation[:1]):
            assert not set(today) & set(tomorrow)


def test_fixed_rotation_agent_with_four_toys_a_day() -> None:
    toys = [(f"T{i}", 10, 1) for i in range(8)]
    env = ToyRotationEnv(episode_days=5, toys=toys, toys_per_day=4)
    # Every toy renews after one day, so each day earns 4 x 10 minutes.
    assert run_episode(env, FixedRotationAgent(env)) == 200


def _brute_force_best(toys, days, toys_per_day) -> float:
    env = ToyRotationEnv(episode_days=days, toys=toys, toys_per_day=toys_per_day)
    best = 0.0
    for plan in product(range(env.action_space.n), repeat=days):
        env.reset()
        best = max(best, sum(env.step(a)[1] for a in plan))
    return best


@pytest.mark.parametrize("toys_per_day", [2, 3])
def test_exact_optimum_matches_brute_force(toys_per_day) -> None:
    toys = [("A", 9, 3), ("B", 7, 2), ("C", 5, 1), ("D", 4, 2), ("E", 3, 1)]
    opt = compute_fully_informed_optimum(toys, 4, toys_per_day)
    assert opt["exact"] is True
    assert opt["minutes"] == _brute_force_best(toys, 4, toys_per_day)


def test_upper_bound_counts_all_daily_slots() -> None:
    toys = [(f"T{i}", 10, 1) for i in range(20)]
    opt = compute_fully_informed_optimum(toys, 5, toys_per_day=3)
    assert opt["exact"] is False
    assert opt["minutes"] == 5 * 3 * 10


def test_q_learning_save_load_with_three_toys_a_day(tmp_path: Path) -> None:
    def make_env():
        return ToyRotationEnv(episode_days=6, toys=FIFTEEN_TOYS[:6], toys_per_day=3)

    trained = train_q_learning(make_env, QLearningConfig(episodes=20, seed=1))
    assert trained.agent.toys_per_day == 3
    assert trained.agent.num_actions == comb(6, 3)
    path = trained.agent.save(tmp_path / "q.npz", episode_days=6)
    loaded, metadata = QLearningAgent.load(path)
    assert loaded.toys_per_day == 3
    assert metadata["action_mapping"]["0"] == [0, 1, 2]


def test_plan_rotation_with_three_toys_a_day() -> None:
    result = plan_rotation(FIFTEEN_TOYS, days=10, episodes=20, toys_per_day=3, seeds=(0,))
    assert result["toys_per_day"] == 3
    for agent in result["agents"]:
        assert len(agent["rotation"]) == 10
        for day in agent["rotation"]:
            assert len(day["toys"]) == 3
            assert day["minutes"] == sum(t["minutes"] for t in day["toys"])
    fixed = next(a for a in result["agents"] if a["key"] == "fixed")
    assert "three at a time" in fixed["description"]
    assert "1+2+3, 4+5+6" in fixed["description"]
    assert result["theoretical_optimum"]["minutes"] >= max(a["mean_minutes"] for a in result["agents"])


@pytest.mark.parametrize("toys_per_day", [3, 4])
def test_plan_rotation_enforces_toy_limit(toys_per_day) -> None:
    limit = MAX_TOYS_BY_TOYS_PER_DAY[toys_per_day]
    too_many = [(f"T{i}", 5, 2) for i in range(limit + 1)]
    with pytest.raises(ValueError, match=f"at most {limit} toys"):
        plan_rotation(too_many, days=20, episodes=10, toys_per_day=toys_per_day)


def test_plan_rotation_rejects_unsupported_toys_per_day() -> None:
    with pytest.raises(ValueError, match="Toys per day must be one of"):
        plan_rotation(FIFTEEN_TOYS, days=10, episodes=10, toys_per_day=5)


def test_episode_cap_shrinks_with_more_toys_per_day() -> None:
    assert max_episodes_for(12, 40, 4) < max_episodes_for(12, 40, 3) < max_episodes_for(12, 40, 2)


def test_web_api_with_four_toys_a_day() -> None:
    client = app.test_client()
    limits = client.get("/api/defaults").get_json()["limits"]
    assert limits["max_toys_by_toys_per_day"] == {"2": 30, "3": 20, "4": 12}

    toys = [{"name": f"T{i}", "minutes": 5, "renewal_days": 2} for i in range(8)]
    ok = client.post("/api/plan", json={"toys": toys, "days": 4, "episodes": 10, "toys_per_day": 4})
    assert ok.status_code == 200
    assert all(len(d["toys"]) == 4 for d in ok.get_json()["agents"][0]["rotation"])

    too_many = [{"name": f"T{i}", "minutes": 5, "renewal_days": 2} for i in range(13)]
    bad = client.post("/api/plan", json={"toys": too_many, "days": 4, "episodes": 10, "toys_per_day": 4})
    assert bad.status_code == 400 and "at most 12 toys" in bad.get_json()["error"]

    cap = client.get("/api/episode-cap?toys=12&days=40&per_day=4").get_json()
    assert cap["max_episodes"] == max_episodes_for(12, 40, 4)
    assert client.get("/api/episode-cap?toys=12&days=40&per_day=7").status_code == 400
