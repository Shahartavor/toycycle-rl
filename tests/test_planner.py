"""Tests for custom toy lists, the generalized baselines, the planner and the web API."""

from __future__ import annotations

import pytest

from app import app
from baseline_agents import FIXED_ROTATION, FixedRotationAgent, GreedyAgent, ring_rotation
from main import run_episode
from planner import max_episodes_for, plan_rotation
from toy_env import TOYS, ToyRotationEnv, min_episode_days

MANY_TOYS = [(f"Toy {i}", 4 + i % 9, 1 + i % 4) for i in range(22)]


def test_default_env_is_unchanged() -> None:
    env = ToyRotationEnv()
    assert env.toys == TOYS
    assert env.action_space.n == 10
    assert ring_rotation(5) == FIXED_ROTATION


def test_custom_toys_change_action_and_observation_spaces() -> None:
    env = ToyRotationEnv(episode_days=12, toys=MANY_TOYS)
    assert env.action_space.n == 22 * 21 // 2
    state, _ = env.reset()
    assert len(state) == 23 and state[-1] == 12


@pytest.mark.parametrize(
    "toys",
    [[("Only", 5, 1)], [("A", 0, 1), ("B", 5, 1)], [("A", 5, 0), ("B", 5, 1)]],
)
def test_invalid_toys_rejected(toys) -> None:
    with pytest.raises(ValueError):
        ToyRotationEnv(toys=toys)


def test_min_episode_days_is_half_the_toys_rounded_up() -> None:
    assert min_episode_days(2) == 1
    assert min_episode_days(5) == 3
    assert min_episode_days(22) == 11
    assert min_episode_days(30) == 15


def test_fixed_rotation_with_two_toys() -> None:
    env = ToyRotationEnv(episode_days=4, toys=[("A", 5, 1), ("B", 3, 1)])
    assert run_episode(env, FixedRotationAgent(env)) == 32


def test_greedy_prefers_ready_high_value_toys() -> None:
    toys = [("Low", 1, 1), ("High", 10, 3), ("Mid", 5, 1)]
    env = ToyRotationEnv(episode_days=3, toys=toys)
    agent = GreedyAgent(env)
    state, _ = env.reset()
    assert env.actions[agent.select_action(state)] == (1, 2)
    state, *_ = env.step(agent.select_action(state))
    # High is renewing, so Mid and Low are the ready ones.
    assert env.actions[agent.select_action(state)] == (0, 2)


def test_plan_rotation_with_many_toys() -> None:
    result = plan_rotation(MANY_TOYS, days=15, episodes=30, seeds=(0, 1))
    keys = [a["key"] for a in result["agents"]]
    assert keys == ["q_learning", "greedy", "fixed", "random"]
    best = next(a for a in result["agents"] if a["key"] == result["best"])
    assert best["mean_minutes"] == max(a["mean_minutes"] for a in result["agents"])
    for agent in result["agents"]:
        assert len(agent["rotation"]) == 15
        assert len(agent["cumulative"]) == 15
        for day in agent["rotation"]:
            assert len(day["toys"]) == 2
            assert day["minutes"] == sum(t["minutes"] for t in day["toys"])
    fixed = next(a for a in result["agents"] if a["key"] == "fixed")
    assert fixed["rotation"][-1]["cumulative"] == fixed["mean_minutes"]
    assert 1 <= len(result["training_curve"]) <= 30


@pytest.mark.parametrize("days", [10, 41])
def test_plan_rotation_rejects_days_out_of_range(days) -> None:
    with pytest.raises(ValueError, match="number of days"):
        plan_rotation(MANY_TOYS, days=days, episodes=10)


def test_plan_rotation_rejects_episodes_over_memory_cap() -> None:
    toys = [(f"T{i}", 5, 2) for i in range(30)]
    cap = max_episodes_for(30, 40)
    assert cap < 10_000
    with pytest.raises(ValueError, match="at most"):
        plan_rotation(toys, days=40, episodes=cap + 1)


def test_web_api_plan_and_errors() -> None:
    client = app.test_client()
    defaults = client.get("/api/defaults").get_json()
    assert len(defaults["toys"]) == 5

    ok = client.post("/api/plan", json={"toys": defaults["toys"], "days": 6, "episodes": 20})
    assert ok.status_code == 200
    assert ok.get_json()["best"] in {"q_learning", "greedy", "fixed", "random"}

    bad = client.post("/api/plan", json={"toys": defaults["toys"], "days": 1, "episodes": 20})
    assert bad.status_code == 400 and "days" in bad.get_json()["error"]

    assert client.get("/").status_code == 200
    assert client.get("/api/episode-cap?toys=20&days=40").get_json()["max_episodes"] >= 1
