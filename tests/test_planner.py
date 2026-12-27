"""Tests for custom toy lists, generalized baselines, theoretical optimum, planner and web API."""

from __future__ import annotations

import pytest

from app import app
from baseline_agents import FIXED_ROTATION, FixedRotationAgent, ring_rotation
from main import run_episode
from planner import compute_fully_informed_optimum, max_episodes_for, plan_rotation
from toy_env import TOYS, ToyRotationEnv, min_episode_days

MANY_TOYS = [(f"Toy {i}", 4 + i % 9, 1 + i % 4) for i in range(22)]


def test_default_env_is_unchanged() -> None:
    env = ToyRotationEnv()
    assert env.toys == TOYS
    assert env.action_space.n == 10
    assert ring_rotation(5) == FIXED_ROTATION
    state, _ = env.reset()
    assert state == (0, 0, 0, 0, 0, 28)


def test_custom_toys_change_action_and_observation_spaces() -> None:
    env = ToyRotationEnv(episode_days=12, toys=MANY_TOYS)
    assert env.action_space.n == 22 * 21 // 2
    state, _ = env.reset()
    assert len(state) == 23
    assert state == tuple([0] * 22 + [12])


def test_toy_with_renewal_longer_than_episode_still_starts_ready_once() -> None:
    # Default Teddy Bear has renewal_days=4, while min_episode_days(5)=3.
    env = ToyRotationEnv(episode_days=3)
    state, _ = env.reset()
    assert state == (0, 0, 0, 0, 0, 3)

    # Day 1: pick (1, 2) -> Piano (10, 2d) + Teddy (12, 4d) -> both ready (22).
    action_1_2 = env.actions.index((1, 2))
    s1, r1, term1, _, _ = env.step(action_1_2)
    assert r1 == 22 and not term1
    assert s1 == (0, 1, 1, 0, 0, 2)

    # Day 2: pick (1, 2) again -> both cooling down -> 0.
    s2, r2, term2, _, _ = env.step(action_1_2)
    assert r2 == 0 and not term2
    assert s2 == (0, 2, 2, 0, 0, 1)

    # Day 3: pick (1, 2) again -> Piano (2d) plays (10), Teddy (4d) still cooling down (0).
    s3, r3, term3, _, _ = env.step(action_1_2)
    assert r3 == 10 and term3
    assert s3 == (0, 1, 3, 0, 0, 0)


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


def test_fully_informed_optimum_exact_dp_and_large_upper_bound() -> None:
    opt_3 = compute_fully_informed_optimum(TOYS, 3)
    assert opt_3["exact"] is True
    assert opt_3["minutes"] == 54.0

    opt_28 = compute_fully_informed_optimum(TOYS, 28)
    assert opt_28["exact"] is True
    assert opt_28["minutes"] == 455.0

    opt_many = compute_fully_informed_optimum(MANY_TOYS, 15)
    assert opt_many["exact"] is False
    assert opt_many["minutes"] > 0


def test_plan_rotation_with_many_toys_excludes_greedy_and_includes_optimum() -> None:
    result = plan_rotation(MANY_TOYS, days=15, episodes=30, seeds=(0, 1))
    keys = [a["key"] for a in result["agents"]]
    assert keys == ["q_learning", "linear", "fixed", "random"]
    assert "theoretical_optimum" in result
    assert result["theoretical_optimum"]["minutes"] >= max(
        a["mean_minutes"] for a in result["agents"]
    )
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

    ok = client.post(
        "/api/plan",
        json={"toys": defaults["toys"], "days": 6, "episodes": 20, "alpha": 0.7},
    )
    assert ok.status_code == 200
    payload = ok.get_json()
    assert payload["best"] in {"q_learning", "linear", "fixed", "random"}
    assert payload["alpha"] == pytest.approx(0.7)
    assert payload["theoretical_optimum"]["exact"] is True

    bad_alpha = client.post(
        "/api/plan",
        json={"toys": defaults["toys"], "days": 6, "episodes": 20, "alpha": 1.5},
    )
    assert bad_alpha.status_code == 400 and "alpha" in bad_alpha.get_json()["error"].lower()

    bad = client.post("/api/plan", json={"toys": defaults["toys"], "days": 1, "episodes": 20})
    assert bad.status_code == 400 and "days" in bad.get_json()["error"]

    assert client.get("/").status_code == 200
    assert client.get("/api/episode-cap?toys=20&days=40").get_json()["max_episodes"] >= 1


def test_plan_rejects_gamma_out_of_range():
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="gamma"):
            plan_rotation(TOYS, 7, 20, linear_gamma=bad)


def test_plan_includes_linear_agent_and_gamma_for_any_toys_per_day():
    for per_day in (2, 3, 4):
        result = plan_rotation(TOYS, 7, 30, linear_gamma=0.5, toys_per_day=per_day, seeds=(0,))
        assert result["linear_gamma"] == 0.5
        assert result["q_learning_gamma"] == 1.0
        linear = next(a for a in result["agents"] if a["key"] == "linear")
        assert len(linear["rotation"]) == 7
        assert all(len(day["toys"]) == per_day for day in linear["rotation"])
        assert len(result["linear_training_curve"]) == 30


def test_linear_gamma_does_not_change_tabular_results():
    def tabular(result):
        return next(a for a in result["agents"] if a["key"] == "q_learning")["mean_minutes"]

    low = plan_rotation(TOYS, 7, 50, linear_gamma=0.3, seeds=(0,))
    high = plan_rotation(TOYS, 7, 50, linear_gamma=1.0, seeds=(0,))
    assert tabular(low) == tabular(high)
    assert low["training_curve"] == high["training_curve"]
