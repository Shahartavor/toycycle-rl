"""Baseline agents for the ToyCycle rotation experiment."""

from math import lcm
from random import Random


# Puzzle + Piano, Piano + Teddy, Teddy + Race car, Race car + Ball, Ball + Puzzle.
# The environment stores each pair with the smaller toy index first.
FIXED_ROTATION = ((0, 1), (2, 3), (0, 4), (1, 2), (3, 4))


def ring_rotation(num_toys, toys_per_day=2):
    """Offer toys `toys_per_day` at a time in order around a cyclic queue.

    The queue 0, 1, ..., n-1, 0, 1, ... is cut into consecutive groups of
    `toys_per_day`, and the cycle ends when the queue is back at toy 0, after
    lcm(n, k) / k days. Each toy appears lcm(n, k) / n times per cycle, and when
    n >= 2k no toy is offered two days in a row. For two toys a day: even n
    gives the disjoint pairs (0,1), (2,3), ...; odd n takes two passes. For the
    five default toys this is exactly FIXED_ROTATION.
    """
    if not (1 <= toys_per_day <= num_toys):
        raise ValueError(f"toys_per_day must be between 1 and {num_toys}, got {toys_per_day}")
    cycle_days = lcm(num_toys, toys_per_day) // toys_per_day
    return tuple(
        tuple(sorted((day * toys_per_day + j) % num_toys for j in range(toys_per_day)))
        for day in range(cycle_days)
    )


class RandomAgent:
    """Choose uniformly from all toy groups on each day."""

    def __init__(self, env, *, seed=None):
        self._num_actions = env.action_space.n
        self._rng = Random(seed)

    def select_action(self, state):
        return self._rng.randrange(self._num_actions)


class FixedRotationAgent:
    """Repeat a cyclic toy-queue schedule without consecutive-day overlap."""

    def __init__(self, env):
        self._episode_days = env.episode_days
        rotation = ring_rotation(len(env.toys), getattr(env, "toys_per_day", 2))
        self._rotation_actions = tuple(env.actions.index(group) for group in rotation)

    def select_action(self, state):
        decisions_remaining = state[-1]
        days_elapsed = self._episode_days - decisions_remaining
        rotation_index = days_elapsed % len(self._rotation_actions)
        return self._rotation_actions[rotation_index]
