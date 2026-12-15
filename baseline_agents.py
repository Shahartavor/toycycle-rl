"""Baseline agents for the ToyCycle rotation experiment."""

from random import Random


# Puzzle + Piano, Piano + Teddy, Teddy + Race car, Race car + Ball, Ball + Puzzle.
# The environment stores each pair with the smaller toy index first.
FIXED_ROTATION = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4))


class RandomAgent:
    """Choose uniformly from all toy pairs on each day."""

    def __init__(self, env, *, seed=None):
        self._num_actions = env.action_space.n
        self._rng = Random(seed)

    def select_action(self, state):
        return self._rng.randrange(self._num_actions)


class FixedRotationAgent:
    """Repeat a five-day schedule in which each toy appears twice."""

    def __init__(self, env):
        self._episode_days = env.episode_days
        self._rotation_actions = tuple(env.actions.index(pair) for pair in FIXED_ROTATION)

    def select_action(self, state):
        decisions_remaining = state[-1]
        days_elapsed = self._episode_days - decisions_remaining
        rotation_index = days_elapsed % len(self._rotation_actions)
        return self._rotation_actions[rotation_index]
