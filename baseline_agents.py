"""Baseline agents for the ToyCycle rotation experiment."""

from random import Random


# Puzzle + Piano, Teddy + Race car, Puzzle + Ball, Piano + Teddy, Race car + Ball.
# The environment stores each pair with the smaller toy index first.
FIXED_ROTATION = ((0, 1), (2, 3), (0, 4), (1, 2), (3, 4))


def ring_rotation(num_toys):
    """Pair toys sequentially around a cyclic queue without consecutive overlap (for n >= 4).

    For even `num_toys`, partitions toys into `num_toys // 2` disjoint pairs per cycle.
    For odd `num_toys`, cycles through two passes (`num_toys` days) so each toy appears
    twice per cycle. For the five default toys this is exactly FIXED_ROTATION.
    """
    if num_toys == 2:
        return ((0, 1),)
    if num_toys % 2 == 0:
        return tuple((2 * k, 2 * k + 1) for k in range(num_toys // 2))
    stream = [i % num_toys for i in range(2 * num_toys)]
    return tuple(
        tuple(sorted((stream[2 * k], stream[2 * k + 1])))
        for k in range(num_toys)
    )


class RandomAgent:
    """Choose uniformly from all toy pairs on each day."""

    def __init__(self, env, *, seed=None):
        self._num_actions = env.action_space.n
        self._rng = Random(seed)

    def select_action(self, state):
        return self._rng.randrange(self._num_actions)


class FixedRotationAgent:
    """Repeat a cyclic toy-queue schedule without consecutive-day overlap."""

    def __init__(self, env):
        self._episode_days = env.episode_days
        rotation = ring_rotation(len(env.toys))
        self._rotation_actions = tuple(env.actions.index(pair) for pair in rotation)

    def select_action(self, state):
        decisions_remaining = state[-1]
        days_elapsed = self._episode_days - decisions_remaining
        rotation_index = days_elapsed % len(self._rotation_actions)
        return self._rotation_actions[rotation_index]
