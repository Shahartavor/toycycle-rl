"""Baseline agents for the ToyCycle rotation experiment."""

from random import Random


# Puzzle + Piano, Piano + Teddy, Teddy + Race car, Race car + Ball, Ball + Puzzle.
# The environment stores each pair with the smaller toy index first.
#FIXED_ROTATION = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4))
FIXED_ROTATION = ((0, 1), (2, 3), (0, 4), (1, 2), (3, 4))

def ring_rotation(num_toys):
    """Pair each toy with the next one around a ring: (0,1), (1,2), ..., (n-1,0).

    Every toy appears twice per cycle of `num_toys` days. For the five default
    toys this is exactly FIXED_ROTATION.
    """
    if num_toys == 2:
        return ((0, 1),)
    return tuple(
        tuple(sorted((toy, (toy + 1) % num_toys))) for toy in range(num_toys)
    )


class RandomAgent:
    """Choose uniformly from all toy pairs on each day."""

    def __init__(self, env, *, seed=None):
        self._num_actions = env.action_space.n
        self._rng = Random(seed)

    def select_action(self, state):
        return self._rng.randrange(self._num_actions)


class FixedRotationAgent:
    """Repeat a ring schedule in which each toy appears twice per cycle."""

    def __init__(self, env):
        self._episode_days = env.episode_days
        rotation = ring_rotation(len(env.toys))
        self._rotation_actions = tuple(env.actions.index(pair) for pair in rotation)

    def select_action(self, state):
        decisions_remaining = state[-1]
        days_elapsed = self._episode_days - decisions_remaining
        rotation_index = days_elapsed % len(self._rotation_actions)
        return self._rotation_actions[rotation_index]
