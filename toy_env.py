"""Gymnasium environment for a toy rotation experiment with any set of toys."""

from itertools import combinations
from math import ceil
from operator import index

import gymnasium as gym
from gymnasium import spaces


# Toy name, minutes of play when ready, days needed to renew.
TOYS = (
    ("Puzzle", 8, 3),
    ("Musical piano", 10, 2),
    ("Teddy bear", 12, 4),
    ("Race car", 7, 2),
    ("Ball", 5, 1),
)


MAX_EPISODE_DAYS = 40


def min_episode_days(num_toys):
    """Fewest days in which every toy can be offered at least once (two per day)."""
    return max(1, ceil(index(num_toys) / 2))


def validate_toys(toys):
    """Return toys as a tuple of (name, play_minutes, renewal_days) after checking them."""
    checked = []
    for item in toys:
        name, play_minutes, renewal_days = item
        name = str(name).strip() or f"Toy {len(checked) + 1}"
        play_minutes = float(play_minutes)
        renewal_days = index(renewal_days)
        if play_minutes <= 0:
            raise ValueError(f"{name}: play minutes must be positive")
        if renewal_days < 1:
            raise ValueError(f"{name}: renewal days must be at least 1")
        if play_minutes.is_integer():
            play_minutes = int(play_minutes)
        checked.append((name, play_minutes, renewal_days))
    if len(checked) < 2:
        raise ValueError("At least two toys are needed, because two are offered each day")
    return tuple(checked)


class ToyRotationEnv(gym.Env):
    """Present one pair of toys per day and earn their combined playtime.

    The observation contains days since each toy's last successful play,
    in toy order, followed by the number of decisions remaining. Every toy
    starts at `episode_days` (never played yet, ready on first play) and
    counters are capped only at `episode_days` (no hidden recovery bound).

    `toys` is a sequence of (name, play_minutes, renewal_days); it defaults
    to the five toys in TOYS.
    """

    def __init__(self, episode_days=28, toys=TOYS):
        super().__init__()
        self.toys = validate_toys(toys)
        self.episode_days = index(episode_days)
        if self.episode_days < 1:
            raise ValueError("episode_days must be at least 1 day")

        # Each action index identifies one unordered pair of toy indices.
        self.actions = tuple(combinations(range(len(self.toys)), 2))
        self.action_space = spaces.Discrete(len(self.actions))
        # State has one elapsed-day counter per toy (0..episode_days), plus decisions remaining.
        self.observation_space = spaces.Tuple(
            tuple(spaces.Discrete(self.episode_days + 1) for _ in range(len(self.toys) + 1))
        )

        self._day = 0
        self._counters = [self.episode_days] * len(self.toys)

    def reset(self, *, seed=None, options=None):
        """Start a new episode with all toy counters initialized to episode_days."""
        super().reset(seed=seed)
        self._day = 1
        self._counters = [self.episode_days] * len(self.toys)
        return self._observe(), {}

    def step(self, action):
        """Run one day of the simulation using the toy pair the agent chose."""
        if self._day == 0 or self._day > self.episode_days:
            raise RuntimeError("Call reset() before starting a new episode")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")

        reward = 0
        played_toys = set()
        for toy in self.actions[int(action)]:
            _, play_minutes, renewal_days = self.toys[toy]
            # Ready if counter >= renewal_days, or never played yet (counter == episode_days).
            if self._counters[toy] == self.episode_days or self._counters[toy] >= renewal_days:
                reward += play_minutes
                played_toys.add(toy)

        # Positive play resets counter to 0, then all counters advance by 1 (capped at episode_days).
        for toy in range(len(self.toys)):
            if toy in played_toys:
                self._counters[toy] = 1
            else:
                self._counters[toy] = min(self.episode_days, self._counters[toy] + 1)

        self._day += 1
        terminated = self._day > self.episode_days
        return self._observe(), reward, terminated, False, {}

    def _observe(self):
        decisions_remaining = self.episode_days - self._day + 1
        return (*self._counters, decisions_remaining)
