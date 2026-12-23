"""Tabular Q-learning agent integrated with ToyCycle's ToyRotationEnv.

Implemented from scratch using Python and NumPy. The agent interacts with the
environment exclusively through its Gymnasium reset()/step() interface and
never accesses hidden toy parameters (play durations or renewal days).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

State = tuple[int, ...]
EpsilonSchedule = Literal["linear", "exponential"]
EnvFactory = Callable[[], Any]


def default_action_mapping(num_toys: int = 5, toys_per_day: int = 2) -> dict[str, list[int]]:
    """Return the lexicographic action-ID -> toy-group mapping (pairs by default)."""
    return {
        str(idx): list(group)
        for idx, group in enumerate(combinations(range(num_toys), toys_per_day))
    }


def normalize_state(raw_obs: State, clock_cap: int | None = None) -> State:
    """Return the integer observation tuple used as a Q-table key.

    By default (`clock_cap=None`), the raw observation from ToyRotationEnv is
    used directly so the agent assumes no hidden upper bound on renewal days.
    If an explicit `clock_cap` is provided, counters are capped at `clock_cap`.
    """
    obs = tuple(int(x) for x in raw_obs)
    if clock_cap is None:
        return obs
    counters = tuple(min(c, clock_cap) for c in obs[:-1])
    return (*counters, obs[-1])


def infer_toy_played_flags(
    chosen_pair: tuple[int, ...],
    next_raw_obs: State,
    info: dict[str, Any] | None = None,
) -> dict[int, bool]:
    """Determine from observable outputs whether each selected toy produced play.

    Uses `info["play_minutes"]` when provided; otherwise infers from the
    observable next state (in ToyRotationEnv, a selected toy produced positive
    play on the step if and only if its elapsed counter becomes 1).
    """
    if info and isinstance(info.get("play_minutes"), dict):
        play_minutes = info["play_minutes"]
        return {toy_id: float(play_minutes[toy_id]) > 0.0 for toy_id in chosen_pair}
    return {toy_id: int(next_raw_obs[toy_id]) == 1 for toy_id in chosen_pair}


def infer_zero_minute_selections(
    chosen_pair: tuple[int, ...],
    next_raw_obs: State,
    info: dict[str, Any] | None = None,
) -> int:
    """Count how many of the selected toys yielded zero play minutes."""
    played = infer_toy_played_flags(chosen_pair, next_raw_obs, info)
    return sum(1 for did_play in played.values() if not did_play)


@dataclass(frozen=True)
class QLearningConfig:
    """Hyperparameters and reproducibility settings for tabular Q-learning."""

    episodes: int = 1000
    alpha: float = 0.5
    alpha_end: float | None = None
    gamma: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_schedule: EpsilonSchedule = "linear"
    epsilon_decay: float = 0.995
    clock_cap: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {self.episodes}")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.alpha_end is not None and not (0.0 < self.alpha_end <= self.alpha):
            raise ValueError(
                f"alpha_end must be in (0, alpha], got alpha_end={self.alpha_end}, alpha={self.alpha}"
            )
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if not (0.0 <= self.epsilon_start <= 1.0) or not (0.0 <= self.epsilon_end <= 1.0):
            raise ValueError("epsilon_start and epsilon_end must be in [0, 1]")
        if self.epsilon_end > self.epsilon_start:
            raise ValueError(
                f"epsilon_end ({self.epsilon_end}) cannot exceed epsilon_start ({self.epsilon_start})"
            )
        if self.epsilon_schedule not in ("linear", "exponential"):
            raise ValueError(
                f"epsilon_schedule must be 'linear' or 'exponential', got {self.epsilon_schedule!r}"
            )
        if not (0.0 < self.epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay must be in (0, 1], got {self.epsilon_decay}")
        if self.clock_cap is not None and self.clock_cap < 1:
            raise ValueError(f"clock_cap must be >= 1 or None, got {self.clock_cap}")

    def epsilon_for_episode(self, episode_index: int) -> float:
        """Compute exploration rate epsilon for 0-based episode_index."""
        if episode_index < 0:
            raise ValueError(f"episode_index must be >= 0, got {episode_index}")
        if self.epsilon_schedule == "linear":
            if self.episodes <= 1:
                return float(self.epsilon_start)
            # choosing epsilon 1.0 → 0.05, linear.
            frac = min(1.0, episode_index / (self.episodes - 1))
            return float(self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start))
        return float(max(self.epsilon_end, self.epsilon_start * (self.epsilon_decay**episode_index)))

    def alpha_for_episode(self, episode_index: int) -> float:
        """Compute learning rate alpha for 0-based episode_index."""
        if episode_index < 0:
            raise ValueError(f"episode_index must be >= 0, got {episode_index}")
        if self.alpha_end is None or self.episodes <= 1:
            return float(self.alpha)
        frac = min(1.0, episode_index / (self.episodes - 1))
        return float(self.alpha + frac * (self.alpha_end - self.alpha))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QLearningConfig:
        return cls(**data)


@dataclass(frozen=True)
class TrainingEpisodeLog:
    """Per-episode metrics logged during tabular Q-learning training."""

    episode: int
    episode_return: float
    epsilon: float
    alpha: float
    visited_states: int
    visited_state_actions: int
    nonzero_q_entries: int
    zero_minute_selections: int


@dataclass
class TrainingResult:
    """Bundle returned by train_q_learning()."""

    agent: QLearningAgent
    config: QLearningConfig
    episode_days: int
    history: list[TrainingEpisodeLog]


class QLearningAgent:
    """Tabular Q-learning agent with zero initialization and seeded tie-breaking."""

    def __init__(
        self,
        config: QLearningConfig | None = None,
        *,
        num_actions: int = 10,
        num_toys: int = 5,
        toys_per_day: int = 2,
    ) -> None:
        self.config: QLearningConfig = QLearningConfig() if config is None else config
        self.num_actions: int = int(num_actions)
        self.num_toys: int = int(num_toys)
        self.toys_per_day: int = int(toys_per_day)
        self._rng: np.random.Generator = np.random.default_rng(self.config.seed)
        self._q_table: dict[State, np.ndarray] = {}
        self._visit_counts: dict[State, np.ndarray] = {}
        self._visited_state_actions: int = 0
        self._nonzero_q_entries: int = 0
        self.episodes_trained: int = 0

    def _state_key(self, raw_state: State) -> State:
        return normalize_state(raw_state, clock_cap=self.config.clock_cap)

    def get_q_values(self, raw_state: State) -> np.ndarray:
        """Return a copy of Q-values for `raw_state` without mutating the table."""
        state = self._state_key(raw_state)
        existing = self._q_table.get(state)
        if existing is None:
            return np.zeros(self.num_actions, dtype=np.float64)
        return existing.copy()

    def get_visit_counts(self, raw_state: State) -> np.ndarray:
        """Return a copy of per-action update counts for `raw_state` without mutating."""
        state = self._state_key(raw_state)
        existing = self._visit_counts.get(state)
        if existing is None:
            return np.zeros(self.num_actions, dtype=np.int64)
        return existing.copy()

    def select_action(
        self,
        raw_state: State,
        *,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select an action using epsilon-greedy exploration and seeded random tie-breaking.

        Strictly read-only on the Q-table and visit counts.
        """
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        generator = self._rng if rng is None else rng

        if epsilon > 0.0 and float(generator.random()) < epsilon:
            return int(generator.integers(0, self.num_actions))

        state = self._state_key(raw_state)
        q_values = self._q_table.get(state)
        if q_values is None:
            return int(generator.integers(0, self.num_actions))

        max_q = float(np.max(q_values))
        best_actions = np.flatnonzero(np.isclose(q_values, max_q, rtol=0.0, atol=1e-12))
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(generator.choice(best_actions))

    def update(
        self,
        raw_state: State,
        action_id: int,
        reward: float,
        raw_next_state: State,
        terminated: bool,
        *,
        alpha: float | None = None,
    ) -> float:
        """Apply one tabular Q-learning TD(0) update and return the new Q(s, a).

        At the true episode endpoint (terminated=True), bootstrapping is disabled:
            target = reward                              if terminated
            target = reward + gamma * max_a' Q(s', a')   otherwise
            Q(s, a) += alpha * (target - Q(s, a))
        """
        if not (0 <= action_id < self.num_actions):
            raise ValueError(f"action_id must be in 0..{self.num_actions - 1}, got {action_id}")
        step_size = self.config.alpha if alpha is None else float(alpha)

        state = self._state_key(raw_state)
        next_state = self._state_key(raw_next_state)

        q_row = self._q_table.get(state)
        if q_row is None:
            q_row = np.zeros(self.num_actions, dtype=np.float64)
            self._q_table[state] = q_row

        counts_row = self._visit_counts.get(state)
        if counts_row is None:
            counts_row = np.zeros(self.num_actions, dtype=np.int64)
            self._visit_counts[state] = counts_row

        if terminated:
            td_target = float(reward)
        else:
            next_q_row = self._q_table.get(next_state)
            max_next_q = 0.0 if next_q_row is None else float(np.max(next_q_row))
            td_target = float(reward) + self.config.gamma * max_next_q

        old_q = float(q_row[action_id])
        new_q = old_q + step_size * (td_target - old_q)
        was_unvisited = counts_row[action_id] == 0
        was_nonzero = old_q != 0.0
        is_nonzero = new_q != 0.0

        q_row[action_id] = new_q
        counts_row[action_id] += 1

        if was_unvisited:
            self._visited_state_actions += 1
        if not was_nonzero and is_nonzero:
            self._nonzero_q_entries += 1
        elif was_nonzero and not is_nonzero:
            self._nonzero_q_entries -= 1
        return new_q

    @property
    def visited_states_count(self) -> int:
        return len(self._q_table)

    @property
    def visited_state_actions_count(self) -> int:
        return self._visited_state_actions

    @property
    def nonzero_q_entries_count(self) -> int:
        return self._nonzero_q_entries

    def q_table_snapshot(self) -> dict[State, np.ndarray]:
        """Return a deep copy of the Q-table."""
        return {state: q_row.copy() for state, q_row in self._q_table.items()}

    def as_greedy_policy(
        self,
        *,
        name: str = "q_learning_greedy",
        tie_break_seed: int = 0,
    ) -> GreedyQPolicy:
        """Return a read-only epsilon=0 evaluation policy compatible with main.run_episode()."""
        return GreedyQPolicy(self, name=name, tie_break_seed=tie_break_seed)

    def save(
        self,
        path: str | Path,
        *,
        episode_days: int = 28,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save Q-table, visit counts, action mapping, state definition, and config to .npz."""
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        sorted_states = sorted(self._q_table.keys())
        state_dim = self.num_toys + 1
        if sorted_states:
            states_arr = np.asarray(sorted_states, dtype=np.int32)
            q_arr = np.vstack([self._q_table[s] for s in sorted_states]).astype(np.float64)
            visits_arr = np.vstack([self._visit_counts[s] for s in sorted_states]).astype(np.int64)
        else:
            states_arr = np.empty((0, state_dim), dtype=np.int32)
            q_arr = np.empty((0, self.num_actions), dtype=np.float64)
            visits_arr = np.empty((0, self.num_actions), dtype=np.int64)

        metadata: dict[str, Any] = {
            "format_version": 1,
            "num_toys": self.num_toys,
            "num_actions": self.num_actions,
            "toys_per_day": self.toys_per_day,
            "action_mapping": default_action_mapping(self.num_toys, self.toys_per_day),
            "state_definition": {
                "fields": [f"c{i}" for i in range(self.num_toys)] + ["decisions_remaining"],
                "episode_days": int(episode_days),
                "clock_cap": self.config.clock_cap,
            },
            "config": self.config.to_dict(),
            "episodes_trained": self.episodes_trained,
            "visited_states": self.visited_states_count,
            "visited_state_actions": self.visited_state_actions_count,
            "nonzero_q_entries": self.nonzero_q_entries_count,
        }
        if extra_metadata:
            metadata["extra"] = extra_metadata

        np.savez(
            target,
            states=states_arr,
            q_values=q_arr,
            visit_counts=visits_arr,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True), dtype=np.str_),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> tuple[QLearningAgent, dict[str, Any]]:
        """Load a saved QLearningAgent and its metadata from a .npz file."""
        source = Path(path)
        with np.load(source, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            num_toys = int(metadata["num_toys"])
            num_actions = int(metadata["num_actions"])
            # Files saved before toys_per_day existed always used pairs.
            toys_per_day = int(metadata.get("toys_per_day", 2))
            if metadata.get("action_mapping") != default_action_mapping(num_toys, toys_per_day):
                raise ValueError("Saved action_mapping does not match ToyRotationEnv.")

            config = QLearningConfig.from_dict(metadata["config"])
            agent = cls(
                config=config,
                num_actions=num_actions,
                num_toys=num_toys,
                toys_per_day=toys_per_day,
            )
            agent.episodes_trained = int(metadata.get("episodes_trained", 0))

            states_arr = data["states"]
            q_arr = data["q_values"]
            visits_arr = data["visit_counts"]
            if len(states_arr) != len(q_arr) or len(states_arr) != len(visits_arr):
                raise ValueError("Corrupted Q-table archive: mismatched array lengths.")

            for state_row, q_row, visit_row in zip(states_arr, q_arr, visits_arr):
                state = tuple(int(x) for x in state_row)
                q_copy = np.asarray(q_row, dtype=np.float64).copy()
                v_copy = np.asarray(visit_row, dtype=np.int64).copy()
                agent._q_table[state] = q_copy
                agent._visit_counts[state] = v_copy
                agent._visited_state_actions += int(np.count_nonzero(v_copy))
                agent._nonzero_q_entries += int(np.count_nonzero(q_copy))

        return agent, metadata


class GreedyQPolicy:
    """Read-only epsilon=0 policy wrapper compatible with ToyCycle's agent interface."""

    def __init__(
        self,
        agent: QLearningAgent,
        *,
        name: str = "q_learning_greedy",
        tie_break_seed: int = 0,
    ) -> None:
        self.name = name
        self._agent = agent
        self._base_seed = tie_break_seed
        self._rng = np.random.default_rng(tie_break_seed)

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self._base_seed if seed is None else seed
        self._rng = np.random.default_rng(effective_seed)

    def select_action(self, state: State) -> int:
        return self._agent.select_action(state, epsilon=0.0, rng=self._rng)


def train_q_learning(
    env_factory: EnvFactory,
    config: QLearningConfig | None = None,
) -> TrainingResult:
    """Train a tabular Q-learning agent across episodes using `env_factory`.

    Preserves the Q-table across training episodes while resetting the
    environment at the start of each episode.
    """
    cfg = QLearningConfig() if config is None else config
    env = env_factory()
    num_actions = int(env.action_space.n)
    num_toys = len(env.observation_space) - 1
    episode_days = int(getattr(env, "episode_days", 28))
    toys_per_day = int(getattr(env, "toys_per_day", 2))
    actions = tuple(env.actions)

    agent = QLearningAgent(
        config=cfg, num_actions=num_actions, num_toys=num_toys, toys_per_day=toys_per_day
    )
    history: list[TrainingEpisodeLog] = []

    for ep_idx in range(cfg.episodes):
        epsilon = cfg.epsilon_for_episode(ep_idx)
        alpha = cfg.alpha_for_episode(ep_idx)
        ep_seed = int(cfg.seed * 1_000_003 + ep_idx)
        state, _ = env.reset(seed=ep_seed)

        episode_return = 0.0
        zero_minute_selections = 0
        done = False

        while not done:
            action_id = agent.select_action(state, epsilon=epsilon)
            next_state, reward, terminated, truncated, info = env.step(action_id)
            reward_f = float(reward)

            agent.update(
                raw_state=state,
                action_id=action_id,
                reward=reward_f,
                raw_next_state=next_state,
                terminated=bool(terminated),
                alpha=alpha,
            )

            episode_return += reward_f
            zero_minute_selections += infer_zero_minute_selections(
                actions[action_id], next_state, info
            )
            state = next_state
            done = bool(terminated or truncated)

        agent.episodes_trained += 1
        history.append(
            TrainingEpisodeLog(
                episode=ep_idx + 1,
                episode_return=episode_return,
                epsilon=epsilon,
                alpha=alpha,
                visited_states=agent.visited_states_count,
                visited_state_actions=agent.visited_state_actions_count,
                nonzero_q_entries=agent.nonzero_q_entries_count,
                zero_minute_selections=zero_minute_selections,
            )
        )

    return TrainingResult(
        agent=agent,
        config=cfg,
        episode_days=episode_days,
        history=history,
    )
