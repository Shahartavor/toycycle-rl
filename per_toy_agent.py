"""Q-learning with one small table per toy (linear function approximation).

The value of offering a set of toys is the sum of one learned score per toy:

    Q(s, a) = b[days left] + sum over toys i in a of w[i][days since toy i was played]

This is q(s, a) = x(s, a)^T w with on/off features. What is learned about a toy is
shared between all states, so it scales to many toys. The agent uses only
reset()/step() and never reads the playtimes or renewal days.

Works with any number of toys offered per day, as long as env.actions lists them:

    agent = train_per_toy(lambda: ToyRotationEnv(episode_days=28, toys=my_toys))
    minutes = run_episode(ToyRotationEnv(episode_days=28, toys=my_toys), agent)
"""

import numpy as np


class PerToyAgent:
    def __init__(self, actions, num_toys, episode_days, seed=0):
        self.actions = np.array(actions)                      # one row of toy indices per action
        self.w = np.zeros((num_toys, episode_days + 1))       # the small table of each toy
        self.b = np.zeros(episode_days + 1)                   # value of the days that remain
        self.rng = np.random.default_rng(seed)

    def q_values(self, state):
        scores = self.w[np.arange(len(self.w)), list(state[:-1])]
        return self.b[state[-1]] + scores[self.actions].sum(axis=1)

    def select_action(self, state, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(len(self.actions)))
        q = self.q_values(state)
        return int(self.rng.choice(np.flatnonzero(q >= q.max() - 1e-9)))

    def update(self, state, action, reward, next_state, terminated, alpha, gamma):
        """step-size * prediction error * features (every active feature equals 1)."""
        target = reward if terminated else reward + gamma * self.q_values(next_state).max()
        error = target - self.q_values(state)[action]
        toys = self.actions[action]
        step = alpha * error / (len(toys) + 1)
        for i in toys:
            self.w[i, state[i]] += step
        self.b[state[-1]] += step


def train_per_toy(env_factory, episodes=10_000, alpha=0.1, gamma=1.0,
                  epsilon_start=1.0, epsilon_end=0.05, seed=0):
    env = env_factory()
    agent = PerToyAgent(env.actions, len(env.toys), env.episode_days, seed)
    agent.episode_returns = []                                # minutes earned in each training episode
    for ep in range(episodes):
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * ep / max(1, episodes - 1)
        state, _ = env.reset()
        done = False
        total = 0.0
        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.update(state, action, reward, next_state, terminated, alpha, gamma)
            total += reward
            state, done = next_state, terminated or truncated
        agent.episode_returns.append(total)
    return agent
