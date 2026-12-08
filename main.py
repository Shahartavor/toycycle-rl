"""Train a tabular Q-learning agent on the toy rotation environment (skeleton).

Step 1: finish toy_env.py, then run this file with RUN_RANDOM = True to test it.
Step 2: fill in the Q-learning TODOs below.
"""
from collections import defaultdict
import numpy as np
from toy_env import ToyRotationEnv

RUN_RANDOM = True   # first test the environment with a random agent

ALPHA = 0.1         # learning rate
GAMMA = 0.95        # discount factor
EPSILON = 0.1       # exploration rate
N_EPISODES = 1000


def random_agent(env):
    """Play one episode with random actions and return the total reward."""
    obs, _ = env.reset()
    total, done = 0.0, False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    return total


def discretize(obs):
    """TODO 10: turn the observation into something hashable for the Q-table.
    hint: bin each toy's 'time since moved' into 3 bins, then return a tuple."""
    return tuple(obs)


def choose_action(Q, state, n_actions):
    """TODO 11: epsilon-greedy.
    with probability EPSILON pick a random action, otherwise the best one in Q[state]."""
    return 0


def q_learning(env):
    Q = defaultdict(lambda: np.zeros(env.action_space.n))
    returns = []

    for episode in range(N_EPISODES):
        obs, _ = env.reset()
        state = discretize(obs)
        total, done = 0.0, False

        while not done:
            action = choose_action(Q, state, env.action_space.n)
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = discretize(obs)
            done = terminated or truncated

            # TODO 12: Q-learning update
            # target = r + gamma * max_a Q[next_state][a]   (just r if done)
            # Q[state][action] += alpha * (target - Q[state][action])

            state = next_state
            total += reward

        returns.append(total)

    return Q, returns


if __name__ == "__main__":
    env = ToyRotationEnv()

    if RUN_RANDOM:
        print("Random agent return:", random_agent(env))
    else:
        Q, returns = q_learning(env)
        print("Average return, last 100 episodes:", np.mean(returns[-100:]))
