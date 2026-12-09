"""Toy Rotation environment"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# name, appeal a_i, decay delta_i, recovery rho_i   
TOYS = [
    ("Puzzle",        0.6, 0.30, 0.10),
    ("Musical piano", 0.8, 0.25, 0.15),
    ("Teddy bear",    0.9, 0.10, 0.08),
    ("Race car",      0.7, 0.20, 0.20),
    ("Ball",          0.5, 0.10, 0.25),
]


class ToyRotationEnv(gym.Env):
    def __init__(self, n_out=2, horizon=100):
        super().__init__()
        self.N = len(TOYS)      # number of toys
        self.K = n_out          # toys out at once
        self.H = horizon        # sessions per episode

        # TODO 1: store appeal, decay and recovery as numpy arrays
        # hint: self.appeal = np.array([t[1] for t in TOYS])

        # TODO 2: build the list of actions
        # action 0 = keep; every other action = (toy to put away, toy to bring out)
        # hint: how many actions should there be for N=5, K=2?
        self.actions = [None]

        # TODO 3: define the Gymnasium spaces
        # self.action_space = spaces.Discrete(...)
        # self.observation_space = spaces.Box(low=0, high=1, shape=(...,))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)   # gives you self.np_random
        
        # TODO 4: start a new episode
        #   - every toy's novelty = 1
        #   - choose K random toys to be out (boolean array self.out)
        #   - sessions since each toy was moved = 0
        #   - time of day = 0 (morning), step counter t = 0

    return self._observe(), {}

def step(self, action):
    """step(action): one time step (one play session)
    obs, reward, terminated, truncated, info = env.step(action)
    """
        # TODO 5: apply the action (if it's a swap, update self.out and the counters)

        # TODO 6: compute the child's engagement with the toys that are out
        # hint: appeal * novelty of the toys that are out
        engagement = 0.0
        reward = engagement   # reward is not defined yet - keep it simple for now

        # TODO 7: update novelty
        #   in play:  n = n * (1 - decay)
        #   away:     n = n + recovery * (1 - n)

        # TODO 8: advance time (counters, time of day, t) and check if the episode ended
        terminated = False

        return self._observe(), reward, terminated, False, {}

    def _observe(self):
        # TODO 9: build the observation the agent sees (no novelty - it's hidden!)
        #   which toys are out | time since each toy moved | time of day
        return np.zeros(1, dtype=np.float32)
