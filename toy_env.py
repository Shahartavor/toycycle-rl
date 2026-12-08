"""Toy Rotation environment (see main.tex, Section 2).

One step = one play session. Before each session the agent either keeps the
current set of K toys or swaps one toy that is out for one in storage.

Hidden state per toy: novelty n_i in [0, 1]. While a toy is out it decays,
    n_i <- n_i * (1 - delta_i);
while it is in storage it recovers toward 1,
    n_i <- n_i + rho_i * (1 - n_i).

Reward (main.tex leaves the formula open; this is our definition):
    engagement_t = L * tod_factor[time_of_day] * mean_{i in O_t}(a_i * n_i) + noise,
    clipped to [0, L] minutes,
    r_t = engagement_t - swap_cost * [action was a swap].

The interface follows the Gymnasium API (reset -> (obs, info);
step -> (obs, reward, terminated, truncated, info)) without depending on it.
Only NumPy is used.
"""
from itertools import combinations

import numpy as np

# Table 1 in main.tex: name, appeal a_i, decay delta_i, recovery rho_i
TOYS_5 = [
    ("Puzzle",        0.6, 0.30, 0.10),
    ("Musical piano", 0.8, 0.25, 0.15),
    ("Teddy bear",    0.9, 0.10, 0.08),
    ("Race car",      0.7, 0.20, 0.20),
    ("Ball",          0.5, 0.10, 0.25),
]
# main.tex does not list toys 6-8; these values are placeholders in the same range.
TOYS_8 = TOYS_5 + [
    ("Picture book",  0.75, 0.20, 0.12),
    ("Shape sorter",  0.65, 0.25, 0.15),
    ("Stacking cups", 0.55, 0.15, 0.20),
]

TIMES_OF_DAY = ("morning", "afternoon", "evening")


class ToyRotationEnv:
    """Toy rotation MDP with hidden novelty.

    Observation (float32 vector, length 2N + 1 + 3, or 3N + 4 with novelty):
        [0:N]       binary mask of toys that are out
        [N:2N]      sessions since each toy was last brought out / put away,
                    capped at `since_cap` and divided by it
        [2N]        previous session's engagement / session_len
        [2N+1:2N+4] one-hot time of day
        [2N+4:3N+4] true novelty (only if observe_novelty=True; debug / upper bound)

    Actions: 0 = keep; a = 1 + j*(N-K) + m swaps the j-th out toy (in index
    order) for the m-th stored toy (in index order). |A| = 1 + K(N-K), and
    every action is valid in every state.
    """

    def __init__(self, n_toys=5, n_out=None, horizon=100, session_len=30.0,
                 swap_cost=1.0, noise_std=1.0, tod_factor=(1.0, 0.9, 0.8),
                 since_cap=10, observe_novelty=False, resample_appeal=False,
                 appeal_range=(0.3, 1.0), toys=None, seed=None):
        if toys is None:
            toys = {5: TOYS_5, 8: TOYS_8}.get(n_toys)
            if toys is None:
                raise ValueError("pass `toys` explicitly for n_toys other than 5 or 8")
        if len(toys) != n_toys:
            raise ValueError("len(toys) must equal n_toys")
        if n_out is None:
            n_out = {5: 2, 8: 3}.get(n_toys, 2)

        self.N, self.K = n_toys, n_out
        self.horizon = horizon
        self.session_len = float(session_len)
        self.swap_cost = float(swap_cost)
        self.noise_std = float(noise_std)
        self.tod_factor = np.asarray(tod_factor, dtype=float)
        self.since_cap = since_cap
        self.observe_novelty = observe_novelty
        self.resample_appeal = resample_appeal
        self.appeal_range = appeal_range

        self.toy_names = [t[0] for t in toys]
        self.base_appeal = np.array([t[1] for t in toys], dtype=float)
        self.decay = np.array([t[2] for t in toys], dtype=float)
        self.recovery = np.array([t[3] for t in toys], dtype=float)
        self.appeal = self.base_appeal.copy()

        self.n_actions = 1 + self.K * (self.N - self.K)
        self.obs_dim = 2 * self.N + 1 + 3 + (self.N if observe_novelty else 0)
        # All K-subsets, for indexing the "which toys are out" part of a state
        self.subsets = list(combinations(range(self.N), self.K))
        self.subset_index = {s: i for i, s in enumerate(self.subsets)}

        self.rng = np.random.default_rng(seed)
        self._needs_reset = True

    # ------------------------------------------------------------------ API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if options.get("resample_appeal", self.resample_appeal):
            self.appeal = self.rng.uniform(*self.appeal_range, size=self.N)
        elif "appeal" in options:
            self.appeal = np.asarray(options["appeal"], dtype=float)
        else:
            self.appeal = self.base_appeal.copy()

        self.novelty = np.ones(self.N)
        self.out = np.zeros(self.N, dtype=bool)
        self.out[self.rng.choice(self.N, size=self.K, replace=False)] = True
        # Every toy starts fully fresh, as if it had been untouched for a long time
        self.since_change = np.full(self.N, self.since_cap, dtype=int)
        self.time_of_day = 0
        self.t = 0
        self.prev_engagement = 0.0
        self._needs_reset = False
        return self._obs(), self._info()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions})")

        # 1. Apply the swap (if any)
        swapped = action != 0
        if swapped:
            put_away, bring_out = self.decode_action(action)
            self.out[put_away], self.out[bring_out] = False, True
            self.since_change[[put_away, bring_out]] = 0

        # 2. Session: engagement from the toys that are out
        expected = self.expected_engagement()
        engagement = expected + self.rng.normal(0.0, self.noise_std)
        engagement = float(np.clip(engagement, 0.0, self.session_len))
        reward = engagement - (self.swap_cost if swapped else 0.0)

        # 3. Novelty update (deterministic)
        o = self.out
        self.novelty[o] *= 1.0 - self.decay[o]
        self.novelty[~o] += self.recovery[~o] * (1.0 - self.novelty[~o])

        # 4. Time update
        self.since_change = np.minimum(self.since_change + 1, self.since_cap)
        self.time_of_day = (self.time_of_day + 1) % 3
        self.t += 1
        self.prev_engagement = engagement

        truncated = self.t >= self.horizon  # fixed-length episode = time limit
        if truncated:
            self._needs_reset = True
        info = self._info()
        info.update(engagement=engagement, expected_engagement=expected, swapped=swapped)
        return self._obs(), reward, False, truncated, info

    # -------------------------------------------------------------- helpers
    def decode_action(self, action, out_mask=None):
        """Return (toy put away, toy brought out) for swap action >= 1."""
        out_mask = self.out if out_mask is None else out_mask
        j, m = divmod(action - 1, self.N - self.K)
        return int(np.flatnonzero(out_mask)[j]), int(np.flatnonzero(~out_mask)[m])

    def encode_swap(self, put_away, bring_out, out_mask=None):
        out_mask = self.out if out_mask is None else out_mask
        j = int(np.searchsorted(np.flatnonzero(out_mask), put_away))
        m = int(np.searchsorted(np.flatnonzero(~out_mask), bring_out))
        return 1 + j * (self.N - self.K) + m

    def expected_engagement(self, out_mask=None):
        """Noise-free engagement (minutes) for a set of toys at the current novelty."""
        out_mask = self.out if out_mask is None else out_mask
        value = np.mean(self.appeal[out_mask] * self.novelty[out_mask])
        return self.session_len * self.tod_factor[self.time_of_day] * value

    def _obs(self):
        tod = np.zeros(3)
        tod[self.time_of_day] = 1.0
        parts = [self.out.astype(float),
                 self.since_change / self.since_cap,
                 [self.prev_engagement / self.session_len],
                 tod]
        if self.observe_novelty:
            parts.append(self.novelty)
        return np.concatenate(parts).astype(np.float32)

    def _info(self):
        return {"t": self.t, "novelty": self.novelty.copy(),
                "out": np.flatnonzero(self.out), "time_of_day": TIMES_OF_DAY[self.time_of_day]}
