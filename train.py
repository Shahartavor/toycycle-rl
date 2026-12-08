"""Tabular Q-learning on ToyRotationEnv, compared with three baselines (main.tex, Goals 2-3).

Baselines:
  * random      - a uniformly random action each session (keep or any swap)
  * round-robin - a fixed schedule: every `period` sessions, put away the toy that has
                  been out longest and bring out the next toy in the storage queue
  * greedy      - myopic: picks the action with the highest expected engagement this
                  session (minus swap cost). It reads the true novelty, so it has more
                  information than the learning agent; it is short-sighted, not uninformed.

Usage:
    python train.py                       # N=5, K=2, 5 seeds
    python train.py --seeds 10 --episodes 8000
    python train.py --new-children        # evaluate on children with resampled appeal
    python train.py --n-toys 8            # baselines only (tabular Q is too large; see main.tex)
"""
import argparse
from collections import deque

import numpy as np

from toy_env import ToyRotationEnv

GAMMA = 0.95


# ======================================================================
# State discretisation for tabular Q-learning (uses the observation only)
# ======================================================================
class TabularEncoder:
    """Maps an observation to an integer state:
    (which K-subset is out) x (3 bins of time-since-change per toy) x (time of day).
    For N=5, K=2: 10 * 3^5 * 3 = 7,290 states.

    Bins on sessions since a toy was moved: recent < edges[0] <= medium < edges[1] <= long.
    """

    def __init__(self, env, bin_edges=(3, 6)):
        self.N, self.cap = env.N, env.since_cap
        self.subset_index = env.subset_index
        self.bin_edges = np.asarray(bin_edges)
        self.n_bins = len(bin_edges) + 1
        self.n_states = len(env.subsets) * self.n_bins ** self.N * 3
        self._pow = self.n_bins ** np.arange(self.N)

    def __call__(self, obs):
        N = self.N
        subset = tuple(np.flatnonzero(obs[:N] > 0.5))
        since = np.rint(obs[N:2 * N] * self.cap).astype(int)
        bins = np.searchsorted(self.bin_edges, since, side="right")
        tod = int(np.argmax(obs[2 * N + 1:2 * N + 4]))
        idx = self.subset_index[subset]
        idx = idx * self.n_bins ** N + int(bins @ self._pow)
        return idx * 3 + tod


# ======================================================================
# Policies: callables policy(env, obs) -> action, with optional reset(env)
# ======================================================================
class RandomPolicy:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        return int(self.rng.integers(env.n_actions))


class RoundRobinPolicy:
    """Fixed rotation: toys leave storage in first-in-first-out order."""

    def __init__(self, period=2):
        self.period = period

    def reset(self, env):
        self.storage = deque(np.flatnonzero(~env.out))   # front = away longest
        self.in_play = deque(np.flatnonzero(env.out))     # front = out longest

    def __call__(self, env, obs):
        if env.t % self.period != self.period - 1:
            return 0
        put_away, bring_out = self.in_play.popleft(), self.storage.popleft()
        self.storage.append(put_away)
        self.in_play.append(bring_out)
        return env.encode_swap(put_away, bring_out)


class GreedyPolicy:
    """Maximise this session's expected reward using the true (hidden) novelty."""

    def __call__(self, env, obs):
        best_a, best_v = 0, env.expected_engagement()
        for a in range(1, env.n_actions):
            put_away, bring_out = env.decode_action(a)
            mask = env.out.copy()
            mask[put_away], mask[bring_out] = False, True
            v = env.expected_engagement(mask) - env.swap_cost
            if v > best_v:
                best_a, best_v = a, v
        return best_a


class QPolicy:
    def __init__(self, Q, encoder):
        self.Q, self.encoder = Q, encoder

    def __call__(self, env, obs):
        return int(np.argmax(self.Q[self.encoder(obs)]))


# ======================================================================
# Tabular Q-learning
# ======================================================================
def train_q_learning(env, episodes=5000, alpha=0.1, gamma=GAMMA,
                     eps_start=1.0, eps_end=0.05, eps_decay_frac=0.7,
                     bin_edges=(3, 6), seed=None, log_every=1000):
    """Epsilon-greedy Q-learning with a linearly decaying epsilon.

    The episode end is a time limit (truncation), not a terminal state: the state
    has no clock, so we bootstrap through it to keep the target stationary.
    """
    rng = np.random.default_rng(seed)
    enc = TabularEncoder(env, bin_edges)
    Q = np.zeros((enc.n_states, env.n_actions))
    history = []
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (eps_decay_frac * episodes))
        obs, _ = env.reset()
        s = enc(obs)
        total, done = 0.0, False
        while not done:
            a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(np.argmax(Q[s]))
            obs, r, terminated, truncated, info = env.step(a)
            s2 = enc(obs)
            target = r if terminated else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s, total, done = s2, total + info["engagement"], terminated or truncated
        history.append(total / env.horizon)
        if log_every and (ep + 1) % log_every == 0:
            print(f"    ep {ep + 1:6d}  eps {eps:.2f}  "
                  f"mean engagement/session (last {log_every}): {np.mean(history[-log_every:]):.2f} min")
    visited = np.count_nonzero(Q.any(axis=1))
    print(f"    visited {visited}/{enc.n_states} states")
    return Q, enc, np.array(history)


# ======================================================================
# Evaluation
# ======================================================================
def run_episode(env, policy, gamma=GAMMA, reset_options=None):
    obs, _ = env.reset(options=reset_options)
    if hasattr(policy, "reset"):
        policy.reset(env)
    engagement, reward, ret, disc, swaps, done = 0.0, 0.0, 0.0, 1.0, 0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(policy(env, obs))
        engagement += info["engagement"]
        reward += r
        ret += disc * r
        disc *= gamma
        swaps += info["swapped"]
        done = terminated or truncated
    T = env.horizon
    return {"engagement": engagement / T, "reward": reward / T, "disc_return": ret, "swaps": swaps}


def evaluate(env, policy, episodes, reset_options=None):
    runs = [run_episode(env, policy, reset_options=reset_options) for _ in range(episodes)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def tune_round_robin(make_env, periods=(1, 2, 3, 4, 5, 6), episodes=50, seed=12345):
    """Pick the round-robin period on a separate seed so the baseline is not a straw man."""
    scores = {p: evaluate(make_env(seed), RoundRobinPolicy(p), episodes)["reward"]
              for p in periods}
    return max(scores, key=scores.get), scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-toys", type=int, default=5, choices=[5, 8])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--episodes", type=int, default=5000, help="Q-learning training episodes per seed")
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--swap-cost", type=float, default=1.0)
    p.add_argument("--new-children", action="store_true",
                   help="evaluate with appeal values resampled each episode")
    args = p.parse_args()

    def make_env(seed):
        return ToyRotationEnv(n_toys=args.n_toys, swap_cost=args.swap_cost, seed=seed)

    env0 = make_env(0)
    print(f"N={env0.N}, K={env0.K}, |A|={env0.n_actions}, H={env0.horizon}, gamma={GAMMA}, "
          f"session={env0.session_len:.0f} min, swap cost={env0.swap_cost} min")
    use_q = args.n_toys == 5
    if not use_q:
        print("Tabular Q-learning skipped for N=8 (~1.1M states); main.tex plans a DQN there.")

    rr_period, rr_scores = tune_round_robin(make_env)
    print("Round-robin period tuning (reward/session):",
          ", ".join(f"{k}: {v:.2f}" for k, v in rr_scores.items()), f"-> period {rr_period}")

    eval_opts = {"resample_appeal": True} if args.new_children else None
    names = ["random", f"round-robin(p={rr_period})", "greedy"] + (["Q-learning"] if use_q else [])
    results = {n: [] for n in names}

    for seed in range(args.seeds):
        print(f"\nSeed {seed}")
        policies = {names[0]: RandomPolicy(seed), names[1]: RoundRobinPolicy(rr_period),
                    names[2]: GreedyPolicy()}
        if use_q:
            Q, enc, _ = train_q_learning(make_env(seed), episodes=args.episodes,
                                         alpha=args.alpha, seed=seed)
            policies["Q-learning"] = QPolicy(Q, enc)
        for name, pol in policies.items():
            # Same evaluation seed for every policy -> same initial sets and noise stream
            results[name].append(evaluate(make_env(10_000 + seed), pol, args.eval_episodes, eval_opts))

    print(f"\nResults over {args.seeds} seeds x {args.eval_episodes} eval episodes "
          f"(mean +- std across seeds){' - new children' if args.new_children else ''}")
    print(f"{'policy':20s} {'engagement/session':>20s} {'reward/session':>16s} "
          f"{'disc. return':>16s} {'swaps/episode':>14s}")
    for name in names:
        e, w, g, s = (np.array([r[k] for r in results[name]])
                      for k in ("engagement", "reward", "disc_return", "swaps"))
        print(f"{name:20s} {e.mean():12.2f} +- {e.std():4.2f} {w.mean():8.2f} +- {w.std():4.2f} "
              f"{g.mean():9.1f} +- {g.std():4.1f} {s.mean():14.1f}")


if __name__ == "__main__":
    main()
